// SPDX-License-Identifier: Apache-2.0
// quickgroup-elem Slice 4: Take, Put, ScatterAdd, Sort, Affine Quant/Dequant, PRNG, GatherMM/QMM Metal kernels.
// Moved verbatim from src/metal/qs_elem_ops.metal.
#include "qs_kernel.h"
#include <metal_stdlib>
#include <metal_math>

using namespace metal;

typedef bfloat bfloat16_t;
typedef half float16_t;

// ---------------------------------------------------------------------------
// 7. Take Axis, Take Along Axis, Put Along Axis, Deterministic Scatter Add Axis
//    ZERO float atomics! Every scatter/put processes indices in ascending order.
// ---------------------------------------------------------------------------
struct QsTakeAxisParams {
    uint total;
    uint outer;
    uint axis_len;
    uint idx_len;
    uint inner;
    uint idx_is_u32;
};

inline uint qs_read_idx(const device uint* idx_buf, uint pos, uint axis_len, uint is_u32) {
    if (is_u32 != 0u) {
        const uint v = idx_buf[pos];
        return (v < axis_len) ? v : 0u;
    } else {
        int v = int(idx_buf[pos]);
        if (v < 0) v += int(axis_len);
        return (v >= 0 && uint(v) < axis_len) ? uint(v) : 0u;
    }
}

kernel void qs_take_axis_u8(const device uchar* src [[buffer(0)]], const device uint* idx [[buffer(1)]], device uchar* out [[buffer(2)]], constant QsTakeAxisParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    const uint inn = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint i_pos = rem % p.idx_len;
    const uint o = rem / p.idx_len;
    const uint ax = qs_read_idx(idx, i_pos, p.axis_len, p.idx_is_u32);
    out[tid] = src[(size_t(o) * size_t(p.axis_len) + size_t(ax)) * size_t(p.inner) + size_t(inn)];
}
kernel void qs_take_axis_u16(const device ushort* src [[buffer(0)]], const device uint* idx [[buffer(1)]], device ushort* out [[buffer(2)]], constant QsTakeAxisParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    const uint inn = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint i_pos = rem % p.idx_len;
    const uint o = rem / p.idx_len;
    const uint ax = qs_read_idx(idx, i_pos, p.axis_len, p.idx_is_u32);
    out[tid] = src[(size_t(o) * size_t(p.axis_len) + size_t(ax)) * size_t(p.inner) + size_t(inn)];
}
kernel void qs_take_axis_u32(const device uint* src [[buffer(0)]], const device uint* idx [[buffer(1)]], device uint* out [[buffer(2)]], constant QsTakeAxisParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    const uint inn = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint i_pos = rem % p.idx_len;
    const uint o = rem / p.idx_len;
    const uint ax = qs_read_idx(idx, i_pos, p.axis_len, p.idx_is_u32);
    out[tid] = src[(size_t(o) * size_t(p.axis_len) + size_t(ax)) * size_t(p.inner) + size_t(inn)];
}
kernel void qs_take_axis_u64(const device uint64_t* src [[buffer(0)]], const device uint* idx [[buffer(1)]], device uint64_t* out [[buffer(2)]], constant QsTakeAxisParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    const uint inn = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint i_pos = rem % p.idx_len;
    const uint o = rem / p.idx_len;
    const uint ax = qs_read_idx(idx, i_pos, p.axis_len, p.idx_is_u32);
    out[tid] = src[(size_t(o) * size_t(p.axis_len) + size_t(ax)) * size_t(p.inner) + size_t(inn)];
}

struct QsAlongAxisParams {
    uint outer;
    uint src_axis;
    uint idx_axis;
    uint inner;
    uint idx_is_u32;
    uint val_is_scalar;
};

kernel void qs_take_along_u8(const device uchar* src [[buffer(0)]], const device uint* idx [[buffer(1)]], device uchar* out [[buffer(2)]], constant QsAlongAxisParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    const uint total = p.outer * p.idx_axis * p.inner;
    if (tid >= total) return;
    const uint inn = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint o = rem / p.idx_axis;
    const uint ax = qs_read_idx(idx, tid, p.src_axis, p.idx_is_u32);
    out[tid] = src[(size_t(o) * size_t(p.src_axis) + size_t(ax)) * size_t(p.inner) + size_t(inn)];
}
kernel void qs_take_along_u16(const device ushort* src [[buffer(0)]], const device uint* idx [[buffer(1)]], device ushort* out [[buffer(2)]], constant QsAlongAxisParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    const uint total = p.outer * p.idx_axis * p.inner;
    if (tid >= total) return;
    const uint inn = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint o = rem / p.idx_axis;
    const uint ax = qs_read_idx(idx, tid, p.src_axis, p.idx_is_u32);
    out[tid] = src[(size_t(o) * size_t(p.src_axis) + size_t(ax)) * size_t(p.inner) + size_t(inn)];
}
// Native bfloat gather for `mlx_sort_axis` / `mlx_topk_axis`: routes each gathered element
// through `#1330`'s `qs_fmax_mlx_gt_bf16(v, -inf)`, emitting `fcmp ogt bfloat` + `select bfloat`
// with zero `fpext`/`fptrunc` (matching Stock MLX 0.33.0 `sort.h` `merge_step`), so every Metal
// GPU (native BF16 or Paravirtual) applies the exact same bfloat select lowering to subnormals
// and non-canonical NaNs as Stock MLX `sort`.
kernel void qs_take_along_bf16(const device bfloat16_t* src [[buffer(0)]], const device uint* idx [[buffer(1)]], device bfloat16_t* out [[buffer(2)]], constant QsAlongAxisParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    const uint total = p.outer * p.idx_axis * p.inner;
    if (tid >= total) return;
    const uint inn = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint o = rem / p.idx_axis;
    const uint ax = qs_read_idx(idx, tid, p.src_axis, p.idx_is_u32);
    const bfloat16_t v = src[(size_t(o) * size_t(p.src_axis) + size_t(ax)) * size_t(p.inner) + size_t(inn)];
    out[tid] = qs_fmax_mlx_gt_bf16(v, as_type<bfloat16_t>(ushort(0xFF80u)));
}
kernel void qs_take_along_u32(const device uint* src [[buffer(0)]], const device uint* idx [[buffer(1)]], device uint* out [[buffer(2)]], constant QsAlongAxisParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    const uint total = p.outer * p.idx_axis * p.inner;
    if (tid >= total) return;
    const uint inn = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint o = rem / p.idx_axis;
    const uint ax = qs_read_idx(idx, tid, p.src_axis, p.idx_is_u32);
    out[tid] = src[(size_t(o) * size_t(p.src_axis) + size_t(ax)) * size_t(p.inner) + size_t(inn)];
}
kernel void qs_take_along_u64(const device uint64_t* src [[buffer(0)]], const device uint* idx [[buffer(1)]], device uint64_t* out [[buffer(2)]], constant QsAlongAxisParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    const uint total = p.outer * p.idx_axis * p.inner;
    if (tid >= total) return;
    const uint inn = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint o = rem / p.idx_axis;
    const uint ax = qs_read_idx(idx, tid, p.src_axis, p.idx_is_u32);
    out[tid] = src[(size_t(o) * size_t(p.src_axis) + size_t(ax)) * size_t(p.inner) + size_t(inn)];
}

// ---------------------------------------------------------------------------
// Gather with any number of index arrays, one dispatch per call. The index arithmetic is stock MLX 0.33.0's
// gather_impl (kernels/indexing/gather.h, MIT), copying by element width. Reads all 8 integer index dtypes
// directly with 64-bit signed strides. An index outside its axis reads element 0, as in take_axis; stock
// leaves it undefined.
// ---------------------------------------------------------------------------
struct QsGatherParams {
    int64_t src_strides[8];
    int64_t idx_strides[64]; // [index array][batch dim]
    int64_t ax_stride[8];
    int b_dims[8];
    int slice_sizes[8];
    int ax_size[8];
    uint idx_kind[8]; // 0: i32, 1: u32, 2: i64, 3: u64, 4: i8, 5: u8, 6: i16, 7: u16
    int n_idx;
    int b_nd;
    int nd;
    uint slice_total;
    uint batch_total;
    uint _pad0;
};

inline uint qs_read_gather_idx(const device uchar* buf, int64_t loc, int axis_len, uint kind) {
    if (axis_len <= 0) return 0u;
    const uint64_t ulen = uint64_t(axis_len);
    if ((kind & 1u) != 0u) {
        uint64_t v = 0;
        if (kind == 1u) v = ((const device uint*)buf)[loc];
        else if (kind == 3u) v = ((const device uint64_t*)buf)[loc];
        else if (kind == 5u) v = buf[loc];
        else v = ((const device ushort*)buf)[loc];
        return (v < ulen) ? uint(v) : 0u;
    } else {
        int64_t v = 0;
        if (kind == 0u) v = ((const device int*)buf)[loc];
        else if (kind == 2u) v = ((const device int64_t*)buf)[loc];
        else if (kind == 4u) v = ((const device char*)buf)[loc];
        else v = ((const device short*)buf)[loc];
        if (v < 0) v += int64_t(axis_len);
        return (v >= 0 && uint64_t(v) < ulen) ? uint(v) : 0u;
    }
}

template <typename T>
inline void qs_gather_impl(const device T* src, device T* out, constant QsGatherParams& p, const thread array<const device uchar*, 8>& idx, uint2 tid) {
    if (tid.x >= p.slice_total || tid.y >= p.batch_total) return;
    int64_t at = 0;
    for (int i = 0; i < p.n_idx; ++i) {
        int64_t loc = 0;
        uint rem = tid.y;
        for (int d = p.b_nd - 1; d >= 0; --d) {
            const uint dim = uint(p.b_dims[d]);
            loc += int64_t(rem % dim) * p.idx_strides[i * 8 + d];
            rem /= dim;
        }
        const uint ax_idx = qs_read_gather_idx(idx[i], loc, p.ax_size[i], p.idx_kind[i]);
        at += int64_t(ax_idx) * p.ax_stride[i];
    }
    uint rem = tid.x;
    for (int d = p.nd - 1; d >= 0; --d) {
        const uint dim = uint(p.slice_sizes[d]);
        at += int64_t(rem % dim) * p.src_strides[d];
        rem /= dim;
    }
    out[size_t(tid.y) * size_t(p.slice_total) + size_t(tid.x)] = src[at];
}

kernel void qs_gather_u8(const device uchar* src [[buffer(0)]], device uchar* out [[buffer(1)]], constant QsGatherParams& p [[buffer(2)]],
    const device uchar* i0 [[buffer(3)]], const device uchar* i1 [[buffer(4)]], const device uchar* i2 [[buffer(5)]], const device uchar* i3 [[buffer(6)]],
    const device uchar* i4 [[buffer(7)]], const device uchar* i5 [[buffer(8)]], const device uchar* i6 [[buffer(9)]], const device uchar* i7 [[buffer(10)]],
    uint2 tid [[thread_position_in_grid]]) {
    const array<const device uchar*, 8> idx = {{i0, i1, i2, i3, i4, i5, i6, i7}};
    qs_gather_impl<uchar>(src, out, p, idx, tid);
}
kernel void qs_gather_u16(const device ushort* src [[buffer(0)]], device ushort* out [[buffer(1)]], constant QsGatherParams& p [[buffer(2)]],
    const device uchar* i0 [[buffer(3)]], const device uchar* i1 [[buffer(4)]], const device uchar* i2 [[buffer(5)]], const device uchar* i3 [[buffer(6)]],
    const device uchar* i4 [[buffer(7)]], const device uchar* i5 [[buffer(8)]], const device uchar* i6 [[buffer(9)]], const device uchar* i7 [[buffer(10)]],
    uint2 tid [[thread_position_in_grid]]) {
    const array<const device uchar*, 8> idx = {{i0, i1, i2, i3, i4, i5, i6, i7}};
    qs_gather_impl<ushort>(src, out, p, idx, tid);
}
kernel void qs_gather_u32(const device uint* src [[buffer(0)]], device uint* out [[buffer(1)]], constant QsGatherParams& p [[buffer(2)]],
    const device uchar* i0 [[buffer(3)]], const device uchar* i1 [[buffer(4)]], const device uchar* i2 [[buffer(5)]], const device uchar* i3 [[buffer(6)]],
    const device uchar* i4 [[buffer(7)]], const device uchar* i5 [[buffer(8)]], const device uchar* i6 [[buffer(9)]], const device uchar* i7 [[buffer(10)]],
    uint2 tid [[thread_position_in_grid]]) {
    const array<const device uchar*, 8> idx = {{i0, i1, i2, i3, i4, i5, i6, i7}};
    qs_gather_impl<uint>(src, out, p, idx, tid);
}
kernel void qs_gather_u64(const device uint64_t* src [[buffer(0)]], device uint64_t* out [[buffer(1)]], constant QsGatherParams& p [[buffer(2)]],
    const device uchar* i0 [[buffer(3)]], const device uchar* i1 [[buffer(4)]], const device uchar* i2 [[buffer(5)]], const device uchar* i3 [[buffer(6)]],
    const device uchar* i4 [[buffer(7)]], const device uchar* i5 [[buffer(8)]], const device uchar* i6 [[buffer(9)]], const device uchar* i7 [[buffer(10)]],
    uint2 tid [[thread_position_in_grid]]) {
    const array<const device uchar*, 8> idx = {{i0, i1, i2, i3, i4, i5, i6, i7}};
    qs_gather_impl<uint64_t>(src, out, p, idx, tid);
}

// Deterministic Put Along Axis: one thread per index element. Where an index repeats in a lane, the write
// with the highest position along the axis wins, so the result does not depend on thread order:
//   clear: claim[dst] = 0;  claim: claim[dst] = max(k + 1);  put: only the thread holding the claim writes.
// A scalar value needs no claim: every thread that hits one destination writes the same bits.
struct QsPutAlongAt { uint k; size_t dst; };
static inline QsPutAlongAt qs_put_along_at(const device uint* idx, constant QsAlongAxisParams& p, uint tid) {
    const uint row = tid / p.inner;
    const uint inn = tid - row * p.inner;
    const uint o = row / p.idx_axis;
    const uint ax = qs_read_idx(idx, tid, p.src_axis, p.idx_is_u32);
    return { row - o * p.idx_axis, (size_t(o) * size_t(p.src_axis) + size_t(ax)) * size_t(p.inner) + size_t(inn) };
}
kernel void qs_put_along_clear(device uint* claim [[buffer(0)]], uint tid [[thread_position_in_grid]]) {
    claim[tid] = 0u;
}
kernel void qs_put_along_claim(const device uint* idx [[buffer(0)]], device atomic_uint* claim [[buffer(1)]], constant QsAlongAxisParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    const QsPutAlongAt at = qs_put_along_at(idx, p, tid);
    atomic_fetch_max_explicit(&claim[at.dst], at.k + 1u, memory_order_relaxed);
}
kernel void qs_put_along_u8(const device uint* idx [[buffer(0)]], const device uchar* vals [[buffer(1)]], device uchar* out [[buffer(2)]], constant QsAlongAxisParams& p [[buffer(3)]], const device uint* claim [[buffer(4)]], uint tid [[thread_position_in_grid]]) {
    const QsPutAlongAt at = qs_put_along_at(idx, p, tid);
    if (p.val_is_scalar != 0u) out[at.dst] = vals[0];
    else if (claim[at.dst] == at.k + 1u) out[at.dst] = vals[tid];
}
kernel void qs_put_along_u16(const device uint* idx [[buffer(0)]], const device ushort* vals [[buffer(1)]], device ushort* out [[buffer(2)]], constant QsAlongAxisParams& p [[buffer(3)]], const device uint* claim [[buffer(4)]], uint tid [[thread_position_in_grid]]) {
    const QsPutAlongAt at = qs_put_along_at(idx, p, tid);
    if (p.val_is_scalar != 0u) out[at.dst] = vals[0];
    else if (claim[at.dst] == at.k + 1u) out[at.dst] = vals[tid];
}
kernel void qs_put_along_u32(const device uint* idx [[buffer(0)]], const device uint* vals [[buffer(1)]], device uint* out [[buffer(2)]], constant QsAlongAxisParams& p [[buffer(3)]], const device uint* claim [[buffer(4)]], uint tid [[thread_position_in_grid]]) {
    const QsPutAlongAt at = qs_put_along_at(idx, p, tid);
    if (p.val_is_scalar != 0u) out[at.dst] = vals[0];
    else if (claim[at.dst] == at.k + 1u) out[at.dst] = vals[tid];
}

// Deterministic Scatter-Add Along Axis (ZERO float atomics!)
kernel void qs_scatter_add_f32(const device uint* idx [[buffer(0)]], const device float* vals [[buffer(1)]], device float* out [[buffer(2)]], constant QsAlongAxisParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    const uint lanes = p.outer * p.inner;
    if (tid >= lanes) return;
    const uint o = tid / p.inner;
    const uint inn = tid - o * p.inner;
    for (uint k = 0u; k < p.idx_axis; ++k) {
        const size_t i_off = (size_t(o) * size_t(p.idx_axis) + size_t(k)) * size_t(p.inner) + size_t(inn);
        const uint ax = qs_read_idx(idx, uint(i_off), p.src_axis, p.idx_is_u32);
        const size_t o_off = (size_t(o) * size_t(p.src_axis) + size_t(ax)) * size_t(p.inner) + size_t(inn);
        out[o_off] += (p.val_is_scalar != 0u) ? vals[0] : vals[i_off];
    }
}
kernel void qs_scatter_add_bf16(const device uint* idx [[buffer(0)]], const device bfloat16_t* vals [[buffer(1)]], device bfloat16_t* out [[buffer(2)]], constant QsAlongAxisParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    const uint lanes = p.outer * p.inner;
    if (tid >= lanes) return;
    const uint o = tid / p.inner;
    const uint inn = tid - o * p.inner;
    for (uint k = 0u; k < p.idx_axis; ++k) {
        const size_t i_off = (size_t(o) * size_t(p.idx_axis) + size_t(k)) * size_t(p.inner) + size_t(inn);
        const uint ax = qs_read_idx(idx, uint(i_off), p.src_axis, p.idx_is_u32);
        const size_t o_off = (size_t(o) * size_t(p.src_axis) + size_t(ax)) * size_t(p.inner) + size_t(inn);
        out[o_off] = bfloat16_t(float(out[o_off]) + float((p.val_is_scalar != 0u) ? vals[0] : vals[i_off]));
    }
}
kernel void qs_scatter_add_i32(const device uint* idx [[buffer(0)]], const device int* vals [[buffer(1)]], device int* out [[buffer(2)]], constant QsAlongAxisParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    const uint lanes = p.outer * p.inner;
    if (tid >= lanes) return;
    const uint o = tid / p.inner;
    const uint inn = tid - o * p.inner;
    for (uint k = 0u; k < p.idx_axis; ++k) {
        const size_t i_off = (size_t(o) * size_t(p.idx_axis) + size_t(k)) * size_t(p.inner) + size_t(inn);
        const uint ax = qs_read_idx(idx, uint(i_off), p.src_axis, p.idx_is_u32);
        const size_t o_off = (size_t(o) * size_t(p.src_axis) + size_t(ax)) * size_t(p.inner) + size_t(inn);
        out[o_off] += (p.val_is_scalar != 0u) ? vals[0] : vals[i_off];
    }
}

// ---------------------------------------------------------------------------
// 8. Deterministic GPU Bitonic Sort & ArgSort (100% stable tie-break by index)
//    Fast 1-dispatch TG path for axis_len <= 1024; global multi-stage path up to 65536.
//    Uses single-owner `qs_f32_sort_key_mlx` / `qs_i32_to_ord` from `qs_kernel.h`.
// ---------------------------------------------------------------------------
struct QsBitonicParams {
    uint n_rows;
    uint n;
    uint p2;
    uint j;
    uint k;
    uint dtype; // 0=f32, 1=bf16, 2=f16, 3=i32, 4=u32, 5=bool, 6=u8, 7=i8, 8=u16, 9=i16, 10=i64, 11=u64
};

inline uint qs_load_bitonic_key(const device uchar* src, size_t idx, uint dtype) {
    switch (dtype) {
        case 0u: return qs_f32_sort_key_mlx((reinterpret_cast<const device float*>(src))[idx]);
        case 1u: return qs_f32_sort_key_mlx(float((reinterpret_cast<const device bfloat16_t*>(src))[idx]));
        case 2u: return qs_f32_sort_key_mlx(float((reinterpret_cast<const device half*>(src))[idx]));
        case 3u: return qs_i32_to_ord((reinterpret_cast<const device int*>(src))[idx]);
        case 4u: return (reinterpret_cast<const device uint*>(src))[idx];
        case 5u: return uint((reinterpret_cast<const device uchar*>(src))[idx] != 0u);
        case 6u: return uint((reinterpret_cast<const device uchar*>(src))[idx]);
        case 7u: return qs_i32_to_ord(int((reinterpret_cast<const device char*>(src))[idx]));
        case 8u: return uint((reinterpret_cast<const device ushort*>(src))[idx]);
        case 9u: return qs_i32_to_ord(int((reinterpret_cast<const device short*>(src))[idx]));
        default: return 0u;
    }
}

inline ulong qs_load_bitonic_key_64(const device uchar* src, size_t idx, uint dtype) {
    if (dtype == 10u) {
        return as_type<ulong>((reinterpret_cast<const device long*>(src))[idx]) ^ 0x8000000000000000ul;
    }
    return (reinterpret_cast<const device ulong*>(src))[idx];
}

// Single-dispatch threadgroup bitonic sort for n <= 1024 (p2 <= 1024).
// Grid: (n_rows, 1, 1) threadgroups, TG: (min(p2, 512), 1, 1).
kernel void qs_argsort_small(
    const device uchar* src     [[buffer(0)]],
    device uint* out_idx        [[buffer(1)]],
    constant QsBitonicParams& p [[buffer(2)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]]) {
    if (tgid >= p.n_rows) return;
    threadgroup uint s_key[1024];
    threadgroup uint s_idx[1024];
    const size_t row_base = size_t(tgid) * size_t(p.n);

    for (uint i = tid; i < p.p2; i += tg_size) {
        if (i < p.n) {
            s_key[i] = qs_load_bitonic_key(src, row_base + size_t(i), p.dtype);
            s_idx[i] = i;
        } else {
            s_key[i] = 0xFFFFFFFFu;
            s_idx[i] = 0xFFFFFFFFu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= p.p2; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint i = tid; i < p.p2; i += tg_size) {
                const uint ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) == 0u);
                    const uint ka = s_key[i], kb = s_key[ixj];
                    const uint ia = s_idx[i], ib = s_idx[ixj];
                    const bool gt = (ka > kb) || (ka == kb && ia > ib);
                    if (asc ? gt : !gt) {
                        s_key[i] = kb; s_idx[i] = ib;
                        s_key[ixj] = ka; s_idx[ixj] = ia;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = tid; i < p.n; i += tg_size) {
        out_idx[row_base + size_t(i)] = s_idx[i];
    }
}

// Multi-stage global bitonic sort for 1024 < n <= 65536 (zero host sync!)
kernel void qs_bitonic_init(
    const device uchar* src     [[buffer(0)]],
    device uint* keys           [[buffer(1)]],
    device uint* idxs           [[buffer(2)]],
    constant QsBitonicParams& p [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]]) {
    const uint row = gid.y;
    const uint col = gid.x;
    if (row >= p.n_rows || col >= p.p2) return;
    const size_t dst_off = size_t(row) * size_t(p.p2) + size_t(col);
    if (col < p.n) {
        keys[dst_off] = qs_load_bitonic_key(src, size_t(row) * size_t(p.n) + size_t(col), p.dtype);
        idxs[dst_off] = col;
    } else {
        keys[dst_off] = 0xFFFFFFFFu;
        idxs[dst_off] = 0xFFFFFFFFu;
    }
}

kernel void qs_bitonic_step_global(
    device uint* keys           [[buffer(0)]],
    device uint* idxs           [[buffer(1)]],
    constant QsBitonicParams& p [[buffer(2)]],
    uint2 gid                   [[thread_position_in_grid]]) {
    const uint row = gid.y;
    const uint i = gid.x;
    if (row >= p.n_rows || i >= p.p2) return;
    const uint ixj = i ^ p.j;
    if (ixj <= i) return;
    const size_t base = size_t(row) * size_t(p.p2);
    const uint ka = keys[base + i], kb = keys[base + ixj];
    const uint ia = idxs[base + i], ib = idxs[base + ixj];
    const bool asc = ((i & p.k) == 0u);
    const bool gt = (ka > kb) || (ka == kb && ia > ib);
    if (asc ? gt : !gt) {
        keys[base + i] = kb; idxs[base + i] = ib;
        keys[base + ixj] = ka; idxs[base + ixj] = ia;
    }
}

// Local 512-element bitonic finish (runs all j = 256..1 in ONE TG dispatch!)
kernel void qs_bitonic_local_block(
    device uint* keys           [[buffer(0)]],
    device uint* idxs           [[buffer(1)]],
    constant QsBitonicParams& p [[buffer(2)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
    const uint row = tgid.y;
    const uint blk_start = tgid.x * 512u;
    if (row >= p.n_rows || blk_start >= p.p2) return;
    const size_t base = size_t(row) * size_t(p.p2) + size_t(blk_start);
    threadgroup uint s_key[512];
    threadgroup uint s_idx[512];

    s_key[tid] = keys[base + tid];
    s_idx[tid] = idxs[base + tid];
    s_key[tid + 256u] = keys[base + tid + 256u];
    s_idx[tid + 256u] = idxs[base + tid + 256u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // If p.k == 0, run full initial local sort k=2..512; else finish j=256..1 for given p.k
    if (p.k == 0u) {
        for (uint k = 2u; k <= 512u; k <<= 1) {
            for (uint j = k >> 1; j > 0u; j >>= 1) {
                for (uint pass = 0u; pass < 2u; ++pass) {
                    const uint i = tid + pass * 256u;
                    const uint ixj = i ^ j;
                    if (ixj > i) {
                        const uint gi = blk_start + i;
                        const bool asc = ((gi & k) == 0u);
                        const uint ka = s_key[i], kb = s_key[ixj];
                        const uint ia = s_idx[i], ib = s_idx[ixj];
                        const bool gt = (ka > kb) || (ka == kb && ia > ib);
                        if (asc ? gt : !gt) {
                            s_key[i] = kb; s_idx[i] = ib;
                            s_key[ixj] = ka; s_idx[ixj] = ia;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        for (uint j = 256u; j > 0u; j >>= 1) {
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint i = tid + pass * 256u;
                const uint ixj = i ^ j;
                if (ixj > i) {
                    const uint gi = blk_start + i;
                    const bool asc = ((gi & p.k) == 0u);
                    const uint ka = s_key[i], kb = s_key[ixj];
                    const uint ia = s_idx[i], ib = s_idx[ixj];
                    const bool gt = (ka > kb) || (ka == kb && ia > ib);
                    if (asc ? gt : !gt) {
                        s_key[i] = kb; s_idx[i] = ib;
                        s_key[ixj] = ka; s_idx[ixj] = ia;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    keys[base + tid] = s_key[tid];
    idxs[base + tid] = s_idx[tid];
    keys[base + tid + 256u] = s_key[tid + 256u];
    idxs[base + tid + 256u] = s_idx[tid + 256u];
}

kernel void qs_bitonic_extract(
    const device uint* idxs     [[buffer(0)]],
    device uint* out_idx        [[buffer(1)]],
    constant QsBitonicParams& p [[buffer(2)]],
    uint2 gid                   [[thread_position_in_grid]]) {
    const uint row = gid.y;
    const uint col = gid.x;
    if (row >= p.n_rows || col >= p.n) return;
    out_idx[size_t(row) * size_t(p.n) + size_t(col)] = idxs[size_t(row) * size_t(p.p2) + size_t(col)];
}

// 64-bit key variants for int64/uint64 bitonic sort & argsort (identical stable tie-break).
kernel void qs_argsort_small_64(
    const device uchar* src     [[buffer(0)]],
    device uint* out_idx        [[buffer(1)]],
    constant QsBitonicParams& p [[buffer(2)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint tg_size                [[threads_per_threadgroup]]) {
    if (tgid >= p.n_rows) return;
    threadgroup ulong s_key[1024];
    threadgroup uint s_idx[1024];
    const size_t row_base = size_t(tgid) * size_t(p.n);

    for (uint i = tid; i < p.p2; i += tg_size) {
        if (i < p.n) {
            s_key[i] = qs_load_bitonic_key_64(src, row_base + size_t(i), p.dtype);
            s_idx[i] = i;
        } else {
            s_key[i] = 0xFFFFFFFFFFFFFFFFul;
            s_idx[i] = 0xFFFFFFFFu;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 2u; k <= p.p2; k <<= 1) {
        for (uint j = k >> 1; j > 0u; j >>= 1) {
            for (uint i = tid; i < p.p2; i += tg_size) {
                const uint ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) == 0u);
                    const ulong ka = s_key[i], kb = s_key[ixj];
                    const uint ia = s_idx[i], ib = s_idx[ixj];
                    const bool gt = (ka > kb) || (ka == kb && ia > ib);
                    if (asc ? gt : !gt) {
                        s_key[i] = kb; s_idx[i] = ib;
                        s_key[ixj] = ka; s_idx[ixj] = ia;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint i = tid; i < p.n; i += tg_size) {
        out_idx[row_base + size_t(i)] = s_idx[i];
    }
}

kernel void qs_bitonic_init_64(
    const device uchar* src     [[buffer(0)]],
    device ulong* keys          [[buffer(1)]],
    device uint* idxs           [[buffer(2)]],
    constant QsBitonicParams& p [[buffer(3)]],
    uint2 gid                   [[thread_position_in_grid]]) {
    const uint row = gid.y;
    const uint col = gid.x;
    if (row >= p.n_rows || col >= p.p2) return;
    const size_t dst_off = size_t(row) * size_t(p.p2) + size_t(col);
    if (col < p.n) {
        keys[dst_off] = qs_load_bitonic_key_64(src, size_t(row) * size_t(p.n) + size_t(col), p.dtype);
        idxs[dst_off] = col;
    } else {
        keys[dst_off] = 0xFFFFFFFFFFFFFFFFul;
        idxs[dst_off] = 0xFFFFFFFFu;
    }
}

kernel void qs_bitonic_step_global_64(
    device ulong* keys          [[buffer(0)]],
    device uint* idxs           [[buffer(1)]],
    constant QsBitonicParams& p [[buffer(2)]],
    uint2 gid                   [[thread_position_in_grid]]) {
    const uint row = gid.y;
    const uint i = gid.x;
    if (row >= p.n_rows || i >= p.p2) return;
    const uint ixj = i ^ p.j;
    if (ixj <= i) return;
    const size_t base = size_t(row) * size_t(p.p2);
    const ulong ka = keys[base + i], kb = keys[base + ixj];
    const uint ia = idxs[base + i], ib = idxs[base + ixj];
    const bool asc = ((i & p.k) == 0u);
    const bool gt = (ka > kb) || (ka == kb && ia > ib);
    if (asc ? gt : !gt) {
        keys[base + i] = kb; idxs[base + i] = ib;
        keys[base + ixj] = ka; idxs[base + ixj] = ia;
    }
}

kernel void qs_bitonic_local_block_64(
    device ulong* keys          [[buffer(0)]],
    device uint* idxs           [[buffer(1)]],
    constant QsBitonicParams& p [[buffer(2)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]) {
    const uint row = tgid.y;
    const uint blk_start = tgid.x * 512u;
    if (row >= p.n_rows || blk_start >= p.p2) return;
    const size_t base = size_t(row) * size_t(p.p2) + size_t(blk_start);
    threadgroup ulong s_key[512];
    threadgroup uint s_idx[512];

    s_key[tid] = keys[base + tid];
    s_idx[tid] = idxs[base + tid];
    s_key[tid + 256u] = keys[base + tid + 256u];
    s_idx[tid + 256u] = idxs[base + tid + 256u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.k == 0u) {
        for (uint k = 2u; k <= 512u; k <<= 1) {
            for (uint j = k >> 1; j > 0u; j >>= 1) {
                for (uint pass = 0u; pass < 2u; ++pass) {
                    const uint i = tid + pass * 256u;
                    const uint ixj = i ^ j;
                    if (ixj > i) {
                        const uint gi = blk_start + i;
                        const bool asc = ((gi & k) == 0u);
                        const ulong ka = s_key[i], kb = s_key[ixj];
                        const uint ia = s_idx[i], ib = s_idx[ixj];
                        const bool gt = (ka > kb) || (ka == kb && ia > ib);
                        if (asc ? gt : !gt) {
                            s_key[i] = kb; s_idx[i] = ib;
                            s_key[ixj] = ka; s_idx[ixj] = ia;
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        for (uint j = 256u; j > 0u; j >>= 1) {
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint i = tid + pass * 256u;
                const uint ixj = i ^ j;
                if (ixj > i) {
                    const uint gi = blk_start + i;
                    const bool asc = ((gi & p.k) == 0u);
                    const ulong ka = s_key[i], kb = s_key[ixj];
                    const uint ia = s_idx[i], ib = s_idx[ixj];
                    const bool gt = (ka > kb) || (ka == kb && ia > ib);
                    if (asc ? gt : !gt) {
                        s_key[i] = kb; s_idx[i] = ib;
                        s_key[ixj] = ka; s_idx[ixj] = ia;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    keys[base + tid] = s_key[tid];
    idxs[base + tid] = s_idx[tid];
    keys[base + tid + 256u] = s_key[tid + 256u];
    idxs[base + tid + 256u] = s_idx[tid + 256u];
}

// ---------------------------------------------------------------------------
// 9. Affine Quantize & Dequantize (exact MLX bit-for-bit affine format)
//    group_size in {32, 64, 128}, bits in {2, 3, 4, 5, 6, 8}. Quantize writes and the decoders
//    read MLX's contiguous LSB-first bitstream. quantAdmit (mlx.zig) admits both.
// ---------------------------------------------------------------------------
struct QsQuantParams {
    uint rows;
    uint K;
    uint group_size;
    uint bits;
};

// Stock MLX affine_quantize (quantized.h): reads T (bfloat16 / float16 / float32) directly in
// registers (no full-matrix f32 upcast, #1313), computes min/max/scale/bias/codes in f32,
// snaps 0.0f onto the integer grid, anchors at the dominant outlier edge, rounds half away from
// zero, stores scales/biases directly in T, and packs codes into coalesced u32 words (1 simdgroup
// per group, up to 4 simdgroups per threadgroup).
template <typename T>
inline void qs_quantize_affine_impl(
    const device T* w,
    device uint* w_q,
    device T* scales,
    device T* biases,
    constant QsQuantParams& p,
    uint2 tgid,
    uint sgi,
    uint lane,
    threadgroup uchar (&q_smem)[4][128]) {
    const uint ng = p.K / p.group_size;
    const uint g = tgid.x * 4u + sgi;
    const uint r = tgid.y;
    if (r >= p.rows || g >= ng) return;

    const size_t w_base = size_t(r) * size_t(p.K) + size_t(g) * size_t(p.group_size);
    const uint vpr = p.group_size >> 5; // 1, 2, or 4 for group_size in {32, 64, 128}
    float w_reg[4];
    float w_min = INFINITY;
    float w_max = -INFINITY;
    for (uint i = 0u; i < vpr; ++i) {
        const float v = float(w[w_base + i * 32u + lane]);
        w_reg[i] = v;
        w_min = metal::fmin(w_min, v);
        w_max = metal::fmax(w_max, v);
    }
    w_min = simd_min(w_min);
    w_max = simd_max(w_max);

    const float n_bins = float((1u << p.bits) - 1u);
    constexpr float eps = 1e-7f;
    float scale;
    float bias;
    if (p.bits == 1u) {
        scale = metal::max(w_max - w_min, eps);
        bias = w_min;
    } else {
        scale = metal::max((w_max - w_min) / n_bins, eps);
        const bool side = metal::abs(w_min) > metal::abs(w_max);
        scale = side ? scale : -scale;
        const float edge = side ? w_min : w_max;
        const float q0 = metal::round(edge / scale);
        const bool at_zero = (q0 == 0.0f);
        scale = at_zero ? scale : (edge / q0);
        bias = at_zero ? 0.0f : edge;
    }

    if (lane == 0u) {
        const size_t sb_off = size_t(r) * size_t(ng) + size_t(g);
        scales[sb_off] = T(scale);
        biases[sb_off] = T(bias);
    }

    for (uint i = 0u; i < vpr; ++i) {
        const uint q = uint(metal::clamp(metal::round((w_reg[i] - bias) / scale), 0.0f, n_bins));
        q_smem[sgi][i * 32u + lane] = uchar(q);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Stock's layout: codes as one contiguous LSB-first bitstream along the row, read as
    // little-endian u32 words. For all admitted (group_size, bits) in {32,64,128} x {2,3,4,5,6,8},
    // words_per_group = (group_size * bits) / 32 is in [2, 32], so each lane <= words_per_group
    // packs and writes one whole u32 word coalesced.
    const uint words_per_row = (p.K * p.bits) >> 5;
    const uint words_per_group = (p.group_size * p.bits) >> 5;
    if (lane < words_per_group) {
        const uint bit_start = lane * 32u;
        const uint bit_end = bit_start + 32u;
        uint elem = bit_start / p.bits;
        uint bit_pos = elem * p.bits;
        uint word = 0u;
        while (bit_pos < bit_end) {
            const uint qv = uint(q_smem[sgi][elem]);
            if (bit_pos < bit_start) {
                word |= qv >> (bit_start - bit_pos);
            } else {
                word |= qv << (bit_pos - bit_start);
            }
            elem += 1u;
            bit_pos += p.bits;
        }
        device uint* q_out = w_q + size_t(r) * size_t(words_per_row) + size_t(g) * size_t(words_per_group);
        q_out[lane] = word;
    }
}

kernel void qs_quantize_affine_f32(
    const device float* w     [[buffer(0)]],
    device uint* w_q          [[buffer(1)]],
    device float* scales      [[buffer(2)]],
    device float* biases      [[buffer(3)]],
    constant QsQuantParams& p [[buffer(4)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint sgi                  [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]) {
    threadgroup uchar q_smem[4][128];
    qs_quantize_affine_impl<float>(w, w_q, scales, biases, p, tgid, sgi, lane, q_smem);
}

kernel void qs_quantize_affine_bf16(
    const device bfloat16_t* w [[buffer(0)]],
    device uint* w_q           [[buffer(1)]],
    device bfloat16_t* scales  [[buffer(2)]],
    device bfloat16_t* biases  [[buffer(3)]],
    constant QsQuantParams& p  [[buffer(4)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    threadgroup uchar q_smem[4][128];
    qs_quantize_affine_impl<bfloat16_t>(w, w_q, scales, biases, p, tgid, sgi, lane, q_smem);
}

kernel void qs_quantize_affine_f16(
    const device half* w      [[buffer(0)]],
    device uint* w_q          [[buffer(1)]],
    device half* scales       [[buffer(2)]],
    device half* biases       [[buffer(3)]],
    constant QsQuantParams& p [[buffer(4)]],
    uint2 tgid                [[threadgroup_position_in_grid]],
    uint sgi                  [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]) {
    threadgroup uchar q_smem[4][128];
    qs_quantize_affine_impl<half>(w, w_q, scales, biases, p, tgid, sgi, lane, q_smem);
}

// Code k of a row stored as MLX's contiguous LSB-first bitstream. Exact for bits in
// {2, 3, 4, 5, 6, 8}; for 2, 4 and 8 a code never crosses a word.
inline uint qs_unpack_affine_bits(const device uint* w_row, uint k, uint bits, uint mask) {
    const uint bit_pos = k * bits;
    const uint word_idx = bit_pos >> 5;
    const uint bit_off = bit_pos & 31u;
    uint q = (w_row[word_idx] >> bit_off) & mask;
    if (bit_off + bits > 32u) {
        q |= (w_row[word_idx + 1u] << (32u - bit_off)) & mask;
    }
    return q;
}

kernel void qs_dequantize_affine_bf16(
    const device uint* w_q          [[buffer(0)]],
    const device bfloat16_t* scales [[buffer(1)]],
    const device bfloat16_t* biases [[buffer(2)]],
    device bfloat16_t* out          [[buffer(3)]],
    constant QsQuantParams& p       [[buffer(4)]],
    uint2 gid                       [[thread_position_in_grid]]) {
    const uint k = gid.x;
    const uint r = gid.y;
    if (r >= p.rows || k >= p.K) return;
    const uint words_per_row = (p.K * p.bits) >> 5;
    const uint ng = p.K / p.group_size;
    const uint g = k / p.group_size;
    const uint mask = (1u << p.bits) - 1u;
    const uint q = qs_unpack_affine_bits(w_q + size_t(r) * size_t(words_per_row), k, p.bits, mask);
    const size_t sb_off = size_t(r) * size_t(ng) + size_t(g);
    out[size_t(r) * size_t(p.K) + size_t(k)] = scales[sb_off] * bfloat16_t(q) + biases[sb_off];
}

kernel void qs_dequantize_affine_f32(
    const device uint* w_q     [[buffer(0)]],
    const device float* scales [[buffer(1)]],
    const device float* biases [[buffer(2)]],
    device float* out          [[buffer(3)]],
    constant QsQuantParams& p  [[buffer(4)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    const uint k = gid.x;
    const uint r = gid.y;
    if (r >= p.rows || k >= p.K) return;
    const uint words_per_row = (p.K * p.bits) >> 5;
    const uint ng = p.K / p.group_size;
    const uint g = k / p.group_size;
    const uint mask = (1u << p.bits) - 1u;
    const uint q = qs_unpack_affine_bits(w_q + size_t(r) * size_t(words_per_row), k, p.bits, mask);
    const size_t sb_off = size_t(r) * size_t(ng) + size_t(g);
    out[size_t(r) * size_t(p.K) + size_t(k)] = float(q) * scales[sb_off] + biases[sb_off];
}

// Stock's affine_dequantize with T = half: q * scale + bias, fused, rounded once to half.
kernel void qs_dequantize_affine_f16(
    const device uint* w_q     [[buffer(0)]],
    const device half* scales  [[buffer(1)]],
    const device half* biases  [[buffer(2)]],
    device half* out           [[buffer(3)]],
    constant QsQuantParams& p  [[buffer(4)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    const uint k = gid.x;
    const uint r = gid.y;
    if (r >= p.rows || k >= p.K) return;
    const uint words_per_row = (p.K * p.bits) >> 5;
    const uint ng = p.K / p.group_size;
    const uint g = k / p.group_size;
    const uint mask = (1u << p.bits) - 1u;
    const uint q = qs_unpack_affine_bits(w_q + size_t(r) * size_t(words_per_row), k, p.bits, mask);
    const size_t sb_off = size_t(r) * size_t(ng) + size_t(g);
    out[size_t(r) * size_t(p.K) + size_t(k)] = metal::fma(half(q), scales[sb_off], biases[sb_off]);
}

// ---------------------------------------------------------------------------
// Threefry2x32-20. The two halves of a buffer share the same counter pair.
constant uint qs_rotations[8]={13,15,26,6,17,29,16,24};
inline uint qs_word(uint2 key, uint index, uint count) {
    uint split=count/2+count%2;
    uint i=index%split;
    uint x=i+key.x, y=(i<count/2?i+split:0)+key.y;
    uint ks[3]={key.x,key.y,key.x^key.y^0x1bd11bdau};
    for(uint round=0;round<20;round++) {
        x+=y;
        y=rotate(y,qs_rotations[round%8])^x;
        if(round%4==3) {
            uint inject=round/4+1;
            x+=ks[inject%3];
            y+=ks[(inject+1)%3]+inject;
        }
    }
    return index<split?x:y;
}
inline float qs_unit_clamped(uint2 key, uint i, uint count, float upper) {
    return metal::min(float(qs_word(key, i, count)) * 0x1p-32f, upper);
}
inline float qs_unit(uint2 key, uint i, uint count) {
    return qs_unit_clamped(key, i, count, 0x1.fffffep-1f);
}

// Stock MLX random.cpp:124-157: cast bounds to T, clamp u to below_one<T>(),
// then compute range = hi - lo, scaled = range * u, val = scaled + lo in T
// without FMA contraction.
inline float qs_uniform_f32(
    uint2 key,
    uint tid,
    uint total,
    const device float* lo_p,
    const device float* hi_p,
    uint flags) {
    const float u = qs_unit(key, tid, total);
    const float lo = ((flags & 1u) != 0u) ? lo_p[0] : lo_p[tid];
    const float hi = ((flags & 2u) != 0u) ? hi_p[0] : hi_p[tid];
    volatile float range = hi - lo;
    volatile float scaled = range * u;
    return scaled + lo;
}

template <typename T>
inline T qs_uniform_narrow(
    uint2 key,
    uint tid,
    uint total,
    float upper,
    const device T* lo_p,
    const device T* hi_p,
    uint flags) {
    const T u = T(qs_unit_clamped(key, tid, total, upper));
    const T lo = ((flags & 1u) != 0u) ? lo_p[0] : lo_p[tid];
    const T hi = ((flags & 2u) != 0u) ? hi_p[0] : hi_p[tid];
    const T range = T(float(hi) - float(lo));
    const T scaled = T(float(range) * float(u));
    return T(float(scaled) + float(lo));
}

template <>
inline bfloat16_t qs_uniform_narrow<bfloat16_t>(
    uint2 key,
    uint tid,
    uint total,
    float upper,
    const device bfloat16_t* lo_p,
    const device bfloat16_t* hi_p,
    uint flags) {
    const bfloat16_t u = as_type<bfloat16_t>(qs_f32_to_bf16_mlx_qnan_bits(qs_unit_clamped(key, tid, total, upper)));
    const bfloat16_t lo = ((flags & 1u) != 0u) ? lo_p[0] : lo_p[tid];
    const bfloat16_t hi = ((flags & 2u) != 0u) ? hi_p[0] : hi_p[tid];
    const bfloat16_t range = hi - lo;
    const bfloat16_t scaled = range * u;
    return scaled + lo;
}

// Stock MLX random.h:107-110 + random.cpp:219-231:
// Host pre-rounds loc_t and applied_scale_t = T(sqrt(2)) * T(scale) in T (flags bit 0 = loc != 0).
// Device casts erfinv sample to T, multiplies by applied_scale_t in T, and adds loc_t in T when flags & 1.
inline float qs_normal_f32(float sample_f, float loc_f, float applied_scale_f, uint flags) {
    volatile float scaled = applied_scale_f * sample_f;
    return ((flags & 1u) != 0u) ? (loc_f + scaled) : scaled;
}

template <typename T>
inline T qs_normal_narrow(float sample_f, float loc_t_f32, float applied_scale_t_f32, uint flags) {
    const T sample_t = T(sample_f);
    const T scaled = T(applied_scale_t_f32 * float(sample_t));
    return ((flags & 1u) != 0u) ? T(loc_t_f32 + float(scaled)) : scaled;
}

template <>
inline bfloat16_t qs_normal_narrow<bfloat16_t>(float sample_f, float loc_t_f32, float applied_scale_t_f32, uint flags) {
    const bfloat16_t sample_t = as_type<bfloat16_t>(qs_f32_to_bf16_mlx_qnan_bits(sample_f));
    const bfloat16_t loc_t = as_type<bfloat16_t>(qs_f32_to_bf16_mlx_qnan_bits(loc_t_f32));
    const bfloat16_t scale_t = as_type<bfloat16_t>(qs_f32_to_bf16_mlx_qnan_bits(applied_scale_t_f32));
    const bfloat16_t scaled = scale_t * sample_t;
    return ((flags & 1u) != 0u) ? (loc_t + scaled) : scaled;
}

#include "qs_erfinv.h"

struct QsRandomParams {
    uint total;
    uint mode; // 0=bits, 1=uniform, 2=normal, 3=randint
    uint dt;   // QsDType
    uint flags;
    float loc;
    float scale;
};

kernel void qs_threefry_gen(
    const device uint* key_buf [[buffer(0)]],
    const device uchar* lo_buf [[buffer(1)]],
    const device uchar* hi_buf [[buffer(2)]],
    device uchar* out          [[buffer(3)]],
    constant QsRandomParams& p [[buffer(4)]],
    uint tid                   [[thread_position_in_grid]]) {
    const uint2 key = uint2(key_buf[0], key_buf[1]);
    if (p.mode == 0u) { // random_bits
        if (tid >= p.total) return;
        const uint per_word=4u >> (p.dt-1u);
        const uint words=p.total/per_word+uint(p.total%per_word!=0);
        const uint word=qs_word(key,tid/per_word,words);
        if (p.dt==1u) out[tid]=uchar(word>>(8*(tid%4)));
        else if (p.dt==2u) reinterpret_cast<device ushort*>(out)[tid]=ushort(word>>(16*(tid%2)));
        else reinterpret_cast<device uint*>(out)[tid]=word;
    } else if (p.mode == 1u) { // uniform
        if (tid >= p.total) return;
        if (p.dt == 10u) {
            reinterpret_cast<device float*>(out)[tid] = qs_uniform_f32(
                key, tid, p.total,
                reinterpret_cast<const device float*>(lo_buf),
                reinterpret_cast<const device float*>(hi_buf),
                p.flags);
        } else if (p.dt == 11u) {
            reinterpret_cast<device bfloat16_t*>(out)[tid] = qs_uniform_narrow<bfloat16_t>(
                key, tid, p.total, float(as_type<bfloat16_t>(ushort(0x3f7fu))),
                reinterpret_cast<const device bfloat16_t*>(lo_buf),
                reinterpret_cast<const device bfloat16_t*>(hi_buf),
                p.flags);
        } else if (p.dt == 9u) {
            reinterpret_cast<device half*>(out)[tid] = qs_uniform_narrow<half>(
                key, tid, p.total, float(as_type<half>(ushort(0x3bffu))),
                reinterpret_cast<const device half*>(lo_buf),
                reinterpret_cast<const device half*>(hi_buf),
                p.flags);
        }
    } else if (p.mode == 2u) { // normal
        if (tid >= p.total) return;
        volatile float u2 = 2.0f * qs_unit(key, tid, p.total);
        const float sample = qs_erfinv(u2 - 0x1.fffffep-1f);
        if (p.dt == 10u) {
            reinterpret_cast<device float*>(out)[tid] = qs_normal_f32(sample, p.loc, p.scale, p.flags);
        } else if (p.dt == 11u) {
            reinterpret_cast<device bfloat16_t*>(out)[tid] = qs_normal_narrow<bfloat16_t>(sample, p.loc, p.scale, p.flags);
        } else {
            reinterpret_cast<device half*>(out)[tid] = qs_normal_narrow<half>(sample, p.loc, p.scale, p.flags);
        }
    } else if (p.mode == 3u) { // randint
        if (tid >= p.total) return;

        const device int* li = reinterpret_cast<const device int*>(lo_buf);
        const device int* hi = reinterpret_cast<const device int*>(hi_buf);
        const int lo = ((p.flags & 1u) != 0u) ? li[0] : li[tid];
        const int hi_v = ((p.flags & 2u) != 0u) ? hi[0] : hi[tid];
        volatile float scaled=(float(hi_v)-float(lo))*qs_unit(key,tid,p.total);
        const int val=hi_v<=lo?lo:clamp(int(floor(scaled+float(lo))),lo,hi_v-1);
        if (p.dt == 7u) (reinterpret_cast<device int*>(out))[tid] = val;
        else if (p.dt == 3u) (reinterpret_cast<device uint*>(out))[tid] = uint(val);
    }
}

struct QsCatParams {
    uint outer;
    uint axis_len;
    uint inner;
    uint is_bf16;
};

// Deterministic Gumbel-max categorical sampling on GPU (returns uint32)
kernel void qs_random_categorical(
    const device uchar* logits_raw [[buffer(0)]],
    const device uint* key_buf     [[buffer(1)]],
    device uint* out               [[buffer(2)]],
    constant QsCatParams& p        [[buffer(3)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]) {
    const uint total_lanes = p.outer * p.inner;
    if (tgid >= total_lanes) return;
    const uint o = tgid / p.inner;
    const uint inn = tgid - o * p.inner;
    const size_t base = size_t(o) * size_t(p.axis_len) * size_t(p.inner) + size_t(inn);
    const size_t stride = size_t(p.inner);
    const uint2 key = uint2(key_buf[0], key_buf[1]);

    threadgroup float tg_val[256];
    threadgroup uint tg_idx[256];
    bool have = false;
    float best_v = -INFINITY;
    uint best_i = 0u;

    for (uint k = tid; k < p.axis_len; k += 256u) {
        const size_t idx = base + size_t(k) * stride;
        const float logit = (p.is_bf16 != 0u)
            ? float((reinterpret_cast<const device bfloat16_t*>(logits_raw))[idx])
            : (reinterpret_cast<const device float*>(logits_raw))[idx];
        const float u = qs_unit(key,uint(idx),p.outer*p.inner*p.axis_len);
        const float gumbel = -metal::precise::log(-metal::precise::log(u));
        const float score = logit + gumbel;
        if (!have || qs_argmax_better_mlx(score, k, best_v, best_i)) {
            have = true;
            best_v = score;
            best_i = k;
        }
    }
    QS_GREEDY_ARGMAX_REDUCE_TG256(have, best_v, best_i, tid, tg_val, tg_idx);
    if (tid == 0u) out[tgid] = (tg_idx[0] == 0xFFFFFFFFu) ? 0u : tg_idx[0];
}

// ---------------------------------------------------------------------------
// 14. Deterministic Gather MM & Gather QMM (MoE reference / fallback paths)
// ---------------------------------------------------------------------------
struct QsGatherMmParams {
    uint M; // total output batch rows
    uint N;
    uint K;
    uint E;
    uint lhs_rows; // number of rows in x
    uint has_lhs_idx; // 0 cyclic, 1 explicit indices, 2 repeat each token for its routes
    uint has_rhs_idx;
    uint transpose_w;
    uint group_size;
    uint bits;
    uint lhs_is_u32;
    uint rhs_is_u32;
};

kernel void qs_gather_mm_bf16(
    const device bfloat16_t* x  [[buffer(0)]],
    const device bfloat16_t* w  [[buffer(1)]], // [E, K, N]
    const device uint* lhs_idx  [[buffer(2)]],
    const device uint* rhs_idx  [[buffer(3)]],
    device bfloat16_t* out      [[buffer(4)]], // [M, N]
    constant QsGatherMmParams& p [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sgi                    [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]) {
    const uint m = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint lk = lane & 7u;
    if (m >= p.M || n >= p.N) return;

    const uint xr = p.has_lhs_idx == 2u ? m / (p.M / p.lhs_rows) : (p.has_lhs_idx != 0u)
        ? qs_read_idx(lhs_idx, m, p.lhs_rows, p.lhs_is_u32)
        : (m % p.lhs_rows);
    const uint e = (p.has_rhs_idx != 0u)
        ? qs_read_idx(rhs_idx, m, p.E, p.rhs_is_u32)
        : (m % p.E);

    const device bfloat16_t* x_row = x + size_t(xr) * size_t(p.K);
    const device bfloat16_t* w_e = w + size_t(e) * size_t(p.K) * size_t(p.N);

    float acc = 0.0f;
    if (p.transpose_w != 0u) {
        const device bfloat16_t* w_row = w_e + size_t(n) * size_t(p.K);
        for (uint k = lk; k < p.K; k += 8u) {
            acc = float(x_row[k]) * float(w_row[k]) + acc;
        }
    } else {
        for (uint k = lk; k < p.K; k += 8u) {
            acc = float(x_row[k]) * float(w_e[size_t(k) * size_t(p.N) + size_t(n)]) + acc;
        }
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (lk == 0u) out[size_t(m) * size_t(p.N) + size_t(n)] = bfloat16_t(acc);
}

kernel void qs_gather_qmm_affine_bf16(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    const device uint* lhs_idx      [[buffer(4)]],
    const device uint* rhs_idx      [[buffer(5)]],
    device bfloat16_t* out          [[buffer(6)]],
    constant QsGatherMmParams& p    [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgi                        [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    const uint m = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint lk = lane & 7u;
    if (m >= p.M || n >= p.N) return;

    const uint xr = p.has_lhs_idx == 2u ? m / (p.M / p.lhs_rows) : (p.has_lhs_idx != 0u)
        ? qs_read_idx(lhs_idx, m, p.lhs_rows, p.lhs_is_u32)
        : (m % p.lhs_rows);
    const uint e = (p.has_rhs_idx != 0u)
        ? qs_read_idx(rhs_idx, m, p.E, p.rhs_is_u32)
        : (m % p.E);

    const uint words_per_row = (p.K * p.bits) >> 5;
    const uint ng = p.K / p.group_size;
    const uint mask = (1u << p.bits) - 1u;

    const device bfloat16_t* x_row = x + size_t(xr) * size_t(p.K);
    const size_t en = size_t(e) * size_t(p.N) + size_t(n);
    const device uint* w_row = w_q + en * size_t(words_per_row);
    const device bfloat16_t* s_row = scales + en * size_t(ng);
    const device bfloat16_t* b_row = biases + en * size_t(ng);

    float acc = 0.0f;
    for (uint k = lk; k < p.K; k += 8u) {
        const uint g = k / p.group_size;
        const uint q = qs_unpack_affine_bits(w_row, k, p.bits, mask);
        const float wv = float(q) * float(s_row[g]) + float(b_row[g]);
        acc = float(x_row[k]) * wv + acc;
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (lk == 0u) out[size_t(m) * size_t(p.N) + size_t(n)] = bfloat16_t(acc);
}

// General affine quantized matmul (transpose_w=true, group_size in {32,64,128}, bits in {2,3,4,5,6,8})
kernel void qs_qmm_affine_gen_bf16(
    const device bfloat16_t* x      [[buffer(0)]],
    const device uint* w_q          [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    device bfloat16_t* out          [[buffer(4)]],
    constant QsGatherMmParams& p    [[buffer(5)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sgi                        [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]) {
    const uint m = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint lk = lane & 7u;
    if (m >= p.M || n >= p.N) return;

    const uint words_per_row = (p.K * p.bits) >> 5;
    const uint ng = p.K / p.group_size;
    const uint mask = (1u << p.bits) - 1u;

    const device bfloat16_t* x_row = x + size_t(m) * size_t(p.K);
    const device uint* w_row = w_q + size_t(n) * size_t(words_per_row);
    const device bfloat16_t* s_row = scales + size_t(n) * size_t(ng);
    const device bfloat16_t* b_row = biases + size_t(n) * size_t(ng);

    float acc = 0.0f;
    for (uint k = lk; k < p.K; k += 8u) {
        const uint g = k / p.group_size;
        const uint q = qs_unpack_affine_bits(w_row, k, p.bits, mask);
        const float wv = float(q) * float(s_row[g]) + float(b_row[g]);
        acc = float(x_row[k]) * wv + acc;
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (lk == 0u) out[size_t(m) * size_t(p.N) + size_t(n)] = bfloat16_t(acc);
}

