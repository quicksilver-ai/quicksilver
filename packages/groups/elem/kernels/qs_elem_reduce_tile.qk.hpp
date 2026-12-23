// SPDX-License-Identifier: Apache-2.0
// quickgroup-elem Slice 3: CopySlice, Tile, Reduce, Argmax, CumSum/Prod/Max Metal kernels.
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

// ---------------------------------------------------------------------------
// 6. Deterministic Axis Reductions, ArgMax, CumSum, CumMax
//    1 threadgroup (256 threads = 8 simdgroups) per (outer, inner) lane.
//    Guaranteed ascending-order reduction -> 100% bit-for-bit deterministic!
// ---------------------------------------------------------------------------
struct QsReduceParams {
    uint outer;
    uint axis_len;
    uint inner;
    uint op; // 0=sum, 1=mean, 2=max, 3=min, 4=logsumexp, 5=all, 6=any, 7=argmax
};

kernel void qs_reduce_axis_bool(
    const device uchar* x      [[buffer(0)]],
    device uchar* out          [[buffer(1)]],
    constant QsReduceParams& p [[buffer(2)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    const uint total_lanes = p.outer * p.inner;
    if (tgid >= total_lanes) return;
    const uint o = tgid / p.inner;
    const uint inn = tgid - o * p.inner;
    const size_t base = size_t(o) * size_t(p.axis_len) * size_t(p.inner) + size_t(inn);
    const size_t stride = size_t(p.inner);
    threadgroup uint sg_buf[8];
    if (p.op == 5u) { // all
        uint v = 1u;
        for (uint k = tid; k < p.axis_len; k += 256u) {
            if (x[base + size_t(k) * stride] == 0u) v = 0u;
        }
        const uint r = simd_min(v);
        if (lane == 0u) sg_buf[sgi] = r;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint g = 1u;
            for (uint i = 0u; i < 8u; ++i) g = min(g, sg_buf[i]);
            out[tgid] = uchar(g);
        }
    } else { // any
        uint v = 0u;
        for (uint k = tid; k < p.axis_len; k += 256u) {
            if (x[base + size_t(k) * stride] != 0u) v = 1u;
        }
        const uint r = simd_max(v);
        if (lane == 0u) sg_buf[sgi] = r;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint g = 0u;
            for (uint i = 0u; i < 8u; ++i) g = max(g, sg_buf[i]);
            out[tgid] = uchar(g);
        }
    }
}

// Deterministic ArgMax returning uint32 (tie-break: lowest index wins!)
kernel void qs_argmax_axis_f32(
    const device float* x      [[buffer(0)]],
    device uint* out           [[buffer(1)]],
    constant QsReduceParams& p [[buffer(2)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]) {
    const uint total_lanes = p.outer * p.inner;
    if (tgid >= total_lanes) return;
    const uint o = tgid / p.inner;
    const uint inn = tgid - o * p.inner;
    const size_t base = size_t(o) * size_t(p.axis_len) * size_t(p.inner) + size_t(inn);
    const size_t stride = size_t(p.inner);

    threadgroup float tg_val[256];
    threadgroup uint tg_idx[256];
    const bool have = (tid < p.axis_len);
    float best_v = -INFINITY;
    uint best_i = tid;
    if (have) {
        best_v = x[base + size_t(tid) * stride];
        qs_u32 max_mag = qs_f32_to_bits(best_v) & 0x7FFFFFFFu;
        for (uint k = tid + 256u; k < p.axis_len; k += 256u) {
            const float v = x[base + size_t(k) * stride];
            const qs_u32 mag = qs_f32_to_bits(v) & 0x7FFFFFFFu;
            if (mag > max_mag) max_mag = mag;
            if (v > best_v) {
                best_v = v;
                best_i = k;
            }
        }
        if (max_mag > 0x7F800000u) {
            best_v = x[base + size_t(tid) * stride];
            best_i = tid;
            for (uint k = tid + 256u; k < p.axis_len; k += 256u) {
                const float v = x[base + size_t(k) * stride];
                if (qs_argmax_better_mlx(v, k, best_v, best_i)) {
                    best_v = v;
                    best_i = k;
                }
            }
        }
    }
    QS_GREEDY_ARGMAX_REDUCE_TG256(have, best_v, best_i, tid, tg_val, tg_idx);
    if (tid == 0u) out[tgid] = (tg_idx[0] == 0xFFFFFFFFu) ? 0u : tg_idx[0];
}

kernel void qs_argmax_axis_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    device uint* out           [[buffer(1)]],
    constant QsReduceParams& p [[buffer(2)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]) {
    const uint total_lanes = p.outer * p.inner;
    if (tgid >= total_lanes) return;
    const uint o = tgid / p.inner;
    const uint inn = tgid - o * p.inner;
    const size_t base = size_t(o) * size_t(p.axis_len) * size_t(p.inner) + size_t(inn);
    const size_t stride = size_t(p.inner);

    threadgroup float tg_val[256];
    threadgroup uint tg_idx[256];
    const bool have = (tid < p.axis_len);
    float best_v = -INFINITY;
    uint best_i = tid;
    if (have) {
        best_v = float(x[base + size_t(tid) * stride]);
        qs_u32 max_mag = qs_f32_to_bits(best_v) & 0x7FFFFFFFu;
        for (uint k = tid + 256u; k < p.axis_len; k += 256u) {
            const float v = float(x[base + size_t(k) * stride]);
            const qs_u32 mag = qs_f32_to_bits(v) & 0x7FFFFFFFu;
            if (mag > max_mag) max_mag = mag;
            if (v > best_v) {
                best_v = v;
                best_i = k;
            }
        }
        if (max_mag > 0x7F800000u) {
            best_v = float(x[base + size_t(tid) * stride]);
            best_i = tid;
            for (uint k = tid + 256u; k < p.axis_len; k += 256u) {
                const float v = float(x[base + size_t(k) * stride]);
                if (qs_argmax_better_mlx(v, k, best_v, best_i)) {
                    best_v = v;
                    best_i = k;
                }
            }
        }
    }
    QS_GREEDY_ARGMAX_REDUCE_TG256(have, best_v, best_i, tid, tg_val, tg_idx);
    if (tid == 0u) out[tgid] = (tg_idx[0] == 0xFFFFFFFFu) ? 0u : tg_idx[0];
}

kernel void qs_argmax_axis_i32(
    const device int* x        [[buffer(0)]],
    device uint* out           [[buffer(1)]],
    constant QsReduceParams& p [[buffer(2)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]) {
    const uint total_lanes = p.outer * p.inner;
    if (tgid >= total_lanes) return;
    const uint o = tgid / p.inner;
    const uint inn = tgid - o * p.inner;
    const size_t base = size_t(o) * size_t(p.axis_len) * size_t(p.inner) + size_t(inn);
    const size_t stride = size_t(p.inner);

    threadgroup int tg_val[256];
    threadgroup uint tg_idx[256];
    int best_v = metal::numeric_limits<int>::min();
    uint best_i = 0xFFFFFFFFu;
    for (uint k = tid; k < p.axis_len; k += 256u) {
        const int v = x[base + size_t(k) * stride];
        if (best_i == 0xFFFFFFFFu || v > best_v || (v == best_v && k < best_i)) {
            best_v = v;
            best_i = k;
        }
    }
    tg_val[tid] = best_v;
    tg_idx[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = 128u; step > 0u; step >>= 1) {
        if (tid < step) {
            const int ov = tg_val[tid + step];
            const uint oi = tg_idx[tid + step];
            if (oi != 0xFFFFFFFFu) {
                if (tg_idx[tid] == 0xFFFFFFFFu || ov > tg_val[tid] || (ov == tg_val[tid] && oi < tg_idx[tid])) {
                    tg_val[tid] = ov;
                    tg_idx[tid] = oi;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) out[tgid] = (tg_idx[0] == 0xFFFFFFFFu) ? 0u : tg_idx[0];
}

// Deterministic CumSum / CumMax / CumProd (1 TG per lane)
struct QsCumParams {
    uint outer;
    uint axis_len;
    uint inner;
    uint flags; // bit0=reverse, bit1=inclusive, bit2=is_max, bit3=is_prod
};

// Matches stock scan.h contiguous_scan (N_READS=4, simd_prefix_exclusive_product) for floating-point cumprod.
inline float qs_simd_prefix_incl_prod(float v) { return simd_prefix_inclusive_product(v); }
inline half qs_simd_prefix_incl_prod(half v) { return simd_prefix_inclusive_product(v); }
inline bfloat16_t qs_simd_prefix_incl_prod(bfloat16_t v) { return bfloat16_t(simd_prefix_inclusive_product(float(v))); }

inline float qs_simd_prefix_excl_prod(float v) { return simd_prefix_exclusive_product(v); }
inline half qs_simd_prefix_excl_prod(half v) { return simd_prefix_exclusive_product(v); }
inline bfloat16_t qs_simd_prefix_excl_prod(bfloat16_t v) { return bfloat16_t(simd_prefix_exclusive_product(float(v))); }

inline float qs_simd_shuffle(float v, ushort lane) { return simd_shuffle(v, lane); }
inline half qs_simd_shuffle(half v, ushort lane) { return simd_shuffle(v, lane); }
inline bfloat16_t qs_simd_shuffle(bfloat16_t v, ushort lane) { return as_type<bfloat16_t>(simd_shuffle(as_type<ushort>(v), lane)); }

inline float qs_simd_shuffle_fill_up(float v, float fill, ushort delta) { return simd_shuffle_and_fill_up(v, fill, delta); }
inline half qs_simd_shuffle_fill_up(half v, half fill, ushort delta) { return simd_shuffle_and_fill_up(v, fill, delta); }
inline bfloat16_t qs_simd_shuffle_fill_up(bfloat16_t v, bfloat16_t fill, ushort delta) {
    return as_type<bfloat16_t>(simd_shuffle_and_fill_up(as_type<ushort>(v), as_type<ushort>(fill), delta));
}

template <typename T>
inline void qs_cumprod_float_contig(
    const device T* x,
    device T* out,
    constant QsCumParams& p,
    threadgroup T* simdgroup_prods,
    uint tgid,
    uint lid,
    uint lsize,
    uint lane,
    uint sgi) {
    if (tgid >= p.outer) return;
    const bool rev = (p.flags & 1u) != 0u;
    const bool incl = (p.flags & 2u) != 0u;
    const size_t base = size_t(tgid) * size_t(p.axis_len);
    const device T* in_row = x + base;
    device T* out_row = out + base;
    const uint simd_groups = lsize / 32u;
    const T ident = T(1.0f);
    T prefix = ident;
    T values[4];

    const uint block_elems = 4u * lsize;
    const uint n_blocks = (p.axis_len + block_elems - 1u) / block_elems;
    for (uint r = 0u; r < n_blocks; ++r) {
        const uint off = r * block_elems + lid * 4u;
        for (uint i = 0u; i < 4u; ++i) {
            const uint pos = off + i;
            if (pos < p.axis_len) {
                const uint src_k = rev ? (p.axis_len - 1u - pos) : pos;
                values[i] = in_row[src_k];
            } else {
                values[i] = ident;
            }
        }
        for (uint i = 1u; i < 4u; ++i) {
            values[i] = values[i] * values[i - 1u];
        }
        const T prev_thread = qs_simd_prefix_excl_prod(values[3]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 31u) {
            simdgroup_prods[sgi] = prev_thread * values[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == 0u) {
            const T sg_in = (lane < simd_groups) ? simdgroup_prods[lane] : ident;
            simdgroup_prods[lane] = qs_simd_prefix_excl_prod(sg_in);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const T sg_prefix = simdgroup_prods[sgi];
        for (uint i = 0u; i < 4u; ++i) {
            values[i] = values[i] * prefix;
            values[i] = values[i] * sg_prefix;
            values[i] = values[i] * prev_thread;
        }
        const uint block_start = r * block_elems;
        const uint block_end = min(block_start + block_elems, p.axis_len);
        if (incl) {
            for (uint i = 0u; i < 4u; ++i) {
                const uint pos = off + i;
                if (pos < p.axis_len) {
                    const uint dst_k = rev ? (p.axis_len - 1u - pos) : pos;
                    out_row[dst_k] = values[i];
                }
            }
        } else {
            if (lid == 0u && block_start < p.axis_len) {
                const uint dst_k = rev ? (p.axis_len - 1u - block_start) : block_start;
                out_row[dst_k] = prefix;
            }
            for (uint i = 0u; i < 4u; ++i) {
                const uint pos = off + i + 1u;
                if (pos < block_end) {
                    const uint dst_k = rev ? (p.axis_len - 1u - pos) : pos;
                    out_row[dst_k] = values[i];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgi == simd_groups - 1u && lane == 31u) {
            simdgroup_prods[0] = values[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix = simdgroup_prods[0];
    }
}

// Matches stock scan.h strided_scan (32-lane simd_prefix_inclusive_product) for floating-point cumprod.
template <typename T>
inline void qs_cumprod_float_strided(
    const device T* x,
    device T* out,
    constant QsCumParams& p,
    uint tgid,
    uint lane) {
    const uint total_lanes = p.outer * p.inner;
    if (tgid >= total_lanes) return;
    const uint o = tgid / p.inner;
    const uint inn = tgid - o * p.inner;
    const size_t base = size_t(o) * size_t(p.axis_len) * size_t(p.inner) + size_t(inn);
    const size_t stride = size_t(p.inner);
    const bool rev = (p.flags & 1u) != 0u;
    const bool incl = (p.flags & 2u) != 0u;
    const T ident = T(1.0f);
    T prefix = ident;

    for (uint j = 0u; j < p.axis_len; j += 32u) {
        const uint pos = j + lane;
        const bool active = pos < p.axis_len;
        const uint k = rev ? (p.axis_len - 1u - pos) : pos;
        T val = active ? x[base + size_t(k) * stride] : ident;
        val = qs_simd_prefix_incl_prod(val);
        val = val * prefix;
        const T total = qs_simd_shuffle(val, 31u);
        if (!incl) {
            val = qs_simd_shuffle_fill_up(val, prefix, 1u);
        }
        prefix = total;
        if (active) {
            out[base + size_t(k) * stride] = val;
        }
    }
}

kernel void qs_cum_axis_f32(
    const device float* x   [[buffer(0)]],
    device float* out       [[buffer(1)]],
    constant QsCumParams& p [[buffer(2)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]],
    uint tg_size            [[threads_per_threadgroup]],
    uint lane               [[thread_index_in_simdgroup]],
    uint sgi                [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[256];
    if ((p.flags & 8u) != 0u) {
        if (p.inner == 1u) {
            qs_cumprod_float_contig<float>(x, out, p, scratch, tgid, tid, tg_size, lane, sgi);
        } else {
            qs_cumprod_float_strided<float>(x, out, p, tgid, lane);
        }
        return;
    }
    const uint total_lanes = p.outer * p.inner;
    if (tgid >= total_lanes) return;
    const uint o = tgid / p.inner;
    const uint inn = tgid - o * p.inner;
    const size_t base = size_t(o) * size_t(p.axis_len) * size_t(p.inner) + size_t(inn);
    const size_t stride = size_t(p.inner);
    const bool rev = (p.flags & 1u) != 0u;
    const bool incl = (p.flags & 2u) != 0u;
    const bool is_max = (p.flags & 4u) != 0u;
    const float ident = is_max ? -INFINITY : 0.0f;

    float carry = ident;

    for (uint blk = 0u; blk < p.axis_len; blk += 256u) {
        const uint idx_in_dir = blk + tid;
        const bool active = idx_in_dir < p.axis_len;
        const uint k = rev ? (p.axis_len - 1u - idx_in_dir) : idx_in_dir;
        const float orig = active ? x[base + size_t(k) * stride] : ident;
        scratch[tid] = orig;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Hillis-Steele inclusive scan inside 256-element block (deterministic)
        for (uint off = 1u; off < 256u; off <<= 1) {
            const float prev = (tid >= off) ? scratch[tid - off] : ident;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid >= off) {
                scratch[tid] = is_max ? qs_fmax_mlx_ge(scratch[tid], prev) : (scratch[tid] + prev);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active) {
            float val;
            if (incl) {
                val = is_max ? qs_fmax_mlx_ge(scratch[tid], carry) : (carry + scratch[tid]);
            } else {
                const float excl_local = (tid == 0u) ? ident : scratch[tid - 1u];
                val = is_max ? qs_fmax_mlx_ge(excl_local, carry) : (carry + excl_local);
            }
            out[base + size_t(k) * stride] = val;
        }
        const float blk_tot = scratch[255];
        carry = is_max ? qs_fmax_mlx_ge(blk_tot, carry) : (carry + blk_tot);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Native bfloat16 cummax combine matching Stock MLX contig_scan_inclusive_max_bfloat16_bfloat16
// AIR instruction-for-instruction (0 fptrunc, canonical 0x7FC0 on NaN, native bfloat >= + select).
inline bfloat16_t qs_fmax_mlx_ge_bf16(bfloat16_t a, bfloat16_t b) {
    const bool na = (as_type<ushort>(a) & 0x7FFFu) > 0x7F80u;
    const bool nb = (as_type<ushort>(b) & 0x7FFFu) > 0x7F80u;
    const bfloat16_t m = (a >= b) ? a : b;
    return (na | nb) ? as_type<bfloat16_t>(ushort(0x7FC0u)) : m;
}

// Dedicated bf16 cummax kernel: native bfloat16 scan (0 runtime float->bfloat fptrunc,
// matching Stock MLX contig_scan_inclusive_max_bfloat16_bfloat16 on all edge values).
kernel void qs_cummax_axis_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    device bfloat16_t* out     [[buffer(1)]],
    constant QsCumParams& p    [[buffer(2)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]) {
    threadgroup bfloat16_t scratch[256];
    const uint total_lanes = p.outer * p.inner;
    if (tgid >= total_lanes) return;
    const uint o = tgid / p.inner;
    const uint inn = tgid - o * p.inner;
    const size_t base = size_t(o) * size_t(p.axis_len) * size_t(p.inner) + size_t(inn);
    const size_t stride = size_t(p.inner);
    const bool rev = (p.flags & 1u) != 0u;
    const bool incl = (p.flags & 2u) != 0u;
    const bfloat16_t ident = as_type<bfloat16_t>(ushort(0xFF80u)); // -inf

    bfloat16_t carry = ident;

    for (uint blk = 0u; blk < p.axis_len; blk += 256u) {
        const uint idx_in_dir = blk + tid;
        const bool active = idx_in_dir < p.axis_len;
        const uint k = rev ? (p.axis_len - 1u - idx_in_dir) : idx_in_dir;
        scratch[tid] = active ? x[base + size_t(k) * stride] : ident;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint off = 1u; off < 256u; off <<= 1) {
            const bfloat16_t prev = (tid >= off) ? scratch[tid - off] : ident;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid >= off) {
                scratch[tid] = qs_fmax_mlx_ge_bf16(scratch[tid], prev);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active) {
            bfloat16_t val;
            if (incl) {
                val = qs_fmax_mlx_ge_bf16(scratch[tid], carry);
            } else {
                const bfloat16_t excl_local = (tid == 0u) ? ident : scratch[tid - 1u];
                val = qs_fmax_mlx_ge_bf16(excl_local, carry);
            }
            out[base + size_t(k) * stride] = val;
        }
        carry = qs_fmax_mlx_ge_bf16(scratch[255], carry);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Float-accumulating bf16 cumsum / cumprod (matching Stock MLX contig_scan_inclusive_{sum,prod}_bfloat16_bfloat16).
kernel void qs_cum_axis_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    device bfloat16_t* out     [[buffer(1)]],
    constant QsCumParams& p    [[buffer(2)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scratch[256];
    threadgroup bfloat16_t sg_bf16[32];
    if ((p.flags & 8u) != 0u) {
        if (p.inner == 1u) {
            qs_cumprod_float_contig<bfloat16_t>(x, out, p, sg_bf16, tgid, tid, tg_size, lane, sgi);
        } else {
            qs_cumprod_float_strided<bfloat16_t>(x, out, p, tgid, lane);
        }
        return;
    }
    const uint total_lanes = p.outer * p.inner;
    if (tgid >= total_lanes) return;
    const uint o = tgid / p.inner;
    const uint inn = tgid - o * p.inner;
    const size_t base = size_t(o) * size_t(p.axis_len) * size_t(p.inner) + size_t(inn);
    const size_t stride = size_t(p.inner);
    const bool rev = (p.flags & 1u) != 0u;
    const bool incl = (p.flags & 2u) != 0u;

    float carry = 0.0f;

    for (uint blk = 0u; blk < p.axis_len; blk += 256u) {
        const uint idx_in_dir = blk + tid;
        const bool active = idx_in_dir < p.axis_len;
        const uint k = rev ? (p.axis_len - 1u - idx_in_dir) : idx_in_dir;
        scratch[tid] = active ? float(x[base + size_t(k) * stride]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint off = 1u; off < 256u; off <<= 1) {
            const float prev = (tid >= off) ? scratch[tid - off] : 0.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid >= off) {
                scratch[tid] = scratch[tid] + prev;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active) {
            float val;
            if (incl) {
                val = carry + scratch[tid];
            } else {
                const float excl_local = (tid == 0u) ? 0.0f : scratch[tid - 1u];
                val = carry + excl_local;
            }
            out[base + size_t(k) * stride] = bfloat16_t(val);
        }
        carry = carry + scratch[255];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qs_cum_axis_f16(
    const device half* x       [[buffer(0)]],
    device half* out           [[buffer(1)]],
    constant QsCumParams& p    [[buffer(2)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    threadgroup half sg_f16[32];
    if (p.inner == 1u) {
        qs_cumprod_float_contig<half>(x, out, p, sg_f16, tgid, tid, tg_size, lane, sgi);
    } else {
        qs_cumprod_float_strided<half>(x, out, p, tgid, lane);
    }
}

kernel void qs_cum_axis_i32(
    const device int* x     [[buffer(0)]],
    device int* out         [[buffer(1)]],
    constant QsCumParams& p [[buffer(2)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]]) {
    const uint total_lanes = p.outer * p.inner;
    if (tgid >= total_lanes) return;
    const uint o = tgid / p.inner;
    const uint inn = tgid - o * p.inner;
    const size_t base = size_t(o) * size_t(p.axis_len) * size_t(p.inner) + size_t(inn);
    const size_t stride = size_t(p.inner);
    const bool rev = (p.flags & 1u) != 0u;
    const bool incl = (p.flags & 2u) != 0u;
    const bool is_max = (p.flags & 4u) != 0u;
    const bool is_prod = (p.flags & 8u) != 0u;
    const int ident = is_prod ? 1 : (is_max ? metal::numeric_limits<int>::min() : 0);

    threadgroup int scratch[256];
    int carry = ident;

    for (uint blk = 0u; blk < p.axis_len; blk += 256u) {
        const uint idx_in_dir = blk + tid;
        const bool active = idx_in_dir < p.axis_len;
        const uint k = rev ? (p.axis_len - 1u - idx_in_dir) : idx_in_dir;
        scratch[tid] = active ? x[base + size_t(k) * stride] : ident;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint off = 1u; off < 256u; off <<= 1) {
            const int prev = (tid >= off) ? scratch[tid - off] : ident;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid >= off) {
                scratch[tid] = is_prod ? int(uint(scratch[tid]) * uint(prev))
                             : (is_max ? max(scratch[tid], prev) : int(uint(scratch[tid]) + uint(prev)));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active) {
            int val;
            if (incl) {
                val = is_prod ? int(uint(carry) * uint(scratch[tid]))
                    : (is_max ? max(carry, scratch[tid]) : int(uint(carry) + uint(scratch[tid])));
            } else {
                const int excl_local = (tid == 0u) ? ident : scratch[tid - 1u];
                val = is_prod ? int(uint(carry) * uint(excl_local))
                    : (is_max ? max(carry, excl_local) : int(uint(carry) + uint(excl_local)));
            }
            out[base + size_t(k) * stride] = val;
        }
        carry = is_prod ? int(uint(carry) * uint(scratch[255]))
              : (is_max ? max(carry, scratch[255]) : int(uint(carry) + uint(scratch[255])));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

inline uint64_t qs_u64_combine(uint64_t a, uint64_t b, bool is_prod, bool is_max, bool is_signed) {
    if (is_prod) return a * b;
    if (is_max) return is_signed ? uint64_t(max(int64_t(a), int64_t(b))) : max(a, b);
    return a + b;
}

kernel void qs_cum_axis_u64(
    const device uint64_t* x [[buffer(0)]],
    device uint64_t* out     [[buffer(1)]],
    constant QsCumParams& p  [[buffer(2)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]]) {
    const uint total_lanes = p.outer * p.inner;
    if (tgid >= total_lanes) return;
    const uint o = tgid / p.inner;
    const uint inn = tgid - o * p.inner;
    const size_t base = size_t(o) * size_t(p.axis_len) * size_t(p.inner) + size_t(inn);
    const size_t stride = size_t(p.inner);
    const bool rev = (p.flags & 1u) != 0u;
    const bool incl = (p.flags & 2u) != 0u;
    const bool is_max = (p.flags & 4u) != 0u;
    const bool is_prod = (p.flags & 8u) != 0u;
    const bool is_signed = (p.flags & 16u) != 0u;
    const uint64_t ident = is_prod ? 1ul : (is_max ? (is_signed ? 0x8000000000000000ul : 0ul) : 0ul);

    threadgroup uint64_t scratch[256];
    uint64_t carry = ident;

    for (uint blk = 0u; blk < p.axis_len; blk += 256u) {
        const uint idx_in_dir = blk + tid;
        const bool active = idx_in_dir < p.axis_len;
        const uint k = rev ? (p.axis_len - 1u - idx_in_dir) : idx_in_dir;
        scratch[tid] = active ? x[base + size_t(k) * stride] : ident;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint off = 1u; off < 256u; off <<= 1) {
            const uint64_t prev = (tid >= off) ? scratch[tid - off] : ident;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid >= off) {
                scratch[tid] = qs_u64_combine(scratch[tid], prev, is_prod, is_max, is_signed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active) {
            uint64_t val;
            if (incl) {
                val = qs_u64_combine(carry, scratch[tid], is_prod, is_max, is_signed);
            } else {
                const uint64_t excl_local = (tid == 0u) ? ident : scratch[tid - 1u];
                val = qs_u64_combine(carry, excl_local, is_prod, is_max, is_signed);
            }
            out[base + size_t(k) * stride] = val;
        }
        carry = qs_u64_combine(carry, scratch[255], is_prod, is_max, is_signed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qs_reduce_axis_u32(
    const device uint* x       [[buffer(0)]],
    device uint* out           [[buffer(1)]],
    constant QsReduceParams& p [[buffer(2)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]],
    uint sgi                   [[simdgroup_index_in_threadgroup]]) {
    const uint total_lanes = p.outer * p.inner;
    if (tgid >= total_lanes) return;
    const uint o = tgid / p.inner;
    const uint inn = tgid - o * p.inner;
    const size_t base = size_t(o) * size_t(p.axis_len) * size_t(p.inner) + size_t(inn);
    const size_t stride = size_t(p.inner);
    threadgroup uint sg_buf[8];
    if (p.op == 0u) {
        uint acc = 0u;
        for (uint k = tid; k < p.axis_len; k += 256u) acc += x[base + size_t(k) * stride];
        const uint s = simd_sum(acc);
        if (lane == 0u) sg_buf[sgi] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint tot = 0u;
            for (uint i = 0u; i < 8u; ++i) tot += sg_buf[i];
            out[tgid] = tot;
        }
    } else if (p.op == 2u) {
        uint m = 0u;
        for (uint k = tid; k < p.axis_len; k += 256u) m = max(m, x[base + size_t(k) * stride]);
        const uint sm = simd_max(m);
        if (lane == 0u) sg_buf[sgi] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint gm = sg_buf[0];
            for (uint i = 1u; i < 8u; ++i) gm = max(gm, sg_buf[i]);
            out[tgid] = gm;
        }
    } else if (p.op == 3u) {
        uint m = 0xFFFFFFFFu;
        for (uint k = tid; k < p.axis_len; k += 256u) m = min(m, x[base + size_t(k) * stride]);
        const uint sm = simd_min(m);
        if (lane == 0u) sg_buf[sgi] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint gm = sg_buf[0];
            for (uint i = 1u; i < 8u; ++i) gm = min(gm, sg_buf[i]);
            out[tgid] = gm;
        }
    }
}

kernel void qs_reduce_axis_i64(
    const device int64_t* x    [[buffer(0)]],
    device int64_t* out        [[buffer(1)]],
    constant QsReduceParams& p [[buffer(2)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]) {
    const uint total_lanes = p.outer * p.inner;
    if (tgid >= total_lanes) return;
    const uint o = tgid / p.inner;
    const uint inn = tgid - o * p.inner;
    const size_t base = size_t(o) * size_t(p.axis_len) * size_t(p.inner) + size_t(inn);
    const size_t stride = size_t(p.inner);
    threadgroup int64_t tg_buf[256];
    if (p.op == 0u) {
        int64_t acc = 0;
        for (uint k = tid; k < p.axis_len; k += 256u) acc += x[base + size_t(k) * stride];
        tg_buf[tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) tg_buf[tid] += tg_buf[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) out[tgid] = tg_buf[0];
    } else if (p.op == 2u) {
        int64_t m = (-9223372036854775807L - 1L);
        for (uint k = tid; k < p.axis_len; k += 256u) {
            const int64_t v = x[base + size_t(k) * stride];
            if (v > m) m = v;
        }
        tg_buf[tid] = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s && tg_buf[tid + s] > tg_buf[tid]) tg_buf[tid] = tg_buf[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) out[tgid] = tg_buf[0];
    } else if (p.op == 3u) {
        int64_t m = 9223372036854775807L;
        for (uint k = tid; k < p.axis_len; k += 256u) {
            const int64_t v = x[base + size_t(k) * stride];
            if (v < m) m = v;
        }
        tg_buf[tid] = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s && tg_buf[tid + s] < tg_buf[tid]) tg_buf[tid] = tg_buf[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) out[tgid] = tg_buf[0];
    }
}

kernel void qs_reduce_axis_u64(
    const device uint64_t* x   [[buffer(0)]],
    device uint64_t* out       [[buffer(1)]],
    constant QsReduceParams& p [[buffer(2)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]) {
    const uint total_lanes = p.outer * p.inner;
    if (tgid >= total_lanes) return;
    const uint o = tgid / p.inner;
    const uint inn = tgid - o * p.inner;
    const size_t base = size_t(o) * size_t(p.axis_len) * size_t(p.inner) + size_t(inn);
    const size_t stride = size_t(p.inner);
    threadgroup uint64_t tg_buf[256];
    if (p.op == 0u) {
        uint64_t acc = 0ul;
        for (uint k = tid; k < p.axis_len; k += 256u) acc += x[base + size_t(k) * stride];
        tg_buf[tid] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s) tg_buf[tid] += tg_buf[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) out[tgid] = tg_buf[0];
    } else if (p.op == 2u) {
        uint64_t m = 0ul;
        for (uint k = tid; k < p.axis_len; k += 256u) {
            const uint64_t v = x[base + size_t(k) * stride];
            if (v > m) m = v;
        }
        tg_buf[tid] = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s && tg_buf[tid + s] > tg_buf[tid]) tg_buf[tid] = tg_buf[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) out[tgid] = tg_buf[0];
    } else if (p.op == 3u) {
        uint64_t m = 0xFFFFFFFFFFFFFFFFul;
        for (uint k = tid; k < p.axis_len; k += 256u) {
            const uint64_t v = x[base + size_t(k) * stride];
            if (v < m) m = v;
        }
        tg_buf[tid] = m;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 128u; s > 0u; s >>= 1u) {
            if (tid < s && tg_buf[tid + s] < tg_buf[tid]) tg_buf[tid] = tg_buf[tid + s];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (tid == 0u) out[tgid] = tg_buf[0];
    }
}

