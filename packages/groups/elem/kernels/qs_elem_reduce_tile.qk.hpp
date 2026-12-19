// SPDX-License-Identifier: Apache-2.0
// quickgroup-elem Slice 3: CopySlice, Tile, Reduce, Argmax, Softmax, CumSum/Prod/Max Metal kernels.
// Moved verbatim from src/metal/qs_elem_ops.metal.
#include <metal_stdlib>
#include <metal_math>

using namespace metal;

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
// 6. Deterministic Axis Reductions, Softmax, ArgMax, CumSum, CumMax
//    1 threadgroup (256 threads = 8 simdgroups) per (outer, inner) lane.
//    Guaranteed ascending-order reduction -> 100% bit-for-bit deterministic!
// ---------------------------------------------------------------------------
struct QsReduceParams {
    uint outer;
    uint axis_len;
    uint inner;
    uint op; // 0=sum, 1=mean, 2=max, 3=min, 4=logsumexp, 5=all, 6=any, 7=argmax
};

kernel void qs_elem_reduce_axis_f32(
    const device float* x      [[buffer(0)]],
    device float* out          [[buffer(1)]],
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

    threadgroup float sg_buf[8];
    if (p.op == 0u || p.op == 1u) {
        float acc = 0.0f;
        for (uint k = tid; k < p.axis_len; k += 256u) acc += x[base + size_t(k) * stride];
        const float s = simd_sum(acc);
        if (lane == 0u) sg_buf[sgi] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint i = 0u; i < 8u; ++i) tot += sg_buf[i];
            out[tgid] = (p.op == 1u) ? (tot / float(p.axis_len)) : tot;
        }
    } else if (p.op == 2u || p.op == 4u) {
        float m = -INFINITY;
        for (uint k = tid; k < p.axis_len; k += 256u) m = metal::fmax(m, x[base + size_t(k) * stride]);
        const float sm = simd_max(m);
        if (lane == 0u) sg_buf[sgi] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gm = sg_buf[0];
            for (uint i = 1u; i < 8u; ++i) gm = metal::fmax(gm, sg_buf[i]);
            sg_buf[0] = gm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float max_v = sg_buf[0];
        if (p.op == 2u) {
            if (tid == 0u) out[tgid] = max_v;
        } else {
            float acc = 0.0f;
            for (uint k = tid; k < p.axis_len; k += 256u) {
                acc += metal::isinf(max_v) ? 0.0f : metal::exp(x[base + size_t(k) * stride] - max_v);
            }
            const float s = simd_sum(acc);
            if (lane == 0u) sg_buf[sgi] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = 0.0f;
                for (uint i = 0u; i < 8u; ++i) tot += sg_buf[i];
                out[tgid] = metal::isinf(max_v) ? max_v : (max_v + metal::log(tot));
            }
        }
    } else if (p.op == 3u) {
        float m = INFINITY;
        for (uint k = tid; k < p.axis_len; k += 256u) m = metal::fmin(m, x[base + size_t(k) * stride]);
        const float sm = simd_min(m);
        if (lane == 0u) sg_buf[sgi] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gm = sg_buf[0];
            for (uint i = 1u; i < 8u; ++i) gm = metal::fmin(gm, sg_buf[i]);
            out[tgid] = gm;
        }
    }
}

kernel void qs_elem_reduce_axis_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    device bfloat16_t* out     [[buffer(1)]],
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

    threadgroup float sg_buf[8];
    if (p.op == 0u || p.op == 1u) {
        float acc = 0.0f;
        for (uint k = tid; k < p.axis_len; k += 256u) acc += float(x[base + size_t(k) * stride]);
        const float s = simd_sum(acc);
        if (lane == 0u) sg_buf[sgi] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float tot = 0.0f;
            for (uint i = 0u; i < 8u; ++i) tot += sg_buf[i];
            out[tgid] = bfloat16_t((p.op == 1u) ? (tot / float(p.axis_len)) : tot);
        }
    } else if (p.op == 2u || p.op == 4u) {
        float m = -INFINITY;
        for (uint k = tid; k < p.axis_len; k += 256u) m = metal::fmax(m, float(x[base + size_t(k) * stride]));
        const float sm = simd_max(m);
        if (lane == 0u) sg_buf[sgi] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gm = sg_buf[0];
            for (uint i = 1u; i < 8u; ++i) gm = metal::fmax(gm, sg_buf[i]);
            sg_buf[0] = gm;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float max_v = sg_buf[0];
        if (p.op == 2u) {
            if (tid == 0u) out[tgid] = bfloat16_t(max_v);
        } else {
            float acc = 0.0f;
            for (uint k = tid; k < p.axis_len; k += 256u) {
                acc += metal::isinf(max_v) ? 0.0f : metal::exp(float(x[base + size_t(k) * stride]) - max_v);
            }
            const float s = simd_sum(acc);
            if (lane == 0u) sg_buf[sgi] = s;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float tot = 0.0f;
                for (uint i = 0u; i < 8u; ++i) tot += sg_buf[i];
                out[tgid] = bfloat16_t(metal::isinf(max_v) ? max_v : (max_v + metal::log(tot)));
            }
        }
    } else if (p.op == 3u) {
        float m = INFINITY;
        for (uint k = tid; k < p.axis_len; k += 256u) m = metal::fmin(m, float(x[base + size_t(k) * stride]));
        const float sm = simd_min(m);
        if (lane == 0u) sg_buf[sgi] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gm = sg_buf[0];
            for (uint i = 1u; i < 8u; ++i) gm = metal::fmin(gm, sg_buf[i]);
            out[tgid] = bfloat16_t(gm);
        }
    }
}

kernel void qs_elem_reduce_axis_i32(
    const device int* x        [[buffer(0)]],
    device int* out            [[buffer(1)]],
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
    threadgroup int sg_buf[8];
    if (p.op == 0u) {
        int acc = 0;
        for (uint k = tid; k < p.axis_len; k += 256u) acc += x[base + size_t(k) * stride];
        const int s = simd_sum(acc);
        if (lane == 0u) sg_buf[sgi] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int tot = 0;
            for (uint i = 0u; i < 8u; ++i) tot += sg_buf[i];
            out[tgid] = tot;
        }
    } else if (p.op == 2u) {
        int m = metal::numeric_limits<int>::min();
        for (uint k = tid; k < p.axis_len; k += 256u) m = max(m, x[base + size_t(k) * stride]);
        const int sm = simd_max(m);
        if (lane == 0u) sg_buf[sgi] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int gm = sg_buf[0];
            for (uint i = 1u; i < 8u; ++i) gm = max(gm, sg_buf[i]);
            out[tgid] = gm;
        }
    } else if (p.op == 3u) {
        int m = metal::numeric_limits<int>::max();
        for (uint k = tid; k < p.axis_len; k += 256u) m = min(m, x[base + size_t(k) * stride]);
        const int sm = simd_min(m);
        if (lane == 0u) sg_buf[sgi] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            int gm = sg_buf[0];
            for (uint i = 1u; i < 8u; ++i) gm = min(gm, sg_buf[i]);
            out[tgid] = gm;
        }
    }
}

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
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint k = tid; k < p.axis_len; k += 256u) {
        const float v = x[base + size_t(k) * stride];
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
            const float ov = tg_val[tid + step];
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
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint k = tid; k < p.axis_len; k += 256u) {
        const float v = float(x[base + size_t(k) * stride]);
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
            const float ov = tg_val[tid + step];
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

// Deterministic Softmax along any axis
struct QsSoftmaxParams {
    uint outer;
    uint axis_len;
    uint inner;
    uint _pad;
};

kernel void qs_elem_softmax_axis_f32(
    const device float* x       [[buffer(0)]],
    device float* out           [[buffer(1)]],
    constant QsSoftmaxParams& p [[buffer(2)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sgi                    [[simdgroup_index_in_threadgroup]]) {
    const uint total_lanes = p.outer * p.inner;
    if (tgid >= total_lanes) return;
    const uint o = tgid / p.inner;
    const uint inn = tgid - o * p.inner;
    const size_t base = size_t(o) * size_t(p.axis_len) * size_t(p.inner) + size_t(inn);
    const size_t stride = size_t(p.inner);
    threadgroup float sg_buf[8];

    float m = -INFINITY;
    for (uint k = tid; k < p.axis_len; k += 256u) m = metal::fmax(m, x[base + size_t(k) * stride]);
    const float sm = simd_max(m);
    if (lane == 0u) sg_buf[sgi] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gm = sg_buf[0];
        for (uint i = 1u; i < 8u; ++i) gm = metal::fmax(gm, sg_buf[i]);
        sg_buf[0] = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float max_v = sg_buf[0];

    float acc = 0.0f;
    for (uint k = tid; k < p.axis_len; k += 256u) {
        acc += metal::exp(x[base + size_t(k) * stride] - max_v);
    }
    const float s = simd_sum(acc);
    if (lane == 0u) sg_buf[sgi] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0u; i < 8u; ++i) tot += sg_buf[i];
        sg_buf[0] = 1.0f / tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sum = sg_buf[0];

    for (uint k = tid; k < p.axis_len; k += 256u) {
        const size_t idx = base + size_t(k) * stride;
        out[idx] = metal::exp(x[idx] - max_v) * inv_sum;
    }
}

kernel void qs_elem_softmax_axis_bf16(
    const device bfloat16_t* x  [[buffer(0)]],
    device bfloat16_t* out      [[buffer(1)]],
    constant QsSoftmaxParams& p [[buffer(2)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]],
    uint sgi                    [[simdgroup_index_in_threadgroup]]) {
    const uint total_lanes = p.outer * p.inner;
    if (tgid >= total_lanes) return;
    const uint o = tgid / p.inner;
    const uint inn = tgid - o * p.inner;
    const size_t base = size_t(o) * size_t(p.axis_len) * size_t(p.inner) + size_t(inn);
    const size_t stride = size_t(p.inner);
    threadgroup float sg_buf[8];

    float m = -INFINITY;
    for (uint k = tid; k < p.axis_len; k += 256u) m = metal::fmax(m, float(x[base + size_t(k) * stride]));
    const float sm = simd_max(m);
    if (lane == 0u) sg_buf[sgi] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gm = sg_buf[0];
        for (uint i = 1u; i < 8u; ++i) gm = metal::fmax(gm, sg_buf[i]);
        sg_buf[0] = gm;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float max_v = sg_buf[0];

    float acc = 0.0f;
    for (uint k = tid; k < p.axis_len; k += 256u) {
        acc += metal::exp(float(x[base + size_t(k) * stride]) - max_v);
    }
    const float s = simd_sum(acc);
    if (lane == 0u) sg_buf[sgi] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0u; i < 8u; ++i) tot += sg_buf[i];
        sg_buf[0] = 1.0f / tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sum = sg_buf[0];

    for (uint k = tid; k < p.axis_len; k += 256u) {
        const size_t idx = base + size_t(k) * stride;
        out[idx] = bfloat16_t(metal::exp(float(x[idx]) - max_v) * inv_sum);
    }
}

// Deterministic CumSum / CumMax (1 TG = 256 threads per (outer, inner) lane, chunked parallel prefix scan)
struct QsCumParams {
    uint outer;
    uint axis_len;
    uint inner;
    uint flags; // bit0=reverse, bit1=inclusive, bit2=is_max
};

kernel void qs_cum_axis_f32(
    const device float* x   [[buffer(0)]],
    device float* out       [[buffer(1)]],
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
    const float ident = is_max ? -INFINITY : 0.0f;

    threadgroup float scratch[256];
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
                scratch[tid] = is_max ? metal::fmax(scratch[tid], prev) : (scratch[tid] + prev);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active) {
            float val;
            if (incl) {
                val = is_max ? metal::fmax(carry, scratch[tid]) : (carry + scratch[tid]);
            } else {
                const float excl_local = (tid == 0u) ? ident : scratch[tid - 1u];
                val = is_max ? metal::fmax(carry, excl_local) : (carry + excl_local);
            }
            out[base + size_t(k) * stride] = val;
        }
        const float blk_tot = scratch[255];
        carry = is_max ? metal::fmax(carry, blk_tot) : (carry + blk_tot);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void qs_cum_axis_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    device bfloat16_t* out     [[buffer(1)]],
    constant QsCumParams& p    [[buffer(2)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]]) {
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

    threadgroup float scratch[256];
    float carry = ident;

    for (uint blk = 0u; blk < p.axis_len; blk += 256u) {
        const uint idx_in_dir = blk + tid;
        const bool active = idx_in_dir < p.axis_len;
        const uint k = rev ? (p.axis_len - 1u - idx_in_dir) : idx_in_dir;
        scratch[tid] = active ? float(x[base + size_t(k) * stride]) : ident;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint off = 1u; off < 256u; off <<= 1) {
            const float prev = (tid >= off) ? scratch[tid - off] : ident;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid >= off) {
                scratch[tid] = is_max ? metal::fmax(scratch[tid], prev) : (scratch[tid] + prev);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active) {
            float val;
            if (incl) {
                val = is_max ? metal::fmax(carry, scratch[tid]) : (carry + scratch[tid]);
            } else {
                const float excl_local = (tid == 0u) ? ident : scratch[tid - 1u];
                val = is_max ? metal::fmax(carry, excl_local) : (carry + excl_local);
            }
            out[base + size_t(k) * stride] = bfloat16_t(val);
        }
        carry = is_max ? metal::fmax(carry, scratch[255]) : (carry + scratch[255]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
    const int ident = is_max ? metal::numeric_limits<int>::min() : 0;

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
                scratch[tid] = is_max ? max(scratch[tid], prev) : (scratch[tid] + prev);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active) {
            int val;
            if (incl) {
                val = is_max ? max(carry, scratch[tid]) : (carry + scratch[tid]);
            } else {
                const int excl_local = (tid == 0u) ? ident : scratch[tid - 1u];
                val = is_max ? max(carry, excl_local) : (carry + excl_local);
            }
            out[base + size_t(k) * stride] = val;
        }
        carry = is_max ? max(carry, scratch[255]) : (carry + scratch[255]);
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

