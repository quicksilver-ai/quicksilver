// Quicksilver Complete Elementwise, Reduction, Sort, PRNG, Quant, Conv1D, RoPE,
// GatherMM, and Masked SDPA Metal Kernels.
// 100% deterministic (ZERO float atomics, deterministic reduction order).
// Compatible with Apple7 (M1) through Apple10 (M5 Ultra) Metal 3.2 / 4.0.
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

// Deterministic Put Along Axis: 1 thread per (outer, inner) lane processes k = 0..idx_axis-1 in order.
kernel void qs_put_along_u8(const device uint* idx [[buffer(0)]], const device uchar* vals [[buffer(1)]], device uchar* out [[buffer(2)]], constant QsAlongAxisParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    const uint lanes = p.outer * p.inner;
    if (tid >= lanes) return;
    const uint o = tid / p.inner;
    const uint inn = tid - o * p.inner;
    for (uint k = 0u; k < p.idx_axis; ++k) {
        const size_t i_off = (size_t(o) * size_t(p.idx_axis) + size_t(k)) * size_t(p.inner) + size_t(inn);
        const uint ax = qs_read_idx(idx, uint(i_off), p.src_axis, p.idx_is_u32);
        const size_t o_off = (size_t(o) * size_t(p.src_axis) + size_t(ax)) * size_t(p.inner) + size_t(inn);
        out[o_off] = (p.val_is_scalar != 0u) ? vals[0] : vals[i_off];
    }
}
kernel void qs_put_along_u16(const device uint* idx [[buffer(0)]], const device ushort* vals [[buffer(1)]], device ushort* out [[buffer(2)]], constant QsAlongAxisParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    const uint lanes = p.outer * p.inner;
    if (tid >= lanes) return;
    const uint o = tid / p.inner;
    const uint inn = tid - o * p.inner;
    for (uint k = 0u; k < p.idx_axis; ++k) {
        const size_t i_off = (size_t(o) * size_t(p.idx_axis) + size_t(k)) * size_t(p.inner) + size_t(inn);
        const uint ax = qs_read_idx(idx, uint(i_off), p.src_axis, p.idx_is_u32);
        const size_t o_off = (size_t(o) * size_t(p.src_axis) + size_t(ax)) * size_t(p.inner) + size_t(inn);
        out[o_off] = (p.val_is_scalar != 0u) ? vals[0] : vals[i_off];
    }
}
kernel void qs_put_along_u32(const device uint* idx [[buffer(0)]], const device uint* vals [[buffer(1)]], device uint* out [[buffer(2)]], constant QsAlongAxisParams& p [[buffer(3)]], uint tid [[thread_position_in_grid]]) {
    const uint lanes = p.outer * p.inner;
    if (tid >= lanes) return;
    const uint o = tid / p.inner;
    const uint inn = tid - o * p.inner;
    for (uint k = 0u; k < p.idx_axis; ++k) {
        const size_t i_off = (size_t(o) * size_t(p.idx_axis) + size_t(k)) * size_t(p.inner) + size_t(inn);
        const uint ax = qs_read_idx(idx, uint(i_off), p.src_axis, p.idx_is_u32);
        const size_t o_off = (size_t(o) * size_t(p.src_axis) + size_t(ax)) * size_t(p.inner) + size_t(inn);
        out[o_off] = (p.val_is_scalar != 0u) ? vals[0] : vals[i_off];
    }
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
//    Order-preserving uint32 key encoding handles f32/bf16/f16/i32/u32 identically!
// ---------------------------------------------------------------------------
inline uint qs_float_to_sort_key(float v) {
    if (metal::isnan(v)) return 0xFFFFFFFFu;
    const uint u = as_type<uint>(v);
    const uint mask = ((u & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

inline uint qs_i32_to_sort_key(int v) {
    return as_type<uint>(v) ^ 0x80000000u;
}

struct QsBitonicParams {
    uint n_rows;
    uint n;
    uint p2;
    uint j;
    uint k;
    uint dtype; // 0=f32, 1=bf16, 2=f16, 3=i32, 4=u32
};

inline uint qs_load_sort_key(const device uchar* src, size_t idx, uint dtype) {
    switch (dtype) {
        case 0u: return qs_float_to_sort_key((reinterpret_cast<const device float*>(src))[idx]);
        case 1u: return qs_float_to_sort_key(float((reinterpret_cast<const device bfloat16_t*>(src))[idx]));
        case 2u: return qs_float_to_sort_key(float((reinterpret_cast<const device half*>(src))[idx]));
        case 3u: return qs_i32_to_sort_key((reinterpret_cast<const device int*>(src))[idx]);
        case 4u: return (reinterpret_cast<const device uint*>(src))[idx];
        default: return 0u;
    }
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
            s_key[i] = qs_load_sort_key(src, row_base + size_t(i), p.dtype);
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
        keys[dst_off] = qs_load_sort_key(src, size_t(row) * size_t(p.n) + size_t(col), p.dtype);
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

// ---------------------------------------------------------------------------
// 9. Affine Quantize & Dequantize (exact MLX bit-for-bit affine format)
//    group_size in {32, 64, 128}, bits in {2, 4, 8}.
// ---------------------------------------------------------------------------
struct QsQuantParams {
    uint rows;
    uint K;
    uint group_size;
    uint bits;
};

kernel void qs_quantize_affine_bf16(
    const device bfloat16_t* w [[buffer(0)]],
    device uint* w_q           [[buffer(1)]],
    device bfloat16_t* scales  [[buffer(2)]],
    device bfloat16_t* biases  [[buffer(3)]],
    constant QsQuantParams& p  [[buffer(4)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    const uint ng = p.K / p.group_size;
    const uint g = gid.x;
    const uint r = gid.y;
    if (r >= p.rows || g >= ng) return;

    const size_t w_base = size_t(r) * size_t(p.K) + size_t(g) * size_t(p.group_size);
    float w_min = INFINITY;
    float w_max = -INFINITY;
    for (uint i = 0u; i < p.group_size; ++i) {
        const float v = float(w[w_base + i]);
        w_min = metal::fmin(w_min, v);
        w_max = metal::fmax(w_max, v);
    }

    const float n_bins = float((1u << p.bits) - 1u);
    constexpr float eps = 1e-7f;
    float scale;
    float bias;
    if (p.bits == 1u) {
        scale = metal::max(w_max - w_min, eps);
        bias = w_min;
    } else {
        // Match Stock MLX affine_quantize (quantized.h): snap 0.0f onto the
        // integer grid, anchor at the dominant outlier edge, and quantize with
        // FP32 scale/bias using round-half-away-from-zero before storing BF16.
        scale = metal::max((w_max - w_min) / n_bins, eps);
        const bool side = metal::abs(w_min) > metal::abs(w_max);
        scale = side ? scale : -scale;
        const float edge = side ? w_min : w_max;
        const float q0 = metal::round(edge / scale);
        const bool at_zero = (q0 == 0.0f);
        scale = at_zero ? scale : (edge / q0);
        bias = at_zero ? 0.0f : edge;
    }

    const size_t sb_off = size_t(r) * size_t(ng) + size_t(g);
    scales[sb_off] = bfloat16_t(scale);
    biases[sb_off] = bfloat16_t(bias);

    const uint pack = 32u / p.bits;
    const uint words_per_group = p.group_size / pack;
    const uint words_per_row = p.K / pack;
    const uint mask = (1u << p.bits) - 1u;
    const size_t q_base = size_t(r) * size_t(words_per_row) + size_t(g) * size_t(words_per_group);

    for (uint w_i = 0u; w_i < words_per_group; ++w_i) {
        uint packed = 0u;
        for (uint j = 0u; j < pack; ++j) {
            const float v = float(w[w_base + w_i * pack + j]);
            const float qf = metal::clamp(metal::round((v - bias) / scale), 0.0f, n_bins);
            packed |= (uint(qf) & mask) << (j * p.bits);
        }
        w_q[q_base + w_i] = packed;
    }
}

kernel void qs_quantize_affine_f32(
    const device float* w     [[buffer(0)]],
    device uint* w_q          [[buffer(1)]],
    device float* scales      [[buffer(2)]],
    device float* biases      [[buffer(3)]],
    constant QsQuantParams& p [[buffer(4)]],
    uint2 gid                 [[thread_position_in_grid]]) {
    const uint ng = p.K / p.group_size;
    const uint g = gid.x;
    const uint r = gid.y;
    if (r >= p.rows || g >= ng) return;

    const size_t w_base = size_t(r) * size_t(p.K) + size_t(g) * size_t(p.group_size);
    float w_min = INFINITY;
    float w_max = -INFINITY;
    for (uint i = 0u; i < p.group_size; ++i) {
        const float v = w[w_base + i];
        w_min = metal::fmin(w_min, v);
        w_max = metal::fmax(w_max, v);
    }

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

    const size_t sb_off = size_t(r) * size_t(ng) + size_t(g);
    scales[sb_off] = scale;
    biases[sb_off] = bias;

    const uint pack = 32u / p.bits;
    const uint words_per_group = p.group_size / pack;
    const uint words_per_row = p.K / pack;
    const uint mask = (1u << p.bits) - 1u;
    const size_t q_base = size_t(r) * size_t(words_per_row) + size_t(g) * size_t(words_per_group);

    for (uint w_i = 0u; w_i < words_per_group; ++w_i) {
        uint packed = 0u;
        for (uint j = 0u; j < pack; ++j) {
            const float v = w[w_base + w_i * pack + j];
            const float qf = metal::clamp(metal::round((v - bias) / scale), 0.0f, n_bins);
            packed |= (uint(qf) & mask) << (j * p.bits);
        }
        w_q[q_base + w_i] = packed;
    }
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
    const uint pack = 32u / p.bits;
    const uint words_per_row = p.K / pack;
    const uint ng = p.K / p.group_size;
    const uint g = k / p.group_size;
    const uint word = w_q[size_t(r) * size_t(words_per_row) + size_t(k / pack)];
    const uint shift = (k % pack) * p.bits;
    const uint q = (word >> shift) & ((1u << p.bits) - 1u);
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
    const uint pack = 32u / p.bits;
    const uint words_per_row = p.K / pack;
    const uint ng = p.K / p.group_size;
    const uint g = k / p.group_size;
    const uint word = w_q[size_t(r) * size_t(words_per_row) + size_t(k / pack)];
    const uint shift = (k % pack) * p.bits;
    const uint q = (word >> shift) & ((1u << p.bits) - 1u);
    const size_t sb_off = size_t(r) * size_t(ng) + size_t(g);
    out[size_t(r) * size_t(p.K) + size_t(k)] = float(q) * scales[sb_off] + biases[sb_off];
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
inline float qs_unit(uint2 key, uint i, uint count) {
    return min(float(qs_word(key,i,count))*0x1p-32f,0x1.fffffep-1f);
}

// MLX erf.h, covered by the license above.
inline float qs_erfinv(float a) {
  auto t = metal::fma(a, 0.0f - a, 1.0f);
  t = metal::log(t);
  float p;
  if (metal::abs(t) > 6.125f) { // maximum ulp error = 2.35793
    p = 3.03697567e-10f; //  0x1.4deb44p-32
    p = metal::fma(p, t, 2.93243101e-8f); //  0x1.f7c9aep-26
    p = metal::fma(p, t, 1.22150334e-6f); //  0x1.47e512p-20
    p = metal::fma(p, t, 2.84108955e-5f); //  0x1.dca7dep-16
    p = metal::fma(p, t, 3.93552968e-4f); //  0x1.9cab92p-12
    p = metal::fma(p, t, 3.02698812e-3f); //  0x1.8cc0dep-9
    p = metal::fma(p, t, 4.83185798e-3f); //  0x1.3ca920p-8
    p = metal::fma(p, t, -2.64646143e-1f); // -0x1.0eff66p-2
    p = metal::fma(p, t, 8.40016484e-1f); //  0x1.ae16a4p-1
  } else { // maximum ulp error = 2.35002
    p = 5.43877832e-9f; //  0x1.75c000p-28
    p = metal::fma(p, t, 1.43285448e-7f); //  0x1.33b402p-23
    p = metal::fma(p, t, 1.22774793e-6f); //  0x1.499232p-20
    p = metal::fma(p, t, 1.12963626e-7f); //  0x1.e52cd2p-24
    p = metal::fma(p, t, -5.61530760e-5f); // -0x1.d70bd0p-15
    p = metal::fma(p, t, -1.47697632e-4f); // -0x1.35be90p-13
    p = metal::fma(p, t, 2.31468678e-3f); //  0x1.2f6400p-9
    p = metal::fma(p, t, 1.15392581e-2f); //  0x1.7a1e50p-7
    p = metal::fma(p, t, -2.32015476e-1f); // -0x1.db2aeep-3
    p = metal::fma(p, t, 8.86226892e-1f); //  0x1.c5bf88p-1
  }
  return a * p;
}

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
    const device float* lo_buf [[buffer(1)]],
    const device float* hi_buf [[buffer(2)]],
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
        const float u = qs_unit(key,tid,p.total);
        const float lo = ((p.flags & 1u) != 0u) ? lo_buf[0] : lo_buf[tid];
        const float hi = ((p.flags & 2u) != 0u) ? hi_buf[0] : hi_buf[tid];
        volatile float scaled = (hi - lo) * u;
        const float val = scaled + lo;
        if (p.dt == 10u) (reinterpret_cast<device float*>(out))[tid] = val;
        else if (p.dt == 11u) (reinterpret_cast<device bfloat16_t*>(out))[tid] = bfloat16_t(val);
        else if (p.dt == 9u) (reinterpret_cast<device half*>(out))[tid] = half(val);
    } else if (p.mode == 2u) {
        if (tid>=p.total) return;
        const float sample=qs_erfinv(2.f*qs_unit(key,tid,p.total)-0x1.fffffep-1f);
        volatile float scaled=(1.4142135623730951f*p.scale)*sample;
        float z=p.loc+scaled;
        if(p.dt==10u) reinterpret_cast<device float*>(out)[tid]=z;
        else if(p.dt==11u) reinterpret_cast<device bfloat16_t*>(out)[tid]=bfloat16_t(z);
        else reinterpret_cast<device half*>(out)[tid]=half(z);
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
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;

    for (uint k = tid; k < p.axis_len; k += 256u) {
        const size_t idx = base + size_t(k) * stride;
        const float logit = (p.is_bf16 != 0u)
            ? float((reinterpret_cast<const device bfloat16_t*>(logits_raw))[idx])
            : (reinterpret_cast<const device float*>(logits_raw))[idx];
        const float u = qs_unit(key,uint(idx),p.outer*p.inner*p.axis_len);
        const float gumbel = -metal::precise::log(-metal::precise::log(u));
        const float score = logit + gumbel;
        if (best_i == 0xFFFFFFFFu || score > best_v || (score == best_v && k < best_i)) {
            best_v = score;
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

// ---------------------------------------------------------------------------
// 11. General RoPE (static & dynamic offset, traditional & NeoX, partial dims, custom freqs)
// ---------------------------------------------------------------------------
struct QsRopeParams {
    uint B;
    uint H;
    uint S;
    uint D;
    uint dims;
    uint traditional;
    uint has_freqs;
    uint is_dynamic;
    int offset;
    float base;
    float scale;
    uint offset_stride_b;
    int64_t sb;
    int64_t sh;
    int64_t ss;
    int64_t sd;
};

kernel void qs_elem_rope_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device float* freqs  [[buffer(1)]],
    const device int* dyn_off  [[buffer(2)]],
    device bfloat16_t* out     [[buffer(3)]],
    constant QsRopeParams& p   [[buffer(4)]],
    uint3 gid                  [[thread_position_in_grid]]) {
    const uint d_idx = gid.x;
    const uint s = gid.y;
    const uint bh = gid.z;
    if (bh >= p.B * p.H || s >= p.S) return;
    const uint b = bh / p.H;
    const uint h = bh - b * p.H;
    const uint half_dims = p.dims >> 1;
    const size_t out_row = (size_t(bh) * size_t(p.S) + size_t(s)) * size_t(p.D);
    const int64_t in_row = int64_t(b) * p.sb + int64_t(h) * p.sh + int64_t(s) * p.ss;

    if (d_idx < half_dims) {
        const int off = (p.is_dynamic != 0u) ? dyn_off[b * p.offset_stride_b] : p.offset;
        const float pos = p.scale * float(int(s) + off);
        float inv_freq;
        if (p.has_freqs != 0u) {
            inv_freq = 1.0f / freqs[d_idx];
        } else {
            const float log2_base = metal::log2(p.base);
            const float d = float(d_idx) / float(half_dims);
            inv_freq = metal::exp2(-d * log2_base);
        }
        const float theta = pos * inv_freq;
        const float cs = metal::fast::cos(theta);
        const float sn = metal::fast::sin(theta);

        const uint i0 = (p.traditional != 0u) ? (2u * d_idx) : d_idx;
        const uint i1 = (p.traditional != 0u) ? (2u * d_idx + 1u) : (d_idx + half_dims);
        const float x0 = float(x[in_row + int64_t(i0) * p.sd]);
        const float x1 = float(x[in_row + int64_t(i1) * p.sd]);
        out[out_row + i0] = bfloat16_t(x0 * cs - x1 * sn);
        out[out_row + i1] = bfloat16_t(x0 * sn + x1 * cs);
    } else if (d_idx < p.D - half_dims) {
        const uint k = d_idx + half_dims;
        if (k < p.D) {
            out[out_row + k] = x[in_row + int64_t(k) * p.sd];
        }
    }
}

kernel void qs_elem_rope_f32(
    const device float* x     [[buffer(0)]],
    const device float* freqs [[buffer(1)]],
    const device int* dyn_off [[buffer(2)]],
    device float* out         [[buffer(3)]],
    constant QsRopeParams& p  [[buffer(4)]],
    uint3 gid                 [[thread_position_in_grid]]) {
    const uint d_idx = gid.x;
    const uint s = gid.y;
    const uint bh = gid.z;
    if (bh >= p.B * p.H || s >= p.S) return;
    const uint b = bh / p.H;
    const uint h = bh - b * p.H;
    const uint half_dims = p.dims >> 1;
    const size_t out_row = (size_t(bh) * size_t(p.S) + size_t(s)) * size_t(p.D);
    const int64_t in_row = int64_t(b) * p.sb + int64_t(h) * p.sh + int64_t(s) * p.ss;

    if (d_idx < half_dims) {
        const int off = (p.is_dynamic != 0u) ? dyn_off[b * p.offset_stride_b] : p.offset;
        const float pos = p.scale * float(int(s) + off);
        float inv_freq;
        if (p.has_freqs != 0u) {
            inv_freq = 1.0f / freqs[d_idx];
        } else {
            const float log2_base = metal::log2(p.base);
            const float d = float(d_idx) / float(half_dims);
            inv_freq = metal::exp2(-d * log2_base);
        }
        const float theta = pos * inv_freq;
        const float cs = metal::fast::cos(theta);
        const float sn = metal::fast::sin(theta);

        const uint i0 = (p.traditional != 0u) ? (2u * d_idx) : d_idx;
        const uint i1 = (p.traditional != 0u) ? (2u * d_idx + 1u) : (d_idx + half_dims);
        const float x0 = x[in_row + int64_t(i0) * p.sd];
        const float x1 = x[in_row + int64_t(i1) * p.sd];
        out[out_row + i0] = x0 * cs - x1 * sn;
        out[out_row + i1] = x0 * sn + x1 * cs;
    } else if (d_idx < p.D - half_dims) {
        const uint k = d_idx + half_dims;
        if (k < p.D) {
            out[out_row + k] = x[in_row + int64_t(k) * p.sd];
        }
    }
}

// ---------------------------------------------------------------------------
// 12. Grouped & Depthwise Conv1D (MLX NLC layout, weight [C_out, K_w, C_in/groups])
// ---------------------------------------------------------------------------
struct QsConv1dParams {
    uint N;
    uint L_in;
    uint C_in;
    uint L_out;
    uint C_out;
    uint K_w;
    uint stride;
    int padding;
    uint dilation;
    uint groups;
};

kernel void qs_conv1d_bf16(
    const device bfloat16_t* x [[buffer(0)]],
    const device bfloat16_t* w [[buffer(1)]],
    device bfloat16_t* out     [[buffer(2)]],
    constant QsConv1dParams& p [[buffer(3)]],
    uint3 gid                  [[thread_position_in_grid]]) {
    const uint co = gid.x;
    const uint lo = gid.y;
    const uint n = gid.z;
    if (co >= p.C_out || lo >= p.L_out || n >= p.N) return;
    const uint cin_per_g = p.C_in / p.groups;
    const uint cout_per_g = p.C_out / p.groups;
    const uint g = co / cout_per_g;
    const uint ci_start = g * cin_per_g;

    float acc = 0.0f;
    for (uint kw = 0u; kw < p.K_w; ++kw) {
        const int li = int(lo * p.stride) - p.padding + int(kw * p.dilation);
        if (li < 0 || li >= int(p.L_in)) continue;
        const size_t x_base = (size_t(n) * size_t(p.L_in) + size_t(li)) * size_t(p.C_in) + size_t(ci_start);
        const size_t w_base = (size_t(co) * size_t(p.K_w) + size_t(kw)) * size_t(cin_per_g);
        for (uint ci = 0u; ci < cin_per_g; ++ci) {
            acc = float(x[x_base + ci]) * float(w[w_base + ci]) + acc;
        }
    }
    out[(size_t(n) * size_t(p.L_out) + size_t(lo)) * size_t(p.C_out) + size_t(co)] = bfloat16_t(acc);
}

kernel void qs_conv1d_f32(
    const device float* x      [[buffer(0)]],
    const device float* w      [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant QsConv1dParams& p [[buffer(3)]],
    uint3 gid                  [[thread_position_in_grid]]) {
    const uint co = gid.x;
    const uint lo = gid.y;
    const uint n = gid.z;
    if (co >= p.C_out || lo >= p.L_out || n >= p.N) return;
    const uint cin_per_g = p.C_in / p.groups;
    const uint cout_per_g = p.C_out / p.groups;
    const uint g = co / cout_per_g;
    const uint ci_start = g * cin_per_g;

    float acc = 0.0f;
    for (uint kw = 0u; kw < p.K_w; ++kw) {
        const int li = int(lo * p.stride) - p.padding + int(kw * p.dilation);
        if (li < 0 || li >= int(p.L_in)) continue;
        const size_t x_base = (size_t(n) * size_t(p.L_in) + size_t(li)) * size_t(p.C_in) + size_t(ci_start);
        const size_t w_base = (size_t(co) * size_t(p.K_w) + size_t(kw)) * size_t(cin_per_g);
        for (uint ci = 0u; ci < cin_per_g; ++ci) {
            acc = x[x_base + ci] * w[w_base + ci] + acc;
        }
    }
    out[(size_t(n) * size_t(p.L_out) + size_t(lo)) * size_t(p.C_out) + size_t(co)] = acc;
}

// ---------------------------------------------------------------------------
// 13. General Batched Strided Matmul & AddMM (bf16, f32, f16)
// ---------------------------------------------------------------------------
struct QsMatmulGenParams {
    uint batch;
    uint M;
    uint N;
    uint K;
    int64_t a_sb;
    int64_t a_sm;
    int64_t a_sk;
    int64_t b_sb;
    int64_t b_sk;
    int64_t b_sn;
    float alpha;
    float beta;
    uint has_c;
    uint _pad;
};

kernel void qs_matmul_gen_bf16(
    const device bfloat16_t* a [[buffer(0)]],
    const device bfloat16_t* b [[buffer(1)]],
    const device bfloat16_t* c [[buffer(2)]],
    device bfloat16_t* out     [[buffer(3)]],
    constant QsMatmulGenParams& p [[buffer(4)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint b_idx = tgid.z;
    const uint lk = lane & 7u;
    if (b_idx >= p.batch || m >= p.M || n >= p.N) return;

    const int64_t a_base = int64_t(b_idx) * p.a_sb + int64_t(m) * p.a_sm;
    const int64_t b_base = int64_t(b_idx) * p.b_sb + int64_t(n) * p.b_sn;
    float acc = 0.0f;
    for (uint k = lk; k < p.K; k += 8u) {
        acc = float(a[a_base + int64_t(k) * p.a_sk]) *
              float(b[b_base + int64_t(k) * p.b_sk]) + acc;
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (lk == 0u) {
        const size_t o_idx = (size_t(b_idx) * size_t(p.M) + size_t(m)) * size_t(p.N) + size_t(n);
        float res = acc * p.alpha;
        if (p.has_c != 0u) res += p.beta * float(c[o_idx]);
        out[o_idx] = bfloat16_t(res);
    }
}

kernel void qs_matmul_gen_f32(
    const device float* a      [[buffer(0)]],
    const device float* b      [[buffer(1)]],
    const device float* c      [[buffer(2)]],
    device float* out          [[buffer(3)]],
    constant QsMatmulGenParams& p [[buffer(4)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint b_idx = tgid.z;
    const uint lk = lane & 7u;
    if (b_idx >= p.batch || m >= p.M || n >= p.N) return;

    const int64_t a_base = int64_t(b_idx) * p.a_sb + int64_t(m) * p.a_sm;
    const int64_t b_base = int64_t(b_idx) * p.b_sb + int64_t(n) * p.b_sn;
    float acc = 0.0f;
    for (uint k = lk; k < p.K; k += 8u) {
        acc = a[a_base + int64_t(k) * p.a_sk] *
              b[b_base + int64_t(k) * p.b_sk] + acc;
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (lk == 0u) {
        const size_t o_idx = (size_t(b_idx) * size_t(p.M) + size_t(m)) * size_t(p.N) + size_t(n);
        float res = acc * p.alpha;
        if (p.has_c != 0u) res += p.beta * c[o_idx];
        out[o_idx] = res;
    }
}

kernel void qs_matmul_gen_f16(
    const device half* a       [[buffer(0)]],
    const device half* b       [[buffer(1)]],
    const device half* c       [[buffer(2)]],
    device half* out           [[buffer(3)]],
    constant QsMatmulGenParams& p [[buffer(4)]],
    uint3 tgid                 [[threadgroup_position_in_grid]],
    uint sgi                   [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]) {
    const uint m = tgid.x;
    const uint n = tgid.y * 8u + sgi * 4u + (lane >> 3);
    const uint b_idx = tgid.z;
    const uint lk = lane & 7u;
    if (b_idx >= p.batch || m >= p.M || n >= p.N) return;

    const int64_t a_base = int64_t(b_idx) * p.a_sb + int64_t(m) * p.a_sm;
    const int64_t b_base = int64_t(b_idx) * p.b_sb + int64_t(n) * p.b_sn;
    float acc = 0.0f;
    for (uint k = lk; k < p.K; k += 8u) {
        acc = float(a[a_base + int64_t(k) * p.a_sk]) *
              float(b[b_base + int64_t(k) * p.b_sk]) + acc;
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (lk == 0u) {
        const size_t o_idx = (size_t(b_idx) * size_t(p.M) + size_t(m)) * size_t(p.N) + size_t(n);
        float res = acc * p.alpha;
        if (p.has_c != 0u) res += p.beta * float(c[o_idx]);
        out[o_idx] = half(res);
    }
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

    const uint pack = 32u / p.bits;
    const uint words_per_row = p.K / pack;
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
        const uint word = w_row[k / pack];
        const uint q = (word >> ((k % pack) * p.bits)) & mask;
        const float wv = float(q) * float(s_row[g]) + float(b_row[g]);
        acc = float(x_row[k]) * wv + acc;
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (lk == 0u) out[size_t(m) * size_t(p.N) + size_t(n)] = bfloat16_t(acc);
}

// General affine quantized matmul (transpose_w=true, any group_size in {32,64,128}, bits in {2,4,8})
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

    const uint pack = 32u / p.bits;
    const uint words_per_row = p.K / pack;
    const uint ng = p.K / p.group_size;
    const uint mask = (1u << p.bits) - 1u;

    const device bfloat16_t* x_row = x + size_t(m) * size_t(p.K);
    const device uint* w_row = w_q + size_t(n) * size_t(words_per_row);
    const device bfloat16_t* s_row = scales + size_t(n) * size_t(ng);
    const device bfloat16_t* b_row = biases + size_t(n) * size_t(ng);

    float acc = 0.0f;
    for (uint k = lk; k < p.K; k += 8u) {
        const uint g = k / p.group_size;
        const uint word = w_row[k / pack];
        const uint q = (word >> ((k % pack) * p.bits)) & mask;
        const float wv = float(q) * float(s_row[g]) + float(b_row[g]);
        acc = float(x_row[k]) * wv + acc;
    }
    acc += simd_shuffle_xor(acc, 4);
    acc += simd_shuffle_xor(acc, 2);
    acc += simd_shuffle_xor(acc, 1);
    if (lk == 0u) out[size_t(m) * size_t(p.N) + size_t(n)] = bfloat16_t(acc);
}

// ---------------------------------------------------------------------------
// 15. General Masked & Sinks SDPA (handles "array" bool/float mask + f32/bf16)
// ---------------------------------------------------------------------------
struct QsMaskedSdpaParams {
    uint B;
    uint HQ;
    uint HKV;
    uint SQ;
    uint SK;
    uint D;
    uint mask_kind; // 0=none, 1=causal, 2=bool_array, 3=f32_array, 4=bf16_array
    uint has_sinks;
    float scale;
    uint causal_offset;
    uint n_splits;
    uint window_size;
    int64_t k_sb;
    int64_t k_sh;
    int64_t k_ss;
    int64_t v_sb;
    int64_t v_sh;
    int64_t v_ss;
    int64_t m_sb;
    int64_t m_sh;
    int64_t m_sq;
    int64_t m_sk;
};

// Align query positions to the right edge of the KV cache. A zero
// window is the internal representation of unbounded attention.
inline uint2 qs_attention_bounds(constant QsMaskedSdpaParams& p, uint sq) {
    const long center = long(p.SK) - long(p.SQ) + long(sq);
    const long radius = long(p.window_size);
    const long lo = radius ? max(0l, center - radius + 1l) : 0l;
    long hi = radius ? min(long(p.SK), center + radius) : long(p.SK);
    if (p.mask_kind == 1u) hi = min(hi, center + 1l);
    return uint2(uint(lo), uint(max(0l, hi)));
}

inline bool qs_sdpa_mask_active(
    uint mask_kind,
    const device uchar* mask_raw,
    int64_t idx,
    float m_run,
    thread float& bias) {
    bias = 0.0f;
    if (mask_kind == 2u) {
        return mask_raw[idx] != 0u;
    } else if (mask_kind == 3u) {
        bias = (reinterpret_cast<const device float*>(mask_raw))[idx];
        if ((metal::isinf(bias) && bias < 0.0f) || (bias <= -1e30f && m_run > -1e20f)) return false;
    } else if (mask_kind == 4u) {
        bias = float((reinterpret_cast<const device bfloat16_t*>(mask_raw))[idx]);
        if ((metal::isinf(bias) && bias < 0.0f) || (bias <= -1e30f && m_run > -1e20f)) return false;
    }
    return true;
}

kernel void qs_sdpa_masked_bf16(
    const device bfloat16_t* q    [[buffer(0)]],
    const device bfloat16_t* k    [[buffer(1)]],
    const device bfloat16_t* v    [[buffer(2)]],
    const device uchar* mask_raw  [[buffer(3)]],
    const device float* sinks     [[buffer(4)]],
    device bfloat16_t* out        [[buffer(5)]],
    constant QsMaskedSdpaParams& p [[buffer(6)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]]) {
    const uint sq = tgid.x;
    const uint hq = tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || hq >= p.HQ || sq >= p.SQ) return;

    const uint gqa = p.HQ / p.HKV;
    const uint hkv = hq / gqa;
    const size_t qo_off = ((size_t(b) * size_t(p.HQ) + size_t(hq)) * size_t(p.SQ) + size_t(sq)) * size_t(p.D);
    const device bfloat16_t* q_row = q + qo_off;
    device bfloat16_t* o_row = out + qo_off;
    const int64_t k_base = int64_t(b) * p.k_sb + int64_t(hkv) * p.k_sh;
    const int64_t v_base = int64_t(b) * p.v_sb + int64_t(hkv) * p.v_sh;
    const device bfloat16_t* k_ptr0 = k + k_base;
    const device bfloat16_t* v_ptr0 = v + v_base;
    const int64_t m_base = int64_t(b) * p.m_sb + int64_t(hq) * p.m_sh + int64_t(sq) * p.m_sq;

    float m_run = (p.has_sinks != 0u) ? sinks[hq] : -INFINITY;
    float l_run = (p.has_sinks != 0u) ? 1.0f : 0.0f;
    const uint2 bounds = qs_attention_bounds(p, sq);
    const uint sk_limit = bounds.y;

    const bool vec4_ok = ((p.D & 3u) == 0u) && (p.D > 0u) && (p.D <= 256u) &&
                         ((reinterpret_cast<ulong>(q_row) & 7ul) == 0ul) &&
                         ((reinterpret_cast<ulong>(o_row) & 7ul) == 0ul) &&
                         ((reinterpret_cast<ulong>(k_ptr0) & 7ul) == 0ul) &&
                         ((reinterpret_cast<ulong>(v_ptr0) & 7ul) == 0ul) &&
                         ((p.k_ss & 3ll) == 0ll) && ((p.v_ss & 3ll) == 0ll);

    if (vec4_ok) {
        if (p.D == 256u) {
            const bool vec16_ok = ((reinterpret_cast<ulong>(q_row) & 15ul) == 0ul) &&
                                  ((reinterpret_cast<ulong>(o_row) & 15ul) == 0ul) &&
                                  ((reinterpret_cast<ulong>(k_ptr0) & 15ul) == 0ul) &&
                                  ((reinterpret_cast<ulong>(v_ptr0) & 15ul) == 0ul) &&
                                  ((p.k_ss & 7ll) == 0ll) && ((p.v_ss & 7ll) == 0ll);
            if (vec16_ok) {
                // Shape-optimized D=256 fast path: 1x 128-bit coalesced load (8 bf16/lane = 512B/sg)
                // for Q, K, V and 1x 128-bit store for O, with exact FP32 online softmax.
                const uint4 qu = (reinterpret_cast<const device uint4*>(q_row))[lane];
                const float4 q0 = float4(as_type<vec<bfloat16_t, 4>>(qu.xy)) * p.scale;
                const float4 q1 = float4(as_type<vec<bfloat16_t, 4>>(qu.zw)) * p.scale;
                float4 o0 = float4(0.0f);
                float4 o1 = float4(0.0f);
                const device uint4* k8_base = reinterpret_cast<const device uint4*>(k_ptr0);
                const device uint4* v8_base = reinterpret_cast<const device uint4*>(v_ptr0);
                const int64_t k_ss8 = p.k_ss / 8;
                const int64_t v_ss8 = p.v_ss / 8;

                for (uint sk = bounds.x; sk < sk_limit; ++sk) {
                    float bias;
                    if (!qs_sdpa_mask_active(p.mask_kind, mask_raw, m_base + int64_t(sk) * p.m_sk, m_run, bias)) continue;
                    const uint4 ku = k8_base[int64_t(sk) * k_ss8 + int64_t(lane)];
                    const uint4 vu = v8_base[int64_t(sk) * v_ss8 + int64_t(lane)];
                    const float4 kv0 = float4(as_type<vec<bfloat16_t, 4>>(ku.xy));
                    const float4 kv1 = float4(as_type<vec<bfloat16_t, 4>>(ku.zw));
                    const float4 vv0 = float4(as_type<vec<bfloat16_t, 4>>(vu.xy));
                    const float4 vv1 = float4(as_type<vec<bfloat16_t, 4>>(vu.zw));
                    float dot = metal::dot(q0, kv0) + metal::dot(q1, kv1);
                    dot = simd_sum(dot) + bias;
                    const float m_new = metal::fmax(m_run, dot);
                    const float alpha = (m_run == -INFINITY) ? 0.0f : metal::exp(m_run - m_new);
                    const float p_w = metal::exp(dot - m_new);
                    l_run = l_run * alpha + p_w;
                    o0 = metal::fma(float4(p_w), vv0, o0 * alpha);
                    o1 = metal::fma(float4(p_w), vv1, o1 * alpha);
                    m_run = m_new;
                }
                const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
                const vec<bfloat16_t, 4> ob0 = vec<bfloat16_t, 4>(o0 * inv_l);
                const vec<bfloat16_t, 4> ob1 = vec<bfloat16_t, 4>(o1 * inv_l);
                (reinterpret_cast<device uint4*>(o_row))[lane] = uint4(as_type<uint2>(ob0), as_type<uint2>(ob1));
                return;
            }

            // 8-byte aligned D=256 bfloat4 fast path: 2x bfloat4/lane = 256 dims.
            const device vec<bfloat16_t, 4>* q4 = reinterpret_cast<const device vec<bfloat16_t, 4>*>(q_row);
            const float4 q0 = float4(q4[lane]) * p.scale;
            const float4 q1 = float4(q4[lane + 32u]) * p.scale;
            float4 o0 = float4(0.0f);
            float4 o1 = float4(0.0f);
            const device vec<bfloat16_t, 4>* k4_base = reinterpret_cast<const device vec<bfloat16_t, 4>*>(k_ptr0);
            const device vec<bfloat16_t, 4>* v4_base = reinterpret_cast<const device vec<bfloat16_t, 4>*>(v_ptr0);
            const int64_t k_ss4 = p.k_ss / 4;
            const int64_t v_ss4 = p.v_ss / 4;

            for (uint sk = bounds.x; sk < sk_limit; ++sk) {
                float bias;
                if (!qs_sdpa_mask_active(p.mask_kind, mask_raw, m_base + int64_t(sk) * p.m_sk, m_run, bias)) continue;
                const device vec<bfloat16_t, 4>* k4 = k4_base + int64_t(sk) * k_ss4;
                const device vec<bfloat16_t, 4>* v4 = v4_base + int64_t(sk) * v_ss4;
                const float4 kv0 = float4(k4[lane]);
                const float4 kv1 = float4(k4[lane + 32u]);
                const float4 vv0 = float4(v4[lane]);
                const float4 vv1 = float4(v4[lane + 32u]);
                float dot = metal::dot(q0, kv0) + metal::dot(q1, kv1);
                dot = simd_sum(dot) + bias;
                const float m_new = metal::fmax(m_run, dot);
                const float alpha = (m_run == -INFINITY) ? 0.0f : metal::exp(m_run - m_new);
                const float p_w = metal::exp(dot - m_new);
                l_run = l_run * alpha + p_w;
                o0 = metal::fma(float4(p_w), vv0, o0 * alpha);
                o1 = metal::fma(float4(p_w), vv1, o1 * alpha);
                m_run = m_new;
            }
            const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
            device vec<bfloat16_t, 4>* o4 = reinterpret_cast<device vec<bfloat16_t, 4>*>(o_row);
            o4[lane] = vec<bfloat16_t, 4>(o0 * inv_l);
            o4[lane + 32u] = vec<bfloat16_t, 4>(o1 * inv_l);
            return;
        }

        if (p.D == 128u) {
            // Shape-optimized D=128 bfloat4 fast path: 1x bfloat4/lane = 128 dims.
            const device vec<bfloat16_t, 4>* q4 = reinterpret_cast<const device vec<bfloat16_t, 4>*>(q_row);
            const float4 q0 = float4(q4[lane]) * p.scale;
            float4 o0 = float4(0.0f);
            const device vec<bfloat16_t, 4>* k4_base = reinterpret_cast<const device vec<bfloat16_t, 4>*>(k_ptr0);
            const device vec<bfloat16_t, 4>* v4_base = reinterpret_cast<const device vec<bfloat16_t, 4>*>(v_ptr0);
            const int64_t k_ss4 = p.k_ss / 4;
            const int64_t v_ss4 = p.v_ss / 4;

            for (uint sk = bounds.x; sk < sk_limit; ++sk) {
                float bias;
                if (!qs_sdpa_mask_active(p.mask_kind, mask_raw, m_base + int64_t(sk) * p.m_sk, m_run, bias)) continue;
                const float4 kv0 = float4(k4_base[int64_t(sk) * k_ss4 + int64_t(lane)]);
                const float4 vv0 = float4(v4_base[int64_t(sk) * v_ss4 + int64_t(lane)]);
                const float dot = simd_sum(metal::dot(q0, kv0)) + bias;
                const float m_new = metal::fmax(m_run, dot);
                const float alpha = (m_run == -INFINITY) ? 0.0f : metal::exp(m_run - m_new);
                const float p_w = metal::exp(dot - m_new);
                l_run = l_run * alpha + p_w;
                o0 = metal::fma(float4(p_w), vv0, o0 * alpha);
                m_run = m_new;
            }
            const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
            device vec<bfloat16_t, 4>* o4 = reinterpret_cast<device vec<bfloat16_t, 4>*>(o_row);
            o4[lane] = vec<bfloat16_t, 4>(o0 * inv_l);
            return;
        }

        // General vectorized bfloat4 path for any (D & 3) == 0 && D <= 256 (e.g. D=64, 96, 192).
        const uint d4 = p.D >> 2;
        const bool has0 = (lane < d4);
        const bool has1 = ((lane + 32u) < d4);
        const device vec<bfloat16_t, 4>* q4 = reinterpret_cast<const device vec<bfloat16_t, 4>*>(q_row);
        const float4 q0 = has0 ? (float4(q4[lane]) * p.scale) : float4(0.0f);
        const float4 q1 = has1 ? (float4(q4[lane + 32u]) * p.scale) : float4(0.0f);
        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);
        const device vec<bfloat16_t, 4>* k4_base = reinterpret_cast<const device vec<bfloat16_t, 4>*>(k_ptr0);
        const device vec<bfloat16_t, 4>* v4_base = reinterpret_cast<const device vec<bfloat16_t, 4>*>(v_ptr0);
        const int64_t k_ss4 = p.k_ss / 4;
        const int64_t v_ss4 = p.v_ss / 4;

        for (uint sk = bounds.x; sk < sk_limit; ++sk) {
            float bias;
            if (!qs_sdpa_mask_active(p.mask_kind, mask_raw, m_base + int64_t(sk) * p.m_sk, m_run, bias)) continue;
            const device vec<bfloat16_t, 4>* k4 = k4_base + int64_t(sk) * k_ss4;
            const device vec<bfloat16_t, 4>* v4 = v4_base + int64_t(sk) * v_ss4;
            const float4 kv0 = has0 ? float4(k4[lane]) : float4(0.0f);
            const float4 kv1 = has1 ? float4(k4[lane + 32u]) : float4(0.0f);
            const float4 vv0 = has0 ? float4(v4[lane]) : float4(0.0f);
            const float4 vv1 = has1 ? float4(v4[lane + 32u]) : float4(0.0f);
            float dot = metal::dot(q0, kv0) + metal::dot(q1, kv1);
            dot = simd_sum(dot) + bias;
            const float m_new = metal::fmax(m_run, dot);
            const float alpha = (m_run == -INFINITY) ? 0.0f : metal::exp(m_run - m_new);
            const float p_w = metal::exp(dot - m_new);
            l_run = l_run * alpha + p_w;
            if (has0) o0 = metal::fma(float4(p_w), vv0, o0 * alpha);
            if (has1) o1 = metal::fma(float4(p_w), vv1, o1 * alpha);
            m_run = m_new;
        }
        const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        device vec<bfloat16_t, 4>* o4 = reinterpret_cast<device vec<bfloat16_t, 4>*>(o_row);
        if (has0) o4[lane] = vec<bfloat16_t, 4>(o0 * inv_l);
        if (has1) o4[lane + 32u] = vec<bfloat16_t, 4>(o1 * inv_l);
        return;
    }

    // Exact scalar fallback for non-multiple-of-4 D, D > 256, or unaligned strides/pointers.
    float q_reg[8];
    const uint d_iters = min((p.D + 31u) >> 5, 8u);
    for (uint i = 0u; i < d_iters; ++i) {
        const uint d = lane + i * 32u;
        q_reg[i] = (d < p.D) ? (float(q_row[d]) * p.scale) : 0.0f;
    }

    float o_acc[8];
    for (uint i = 0u; i < d_iters; ++i) o_acc[i] = 0.0f;

    for (uint sk = bounds.x; sk < sk_limit; ++sk) {
        float bias;
        if (!qs_sdpa_mask_active(p.mask_kind, mask_raw, m_base + int64_t(sk) * p.m_sk, m_run, bias)) continue;

        const device bfloat16_t* k_row = k_ptr0 + int64_t(sk) * p.k_ss;
        const device bfloat16_t* v_row = v_ptr0 + int64_t(sk) * p.v_ss;
        float dot = 0.0f;
        for (uint i = 0u; i < d_iters; ++i) {
            const uint d = lane + i * 32u;
            if (d < p.D) dot = metal::fma(q_reg[i], float(k_row[d]), dot);
        }
        dot = simd_sum(dot) + bias;
        const float m_new = metal::fmax(m_run, dot);
        const float alpha = (m_run == -INFINITY) ? 0.0f : metal::exp(m_run - m_new);
        const float p_w = metal::exp(dot - m_new);
        l_run = l_run * alpha + p_w;
        for (uint i = 0u; i < d_iters; ++i) {
            const uint d = lane + i * 32u;
            const float vv = (d < p.D) ? float(v_row[d]) : 0.0f;
            o_acc[i] = o_acc[i] * alpha + p_w * vv;
        }
        m_run = m_new;
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    for (uint i = 0u; i < d_iters; ++i) {
        const uint d = lane + i * 32u;
        if (d < p.D) o_row[d] = bfloat16_t(o_acc[i] * inv_l);
    }
}

kernel void qs_sdpa_masked_f32(
    const device float* q         [[buffer(0)]],
    const device float* k         [[buffer(1)]],
    const device float* v         [[buffer(2)]],
    const device uchar* mask_raw  [[buffer(3)]],
    const device float* sinks     [[buffer(4)]],
    device float* out             [[buffer(5)]],
    constant QsMaskedSdpaParams& p [[buffer(6)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint lane                     [[thread_index_in_simdgroup]]) {
    const uint sq = tgid.x;
    const uint hq = tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || hq >= p.HQ || sq >= p.SQ) return;

    const uint gqa = p.HQ / p.HKV;
    const uint hkv = hq / gqa;
    const device float* q_row = q + ((size_t(b) * size_t(p.HQ) + size_t(hq)) * size_t(p.SQ) + size_t(sq)) * size_t(p.D);
    const int64_t k_base = int64_t(b) * p.k_sb + int64_t(hkv) * p.k_sh;
    const int64_t v_base = int64_t(b) * p.v_sb + int64_t(hkv) * p.v_sh;
    const int64_t m_base = int64_t(b) * p.m_sb + int64_t(hq) * p.m_sh + int64_t(sq) * p.m_sq;

    float q_reg[8];
    const uint d_iters = (p.D + 31u) >> 5;
    for (uint i = 0u; i < d_iters; ++i) {
        const uint d = lane + i * 32u;
        q_reg[i] = (d < p.D) ? (q_row[d] * p.scale) : 0.0f;
    }

    float o_acc[8];
    for (uint i = 0u; i < d_iters; ++i) o_acc[i] = 0.0f;

    float m_run = (p.has_sinks != 0u) ? sinks[hq] : -INFINITY;
    float l_run = (p.has_sinks != 0u) ? 1.0f : 0.0f;
    const uint2 bounds = qs_attention_bounds(p, sq);
    const uint sk_limit = bounds.y;

    for (uint sk = bounds.x; sk < sk_limit; ++sk) {
        float bias = 0.0f;
        if (p.mask_kind == 2u) {
            if (mask_raw[m_base + int64_t(sk) * p.m_sk] == 0u) continue;
        } else if (p.mask_kind == 3u) {
            bias = (reinterpret_cast<const device float*>(mask_raw))[m_base + int64_t(sk) * p.m_sk];
            if (metal::isinf(bias) && bias < 0.0f) continue;
        } else if (p.mask_kind == 4u) {
            bias = float((reinterpret_cast<const device bfloat16_t*>(mask_raw))[m_base + int64_t(sk) * p.m_sk]);
            if (metal::isinf(bias) && bias < 0.0f) continue;
        }

        const device float* k_row = k + k_base + int64_t(sk) * p.k_ss;
        const device float* v_row = v + v_base + int64_t(sk) * p.v_ss;
        float dot = 0.0f;
        for (uint i = 0u; i < d_iters; ++i) {
            const uint d = lane + i * 32u;
            if (d < p.D) dot = metal::fma(q_reg[i], k_row[d], dot);
        }
        dot = simd_sum(dot) + bias;
        const float m_new = metal::fmax(m_run, dot);
        const float alpha = (m_run == -INFINITY) ? 0.0f : metal::exp(m_run - m_new);
        const float p_w = metal::exp(dot - m_new);
        l_run = l_run * alpha + p_w;
        for (uint i = 0u; i < d_iters; ++i) {
            const uint d = lane + i * 32u;
            const float vv = (d < p.D) ? v_row[d] : 0.0f;
            o_acc[i] = o_acc[i] * alpha + p_w * vv;
        }
        m_run = m_new;
    }

    device float* o_row = out + ((size_t(b) * size_t(p.HQ) + size_t(hq)) * size_t(p.SQ) + size_t(sq)) * size_t(p.D);
    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    for (uint i = 0u; i < d_iters; ++i) {
        const uint d = lane + i * 32u;
        if (d < p.D) o_row[d] = o_acc[i] * inv_l;
    }
}

inline bool qs_sdpa_mask_load_mlx(
    uint mask_kind,
    const device uchar* mask_raw,
    int64_t idx,
    thread float& mv) {
    mv = 0.0f;
    if (mask_kind == 2u) {
        return mask_raw[idx] != 0u;
    } else if (mask_kind == 3u) {
        mv = (reinterpret_cast<const device float*>(mask_raw))[idx];
        return mv >= -metal::numeric_limits<float>::max();
    } else if (mask_kind == 4u) {
        mv = float((reinterpret_cast<const device bfloat16_t*>(mask_raw))[idx]);
        return mv >= -3.38953139e38f;
    }
    return true;
}

// Exact MathOrder.mlx Masked SDPA (`qs_sdpa_masked_mlx_bf16`):
// Matches Stock MLX `sdpa_vector` (`sdpa_vector.h:26-211`) line-for-line for
// D <= 256, including 32-simdgroup (TG=1024) key striding, contiguous per-lane
// Q/K/V layout, non-FMA accumulation, `metal::fast::exp`, cross-simdgroup
// softmax/output reduction, direct `/ sum_exp_score`, and mask/sink handling.
// Grid: { SQ, HQ, B }, TG: { 1024, 1, 1 }. 100% deterministic, zero float atomics.
template<typename T>
inline void qs_sdpa_masked_mlx(
    const device T* q,
    const device T* k,
    const device T* v,
    const device uchar* mask_raw,
    const device float* sinks,
    device T* out,
    constant QsMaskedSdpaParams& p,
    uint3 tgid,
    uint sgi,
    uint lane, threadgroup float* outputs, threadgroup float* max_scores, threadgroup float* sum_exp_scores) {
    const uint sq = tgid.x;
    const uint hq = tgid.y;
    const uint b = tgid.z;
    if (b >= p.B || hq >= p.HQ || sq >= p.SQ) return;

    constexpr uint BN = 32u;
    constexpr uint BD = 32u;
    constexpr float F32_FINITE_MIN = -metal::numeric_limits<float>::max();

    const uint gqa = p.HQ / p.HKV;
    const uint hkv = hq / gqa;
    const uint D = p.D;
    const uint qk_per_thread = min((D + 31u) / 32u, 8u);
    const uint d_base = lane * qk_per_thread;

    const size_t qo_off = ((size_t(b) * size_t(p.HQ) + size_t(hq)) * size_t(p.SQ) + size_t(sq)) * size_t(D);
    const device T* q_row = q + qo_off;
    device T* o_row = out + qo_off;
    const device T* k_ptr0 = k + int64_t(b) * p.k_sb + int64_t(hkv) * p.k_sh;
    const device T* v_ptr0 = v + int64_t(b) * p.v_sb + int64_t(hkv) * p.v_sh;
    const int64_t m_base = int64_t(b) * p.m_sb + int64_t(hq) * p.m_sh + int64_t(sq) * p.m_sq;

    const uint2 bounds = qs_attention_bounds(p, sq);
    const uint sk_limit = bounds.y;


    float q_reg[8];
    float o[8];
    for (uint j = 0u; j < qk_per_thread; ++j) {
        const uint d = d_base + j;
        q_reg[j] = (d < D) ? (p.scale * float(q_row[d])) : 0.0f;
        o[j] = 0.0f;
    }

    float max_score = F32_FINITE_MIN;
    float sum_exp_score = 0.0f;
    if (p.has_sinks != 0u && sgi == 0u) {
        max_score = sinks[hq];
        sum_exp_score = 1.0f;
    }

    for (uint ki = sgi; ki < sk_limit; ki += BN) {
        if (ki < bounds.x) continue;
        float mv = 0.0f;
        if (!qs_sdpa_mask_load_mlx(p.mask_kind, mask_raw, m_base + int64_t(ki) * p.m_sk, mv)) {
            continue;
        }

        const device T* k_row = k_ptr0 + int64_t(ki) * p.k_ss;
        const device T* v_row = v_ptr0 + int64_t(ki) * p.v_ss;

        float score = 0.0f;
        for (uint j = 0u; j < qk_per_thread; ++j) {
            const uint d = d_base + j;
            if (d < D) {
                score += q_reg[j] * float(k_row[d]);
            }
        }
        score = simd_sum(score);
        if (p.mask_kind >= 3u) {
            score += mv;
        }

        const float new_max = metal::max(max_score, score);
        const float factor = metal::fast::exp(max_score - new_max);
        const float exp_score = metal::fast::exp(score - new_max);

        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        for (uint j = 0u; j < qk_per_thread; ++j) {
            const uint d = d_base + j;
            if (d < D) {
                o[j] = o[j] * factor + exp_score * float(v_row[d]);
            }
        }
    }

    if (lane == 0u) {
        max_scores[sgi] = max_score;
        sum_exp_scores[sgi] = sum_exp_score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    max_score = max_scores[lane];
    const float new_max = simd_max(max_score);
    const float factor = metal::fast::exp(max_score - new_max);
    sum_exp_score = simd_sum(sum_exp_scores[lane] * factor);

    for (uint j = 0u; j < qk_per_thread; ++j) {
        outputs[lane * BD + sgi] = o[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float oi = simd_sum(outputs[sgi * BD + lane] * factor);
        o[j] = (sum_exp_score == 0.0f) ? 0.0f : (oi / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        const uint out_base = sgi * qk_per_thread;
        for (uint j = 0u; j < qk_per_thread; ++j) {
            const uint d = out_base + j;
            if (d < D) {
                o_row[d] = T(o[j]);
            }
        }
    }
}

kernel void qs_sdpa_masked_mlx_bf16(
    const device bfloat16_t* q     [[buffer(0)]],
    const device bfloat16_t* k     [[buffer(1)]],
    const device bfloat16_t* v     [[buffer(2)]],
    const device uchar* mask_raw   [[buffer(3)]],
    const device float* sinks      [[buffer(4)]],
    device bfloat16_t* out         [[buffer(5)]],
    constant QsMaskedSdpaParams& p [[buffer(6)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint sgi                       [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]) {
    threadgroup float outputs[1024], maxima[32], sums[32];
    qs_sdpa_masked_mlx(q,k,v,mask_raw,sinks,out,p,tgid,sgi,lane,outputs,maxima,sums);
}

kernel void qs_sdpa_masked_mlx_f32(
    const device float* q     [[buffer(0)]],
    const device float* k     [[buffer(1)]],
    const device float* v     [[buffer(2)]],
    const device uchar* mask_raw   [[buffer(3)]],
    const device float* sinks      [[buffer(4)]],
    device float* out         [[buffer(5)]],
    constant QsMaskedSdpaParams& p [[buffer(6)]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint sgi                       [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]) {
    threadgroup float outputs[1024], maxima[32], sums[32];
    qs_sdpa_masked_mlx(q,k,v,mask_raw,sinks,out,p,tgid,sgi,lane,outputs,maxima,sums);
}

// Exact MathOrder.mlx Masked 2-Pass Vector SDPA Pass 1 (`qs_sdpa_masked_mlx_2pass_1_bf16`):
// Matches Stock MLX `sdpa_vector_2pass_1` with array mask and/or sinks for SQ <= 8, SK >= 1024.
// Grid: { HKV * ceilDiv(gqa, tg_y), B * SQ, blocks }, TG: { 32, tg_y, 1 }.
kernel void qs_sdpa_masked_mlx_2pass_1_bf16(
    const device bfloat16_t* q     [[buffer(0)]],
    const device bfloat16_t* k     [[buffer(1)]],
    const device bfloat16_t* v     [[buffer(2)]],
    const device uchar* mask_raw   [[buffer(3)]],
    const device float* sinks      [[buffer(4)]],
    device bfloat16_t* partial_o   [[buffer(5)]],
    device float* partial_m        [[buffer(6)]],
    device float* partial_l        [[buffer(7)]],
    constant QsMaskedSdpaParams& p [[buffer(8)]],
    uint3 tptg                     [[threads_per_threadgroup]],
    uint3 tidtg                    [[thread_position_in_threadgroup]],
    uint3 tgid                     [[threadgroup_position_in_grid]],
    uint lane                      [[thread_index_in_simdgroup]]) {
    const uint hq = tgid.x * tptg.y + tidtg.y;
    const uint bs = tgid.y * tptg.z + tidtg.z;
    const uint block_idx = tgid.z;
    const uint b = bs / p.SQ;
    const uint sq = bs - b * p.SQ;
    const uint blocks = p.n_splits;
    if (hq >= p.HQ || b >= p.B || sq >= p.SQ || block_idx >= blocks) return;

    constexpr float F32_FINITE_MIN = -metal::numeric_limits<float>::max();

    const uint gqa = p.HQ / p.HKV;
    const uint hkv = hq / gqa;
    const uint D = p.D;
    const uint qk_per_thread = min((D + 31u) / 32u, 8u);
    const uint d_base = lane * qk_per_thread;

    const uint bh = b * p.HQ + hq;
    const size_t q_off = size_t(bh) * size_t(p.SQ) + size_t(sq);
    const size_t slot = q_off * size_t(blocks) + size_t(block_idx);

    const device bfloat16_t* q_row = q + q_off * size_t(D);
    const device bfloat16_t* k_ptr0 = k + int64_t(b) * p.k_sb + int64_t(hkv) * p.k_sh;
    const device bfloat16_t* v_ptr0 = v + int64_t(b) * p.v_sb + int64_t(hkv) * p.v_sh;
    const int64_t m_base = int64_t(b) * p.m_sb + int64_t(hq) * p.m_sh + int64_t(sq) * p.m_sq;
    device bfloat16_t* po_ptr = partial_o + slot * size_t(D);

    const uint2 bounds = qs_attention_bounds(p, sq);
    const uint sk_limit = bounds.y;

    float q_reg[8];
    float o[8];
    for (uint j = 0u; j < qk_per_thread; ++j) {
        const uint d = d_base + j;
        q_reg[j] = (d < D) ? (p.scale * float(q_row[d])) : 0.0f;
        o[j] = 0.0f;
    }

    float max_score = F32_FINITE_MIN;
    float sum_exp_score = 0.0f;
    if (p.has_sinks != 0u && block_idx == 0u) {
        max_score = sinks[hq];
        sum_exp_score = 1.0f;
    }

    for (uint ki = block_idx; ki < sk_limit; ki += blocks) {
        if (ki < bounds.x) continue;
        float mv = 0.0f;
        if (!qs_sdpa_mask_load_mlx(p.mask_kind, mask_raw, m_base + int64_t(ki) * p.m_sk, mv)) {
            continue;
        }

        const device bfloat16_t* k_row = k_ptr0 + int64_t(ki) * p.k_ss;
        const device bfloat16_t* v_row = v_ptr0 + int64_t(ki) * p.v_ss;

        float score = 0.0f;
        for (uint j = 0u; j < qk_per_thread; ++j) {
            const uint d = d_base + j;
            if (d < D) {
                score += q_reg[j] * float(k_row[d]);
            }
        }
        score = simd_sum(score);
        if (p.mask_kind >= 3u) {
            score += mv;
        }

        const float new_max = metal::max(max_score, score);
        const float factor = metal::fast::exp(max_score - new_max);
        const float exp_score = metal::fast::exp(score - new_max);

        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;

        for (uint j = 0u; j < qk_per_thread; ++j) {
            const uint d = d_base + j;
            if (d < D) {
                o[j] = o[j] * factor + exp_score * float(v_row[d]);
            }
        }
    }

    if (lane == 0u) {
        partial_m[slot] = max_score;
        partial_l[slot] = sum_exp_score;
    }
    for (uint j = 0u; j < qk_per_thread; ++j) {
        const uint d = d_base + j;
        if (d < D) {
            po_ptr[d] = bfloat16_t(o[j]);
        }
    }
}

// Exact MathOrder.mlx Masked 2-Pass Vector SDPA Pass 2 (`qs_sdpa_masked_mlx_2pass_2_bf16`):
// Matches Stock MLX `sdpa_vector_2pass_2` (`sdpa_vector.h:614-687`).
// Grid: { SQ, HQ, B }, TG: { 1024, 1, 1 }.
kernel void qs_sdpa_masked_mlx_2pass_2_bf16(
    const device bfloat16_t* partial_o [[buffer(0)]],
    const device float* partial_m      [[buffer(1)]],
    const device float* partial_l      [[buffer(2)]],
    device bfloat16_t* out             [[buffer(3)]],
    constant QsMaskedSdpaParams& p     [[buffer(4)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint sgi                           [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]) {
    const uint sq = tgid.x;
    const uint hq = tgid.y;
    const uint b = tgid.z;
    if (sq >= p.SQ || hq >= p.HQ || b >= p.B) return;

    constexpr uint BN = 32u;
    constexpr uint BD = 32u;

    const uint D = p.D;
    const uint blocks = p.n_splits;
    const uint elem_per_thread = min((D + 31u) / 32u, 8u);
    const uint d_base = lane * elem_per_thread;

    const uint bh = b * p.HQ + hq;
    const size_t q_off = size_t(bh) * size_t(p.SQ) + size_t(sq);
    const size_t base_slot = q_off * size_t(blocks);

    const device bfloat16_t* partials = partial_o + base_slot * size_t(D);
    const device float* maxs = partial_m + base_slot;
    const device float* sums = partial_l + base_slot;
    device bfloat16_t* o_ptr = out + q_off * size_t(D);

    threadgroup float outputs[BN * BD];

    float max_score = -metal::numeric_limits<float>::max();
    for (uint bi = lane; bi < blocks; bi += BN) {
        max_score = metal::max(max_score, maxs[bi]);
    }
    max_score = simd_max(max_score);

    float sum_exp_score = 0.0f;
    for (uint bi = lane; bi < blocks; bi += BN) {
        const float factor = metal::fast::exp(maxs[bi] - max_score);
        sum_exp_score += factor * sums[bi];
    }
    sum_exp_score = simd_sum(sum_exp_score);

    float o[8];
    for (uint i = 0u; i < elem_per_thread; ++i) {
        o[i] = 0.0f;
    }
    for (uint bi = sgi; bi < blocks; bi += BN) {
        const float factor = metal::fast::exp(maxs[bi] - max_score);
        const device bfloat16_t* p_row = partials + size_t(bi) * size_t(D);
        for (uint i = 0u; i < elem_per_thread; ++i) {
            const uint d = d_base + i;
            if (d < D) {
                o[i] += factor * float(p_row[d]);
            }
        }
    }

    for (uint i = 0u; i < elem_per_thread; ++i) {
        outputs[lane * BD + sgi] = o[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        o[i] = simd_sum(outputs[sgi * BD + lane]);
        o[i] = (sum_exp_score == 0.0f) ? 0.0f : (o[i] / sum_exp_score);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        const uint out_d_base = sgi * elem_per_thread;
        for (uint i = 0u; i < elem_per_thread; ++i) {
            const uint d = out_d_base + i;
            if (d < D) {
                o_ptr[d] = bfloat16_t(o[i]);
            }
        }
    }
}

// E4M3FN. Keep the sign bit for zero, use nearest-even, saturate infinities.
inline uchar qs_pack_e4(float x) {
    uint magnitude = as_type<uint>(x) & 0x7fffffffu;
    uint sign = (as_type<uint>(x) >> 24) & 128u;
    if (magnitude > 0x7f800000u) return uchar(sign | 127u);
    if (magnitude >= 0x43e00000u) return uchar(sign | 126u);
    if (magnitude < 0x3c800000u) return uchar(sign | uint(rint(abs(x) * 512.f)));
    uint rounded = (magnitude + 0x7ffffu + ((magnitude >> 20) & 1u)) >> 20;
    return uchar(sign | (rounded - 960u));
}
inline float qs_unpack_e4(uchar byte) {
    uint sign = uint(byte & 128u) << 24;
    uint mag = byte & 127u;
    if (mag == 127u) return as_type<float>(sign | 0x7fc00000u);
    uint bits = mag < 8u ? as_type<uint>(float(mag) / 512.f) : ((mag + 960u) << 20);
    return as_type<float>(sign | bits);
}
kernel void qs_encode_fp8(device const float* x [[buffer(0)]], device uchar* y [[buffer(1)]],
                         constant uint* p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    y[i] = qs_pack_e4(x[i]);
}
kernel void qs_decode_fp8(device const uchar* x [[buffer(0)]], device float* y [[buffer(1)]],
                         constant uint* p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    y[i] = qs_unpack_e4(x[i]);
}

// Each thread owns one state row across the entire sequence.
kernel void qs_gated_delta(device const float* q [[buffer(0)]], device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]], device const float* g [[buffer(3)]],
    device const float* beta [[buffer(4)]], device const float* initial [[buffer(5)]],
    device const float* mask [[buffer(6)]], device float* y [[buffer(7)]],
    device float* state [[buffer(8)]], constant uint* p [[buffer(9)]], uint row [[thread_position_in_grid]]) {
    // MLX's unfused path materializes each product before the sum or state update.
    #pragma clang fp contract(off)
    uint T=p[0], hk=p[1], dk=p[2], hv=p[3], dv=p[4];
    uint batch=row/dv/hv, head=row/dv%hv, col=row%dv;
    device float* h=state+row*dk;
    for (uint j=0; j<dk; ++j) h[j]=p[6] ? initial[row*dk+j] : 0.f;
    for (uint t=0; t<T; ++t) {
        uint bt=batch*T+t, bi=bt*hv+head, vi=bi*dv+col;
        if (p[7] && mask[bt]==0.f) { y[vi]=0.f; continue; }
        uint qi=(bt*hk+head/(hv/hk))*dk;
        float kv=0.f;
        for (uint j=0; j<dk; ++j) {
            h[j] *= g[p[5] ? bi*dk+j : bi];
            kv += h[j]*k[qi+j];
        }
        float delta=(v[vi]-kv)*beta[bi], result=0.f;
        for (uint j=0; j<dk; ++j) {
            h[j] += k[qi+j]*delta;
            result += h[j]*q[qi+j];
        }
        y[vi]=result;
    }
}

// MLX math order. Keep the two simd reductions separate and zero inactive lanes.
inline float qs_ln_sum(float v, threadgroup float* partial, uint lane, uint group, uint threads) {
    float local = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) partial[group] = local;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return simd_sum(lane < threads / 32 ? partial[lane] : 0.f);
}

template<typename T>
inline void qs_ln_row(device const T* x, device const T* w, device const T* b, device T* out,
    constant uint* p, threadgroup float* sums, uint row, uint tid, uint threads, uint lane, uint group) {
    const uint width = p[0];
    const uint reads = width <= 6656u ? 8u : 4u;
    const uint stride = threads * reads;
    const size_t base = size_t(row) * width;
    float sum = 0.f;
    for (uint r = 0; r < width; r += stride) {
        for (uint i = 0; i < reads; ++i) {
            uint j = r + tid * reads + i;
            if (j < width) sum += float(x[base + j]);
            else if (reads == 8) sum += 0.f;
        }
    }
    float mean = qs_ln_sum(sum, sums, lane, group, threads) / float(width);
    float ss = 0.f;
    for (uint r = 0; r < width; r += stride) {
        for (uint i = 0; i < reads; ++i) {
            uint j = r + tid * reads + i;
            if (j >= width && reads == 4) continue;
            float d = (j < width ? float(x[base + j]) : mean) - mean;
            ss += d * d;
        }
    }
    float inv = metal::precise::rsqrt(qs_ln_sum(ss, sums, lane, group, threads) / float(width) + as_type<float>(p[1]));
    for (uint r = 0; r < width; r += stride) {
        for (uint i = 0; i < reads; ++i) {
            uint j = r + tid * reads + i;
            if (j >= width) continue;
            T scale = p[2] ? w[j] : T(1);
            T bias = p[3] ? b[j] : T(0);
            out[base+j] = scale * T((float(x[base+j]) - mean) * inv) + bias;
        }
    }
}
#define QS_LN(NAME, T) \
kernel void NAME(device const T* x [[buffer(0)]], device const T* w [[buffer(1)]], \
    device const T* b [[buffer(2)]], device T* y [[buffer(3)]], constant uint* p [[buffer(4)]], \
    uint row [[threadgroup_position_in_grid]], uint tid [[thread_position_in_threadgroup]], \
    uint threads [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]], \
    uint group [[simdgroup_index_in_threadgroup]]) { \
    threadgroup float sums[32]; \
    qs_ln_row(x,w,b,y,p,sums,row,tid,threads,lane,group); \
}
QS_LN(qs_ln_f32, float)
QS_LN(qs_ln_f16, half)
QS_LN(qs_ln_bf16, bfloat16_t)
#undef QS_LN

// One output per lane. K is traversed in increasing order in all three paths.
kernel void qs_interval_mm(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
    device const uint* ranges [[buffer(2)]], device float* y [[buffer(3)]],
    constant uint* p [[buffer(4)]], uint id [[thread_position_in_grid]]) {
    uint m=p[0], n=p[1], k=p[2], group=id/n/m, row=id/n%m, col=id%n;
    uint start=ranges[2*group], end=min(k,ranges[2*group+1]);
    float acc=0.f;
    for (uint j=start; j<end; ++j) acc += a[row*k+j]*b[j*n+col];
    y[id]=acc;
}

kernel void qs_mask_mm(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
    device const float* outmask [[buffer(2)]], device const float* left [[buffer(3)]],
    device const float* right [[buffer(4)]], device float* y [[buffer(5)]],
    constant uint* p [[buffer(6)]], uint id [[thread_position_in_grid]]) {
    uint m=p[0], n=p[1], k=p[2], bs=p[3], group=id/n/m, row=id/n%m, col=id%n;
    uint rm=group*((m+bs-1)/bs)+row/bs, cn=(n+bs-1)/bs, ck=(k+bs-1)/bs;
    float om=p[4]?outmask[rm*cn+col/bs]:1.f;
    float acc=0.f;
    if (om!=0.f) {
        for (uint j=0;j<k;++j) {
            float l=p[5]?left[rm*ck+j/bs]:1.f;
            float r=p[6]?right[(group*ck+j/bs)*cn+col/bs]:1.f;
            if (l!=0.f && r!=0.f) acc += (a[(group*m+row)*k+j]*l)*(b[(group*k+j)*n+col]*r);
        }
    }
    y[id]=acc*om;
}

constant float qs_levels[8]={0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f};
inline float qs_round4(float x) {
    float a=abs(x);
    for (uint i=0; i<7; ++i) {
        float mid=(qs_levels[i]+qs_levels[i+1])*.5f;
        if (a<mid || (a==mid && !(i&1))) return copysign(qs_levels[i],x);
    }
    return copysign(6.f,x);
}
kernel void qs_qq_groups(device const uint* data [[buffer(0)]], device const uchar* scales [[buffer(1)]],
    device const float* global [[buffer(2)]], device float* dst [[buffer(3)]],
    constant uint* p [[buffer(4)]], uint id [[thread_position_in_grid]]) {
    uint size=p[0], bits=p[1], base=id*size;
    float enc=p[3]?2688.f/global[0]:1.f;
    bool nv=size==16;
    float scale=0.f;
    if (p[2]) {
        scale=nv?qs_unpack_e4(scales[id]):(scales[id]==255?NAN:exp2(float(scales[id])-127.f));
    } else {
        float mx=0.f;
        for (uint i=0;i<size;++i) mx=max(mx,abs(as_type<float>(data[base+i])));
        float raw=(mx/(bits==4?6.f:448.f))*enc;
        scale=nv?qs_unpack_e4(qs_pack_e4(raw)):exp2(clamp(ceil(log2(raw)),-127.f,127.f));
    }
    float decoded=scale/enc;
    if (p[2]) decoded=p[3]?scale*(global[0]/2688.f):scale;
    for (uint i=0;i<size;++i) {
        uint pos=base+i;
        float val;
        if (p[2]) {
            uint code=(data[pos/(32/bits)] >> ((pos%(32/bits))*bits)) & ((1u<<bits)-1);
            val=bits==4?qs_levels[code&7]*(code&8?-1.f:1.f):qs_unpack_e4(uchar(code));
        } else {
            float x=scale==0.f?0.f:as_type<float>(data[pos])*(enc/scale);
            val=bits==4?qs_round4(x):qs_unpack_e4(qs_pack_e4(x));
        }
        float v=decoded*val;
        dst[pos]=p[4]==9?float(half(v)):p[4]==11?float(bfloat16_t(v)):v;
    }
}
kernel void qs_qq_dot(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
    device const uint* lhs [[buffer(2)]], device const uint* rhs [[buffer(3)]],
    device float* y [[buffer(4)]], constant uint* p [[buffer(5)]], uint id [[thread_position_in_grid]]) {
    uint m=p[0], n=p[1], k=p[2], group=id/n/m;
    uint l=p[3]?lhs[group]:0, r=p[3]?rhs[group]:0;
    if (l>=p[4] || r>=p[5]) { y[id]=NAN; return; }
    uint a=(l*m+id/n%m)*k, b=(r*n+id%n)*k;
    float acc=0.f;
    for (uint j=0;j<k;++j) acc += x[a+j]*w[b+j];
    y[id]=acc;
}
