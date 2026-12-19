// SPDX-License-Identifier: Apache-2.0
// Single-owner foundation copy/embed/slice/concat2/fill/cast/tile kernels
// (migrated verbatim from src/metal/qs_ops.metal).
#include <metal_stdlib>
#include <metal_math>

using namespace metal;

typedef bfloat bfloat16_t;
typedef half float16_t;

// ---------------------------------------------------------------------------
// 1. Embedding Lookup (`qs_embed_take_bf16`) & Fused Tile (`qs_embed_take_tile_bf16`)
// ---------------------------------------------------------------------------
struct QsEmbedParams {
    uint M;
    uint H;
    uint V;
    uint tile_copies; // 1 for plain take, hc_count (4) for fused Seg-0 take+tile
};

kernel void qs_embed_take_bf16(
    const device bfloat16_t* table [[buffer(0)]],
    const device int* ids          [[buffer(1)]],
    device bfloat16_t* out         [[buffer(2)]],
    constant QsEmbedParams& p      [[buffer(3)]],
    uint2 gid                      [[thread_position_in_grid]]) {
    const uint m = gid.y;
    const uint h8 = gid.x;
    if (m >= p.M) return;
    int id = ids[m];
    if (id < 0) id += int(p.V);
    const uint uid = (id >= 0 && uint(id) < p.V) ? uint(id) : 0u;

    const uint h_base = h8 * 8u;
    if (h_base >= p.H) return;

    const device bfloat16_t* src = table + size_t(uid) * size_t(p.H) + h_base;
    const uint copies = p.tile_copies;
    const bool aligned16 = (h_base + 8u <= p.H) && ((p.H & 7u) == 0u) &&
                           ((reinterpret_cast<ulong>(table) & 15ul) == 0ul) &&
                           ((reinterpret_cast<ulong>(out) & 15ul) == 0ul);
    if (aligned16) {
        const uint4 v = *(const device uint4*)src;
        for (uint c = 0; c < copies; ++c) {
            device bfloat16_t* dst = out + (size_t(m) * size_t(copies) + size_t(c)) * size_t(p.H) + h_base;
            *(device uint4*)dst = v;
        }
    } else {
        for (uint k = 0; k < 8u && h_base + k < p.H; ++k) {
            const bfloat16_t val = src[k];
            for (uint c = 0; c < copies; ++c) {
                out[(size_t(m) * size_t(copies) + size_t(c)) * size_t(p.H) + h_base + k] = val;
            }
        }
    }
}

kernel void qs_embed_take_f32(
    const device float* table  [[buffer(0)]],
    const device int* ids      [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant QsEmbedParams& p  [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    const uint m = gid.y;
    const uint h = gid.x;
    if (m >= p.M || h >= p.H) return;
    int id = ids[m];
    if (id < 0) id += int(p.V);
    const uint uid = (id >= 0 && uint(id) < p.V) ? uint(id) : 0u;
    const float val = table[size_t(uid) * size_t(p.H) + h];
    for (uint c = 0; c < p.tile_copies; ++c) {
        out[(size_t(m) * size_t(p.tile_copies) + size_t(c)) * size_t(p.H) + h] = val;
    }
}

// Vectorized axis-0 row gather for contiguous BF16 tables when inner row bytes is a multiple
// of 32 bytes (16 BF16s = 2 x 128-bit uint4 loads/stores per thread). Covers embedding lookup
// (D=2048 -> 128 threads/row) and multi-dim PLE gathers ([V, L, D]) for int32/uint32 indices.
struct QsTakeAxisVec16Params {
    uint M;          // number of indices
    uint inner_v16;  // inner_elems / 16 (each unit = 16 bf16 = 32 bytes)
    uint V;          // table.shape[0]
    uint idx_is_u32; // 0 = int32 (negative indices wrap), 1 = uint32
};

kernel void qs_take_axis_vec16_bf16(
    const device bfloat16_t* table      [[buffer(0)]],
    const device uint* ids_raw          [[buffer(1)]],
    device bfloat16_t* out              [[buffer(2)]],
    constant QsTakeAxisVec16Params& p   [[buffer(3)]],
    uint2 gid                           [[thread_position_in_grid]]) {
    const uint v16 = gid.x;
    const uint m = gid.y;
    if (v16 >= p.inner_v16 || m >= p.M) return;

    uint uid = 0u;
    if (p.idx_is_u32 != 0u) {
        const uint raw_id = ids_raw[m];
        uid = (raw_id < p.V) ? raw_id : 0u;
    } else {
        int id = as_type<int>(ids_raw[m]);
        if (id < 0) id += int(p.V);
        uid = (id >= 0 && uint(id) < p.V) ? uint(id) : 0u;
    }

    const bool aligned16 = ((reinterpret_cast<ulong>(table) & 15ul) == 0ul) &&
                           ((reinterpret_cast<ulong>(out) & 15ul) == 0ul);
    if (aligned16) {
        const size_t row_u4 = size_t(p.inner_v16) * 2ul;
        const size_t elem_u4 = size_t(v16) * 2ul;
        const device uint4* src = reinterpret_cast<const device uint4*>(table) + size_t(uid) * row_u4 + elem_u4;
        device uint4* dst = reinterpret_cast<device uint4*>(out) + size_t(m) * row_u4 + elem_u4;
        const uint4 v0 = src[0];
        const uint4 v1 = src[1];
        dst[0] = v0;
        dst[1] = v1;
    } else {
        const size_t row_elems = size_t(p.inner_v16) * 16ul;
        const size_t elem_base = size_t(v16) * 16ul;
        const device bfloat16_t* src = table + size_t(uid) * row_elems + elem_base;
        device bfloat16_t* dst = out + size_t(m) * row_elems + elem_base;
        for (uint k = 0; k < 16u; ++k) {
            dst[k] = src[k];
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Strided 3D Slice Copy (`qs_strided_slice_copy_bf16`)
//    Extracts `[B, q_start : q_start + E_d, H]` -> contiguous `[B * E_d, H]`.
// ---------------------------------------------------------------------------
struct QsSliceCopyParams {
    uint B;
    uint Q;
    uint q_start;
    uint E_d;
    uint H;
    uint _pad;
};

kernel void qs_strided_slice_copy_bf16(
    const device bfloat16_t* src   [[buffer(0)]],
    device bfloat16_t* dst         [[buffer(1)]],
    constant QsSliceCopyParams& p  [[buffer(2)]],
    uint2 gid                      [[thread_position_in_grid]]) {
    const uint out_row = gid.y; // 0 .. B * E_d - 1
    const uint h8 = gid.x;
    const uint total_rows = p.B * p.E_d;
    if (out_row >= total_rows) return;
    const uint b = out_row / p.E_d;
    const uint e = out_row - b * p.E_d;
    const uint in_row = b * p.Q + (p.q_start + e);
    const uint h_base = h8 * 8u;
    if (h_base >= p.H) return;

    const device bfloat16_t* sp = src + size_t(in_row) * size_t(p.H) + h_base;
    device bfloat16_t* dp = dst + size_t(out_row) * size_t(p.H) + h_base;
    const bool aligned16 = (h_base + 8u <= p.H) && ((p.H & 7u) == 0u) &&
                           ((reinterpret_cast<ulong>(sp) & 15ul) == 0ul) &&
                           ((reinterpret_cast<ulong>(dp) & 15ul) == 0ul);
    if (aligned16) {
        *(device uint4*)dp = *(const device uint4*)sp;
    } else {
        for (uint k = 0; k < 8u && h_base + k < p.H; ++k) dp[k] = sp[k];
    }
}

// ---------------------------------------------------------------------------
// 6. Generic 2-Input Concat Along Axis (`qs_concat2_bf16`, `qs_concat2_f32`)
//    Logical shape: A = [outer, a_dim, inner], B = [outer, b_dim, inner]
//    Output:        O = [outer, a_dim + b_dim, inner]
// ---------------------------------------------------------------------------
struct QsConcatParams {
    uint outer;
    uint a_dim;
    uint b_dim;
    uint inner;
};

kernel void qs_concat2_bf16(
    const device bfloat16_t* a [[buffer(0)]],
    const device bfloat16_t* b [[buffer(1)]],
    device bfloat16_t* out     [[buffer(2)]],
    constant QsConcatParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    const uint out_dim = p.a_dim + p.b_dim;
    const uint total = p.outer * out_dim * p.inner;
    if (tid >= total) return;
    const uint in_idx = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint d = rem % out_dim;
    const uint o = rem / out_dim;
    if (d < p.a_dim) {
        out[tid] = a[(size_t(o) * size_t(p.a_dim) + size_t(d)) * size_t(p.inner) + size_t(in_idx)];
    } else {
        out[tid] = b[(size_t(o) * size_t(p.b_dim) + size_t(d - p.a_dim)) * size_t(p.inner) + size_t(in_idx)];
    }
}

kernel void qs_concat2_f32(
    const device float* a      [[buffer(0)]],
    const device float* b      [[buffer(1)]],
    device float* out          [[buffer(2)]],
    constant QsConcatParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    const uint out_dim = p.a_dim + p.b_dim;
    const uint total = p.outer * out_dim * p.inner;
    if (tid >= total) return;
    const uint in_idx = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint d = rem % out_dim;
    const uint o = rem / out_dim;
    if (d < p.a_dim) {
        out[tid] = a[(size_t(o) * size_t(p.a_dim) + size_t(d)) * size_t(p.inner) + size_t(in_idx)];
    } else {
        out[tid] = b[(size_t(o) * size_t(p.b_dim) + size_t(d - p.a_dim)) * size_t(p.inner) + size_t(in_idx)];
    }
}

kernel void qs_concat2_u8(
    const device uchar* a      [[buffer(0)]],
    const device uchar* b      [[buffer(1)]],
    device uchar* out          [[buffer(2)]],
    constant QsConcatParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    const uint sum_dim = p.a_dim + p.b_dim;
    const uint total = p.outer * sum_dim * p.inner;
    if (tid >= total) return;
    const uint in_idx = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint ax = rem % sum_dim;
    const uint o = rem / sum_dim;
    if (ax < p.a_dim) {
        out[tid] = a[(size_t(o) * size_t(p.a_dim) + size_t(ax)) * size_t(p.inner) + size_t(in_idx)];
    } else {
        out[tid] = b[(size_t(o) * size_t(p.b_dim) + size_t(ax - p.a_dim)) * size_t(p.inner) + size_t(in_idx)];
    }
}

kernel void qs_concat2_vec16(
    const device uint4* a      [[buffer(0)]],
    const device uint4* b      [[buffer(1)]],
    device uint4* out          [[buffer(2)]],
    constant QsConcatParams& p [[buffer(3)]],
    uint2 gid                  [[thread_position_in_grid]]) {
    const uint vx = gid.x;
    const uint row = gid.y;
    const uint sum_dim = p.a_dim + p.b_dim;
    const uint total_rows = p.outer * sum_dim;
    if (vx >= p.inner || row >= total_rows) return;
    const uint ax = row % sum_dim;
    const uint o = row / sum_dim;
    const size_t dst_idx = size_t(row) * size_t(p.inner) + size_t(vx);
    if (ax < p.a_dim) {
        out[dst_idx] = a[(size_t(o) * size_t(p.a_dim) + size_t(ax)) * size_t(p.inner) + size_t(vx)];
    } else {
        out[dst_idx] = b[(size_t(o) * size_t(p.b_dim) + size_t(ax - p.a_dim)) * size_t(p.inner) + size_t(vx)];
    }
}

struct QsElemParams {
    uint count;
    uint op;     // 0=add, 1=mul, 2=silu_mul
    float val_f;
    uint val_u;
};

kernel void qs_fill_bf16(
    device bfloat16_t* out   [[buffer(0)]],
    constant QsElemParams& p [[buffer(1)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    out[tid] = bfloat16_t(p.val_f);
}

kernel void qs_fill_u32(
    device uint* out         [[buffer(0)]],
    constant QsElemParams& p [[buffer(1)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    out[tid] = p.val_u;
}

kernel void qs_fill_f32(
    device float* out        [[buffer(0)]],
    constant QsElemParams& p [[buffer(1)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    out[tid] = p.val_f;
}

kernel void qs_fill_bf16_vec8(
    device bfloat16_t* out   [[buffer(0)]],
    constant QsElemParams& p [[buffer(1)]],
    uint tid                 [[thread_position_in_grid]]) {
    const size_t base = size_t(tid) * 8ul;
    const size_t cnt = size_t(p.count);
    if (base >= cnt) return;
    const bfloat16_t bv = bfloat16_t(p.val_f);
    if (base + 8ul <= cnt && ((reinterpret_cast<ulong>(out) & 15ul) == 0ul)) {
        const ushort raw16 = as_type<ushort>(bv);
        const uint packed = uint(raw16) | (uint(raw16) << 16u);
        *(device uint4*)(out + base) = uint4(packed);
    } else {
        const size_t lim = min(8ul, cnt - base);
        for (size_t i = 0ul; i < lim; ++i) {
            out[base + i] = bv;
        }
    }
}

kernel void qs_fill_u32_vec4(
    device uint* out         [[buffer(0)]],
    constant QsElemParams& p [[buffer(1)]],
    uint tid                 [[thread_position_in_grid]]) {
    const size_t base = size_t(tid) * 4ul;
    const size_t cnt = size_t(p.count);
    if (base >= cnt) return;
    if (base + 4ul <= cnt && ((reinterpret_cast<ulong>(out) & 15ul) == 0ul)) {
        *(device uint4*)(out + base) = uint4(p.val_u);
    } else {
        const size_t lim = min(4ul, cnt - base);
        for (size_t i = 0ul; i < lim; ++i) {
            out[base + i] = p.val_u;
        }
    }
}

kernel void qs_fill_u32_vec16(
    device uint* out         [[buffer(0)]],
    constant QsElemParams& p [[buffer(1)]],
    uint tid                 [[thread_position_in_grid]]) {
    const size_t base = size_t(tid) * 16ul;
    const size_t cnt = size_t(p.count);
    if (base >= cnt) return;
    const uint4 v = uint4(p.val_u);
    if (base + 16ul <= cnt && ((reinterpret_cast<ulong>(out) & 15ul) == 0ul)) {
        device uint4* dst = (device uint4*)(out + base);
        dst[0] = v;
        dst[1] = v;
        dst[2] = v;
        dst[3] = v;
    } else if ((reinterpret_cast<ulong>(out) & 15ul) == 0ul) {
        size_t pos = base;
        while (pos + 4ul <= cnt) {
            *(device uint4*)(out + pos) = v;
            pos += 4ul;
        }
        while (pos < cnt) {
            out[pos++] = p.val_u;
        }
    } else {
        const size_t lim = min(16ul, cnt - base);
        for (size_t i = 0ul; i < lim; ++i) {
            out[base + i] = p.val_u;
        }
    }
}

kernel void qs_fill_f32_vec4(
    device float* out        [[buffer(0)]],
    constant QsElemParams& p [[buffer(1)]],
    uint tid                 [[thread_position_in_grid]]) {
    const size_t base = size_t(tid) * 4ul;
    const size_t cnt = size_t(p.count);
    if (base >= cnt) return;
    if (base + 4ul <= cnt && ((reinterpret_cast<ulong>(out) & 15ul) == 0ul)) {
        *(device uint4*)(out + base) = uint4(as_type<uint>(p.val_f));
    } else {
        const size_t lim = min(4ul, cnt - base);
        for (size_t i = 0ul; i < lim; ++i) {
            out[base + i] = p.val_f;
        }
    }
}

kernel void qs_cast_bf16_to_f32(
    const device bfloat16_t* src [[buffer(0)]],
    device float* dst            [[buffer(1)]],
    constant QsElemParams& p     [[buffer(2)]],
    uint tid                     [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    dst[tid] = float(src[tid]);
}

kernel void qs_cast_f32_to_bf16(
    const device float* src  [[buffer(0)]],
    device bfloat16_t* dst   [[buffer(1)]],
    constant QsElemParams& p [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    dst[tid] = bfloat16_t(src[tid]);
}

struct QsTileParams {
    uint outer;
    uint inner;
    uint reps;
    uint _pad;
};

kernel void qs_tile_bf16(
    const device bfloat16_t* src [[buffer(0)]],
    device bfloat16_t* dst       [[buffer(1)]],
    constant QsTileParams& p     [[buffer(2)]],
    uint tid                     [[thread_position_in_grid]]) {
    const uint total = p.outer * p.reps * p.inner;
    if (tid >= total) return;
    const uint in_idx = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint o = rem / p.reps;
    dst[tid] = src[size_t(o) * size_t(p.inner) + size_t(in_idx)];
}

struct QsStridedCopyParams {
    uint total;
    uint ndim;
    int shape[8];
    int64_t strides[8];
};

kernel void qs_copy_strided_bf16(
    const device bfloat16_t* src       [[buffer(0)]],
    device bfloat16_t* dst             [[buffer(1)]],
    constant QsStridedCopyParams& p    [[buffer(2)]],
    uint tid                           [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    uint rem = tid;
    int64_t off = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        off += int64_t(idx) * p.strides[d];
    }
    dst[tid] = src[off];
}

kernel void qs_copy_strided_f32(
    const device float* src            [[buffer(0)]],
    device float* dst                  [[buffer(1)]],
    constant QsStridedCopyParams& p    [[buffer(2)]],
    uint tid                           [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    uint rem = tid;
    int64_t off = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        off += int64_t(idx) * p.strides[d];
    }
    dst[tid] = src[off];
}

kernel void qs_copy_strided_u16(
    const device ushort* src           [[buffer(0)]],
    device ushort* dst                 [[buffer(1)]],
    constant QsStridedCopyParams& p    [[buffer(2)]],
    uint tid                           [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    uint rem = tid;
    int64_t off = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        off += int64_t(idx) * p.strides[d];
    }
    dst[tid] = src[off];
}

kernel void qs_copy_strided_u32(
    const device uint* src             [[buffer(0)]],
    device uint* dst                   [[buffer(1)]],
    constant QsStridedCopyParams& p    [[buffer(2)]],
    uint tid                           [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    uint rem = tid;
    int64_t off = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        off += int64_t(idx) * p.strides[d];
    }
    dst[tid] = src[off];
}

kernel void qs_copy_strided_u8(
    const device uchar* src            [[buffer(0)]],
    device uchar* dst                  [[buffer(1)]],
    constant QsStridedCopyParams& p    [[buffer(2)]],
    uint tid                           [[thread_position_in_grid]]) {
    if (tid >= p.total) return;
    uint rem = tid;
    int64_t off = 0;
    for (int d = int(p.ndim) - 1; d >= 0; --d) {
        const uint dim = uint(p.shape[d]);
        const uint idx = rem % dim;
        rem /= dim;
        off += int64_t(idx) * p.strides[d];
    }
    dst[tid] = src[off];
}

kernel void qs_concat2_u16(
    const device ushort* a     [[buffer(0)]],
    const device ushort* b     [[buffer(1)]],
    device ushort* out         [[buffer(2)]],
    constant QsConcatParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    const uint sum_dim = p.a_dim + p.b_dim;
    const uint total = p.outer * sum_dim * p.inner;
    if (tid >= total) return;
    const uint in_idx = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint ax = rem % sum_dim;
    const uint o = rem / sum_dim;
    if (ax < p.a_dim) {
        out[tid] = a[(size_t(o) * size_t(p.a_dim) + size_t(ax)) * size_t(p.inner) + size_t(in_idx)];
    } else {
        out[tid] = b[(size_t(o) * size_t(p.b_dim) + size_t(ax - p.a_dim)) * size_t(p.inner) + size_t(in_idx)];
    }
}

kernel void qs_concat2_u32(
    const device uint* a       [[buffer(0)]],
    const device uint* b       [[buffer(1)]],
    device uint* out           [[buffer(2)]],
    constant QsConcatParams& p [[buffer(3)]],
    uint tid                   [[thread_position_in_grid]]) {
    const uint sum_dim = p.a_dim + p.b_dim;
    const uint total = p.outer * sum_dim * p.inner;
    if (tid >= total) return;
    const uint in_idx = tid % p.inner;
    const uint rem = tid / p.inner;
    const uint ax = rem % sum_dim;
    const uint o = rem / sum_dim;
    if (ax < p.a_dim) {
        out[tid] = a[(size_t(o) * size_t(p.a_dim) + size_t(ax)) * size_t(p.inner) + size_t(in_idx)];
    } else {
        out[tid] = b[(size_t(o) * size_t(p.b_dim) + size_t(ax - p.a_dim)) * size_t(p.inner) + size_t(in_idx)];
    }
}

kernel void qs_cast_u32_to_u32(
    const device uint* src   [[buffer(0)]],
    device uint* dst         [[buffer(1)]],
    constant QsElemParams& p [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    dst[tid] = src[tid];
}

kernel void qs_cast_i32_to_f32(
    const device int* src    [[buffer(0)]],
    device float* dst        [[buffer(1)]],
    constant QsElemParams& p [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    dst[tid] = float(src[tid]);
}

kernel void qs_cast_f32_to_i32(
    const device float* src  [[buffer(0)]],
    device int* dst          [[buffer(1)]],
    constant QsElemParams& p [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    dst[tid] = int(src[tid]);
}

kernel void qs_cast_i32_to_bf16(
    const device int* src    [[buffer(0)]],
    device bfloat16_t* dst   [[buffer(1)]],
    constant QsElemParams& p [[buffer(2)]],
    uint tid                 [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    dst[tid] = bfloat16_t(float(src[tid]));
}

kernel void qs_cast_bf16_to_i32(
    const device bfloat16_t* src [[buffer(0)]],
    device int* dst              [[buffer(1)]],
    constant QsElemParams& p     [[buffer(2)]],
    uint tid                     [[thread_position_in_grid]]) {
    if (tid >= p.count) return;
    dst[tid] = int(float(src[tid]));
}

