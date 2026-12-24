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
// 7. Native bfloat sort gather (`qs_take_along_bf16`, #1190) — kept only for
//    legacy `mlx_sort_axis` until `sort.cpp` moves to Stock MLX `sort.metal`.
//    All other indexing kernels (`take`, `gather`, `take_along`, `put_along`,
//    `scatter*`, `masked_scatter`) moved to Stock MLX v0.33.0 (#1369).
// ---------------------------------------------------------------------------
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

struct QsAlongAxisParams {
    uint outer;
    uint src_axis;
    uint idx_axis;
    uint inner;
    uint idx_is_u32;
    uint val_is_scalar;
};

// ---------------------------------------------------------------------------
// 9. Affine Bitstream Unpack Helper (exact MLX bit-for-bit affine format)
//    group_size in {32, 64, 128}, bits in {2, 3, 4, 5, 6, 8}.
// ---------------------------------------------------------------------------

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

