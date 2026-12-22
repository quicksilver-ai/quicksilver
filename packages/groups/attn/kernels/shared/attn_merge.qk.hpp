// SPDX-License-Identifier: Apache-2.0
// Generic split-KV online-softmax merge kernels (`0 B` threadgroup SRAM, Metal 3.2+).
// Lane merge adapted from TensorFold (https://github.com/ashhart/TensorFold, Copyright (c) 2026 TensorFold contributors, MIT).
// See packages/groups/attn/NOTICE.

#include "qs_kernel.h"
#include <metal_stdlib>
#include <metal_simdgroup>

#ifndef QS_ATTN_MERGE_QK_HPP
#define QS_ATTN_MERGE_QK_HPP

using namespace metal;

struct QsAttnLaneMergeParams {
  int gqa;
  int ck;
  int pt;
  int w;
  int ncb;
  int ca;
  int rpa;
  int hkv;
};
static_assert(sizeof(QsAttnLaneMergeParams) == 32, "QsAttnLaneMergeParams size mismatch");

struct QsAttnSplitMergeParams {
  int hkv;
  int m_pad;
  int gqa;
  int tq;
  int nsplit;
  int head_dim;
  int _pad0;
  int _pad1;
};
static_assert(sizeof(QsAttnSplitMergeParams) == 32, "QsAttnSplitMergeParams size mismatch");

template <int D>
static inline void qs_attn_lane_merge_impl(
    const device float* poa,
    const device float* pma,
    const device float* pla,
    const device float* pob,
    const device float* pmb,
    const device float* plb,
    device bfloat* out,
    constant QsAttnLaneMergeParams& p,
    uint lane,
    uint hk,
    uint r) {
  if (int(hk) >= p.hkv || int(r) >= p.gqa * p.w) return;
  const int ct = p.pt / p.ck;
  constexpr int DP = D / 32;
  const int node = int(r) / p.gqa;
  const int g = int(r) % p.gqa;

  float m = -INFINITY;
  float l = 0.0f;
  float o[DP];
  #pragma clang loop unroll(full)
  for (int i = 0; i < DP; ++i) o[i] = 0.0f;

  for (int c = 0; c < ct; ++c) {
    const int64_t row = (int64_t(hk) * p.ca + c) * p.rpa + g * p.w + node;
    const float mc = pma[row];
    if (mc == -INFINITY) continue;
    const float lc = pla[row];
    const float nm = max(m, mc);
    const float e1 = (m == -INFINITY) ? 0.0f : fast::exp(m - nm);
    const float e2 = fast::exp(mc - nm);
    l = l * e1 + lc * e2;
    #pragma clang loop unroll(full)
    for (int i = 0; i < DP; ++i) {
      o[i] = o[i] * e1 + poa[row * D + int(lane) * DP + i] * e2;
    }
    m = nm;
  }

  for (int c = 0; c < p.ncb; ++c) {
    const int64_t row = ((int64_t(hk) * p.ncb + c) * p.w + node) * 16 + g;
    const float mc = pmb[row];
    if (mc == -INFINITY) continue;
    const float lc = plb[row];
    const float nm = max(m, mc);
    const float e1 = (m == -INFINITY) ? 0.0f : fast::exp(m - nm);
    const float e2 = fast::exp(mc - nm);
    l = l * e1 + lc * e2;
    #pragma clang loop unroll(full)
    for (int i = 0; i < DP; ++i) {
      o[i] = o[i] * e1 + pob[row * D + int(lane) * DP + i] * e2;
    }
    m = nm;
  }

  const int h = int(hk) * p.gqa + g;
  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  #pragma clang loop unroll(full)
  for (int i = 0; i < DP; ++i) {
    out[(int64_t(h) * p.w + node) * D + int(lane) * DP + i] = static_cast<bfloat>(o[i] * inv_l);
  }
}

template <int D>
static inline void qs_attn_split_merge_impl(
    const device float* po,
    const device float* pm,
    const device float* pl,
    device bfloat* out,
    constant QsAttnSplitMergeParams& p,
    uint lane,
    uint hk,
    uint row_idx) {
  const int mr = p.gqa * p.tq;
  if (int(hk) >= p.hkv || int(row_idx) >= mr) return;
  constexpr int DP = D / 32;
  float m = -INFINITY;
  float l = 0.0f;
  float o[DP];
  #pragma clang loop unroll(full)
  for (int i = 0; i < DP; ++i) o[i] = 0.0f;

  for (int s = 0; s < p.nsplit; ++s) {
    const int64_t slot = int64_t(hk) * p.nsplit + s;
    const float lc = pl[slot * p.m_pad + int(row_idx)];
    if (lc <= 0.0f) continue;
    const float mc = pm[slot * p.m_pad + int(row_idx)];
    const float nm = max(m, mc);
    const float e1 = (m == -INFINITY) ? 0.0f : metal::exp(m - nm);
    const float e2 = metal::exp(mc - nm);
    l = l * e1 + lc * e2;
    const int64_t o_base = (slot * p.m_pad + int(row_idx)) * D + int(lane) * DP;
    #pragma clang loop unroll(full)
    for (int i = 0; i < DP; ++i) {
      o[i] = o[i] * e1 + po[o_base + i] * e2;
    }
    m = nm;
  }

  const int g = int(row_idx) / p.tq;
  const int t = int(row_idx) % p.tq;
  const int h = int(hk) * p.gqa + g;
  const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
  const int64_t dst = (int64_t(h) * p.tq + t) * D + int(lane) * DP;
  #pragma clang loop unroll(full)
  for (int i = 0; i < DP; ++i) {
    out[dst + i] = static_cast<bfloat>(o[i] * inv_l);
  }
}

kernel void qs_attn_lane_merge_d256_bf16(
    const device float* poa [[buffer(0)]],
    const device float* pma [[buffer(1)]],
    const device float* pla [[buffer(2)]],
    const device float* pob [[buffer(3)]],
    const device float* pmb [[buffer(4)]],
    const device float* plb [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant QsAttnLaneMergeParams& p [[buffer(7)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  qs_attn_lane_merge_impl<256>(poa, pma, pla, pob, pmb, plb, out, p, lane, tgid.x, tgid.y);
}

kernel void qs_attn_split_merge_d128_bf16(
    const device float* po [[buffer(0)]],
    const device float* pm [[buffer(1)]],
    const device float* pl [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant QsAttnSplitMergeParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  qs_attn_split_merge_impl<128>(po, pm, pl, out, p, lane, tgid.x, tgid.y);
}

kernel void qs_attn_split_merge_d256_bf16(
    const device float* po [[buffer(0)]],
    const device float* pm [[buffer(1)]],
    const device float* pl [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant QsAttnSplitMergeParams& p [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint2 tgid [[threadgroup_position_in_grid]]) {
  qs_attn_split_merge_impl<256>(po, pm, pl, out, p, lane, tgid.x, tgid.y);
}

#endif // QS_ATTN_MERGE_QK_HPP
