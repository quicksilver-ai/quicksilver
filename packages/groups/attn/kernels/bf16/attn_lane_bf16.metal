// SPDX-License-Identifier: Apache-2.0
// Apple Metal 4.0 NAX BF16 Split-KV Lane Attention (`D=256`, `CK=512`, `TK=64`).
// Adapted from TensorFold (https://github.com/ashhart/TensorFold, Copyright (c) 2026 TensorFold contributors, MIT).
// See packages/groups/attn/NOTICE.
// Static threadgroup SRAM: PARTIAL = 0 B; TAIL = myP[16*64] (2 KiB) + KV[16*256] (8 KiB) = 10 KiB <= 16 KiB.
// Expects `attn_tiles.h` and `attn_score_hooks.h` to be prepended.

#ifndef QS_ATTN_LANE_BF16_METAL
#define QS_ATTN_LANE_BF16_METAL

using namespace metal;

// `QsAttnLanePartialParams` is generated from `packages/groups/attn/qs_attn_abi.zig` (`#519 D1`).

kernel void qs_attn_lane_partial_d256_bf16(
    const device bfloat* Qp [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    device float* PO [[buffer(3)]],
    device float* PM [[buffer(4)]],
    device float* PL [[buffer(5)]],
    constant QsAttnLanePartialParams& p [[buffer(6)]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  constexpr int D = 256;
  constexpr int CK = 512;
  constexpr int TK = 64;

  const int tile = int(tgid.z) * p.sg + int(sg);
  if (tile >= p.sga) return;
  const uint hk = tgid.x;
  const uint c = tgid.y;
  const int rp = 16 * p.sga;

  const short qid = short(lane >> 2);
  const short fm = (qid & 4) | short((lane >> 1) & 3);
  const short fn = ((qid & 2) | short(lane & 1)) * 4;
  const int r0 = tile * 16 + fm;
  const int r1 = r0 + 8;
  const int n0 = (r0 < p.gqa * p.nq) ? p.L : 0;
  const int n1 = (r1 < p.gqa * p.nq) ? p.L : 0;

  using namespace mpp::tensor_ops;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
      const_cast<device bfloat*>(Qp) + int64_t(hk) * p.gqa * p.nq * D,
      dextents<int32_t, 2>(D, p.gqa * p.nq));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tK(
      const_cast<device bfloat*>(K) + int64_t(hk) * p.k_sh,
      dextents<int32_t, 2>(D, p.L),
      array<int32_t, 2>({1, int32_t(p.k_ss)}));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tV(
      const_cast<device bfloat*>(V) + int64_t(hk) * p.v_sh,
      dextents<int32_t, 2>(D, p.L),
      array<int32_t, 2>({1, int32_t(p.v_ss)}));

  using p_tensor = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;
  constexpr auto dS = matmul2d_descriptor(16, TK, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto dO = matmul2d_descriptor(16, 128, TK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dS, execution_simdgroup> opS;
  matmul2d<dO, execution_simdgroup> opO;

  auto aQ = tQ.slice(0, tile * 16);
  auto bV0 = tV.slice(0, 0);
  auto Olo = opO.template get_destination_cooperative_tensor<p_tensor, decltype(bV0), float>();
  auto Ohi = opO.template get_destination_cooperative_tensor<p_tensor, decltype(bV0), float>();
  for (int i = 0; i < 64; ++i) {
    Olo[i] = 0.0f;
    Ohi[i] = 0.0f;
  }

  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
  const int kbeg = int(c) * CK;
  const int kend = min(kbeg + CK, p.L);
  for (int kt = kbeg; kt < kend; kt += TK) {
    auto bK = tK.slice(0, kt);
    auto S = opS.template get_destination_cooperative_tensor<decltype(aQ), decltype(bK), float>();
    opS.run(aQ, bK, S);

    float s[TK / 2];
    for (int i = 0; i < TK / 2; ++i) {
      const int key = kt + (i >> 3) * 16 + fn + (i & 3);
      s[i] = (key < ((i & 4) ? n1 : n0)) ? (S[i] * p.scale) : -INFINITY;
    }

    float x0 = -INFINITY, x1 = -INFINITY;
    for (int i = 0; i < TK / 2; ++i) {
      if (i & 4) x1 = max(x1, s[i]);
      else x0 = max(x0, s[i]);
    }
    x0 = max(x0, simd_shuffle_xor(x0, ushort(1)));
    x0 = max(x0, simd_shuffle_xor(x0, ushort(8)));
    x1 = max(x1, simd_shuffle_xor(x1, ushort(1)));
    x1 = max(x1, simd_shuffle_xor(x1, ushort(8)));

    const float nm0 = max(m0, x0), nm1 = max(m1, x1);
    const float f0 = qs_softmax_rescale_tile_fast_f32(x0, m0, nm0);
    const float f1 = qs_softmax_rescale_tile_fast_f32(x1, m1, nm1);

    float prob[TK / 2];
    for (int i = 0; i < TK / 2; ++i) {
      prob[i] = qs_softmax_prob_fast_f32(s[i], (i & 4) ? nm1 : nm0);
    }

    float y0 = 0.0f, y1 = 0.0f;
    for (int b = 0; b < TK / 16; ++b) {
      y0 += (prob[b * 8] + prob[b * 8 + 1]) + (prob[b * 8 + 2] + prob[b * 8 + 3]);
      y1 += (prob[b * 8 + 4] + prob[b * 8 + 5]) + (prob[b * 8 + 6] + prob[b * 8 + 7]);
    }
    y0 += simd_shuffle_xor(y0, ushort(1));
    y0 += simd_shuffle_xor(y0, ushort(8));
    y1 += simd_shuffle_xor(y1, ushort(1));
    y1 += simd_shuffle_xor(y1, ushort(8));

    if (x0 != -INFINITY) { l0 = l0 * f0 + y0; m0 = nm0; }
    if (x1 != -INFINITY) { l1 = l1 * f1 + y1; m1 = nm1; }

    auto Pc = opS.template get_destination_cooperative_tensor<decltype(aQ), decltype(bK), half>();
    for (int i = 0; i < TK / 2; ++i) Pc[i] = half(prob[i]);
    auto Pin = opO.template get_left_input_cooperative_tensor<half, bfloat, float>(Pc);
    for (int i = 0; i < 64; ++i) {
      const float f = (i & 4) ? f1 : f0;
      Olo[i] *= f;
      Ohi[i] *= f;
    }

    auto bVlo = tV.slice(0, kt);
    auto bVhi = tV.slice(128, kt);
    opO.run(Pin, bVlo, Olo);
    opO.run(Pin, bVhi, Ohi);
  }

  const int64_t base = (int64_t(hk) * p.nch + int64_t(c)) * rp;
  for (int q = 0; q < 16; ++q) {
    device float* dst = PO + (base + tile * 16 + fm + (q & 1) * 8) * D + (q >> 1) * 16 + fn;
    *(device float4*)dst = float4(Olo[4 * q], Olo[4 * q + 1], Olo[4 * q + 2], Olo[4 * q + 3]);
    *(device float4*)(dst + 128) = float4(Ohi[4 * q], Ohi[4 * q + 1], Ohi[4 * q + 2], Ohi[4 * q + 3]);
  }
  if ((lane & 9) == 0) {
    PM[base + r0] = m0;
    PL[base + r0] = l0;
    PM[base + r1] = m1;
    PL[base + r1] = l1;
  }
}

// #1590 M5 Ultra speed exception: `qs_attn_lane_partial_d256_bf16` remains standalone (+2.7%
// on KGDAG) while `attn_lane_tail_d256_bf16` (#488 hoisted `qT`, -11.1%) and
// `attn_lane_merge_d256_bf16` run via KGDAG (`attn_lane_bf16_core.qkh.hpp`, `attn_merge_core.qkh.hpp`).
#endif // QS_ATTN_LANE_BF16_METAL
