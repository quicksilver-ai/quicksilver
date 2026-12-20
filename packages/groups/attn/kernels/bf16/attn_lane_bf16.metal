// SPDX-License-Identifier: Apache-2.0
// Apple Metal 4.0 NAX BF16 Split-KV Lane Attention (`D=256`, `CK=512`, `TK=64`).
// Adapted from TensorFold (https://github.com/ashhart/TensorFold, Copyright (c) 2026 TensorFold contributors, MIT).
// See packages/groups/attn/NOTICE.
// Static threadgroup SRAM: PARTIAL = 0 B; TAIL = myP[16*64] (2 KiB) + KV[16*256] (8 KiB) = 10 KiB <= 16 KiB.
// Expects `attn_tiles.h` and `attn_score_hooks.h` to be prepended.

#ifndef QS_ATTN_LANE_BF16_METAL
#define QS_ATTN_LANE_BF16_METAL

using namespace metal;

struct QsAttnLanePartialParams {
  int L;
  int nch;
  int nq;
  int sga;
  int gqa;
  int sg;
  float scale;
  int _pad;
  int64_t k_sh;
  int64_t k_ss;
  int64_t v_sh;
  int64_t v_ss;
};
static_assert(sizeof(QsAttnLanePartialParams) == 64, "QsAttnLanePartialParams size mismatch");
static_assert(__builtin_offsetof(QsAttnLanePartialParams, k_sh) == 32, "QsAttnLanePartialParams k_sh offset mismatch");

struct QsAttnLaneTailParams {
  int P;
  int PT;
  int W;
  int ncb;
  int ca;
  int rpa;
  int gqa;
  int maxd;
  int tsg;
  float scale;
  int64_t k_sh;
  int64_t k_ss;
  int64_t v_sh;
  int64_t v_ss;
};
static_assert(sizeof(QsAttnLaneTailParams) == 72, "QsAttnLaneTailParams size mismatch");
static_assert(__builtin_offsetof(QsAttnLaneTailParams, k_sh) == 40, "QsAttnLaneTailParams k_sh offset mismatch");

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
    const float f0 = (x0 == -INFINITY) ? 1.0f : fast::exp(m0 - nm0);
    const float f1 = (x1 == -INFINITY) ? 1.0f : fast::exp(m1 - nm1);

    float prob[TK / 2];
    for (int i = 0; i < TK / 2; ++i) {
      prob[i] = (s[i] == -INFINITY) ? 0.0f : fast::exp(s[i] - ((i & 4) ? nm1 : nm0));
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

kernel void qs_attn_lane_tail_d256_bf16(
    const device bfloat* QB [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    const device int* paths [[buffer(3)]],
    const device int* depths [[buffer(4)]],
    const device float* POA [[buffer(5)]],
    const device float* PMA [[buffer(6)]],
    const device float* PLA [[buffer(7)]],
    device float* PO [[buffer(8)]],
    device float* PM [[buffer(9)]],
    device float* PL [[buffer(10)]],
    constant QsAttnLaneTailParams& p [[buffer(11)]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort tsg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tgid [[threadgroup_position_in_grid]]) {
  constexpr int D = 256;
  constexpr int CK = 512;
  constexpr int TK = 64;
  constexpr int K_STAGE_ROWS = 16;
  constexpr int V_STAGE_ROWS = 32;

  const uint hk = tgid.x;
  const uint cb = tgid.y;
  const uint node = tgid.z;
  const int depth = clamp(depths[node], 0, p.maxd - 1);
  const int nmax = p.P + depth + 1;

  const short qid = short(lane >> 2);
  const short fm = (qid & 4) | short((lane >> 1) & 3);
  const short fn = ((qid & 2) | short(lane & 1)) * 4;
  const int r0 = fm;
  const int r1 = fm + 8;
  const int n0 = (r0 < p.gqa) ? nmax : 0;
  const int n1 = (r1 < p.gqa) ? nmax : 0;

  threadgroup half myP[16 * 64];
  threadgroup bfloat KV[16 * 256];

  const device bfloat* kbase = K + int64_t(hk) * p.k_sh;
  const device bfloat* vbase = V + int64_t(hk) * p.v_sh;

  using namespace mpp::tensor_ops;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tQ(
      const_cast<device bfloat*>(QB) + (int64_t(hk) * p.gqa * p.W + int64_t(node)) * D,
      dextents<int32_t, 2>(D, p.gqa),
      array<int32_t, 2>({1, int32_t(p.W * D)}));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tK16(
      KV, dextents<int32_t, 2>(D, K_STAGE_ROWS));
  tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline> tV32(
      KV, dextents<int32_t, 2>(128, V_STAGE_ROWS));
  tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tP(
      myP, dextents<int32_t, 2>(TK, 16));

  constexpr auto dS = matmul2d_descriptor(16, K_STAGE_ROWS, D, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto dO = matmul2d_descriptor(16, 128, V_STAGE_ROWS, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dS, execution_simdgroup> opS;
  matmul2d<dO, execution_simdgroup> opO;

  auto tP0 = tP.slice(0, 0);
  auto Olo = opO.template get_destination_cooperative_tensor<decltype(tP0), decltype(tV32), float>();
  auto Ohi = opO.template get_destination_cooperative_tensor<decltype(tP0), decltype(tV32), float>();
  for (int i = 0; i < 64; ++i) {
    Olo[i] = 0.0f;
    Ohi[i] = 0.0f;
  }

  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.0f, l1 = 0.0f;
  const int c0 = p.PT / CK;
  const int c = c0 + int(cb);
  const int kbeg = max(c * CK, p.PT);
  const int kend = min((c + 1) * CK, nmax);

  if (tsg == 0 && cb == 0 && p.PT > c0 * CK) {
    const int64_t baseA = (int64_t(hk) * p.ca + c0) * p.rpa + int64_t(node);
    for (int q = 0; q < 16; ++q) {
      const int row = fm + (q & 1) * 8;
      if (row >= p.gqa) continue;
      const device float* src = POA + (baseA + int64_t(row) * p.W) * D + (q >> 1) * 16 + fn;
      for (int j = 0; j < 4; ++j) {
        Olo[4 * q + j] = src[j];
        Ohi[4 * q + j] = src[128 + j];
      }
    }
    if (r0 < p.gqa) { m0 = PMA[baseA + int64_t(r0) * p.W]; l0 = PLA[baseA + int64_t(r0) * p.W]; }
    if (r1 < p.gqa) { m1 = PMA[baseA + int64_t(r1) * p.W]; l1 = PLA[baseA + int64_t(r1) * p.W]; }
  }

  const uint stride_threads = uint(32 * p.tsg);
  for (int kt = kbeg; kt < kend; kt += TK) {
    float sraw[TK / 2];
    for (int h = 0; h < TK / K_STAGE_ROWS; ++h) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint e = tid; e < uint(K_STAGE_ROWS * (D / 8)); e += stride_threads) {
        const int row = int(e) / (D / 8);
        const int col = (int(e) % (D / 8)) * 8;
        const int logical_k = kt + h * K_STAGE_ROWS + row;
        const int phys = qs_attn::TreePathResolver::resolve(logical_k, p.P, nmax, node, p.maxd, paths);
        ((threadgroup vec<bfloat, 8>*)KV)[e] =
            (phys >= 0) ? *(const device vec<bfloat, 8>*)(kbase + int64_t(phys) * p.k_ss + col) : vec<bfloat, 8>(0);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tsg == 0) {
        auto S = opS.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK16), float>();
        opS.run(tQ, tK16, S);
        for (int i = 0; i < 8; ++i) sraw[h * 8 + i] = S[i];
      }
    }

    if (tsg == 0) {
      float s[TK / 2];
      for (int i = 0; i < TK / 2; ++i) {
        const int key = kt + (i >> 3) * 16 + fn + (i & 3);
        s[i] = (key < ((i & 4) ? n1 : n0)) ? (sraw[i] * p.scale) : -INFINITY;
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
      const float f0 = (x0 == -INFINITY) ? 1.0f : fast::exp(m0 - nm0);
      const float f1 = (x1 == -INFINITY) ? 1.0f : fast::exp(m1 - nm1);

      float prob[TK / 2];
      for (int i = 0; i < TK / 2; ++i) {
        prob[i] = (s[i] == -INFINITY) ? 0.0f : fast::exp(s[i] - ((i & 4) ? nm1 : nm0));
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

      for (int f = 0; f < TK / 16; ++f) {
        for (int i = 0; i < 4; ++i) {
          myP[fm * TK + f * 16 + fn + i] = half(prob[f * 8 + i]);
          myP[(fm + 8) * TK + f * 16 + fn + i] = half(prob[f * 8 + 4 + i]);
        }
      }
      for (int i = 0; i < 64; ++i) {
        const float f = (i & 4) ? f1 : f0;
        Olo[i] *= f;
        Ohi[i] *= f;
      }
    }

    for (int kv_half = 0; kv_half < TK / V_STAGE_ROWS; ++kv_half) {
      auto tPh = tP.slice(kv_half * V_STAGE_ROWS, 0);
      for (int hv = 0; hv < 2; ++hv) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = tid; e < uint(V_STAGE_ROWS * 16); e += stride_threads) {
          const int row = int(e) / 16;
          const int col = hv * 128 + (int(e) % 16) * 8;
          const int logical_k = kt + kv_half * V_STAGE_ROWS + row;
          const int phys = qs_attn::TreePathResolver::resolve(logical_k, p.P, nmax, node, p.maxd, paths);
          ((threadgroup vec<bfloat, 8>*)KV)[e] =
              (phys >= 0) ? *(const device vec<bfloat, 8>*)(vbase + int64_t(phys) * p.v_ss + col) : vec<bfloat, 8>(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tsg == 0) {
          if (hv == 0) opO.run(tPh, tV32, Olo);
          else opO.run(tPh, tV32, Ohi);
        }
      }
    }
  }

  if (tsg != 0) return;
  const int64_t base = ((int64_t(hk) * p.ncb + int64_t(cb)) * p.W + int64_t(node)) * 16;
  for (int q = 0; q < 16; ++q) {
    device float* dst = PO + (base + fm + (q & 1) * 8) * D + (q >> 1) * 16 + fn;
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

#endif // QS_ATTN_LANE_BF16_METAL
