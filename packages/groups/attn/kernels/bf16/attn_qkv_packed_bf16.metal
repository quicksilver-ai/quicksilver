// SPDX-License-Identifier: Apache-2.0
// Apple Metal 4.0 NAX Packed-Page Affine Quantized KV Attention (`BITS in {4, 8}`, `GS=64`).
// Adapted from Inco Splash (https://github.com/incoai/splash, Apache-2.0) and mlx-serve
// (https://github.com/ddalcu/mlx-serve, Copyright (c) 2026 David Dalcu, MIT). See packages/groups/attn/NOTICE.
// Static threadgroup SRAM: D=128 uses N=32 (12,480 B <= 16 KiB); D=256 uses N=16 (10,432 B <= 16 KiB).
// Expects `attn_tiles.h` to be prepended.

#ifndef QS_ATTN_QKV_PACKED_BF16_METAL
#define QS_ATTN_QKV_PACKED_BF16_METAL

using namespace metal;

struct QsAttnQkvPackedParams {
  int hkv;
  int gqa;
  int tq;
  int tk;
  int nsplit;
  float scale;
  int64_t kq_sh;
  int64_t kq_ss;
  int64_t ks_sh;
  int64_t ks_ss;
  int64_t vq_sh;
  int64_t vq_ss;
  int64_t vs_sh;
  int64_t vs_ss;
};
static_assert(sizeof(QsAttnQkvPackedParams) == 88, "QsAttnQkvPackedParams size mismatch");
static_assert(__builtin_offsetof(QsAttnQkvPackedParams, kq_sh) == 24, "QsAttnQkvPackedParams kq_sh offset mismatch");

namespace qs_attn {

template <int DK, int BITS, int GS, int PAGE_N, int MPAD>
METAL_FUNC void qkv_packed_bf16_impl(
    const device bfloat* q,
    const device uint* kq,
    const device bfloat* ksc,
    const device bfloat* kbi,
    const device uint* vq,
    const device bfloat* vsc,
    const device bfloat* vbi,
    device float* o_out,
    device float* m_out,
    device float* l_out,
    constant QsAttnQkvPackedParams& p,
    threadgroup bfloat* tile,
    threadgroup float* scores,
    threadgroup float* probs,
    threadgroup float* rmax,
    threadgroup float* rsum,
    threadgroup float* pscale,
    uint tid,
    uint hkv,
    uint split,
    uint nsplit) {
  using namespace mpp::tensor_ops;
  constexpr int VPW = 32 / BITS;
  constexpr int NG = DK / GS;
  const int mr = p.gqa * p.tq;
  const uint mask_bits = (BITS == 32) ? 0xffffffffu : ((1u << BITS) - 1u);
  const int pages = (p.tk + PAGE_N - 1) / PAGE_N;
  const int per = (pages + int(nsplit) - 1) / int(nsplit);
  const int pb = int(split) * per;
  const int pe = min(pages, pb + per);

  if (tid < uint(MPAD)) {
    rmax[tid] = -INFINITY;
    rsum[tid] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto qk_desc = matmul2d_descriptor(MPAD, PAGE_N, DK, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto pv_desc = matmul2d_descriptor(MPAD, DK, PAGE_N, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_desc, execution_simdgroups<8>> qk;
  matmul2d<pv_desc, execution_simdgroups<8>> pv;

  auto qt = tensor(const_cast<device bfloat*>(q) + int64_t(hkv) * MPAD * DK, dextents<int, 2>{DK, MPAD}, array<int, 2>{1, DK});
  auto tt = tensor(tile, dextents<int, 2>{DK, PAGE_N}, array<int, 2>{1, DK});
  auto st = tensor(scores, dextents<int, 2>{PAGE_N, MPAD}, array<int, 2>{1, PAGE_N});
  auto pt = tensor(probs, dextents<int, 2>{PAGE_N, MPAD}, array<int, 2>{1, PAGE_N});
  auto q0 = qt.template slice<DK, MPAD>(0, 0);
  auto t0 = tt.template slice<DK, PAGE_N>(0, 0);
  auto p0 = pt.template slice<PAGE_N, MPAD>(0, 0);

  auto running = pv.template get_destination_cooperative_tensor<decltype(p0), decltype(t0), float>();
  QS_ATTN_FOR_HELD_V(running, i) {
    running[i] = 0.0f;
  }

  for (int page = pb; page < pe; ++page) {
    const int tok0 = page * PAGE_N;
    if (tid < uint(PAGE_N * NG)) {
      const int n = int(tid) / NG;
      const int g = int(tid) % NG;
      const int64_t r = int64_t(min(tok0 + n, p.tk - 1));
      const float sj = float(ksc[int64_t(hkv) * p.ks_sh + r * p.ks_ss + g]);
      const float bj = float(kbi[int64_t(hkv) * p.ks_sh + r * p.ks_ss + g]);
      const int64_t wb = int64_t(hkv) * p.kq_sh + r * p.kq_ss + (g * GS) / VPW;
      for (int wi = 0; wi < GS / VPW; ++wi) {
        const uint w = kq[wb + wi];
        for (int u = 0; u < VPW; ++u) {
          tile[n * DK + g * GS + wi * VPW + u] = qs_affine_kv_dequant_bf16(w, uint(u), uint(BITS), mask_bits, sj, bj);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto page_scores = qk.template get_destination_cooperative_tensor<decltype(q0), decltype(t0), float>();
    qk.run(q0, t0, page_scores);
    page_scores.store(st.template slice<PAGE_N, MPAD>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < uint(MPAD)) {
      const int m = int(tid);
      const int lim = (m < mr) ? (p.tk - p.tq + 1 + (m % p.tq)) : p.tk;
      float lmax = -INFINITY;
      for (int n = 0; n < PAGE_N; ++n) {
        if (tok0 + n < lim) lmax = max(lmax, scores[m * PAGE_N + n] * p.scale);
      }
      const float prev = rmax[m];
      const float next = max(prev, lmax);
      float lsum = 0.0f;
      for (int n = 0; n < PAGE_N; ++n) {
        const float pr = (tok0 + n < lim) ? metal::exp(scores[m * PAGE_N + n] * p.scale - next) : 0.0f;
        probs[m * PAGE_N + n] = pr;
        lsum += pr;
      }
      const float sc = (next == -INFINITY || next == prev) ? 1.0f : metal::exp(prev - next);
      pscale[m] = sc;
      rsum[m] = rsum[m] * sc + lsum;
      rmax[m] = next;
    }

    if (tid < uint(PAGE_N * NG)) {
      const int n = int(tid) / NG;
      const int g = int(tid) % NG;
      const int64_t r = int64_t(min(tok0 + n, p.tk - 1));
      const float sj = float(vsc[int64_t(hkv) * p.vs_sh + r * p.vs_ss + g]);
      const float bj = float(vbi[int64_t(hkv) * p.vs_sh + r * p.vs_ss + g]);
      const int64_t wb = int64_t(hkv) * p.vq_sh + r * p.vq_ss + (g * GS) / VPW;
      for (int wi = 0; wi < GS / VPW; ++wi) {
        const uint w = vq[wb + wi];
        for (int u = 0; u < VPW; ++u) {
          tile[n * DK + g * GS + wi * VPW + u] = qs_affine_kv_dequant_bf16(w, uint(u), uint(BITS), mask_bits, sj, bj);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    QS_ATTN_FOR_HELD(running, i, row, col) {
      (void)col;
      running[i] *= pscale[row];
    }
    pv.run(p0, t0, running);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const int64_t slot = int64_t(hkv) * int64_t(nsplit) + int64_t(split);
  auto target = tensor(o_out + slot * MPAD * DK, dextents<int, 2>{DK, MPAD}, array<int, 2>{1, DK});
  running.store(target.template slice<DK, MPAD>(0, 0));
  if (tid < uint(MPAD)) {
    m_out[slot * MPAD + tid] = max(rmax[tid], -1e30f);
    l_out[slot * MPAD + tid] = rsum[tid];
  }
}

} // namespace qs_attn

#define QS_ATTN_DEFINE_QKV_PACKED(NAME, DK, BITS, GS, PAGE_N, MPAD)  \
  kernel void NAME(                                                  \
      const device bfloat* q [[buffer(0)]],                          \
      const device uint* kq [[buffer(1)]],                           \
      const device bfloat* ksc [[buffer(2)]],                        \
      const device bfloat* kbi [[buffer(3)]],                        \
      const device uint* vq [[buffer(4)]],                           \
      const device bfloat* vsc [[buffer(5)]],                        \
      const device bfloat* vbi [[buffer(6)]],                        \
      device float* o_out [[buffer(7)]],                             \
      device float* m_out [[buffer(8)]],                             \
      device float* l_out [[buffer(9)]],                             \
      constant QsAttnQkvPackedParams& p [[buffer(10)]],              \
      uint tid [[thread_index_in_threadgroup]],                      \
      uint3 tgid [[threadgroup_position_in_grid]],                   \
      uint3 ng [[threadgroups_per_grid]]) {                          \
    threadgroup bfloat tile[(PAGE_N) * (DK)];                        \
    threadgroup float scores[(MPAD) * (PAGE_N)];                     \
    threadgroup float probs[(MPAD) * (PAGE_N)];                      \
    threadgroup float rmax[(MPAD)];                                  \
    threadgroup float rsum[(MPAD)];                                  \
    threadgroup float pscale[(MPAD)];                                \
    qs_attn::qkv_packed_bf16_impl<DK, BITS, GS, PAGE_N, MPAD>(       \
        q, kq, ksc, kbi, vq, vsc, vbi, o_out, m_out, l_out, p,       \
        tile, scores, probs, rmax, rsum, pscale,                     \
        tid, tgid.y, tgid.z, ng.z);                                  \
  }

QS_ATTN_DEFINE_QKV_PACKED(qs_attn_qkv_packed_d128_b4_g64_bf16, 128, 4, 64, 32, 16)
QS_ATTN_DEFINE_QKV_PACKED(qs_attn_qkv_packed_d128_b8_g64_bf16, 128, 8, 64, 32, 16)
QS_ATTN_DEFINE_QKV_PACKED(qs_attn_qkv_packed_d256_b4_g64_bf16, 256, 4, 64, 16, 16)
QS_ATTN_DEFINE_QKV_PACKED(qs_attn_qkv_packed_d256_b8_g64_bf16, 256, 8, 64, 16, 16)

#undef QS_ATTN_DEFINE_QKV_PACKED

#endif // QS_ATTN_QKV_PACKED_BF16_METAL
