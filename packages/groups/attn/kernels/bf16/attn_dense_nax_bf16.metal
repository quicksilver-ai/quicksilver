// SPDX-License-Identifier: Apache-2.0
// Apple Metal 4.0 NAX BF16 Dense SDPA kernels (`DK in {128, 192, 256}`, `DV in {128, 256}`).
// Adapted from Apple MLX steel_attention_nax.h (Copyright (c) 2024-2025 Apple Inc., MIT)
// and oMLX (https://github.com/jundot/omlx, Apache-2.0). See packages/groups/attn/NOTICE.
// Static threadgroup SRAM <= 8 KiB at WN=2, <= 4 B at WN=1 (within 16 KiB budget).
// Expects `attn_tiles.h` and `attn_score_hooks.h` to be prepended.

#ifndef QS_ATTN_DENSE_NAX_BF16_METAL
#define QS_ATTN_DENSE_NAX_BF16_METAL

struct QsAttnDenseNaxParams {
  int B;
  int H;
  int DK;
  int DV;
  int qL;
  int kL;
  int gqa_factor;
  float scale;
  int NQ;
  int NK;
  int NQ_aligned;
  int NK_aligned;
  int qL_rem;
  int kL_rem;
  int qL_off;
  int kb_begin;
  int kb_end;
  int window;       // 0 = full range, >0 = sliding window width
  uint flags;       // bit 0: causal, bit 1: has_sinks, bit 2: first_pass, bit 3: last_pass, bit 4: align_Q, bit 5: align_K
  int _pad;
  int64_t q_str[3]; // batch, head, seq strides (elements)
  int64_t k_str[3];
  int64_t v_str[3];
  int64_t o_str[3];
};
static_assert(sizeof(QsAttnDenseNaxParams) == 176, "QsAttnDenseNaxParams size mismatch");
static_assert(__builtin_offsetof(QsAttnDenseNaxParams, q_str) == 80, "QsAttnDenseNaxParams q_str offset mismatch");

namespace qs_attn {

template <int DK, int DV, int WM, int WN, typename ScoreHook>
METAL_FUNC void dense_nax_bf16_impl(
    const device bfloat* Q,
    const device bfloat* K,
    const device bfloat* V,
    const device bfloat* sinks,
    const device float* state_in,
    device bfloat* O,
    device float* state_out,
    constant QsAttnDenseNaxParams& params,
    threadgroup float* xchg,
    uint simd_group_id,
    uint simd_lane_id,
    uint3 tid) {
  constexpr short kU = 16;
  constexpr int BQ = WM * kU;
  constexpr int BK = 32;
  constexpr int TQ = 1;
  constexpr int TD = DK / kU / WN;
  constexpr int TDV = DV / kU / WN;
  constexpr short TK = BK / kU;

  static_assert(WN == 1 || WN == 2, "Head dims split over 1 or 2 simdgroups");
  static_assert(TD * kU * WN == DK, "DK must split evenly over WN * 16");
  static_assert(TDV * kU * WN == DV, "DV must split evenly over WN * 16");
  static_assert(TDV % 2 == 0, "P@V accumulates output fragments in pairs");

  const bool do_causal = (params.flags & 1u) != 0u;
  const bool has_sinks = (params.flags & 2u) != 0u;
  const bool first_pass = (params.flags & 4u) != 0u;
  const bool last_pass = (params.flags & 8u) != 0u;
  const bool align_Q = (params.flags & 16u) != 0u;
  const bool align_K = (params.flags & 32u) != 0u;

  const ulong3 tidl{tid.x, tid.y, tid.z};
  Q += tidl.z * params.q_str[0] + tidl.y * params.q_str[1] + tidl.x * BQ * params.q_str[2];
  const ulong kv_head_idx = ulong(int(tid.y) / params.gqa_factor);
  K += tidl.z * params.k_str[0] + kv_head_idx * params.k_str[1];
  V += tidl.z * params.v_str[0] + kv_head_idx * params.v_str[1];
  O += tidl.z * params.o_str[0] + tidl.y * params.o_str[1] + tidl.x * BQ * params.o_str[2];

  const float scale2 = params.scale * QS_ATTN_LOG2E_F;

  using otile_t = NAXTile<float, TQ, TDV>;
  otile_t Otile;
  Otile.clear();

  const short row_group = short(simd_group_id / WN);
  const short d_part = short(simd_group_id % WN);
  const short tm = kU * TQ * row_group;
  Q += tm * int(params.q_str[2]) + d_part * (DK / WN);
  K += d_part * (DK / WN);
  V += d_part * (DV / WN);
  O += d_part * (DV / WN);

  const short2 simd_coord = otile_t::NAXFrag_t::get_coord();
  const short sm = simd_coord.y;
  const short sn = simd_coord.x;
  constexpr short kRowsPT = otile_t::kRowsPerThread;

  metal::vec<float, kRowsPT> max_score;
  metal::vec<float, kRowsPT> sum_score{0.0f};

  constexpr int kSW = DV + 2;
  const int64_t srow0 = (int64_t(tid.z) * params.H + tid.y) * (int64_t(params.NQ) * BQ) +
                        int64_t(tid.x) * BQ + tm;

  if (first_pass) {
    QS_ATTN_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      max_score[i] = finite_min<float>();
    }
    if (has_sinks) {
      const float sv = QS_ATTN_LOG2E_F * float(sinks[tidl.y]);
      QS_ATTN_UNROLL
      for (short i = 0; i < kRowsPT; ++i) {
        max_score[i] = sv;
        sum_score[i] = 1.0f;
      }
    }
  } else {
    Otile.load(state_in + srow0 * kSW + d_part * (DV / WN), kSW);
    QS_ATTN_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      const int64_t r = srow0 + sm + i * otile_t::kFragRowsJump;
      max_score[i] = state_in[r * kSW + DV];
      sum_score[i] = state_in[r * kSW + DV + 1];
    }
  }

  int kb_lim = params.NK;
  int kb_min_causal = params.NK;
  if (do_causal) {
    const int q_max = int(tid.x + 1u) * BQ + params.qL_off;
    kb_lim = min(params.NK, (q_max + BK - 1) / BK);
    const int q_min = max(0, int(tid.x) * BQ + params.qL_off);
    kb_min_causal = q_min / BK;
  }
  const int kb_min_window =
      (params.window > 0) ? (max(0, int(tid.x) * BQ + params.qL_off - params.window + 1) / BK) : 0;

  const bool is_last_q = int(tid.x) == params.NQ_aligned;
  const short lim_rows_q = short(params.qL_rem - tm);
  const short lim_rows_k = short(params.kL_rem);

  const int kb_lo = max(params.kb_begin, kb_min_window);
  const int kb_hi = min(kb_lim, params.kb_end);
  K += int64_t(kb_lo) * BK * params.k_str[2];
  V += int64_t(kb_lo) * BK * params.v_str[2];

  const int q_ld = int(params.q_str[2]);
  const int k_ld = int(params.k_str[2]);
  const int v_ld = int(params.v_str[2]);

  NAXTile<bfloat, TQ, TD> Qreg;
  if (!align_Q && is_last_q) {
    Qreg.load_rows(Q, q_ld, lim_rows_q);
  } else {
    Qreg.load(Q, q_ld);
  }

  for (int kb = kb_lo; kb < kb_hi; ++kb) {
    const bool is_last_k = (kb == params.NK_aligned);

    using stile_t = NAXTile<float, TQ, TK>;
    stile_t Stile;
    Stile.clear();

    QS_ATTN_UNROLL
    for (short iq = 0; iq < TQ; ++iq) {
      QS_ATTN_UNROLL
      for (short ik = 0; ik < TK; ik += 2) {
        auto qk_step = [&](short id) {
          NAXTile<bfloat, 1, 1> Qtile;
          NAXTile<bfloat, 2, 1> Ktile;
          const int k_off = ik * kU * k_ld + id * kU;
          Qtile.frag_at(0, 0) = Qreg.frag_at(iq, id);
          if (!align_K && is_last_k) {
            Ktile.load_rows(K + k_off, k_ld, short(lim_rows_k - ik * kU));
          } else {
            Ktile.load(K + k_off, k_ld);
          }
          stile_t::NAXFrag_t::mma(
              Stile.frag_at(iq, ik),
              Stile.frag_at(iq, ik + 1),
              Qtile.frag_at(0, 0),
              metal::false_type{},
              Ktile.frag_at(0, 0),
              Ktile.frag_at(1, 0),
              metal::true_type{});
        };

        if constexpr (WN == 2) {
          QS_ATTN_UNROLL
          for (short id = 0; id < TD; ++id) qk_step(id);
        } else {
          #pragma clang loop unroll_count(4)
          for (short id = 0; id < TD; ++id) qk_step(id);
        }

        if constexpr (WN == 2) {
          constexpr short kEPF = stile_t::NAXFrag_t::kElemsPerFrag;
          threadgroup float* slot = xchg + (row_group * WN + d_part) * (2 * kEPF * 32);
          const threadgroup float* peer = xchg + (row_group * WN + (1 - d_part)) * (2 * kEPF * 32);
          thread auto& s0 = Stile.frag_at(iq, ik);
          thread auto& s1 = Stile.frag_at(iq, ik + 1);
          const short base = short(simd_lane_id) * (2 * kEPF);
          QS_ATTN_UNROLL
          for (short i = 0; i < kEPF; ++i) {
            slot[base + i] = s0[i];
            slot[base + kEPF + i] = s1[i];
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
          QS_ATTN_UNROLL
          for (short i = 0; i < kEPF; ++i) {
            s0[i] += peer[base + i];
            s1[i] += peer[base + kEPF + i];
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }

    QS_ATTN_UNROLL
    for (short ii = 0; ii < stile_t::kElemsPerTile; ++ii) {
      Stile.elems()[ii] *= scale2;
    }

    if (!align_K && is_last_k) {
      const float neg_inf = finite_min<float>();
      QS_ATTN_UNROLL
      for (short iq = 0; iq < TQ; ++iq) {
        QS_ATTN_UNROLL
        for (short ik = 0; ik < TK; ++ik) {
          const short col_pos = ik * kU + sn;
          thread auto& fg = Stile.frag_at(iq, ik);
          QS_ATTN_UNROLL
          for (short ii = 0; ii < stile_t::kFragThrRows; ++ii) {
            QS_ATTN_UNROLL
            for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
              const short loc = ii * stile_t::kFragThrCols + jj;
              fg[loc] = ((col_pos + jj) < params.kL_rem) ? fg[loc] : neg_inf;
            }
          }
        }
      }
    }

    if ((do_causal && kb >= kb_min_causal) || params.window > 0) {
      const int base_row = int(tid.x) * BQ + params.qL_off + tm;
      const int base_col = kb * BK;
      QS_ATTN_UNROLL
      for (short iq = 0; iq < TQ; ++iq) {
        QS_ATTN_UNROLL
        for (short ik = 0; ik < TK; ++ik) {
          thread auto& fg = Stile.frag_at(iq, ik);
          QS_ATTN_UNROLL
          for (short ii = 0; ii < stile_t::kFragThrRows; ++ii) {
            QS_ATTN_UNROLL
            for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
              const int r = base_row + iq * kU + ii * stile_t::kFragRowsJump + sm;
              const int c = base_col + ik * kU + jj + sn;
              const short loc = ii * stile_t::kFragThrCols + jj;
              if (do_causal) {
                fg[loc] = ScoreHook::apply(fg[loc], r, c, params.window);
              } else if (params.window > 0 && c <= r - params.window) {
                fg[loc] = finite_min<float>();
              }
            }
          }
        }
      }
    }

    metal::vec<float, kRowsPT> new_max = max_score;
    metal::vec<float, kRowsPT> factor;

    QS_ATTN_UNROLL
    for (short iq = 0; iq < TQ; ++iq) {
      QS_ATTN_UNROLL
      for (short ii = 0; ii < stile_t::kFragThrRows; ++ii) {
        const short loc0 = ii * stile_t::kFragThrCols;
        float m = Stile.frag_at(iq, 0)[loc0];
        QS_ATTN_UNROLL
        for (short ik = 0; ik < TK; ++ik) {
          QS_ATTN_UNROLL
          for (short jj = 0; jj < stile_t::kFragThrCols; ++jj) {
            m = metal::max(m, Stile.frag_at(iq, ik)[loc0 + jj]);
          }
        }
        m = metal::max(m, simd_shuffle_xor(m, ushort(1)));
        m = metal::max(m, simd_shuffle_xor(m, ushort(8)));
        const short r = iq * stile_t::kFragThrRows + ii;
        new_max[r] = metal::max(new_max[r], m);
      }
    }

    Stile.template row_bin_op<Exp2SubOp>(new_max);

    QS_ATTN_UNROLL
    for (short i = 0; i < kRowsPT; ++i) {
      if (new_max[i] <= -1e30f) {
        factor[i] = 1.0f;
      } else {
        factor[i] = qs_fast_exp2_f32(max_score[i] - new_max[i]);
        max_score[i] = new_max[i];
      }
      sum_score[i] = sum_score[i] * factor[i];
    }

    Stile.template row_reduce<SumOp>(sum_score);
    Otile.template row_bin_op<MulOp>(factor);

    simdgroup_barrier(mem_flags::mem_none);

    QS_ATTN_UNROLL
    for (short iq = 0; iq < TQ; ++iq) {
      QS_ATTN_UNROLL
      for (short id = 0; id < TDV; id += 2) {
        if constexpr (DV == 128 && WN == 1) {
          if (id == 4) threadgroup_barrier(mem_flags::mem_none);
        }
        QS_ATTN_UNROLL
        for (short ik = 0; ik < TK; ++ik) {
          NAXTile<bfloat, 1, 2> Vtile;
          const int v_off = ik * kU * v_ld + id * kU;
          if (!align_K && is_last_k) {
            Vtile.load_rows(V + v_off, v_ld, short(lim_rows_k - ik * kU));
          } else {
            Vtile.load(V + v_off, v_ld);
          }
          otile_t::NAXFrag_t::mma(
              Otile.frag_at(iq, id),
              Otile.frag_at(iq, id + 1),
              Stile.frag_at(iq, ik),
              metal::false_type{},
              Vtile.frag_at(0, 0),
              Vtile.frag_at(0, 1),
              metal::false_type{});
        }
      }
    }

    K += BK * k_ld;
    V += BK * v_ld;
  }

  threadgroup_barrier(mem_flags::mem_none);

  if (!last_pass) {
    Otile.store(state_out + srow0 * kSW + d_part * (DV / WN), kSW);
    if (sn == 0 && d_part == 0) {
      QS_ATTN_UNROLL
      for (short i = 0; i < kRowsPT; ++i) {
        const int64_t r = srow0 + sm + i * otile_t::kFragRowsJump;
        state_out[r * kSW + DV] = max_score[i];
        state_out[r * kSW + DV + 1] = sum_score[i];
      }
    }
    return;
  }

  metal::vec<float, kRowsPT> rcp;
  QS_ATTN_UNROLL
  for (short i = 0; i < kRowsPT; ++i) {
    rcp[i] = (sum_score[i] > 0.0f) ? (1.0f / sum_score[i]) : 0.0f;
  }
  Otile.template row_bin_op<MulOp>(rcp);

  O += tm * int(params.o_str[2]);
  if (!align_Q && is_last_q) {
    if (lim_rows_q <= 0) return;
    Otile.store_rows(O, int(params.o_str[2]), lim_rows_q);
  } else {
    Otile.store(O, int(params.o_str[2]));
  }
}

} // namespace qs_attn

#define QS_ATTN_DEFINE_DENSE_NAX(NAME, DK, DV, WM, WN)                           \
  kernel void NAME(                                                              \
      const device bfloat* Q [[buffer(0)]],                                      \
      const device bfloat* K [[buffer(1)]],                                      \
      const device bfloat* V [[buffer(2)]],                                      \
      const device bfloat* sinks [[buffer(3)]],                                  \
      const device float* state_in [[buffer(4)]],                                \
      device bfloat* O [[buffer(5)]],                                            \
      device float* state_out [[buffer(6)]],                                     \
      constant QsAttnDenseNaxParams& params [[buffer(7)]],                       \
      uint simd_group_id [[simdgroup_index_in_threadgroup]],                     \
      uint simd_lane_id [[thread_index_in_simdgroup]],                           \
      uint3 tid [[threadgroup_position_in_grid]]) {                              \
    threadgroup float xchg[(WN) == 2 ? (WM) * 2 * 16 * 32 : 1];                  \
    qs_attn::dense_nax_bf16_impl<DK, DV, WM, WN, qs_attn::CausalWindowScoreHook>( \
        Q, K, V, sinks, state_in, O, state_out, params, xchg,                    \
        simd_group_id, simd_lane_id, tid);                                       \
  }

QS_ATTN_DEFINE_DENSE_NAX(qs_attn_dense_nax_bf16_dk128_dv128_wn1, 128, 128, 4, 1)
QS_ATTN_DEFINE_DENSE_NAX(qs_attn_dense_nax_bf16_dk128_dv128_wn2, 128, 128, 2, 2)
QS_ATTN_DEFINE_DENSE_NAX(qs_attn_dense_nax_bf16_dk192_dv128_wn1, 192, 128, 4, 1)
QS_ATTN_DEFINE_DENSE_NAX(qs_attn_dense_nax_bf16_dk192_dv128_wn2, 192, 128, 2, 2)
QS_ATTN_DEFINE_DENSE_NAX(qs_attn_dense_nax_bf16_dk256_dv256_wn2, 256, 256, 2, 2)

#undef QS_ATTN_DEFINE_DENSE_NAX

#endif // QS_ATTN_DENSE_NAX_BF16_METAL
