// SPDX-License-Identifier: Apache-2.0
// Copyright © 2023-2024 Apple Inc.
// From MLX v0.33.0 mlx/backend/metal/kernels/softmax.h (MIT, see THIRD-PARTY-MLX.txt). Changes: 4-wide virtual-thread softmax reduction tree in LlmMoeRouteBf16Store (also via mlx-serve router_softmax_sum.metal, MIT); remaining kernels are Quicksilver-authored.
// QS_REQUIRES: qs_rope_math.h
// Composable Metal 3.2+ KGDAG cores and hooks for `quickgroup-llm` transcendental ops:
//   - `LlmFusedGateUpCore` (`llm_fused_gate_up_bf16`)
//   - `LlmMoeRouteTopKCore` (`llm_moe_route_topk_bf16`, `llm_moe_route_topk_bf16_out_bf16`)
//   - `LlmRopePagedKvCore` (`llm_rope_paged_kv_bf16`)
//   - `LlmRopePositionsCore` (`llm_rope_positions_bf16`, `llm_rope_positions_f32`)
//   - `LlmGqaFlashAttnCore` (`llm_paged_gqa_attn_bf16`, `llm_dense_gqa_attn_bf16`)
//   - `LlmRmsNormResidualCore` (`llm_rmsnorm_residual_bf16`)
//
// Compiled under AOT `.mlx_safe` (`MTLMathModeSafe` + `-DQS_REQUIRE_PRECISE=1 -DQS_FP_CONTRACT_ON=1`).
// `#if defined(__METAL_VERSION__)` guards Metal-only vector/intrinsic bodies so host C++14
// `QS_HOST_ABI_CHECK` verifies all bindings cleanly.

#ifndef QS_LLM_TRANSCENDENTAL_CORE_QKH_HPP
#define QS_LLM_TRANSCENDENTAL_CORE_QKH_HPP

// Single kernel-side mirror of `quickgroup_llm.MAX_HEAD_DIM` (pinned by `tests/abi_facts_tests.zig`).
#define QS_LLM_MAX_HEAD_DIM 256u
QS_STATIC_ASSERT((QS_LLM_MAX_HEAD_DIM % 32u) == 0u, "QS_LLM_MAX_HEAD_DIM must be a multiple of 32");

#ifndef QS_LLM_TRANS_TG_WIDTH
#define QS_LLM_TRANS_TG_WIDTH 256u
#endif

#ifndef QS_SIMD_BARRIER_TG
#define QS_SIMD_BARRIER_TG() QS_BARRIER_TG()
#endif

#if defined(__METAL_VERSION__)
#define QS_LLM_TRANS_REF(T) thread T&
#define QS_LLM_TRANS_PTR(T) thread T*
#else
#define QS_LLM_TRANS_REF(T) T&
#define QS_LLM_TRANS_PTR(T) T*
#endif

namespace qs_hooks {

// ---------------------------------------------------------------------------
// 1. Fused Gate+Up SwiGLU / GeGLU Loader & Store (`llm_fused_gate_up_bf16`)
// ---------------------------------------------------------------------------

struct LlmGateUpSplitLoader {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_native_bf16 eval_pair(
        QS_CONST_REF(Bindings) b,
        qs_u32 m,
        qs_u32 col,
        qs_u32 I,
        qs_u32 mode
    ) {
        QS_GLOBAL_CONST_PTR(qs_native_bf16) gp =
            reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_gate_up);
        const qs_u64 in_row = (qs_u64)m * ((qs_u64)I * 2ull);
        const qs_native_bf16 g = gp[in_row + (qs_u64)col];
        const qs_native_bf16 u = gp[in_row + (qs_u64)I + (qs_u64)col];
        return (mode == 0u) ? qs_silu_mul_mlx_bf16(g, u) : qs_geglu_mlx_bf16(g, u);
    }
};

struct LlmNativeBf16OutStore {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_raw(
        QS_CONST_REF(Bindings) b,
        qs_u64 off,
        qs_native_bf16 val
    ) {
        QS_GLOBAL_PTR(qs_native_bf16) op =
            reinterpret_cast<QS_GLOBAL_PTR(qs_native_bf16)>(b.qs__op_y_out);
        op[off] = val;
    }
};

// ---------------------------------------------------------------------------
// 2. Deterministic MoE Top-K Router Hooks (`llm_moe_route_topk_bf16`, `_out_bf16`)
// ---------------------------------------------------------------------------

struct LlmMoeLogitsBiasLoader {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE QS_GLOBAL_CONST_PTR(qs_native_bf16) logits_row(
        QS_CONST_REF(Bindings) b,
        qs_u32 tgid,
        qs_u32 E
    ) {
        return reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_logits)
            + (qs_u64)tgid * (qs_u64)E;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float bias_at(QS_CONST_REF(Bindings) b, qs_u32 e) {
        return b.qs__op_bias[e];
    }
};

/// F32-output router policy + tee store (softmax or sigmoid + optional bias, f32 weights).
struct LlmMoeRouteF32Store {
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void prepare_scores(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_GLOBAL_CONST_PTR(qs_native_bf16) row,
        qs_u32 lane,
        qs_u32 E,
        qs_u32 epl,
        QS_SHARED_PTR(float) scratch,
        QS_LLM_TRANS_PTR(float) mine,
        QS_LLM_TRANS_REF(float) smax_out,
        QS_LLM_TRANS_REF(float) snorm_out
    ) {
        smax_out = 0.0f;
        snorm_out = 0.0f;
        if (p.qs__op_use_sigmoid != 0u) {
            for (qs_u32 i = 0u; i < epl; ++i) {
                const qs_u32 e = lane + (i << 5);
                if (e < E) {
                    const float pr = qs_sigmoid_mlx_f32(qs_nbf16_to_f32(row[e]));
                    scratch[e] = pr;
                    mine[i] = (p.qs__op_has_bias != 0u) ? (pr + BindingBias::bias_at(b, e)) : pr;
                } else {
                    mine[i] = QS_F32_LOWEST;
                }
            }
        } else {
            float local_max = (lane < E) ? qs_nbf16_to_f32(row[lane]) : qs_nbf16_to_f32(row[0]);
            for (qs_u32 e = lane; e < E; e += 32u) {
                local_max = qs_max_f32(local_max, qs_nbf16_to_f32(row[e]));
            }
            const float max_v = qs_simd_max_fast(local_max);
            float local_sum = 0.0f;
            for (qs_u32 e = lane; e < E; e += 32u) {
                const float ex = qs_exp_f32(qs_nbf16_to_f32(row[e]) - max_v);
                scratch[e] = ex;
                local_sum += ex;
            }
            const float inv_sum = 1.0f / qs_simd_sum_fast(local_sum);
            for (qs_u32 i = 0u; i < epl; ++i) {
                const qs_u32 e = lane + (i << 5);
                if (e < E) {
                    const float pr = scratch[e] * inv_sum;
                    scratch[e] = pr;
                    mine[i] = (p.qs__op_has_bias != 0u) ? (pr + BindingBias::bias_at(b, e)) : pr;
                } else {
                    mine[i] = QS_F32_LOWEST;
                }
            }
        }
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void finalize_store(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        qs_u32 tgid,
        qs_u32 lane,
        QS_SHARED_PTR(float) scratch,
        QS_SHARED_PTR(qs_i32) sel_ids,
        float /*smax*/,
        float /*snorm*/
    ) {
        float w = 0.0f;
        qs_i32 my_id = 0;
        if (lane < p.qs__op_top_k) {
            my_id = sel_ids[lane];
            w = scratch[(qs_u32)my_id];
        }
        float w_sum = 0.0f;
        for (qs_u32 k = 0u; k < p.qs__op_top_k; ++k) {
            w_sum += QS_SHFL_IDX_F32(w, k);
        }
        if (lane < p.qs__op_top_k) {
            const float scale = (p.qs__op_renorm != 0u && w_sum > 0.0f)
                ? (p.qs__op_route_scale / w_sum)
                : p.qs__op_route_scale;
            b.qs__op_out_ids[(qs_u64)tgid * (qs_u64)p.qs__op_top_k + (qs_u64)lane] = my_id;
            b.qs__op_out_weights[(qs_u64)tgid * (qs_u64)p.qs__op_top_k + (qs_u64)lane] = w * scale;
        }
    }

private:
    typedef LlmMoeLogitsBiasLoader BindingBias;
};

/// 0-ULP MLX-matched BF16-output softmax router policy + tee store.
struct LlmMoeRouteBf16Store {
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void prepare_scores(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_GLOBAL_CONST_PTR(qs_native_bf16) row,
        qs_u32 lane,
        qs_u32 E,
        qs_u32 epl,
        QS_SHARED_PTR(float) rk,
        QS_LLM_TRANS_PTR(float) mine,
        QS_LLM_TRANS_REF(float) smax_out,
        QS_LLM_TRANS_REF(float) snorm_out
    ) {
        for (qs_u32 i = 0u; i < epl; ++i) {
            const qs_u32 e = lane + (i << 5);
            if (e < E) {
                const float v = qs_nbf16_to_f32(row[e]);
                rk[e] = v;
                mine[i] = (p.qs__op_has_bias != 0u) ? (v + BindingBias::bias_at(b, e)) : v;
            } else {
                mine[i] = QS_F32_LOWEST;
            }
        }
        QS_SIMD_BARRIER_TG();

        // Exact 4-wide virtual-thread softmax reduction tree matching MLX `softmax_single_row`.
        const qs_u32 vt_tot = (E + 3u) >> 2;
        const qs_u32 simds = (vt_tot + 31u) >> 5;
        float lane_max = QS_F32_LOWEST;
        for (qs_u32 g = 0u; g < simds; ++g) {
            const qs_u32 vt = (g << 5) + lane;
            float m = QS_F32_LOWEST;
            for (qs_u32 j = 0u; j < 4u; ++j) {
                const qs_u32 e = (vt << 2) + j;
                if (e < E) m = qs_max_f32(m, rk[e]);
            }
            const float mg = qs_simd_max_fast(m);
            if (lane == g) lane_max = mg;
        }
        smax_out = qs_simd_max_fast(lane_max);

        float lane_sum = 0.0f;
        for (qs_u32 g = 0u; g < simds; ++g) {
            const qs_u32 vt = (g << 5) + lane;
            float acc = 0.0f;
            for (qs_u32 j = 0u; j < 4u; ++j) {
                const qs_u32 e = (vt << 2) + j;
                acc += (e < E) ? qs_fast_exp_f32(rk[e] - smax_out) : 0.0f;
            }
            const float pg = qs_simd_sum_fast(acc);
            if (lane == g) lane_sum = pg;
        }
        snorm_out = 1.0f / qs_simd_sum_fast(lane_sum);
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void finalize_store(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        qs_u32 tgid,
        qs_u32 lane,
        QS_SHARED_PTR(float) rk,
        QS_SHARED_PTR(qs_i32) sel_ids,
        float smax,
        float snorm
    ) {
        float w = 0.0f;
        qs_i32 my_id = 0;
        if (lane < p.qs__op_top_k) {
            my_id = sel_ids[lane];
            w = qs_nbf16_to_f32(qs_f32_to_nbf16(qs_fast_exp_f32(rk[(qs_u32)my_id] - smax) * snorm));
        }
        float tot = 0.0f;
        for (qs_u32 k = 0u; k < p.qs__op_top_k; ++k) {
            tot = qs_nbf16_to_f32(qs_f32_to_nbf16(QS_SHFL_IDX_F32(w, k) + tot));
        }
        if (lane < p.qs__op_top_k) {
            const float out_w = (p.qs__op_renorm != 0u && tot > 0.0f)
                ? (w / qs_nbf16_to_f32(qs_f32_to_nbf16(tot))) * p.qs__op_route_scale
                : (w * p.qs__op_route_scale);
            b.qs__op_out_ids[(qs_u64)tgid * (qs_u64)p.qs__op_top_k + (qs_u64)lane] = my_id;
            QS_GLOBAL_PTR(qs_native_bf16) ow =
                reinterpret_cast<QS_GLOBAL_PTR(qs_native_bf16)>(b.qs__op_out_weights);
            ow[(qs_u64)tgid * (qs_u64)p.qs__op_top_k + (qs_u64)lane] = qs_f32_to_nbf16(out_w);
        }
    }

private:
    typedef LlmMoeLogitsBiasLoader BindingBias;
};

// ---------------------------------------------------------------------------
// 3. Fused QK-RMSNorm + RoPE + Paged KV Append Hooks (`llm_rope_paged_kv_bf16`)
// ---------------------------------------------------------------------------

struct LlmRopePagedKvLoader {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE QS_GLOBAL_CONST_PTR(qs_native_bf16) qkv_row(
        QS_CONST_REF(Bindings) b,
        qs_u32 m,
        qs_u32 row_stride
    ) {
        return reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_qkv)
            + (qs_u64)m * (qs_u64)row_stride;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE QS_GLOBAL_CONST_PTR(qs_native_bf16) norm_w(
        QS_CONST_REF(Bindings) b,
        bool is_q
    ) {
        return is_q
            ? reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_q_norm_w)
            : reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_k_norm_w);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_i32 position(QS_CONST_REF(Bindings) b, qs_u32 m) {
        return b.qs__op_positions[m];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_i32 slot(QS_CONST_REF(Bindings) b, qs_u32 m) {
        return b.qs__op_slot_mapping[m];
    }
};

struct LlmRopePagedKvStore {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE QS_GLOBAL_PTR(qs_native_bf16) qk_dst(
        QS_CONST_REF(Bindings) b,
        bool is_q,
        qs_u32 m,
        qs_u32 head_idx,
        qs_u32 hq,
        qs_i32 slot,
        qs_u32 hkv,
        qs_u32 hkv_dim,
        qs_u32 D
    ) {
        if (is_q) {
            return reinterpret_cast<QS_GLOBAL_PTR(qs_native_bf16)>(b.qs__op_q_out)
                + ((qs_u64)m * (qs_u64)hq + (qs_u64)head_idx) * (qs_u64)D;
        }
        return reinterpret_cast<QS_GLOBAL_PTR(qs_native_bf16)>(b.qs__op_k_cache)
            + ((qs_u64)(qs_u32)slot * (qs_u64)hkv_dim + (qs_u64)hkv) * (qs_u64)D;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE QS_GLOBAL_PTR(qs_native_bf16) v_dst(
        QS_CONST_REF(Bindings) b,
        qs_i32 slot,
        qs_u32 hkv,
        qs_u32 hkv_dim,
        qs_u32 D
    ) {
        return reinterpret_cast<QS_GLOBAL_PTR(qs_native_bf16)>(b.qs__op_v_cache)
            + ((qs_u64)(qs_u32)slot * (qs_u64)hkv_dim + (qs_u64)hkv) * (qs_u64)D;
    }
};

// ---------------------------------------------------------------------------
// 4. Per-Token Position RoPE Hooks (`llm_rope_positions_{bf16,f32}`)
// ---------------------------------------------------------------------------

struct LlmBf16PosRopeLoader {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE QS_GLOBAL_CONST_PTR(qs_native_bf16) src_row(
        QS_CONST_REF(Bindings) b,
        qs_u64 off
    ) {
        return reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_x_in) + off;
    }

    static QS_DEVICE QS_FORCEINLINE float load_f32(QS_GLOBAL_CONST_PTR(qs_native_bf16) p, qs_u32 d) {
        return qs_nbf16_to_f32(p[d]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_i32 pos_at(QS_CONST_REF(Bindings) b, qs_u64 off) {
        return b.qs__op_positions[off];
    }
};

struct LlmBf16PosRopeStore {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_rotated(
        QS_CONST_REF(Bindings) b,
        qs_u64 off,
        qs_u32 d0,
        qs_u32 d1,
        QsRopeDfPair r
    ) {
        QS_GLOBAL_PTR(qs_native_bf16) dst =
            reinterpret_cast<QS_GLOBAL_PTR(qs_native_bf16)>(b.qs__op_y_out) + off;
        dst[d0] = qs_rope_df_to_nbf16(r.a);
        dst[d1] = qs_rope_df_to_nbf16(r.b);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void copy_passthrough(
        QS_CONST_REF(Bindings) b,
        qs_u64 src_off,
        qs_u64 dst_off,
        qs_u32 d
    ) {
        QS_GLOBAL_CONST_PTR(qs_native_bf16) src =
            reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_x_in) + src_off;
        QS_GLOBAL_PTR(qs_native_bf16) dst =
            reinterpret_cast<QS_GLOBAL_PTR(qs_native_bf16)>(b.qs__op_y_out) + dst_off;
        dst[d] = src[d];
    }
};

struct LlmF32PosRopeLoader {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE QS_GLOBAL_CONST_PTR(float) src_row(
        QS_CONST_REF(Bindings) b,
        qs_u64 off
    ) {
        return b.qs__op_x_in + off;
    }

    static QS_DEVICE QS_FORCEINLINE float load_f32(QS_GLOBAL_CONST_PTR(float) p, qs_u32 d) {
        return p[d];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE qs_i32 pos_at(QS_CONST_REF(Bindings) b, qs_u64 off) {
        return b.qs__op_positions[off];
    }
};

struct LlmF32PosRopeStore {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_rotated(
        QS_CONST_REF(Bindings) b,
        qs_u64 off,
        qs_u32 d0,
        qs_u32 d1,
        QsRopeDfPair r
    ) {
        QS_GLOBAL_PTR(float) dst = b.qs__op_y_out + off;
        dst[d0] = qs_rope_df_to_f32(r.a);
        dst[d1] = qs_rope_df_to_f32(r.b);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void copy_passthrough(
        QS_CONST_REF(Bindings) b,
        qs_u64 src_off,
        qs_u64 dst_off,
        qs_u32 d
    ) {
        QS_GLOBAL_CONST_PTR(float) src = b.qs__op_x_in + src_off;
        QS_GLOBAL_PTR(float) dst = b.qs__op_y_out + dst_off;
        dst[d] = src[d];
    }
};

// ---------------------------------------------------------------------------
// 5. Shared Paged & Dense GQA FlashAttention Loaders (`llm_{paged,dense}_gqa_attn_bf16`)
// ---------------------------------------------------------------------------

struct LlmPagedKvAttnLoader {
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE qs_u64 qo_offset(
        QS_PARAM_REF(Params) p,
        qs_u32 b_idx,
        qs_u32 sq,
        qs_u32 hq
    ) {
        return ((((qs_u64)b_idx * (qs_u64)p.qs__op_sq_dim + (qs_u64)sq) * (qs_u64)p.qs__op_hq_dim + (qs_u64)hq) * (qs_u64)p.qs__op_head_dim);
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE bool init_bounds(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        qs_u32 b_idx,
        qs_u32 sq,
        QS_LLM_TRANS_REF(qs_u32) min_k_out,
        QS_LLM_TRANS_REF(qs_u32) max_k_out
    ) {
        const qs_i32 sl_raw = b.qs__op_seq_lens[b_idx];
        if (sl_raw <= 0) return false;
        const qs_u32 seq_len = (qs_u32)sl_raw;
        const qs_u32 q_pos = (seq_len >= p.qs__op_sq_dim) ? (seq_len - p.qs__op_sq_dim + sq) : sq;
        const qs_u32 max_k = (p.qs__op_is_causal != 0u) ? qs_min_u32(seq_len, q_pos + 1u) : seq_len;
        const qs_u32 min_k = (p.qs__op_window_size > 0u && max_k > p.qs__op_window_size)
            ? (max_k - p.qs__op_window_size)
            : 0u;
        min_k_out = min_k;
        max_k_out = max_k;
        return true;
    }

    template <typename CoreT, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void for_each_kv(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        qs_u32 b_idx,
        qs_u32 hkv,
        qs_u32 min_k,
        qs_u32 max_k,
        qs_u32 D,
        qs_u32 n_elem,
        qs_u32 lane,
        QS_LLM_TRANS_PTR(float) q_reg,
        QS_LLM_TRANS_PTR(float) acc,
        QS_LLM_TRANS_REF(float) m_max,
        QS_LLM_TRANS_REF(float) l_sum,
        QS_LLM_TRANS_REF(bool) first
    ) {
        QS_GLOBAL_CONST_PTR(qs_i32) bt = b.qs__op_block_tables + (qs_u64)b_idx * (qs_u64)p.qs__op_max_pages;
        QS_GLOBAL_CONST_PTR(qs_native_bf16) kc = reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_k_cache);
        QS_GLOBAL_CONST_PTR(qs_native_bf16) vc = reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_v_cache);
        for (qs_u32 k = min_k; k < max_k; ++k) {
            const qs_u32 page_idx = k / p.qs__op_page_size;
            if (page_idx >= p.qs__op_max_pages) break;
            const qs_u32 page_off = k - page_idx * p.qs__op_page_size;
            const qs_i32 phys_page = bt[page_idx];
            if (phys_page < 0 || (qs_u32)phys_page >= p.qs__op_num_pages) continue;
            const qs_u64 kv_slot = (qs_u64)(qs_u32)phys_page * (qs_u64)p.qs__op_page_size + (qs_u64)page_off;
            const qs_u64 kv_off = (kv_slot * (qs_u64)p.qs__op_hkv_dim + (qs_u64)hkv) * (qs_u64)D;
            CoreT::attend_step(p, kc + kv_off, vc + kv_off, D, n_elem, lane, q_reg, acc, m_max, l_sum, first);
        }
    }
};

struct LlmDenseKvAttnLoader {
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE qs_u64 qo_offset(
        QS_PARAM_REF(Params) p,
        qs_u32 b_idx,
        qs_u32 sq,
        qs_u32 hq
    ) {
        return ((((qs_u64)b_idx * (qs_u64)p.qs__op_hq_dim + (qs_u64)hq) * (qs_u64)p.qs__op_sq_dim + (qs_u64)sq) * (qs_u64)p.qs__op_head_dim);
    }

    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE bool init_bounds(
        QS_CONST_REF(Bindings) /*b*/,
        QS_PARAM_REF(Params) p,
        qs_u32 /*b_idx*/,
        qs_u32 sq,
        QS_LLM_TRANS_REF(qs_u32) min_k_out,
        QS_LLM_TRANS_REF(qs_u32) max_k_out
    ) {
        const qs_u32 q_pos = p.qs__op_causal_offset + sq;
        const qs_u32 max_k = (p.qs__op_is_causal != 0u) ? qs_min_u32(p.qs__op_sk_dim, q_pos + 1u) : p.qs__op_sk_dim;
        const qs_u32 min_k = (p.qs__op_window_size > 0u && max_k > p.qs__op_window_size)
            ? (max_k - p.qs__op_window_size)
            : 0u;
        min_k_out = min_k;
        max_k_out = max_k;
        return true;
    }

    template <typename CoreT, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void for_each_kv(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        qs_u32 b_idx,
        qs_u32 hkv,
        qs_u32 min_k,
        qs_u32 max_k,
        qs_u32 D,
        qs_u32 n_elem,
        qs_u32 lane,
        QS_LLM_TRANS_PTR(float) q_reg,
        QS_LLM_TRANS_PTR(float) acc,
        QS_LLM_TRANS_REF(float) m_max,
        QS_LLM_TRANS_REF(float) l_sum,
        QS_LLM_TRANS_REF(bool) first
    ) {
        QS_GLOBAL_CONST_PTR(qs_native_bf16) k_base =
            reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_k_in)
            + (qs_u64)b_idx * (qs_u64)p.qs__op_k_sb
            + (qs_u64)hkv * (qs_u64)p.qs__op_k_sh;
        QS_GLOBAL_CONST_PTR(qs_native_bf16) v_base =
            reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_v_in)
            + (qs_u64)b_idx * (qs_u64)p.qs__op_v_sb
            + (qs_u64)hkv * (qs_u64)p.qs__op_v_sh;
        for (qs_u32 k = min_k; k < max_k; ++k) {
            CoreT::attend_step(
                p,
                k_base + (qs_u64)k * (qs_u64)p.qs__op_k_ss,
                v_base + (qs_u64)k * (qs_u64)p.qs__op_v_ss,
                D, n_elem, lane, q_reg, acc, m_max, l_sum, first
            );
        }
    }
};

// ---------------------------------------------------------------------------
// 6. Fused Add-Residual + RMSNorm Hooks (`llm_rmsnorm_residual_bf16`)
// ---------------------------------------------------------------------------

struct LlmRmsResInputLoader {
#if defined(__METAL_VERSION__)
    static QS_DEVICE QS_FORCEINLINE void load_add_bf16x8(
        const device qs_native_bf16* xr,
        const device qs_native_bf16* rr,
        uint v,
        bool inputs_aligned16,
        thread float4& x0,
        thread float4& x1,
        thread uint4& sum_packed
    ) {
        if (inputs_aligned16) {
            const uint4 au = reinterpret_cast<const device uint4*>(xr)[v];
            const uint4 bu = reinterpret_cast<const device uint4*>(rr)[v];
            const bfloat4 s0 = bfloat4(float4(as_type<vec<qs_native_bf16, 4>>(au.xy)) +
                                       float4(as_type<vec<qs_native_bf16, 4>>(bu.xy)));
            const bfloat4 s1 = bfloat4(float4(as_type<vec<qs_native_bf16, 4>>(au.zw)) +
                                       float4(as_type<vec<qs_native_bf16, 4>>(bu.zw)));
            x0 = float4(s0);
            x1 = float4(s1);
            const uint2 lo = as_type<uint2>(s0);
            const uint2 hi = as_type<uint2>(s1);
            sum_packed = uint4(lo.x, lo.y, hi.x, hi.y);
        } else {
            const uint base = v << 3;
            bfloat4 s0, s1;
            #pragma clang loop unroll(full)
            for (uint i = 0u; i < 4u; ++i) {
                s0[i] = qs_native_bf16(float(xr[base + i]) + float(rr[base + i]));
                s1[i] = qs_native_bf16(float(xr[base + 4u + i]) + float(rr[base + 4u + i]));
            }
            x0 = float4(s0);
            x1 = float4(s1);
            const uint2 lo = as_type<uint2>(s0);
            const uint2 hi = as_type<uint2>(s1);
            sum_packed = uint4(lo.x, lo.y, hi.x, hi.y);
        }
    }
#endif
};

struct LlmRmsResTeeStore {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE QS_GLOBAL_PTR(qs_native_bf16) x_out_row(
        QS_CONST_REF(Bindings) b,
        qs_u64 row_off
    ) {
        return reinterpret_cast<QS_GLOBAL_PTR(qs_native_bf16)>(b.qs__op_x_out) + row_off;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE QS_GLOBAL_PTR(qs_native_bf16) normed_row(
        QS_CONST_REF(Bindings) b,
        qs_u64 row_off
    ) {
        return reinterpret_cast<QS_GLOBAL_PTR(qs_native_bf16)>(b.qs__op_normed) + row_off;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// ---------------------------------------------------------------------------
// 1. Fused Gate+Up SwiGLU / GeGLU Core
// ---------------------------------------------------------------------------
struct LlmFusedGateUpCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_GRID2_ATTRS
    ) {
        const qs_u32 col = QS_GRID2_X();
        const qs_u32 m = QS_GRID2_Y();
        if (m >= p.qs__op_m_dim || col >= p.qs__op_inter_dim) return;
        const qs_native_bf16 val = Binding::in_t::eval_pair(b, m, col, p.qs__op_inter_dim, p.qs__op_mode);
        Binding::store_t::store_raw(b, (qs_u64)m * (qs_u64)p.qs__op_inter_dim + (qs_u64)col, val);
    }
};

// ---------------------------------------------------------------------------
// 2. Deterministic MoE Top-K Router Core (1 simdgroup / row)
// ---------------------------------------------------------------------------
struct LlmMoeRouteTopKCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(float) scratch,
        QS_SHARED_PTR(qs_i32) sel_ids
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 tgid = QS_BLOCK_IDX_X();
        const qs_u32 lane = QS_HW_LANE_ID();
        if (tgid >= p.qs__op_m_dim) return;
        const qs_u32 E = p.qs__op_num_experts;
        QS_GLOBAL_CONST_PTR(qs_native_bf16) row = Binding::in_t::logits_row(b, tgid, E);

        float mine[16];
        const qs_u32 epl = (E + 31u) >> 5;
        float smax = 0.0f;
        float snorm = 0.0f;
        Binding::store_t::prepare_scores(b, p, row, lane, E, epl, scratch, mine, smax, snorm);
        QS_SIMD_BARRIER_TG();

        // Parallel simdgroup register Top-K (32 lanes in parallel, strict lowest-index tie break).
        qs_u16 used_mask = 0u;
        for (qs_u32 k = 0u; k < p.qs__op_top_k; ++k) {
            float best = QS_F32_LOWEST;
            qs_u32 bslot = 0xffffffffu;
            bool have = false;
            for (qs_u32 i = 0u; i < epl; ++i) {
                const qs_u32 e = lane + (i << 5);
                if (e < E && ((used_mask & (qs_u16)(1u << i)) == 0u)) {
                    if (!have || mine[i] > best) {
                        have = true;
                        best = mine[i];
                        bslot = i;
                    }
                }
            }
            const qs_u32 gidx = qs_topk_simd32_pick_min_idx(best, lane, bslot, have, E);
            if ((gidx & 31u) == lane) {
                used_mask |= (qs_u16)(1u << (gidx >> 5));
            }
            if (lane == 0u) {
                sel_ids[k] = (qs_i32)gidx;
            }
        }
        QS_SIMD_BARRIER_TG();

        Binding::store_t::finalize_store(b, p, tgid, lane, scratch, sel_ids, smax, snorm);
    }
};

// ---------------------------------------------------------------------------
// 3. Fused QK-RMSNorm + RoPE + In-Place Paged KV Append Core
// ---------------------------------------------------------------------------
struct LlmRopePagedKvCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(float) buf
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 head_idx = QS_BLOCK_IDX_X();
        const qs_u32 m = QS_BLOCK_IDX_Y();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 total_qk_heads = p.qs__op_hq_dim + p.qs__op_hkv_dim;
        if (m >= p.qs__op_m_dim || head_idx >= total_qk_heads) return;

        const qs_u32 D = p.qs__op_head_dim;
        const qs_u32 row_stride = (p.qs__op_hq_dim + 2u * p.qs__op_hkv_dim) * D;
        QS_GLOBAL_CONST_PTR(qs_native_bf16) row = Binding::in_t::qkv_row(b, m, row_stride);
        const qs_i32 pos_i = Binding::in_t::position(b, m);
        const qs_u32 half_rot = p.qs__op_rope_dims >> 1;

        const bool is_q = head_idx < p.qs__op_hq_dim;
        const qs_u32 hkv = is_q ? 0u : (head_idx - p.qs__op_hq_dim);
        const qs_i32 slot = Binding::in_t::slot(b, m);

        if (!is_q && (slot < 0 || (qs_u32)slot >= p.qs__op_total_slots)) return;

        QS_GLOBAL_CONST_PTR(qs_native_bf16) src = is_q
            ? (row + (qs_u64)head_idx * (qs_u64)D)
            : (row + (qs_u64)(p.qs__op_hq_dim + hkv) * (qs_u64)D);

        float sum_sq = 0.0f;
        for (qs_u32 d = lane; d < D; d += 32u) {
            const float v = qs_nbf16_to_f32(src[d]);
            buf[d] = v;
            sum_sq = qs_fma(v, v, sum_sq);
        }
        if (p.qs__op_has_qk_norm != 0u) {
            const float total_sq = qs_simd_sum_fast(sum_sq);
            const float inv_rms = qs_rsqrt_f32(total_sq / (float)D + p.qs__op_eps);
            QS_GLOBAL_CONST_PTR(qs_native_bf16) nw = Binding::in_t::norm_w(b, is_q);
            for (qs_u32 d = lane; d < D; d += 32u) {
                buf[d] = buf[d] * inv_rms * qs_nbf16_to_f32(nw[d]);
            }
        }
        QS_SIMD_BARRIER_TG();

        QS_GLOBAL_PTR(qs_native_bf16) dst = Binding::store_t::qk_dst(
            b, is_q, m, head_idx, p.qs__op_hq_dim, slot, hkv, p.qs__op_hkv_dim, D
        );

        for (qs_u32 i = lane; i < half_rot; i += 32u) {
            const qs_u32 d0 = (p.qs__op_traditional != 0u) ? (2u * i) : i;
            const qs_u32 d1 = (p.qs__op_traditional != 0u) ? (2u * i + 1u) : (i + half_rot);
            const float x0 = buf[d0];
            const float x1 = buf[d1];
            const QsRopeDfPair r = qs_rope_df_rotate_pair(
                pos_i, p.qs__op_pos_scale, p.qs__op_inv_freq_scale, p.qs__op_inv_freq_scale_lo, i, x0, x1
            );
            dst[d0] = qs_rope_df_to_nbf16(r.a);
            dst[d1] = qs_rope_df_to_nbf16(r.b);
        }
        for (qs_u32 d = p.qs__op_rope_dims + lane; d < D; d += 32u) {
            dst[d] = qs_f32_to_nbf16(buf[d]);
        }

        if (!is_q) {
            QS_GLOBAL_CONST_PTR(qs_native_bf16) v_src = row + (qs_u64)(p.qs__op_hq_dim + p.qs__op_hkv_dim + hkv) * (qs_u64)D;
            QS_GLOBAL_PTR(qs_native_bf16) v_dst = Binding::store_t::v_dst(b, slot, hkv, p.qs__op_hkv_dim, D);
            for (qs_u32 d = lane; d < D; d += 32u) {
                v_dst[d] = v_src[d];
            }
        }
    }
};

// ---------------------------------------------------------------------------
// 4. Per-Token Position RoPE Core (`bf16` and `f32`)
// ---------------------------------------------------------------------------
struct LlmRopePositionsCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_GRID3_ATTRS
    ) {
        const qs_u32 d_idx = QS_GRID3_X();
        const qs_u32 s = QS_GRID3_Y();
        const qs_u32 bh = QS_GRID3_Z();
        const qs_u32 total_bh = p.qs__op_batch_size * p.qs__op_num_heads;
        if (s >= p.qs__op_seq_len || bh >= total_bh) return;
        const qs_u32 half_d = p.qs__op_rope_dims >> 1;
        const qs_u32 total_work = half_d + (p.qs__op_head_dim - p.qs__op_rope_dims);
        if (d_idx >= total_work) return;

        const qs_u32 batch = bh / p.qs__op_num_heads;
        const qs_u32 head = bh - batch * p.qs__op_num_heads;
        const qs_u64 src_off = (qs_u64)batch * (qs_u64)p.qs__op_x_sb
            + (qs_u64)head * (qs_u64)p.qs__op_x_sh
            + (qs_u64)s * (qs_u64)p.qs__op_x_ss;
        const qs_u64 dst_off = (qs_u64)batch * (qs_u64)p.qs__op_o_sb
            + (qs_u64)head * (qs_u64)p.qs__op_o_sh
            + (qs_u64)s * (qs_u64)p.qs__op_o_ss;

        if (d_idx < half_d) {
            const qs_i32 pos_i = Binding::in_t::pos_at(b, (qs_u64)batch * (qs_u64)p.qs__op_pos_sb + (qs_u64)s);
            const qs_u32 d0 = (p.qs__op_traditional != 0u) ? (2u * d_idx) : d_idx;
            const qs_u32 d1 = (p.qs__op_traditional != 0u) ? (2u * d_idx + 1u) : (d_idx + half_d);
            const auto src = Binding::in_t::src_row(b, src_off);
            const float x0 = Binding::in_t::load_f32(src, d0);
            const float x1 = Binding::in_t::load_f32(src, d1);
            const QsRopeDfPair r = qs_rope_df_rotate_pair(
                pos_i, p.qs__op_scale, p.qs__op_inv_freq_scale, p.qs__op_inv_freq_scale_lo, d_idx, x0, x1
            );
            Binding::store_t::store_rotated(b, dst_off, d0, d1, r);
        } else {
            const qs_u32 d = p.qs__op_rope_dims + (d_idx - half_d);
            Binding::store_t::copy_passthrough(b, src_off, dst_off, d);
        }
    }
};

// ---------------------------------------------------------------------------
// 5. Shared Paged & Dense GQA FlashAttention Core (1 simdgroup / (sq, hq, b))
// ---------------------------------------------------------------------------
struct LlmGqaFlashAttnCore {
    template <typename Params>
    static QS_DEVICE QS_FORCEINLINE void attend_step(
        QS_PARAM_REF(Params) p,
        QS_GLOBAL_CONST_PTR(qs_native_bf16) kp,
        QS_GLOBAL_CONST_PTR(qs_native_bf16) vp,
        qs_u32 D,
        qs_u32 n_elem,
        qs_u32 lane,
        QS_LLM_TRANS_PTR(float) q_reg,
        QS_LLM_TRANS_PTR(float) acc,
        QS_LLM_TRANS_REF(float) m_max,
        QS_LLM_TRANS_REF(float) l_sum,
        QS_LLM_TRANS_REF(bool) first
    ) {
        float dot = 0.0f;
        for (qs_u32 i = 0u; i < n_elem; ++i) {
            const qs_u32 d = i * 32u + lane;
            const float kv = (d < D) ? qs_nbf16_to_f32(kp[d]) : 0.0f;
            dot = qs_fma(q_reg[i], kv, dot);
        }
        dot = qs_simd_sum_fast(dot) * p.qs__op_scale;
        if (p.qs__op_softcap > 0.0f) {
            dot = p.qs__op_softcap * qs_tanh_f32(qs_clamp_f32(dot / p.qs__op_softcap, -15.0f, 15.0f));
        }

        const float m_new = first ? dot : qs_max_f32(m_max, dot);
        const float alpha = first ? 0.0f : qs_exp_f32(m_max - m_new);
        const float w_k = qs_exp_f32(dot - m_new);
        l_sum = l_sum * alpha + w_k;
        for (qs_u32 i = 0u; i < n_elem; ++i) {
            const qs_u32 d = i * 32u + lane;
            const float vv = (d < D) ? qs_nbf16_to_f32(vp[d]) : 0.0f;
            acc[i] = qs_fma(w_k, vv, acc[i] * alpha);
        }
        m_max = m_new;
        first = false;
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_TG3_LANE_ATTRS
    ) {
        const qs_u32 sq = QS_TG3_X();
        const qs_u32 hq = QS_TG3_Y();
        const qs_u32 batch = QS_TG3_Z();
        const qs_u32 lane = QS_HW_LANE_ID();
        if (sq >= p.qs__op_sq_dim || hq >= p.qs__op_hq_dim || batch >= p.qs__op_batch_size) return;

        const qs_u32 D = p.qs__op_head_dim;
        const qs_u32 n_elem = (D + 31u) >> 5;
        const qs_u64 qo_off = Binding::in_t::qo_offset(p, batch, sq, hq);
        QS_GLOBAL_PTR(qs_native_bf16) o_ptr =
            reinterpret_cast<QS_GLOBAL_PTR(qs_native_bf16)>(b.qs__op_y_out) + qo_off;

        qs_u32 min_k = 0u;
        qs_u32 max_k = 0u;
        if (!Binding::in_t::init_bounds(b, p, batch, sq, min_k, max_k)) {
            for (qs_u32 i = 0u; i < n_elem; ++i) {
                const qs_u32 d = i * 32u + lane;
                if (d < D) o_ptr[d] = qs_f32_to_nbf16(0.0f);
            }
            return;
        }

        const qs_u32 gqa = p.qs__op_hq_dim / p.qs__op_hkv_dim;
        const qs_u32 hkv = hq / gqa;
        QS_GLOBAL_CONST_PTR(qs_native_bf16) q_ptr =
            reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_q_in) + qo_off;

        float q_reg[QS_LLM_MAX_HEAD_DIM / 32u];
        float acc[QS_LLM_MAX_HEAD_DIM / 32u];
        for (qs_u32 i = 0u; i < n_elem; ++i) {
            const qs_u32 d = i * 32u + lane;
            q_reg[i] = (d < D) ? qs_nbf16_to_f32(q_ptr[d]) : 0.0f;
            acc[i] = 0.0f;
        }

        float m_max = 0.0f;
        float l_sum = 0.0f;
        bool first = true;

        Binding::in_t::template for_each_kv<LlmGqaFlashAttnCore>(
            b, p, batch, hkv, min_k, max_k, D, n_elem, lane, q_reg, acc, m_max, l_sum, first
        );

        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        for (qs_u32 i = 0u; i < n_elem; ++i) {
            const qs_u32 d = i * 32u + lane;
            if (d < D) o_ptr[d] = qs_f32_to_nbf16(acc[i] * inv_l);
        }
    }
};

// ---------------------------------------------------------------------------
// 6. Fused Add-Residual + RMSNorm Core (256 threads / row, exact vec8 + scalar)
// ---------------------------------------------------------------------------
struct LlmRmsNormResidualCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(float) sg_sums
        QS_METAL_MIN_TIDX_ATTRS
    ) {
#if defined(__METAL_VERSION__)
        const qs_u32 tgid = QS_BLOCK_IDX_X();
        const qs_u32 tid = QS_THREAD_IDX_FLAT();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 sgi = QS_HW_WARP_ID();
        if (tgid >= p.qs__op_m_dim) return;
        const qs_u32 H = p.qs__op_hidden_dim;
        const qs_u64 row_off = (qs_u64)tgid * (qs_u64)H;
        const device qs_native_bf16* xr = reinterpret_cast<const device qs_native_bf16*>(b.qs__op_x_in) + row_off;
        const device qs_native_bf16* rr = reinterpret_cast<const device qs_native_bf16*>(b.qs__op_residual_in) + row_off;
        const device qs_native_bf16* w = reinterpret_cast<const device qs_native_bf16*>(b.qs__op_weight_in);
        device qs_native_bf16* xo = Binding::store_t::x_out_row(b, row_off);
        device qs_native_bf16* no = Binding::store_t::normed_row(b, row_off);

        const bool vec8 = ((H & 7u) == 0u) &&
                          ((reinterpret_cast<ulong>(xo) & 15ul) == 0ul) &&
                          ((reinterpret_cast<ulong>(no) & 15ul) == 0ul) &&
                          (p.qs__op_has_weight == 0u || ((reinterpret_cast<ulong>(w) & 15ul) == 0ul));
        if (vec8) {
            const uint h_v8 = H >> 3;
            const bool inputs_aligned16 = ((reinterpret_cast<ulong>(xr) & 15ul) == 0ul) &&
                                          ((reinterpret_cast<ulong>(rr) & 15ul) == 0ul);
            const device uint4* wv = reinterpret_cast<const device uint4*>(w);
            device uint4* xov = reinterpret_cast<device uint4*>(xo);
            device uint4* nov = reinterpret_cast<device uint4*>(no);

            if (h_v8 <= 256u) {
                float4 x0 = float4(0.0f);
                float4 x1 = float4(0.0f);
                float sum_sq = 0.0f;
                if (tid < h_v8) {
                    uint4 sum_packed;
                    Binding::in_t::load_add_bf16x8(xr, rr, tid, inputs_aligned16, x0, x1, sum_packed);
                    xov[tid] = sum_packed;
                    float4 sq = x0 * x0;
                    sq = fma(x1, x1, sq);
                    sum_sq = (sq.x + sq.y) + (sq.z + sq.w);
                }
                const float sg = qs_simd_sum_fast(sum_sq);
                if (lane == 0u) sg_sums[sgi] = sg;
                QS_BARRIER_TG();

                if (tid == 0u) {
                    float total = 0.0f;
                    for (uint s = 0u; s < 8u; ++s) total += sg_sums[s];
                    sg_sums[0] = qs_rsqrt_f32(total / float(H) + p.qs__op_eps);
                }
                QS_BARRIER_TG();
                const float inv_rms = sg_sums[0];

                if (tid < h_v8) {
                    if (p.qs__op_has_weight != 0u) {
                        const uint4 wu = wv[tid];
                        const float4 w0 = float4(as_type<vec<qs_native_bf16, 4>>(wu.xy));
                        const float4 w1 = float4(as_type<vec<qs_native_bf16, 4>>(wu.zw));
                        const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms * w0));
                        const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms * w1));
                        nov[tid] = uint4(lo.x, lo.y, hi.x, hi.y);
                    } else {
                        const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms));
                        const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms));
                        nov[tid] = uint4(lo.x, lo.y, hi.x, hi.y);
                    }
                }
                return;
            }

            float4 sq_acc = float4(0.0f);
            for (uint v = tid; v < h_v8; v += QS_LLM_TRANS_TG_WIDTH) {
                float4 x0, x1;
                uint4 sum_packed;
                Binding::in_t::load_add_bf16x8(xr, rr, v, inputs_aligned16, x0, x1, sum_packed);
                xov[v] = sum_packed;
                sq_acc = fma(x0, x0, sq_acc);
                sq_acc = fma(x1, x1, sq_acc);
            }
            const float sum_sq = (sq_acc.x + sq_acc.y) + (sq_acc.z + sq_acc.w);
            const float sg = qs_simd_sum_fast(sum_sq);
            if (lane == 0u) sg_sums[sgi] = sg;
            QS_BARRIER_TG();

            if (tid == 0u) {
                float total = 0.0f;
                for (uint s = 0u; s < 8u; ++s) total += sg_sums[s];
                sg_sums[0] = qs_rsqrt_f32(total / float(H) + p.qs__op_eps);
            }
            QS_BARRIER_TG();
            const float inv_rms = sg_sums[0];

            if (p.qs__op_has_weight != 0u) {
                for (uint v = tid; v < h_v8; v += QS_LLM_TRANS_TG_WIDTH) {
                    const uint4 xu = xov[v];
                    const uint4 wu = wv[v];
                    const float4 x0 = float4(as_type<vec<qs_native_bf16, 4>>(xu.xy));
                    const float4 x1 = float4(as_type<vec<qs_native_bf16, 4>>(xu.zw));
                    const float4 w0 = float4(as_type<vec<qs_native_bf16, 4>>(wu.xy));
                    const float4 w1 = float4(as_type<vec<qs_native_bf16, 4>>(wu.zw));
                    const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms * w0));
                    const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms * w1));
                    nov[v] = uint4(lo.x, lo.y, hi.x, hi.y);
                }
            } else {
                for (uint v = tid; v < h_v8; v += QS_LLM_TRANS_TG_WIDTH) {
                    const uint4 xu = xov[v];
                    const float4 x0 = float4(as_type<vec<qs_native_bf16, 4>>(xu.xy));
                    const float4 x1 = float4(as_type<vec<qs_native_bf16, 4>>(xu.zw));
                    const uint2 lo = as_type<uint2>(bfloat4(x0 * inv_rms));
                    const uint2 hi = as_type<uint2>(bfloat4(x1 * inv_rms));
                    nov[v] = uint4(lo.x, lo.y, hi.x, hi.y);
                }
            }
            return;
        }

        float sum_sq = 0.0f;
        for (qs_u32 h = tid; h < H; h += QS_LLM_TRANS_TG_WIDTH) {
            const float sum_v = qs_nbf16_to_f32(xr[h]) + qs_nbf16_to_f32(rr[h]);
            const qs_native_bf16 sum_bf = qs_f32_to_nbf16(sum_v);
            xo[h] = sum_bf;
            const float fv = qs_nbf16_to_f32(sum_bf);
            sum_sq = qs_fma(fv, fv, sum_sq);
        }
        const float sg = qs_simd_sum_fast(sum_sq);
        if (lane == 0u) sg_sums[sgi] = sg;
        QS_BARRIER_TG();

        if (tid == 0u) {
            float total = 0.0f;
            for (qs_u32 s = 0u; s < 8u; ++s) total += sg_sums[s];
            sg_sums[0] = qs_rsqrt_f32(total / (float)H + p.qs__op_eps);
        }
        QS_BARRIER_TG();
        const float inv_rms = sg_sums[0];

        if (p.qs__op_has_weight != 0u) {
            for (qs_u32 h = tid; h < H; h += QS_LLM_TRANS_TG_WIDTH) {
                no[h] = qs_f32_to_nbf16(qs_nbf16_to_f32(xo[h]) * inv_rms * qs_nbf16_to_f32(w[h]));
            }
        } else {
            for (qs_u32 h = tid; h < H; h += QS_LLM_TRANS_TG_WIDTH) {
                no[h] = qs_f32_to_nbf16(qs_nbf16_to_f32(xo[h]) * inv_rms);
            }
        }
#else
        (void)b;
        (void)p;
        (void)sg_sums;
#endif
    }
};

} // namespace qs_cores

#endif // QS_LLM_TRANSCENDENTAL_CORE_QKH_HPP
