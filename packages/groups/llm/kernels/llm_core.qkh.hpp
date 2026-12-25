// SPDX-License-Identifier: Apache-2.0
// Composable portable C++14 KGDAG cores and hooks for `quickgroup-llm` core ops:
//   - `LlmGreedyArgmaxCore` (`llm_greedy_argmax_bf16`, `llm_greedy_argmax_f32`)
//   - `LlmGdnStepCore` (`llm_gdn_step_bf16`)
//   - `LlmCombineCore` (`llm_combine_bf16`)
//   - `LlmPagedKvCopyCore` (`llm_paged_kv_append_bf16`, `llm_kv_cow_copy_bf16`)
//
// Compiles cleanly on Metal 3.2+, CUDA, AMD HIP, RDNA4, and C++14 host ABI verification
// via `qs_kernel.h` with zero backend-specific namespaces.

#ifndef QS_LLM_CORE_QKH_HPP
#define QS_LLM_CORE_QKH_HPP

#ifndef QS_LLM_CORE_TG_WIDTH
#define QS_LLM_CORE_TG_WIDTH 256u
#endif

#if defined(__METAL_VERSION__)
#define QS_LLM_CORE_REF(T) thread T&
#else
#define QS_LLM_CORE_REF(T) T&
#endif

namespace qs_hooks {

// ---------------------------------------------------------------------------
// 1. Greedy Argmax Loaders & Tee Store (`llm_greedy_argmax_{bf16,f32}`)
// ---------------------------------------------------------------------------

/// BF16 row logits loader (`.in` slot, `bf16 -> f32`).
struct LlmBf16LogitsLoader {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_at(
        QS_CONST_REF(Bindings) b,
        qs_u64 row_off,
        qs_u32 col
    ) {
        QS_GLOBAL_CONST_PTR(qs_native_bf16) row =
            reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_logits) + row_off;
        return qs_nbf16_to_f32(row[col]);
    }
};

/// F32 row logits loader (`.in` slot, `f32 -> f32`).
struct LlmF32LogitsLoader {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_at(
        QS_CONST_REF(Bindings) b,
        qs_u64 row_off,
        qs_u32 col
    ) {
        QS_GLOBAL_CONST_PTR(float) row = b.qs__op_logits + row_off;
        return row[col];
    }
};

/// Argmax `(id, val)` heterogeneous tee store (`.store` slot, `out_arity = 2`, `(i32, f32)`).
struct LlmArgmaxTeeStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE void apply(
        qs_i32 id,
        float val,
        QS_CONST_REF(CtxT) ctx
    ) {
        ctx.qs__op_out_ids[ctx.row_idx] = id;
        ctx.qs__op_out_vals[ctx.row_idx] = val;
    }
};

// ---------------------------------------------------------------------------
// 2. GDN / DeltaNet Recurrent State Inputs & Tee Store (`llm_gdn_step_bf16`)
// ---------------------------------------------------------------------------

/// Read-only GDN step inputs (`Q`, `K`, `V`, `decay`, `beta`).
struct LlmGdnInputsLoader {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE QS_GLOBAL_CONST_PTR(qs_native_bf16) q_ptr(
        QS_CONST_REF(Bindings) b,
        qs_u64 bh,
        qs_u32 dk
    ) {
        return reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_q_in) + bh * (qs_u64)dk;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE QS_GLOBAL_CONST_PTR(qs_native_bf16) k_ptr(
        QS_CONST_REF(Bindings) b,
        qs_u64 bh,
        qs_u32 dk
    ) {
        return reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_k_in) + bh * (qs_u64)dk;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float v_val(
        QS_CONST_REF(Bindings) b,
        qs_u64 bh,
        qs_u32 dv,
        qs_u32 dv_dim
    ) {
        QS_GLOBAL_CONST_PTR(qs_native_bf16) vp =
            reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_v_in);
        return qs_nbf16_to_f32(vp[bh * (qs_u64)dv_dim + (qs_u64)dv]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float decay_val(QS_CONST_REF(Bindings) b, qs_u64 bh) {
        return b.qs__op_decay_in[bh];
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float beta_val(QS_CONST_REF(Bindings) b, qs_u64 bh) {
        return b.qs__op_beta_in[bh];
    }
};

/// GDN mutable state + BF16 output tee store (`.store` slot, `out_arity = 2`, `(f32, bf16)`).
struct LlmGdnTeeStore {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE QS_GLOBAL_PTR(float) state_row(
        QS_CONST_REF(Bindings) b,
        qs_u64 bh,
        qs_u32 dv,
        qs_u32 dv_dim,
        qs_u32 dk_dim
    ) {
        return b.qs__op_state_io + (bh * (qs_u64)dv_dim + (qs_u64)dv) * (qs_u64)dk_dim;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_out(
        QS_CONST_REF(Bindings) b,
        qs_u64 bh,
        qs_u32 dv,
        qs_u32 dv_dim,
        float out_v
    ) {
        QS_GLOBAL_PTR(qs_native_bf16) op =
            reinterpret_cast<QS_GLOBAL_PTR(qs_native_bf16)>(b.qs__op_y_out);
        op[bh * (qs_u64)dv_dim + (qs_u64)dv] = qs_f32_to_nbf16(out_v);
    }
};

// ---------------------------------------------------------------------------
// 3. Deterministic MoE Route Combine Loader & Store (`llm_combine_bf16`)
// ---------------------------------------------------------------------------

/// Route-weighted BF16/F32 combine input loader (`.in` slot).
struct LlmCombineRouteLoader {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_x(
        QS_CONST_REF(Bindings) b,
        qs_u64 route,
        qs_u32 width,
        qs_u32 col
    ) {
        QS_GLOBAL_CONST_PTR(qs_native_bf16) xp =
            reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_x_in);
        return qs_nbf16_to_f32(xp[route * (qs_u64)width + (qs_u64)col]);
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE float load_w(QS_CONST_REF(Bindings) b, qs_u64 route) {
        return b.qs__op_weights_in[route];
    }
};

/// Plain BF16 2D/flat output store (`.store` slot, `f32 -> bf16`).
struct LlmBf16OutStore {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE void store_at(
        QS_CONST_REF(Bindings) b,
        qs_u64 off,
        float val
    ) {
        QS_GLOBAL_PTR(qs_native_bf16) op =
            reinterpret_cast<QS_GLOBAL_PTR(qs_native_bf16)>(b.qs__op_y_out);
        op[off] = qs_f32_to_nbf16(val);
    }
};

// ---------------------------------------------------------------------------
// 4. Paged KV Append & CoW Page Prefix Copy Hooks
// ---------------------------------------------------------------------------

/// Slot-mapping destination index hook (`.dst_index` slot, `role = .index_map`, `u32 -> i32`).
/// Returns physical slot index in `[0, total_slots)` or `-1` when OOB/skip.
struct LlmSlotMappingIndex {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i32 apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 m = ctx.row_idx;
        if (m >= ctx.qs__op_m_dim) return -1;
        const qs_i32 slot = ctx.qs__op_slot_mapping[m];
        if (slot < 0 || (qs_u32)slot >= ctx.qs__op_total_slots) return -1;
        return slot;
    }
};

/// External pre-rotated K/V pair source loader for `llm_paged_kv_append_bf16`.
struct LlmKvPairLoader {
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE bool resolve_copy(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) /*unused_p*/,
        qs_u32 hkv,
        qs_u32 hkv_dim,
        qs_u32 head_dim,
        qs_u32 row,
        qs_i32 dst_slot,
        QS_LLM_CORE_REF(QS_GLOBAL_CONST_PTR(qs_native_bf16)) ks_out,
        QS_LLM_CORE_REF(QS_GLOBAL_CONST_PTR(qs_native_bf16)) vs_out,
        QS_LLM_CORE_REF(qs_u64) dst_off_out
    ) {
        const qs_u64 src_off = ((qs_u64)row * (qs_u64)hkv_dim + (qs_u64)hkv) * (qs_u64)head_dim;
        dst_off_out = ((qs_u64)(qs_u32)dst_slot * (qs_u64)hkv_dim + (qs_u64)hkv) * (qs_u64)head_dim;
        ks_out = reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_k_in) + src_off;
        vs_out = reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_v_in) + src_off;
        return true;
    }
};

/// In-cache page prefix source loader for `llm_kv_cow_copy_bf16`.
struct LlmKvCowSrcLoader {
    template <typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE bool resolve_copy(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        qs_u32 hkv,
        qs_u32 hkv_dim,
        qs_u32 head_dim,
        qs_u32 tok,
        qs_i32 /*unused_dst_slot*/,
        QS_LLM_CORE_REF(QS_GLOBAL_CONST_PTR(qs_native_bf16)) ks_out,
        QS_LLM_CORE_REF(QS_GLOBAL_CONST_PTR(qs_native_bf16)) vs_out,
        QS_LLM_CORE_REF(qs_u64) dst_off_out
    ) {
        if (tok >= p.qs__op_copy_tokens) return false;
        if (p.qs__op_src_page >= p.qs__op_num_pages ||
            p.qs__op_dst_page >= p.qs__op_num_pages ||
            p.qs__op_src_page == p.qs__op_dst_page ||
            p.qs__op_copy_tokens > p.qs__op_page_size)
        {
            return false;
        }
        const qs_u64 src_slot = (qs_u64)p.qs__op_src_page * (qs_u64)p.qs__op_page_size + (qs_u64)tok;
        const qs_u64 dst_slot = (qs_u64)p.qs__op_dst_page * (qs_u64)p.qs__op_page_size + (qs_u64)tok;
        const qs_u64 src_off = (src_slot * (qs_u64)hkv_dim + (qs_u64)hkv) * (qs_u64)head_dim;
        dst_off_out = (dst_slot * (qs_u64)hkv_dim + (qs_u64)hkv) * (qs_u64)head_dim;
        ks_out = reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_k_cache) + src_off;
        vs_out = reinterpret_cast<QS_GLOBAL_CONST_PTR(qs_native_bf16)>(b.qs__op_v_cache) + src_off;
        return true;
    }
};

/// Paged K/V cache pair tee store (`.store` slot, `out_arity = 2`, `k_cache` + `v_cache`).
struct LlmKvCachePairStore {
    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE QS_GLOBAL_PTR(qs_native_bf16) k_dst(
        QS_CONST_REF(Bindings) b,
        qs_u64 dst_off
    ) {
        return reinterpret_cast<QS_GLOBAL_PTR(qs_native_bf16)>(b.qs__op_k_cache) + dst_off;
    }

    template <typename Bindings>
    static QS_DEVICE QS_FORCEINLINE QS_GLOBAL_PTR(qs_native_bf16) v_dst(
        QS_CONST_REF(Bindings) b,
        qs_u64 dst_off
    ) {
        return reinterpret_cast<QS_GLOBAL_PTR(qs_native_bf16)>(b.qs__op_v_cache) + dst_off;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// ---------------------------------------------------------------------------
// 1. Deterministic Parallel Greedy Argmax Core (256 threads / row)
// ---------------------------------------------------------------------------
struct LlmGreedyArgmaxCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(float) tg_val,
        QS_SHARED_PTR(qs_u32) tg_idx
        QS_METAL_TG1_TID_ATTRS
    ) {
        const qs_u32 tgid = QS_TG1_IDX();
        const qs_u32 tid = QS_THREAD_IDX_FLAT();
        if (tgid >= p.qs__op_batch_size || p.qs__op_vocab_size == 0u) return;
        const qs_u32 V = p.qs__op_vocab_size;
        const qs_u64 row_off = (qs_u64)tgid * (qs_u64)V;

        const bool have = (tid < V);
        float best_v = 0.0f;
        qs_u32 best_i = tid;
        if (have) {
            best_v = Binding::in_t::load_at(b, row_off, tid);
            qs_u32 max_mag = qs_f32_to_bits(best_v) & 0x7FFFFFFFu;
            for (qs_u32 v = tid + QS_LLM_CORE_TG_WIDTH; v < V; v += QS_LLM_CORE_TG_WIDTH) {
                const float fv = Binding::in_t::load_at(b, row_off, v);
                const qs_u32 mag = qs_f32_to_bits(fv) & 0x7FFFFFFFu;
                if (mag > max_mag) max_mag = mag;
                if (fv > best_v) {
                    best_v = fv;
                    best_i = v;
                }
            }
            if (max_mag > 0x7F800000u) {
                best_v = Binding::in_t::load_at(b, row_off, tid);
                best_i = tid;
                for (qs_u32 v = tid + QS_LLM_CORE_TG_WIDTH; v < V; v += QS_LLM_CORE_TG_WIDTH) {
                    const float fv = Binding::in_t::load_at(b, row_off, v);
                    if (qs_argmax_better_mlx(fv, v, best_v, best_i)) {
                        best_v = fv;
                        best_i = v;
                    }
                }
            }
        }
        QS_GREEDY_ARGMAX_REDUCE_TG256(have, best_v, best_i, tid, tg_val, tg_idx);

        if (tid == 0u) {
            typename Binding::Coord coord;
            coord.row_idx = tgid;
            coord.col_idx = 0u;
            coord.k_idx = 0u;
            coord.batch_idx = 0u;
            coord.group_idx = 0u;
            coord.lane_idx = 0u;
            coord.warp_idx = 0u;
            coord.row_len = V;
            coord.head_idx = 0u;
            Binding::call_store(b, p, coord, (qs_i32)tg_idx[0], tg_val[0]);
        }
    }
};

// ---------------------------------------------------------------------------
// 2. GDN / DeltaNet Recurrent State Step Core (32 threads / (dv, h, b))
// ---------------------------------------------------------------------------
struct LlmGdnStepCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 dv = QS_BLOCK_IDX_X();
        const qs_u32 h = QS_BLOCK_IDX_Y();
        const qs_u32 batch = QS_BLOCK_IDX_Z();
        const qs_u32 lane = QS_HW_LANE_ID();
        if (dv >= p.qs__op_dv_dim || h >= p.qs__op_num_heads || batch >= p.qs__op_batch_size) return;

        const qs_u32 dk_dim = p.qs__op_dk_dim;
        const qs_u32 dv_dim = p.qs__op_dv_dim;
        const qs_u64 bh = (qs_u64)batch * (qs_u64)p.qs__op_num_heads + (qs_u64)h;
        QS_GLOBAL_CONST_PTR(qs_native_bf16) q_ptr = Binding::in_t::q_ptr(b, bh, dk_dim);
        QS_GLOBAL_CONST_PTR(qs_native_bf16) k_ptr = Binding::in_t::k_ptr(b, bh, dk_dim);
        const float v_val = Binding::in_t::v_val(b, bh, dv, dv_dim);
        const float g_val = Binding::in_t::decay_val(b, bh);
        const float b_val = Binding::in_t::beta_val(b, bh);
        QS_GLOBAL_PTR(float) s_row = Binding::store_t::state_row(b, bh, dv, dv_dim, dk_dim);

        float pred = 0.0f;
        for (qs_u32 dk = lane; dk < dk_dim; dk += 32u) {
            const float s_dec = s_row[dk] * g_val;
            s_row[dk] = s_dec;
            pred = qs_fma(s_dec, qs_nbf16_to_f32(k_ptr[dk]), pred);
        }
        pred = qs_simd_sum_fast(pred);
        const float delta = b_val * (v_val - pred);

        float out_v = 0.0f;
        for (qs_u32 dk = lane; dk < dk_dim; dk += 32u) {
            const float s_new = qs_fma(qs_nbf16_to_f32(k_ptr[dk]), delta, s_row[dk]);
            s_row[dk] = s_new;
            out_v = qs_fma(s_new, qs_nbf16_to_f32(q_ptr[dk]), out_v);
        }
        out_v = qs_simd_sum_fast(out_v);
        if (lane == 0u) {
            Binding::store_t::store_out(b, bh, dv, dv_dim, out_v);
        }
    }
};

// ---------------------------------------------------------------------------
// 3. Deterministic MoE Route Combine Core (1 thread / output element)
// ---------------------------------------------------------------------------
struct LlmCombineCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
        const qs_u32 col = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
        const qs_u32 row = QS_BLOCK_IDX_Y() * QS_BLOCK_DIM_Y() + QS_THREAD_IDX_Y();
        if (col >= p.qs__op_width_dim || row >= p.qs__op_tokens_dim) return;
        float sum = 0.0f;
        for (qs_u32 i = 0u; i < p.qs__op_routes_dim; ++i) {
            const qs_u64 route = (qs_u64)row * (qs_u64)p.qs__op_routes_dim + (qs_u64)i;
            sum = qs_fma(
                Binding::in_t::load_x(b, route, p.qs__op_width_dim, col),
                Binding::in_t::load_w(b, route),
                sum
            );
        }
        Binding::store_t::store_at(b, (qs_u64)row * (qs_u64)p.qs__op_width_dim + (qs_u64)col, sum);
    }
};

// ---------------------------------------------------------------------------
// 4. Shared Paged KV Copy Core (32 threads / (hkv, row))
//    Specializes on `.in` (`LlmKvPairLoader` vs `LlmKvCowSrcLoader`) and
//    `.dst_index` (`LlmSlotMappingIndex` vs identity).
// ---------------------------------------------------------------------------
struct LlmPagedKvCopyCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_TG2_LANE_ATTRS
    ) {
        const qs_u32 hkv = QS_TG2_X();
        const qs_u32 row = QS_TG2_Y();
        const qs_u32 lane = QS_HW_LANE_ID();
        const qs_u32 hkv_dim = p.qs__op_hkv_dim;
        if (lane >= 32u || hkv >= hkv_dim) return;
        const qs_u32 D = p.qs__op_head_dim;

        typename Binding::Coord coord;
        coord.row_idx = row;
        coord.col_idx = 0u;
        coord.k_idx = 0u;
        coord.batch_idx = 0u;
        coord.group_idx = 0u;
        coord.lane_idx = lane;
        coord.warp_idx = 0u;
        coord.row_len = D;
        coord.head_idx = hkv;

        const qs_i32 dst_slot = Binding::eval_dst_index((qs_i32)0, b, p, coord);
        if (dst_slot < 0) return;
        QS_GLOBAL_CONST_PTR(qs_native_bf16) ks = 0;
        QS_GLOBAL_CONST_PTR(qs_native_bf16) vs = 0;
        qs_u64 dst_off = 0ull;
        if (!Binding::in_t::resolve_copy(b, p, hkv, hkv_dim, D, row, dst_slot, ks, vs, dst_off)) return;

        QS_GLOBAL_PTR(qs_native_bf16) kd = Binding::store_t::k_dst(b, dst_off);
        QS_GLOBAL_PTR(qs_native_bf16) vd = Binding::store_t::v_dst(b, dst_off);
        for (qs_u32 d = lane; d < D; d += 32u) {
            kd[d] = ks[d];
            vd[d] = vs[d];
        }
    }
};

} // namespace qs_cores

#endif // QS_LLM_CORE_QKH_HPP
