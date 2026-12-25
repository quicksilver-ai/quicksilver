// SPDX-License-Identifier: Apache-2.0
// Portable C++14 Wave 2A Row-Reduction / Norm / FWHT / Activation-Quant KGDAG Core (`RowNormQuantCore`)
// plus swappable row-op & epilogue hooks (Metal MSL, CUDA/NVPTX, AMD HIP, Host).
// Reuses single-owner `qs_fwht::{splitmix64_sign, fwht256_in_reg, block256_quant_scale, precise_div_f32}`,
// `qs_round_rne_clamp_i8_turbonax` (shared with `MOE-11` / `LIN-04` B256F quant), and
// `qs_simd32_{sum,max}_precise` / `qs_rsqrt_precise` from `qs_kernel.h` — zero duplicated math.
// Compile-time policy tag `Binding::store_t::kRowOp` eliminates unused modes with zero runtime branch overhead.
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_cores {

template <qs_u32 OpKind>
struct RowNormQuantDispatch;

// OpKind 0: 1-warp (32-lane) per-head RMSNorm (e.g. `HeadRmsNormBhsd`, supports in-place).
// Grid: (dim0 = n_heads, dim1 = s_len, 1), TG: (32, 1, 1), zero smem.
template <>
struct RowNormQuantDispatch<0u> {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        (void)smem;
        const qs_u32 h = QS_BLOCK_IDX_X();
        const qs_u32 s = QS_BLOCK_IDX_Y();
        const qs_u32 dim0 = p.qs__op_dim0;
        const qs_u32 dim1 = p.qs__op_dim1;
        const qs_u32 dim2 = p.qs__op_dim2;
        if (h >= dim0 || s >= dim1 || dim2 == 0u) return;
        const qs_u32 lane = QS_HW_LANE_ID();
        if (lane >= 32u) return;

        typename Binding::Coord coord;
        coord.row_idx = s;
        coord.k_idx = 0u;
        coord.batch_idx = dim0;
        coord.group_idx = dim1;
        coord.lane_idx = lane;
        coord.warp_idx = 0u;
        coord.row_len = dim2;
        coord.head_idx = h;

        float sq = 0.0f;
        for (qs_u32 d = lane; d < dim2; d += 32u) {
            coord.col_idx = d;
            const float v = Binding::eval_in(b, p, coord);
            sq += v * v;
        }
        sq = qs_simd32_sum_precise(sq);
        const float irms = qs_rsqrt_precise(sq / (float)dim2 + p.qs__op_eps);
        for (qs_u32 d = lane; d < dim2; d += 32u) {
            coord.col_idx = d;
            const float v = Binding::eval_in(b, p, coord);
            (void)Binding::eval_store(v * irms, b, p, coord);
        }
    }
};

// OpKind 1: 8-warp (256-thread) per-(stream, token) RMSNorm (`HcGroupNormBf16`).
// Grid: (dim0 = hc, dim1 = s_len, 1), TG: (256, 1, 1), smem_bytes = 32.
template <>
struct RowNormQuantDispatch<1u> {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 c = QS_BLOCK_IDX_X();
        const qs_u32 s = QS_BLOCK_IDX_Y();
        const qs_u32 dim0 = p.qs__op_dim0;
        const qs_u32 dim1 = p.qs__op_dim1;
        const qs_u32 dim2 = p.qs__op_dim2;
        if (c >= dim0 || s >= dim1 || dim2 == 0u) return;
        const qs_u32 tid = QS_HW_WARP_ID() * QS_HW_WARP_SIZE + QS_HW_LANE_ID();
        if (tid >= 256u) return;
        const qs_u32 sg32 = tid >> 5u;
        const qs_u32 lane32 = tid & 31u;

        typename Binding::Coord coord;
        coord.row_idx = s;
        coord.k_idx = 0u;
        coord.batch_idx = dim0;
        coord.group_idx = dim1;
        coord.lane_idx = lane32;
        coord.warp_idx = sg32;
        coord.row_len = dim2;
        coord.head_idx = c;

        float local_sq = 0.0f;
        for (qs_u32 d = tid; d < dim2; d += 256u) {
            coord.col_idx = d;
            const float v = Binding::eval_in(b, p, coord);
            local_sq += v * v;
        }
        const float warp_sq = qs_simd32_sum_precise(local_sq);
        QS_SHARED_PTR(float) sg_sums = reinterpret_cast<QS_SHARED_PTR(float)>(smem);
        if (lane32 == 0u) sg_sums[sg32] = warp_sq;
        QS_BARRIER_TG();
        if (sg32 == 0u) {
            const float val = (lane32 < 8u) ? sg_sums[lane32] : 0.0f;
            const float tot_sq = qs_simd32_sum_precise(val);
            if (lane32 == 0u) {
                sg_sums[0] = qs_rsqrt_precise(tot_sq / (float)dim2 + p.qs__op_eps);
            }
        }
        QS_BARRIER_TG();
        const float irms = sg_sums[0];

        for (qs_u32 d = tid; d < dim2; d += 256u) {
            coord.col_idx = d;
            const float v = Binding::eval_in(b, p, coord);
            (void)Binding::eval_store(v * irms, b, p, coord);
        }
    }
};

// OpKind 2: 1-warp (32 lanes x 8 elems) orthonormal FWHT-256 (`H256RotateBf16`).
// Grid: (dim1 = k_dim / 256, dim0 = m_rows, 1), TG: (32, 1, 1), zero smem.
template <>
struct RowNormQuantDispatch<2u> {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        (void)smem;
        const qs_u32 blk = QS_BLOCK_IDX_X();
        const qs_u32 row = QS_BLOCK_IDX_Y();
        const qs_u32 dim0 = p.qs__op_dim0;
        const qs_u32 dim1 = p.qs__op_dim1;
        const qs_u32 dim2 = p.qs__op_dim2;
        if (blk >= dim1 || row >= dim0) return;
        const qs_u32 lane = QS_HW_LANE_ID();
        if (lane >= 32u) return;

        typename Binding::Coord coord;
        coord.row_idx = row;
        coord.batch_idx = dim0;
        coord.group_idx = dim1;
        coord.lane_idx = lane;
        coord.warp_idx = 0u;
        coord.row_len = dim2;
        coord.head_idx = blk;

        const qs_u32 k0 = blk * 256u + lane * 8u;
        float v[8];
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 r = 0u; r < 8u; ++r) {
            coord.col_idx = k0 + r;
            coord.k_idx = lane * 8u + r;
            v[r] = Binding::eval_in(b, p, coord);
        }

        qs_fwht::fwht256_in_reg(v, lane);

#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 r = 0u; r < 8u; ++r) {
            coord.col_idx = k0 + r;
            coord.k_idx = lane * 8u + r;
            (void)Binding::eval_store(v[r], b, p, coord);
        }
    }
};

// OpKind 3: 1-warp per-group-32 symmetric INT8 activation quantization (`QuantActFg32`).
// Grid: (dim1 = K / 32, dim0 = M, 1), TG: (32, 1, 1), zero smem; row-major scales `x_s[m * nb32 + b]`.
template <>
struct RowNormQuantDispatch<3u> {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        (void)smem;
        const qs_u32 blk = QS_BLOCK_IDX_X();
        const qs_u32 row = QS_BLOCK_IDX_Y();
        const qs_u32 dim0 = p.qs__op_dim0;
        const qs_u32 dim1 = p.qs__op_dim1;
        const qs_u32 dim2 = p.qs__op_dim2;
        if (blk >= dim1 || row >= dim0) return;
        const qs_u32 lane = QS_HW_LANE_ID();
        if (lane >= 32u) return;

        typename Binding::Coord coord;
        coord.row_idx = row;
        coord.col_idx = blk * 32u + lane;
        coord.k_idx = lane;
        coord.batch_idx = dim0;
        coord.group_idx = dim1;
        coord.lane_idx = lane;
        coord.warp_idx = 0u;
        coord.row_len = dim2;
        coord.head_idx = blk;

        const float v = Binding::eval_in(b, p, coord);
        const float amax = qs_simd32_max_precise(qs_fabs(v));
        const float sc = qs_fmax(qs_fwht::precise_div_f32(amax, 127.0f), p.qs__op_eps);
        if (lane == 0u) {
            b.qs__op_x_s[(qs_u64)row * (qs_u64)dim1 + (qs_u64)blk] = sc;
        }
        (void)Binding::eval_store(qs_fwht::precise_div_f32(v, sc), b, p, coord);
    }
};

// OpKind 4: 1-warp per-group-256 B256F symmetric INT8 activation quantization (`QuantActB256f`).
// Grid: (dim1 = K / 256, dim0 = M, 1), TG: (32, 1, 1), zero smem; block-major scales `x_s[b * M + m]`.
template <>
struct RowNormQuantDispatch<4u> {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        (void)smem;
        const qs_u32 blk = QS_BLOCK_IDX_X();
        const qs_u32 row = QS_BLOCK_IDX_Y();
        const qs_u32 dim0 = p.qs__op_dim0;
        const qs_u32 dim1 = p.qs__op_dim1;
        const qs_u32 dim2 = p.qs__op_dim2;
        if (blk >= dim1 || row >= dim0) return;
        const qs_u32 lane = QS_HW_LANE_ID();
        if (lane >= 32u) return;

        typename Binding::Coord coord;
        coord.row_idx = row;
        coord.batch_idx = dim0;
        coord.group_idx = dim1;
        coord.lane_idx = lane;
        coord.warp_idx = 0u;
        coord.row_len = dim2;
        coord.head_idx = blk;

        float vals[8];
#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 i = 0u; i < 8u; ++i) {
            const qs_u32 c_local = i * 32u + lane;
            coord.col_idx = blk * 256u + c_local;
            coord.k_idx = c_local;
            vals[i] = Binding::eval_in(b, p, coord);
        }

        const qs_fwht::Block256QuantScale q = qs_fwht::block256_quant_scale(vals, p.qs__op_eps, false);
        if (lane == 0u) {
            b.qs__op_x_s[(qs_u64)blk * (qs_u64)dim0 + (qs_u64)row] = q.sv;
        }

#if defined(__clang__)
#pragma clang loop unroll(full)
#endif
        for (qs_u32 i = 0u; i < 8u; ++i) {
            const qs_u32 c_local = i * 32u + lane;
            coord.col_idx = blk * 256u + c_local;
            coord.k_idx = c_local;
            (void)Binding::eval_store(vals[i] * q.inv, b, p, coord);
        }
    }
};

// OpKind 5: Per-(row, col) mean reduction across `dim0 = hc` streams (`Hc4CollapseBf16`, `HcDynamicMixBf16`).
// Grid: (ceil((dim1 * dim2) / 256), 1, 1), TG: (256, 1, 1), zero smem.
template <>
struct RowNormQuantDispatch<5u> {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        (void)smem;
        const qs_u32 hc = p.qs__op_dim0;
        const qs_u32 s_len = p.qs__op_dim1;
        const qs_u32 hidden = p.qs__op_dim2;
        if (hc == 0u || s_len == 0u || hidden == 0u) return;
        const qs_u64 total = (qs_u64)s_len * (qs_u64)hidden;
        const qs_u32 tid = QS_HW_WARP_ID() * QS_HW_WARP_SIZE + QS_HW_LANE_ID();
        const qs_u64 gid64 = (qs_u64)QS_BLOCK_IDX_X() * 256ull + (qs_u64)tid;
        if (gid64 >= total) return;
        const qs_u32 gid = (qs_u32)gid64;
        const qs_u32 s = gid / hidden;
        const qs_u32 d = gid - s * hidden;

        typename Binding::Coord coord;
        coord.row_idx = s;
        coord.col_idx = d;
        coord.k_idx = gid;
        coord.batch_idx = hc;
        coord.group_idx = s_len;
        coord.lane_idx = tid & 31u;
        coord.warp_idx = tid >> 5u;
        coord.row_len = hidden;
        coord.head_idx = 0u;

        float acc = 0.0f;
        for (qs_u32 c = 0u; c < hc; ++c) {
            coord.head_idx = c;
            acc += Binding::eval_in(b, p, coord);
        }
        (void)Binding::eval_store(acc / (float)hc, b, p, coord);
    }
};

// OpKind 6: 1-warp dual-stream Q-RMSNorm + raw Gate split (`q4_qsa_split_q_gate_norm`).
// Grid: (dim0 = HQ, dim1 = S, 1), TG: (32, 1, 1), zero smem.
template <>
struct RowNormQuantDispatch<6u> {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        (void)smem;
        const qs_u32 h = QS_BLOCK_IDX_X();
        const qs_u32 s = QS_BLOCK_IDX_Y();
        const qs_u32 dim0 = p.qs__op_dim0;
        const qs_u32 dim1 = p.qs__op_dim1;
        const qs_u32 dim2 = p.qs__op_dim2;
        if (h >= dim0 || s >= dim1 || dim2 == 0u) return;
        const qs_u32 lane = QS_HW_LANE_ID();
        if (lane >= 32u) return;

        typename Binding::Coord coord;
        coord.row_idx = s;
        coord.batch_idx = dim0;
        coord.group_idx = dim1;
        coord.lane_idx = lane;
        coord.warp_idx = 0u;
        coord.row_len = dim2;
        coord.head_idx = h;

        float sq = 0.0f;
        coord.k_idx = 0u;
        for (qs_u32 d = lane; d < dim2; d += 32u) {
            coord.col_idx = d;
            const float v = Binding::eval_in(b, p, coord);
            sq += v * v;
        }
        sq = qs_simd32_sum_precise(sq);
        const float irms = qs_rsqrt_precise(sq / (float)dim2 + p.qs__op_eps);

        for (qs_u32 d = lane; d < dim2; d += 32u) {
            coord.col_idx = d;
            coord.k_idx = 0u;
            const float qv = Binding::eval_in(b, p, coord);
            (void)Binding::eval_store(qv * irms, b, p, coord);
            coord.k_idx = 1u;
            const float gv = Binding::eval_in(b, p, coord);
            (void)Binding::eval_store(gv, b, p, coord);
        }
    }
};

// OpKind 7: 1-warp HF GDN split Q/K (L2/RMS-normalized with 1/dk and 1/sqrt(dk)) + V copy (`q4_gdn_hf_split_qk_norm_v`).
// Grid: (2 * hk + hv, s_len, 1), TG: (32, 1, 1), zero smem.
template <>
struct RowNormQuantDispatch<7u> {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        (void)smem;
        const qs_u32 h_global = QS_BLOCK_IDX_X();
        const qs_u32 t = QS_BLOCK_IDX_Y();
        const qs_u32 s_len = p.qs__op_s_len;
        const qs_u32 hk = p.qs__op_hk;
        const qs_u32 hv = p.qs__op_hv;
        const qs_u32 dk = p.qs__op_dk;
        const qs_u32 dv = p.qs__op_dv;
        if (t >= s_len || h_global >= 2u * hk + hv) return;
        const qs_u32 lane = QS_HW_LANE_ID();
        if (lane >= 32u) return;

        typename Binding::Coord coord;
        coord.row_idx = t;
        coord.batch_idx = hk;
        coord.group_idx = hv;
        coord.lane_idx = lane;
        coord.warp_idx = dv;
        coord.row_len = dk;
        coord.head_idx = h_global;

        if (h_global < 2u * hk) {
            if (dk == 0u) return;
            const bool is_k = (h_global >= hk);
            coord.k_idx = is_k ? 1u : 0u;
            float sq = 0.0f;
            for (qs_u32 d = lane; d < dk; d += 32u) {
                coord.col_idx = d;
                const float v = Binding::eval_in(b, p, coord);
                sq += v * v;
            }
            sq = qs_simd32_sum_precise(sq);
            const float irms = qs_rsqrt_precise(sq / (float)dk + p.qs__op_eps);
            const float scale = is_k ? (1.0f / qs_sqrt_precise_f32((float)dk)) : (1.0f / (float)dk);
            for (qs_u32 d = lane; d < dk; d += 32u) {
                coord.col_idx = d;
                const float v = Binding::eval_in(b, p, coord);
                (void)Binding::eval_store(v * irms * scale, b, p, coord);
            }
        } else {
            if (dv == 0u) return;
            coord.k_idx = 2u;
            for (qs_u32 d = lane; d < dv; d += 32u) {
                coord.col_idx = d;
                const float v = Binding::eval_in(b, p, coord);
                (void)Binding::eval_store(v, b, p, coord);
            }
        }
    }
};

// OpKind 8: 8-warp (256-thread) 3-pass HF PLE gate + RMSNorm (`q4_ple_hf_gate_norm`).
// Grid: (dim0 = hc, dim1 = s_len, 1), TG: (256, 1, 1), smem_bytes = 96 (sh_a[8], sh_b[8], sh_c[8]).
template <>
struct RowNormQuantDispatch<8u> {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 c = QS_BLOCK_IDX_X();
        const qs_u32 s = QS_BLOCK_IDX_Y();
        const qs_u32 dim0 = p.qs__op_dim0;
        const qs_u32 dim1 = p.qs__op_dim1;
        const qs_u32 dim2 = p.qs__op_dim2;
        if (c >= dim0 || s >= dim1 || dim2 == 0u) return;
        const qs_u32 tid = QS_HW_WARP_ID() * QS_HW_WARP_SIZE + QS_HW_LANE_ID();
        if (tid >= 256u) return;
        const qs_u32 sg32 = tid >> 5u;
        const qs_u32 lane32 = tid & 31u;

        QS_SHARED_PTR(float) sh_a = reinterpret_cast<QS_SHARED_PTR(float)>(smem);
        QS_SHARED_PTR(float) sh_b = sh_a + 8u;
        QS_SHARED_PTR(float) sh_c = sh_a + 16u;

        typename Binding::Coord coord;
        coord.row_idx = s;
        coord.batch_idx = dim0;
        coord.group_idx = dim1;
        coord.lane_idx = lane32;
        coord.warp_idx = sg32;
        coord.row_len = dim2;
        coord.head_idx = c;

        // Pass 1: RMS of key_raw (k_idx=0) and stream_in (k_idx=1).
        float ksq = 0.0f;
        float qsq = 0.0f;
        for (qs_u32 d = tid; d < dim2; d += 256u) {
            coord.col_idx = d;
            coord.k_idx = 0u;
            const float kv = Binding::eval_in(b, p, coord);
            coord.k_idx = 1u;
            const float qv = Binding::eval_in(b, p, coord);
            ksq += kv * kv;
            qsq += qv * qv;
        }
        const float kss = qs_simd32_sum_precise(ksq);
        const float qss = qs_simd32_sum_precise(qsq);
        if (lane32 == 0u) {
            sh_a[sg32] = kss;
            sh_b[sg32] = qss;
        }
        QS_BARRIER_TG();
        if (sg32 == 0u) {
            const float kt = qs_simd32_sum_precise((lane32 < 8u) ? sh_a[lane32] : 0.0f);
            const float qt = qs_simd32_sum_precise((lane32 < 8u) ? sh_b[lane32] : 0.0f);
            if (lane32 == 0u) {
                sh_a[0] = qs_rsqrt_precise(kt / (float)dim2 + p.qs__op_eps);
                sh_b[0] = qs_rsqrt_precise(qt / (float)dim2 + p.qs__op_eps);
            }
        }
        QS_BARRIER_TG();
        const float k_irms = sh_a[0];
        const float q_irms = sh_b[0];

        // Pass 2: dot(normed_key, normed_query) -> scalar gate.
        float dot_local = 0.0f;
        for (qs_u32 d = tid; d < dim2; d += 256u) {
            coord.col_idx = d;
            coord.k_idx = 0u;
            const float kv = Binding::eval_in(b, p, coord);
            coord.k_idx = 1u;
            const float qv = Binding::eval_in(b, p, coord);
            coord.k_idx = 2u;
            const float nk = Binding::eval_in(b, p, coord);
            coord.k_idx = 3u;
            const float nq = Binding::eval_in(b, p, coord);
            const float kn = kv * k_irms * nk;
            const float qn = qv * q_irms * nq;
            dot_local += kn * qn;
        }
        const float dss = qs_simd32_sum_precise(dot_local);
        if (lane32 == 0u) sh_c[sg32] = dss;
        QS_BARRIER_TG();
        if (sg32 == 0u) {
            const float dt = qs_simd32_sum_precise((lane32 < 8u) ? sh_c[lane32] : 0.0f);
            if (lane32 == 0u) {
                const float g_sc = dt / qs_sqrt_precise_f32((float)dim2);
                const float g_abs = qs_max_f32(qs_fabs(g_sc), 1e-6f);
                const float g_sgn = (g_sc > 0.0f) ? 1.0f : ((g_sc < 0.0f) ? -1.0f : 0.0f);
                sh_c[0] = qs_sigmoid_precise_f32(qs_sqrt_precise_f32(g_abs) * g_sgn);
            }
        }
        QS_BARRIER_TG();
        const float g_sig = sh_c[0];

        // Pass 3: compute gv (rounded via BF16 RNE), store gv_out, accumulate gv_sq.
        float gv_sq = 0.0f;
        for (qs_u32 d = tid; d < dim2; d += 256u) {
            coord.col_idx = d;
            coord.k_idx = 4u;
            const float vv = Binding::eval_in(b, p, coord);
            const float gvv = qs_bf16_to_f32(qs_f32_to_bf16_rne(g_sig * vv));
            coord.k_idx = 0u;
            (void)Binding::eval_store(gvv, b, p, coord);
            gv_sq += gvv * gvv;
        }
        const float gvss = qs_simd32_sum_precise(gv_sq);
        if (lane32 == 0u) sh_a[sg32] = gvss;
        QS_BARRIER_TG();
        if (sg32 == 0u) {
            const float gvt = qs_simd32_sum_precise((lane32 < 8u) ? sh_a[lane32] : 0.0f);
            if (lane32 == 0u) {
                sh_a[0] = qs_rsqrt_precise(gvt / (float)dim2 + p.qs__op_eps);
            }
        }
        QS_BARRIER_TG();
        const float gv_irms = sh_a[0];

        // Pass 4: compute gvn_out = bf16(gvv * gv_irms * norm_conv).
        for (qs_u32 d = tid; d < dim2; d += 256u) {
            coord.col_idx = d;
            coord.k_idx = 4u;
            const float vv = Binding::eval_in(b, p, coord);
            const float gvv = qs_bf16_to_f32(qs_f32_to_bf16_rne(g_sig * vv));
            coord.k_idx = 1u;
            (void)Binding::eval_store(gvv * gv_irms, b, p, coord);
        }
    }
};

struct RowNormQuantCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_MIN_ATTRS
    ) {
        typedef typename Binding::store_t StoreNode;
        RowNormQuantDispatch<StoreNode::kRowOp>::template run<Binding>(b, p, nullptr QS_METAL_MIN_PASS_ATTRS);
    }

    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        typedef typename Binding::store_t StoreNode;
        RowNormQuantDispatch<StoreNode::kRowOp>::template run<Binding>(b, p, smem QS_METAL_MIN_PASS_ATTRS);
    }
};

} // namespace qs_cores

namespace qs_hooks {

struct Wave2HeadBhsdLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = ((qs_u64)ctx.head_idx * (qs_u64)ctx.group_idx + (qs_u64)ctx.row_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        return qs_bf16_to_f32(ctx.qs__op_src_buf[off]);
    }
};

struct Wave2HeadRmsNormStoreBf16 {
    enum { kRowOp = 0u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = ((qs_u64)ctx.head_idx * (qs_u64)ctx.group_idx + (qs_u64)ctx.row_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        const qs_bf16 out = qs_f32_to_bf16_rne(v * qs_bf16_to_f32(ctx.qs__op_norm_w[ctx.col_idx]));
        ctx.qs__op_dst_buf[off] = out;
        return out;
    }
};

struct Wave2Row2DLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        return qs_bf16_to_f32(ctx.qs__op_x_in[off]);
    }
};

struct Wave2SplitmixRowSignHook {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float x, QS_CONST_REF(CtxT) ctx) {
        return x * qs_fwht::splitmix64_sign((qs_u64)ctx.col_idx);
    }
};

struct Wave2Row2DStoreBf16 {
    enum { kRowOp = 2u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_x_rot_out[off] = out;
        return out;
    }
};

template <typename CtxT>
static QS_DEVICE QS_FORCEINLINE qs_i8 qs_wave2_store_quant_i8(float scaled, QS_CONST_REF(CtxT) ctx) {
    // Matches `MOE-11` / `LIN-04` B256F TurboNAX policy (`NaN -> -127` bit-identical to prior `qs_fwht::quant_i8_elem`).
    const qs_i8 q8 = qs_round_rne_clamp_i8_turbonax(scaled);
    const qs_u64 off = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
    ctx.qs__op_x_q[off] = q8;
    return q8;
}

struct Wave2QuantActFg32StoreI8 {
    enum { kRowOp = 3u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float scaled, QS_CONST_REF(CtxT) ctx) {
        return qs_wave2_store_quant_i8(scaled, ctx);
    }
};

struct Wave2QuantActB256fStoreI8 {
    enum { kRowOp = 4u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float scaled, QS_CONST_REF(CtxT) ctx) {
        return qs_wave2_store_quant_i8(scaled, ctx);
    }
};

struct Wave2HcStreamLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = ((qs_u64)ctx.row_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.head_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        return qs_bf16_to_f32(ctx.qs__op_h_in[off]);
    }
};

struct Wave2HcGroupNormStoreBf16 {
    enum { kRowOp = 1u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 row_off = ((qs_u64)ctx.row_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.head_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        const qs_u64 nw_off = (qs_u64)ctx.head_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        const qs_bf16 out = qs_f32_to_bf16_rne(v * qs_bf16_to_f32(ctx.qs__op_norm_w[nw_off]));
        ctx.qs__op_n4_out[row_off] = out;
        return out;
    }
};

struct Wave2HcDynamicMixLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = ((qs_u64)ctx.row_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.head_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        return qs_sigmoid_precise_f32(qs_bf16_to_f32(ctx.qs__op_up_in[off])) * qs_bf16_to_f32(ctx.qs__op_n4_in[off]);
    }
};

struct Wave2RowFlatStoreBf16 {
    enum { kRowOp = 5u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_dst_buf[off] = out;
        return out;
    }
};

// ── Wave 2B Family 4 Row-Norm / Split / FWHT Hooks ──

struct Wave2AttnGateRotLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 a_off = ((qs_u64)ctx.head_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.row_idx) * 256ull + (qs_u64)ctx.k_idx;
        const qs_u64 g_off = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        return qs_bf16_to_f32(ctx.qs__op_attn_out[a_off]) * qs_sigmoid_precise_f32(qs_bf16_to_f32(ctx.qs__op_gate_in[g_off]));
    }
};

struct Wave2QsaSplitIdxQkLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 off = ((qs_u64)ctx.row_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.head_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        return qs_bf16_to_f32(ctx.qs__op_idx_qk[off]);
    }
};

struct Wave2QsaSplitIdxQkTeeStoreBf16 {
    enum { kRowOp = 0u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_u32 h_idx_cnt = ctx.batch_idx - 1u;
        if (ctx.head_idx < h_idx_cnt) {
            const qs_u64 dst_off = ((qs_u64)ctx.head_idx * (qs_u64)ctx.group_idx + (qs_u64)ctx.row_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
            const qs_bf16 out = qs_f32_to_bf16_rne(v * qs_bf16_to_f32(ctx.qs__op_q_norm[ctx.col_idx]));
            ctx.qs__op_q_idx_bhsd[dst_off] = out;
            return out;
        }
        const qs_u64 dst_off = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        const qs_bf16 out = qs_f32_to_bf16_rne(v * qs_bf16_to_f32(ctx.qs__op_k_norm[ctx.col_idx]));
        ctx.qs__op_k_idx_bhsd[dst_off] = out;
        return out;
    }
};

struct Wave2QsaSplitQGateLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 src_q = ((qs_u64)ctx.row_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.head_idx) * (qs_u64)(ctx.row_len << 1u);
        const qs_u64 off = src_q + ((ctx.k_idx == 0u) ? 0ull : (qs_u64)ctx.row_len) + (qs_u64)ctx.col_idx;
        return qs_bf16_to_f32(ctx.qs__op_q_proj[off]);
    }
};

struct Wave2QsaSplitQGateTeeStoreBf16 {
    enum { kRowOp = 6u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        if (ctx.k_idx == 0u) {
            const qs_u64 dst_q = ((qs_u64)ctx.head_idx * (qs_u64)ctx.group_idx + (qs_u64)ctx.row_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
            const qs_bf16 out = qs_f32_to_bf16_rne(v * qs_bf16_to_f32(ctx.qs__op_q_norm[ctx.col_idx]));
            ctx.qs__op_q_bhsd[dst_q] = out;
            return out;
        }
        const qs_u64 dst_g = ((qs_u64)ctx.row_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.head_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_gate_out[dst_g] = out;
        return out;
    }
};

struct Wave2GdnHfSplitLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 hk = ctx.batch_idx;
        const qs_u32 hv = ctx.group_idx;
        const qs_u32 dk = ctx.row_len;
        const qs_u32 dv = ctx.warp_idx;
        const qs_u64 key_dim = (qs_u64)hk * (qs_u64)dk;
        const qs_u64 conv_dim = 2ull * key_dim + (qs_u64)hv * (qs_u64)dv;
        const qs_u64 row_off = (qs_u64)ctx.row_idx * conv_dim;
        if (ctx.k_idx == 0u) {
            return qs_bf16_to_f32(ctx.qs__op_conv_out[row_off + (qs_u64)ctx.head_idx * (qs_u64)dk + (qs_u64)ctx.col_idx]);
        }
        if (ctx.k_idx == 1u) {
            return qs_bf16_to_f32(ctx.qs__op_conv_out[row_off + key_dim + (qs_u64)(ctx.head_idx - hk) * (qs_u64)dk + (qs_u64)ctx.col_idx]);
        }
        return qs_bf16_to_f32(ctx.qs__op_conv_out[row_off + 2ull * key_dim + (qs_u64)(ctx.head_idx - 2u * hk) * (qs_u64)dv + (qs_u64)ctx.col_idx]);
    }
};

struct Wave2GdnHfSplitTeeStoreBf16 {
    enum { kRowOp = 7u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_u32 hk = ctx.batch_idx;
        const qs_u32 hv = ctx.group_idx;
        const qs_u32 dk = ctx.row_len;
        const qs_u32 dv = ctx.warp_idx;
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        if (ctx.k_idx == 0u) {
            const qs_u64 dst_off = ((qs_u64)ctx.row_idx * (qs_u64)hk + (qs_u64)ctx.head_idx) * (qs_u64)dk + (qs_u64)ctx.col_idx;
            ctx.qs__op_q_out[dst_off] = out;
        } else if (ctx.k_idx == 1u) {
            const qs_u64 dst_off = ((qs_u64)ctx.row_idx * (qs_u64)hk + (qs_u64)(ctx.head_idx - hk)) * (qs_u64)dk + (qs_u64)ctx.col_idx;
            ctx.qs__op_k_out[dst_off] = out;
        } else {
            const qs_u64 dst_off = ((qs_u64)ctx.row_idx * (qs_u64)hv + (qs_u64)(ctx.head_idx - 2u * hk)) * (qs_u64)dv + (qs_u64)ctx.col_idx;
            ctx.qs__op_v_out[dst_off] = out;
        }
        return out;
    }
};

struct Wave2PleHfGateLoadF32 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u64 sc_off = ((qs_u64)ctx.row_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.head_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        const qs_u64 nw_off = (qs_u64)ctx.head_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        if (ctx.k_idx == 0u) return qs_bf16_to_f32(ctx.qs__op_key_raw[sc_off]);
        if (ctx.k_idx == 1u) return qs_bf16_to_f32(ctx.qs__op_stream_in[sc_off]);
        if (ctx.k_idx == 2u) return qs_bf16_to_f32(ctx.qs__op_norm_key[nw_off]);
        if (ctx.k_idx == 3u) return qs_bf16_to_f32(ctx.qs__op_norm_query[nw_off]);
        const qs_u64 v_off = (qs_u64)ctx.row_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        return qs_bf16_to_f32(ctx.qs__op_val_in[v_off]);
    }
};

struct Wave2PleHfGateTeeStoreBf16 {
    enum { kRowOp = 8u };
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_u64 sc_off = ((qs_u64)ctx.row_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.head_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        if (ctx.k_idx == 0u) {
            const qs_bf16 out = qs_f32_to_bf16_rne(v);
            ctx.qs__op_gv_out[sc_off] = out;
            return out;
        }
        const qs_u64 nw_off = (qs_u64)ctx.head_idx * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        const qs_bf16 out = qs_f32_to_bf16_rne(v * qs_bf16_to_f32(ctx.qs__op_norm_conv[nw_off]));
        ctx.qs__op_gvn_out[sc_off] = out;
        return out;
    }
};

} // namespace qs_hooks
