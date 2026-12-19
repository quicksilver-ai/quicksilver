// SPDX-License-Identifier: Apache-2.0
// Portable C++14 Class-B Fusion Extensions X1-X5 (Metal MSL, CUDA/NVPTX, AMD HIP, Host).
// - X1: Block256MapCore + Fwht256BlockEncoder + QuantI8Block256Store (H256 FWHT + int8 block quantize)
// - X2: RmsInvRowPrepass (full-row RMSNorm inverse scale prepass over arbitrary row_len)
// - X3: Bf16TeeStore (multi-output tee store) + Horizontal sibling dispatch (with MapCore::runPartitioned)
// - X4: IndexedGatherBf16 + IndexedScatterBf16 (index-list gather/scatter operands)
// - X5: GroupedReduceMapCore + GroupedWeightedCombineBf16 (grouped-output weighted reduction epilogue)
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_hooks {

// ── X1: 256-element FWHT block encoder & symmetric int8 block quantizer ──

struct Fwht256BlockEncoder {
    // Elementwise hook entry (used inside Block256MapCore after TG-wide 8-stage H256 butterfly).
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(float x, QS_CONST_REF(CtxT) ctx) {
        return x * ctx.qs__op_fwht_scale;
    }
};

struct QuantI8Block256Store {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_i8 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_u32 blk = ctx.col_idx >> 8u;
        const float scale = ctx.qs__op_block_scales[blk];
        const float inv_s = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        float qf = v * inv_s;
        if (qf > 127.0f) qf = 127.0f;
        if (qf < -127.0f) qf = -127.0f;
        const qs_i32 qi = (qf >= 0.0f) ? (qs_i32)(qf + 0.5f) : (qs_i32)(qf - 0.5f);
        const qs_i8 q8 = (qs_i8)qi;
        ctx.qs__op_out_i8[ctx.col_idx] = q8;
        return q8;
    }
};

// ── X2: Full-row reduction prepass (RMSNorm inv_rms over arbitrary row_len) ──

struct RmsInvRowPrepass {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(qs_bf16 x, QS_CONST_REF(CtxT) ctx) {
        const qs_u32 base = ctx.row_idx * ctx.row_len;
        float sum_sq = 0.0f;
        for (qs_u32 j = 0u; j < ctx.row_len; ++j) {
            const float xv = qs_bf16_to_f32(ctx.qs__op_row_x[base + j]);
            sum_sq += xv * xv;
        }
        const float mean_sq = sum_sq / (float)ctx.row_len;
        const float inv_rms = qs_rsqrt_precise(mean_sq + ctx.qs__op_rms_eps);
        return qs_bf16_to_f32(x) * inv_rms;
    }
};

// ── X3: Multi-output TeeStore (writes one computed value to two output buffers) ──

struct Bf16TeeStore {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_out_primary[ctx.col_idx] = out;
        ctx.qs__op_out_secondary[ctx.col_idx] = out;
        return out;
    }
};

// ── X4: Indexed gather loader & indexed scatter epilogue ──

struct IndexedGatherBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_i32 raw_idx = ctx.qs__op_gather_idx[ctx.col_idx];
        const qs_u32 src_idx = (raw_idx >= 0) ? (qs_u32)raw_idx : 0u;
        return qs_bf16_to_f32(ctx.qs__op_src_table[src_idx]);
    }
};

struct IndexedScatterBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_i32 raw_idx = ctx.qs__op_scatter_idx[ctx.col_idx];
        const qs_u32 dst_idx = (raw_idx >= 0) ? (qs_u32)raw_idx : 0u;
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        ctx.qs__op_dst_table[dst_idx] = out;
        return out;
    }
};

// ── X5: Grouped-output weighted reduction epilogue (MoE combine / 4-stream HC mean) ──

struct GroupedWeightedCombineBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        (void)v;
        const qs_u32 stride = ctx.qs__op_hidden_dim;
        const qs_u32 k = ctx.qs__op_num_groups;
        const qs_u32 row = ctx.row_idx;
        const qs_u32 col = ctx.col_idx;
        float acc = 0.0f;
        for (qs_u32 g = 0u; g < k; ++g) {
            const float w = ctx.qs__op_group_weights[row * k + g];
            const float x_g = qs_bf16_to_f32(ctx.qs__op_grouped_in[(row * k + g) * stride + col]);
            acc += w * x_g;
        }
        const qs_bf16 out = qs_f32_to_bf16_rne(acc);
        ctx.qs__op_out_combined[row * stride + col] = out;
        return out;
    }
};

} // namespace qs_hooks

namespace qs_cores {

// ── X1 Block256MapCore: Register-resident 1-warp (32 lanes x 8 elems) H256 FWHT + hook store ──
// Launch with threadgroup size 32 (1 warp per 256-element block); zero shared memory, zero barriers.
struct Block256MapCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
        const qs_u32 blk = QS_BLOCK_IDX_X();
        const qs_u32 lane = QS_THREAD_IDX_X();
        if (lane >= 32u) return;
        const qs_u32 blk_base = blk * 256u;
        if (blk_base >= p.qs__op_total_elems) return;

        typename Binding::Coord coord;
        coord.row_idx = blk;
        coord.batch_idx = 0u;
        coord.group_idx = blk;
        coord.lane_idx = QS_LANE_ID();
        coord.warp_idx = QS_WARP_ID();
        coord.row_len = 256u;
        coord.head_idx = 0u;

        // 1. Load 8 contiguous elements per lane into registers (`i = blk_base + lane*8 + r`).
        float v[8];
        for (qs_u32 r = 0u; r < 8u; ++r) {
            const qs_u32 idx = blk_base + lane * 8u + r;
            coord.col_idx = idx;
            coord.k_idx = lane * 8u + r;
            v[r] = (idx < p.qs__op_total_elems) ? Binding::eval_in(b, p, coord) : 0.0f;
        }

        // 2. Stages 0..2 (strides 1, 2, 4): intra-lane register butterflies.
        for (qs_u32 i = 0u; i < 8u; i += 2u) {
            const float a = v[i], c = v[i + 1u];
            v[i] = a + c; v[i + 1u] = a - c;
        }
        for (qs_u32 i = 0u; i < 8u; i += 4u) {
            const float a0 = v[i], c0 = v[i + 2u];
            const float a1 = v[i + 1u], c1 = v[i + 3u];
            v[i] = a0 + c0; v[i + 2u] = a0 - c0;
            v[i + 1u] = a1 + c1; v[i + 3u] = a1 - c1;
        }
        for (qs_u32 i = 0u; i < 4u; ++i) {
            const float a = v[i], c = v[i + 4u];
            v[i] = a + c; v[i + 4u] = a - c;
        }

        // 3. Stages 3..7 (strides 8, 16, 32, 64, 128): 32-lane warp shuffle butterflies.
        for (qs_u32 mask = 1u; mask < 32u; mask <<= 1u) {
            const bool hi = ((lane & mask) != 0u);
            for (qs_u32 r = 0u; r < 8u; ++r) {
                const float cur = v[r];
                const float partner = QS_SHFL_XOR_F32(cur, mask);
                v[r] = hi ? (partner - cur) : (cur + partner);
            }
        }

        // 4. Evaluate store epilogue (e.g. FWHT 1/16 scale + block-256 symmetric int8 quantize).
        for (qs_u32 r = 0u; r < 8u; ++r) {
            const qs_u32 idx = blk_base + lane * 8u + r;
            if (idx < p.qs__op_total_elems) {
                coord.col_idx = idx;
                coord.k_idx = lane * 8u + r;
                (void)Binding::eval_store(v[r], b, p, coord);
            }
        }
    }
};

// ── X5 GroupedReduceMapCore: 2D (row, col) dispatch for grouped-output combine epilogues ──
struct GroupedReduceMapCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p
        QS_METAL_ATTRS
    ) {
        const qs_u32 idx = QS_BLOCK_IDX_X() * QS_BLOCK_DIM_X() + QS_THREAD_IDX_X();
        if (idx >= p.qs__op_total_elems) return;
        const qs_u32 stride = p.qs__op_hidden_dim;
        typename Binding::Coord coord;
        coord.row_idx = idx / stride;
        coord.col_idx = idx % stride;
        coord.k_idx = 0u;
        coord.batch_idx = 0u;
        coord.group_idx = 0u;
        coord.lane_idx = QS_LANE_ID();
        coord.warp_idx = QS_WARP_ID();
        coord.row_len = stride;
        coord.head_idx = 0u;
        const float v = Binding::eval_in(b, p, coord);
        (void)Binding::eval_store(v, b, p, coord);
    }
};

} // namespace qs_cores
