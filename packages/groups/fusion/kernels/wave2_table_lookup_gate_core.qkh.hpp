// SPDX-License-Identifier: Apache-2.0
// Portable C++14 Wave 2B Table Gather & Quantized Lookup-Gate KGDAG Core (`TableLookupGateCore`)
// plus swappable 4-bit HINT4XL (`L4G16M8-B256F`) LUT loader hook (Metal MSL, CUDA/NVPTX, AMD HIP, Host).
// Covers `ds41_engram_hint4xl_lookup_gate` with zero format-specific logic in the core: swapping `.in`
// selects HINT4XL (148-byte records + constant 4KB LUT) vs any future BF16/INT8/HINT4M table format.
// Assembled after `qs_kernel.h` and the generated ABI header via `assemblePortableUnits`.

namespace qs_cores {

/// 8-warp (256-thread) per-(stream `j`, token `l`) RMS-normalized signed-sqrt-abs sigmoid gate
/// + multi-slot swappable table lookup mean + gated residual fusion.
/// Grid: `(hc, l_rows, 1)`, TG: `(256, 1, 1)`, smem_bytes = 96 (`part0[8]`, `part1[8]`, `shared_gate`).
struct TableLookupGateCore {
    template <typename Binding, typename Bindings, typename Params>
    static QS_DEVICE QS_FORCEINLINE void run(
        QS_CONST_REF(Bindings) b,
        QS_PARAM_REF(Params) p,
        QS_SHARED_PTR(qs_u8) smem
        QS_METAL_MIN_ATTRS
    ) {
        const qs_u32 j = QS_BLOCK_IDX_X();
        const qs_u32 l = QS_BLOCK_IDX_Y();
        const qs_u32 l_rows = p.qs__op_l_rows;
        const qs_u32 hc = p.qs__op_hc;
        const qs_u32 d_dim = p.qs__op_d_dim;
        const qs_u32 n_slots = p.qs__op_n_slots;
        const qs_u32 table_rows = p.qs__op_table_rows;
        const qs_u32 width = p.qs__op_width;
        if (l >= l_rows || j >= hc || d_dim == 0u || n_slots == 0u || table_rows == 0u || width == 0u) return;

        const qs_u32 tid = QS_HW_WARP_ID() * QS_HW_WARP_SIZE + QS_HW_LANE_ID();
        if (tid >= 256u) return;
        const qs_u32 sg32 = tid >> 5u;
        const qs_u32 lane32 = tid & 31u;

        QS_SHARED_PTR(float) part0 = reinterpret_cast<QS_SHARED_PTR(float)>(smem);
        QS_SHARED_PTR(float) part1 = part0 + 8u;
        QS_SHARED_PTR(float) shared_gate_ptr = part0 + 16u;

        const qs_u64 x_off = ((qs_u64)l * (qs_u64)hc + (qs_u64)j) * (qs_u64)d_dim;
        const qs_u64 qk_off = (qs_u64)j * (qs_u64)d_dim;

        float sh = 0.0f;
        float sd = 0.0f;
        for (qs_u32 d = tid; d < d_dim; d += 256u) {
            const float hv = qs_bf16_to_f32(b.qs__op_x_in[x_off + (qs_u64)d]);
            const float wv = b.qs__op_qk_w[qk_off + (qs_u64)d];
            sh = qs_fma(hv, hv, sh);
            sd = qs_fma(hv * wv, hv, sd);
        }
        sh = qs_simd32_sum_precise(sh);
        sd = qs_simd32_sum_precise(sd);
        if (lane32 == 0u) {
            part0[sg32] = sh;
            part1[sg32] = sd;
        }
        QS_BARRIER_TG();

        if (tid == 0u) {
            float th = 0.0f;
            float td = 0.0f;
            for (qs_u32 i = 0u; i < 8u; ++i) {
                th += part0[i];
                td += part1[i];
            }
            const float inv_d = 1.0f / (float)d_dim;
            const float r = qs_rsqrt_precise(th * inv_d + p.qs__op_eps);
            const float dot = (td * (r * r)) * qs_rsqrt_precise((float)d_dim);
            const float ad = qs_fabs(dot);
            const float mg = qs_sqrt_precise_f32((qs_isnan_f32(ad) || ad > 1e-6f) ? ad : 1e-6f);
            const float signed_g = (dot < 0.0f) ? -mg : mg;
            const float y = 1.0f / (1.0f + qs_exp_precise_f32(qs_fabs(signed_g)));
            shared_gate_ptr[0] = (signed_g < 0.0f) ? y : (1.0f - y);
        }
        QS_BARRIER_TG();

        const float g = shared_gate_ptr[0];
        const float inv_slots = 1.0f / (float)n_slots;
        const qs_u64 id_base = (qs_u64)l * (qs_u64)n_slots;

        typename Binding::Coord coord;
        coord.row_idx = l;
        coord.col_idx = 0u;
        coord.k_idx = 0u;
        coord.batch_idx = hc;
        coord.group_idx = width;
        coord.lane_idx = lane32;
        coord.warp_idx = sg32;
        coord.row_len = d_dim;
        coord.head_idx = j;

        for (qs_u32 d = tid; d < d_dim; d += 256u) {
            const qs_u32 col = d % width;
            float v_sum = 0.0f;
            for (qs_u32 s = 0u; s < n_slots; ++s) {
                const qs_u32 rid = qs_min_u32(b.qs__op_row_ids[id_base + (qs_u64)s], table_rows - 1u);
                coord.k_idx = rid;
                coord.col_idx = col;
                v_sum += Binding::eval_in(b, p, coord);
            }
            const float v_mean = v_sum * inv_slots;
            const float x_val = qs_bf16_to_f32(b.qs__op_x_in[x_off + (qs_u64)d]);
            coord.col_idx = d;
            (void)Binding::eval_store(qs_fma(g, v_mean, x_val), b, p, coord);
        }
    }
};

} // namespace qs_cores

namespace qs_hooks {

/// 148-byte `L4G16M8-B256F` HINT4XL Engram table loader:
///   bytes   0..127: 4-bit nibble codes (even `col` in low nibble)
///   bytes 128..143: 16 group selectors (`u8`, one per 16-element group)
///   bytes 144..147: row scale (`f32` little-endian)
/// Returns `float(bf16_rne(scale * float(lut[(sel << 4) | code])))`.
struct Wave2Hint4xlRecordLoader {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE float apply(QS_CONST_REF(CtxT) ctx) {
        const qs_u32 col = ctx.col_idx;
        const qs_u32 grp = col >> 4u;
        const qs_u32 byte_idx = col >> 1u;
        const qs_u32 shift = (col & 1u) << 2u;
        QS_GLOBAL_CONST_PTR(qs_u8) rec = ctx.qs__op_records + (qs_u64)ctx.k_idx * (qs_u64)QS_BLOCK_BYTES_HINT4XL_REC;
        const qs_u32 sel = (qs_u32)rec[128u + grp];
        const qs_u32 code = ((qs_u32)rec[byte_idx] >> shift) & 0xFu;
        const float sc = qs_read_f32_le(rec + 144u);
        const float lv = (float)ctx.qs__op_lut[(sel << 4u) | code];
        return qs_bf16_to_f32(qs_f32_to_bf16_rne(sc * lv));
    }
};

struct Wave2TableLookupGateStoreBf16 {
    template <typename CtxT>
    static QS_DEVICE QS_FORCEINLINE qs_bf16 apply(float v, QS_CONST_REF(CtxT) ctx) {
        const qs_bf16 out = qs_f32_to_bf16_rne(v);
        const qs_u64 x_off = ((qs_u64)ctx.row_idx * (qs_u64)ctx.batch_idx + (qs_u64)ctx.head_idx) * (qs_u64)ctx.row_len + (qs_u64)ctx.col_idx;
        ctx.qs__op_out_buf[x_off] = out;
        return out;
    }
};

} // namespace qs_hooks
