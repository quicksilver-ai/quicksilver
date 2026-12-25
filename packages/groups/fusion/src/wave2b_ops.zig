// SPDX-License-Identifier: Apache-2.0
//! Wave 2B Typed Runtime Dispatcher + CPU Reference Oracles for Composable KGDAG Model Ops.
//!
//! Covers all 23 Wave 2B KGDAG graphs (bringing Wave 2A + 2B to 50 graphs covering 52/52 = 100%
//! of legacy `gpu_ops.zig` helpers across Qwen4 and DeepSeek-V4.1 plus deterministic zero-atomic
//! `MoeWeightedGatherReduce`) with ZERO standalone kernels:
//! - Family 4 (11 graphs): Split / Norm / RoPE / MLA-Pack (`StridedLayoutCore`, `RowNormQuantCore`, `RopeSplitCore`)
//! - Family 5 (5 graphs): MoE Router / CSR Pack / Weighted Scatter / Grouped-Linear / Weighted Gather-Reduce (`MoeRouterScatterCore`)
//! - Family 6 (6 graphs): Causal Conv1D / Block-Pool / 2x Compress / Masked SDPA / Chunked MLA (`SeqPoolConvAttnCore`)
//! - Family 7 (1 graph): Table Gather & Quantized Lookup-Gate (`TableLookupGateCore` + HINT4XL loader)
//! - Zero default field values on all public structs.

const std = @import("std");
const qs = @import("quicksilver");
const graphs = @import("graphs.zig");
const params = @import("params.zig");
const tree = @import("tree.zig");
const wave2_ops = @import("wave2_ops.zig");

const w2b = graphs.wave2b;
const base_ref = wave2_ops.cpu_ref;

const checkedMulU32 = wave2_ops.checkedMulU32;
const checkedMul3U32 = wave2_ops.checkedMul3U32;
const checkedAddU32 = wave2_ops.checkedAddU32;
const checkedMulU64 = wave2_ops.checkedMulU64;
const checkedMul3U64 = wave2_ops.checkedMul3U64;
const checkedAddU64 = wave2_ops.checkedAddU64;
const checkTensor = wave2_ops.checkTensor;

pub const MOE_MAX_EXPERTS: u32 = 512;
pub const MOE_MAX_TOP_K: u32 = 16;
pub const MOE_MAX_GROUPS: u32 = 64;
pub const CONV1D_MIN_K: u32 = 2;
pub const CONV1D_MAX_K: u32 = 8;
pub const SDPA_MAX_HEAD_DIM: u32 = 256;
pub const MLA_MAX_KVR: u32 = 512;
pub const MLA_MAX_DR: u32 = 128;
pub const HINT4XL_MAX_WIDTH: u32 = 256;
pub const HINT4XL_RECORD_BYTES: u64 = 148;
pub const HINT4XL_LUT_ELEMS: u64 = 4096;

fn ceilDivPos(a: u32, b: u32) u32 {
    return ((a - 1) / b) + 1;
}

/// Fail-closed pre-dispatch validators for all 23 Wave 2B KGDAG model-op dispatchers.
pub const validate = struct {
    pub fn ds41SplitKv(
        kv_a: qs.Tensor,
        c_kv_raw: qs.Tensor,
        k_pe_raw: qs.Tensor,
        m_rows: u32,
        kvr: u32,
        dr: u32,
        in_stride: u32,
    ) qs.Error!struct { total: u32, dk: u32, pe_off: u32 } {
        if (m_rows == 0 or kvr == 0 or dr == 0 or in_stride < kvr) return qs.Error.InvalidShape;
        const dk = try checkedAddU32(kvr, dr);
        const pe_off: u32 = if (in_stride >= dk) kvr else blk: {
            if (kvr < dr) return qs.Error.InvalidShape;
            break :blk kvr - dr;
        };
        const total = try checkedMulU32(m_rows, dk);
        const in_elems = try checkedMulU64(m_rows, in_stride);
        const kv_elems = try checkedMulU64(m_rows, kvr);
        const pe_elems = try checkedMulU64(m_rows, dr);
        try checkTensor(kv_a, .bfloat16, in_elems);
        try checkTensor(c_kv_raw, .bfloat16, kv_elems);
        try checkTensor(k_pe_raw, .bfloat16, pe_elems);
        return .{ .total = total, .dk = dk, .pe_off = pe_off };
    }

    pub fn ds41PackQMla(
        q_absorb: qs.Tensor,
        q_pe: qs.Tensor,
        q_mla: qs.Tensor,
        h_cnt: u32,
        l_b: u32,
        src_row_off: u32,
        kvr: u32,
        dr: u32,
    ) qs.Error!struct { total: u32, dk: u32 } {
        if (h_cnt == 0 or l_b == 0 or kvr == 0 or dr == 0) return qs.Error.InvalidShape;
        const dk = try checkedAddU32(kvr, dr);
        const total = try checkedMul3U32(h_cnt, l_b, dk);
        const end_row = try checkedAddU32(src_row_off, l_b);
        const qa_elems = try checkedMul3U64(end_row, h_cnt, kvr);
        const qp_elems = try checkedMul3U64(end_row, h_cnt, dr);
        try checkTensor(q_absorb, .bfloat16, qa_elems);
        try checkTensor(q_pe, .bfloat16, qp_elems);
        try checkTensor(q_mla, .bfloat16, total);
        return .{ .total = total, .dk = dk };
    }

    pub fn ds41PackKvMla(
        src_kv: qs.Tensor,
        src_pe: qs.Tensor,
        k_mla: qs.Tensor,
        v_mla: qs.Tensor,
        kv_len: u32,
        kvr: u32,
        dr: u32,
    ) qs.Error!struct { total: u32, dk: u32 } {
        if (kv_len == 0 or kvr == 0 or dr == 0) return qs.Error.InvalidShape;
        const dk = try checkedAddU32(kvr, dr);
        const total = try checkedMulU32(kv_len, dk);
        const kv_elems = try checkedMulU64(kv_len, kvr);
        const pe_elems = try checkedMulU64(kv_len, dr);
        try checkTensor(src_kv, .bfloat16, kv_elems);
        try checkTensor(src_pe, .bfloat16, pe_elems);
        try checkTensor(k_mla, .bfloat16, total);
        try checkTensor(v_mla, .bfloat16, total);
        return .{ .total = total, .dk = dk };
    }

    pub fn ds41UnpackOMla(
        o_mla: qs.Tensor,
        o_lat: qs.Tensor,
        h_cnt: u32,
        l_b: u32,
        dst_row_off: u32,
        kvr: u32,
        dk_mla: u32,
    ) qs.Error!u32 {
        if (h_cnt == 0 or l_b == 0 or kvr == 0 or dk_mla < kvr) return qs.Error.InvalidShape;
        const total = try checkedMul3U32(h_cnt, l_b, kvr);
        const end_row = try checkedAddU32(dst_row_off, l_b);
        const in_elems = try checkedMul3U64(h_cnt, l_b, dk_mla);
        const out_elems = try checkedMul3U64(end_row, h_cnt, kvr);
        try checkTensor(o_mla, .bfloat16, in_elems);
        try checkTensor(o_lat, .bfloat16, out_elems);
        return total;
    }

    pub fn attnGateMulH256RotBf16(
        attn_out: qs.Tensor,
        gate_in: qs.Tensor,
        x_rot_out: qs.Tensor,
        h_cnt: u32,
        m_rows: u32,
    ) qs.Error!u32 {
        if (h_cnt == 0 or m_rows == 0) return qs.Error.InvalidShape;
        const k_dim = try checkedMulU32(h_cnt, 256);
        const total = try checkedMulU64(m_rows, k_dim);
        try checkTensor(attn_out, .bfloat16, total);
        try checkTensor(gate_in, .bfloat16, total);
        try checkTensor(x_rot_out, .bfloat16, total);
        return k_dim;
    }

    pub fn qsaSplitIdxQk(
        idx_qk: qs.Tensor,
        q_norm: qs.Tensor,
        k_norm: qs.Tensor,
        q_idx_bhsd: qs.Tensor,
        k_idx_bhsd: qs.Tensor,
        s_len: u32,
        h_idx: u32,
        d_idx: u32,
        eps: f32,
    ) qs.Error!u32 {
        if (s_len == 0 or h_idx == 0 or d_idx == 0 or !std.math.isFinite(eps) or eps < 0.0) {
            return qs.Error.InvalidShape;
        }
        const tot_h = try checkedAddU32(h_idx, 1);
        const in_elems = try checkedMul3U64(s_len, tot_h, d_idx);
        const q_elems = try checkedMul3U64(h_idx, s_len, d_idx);
        const k_elems = try checkedMulU64(s_len, d_idx);
        try checkTensor(idx_qk, .bfloat16, in_elems);
        try checkTensor(q_norm, .bfloat16, d_idx);
        try checkTensor(k_norm, .bfloat16, d_idx);
        try checkTensor(q_idx_bhsd, .bfloat16, q_elems);
        try checkTensor(k_idx_bhsd, .bfloat16, k_elems);
        return tot_h;
    }

    pub fn qsaSplitQGateNorm(
        q_proj: qs.Tensor,
        q_norm: qs.Tensor,
        q_bhsd: qs.Tensor,
        gate_out: qs.Tensor,
        s_len: u32,
        hq: u32,
        d_head: u32,
        eps: f32,
    ) qs.Error!void {
        if (s_len == 0 or hq == 0 or d_head == 0 or !std.math.isFinite(eps) or eps < 0.0) {
            return qs.Error.InvalidShape;
        }
        const two_d = try checkedMulU32(d_head, 2);
        const proj_elems = try checkedMul3U64(s_len, hq, two_d);
        const out_elems = try checkedMul3U64(s_len, hq, d_head);
        try checkTensor(q_proj, .bfloat16, proj_elems);
        try checkTensor(q_norm, .bfloat16, d_head);
        try checkTensor(q_bhsd, .bfloat16, out_elems);
        try checkTensor(gate_out, .bfloat16, out_elems);
    }

    pub fn gdnHfSplitQkNormV(
        conv_out: qs.Tensor,
        q_out: qs.Tensor,
        k_out: qs.Tensor,
        v_out: qs.Tensor,
        s_len: u32,
        hk: u32,
        hv: u32,
        dk: u32,
        dv: u32,
        eps: f32,
    ) qs.Error!u32 {
        if (s_len == 0 or hk == 0 or hv == 0 or dk == 0 or dv == 0 or !std.math.isFinite(eps) or eps < 0.0) {
            return qs.Error.InvalidShape;
        }
        const two_hk = try checkedMulU32(hk, 2);
        const tot_heads = try checkedAddU32(two_hk, hv);
        const key_dim = try checkedMulU64(hk, dk);
        const val_dim = try checkedMulU64(hv, dv);
        const conv_dim = try checkedAddU64(try checkedMulU64(2, key_dim), val_dim);
        const conv_elems = try checkedMulU64(s_len, conv_dim);
        const qk_elems = try checkedMulU64(s_len, key_dim);
        const v_elems = try checkedMulU64(s_len, val_dim);
        try checkTensor(conv_out, .bfloat16, conv_elems);
        try checkTensor(q_out, .bfloat16, qk_elems);
        try checkTensor(k_out, .bfloat16, qk_elems);
        try checkTensor(v_out, .bfloat16, v_elems);
        return tot_heads;
    }

    pub fn pleHfGateNorm(
        key_raw: qs.Tensor,
        val_in: qs.Tensor,
        stream_in: qs.Tensor,
        norm_key: qs.Tensor,
        norm_query: qs.Tensor,
        norm_conv: qs.Tensor,
        gv_out: qs.Tensor,
        gvn_out: qs.Tensor,
        s_len: u32,
        hc: u32,
        hidden: u32,
        eps: f32,
    ) qs.Error!void {
        if (s_len == 0 or hc == 0 or hidden == 0 or !std.math.isFinite(eps) or eps < 0.0) {
            return qs.Error.InvalidShape;
        }
        const full = try checkedMul3U64(s_len, hc, hidden);
        const val_elems = try checkedMulU64(s_len, hidden);
        const nw_elems = try checkedMulU64(hc, hidden);
        try checkTensor(key_raw, .bfloat16, full);
        try checkTensor(val_in, .bfloat16, val_elems);
        try checkTensor(stream_in, .bfloat16, full);
        try checkTensor(norm_key, .bfloat16, nw_elems);
        try checkTensor(norm_query, .bfloat16, nw_elems);
        try checkTensor(norm_conv, .bfloat16, nw_elems);
        try checkTensor(gv_out, .bfloat16, full);
        try checkTensor(gvn_out, .bfloat16, full);
    }

    pub fn ds41SplitQYarnRope(
        q_b: qs.Tensor,
        pos_ids: qs.Tensor,
        inv_freq: qs.Tensor,
        q_nope: qs.Tensor,
        q_pe: qs.Tensor,
        m_rows: u32,
        h_cnt: u32,
        dn: u32,
        dr: u32,
        dst_stride: u32,
    ) qs.Error!u32 {
        if (m_rows == 0 or h_cnt == 0 or dn == 0 or dr == 0 or (dr & 1) != 0 or dst_stride < dn) {
            return qs.Error.InvalidShape;
        }
        const qhd = try checkedAddU32(dn, dr);
        const half_dr = dr / 2;
        const mh = try checkedMulU64(m_rows, h_cnt);
        const qb_elems = try checkedMulU64(mh, qhd);
        const nope_elems = try checkedMulU64(mh, dst_stride);
        const pe_elems = try checkedMulU64(mh, dr);
        try checkTensor(q_b, .bfloat16, qb_elems);
        try checkTensor(pos_ids, .uint32, m_rows);
        try checkTensor(inv_freq, .float32, half_dr);
        try checkTensor(q_nope, .bfloat16, nope_elems);
        try checkTensor(q_pe, .bfloat16, pe_elems);
        return @max(dst_stride, half_dr);
    }

    pub fn ds41YarnRope1h(
        src: qs.Tensor,
        pos_ids: qs.Tensor,
        inv_freq: qs.Tensor,
        dst: qs.Tensor,
        m_rows: u32,
        dr: u32,
    ) qs.Error!u32 {
        if (m_rows == 0 or dr == 0 or (dr & 1) != 0) return qs.Error.InvalidShape;
        const half_dr = dr / 2;
        const elems = try checkedMulU64(m_rows, dr);
        try checkTensor(src, .bfloat16, elems);
        try checkTensor(pos_ids, .uint32, m_rows);
        try checkTensor(inv_freq, .float32, half_dr);
        try checkTensor(dst, .bfloat16, elems);
        return half_dr;
    }

    pub fn q4MoeTopkCsrPack(
        probs: qs.Tensor,
        expert_offsets: qs.Tensor,
        token_indices: qs.Tensor,
        down_token_indices: qs.Tensor,
        scatter_indices: qs.Tensor,
        route_weights: qs.Tensor,
        tok_sorted_slots: qs.Tensor,
        tok_route_weights: qs.Tensor,
        m_rows: u32,
        num_experts: u32,
        top_k: u32,
    ) qs.Error!void {
        if (m_rows == 0 or num_experts == 0 or num_experts > MOE_MAX_EXPERTS or top_k == 0 or top_k > MOE_MAX_TOP_K or top_k > num_experts) {
            return qs.Error.InvalidShape;
        }
        const total_assign = try checkedMulU32(m_rows, top_k);
        const probs_elems = try checkedMulU64(m_rows, num_experts);
        const eo_elems: u64 = @as(u64, num_experts) + 1;
        try checkTensor(probs, .bfloat16, probs_elems);
        try checkTensor(expert_offsets, .uint32, eo_elems);
        try checkTensor(token_indices, .uint32, total_assign);
        try checkTensor(down_token_indices, .uint32, total_assign);
        try checkTensor(scatter_indices, .uint32, total_assign);
        try checkTensor(route_weights, .float32, total_assign);
        try checkTensor(tok_sorted_slots, .uint32, total_assign);
        try checkTensor(tok_route_weights, .float32, total_assign);
    }

    pub fn ds41MoeRouterCsr(
        router_bf16: qs.Tensor,
        router_bias: qs.Tensor,
        expert_offsets: qs.Tensor,
        token_indices: qs.Tensor,
        id_indices: qs.Tensor,
        scatter_indices: qs.Tensor,
        route_weights: qs.Tensor,
        tok_sorted_slots: qs.Tensor,
        tok_route_weights: qs.Tensor,
        m_rows: u32,
        num_experts: u32,
        top_k: u32,
        n_group: u32,
        topk_group: u32,
        scoring_func: u32,
        has_bias: bool,
        routed_scaling_factor: f32,
    ) qs.Error!void {
        if (m_rows == 0 or num_experts == 0 or num_experts > MOE_MAX_EXPERTS or top_k == 0 or top_k > MOE_MAX_TOP_K or top_k > num_experts) {
            return qs.Error.InvalidShape;
        }
        if (scoring_func > 2 or !std.math.isFinite(routed_scaling_factor)) {
            return qs.Error.InvalidShape;
        }
        if (n_group > 0) {
            if (n_group > MOE_MAX_GROUPS or (num_experts % n_group) != 0 or topk_group == 0 or topk_group > n_group) {
                return qs.Error.InvalidShape;
            }
        }
        const total_assign = try checkedMulU32(m_rows, top_k);
        const router_elems = try checkedMulU64(m_rows, num_experts);
        const eo_elems: u64 = @as(u64, num_experts) + 1;
        try checkTensor(router_bf16, .bfloat16, router_elems);
        try checkTensor(router_bias, .float32, if (has_bias) num_experts else 0);
        try checkTensor(expert_offsets, .uint32, eo_elems);
        try checkTensor(token_indices, .uint32, total_assign);
        try checkTensor(id_indices, .uint32, total_assign);
        try checkTensor(scatter_indices, .uint32, total_assign);
        try checkTensor(route_weights, .float32, total_assign);
        try checkTensor(tok_sorted_slots, .uint32, total_assign);
        try checkTensor(tok_route_weights, .float32, total_assign);
    }

    pub fn ds41WeightedScatterAdd(
        down_grp: qs.Tensor,
        scatter_indices: qs.Tensor,
        route_weights: qs.Tensor,
        out_f32: qs.Tensor,
        m_rows: u32,
        d_dim: u32,
        total_assign: u32,
    ) qs.Error!void {
        if (m_rows == 0 or d_dim == 0 or total_assign == 0) return qs.Error.InvalidShape;
        const down_elems = try checkedMulU64(total_assign, d_dim);
        const out_elems = try checkedMulU64(m_rows, d_dim);
        try checkTensor(down_grp, .bfloat16, down_elems);
        try checkTensor(scatter_indices, .uint32, total_assign);
        try checkTensor(route_weights, .float32, total_assign);
        try checkTensor(out_f32, .float32, out_elems);
    }

    pub fn ds41GroupedWoa(
        o_heads: qs.Tensor,
        wo_a: qs.Tensor,
        o_lora: qs.Tensor,
        m_rows: u32,
        og: u32,
        ol: u32,
        group_in: u32,
    ) qs.Error!void {
        if (m_rows == 0 or og == 0 or ol == 0 or group_in == 0) return qs.Error.InvalidShape;
        const oh_elems = try checkedMul3U64(m_rows, og, group_in);
        const w_elems = try checkedMul3U64(og, ol, group_in);
        const out_elems = try checkedMul3U64(m_rows, og, ol);
        try checkTensor(o_heads, .bfloat16, oh_elems);
        try checkTensor(wo_a, .bfloat16, w_elems);
        try checkTensor(o_lora, .bfloat16, out_elems);
    }

    pub fn moeWeightedGatherReduce(
        moe_down_out: qs.Tensor,
        tok_sorted_slots: qs.Tensor,
        tok_route_weights: qs.Tensor,
        out_bf16: qs.Tensor,
        m_rows: u32,
        d_dim: u32,
        top_k: u32,
        total_assign: u32,
    ) qs.Error!void {
        if (m_rows == 0 or d_dim == 0 or top_k == 0 or total_assign == 0) return qs.Error.InvalidShape;
        const tok_assign = try checkedMulU32(m_rows, top_k);
        const down_elems = try checkedMulU64(total_assign, d_dim);
        const out_elems = try checkedMulU64(m_rows, d_dim);
        try checkTensor(moe_down_out, .bfloat16, down_elems);
        try checkTensor(tok_sorted_slots, .uint32, tok_assign);
        try checkTensor(tok_route_weights, .float32, tok_assign);
        try checkTensor(out_bf16, .bfloat16, out_elems);
    }

    pub fn gdnCausalConv1dSilu(
        qkv_in: qs.Tensor,
        prev_state: qs.Tensor,
        conv_w: qs.Tensor,
        conv_out: qs.Tensor,
        next_state: qs.Tensor,
        s_len: u32,
        conv_dim: u32,
        k_conv: u32,
        has_prev: bool,
    ) qs.Error!u32 {
        if (s_len == 0 or conv_dim == 0 or k_conv < CONV1D_MIN_K or k_conv > CONV1D_MAX_K) {
            return qs.Error.InvalidShape;
        }
        const state_len = k_conv - 1;
        _ = try checkedAddU32(s_len, state_len);
        const qkv_elems = try checkedMulU64(s_len, conv_dim);
        const state_elems = try checkedMulU64(state_len, conv_dim);
        const w_elems = try checkedMulU64(conv_dim, k_conv);
        try checkTensor(qkv_in, .bfloat16, qkv_elems);
        try checkTensor(prev_state, .bfloat16, if (has_prev) state_elems else 0);
        try checkTensor(conv_w, .bfloat16, w_elems);
        try checkTensor(conv_out, .bfloat16, qkv_elems);
        try checkTensor(next_state, .bfloat16, state_elems);
        return state_len;
    }

    pub fn qsaMeanPool(
        raw_k: qs.Tensor,
        pool_k: qs.Tensor,
        kv_len: u32,
        blk_size: u32,
        d_idx: u32,
        b_start: u32,
        nb: u32,
    ) qs.Error!u32 {
        if (kv_len == 0 or blk_size == 0 or d_idx == 0 or nb <= b_start) return qs.Error.InvalidShape;
        const last_t0 = try checkedMulU32(nb - 1, blk_size);
        if (last_t0 >= kv_len) return qs.Error.InvalidShape;
        _ = try checkedAddU32(last_t0, blk_size);
        const total = try checkedMulU32(nb - b_start, d_idx);
        const raw_elems = try checkedMulU64(kv_len, d_idx);
        const pool_elems = try checkedMulU64(nb, d_idx);
        try checkTensor(raw_k, .bfloat16, raw_elems);
        try checkTensor(pool_k, .bfloat16, pool_elems);
        return total;
    }

    pub fn ds41Compress2xMean(
        raw_in: qs.Tensor,
        comp_out: qs.Tensor,
        g_start: u32,
        g_end: u32,
        dim: u32,
    ) qs.Error!u32 {
        if (g_end <= g_start or dim == 0) return qs.Error.InvalidShape;
        const total = try checkedMulU32(g_end - g_start, dim);
        const raw_rows = try checkedMulU32(g_end, 2);
        const raw_elems = try checkedMulU64(raw_rows, dim);
        const comp_elems = try checkedMulU64(g_end, dim);
        try checkTensor(raw_in, .bfloat16, raw_elems);
        try checkTensor(comp_out, .bfloat16, comp_elems);
        return total;
    }

    pub fn ds41Compress2xKv(
        raw_kv: qs.Tensor,
        raw_gate: qs.Tensor,
        raw_pe: qs.Tensor,
        comp_norm: qs.Tensor,
        comp_kv: qs.Tensor,
        comp_pe: qs.Tensor,
        g_start: u32,
        g_end: u32,
        kvr: u32,
        dr: u32,
        has_gate: bool,
        eps: f32,
    ) qs.Error!void {
        if (g_end <= g_start or kvr == 0 or dr == 0 or !std.math.isFinite(eps) or eps < 0.0) {
            return qs.Error.InvalidShape;
        }
        const raw_rows = try checkedMulU32(g_end, 2);
        const raw_kv_elems = try checkedMulU64(raw_rows, kvr);
        const raw_pe_elems = try checkedMulU64(raw_rows, dr);
        const comp_kv_elems = try checkedMulU64(g_end, kvr);
        const comp_pe_elems = try checkedMulU64(g_end, dr);
        try checkTensor(raw_kv, .bfloat16, raw_kv_elems);
        try checkTensor(raw_gate, .bfloat16, if (has_gate) raw_kv_elems else 0);
        try checkTensor(raw_pe, .bfloat16, raw_pe_elems);
        try checkTensor(comp_norm, .bfloat16, kvr);
        try checkTensor(comp_kv, .bfloat16, comp_kv_elems);
        try checkTensor(comp_pe, .bfloat16, comp_pe_elems);
    }

    pub fn q4MaskedSdpaBf16(
        q_buf: qs.Tensor,
        k_buf: qs.Tensor,
        v_buf: qs.Tensor,
        mask_buf: qs.Tensor,
        out_buf: qs.Tensor,
        hq: u32,
        hkv: u32,
        sq: u32,
        sk: u32,
        d_head: u32,
        scale: f32,
    ) qs.Error!void {
        if (hq == 0 or hkv == 0 or sq == 0 or sk == 0 or !std.math.isFinite(scale)) {
            return qs.Error.InvalidShape;
        }
        if (d_head < 32 or d_head > SDPA_MAX_HEAD_DIM or (d_head % 32) != 0) {
            return qs.Error.InvalidShape;
        }
        if (hq < hkv or (hq % hkv) != 0) return qs.Error.InvalidShape;
        const q_elems = try checkedMul3U64(hq, sq, d_head);
        const kv_elems = try checkedMul3U64(hkv, sk, d_head);
        const mask_elems = try checkedMulU64(sq, sk);
        try checkTensor(q_buf, .bfloat16, q_elems);
        try checkTensor(k_buf, .bfloat16, kv_elems);
        try checkTensor(v_buf, .bfloat16, kv_elems);
        try checkTensor(mask_buf, .uint8, mask_elems);
        try checkTensor(out_buf, .bfloat16, q_elems);
    }

    pub fn ds41ChunkedMlaAttn(
        q_absorb: qs.Tensor,
        q_pe: qs.Tensor,
        src_kv: qs.Tensor,
        src_pe: qs.Tensor,
        raw_kv: qs.Tensor,
        raw_pe: qs.Tensor,
        topk_ids: qs.Tensor,
        o_lat: qs.Tensor,
        h_cnt: u32,
        l_b: u32,
        row_off: u32,
        pos_off: u32,
        kv_len: u32,
        kvr: u32,
        dr: u32,
        ktop: u32,
        use_topk: bool,
        ratio: u32,
        scale: f32,
    ) qs.Error!void {
        if (h_cnt == 0 or l_b == 0 or kv_len == 0 or !std.math.isFinite(scale)) {
            return qs.Error.InvalidShape;
        }
        if (kvr == 0 or kvr > MLA_MAX_KVR or dr == 0 or dr > MLA_MAX_DR) {
            return qs.Error.InvalidShape;
        }
        if (ratio != 1 and ratio != 2) return qs.Error.InvalidShape;
        if (use_topk and ktop == 0) return qs.Error.InvalidShape;

        const end_row = try checkedAddU32(row_off, l_b);
        const end_pos = try checkedAddU32(pos_off, l_b);
        _ = try checkedAddU32(end_pos, 1);

        const need_raw_rows: u64 = if (ratio == 2) blk: {
            const last_pos = end_pos - 1;
            if ((last_pos & 1) == 0) break :blk @as(u64, last_pos) + 1;
            if (l_b > 1) break :blk @as(u64, last_pos);
            break :blk 0;
        } else 0;

        const qa_elems = try checkedMul3U64(end_row, h_cnt, kvr);
        const qp_elems = try checkedMul3U64(end_row, h_cnt, dr);
        const skv_elems = try checkedMulU64(kv_len, kvr);
        const spe_elems = try checkedMulU64(kv_len, dr);
        const rkv_elems = try checkedMulU64(need_raw_rows, kvr);
        const rpe_elems = try checkedMulU64(need_raw_rows, dr);
        const topk_elems = if (use_topk) try checkedMulU64(l_b, ktop) else 0;

        try checkTensor(q_absorb, .bfloat16, qa_elems);
        try checkTensor(q_pe, .bfloat16, qp_elems);
        try checkTensor(src_kv, .bfloat16, skv_elems);
        try checkTensor(src_pe, .bfloat16, spe_elems);
        try checkTensor(raw_kv, .bfloat16, rkv_elems);
        try checkTensor(raw_pe, .bfloat16, rpe_elems);
        try checkTensor(topk_ids, .int32, topk_elems);
        try checkTensor(o_lat, .bfloat16, qa_elems);
    }

    pub fn ds41EngramHint4xlLookupGate(
        records: qs.Tensor,
        row_ids: qs.Tensor,
        x_in: qs.Tensor,
        qk_w: qs.Tensor,
        lut: qs.Tensor,
        out: qs.Tensor,
        l_rows: u32,
        hc: u32,
        d_dim: u32,
        n_slots: u32,
        table_rows: u32,
        width: u32,
        eps: f32,
    ) qs.Error!void {
        if (l_rows == 0 or hc == 0 or d_dim == 0 or n_slots == 0 or table_rows == 0) {
            return qs.Error.InvalidShape;
        }
        if (width == 0 or width > HINT4XL_MAX_WIDTH or !std.math.isFinite(eps) or eps < 0.0) {
            return qs.Error.InvalidShape;
        }
        const rec_bytes = try checkedMulU64(table_rows, HINT4XL_RECORD_BYTES);
        const rid_elems = try checkedMulU64(l_rows, n_slots);
        const x_elems = try checkedMul3U64(l_rows, hc, d_dim);
        const qkw_elems = try checkedMulU64(hc, d_dim);
        try checkTensor(records, .uint8, rec_bytes);
        try checkTensor(row_ids, .uint32, rid_elems);
        try checkTensor(x_in, .bfloat16, x_elems);
        try checkTensor(qk_w, .float32, qkw_elems);
        try checkTensor(lut, .int8, HINT4XL_LUT_ELEMS);
        try checkTensor(out, .bfloat16, x_elems);
    }
};

/// Exact CPU reference oracles for every Wave 2B composable KGDAG graph.
pub const cpu_ref = struct {
    fn simd32ButterflySum(lanes: *const [32]f32) f32 {
        var v = lanes.*;
        for ([_]usize{ 16, 8, 4, 2, 1 }) |mask| {
            var nxt: [32]f32 = undefined;
            for (0..32) |l| nxt[l] = v[l] + v[l ^ mask];
            v = nxt;
        }
        return v[0];
    }

    // ── Family 4 CPU Reference Oracles (11 graphs) ───────────────────────────

    pub fn ds41SplitKv(
        kv_a: []const u16,
        c_kv_raw: []u16,
        k_pe_raw: []u16,
        m_rows: usize,
        kvr: usize,
        dr: usize,
        in_stride: usize,
    ) void {
        const pe_off = if (in_stride >= kvr + dr) kvr else (kvr - dr);
        for (0..m_rows) |m| {
            const row_base = m * in_stride;
            for (0..kvr) |c| c_kv_raw[m * kvr + c] = kv_a[row_base + c];
            for (0..dr) |c| k_pe_raw[m * dr + c] = kv_a[row_base + pe_off + c];
        }
    }

    pub fn ds41PackQMla(
        q_absorb: []const u16,
        q_pe: []const u16,
        q_mla: []u16,
        h_cnt: usize,
        l_b: usize,
        src_row_off: usize,
        kvr: usize,
        dr: usize,
    ) void {
        const dk = kvr + dr;
        for (0..h_cnt) |h| {
            for (0..l_b) |r| {
                const m = src_row_off + r;
                const dst_base = (h * l_b + r) * dk;
                for (0..kvr) |c| q_mla[dst_base + c] = q_absorb[(m * h_cnt + h) * kvr + c];
                for (0..dr) |c| q_mla[dst_base + kvr + c] = q_pe[(m * h_cnt + h) * dr + c];
            }
        }
    }

    pub fn ds41PackKvMla(
        src_kv: []const u16,
        src_pe: []const u16,
        k_mla: []u16,
        v_mla: []u16,
        kv_len: usize,
        kvr: usize,
        dr: usize,
    ) void {
        const dk = kvr + dr;
        for (0..kv_len) |t| {
            const dst_base = t * dk;
            for (0..kvr) |c| {
                const v = src_kv[t * kvr + c];
                k_mla[dst_base + c] = v;
                v_mla[dst_base + c] = v;
            }
            for (0..dr) |c| {
                k_mla[dst_base + kvr + c] = src_pe[t * dr + c];
                v_mla[dst_base + kvr + c] = 0;
            }
        }
    }

    pub fn ds41UnpackOMla(
        o_mla: []const u16,
        o_lat: []u16,
        h_cnt: usize,
        l_b: usize,
        dst_row_off: usize,
        kvr: usize,
        dk_mla: usize,
    ) void {
        for (0..h_cnt) |h| {
            for (0..l_b) |r| {
                const m = dst_row_off + r;
                for (0..kvr) |c| {
                    o_lat[(m * h_cnt + h) * kvr + c] = o_mla[(h * l_b + r) * dk_mla + c];
                }
            }
        }
    }

    pub fn attnGateMulH256RotBf16(
        attn_out: []const u16,
        gate_in: []const u16,
        x_rot_out: []u16,
        h_cnt: usize,
        m_rows: usize,
    ) void {
        for (0..m_rows) |m| {
            for (0..h_cnt) |h| {
                const a_base = (h * m_rows + m) * 256;
                const g_base = (m * h_cnt + h) * 256;
                var v: [256]f32 = undefined;
                for (0..256) |j| {
                    const k_global: u64 = @intCast(h * 256 + j);
                    const pv = qs.bf16ToF32(attn_out[a_base + j]) * base_ref.sigmoidF32(qs.bf16ToF32(gate_in[g_base + j]));
                    v[j] = pv * base_ref.splitmix64Sign(k_global);
                }
                base_ref.fwht256InPlace(&v);
                for (0..256) |j| {
                    x_rot_out[g_base + j] = qs.f32ToBf16(v[j]);
                }
            }
        }
    }

    pub fn qsaSplitIdxQk(
        idx_qk: []const u16,
        q_norm: []const u16,
        k_norm: []const u16,
        q_idx_bhsd: []u16,
        k_idx_bhsd: []u16,
        s_len: usize,
        h_idx: usize,
        d_idx: usize,
        eps: f32,
    ) void {
        const tot_h = h_idx + 1;
        for (0..s_len) |s| {
            for (0..tot_h) |h| {
                const src_off = (s * tot_h + h) * d_idx;
                var lanes: [32]f32 = @splat(0.0);
                for (0..32) |lane| {
                    var sq: f32 = 0.0;
                    var d = lane;
                    while (d < d_idx) : (d += 32) {
                        const v = qs.bf16ToF32(idx_qk[src_off + d]);
                        sq += v * v;
                    }
                    lanes[lane] = sq;
                }
                const irms: f32 = 1.0 / @sqrt(simd32ButterflySum(&lanes) / @as(f32, @floatFromInt(d_idx)) + eps);
                if (h < h_idx) {
                    const dst_off = (h * s_len + s) * d_idx;
                    for (0..d_idx) |d| {
                        q_idx_bhsd[dst_off + d] = qs.f32ToBf16(qs.bf16ToF32(idx_qk[src_off + d]) * irms * qs.bf16ToF32(q_norm[d]));
                    }
                } else {
                    const dst_off = s * d_idx;
                    for (0..d_idx) |d| {
                        k_idx_bhsd[dst_off + d] = qs.f32ToBf16(qs.bf16ToF32(idx_qk[src_off + d]) * irms * qs.bf16ToF32(k_norm[d]));
                    }
                }
            }
        }
    }

    pub fn qsaSplitQGateNorm(
        q_proj: []const u16,
        q_norm: []const u16,
        q_bhsd: []u16,
        gate_out: []u16,
        s_len: usize,
        hq: usize,
        d_head: usize,
        eps: f32,
    ) void {
        for (0..s_len) |s| {
            for (0..hq) |h| {
                const src_q = (s * hq + h) * 2 * d_head;
                const src_g = src_q + d_head;
                const dst_q = (h * s_len + s) * d_head;
                const dst_g = (s * hq + h) * d_head;
                var lanes: [32]f32 = @splat(0.0);
                for (0..32) |lane| {
                    var sq: f32 = 0.0;
                    var d = lane;
                    while (d < d_head) : (d += 32) {
                        const v = qs.bf16ToF32(q_proj[src_q + d]);
                        sq += v * v;
                    }
                    lanes[lane] = sq;
                }
                const irms: f32 = 1.0 / @sqrt(simd32ButterflySum(&lanes) / @as(f32, @floatFromInt(d_head)) + eps);
                for (0..d_head) |d| {
                    q_bhsd[dst_q + d] = qs.f32ToBf16(qs.bf16ToF32(q_proj[src_q + d]) * irms * qs.bf16ToF32(q_norm[d]));
                    gate_out[dst_g + d] = q_proj[src_g + d];
                }
            }
        }
    }

    pub fn gdnHfSplitQkNormV(
        conv_out: []const u16,
        q_out: []u16,
        k_out: []u16,
        v_out: []u16,
        s_len: usize,
        hk: usize,
        hv: usize,
        dk: usize,
        dv: usize,
        eps: f32,
    ) void {
        const key_dim = hk * dk;
        const val_dim = hv * dv;
        const conv_dim = 2 * key_dim + val_dim;
        for (0..s_len) |t| {
            const row_off = t * conv_dim;
            for (0..2 * hk) |hg| {
                const is_k = hg >= hk;
                const h = if (is_k) hg - hk else hg;
                const src_base = row_off + (if (is_k) key_dim else 0) + h * dk;
                const dst_base = (t * hk + h) * dk;
                var lanes: [32]f32 = @splat(0.0);
                for (0..32) |lane| {
                    var sq: f32 = 0.0;
                    var d = lane;
                    while (d < dk) : (d += 32) {
                        const v = qs.bf16ToF32(conv_out[src_base + d]);
                        sq += v * v;
                    }
                    lanes[lane] = sq;
                }
                const dk_f: f32 = @floatFromInt(dk);
                const irms: f32 = 1.0 / @sqrt(simd32ButterflySum(&lanes) / dk_f + eps);
                const scale: f32 = if (is_k) (1.0 / @sqrt(dk_f)) else (1.0 / dk_f);
                const dst = if (is_k) k_out else q_out;
                for (0..dk) |d| {
                    dst[dst_base + d] = qs.f32ToBf16(qs.bf16ToF32(conv_out[src_base + d]) * irms * scale);
                }
            }
            for (0..hv) |h| {
                const src_base = row_off + 2 * key_dim + h * dv;
                const dst_base = (t * hv + h) * dv;
                for (0..dv) |d| v_out[dst_base + d] = conv_out[src_base + d];
            }
        }
    }

    pub fn pleHfGateNorm(
        key_raw: []const u16,
        val_in: []const u16,
        stream_in: []const u16,
        norm_key: []const u16,
        norm_query: []const u16,
        norm_conv: []const u16,
        gv_out: []u16,
        gvn_out: []u16,
        s_len: usize,
        hc: usize,
        hidden: usize,
        eps: f32,
    ) void {
        const hid_f: f32 = @floatFromInt(hidden);
        for (0..s_len) |s| {
            for (0..hc) |c| {
                const sc_off = (s * hc + c) * hidden;
                const nw_off = c * hidden;
                const v_off = s * hidden;

                var k_warps: [32]f32 = @splat(0.0);
                var q_warps: [32]f32 = @splat(0.0);
                for (0..8) |sg| {
                    var kl: [32]f32 = @splat(0.0);
                    var ql: [32]f32 = @splat(0.0);
                    for (0..32) |l| {
                        var ksq: f32 = 0.0;
                        var qsq: f32 = 0.0;
                        var d = sg * 32 + l;
                        while (d < hidden) : (d += 256) {
                            const kv = qs.bf16ToF32(key_raw[sc_off + d]);
                            const qv = qs.bf16ToF32(stream_in[sc_off + d]);
                            ksq += kv * kv;
                            qsq += qv * qv;
                        }
                        kl[l] = ksq;
                        ql[l] = qsq;
                    }
                    k_warps[sg] = simd32ButterflySum(&kl);
                    q_warps[sg] = simd32ButterflySum(&ql);
                }
                const k_irms: f32 = 1.0 / @sqrt(simd32ButterflySum(&k_warps) / hid_f + eps);
                const q_irms: f32 = 1.0 / @sqrt(simd32ButterflySum(&q_warps) / hid_f + eps);

                var d_warps: [32]f32 = @splat(0.0);
                for (0..8) |sg| {
                    var dl: [32]f32 = @splat(0.0);
                    for (0..32) |l| {
                        var dot_l: f32 = 0.0;
                        var d = sg * 32 + l;
                        while (d < hidden) : (d += 256) {
                            const kn = qs.bf16ToF32(key_raw[sc_off + d]) * k_irms * qs.bf16ToF32(norm_key[nw_off + d]);
                            const qn = qs.bf16ToF32(stream_in[sc_off + d]) * q_irms * qs.bf16ToF32(norm_query[nw_off + d]);
                            dot_l += kn * qn;
                        }
                        dl[l] = dot_l;
                    }
                    d_warps[sg] = simd32ButterflySum(&dl);
                }
                const g_sc = simd32ButterflySum(&d_warps) / @sqrt(hid_f);
                const g_abs = @max(@abs(g_sc), @as(f32, 1e-6));
                const g_sgn: f32 = if (g_sc > 0.0) 1.0 else if (g_sc < 0.0) -1.0 else 0.0;
                const g_sig = base_ref.sigmoidF32(@sqrt(g_abs) * g_sgn);

                var gv_warps: [32]f32 = @splat(0.0);
                for (0..8) |sg| {
                    var gvl: [32]f32 = @splat(0.0);
                    for (0..32) |l| {
                        var gv_sq: f32 = 0.0;
                        var d = sg * 32 + l;
                        while (d < hidden) : (d += 256) {
                            const gv_bf = qs.f32ToBf16(g_sig * qs.bf16ToF32(val_in[v_off + d]));
                            gv_out[sc_off + d] = gv_bf;
                            const gvv = qs.bf16ToF32(gv_bf);
                            gv_sq += gvv * gvv;
                        }
                        gvl[l] = gv_sq;
                    }
                    gv_warps[sg] = simd32ButterflySum(&gvl);
                }
                const gv_irms: f32 = 1.0 / @sqrt(simd32ButterflySum(&gv_warps) / hid_f + eps);
                for (0..hidden) |d| {
                    const gvv = qs.bf16ToF32(gv_out[sc_off + d]);
                    gvn_out[sc_off + d] = qs.f32ToBf16(gvv * gv_irms * qs.bf16ToF32(norm_conv[nw_off + d]));
                }
            }
        }
    }

    pub fn ds41SplitQYarnRope(
        q_b: []const u16,
        pos_ids: []const u32,
        inv_freq: []const f32,
        q_nope: []u16,
        q_pe: []u16,
        m_rows: usize,
        h_cnt: usize,
        dn: usize,
        dr: usize,
        dst_stride: usize,
    ) void {
        const qhd = dn + dr;
        const half_dr = dr / 2;
        for (0..m_rows) |m| {
            const pos: f32 = @floatFromInt(pos_ids[m]);
            for (0..h_cnt) |h| {
                const src_base = (m * h_cnt + h) * qhd;
                const nope_base = (m * h_cnt + h) * dst_stride;
                const pe_base = (m * h_cnt + h) * dr;
                for (0..dst_stride) |i| {
                    q_nope[nope_base + i] = if (i < dn) q_b[src_base + i] else 0;
                }
                for (0..half_dr) |i| {
                    const ang = pos * inv_freq[i];
                    const cv = @cos(ang);
                    const sv = @sin(ang);
                    const x0 = qs.bf16ToF32(q_b[src_base + dn + i]);
                    const x1 = qs.bf16ToF32(q_b[src_base + dn + i + half_dr]);
                    q_pe[pe_base + i] = qs.f32ToBf16(x0 * cv - x1 * sv);
                    q_pe[pe_base + i + half_dr] = qs.f32ToBf16(x1 * cv + x0 * sv);
                }
            }
        }
    }

    pub fn ds41YarnRope1h(
        src: []const u16,
        pos_ids: []const u32,
        inv_freq: []const f32,
        dst: []u16,
        m_rows: usize,
        dr: usize,
    ) void {
        const half_dr = dr / 2;
        for (0..m_rows) |m| {
            const pos: f32 = @floatFromInt(pos_ids[m]);
            const base = m * dr;
            for (0..half_dr) |i| {
                const ang = pos * inv_freq[i];
                const cv = @cos(ang);
                const sv = @sin(ang);
                const x0 = qs.bf16ToF32(src[base + i]);
                const x1 = qs.bf16ToF32(src[base + i + half_dr]);
                dst[base + i] = qs.f32ToBf16(x0 * cv - x1 * sv);
                dst[base + i + half_dr] = qs.f32ToBf16(x1 * cv + x0 * sv);
            }
        }
    }

    // ── Family 5 CPU Reference Oracles (5 graphs) ────────────────────────────

    pub fn q4MoeTopkCsrPack(
        probs: []const u16,
        expert_offsets: []u32,
        token_indices: []u32,
        down_token_indices: []u32,
        scatter_indices: []u32,
        route_weights: []f32,
        tok_sorted_slots: []u32,
        tok_route_weights: []f32,
        m_rows: usize,
        num_experts: usize,
        top_k: usize,
    ) void {
        var counts: [512]u32 = @splat(0);
        var cursors: [512]u32 = @splat(0);
        var used: [512]bool = @splat(false);

        for (0..m_rows) |m| {
            for (0..num_experts) |e| used[e] = false;
            for (0..top_k) |ki| {
                var best_e: usize = 0;
                var found = false;
                var best_v: f32 = -std.math.inf(f32);
                for (0..num_experts) |e| {
                    const v = qs.bf16ToF32(probs[m * num_experts + e]);
                    if (!used[e] and !std.math.isNan(v) and (!found or v > best_v)) {
                        best_v = v;
                        best_e = e;
                        found = true;
                    }
                }
                if (!found) {
                    for (0..num_experts) |e| {
                        if (!used[e]) {
                            best_e = e;
                            break;
                        }
                    }
                }
                if (best_e >= num_experts) best_e = if (ki < num_experts) ki else 0;
                used[best_e] = true;
                counts[best_e] += 1;
            }
        }

        var running: u32 = 0;
        for (0..num_experts) |e| {
            expert_offsets[e] = running;
            cursors[e] = running;
            running += counts[e];
        }
        expert_offsets[num_experts] = running;

        var chosen: [16]usize = @splat(0);
        for (0..m_rows) |m| {
            for (0..num_experts) |e| used[e] = false;
            var w_sum: f32 = 0.0;
            for (0..top_k) |ki| {
                var best_e: usize = 0;
                var found = false;
                var best_v: f32 = -std.math.inf(f32);
                for (0..num_experts) |e| {
                    const v = qs.bf16ToF32(probs[m * num_experts + e]);
                    if (!used[e] and !std.math.isNan(v) and (!found or v > best_v)) {
                        best_v = v;
                        best_e = e;
                        found = true;
                    }
                }
                if (!found) {
                    for (0..num_experts) |e| {
                        if (!used[e]) {
                            best_e = e;
                            break;
                        }
                    }
                }
                if (best_e >= num_experts) best_e = if (ki < num_experts) ki else 0;
                used[best_e] = true;
                chosen[ki] = best_e;
                const pr = qs.bf16ToF32(probs[m * num_experts + best_e]);
                w_sum += if (std.math.isNan(pr)) 0.0 else pr;
            }
            const inv_sum: f32 = if (w_sum > 0.0) (1.0 / w_sum) else (1.0 / @as(f32, @floatFromInt(top_k)));
            for (0..top_k) |ki| {
                const e = chosen[ki];
                const pos = cursors[e];
                cursors[e] = pos + 1;
                const pr = qs.bf16ToF32(probs[m * num_experts + e]);
                const clean = if (std.math.isNan(pr)) 0.0 else pr;
                const wt = clean * inv_sum;
                token_indices[pos] = @intCast(m);
                scatter_indices[pos] = @intCast(m);
                route_weights[pos] = wt;
                tok_sorted_slots[m * top_k + ki] = pos;
                tok_route_weights[m * top_k + ki] = wt;
            }
        }
        for (0..running) |r| down_token_indices[r] = @intCast(r);
    }

    pub fn ds41SqrtSoftplus(x: f32) f32 {
        const y = @exp(-@abs(x));
        const lt = y / (2.0 + y);
        const lt2 = lt * lt;
        const lp: f32 = if (y < 0.25)
            2.0 * lt * (1.0 + lt2 * (1.0 / 3.0 + lt2 * (0.2 + lt2 * (1.0 / 7.0 + lt2 * (1.0 / 9.0 + lt2 * (1.0 / 11.0))))))
        else
            @log(1.0 + y);
        return @sqrt(@max(x, 0.0) + lp);
    }

    pub fn ds41MoeRouterCsr(
        router_bf16: []const u16,
        router_bias: ?[]const f32,
        expert_offsets: []u32,
        token_indices: []u32,
        id_indices: []u32,
        scatter_indices: []u32,
        route_weights: []f32,
        tok_sorted_slots: []u32,
        tok_route_weights: []f32,
        m_rows: usize,
        num_experts: usize,
        top_k: usize,
        n_group: usize,
        topk_group: usize,
        scoring_func: u32,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
    ) void {
        var counts: [512]u32 = @splat(0);
        var write_pos: [512]u32 = @splat(0);
        var probs: [512]f32 = @splat(0.0);
        var sels: [512]f32 = @splat(0.0);
        var used: [512]bool = @splat(false);
        var chosen: [16]usize = @splat(0);

        const routeToken = struct {
            fn call(
                tok: usize,
                r_bf16: []const u16,
                r_bias: ?[]const f32,
                e_cnt: usize,
                k_cnt: usize,
                ng: usize,
                tkg: usize,
                sf: u32,
                p_arr: *[512]f32,
                s_arr: *[512]f32,
                u_arr: *[512]bool,
                c_arr: *[16]usize,
            ) void {
                const row_off = tok * e_cnt;
                if (sf == 0) {
                    for (0..e_cnt) |e| {
                        const x = qs.bf16ToF32(r_bf16[row_off + e]);
                        const pr = 1.0 / (1.0 + @exp(-x));
                        p_arr[e] = pr;
                        s_arr[e] = pr + (if (r_bias) |rb| rb[e] else 0.0);
                    }
                } else if (sf == 1) {
                    var mx: f32 = -std.math.inf(f32);
                    for (0..e_cnt) |e| mx = @max(mx, qs.bf16ToF32(r_bf16[row_off + e]));
                    var sm: f32 = 0.0;
                    for (0..e_cnt) |e| {
                        const ev = @exp(qs.bf16ToF32(r_bf16[row_off + e]) - mx);
                        p_arr[e] = ev;
                        sm += ev;
                    }
                    const inv_sm = 1.0 / sm;
                    for (0..e_cnt) |e| {
                        p_arr[e] *= inv_sm;
                        s_arr[e] = p_arr[e] + (if (r_bias) |rb| rb[e] else 0.0);
                    }
                } else {
                    for (0..e_cnt) |e| {
                        const x = qs.bf16ToF32(r_bf16[row_off + e]);
                        const pr = ds41SqrtSoftplus(x);
                        p_arr[e] = pr;
                        s_arr[e] = pr + (if (r_bias) |rb| rb[e] else 0.0);
                    }
                }

                if (ng > 1 and ng <= 64 and tkg < ng and (e_cnt % ng) == 0) {
                    const gsize = e_cnt / ng;
                    var gscore: [64]f32 = @splat(0.0);
                    var gkeep: [64]bool = @splat(false);
                    for (0..ng) |g| {
                        var top1: f32 = -std.math.inf(f32);
                        var top2: f32 = -std.math.inf(f32);
                        for (0..gsize) |j| {
                            const v = s_arr[g * gsize + j];
                            if (v > top1) {
                                top2 = top1;
                                top1 = v;
                            } else if (v > top2) {
                                top2 = v;
                            }
                        }
                        gscore[g] = if (gsize >= 2) (top1 + top2) else top1;
                    }
                    for (0..tkg) |k| {
                        var bg: usize = 0;
                        var found_g = false;
                        var bv: f32 = -std.math.inf(f32);
                        for (0..ng) |g| {
                            const gs = gscore[g];
                            if (!gkeep[g] and !std.math.isNan(gs) and (!found_g or gs > bv)) {
                                bv = gs;
                                bg = g;
                                found_g = true;
                            }
                        }
                        if (!found_g) {
                            for (0..ng) |g| {
                                if (!gkeep[g]) {
                                    bg = g;
                                    break;
                                }
                            }
                        }
                        if (bg >= ng) bg = if (k < ng) k else 0;
                        gkeep[bg] = true;
                    }
                    for (0..ng) |g| {
                        if (!gkeep[g]) {
                            for (0..gsize) |j| s_arr[g * gsize + j] = -std.math.inf(f32);
                        }
                    }
                }

                for (0..e_cnt) |e| u_arr[e] = false;
                for (0..k_cnt) |k| {
                    var best_e: usize = 0;
                    var found = false;
                    var best_v: f32 = -std.math.inf(f32);
                    for (0..e_cnt) |e| {
                        const v = s_arr[e];
                        if (!u_arr[e] and !std.math.isNan(v) and (!found or v > best_v)) {
                            best_v = v;
                            best_e = e;
                            found = true;
                        }
                    }
                    if (!found) {
                        for (0..e_cnt) |e| {
                            if (!u_arr[e]) {
                                best_e = e;
                                break;
                            }
                        }
                    }
                    if (best_e >= e_cnt) best_e = if (k < e_cnt) k else 0;
                    u_arr[best_e] = true;
                    c_arr[k] = best_e;
                }
            }
        }.call;

        for (0..m_rows) |tok| {
            routeToken(tok, router_bf16, router_bias, num_experts, top_k, n_group, topk_group, scoring_func, &probs, &sels, &used, &chosen);
            for (0..top_k) |k| counts[chosen[k]] += 1;
        }
        expert_offsets[0] = 0;
        for (0..num_experts) |e| {
            expert_offsets[e + 1] = expert_offsets[e] + counts[e];
            write_pos[e] = expert_offsets[e];
        }
        for (0..m_rows) |tok| {
            routeToken(tok, router_bf16, router_bias, num_experts, top_k, n_group, topk_group, scoring_func, &probs, &sels, &used, &chosen);
            var w_sum: f32 = 0.0;
            for (0..top_k) |k| {
                const pr = probs[chosen[k]];
                w_sum += if (std.math.isNan(pr)) 0.0 else pr;
            }
            const denom: f32 = if (norm_topk_prob) (w_sum + 1e-20) else 1.0;
            for (0..top_k) |k| {
                const e = chosen[k];
                const pos = write_pos[e];
                write_pos[e] = pos + 1;
                token_indices[pos] = @intCast(tok);
                scatter_indices[pos] = @intCast(tok);
                const pr = probs[e];
                const wt = ((if (std.math.isNan(pr)) 0.0 else pr) / denom) * routed_scaling_factor;
                route_weights[pos] = wt;
                tok_sorted_slots[tok * top_k + k] = pos;
                tok_route_weights[tok * top_k + k] = wt;
            }
        }
        for (0..m_rows * top_k) |i| id_indices[i] = @intCast(i);
    }

    pub fn ds41WeightedScatterAdd(
        down_grp: []const u16,
        scatter_indices: []const u32,
        route_weights: []const f32,
        out_f32: []f32,
        m_rows: usize,
        d_dim: usize,
        total_assign: usize,
    ) void {
        for (0..m_rows) |m| {
            for (0..d_dim) |d| {
                var acc: f32 = 0.0;
                for (0..total_assign) |a| {
                    if (scatter_indices[a] == @as(u32, @intCast(m))) {
                        acc = @mulAdd(f32, qs.bf16ToF32(down_grp[a * d_dim + d]), route_weights[a], acc);
                    }
                }
                out_f32[m * d_dim + d] = acc;
            }
        }
    }

    pub fn ds41GroupedWoa(
        o_heads: []const u16,
        wo_a: []const u16,
        o_lora: []u16,
        m_rows: usize,
        og: usize,
        ol: usize,
        group_in: usize,
    ) void {
        for (0..m_rows) |m| {
            for (0..og) |g| {
                const x_base = (m * og + g) * group_in;
                for (0..ol) |l_idx| {
                    const w_base = (g * ol + l_idx) * group_in;
                    var lanes: [32]f32 = @splat(0.0);
                    for (0..32) |lane| {
                        var acc: f32 = 0.0;
                        var k = lane;
                        while (k < group_in) : (k += 32) {
                            acc = @mulAdd(f32, qs.bf16ToF32(o_heads[x_base + k]), qs.bf16ToF32(wo_a[w_base + k]), acc);
                        }
                        lanes[lane] = acc;
                    }
                    o_lora[(m * og + g) * ol + l_idx] = qs.f32ToBf16(simd32ButterflySum(&lanes));
                }
            }
        }
    }

    pub fn moeWeightedGatherReduce(
        moe_down_out: []const u16,
        tok_sorted_slots: []const u32,
        tok_route_weights: []const f32,
        out_bf16: []u16,
        m_rows: usize,
        d_dim: usize,
        top_k: usize,
        total_assign: usize,
    ) void {
        for (0..m_rows) |m| {
            const tok_base = m * top_k;
            for (0..d_dim) |h| {
                var acc: f32 = 0.0;
                for (0..top_k) |ki| {
                    const slot = tok_sorted_slots[tok_base + ki];
                    const wt = tok_route_weights[tok_base + ki];
                    if (slot < total_assign) {
                        const val = qs.bf16ToF32(moe_down_out[@as(usize, slot) * d_dim + h]);
                        acc = @mulAdd(f32, wt, val, acc);
                    }
                }
                out_bf16[m * d_dim + h] = qs.f32ToBf16(acc);
            }
        }
    }

    // ── Family 6 CPU Reference Oracles (6 graphs) ────────────────────────────

    pub fn gdnCausalConv1dSilu(
        qkv_in: []const u16,
        prev_state: []const u16,
        conv_w: []const u16,
        conv_out: []u16,
        next_state: []u16,
        s_len: usize,
        conv_dim: usize,
        k_conv: usize,
        has_prev: bool,
    ) void {
        const state_len = k_conv - 1;
        for (0..conv_dim) |c| {
            const wb = c * k_conv;
            for (0..s_len) |t| {
                var acc: f32 = 0.0;
                for (0..k_conv) |k| {
                    const idx = t + k;
                    const xv: f32 = if (idx < state_len)
                        (if (has_prev) qs.bf16ToF32(prev_state[idx * conv_dim + c]) else 0.0)
                    else
                        qs.bf16ToF32(qkv_in[(idx - state_len) * conv_dim + c]);
                    acc = @mulAdd(f32, xv, qs.bf16ToF32(conv_w[wb + k]), acc);
                }
                conv_out[t * conv_dim + c] = qs.f32ToBf16(base_ref.siluF32(acc));
            }
            for (0..state_len) |t| {
                const idx = s_len + t;
                next_state[t * conv_dim + c] = if (idx < state_len)
                    (if (has_prev) prev_state[idx * conv_dim + c] else 0)
                else
                    qkv_in[(idx - state_len) * conv_dim + c];
            }
        }
    }

    pub fn qsaMeanPool(
        raw_k: []const u16,
        pool_k: []u16,
        kv_len: usize,
        blk_size: usize,
        d_idx: usize,
        b_start: usize,
        nb: usize,
    ) void {
        for (b_start..nb) |b| {
            const t0 = b * blk_size;
            const t1 = @min(t0 + blk_size, kv_len);
            const cnt: f32 = @floatFromInt(@max(@as(usize, 1), t1 - t0));
            for (0..d_idx) |d| {
                var sum: f32 = 0.0;
                for (t0..t1) |t| sum += qs.bf16ToF32(raw_k[t * d_idx + d]);
                pool_k[b * d_idx + d] = qs.f32ToBf16(sum / cnt);
            }
        }
    }

    pub fn ds41Compress2xMean(
        raw_in: []const u16,
        comp_out: []u16,
        g_start: usize,
        g_end: usize,
        dim: usize,
    ) void {
        for (g_start..g_end) |g| {
            for (0..dim) |c| {
                const v0 = qs.bf16ToF32(raw_in[(2 * g) * dim + c]);
                const v1 = qs.bf16ToF32(raw_in[(2 * g + 1) * dim + c]);
                comp_out[g * dim + c] = qs.f32ToBf16(0.5 * (v0 + v1));
            }
        }
    }

    pub fn ds41Compress2xKv(
        raw_kv: []const u16,
        raw_gate: []const u16,
        raw_pe: []const u16,
        comp_norm: []const u16,
        comp_kv: []u16,
        comp_pe: []u16,
        g_start: usize,
        g_end: usize,
        kvr: usize,
        dr: usize,
        has_gate: bool,
        eps: f32,
    ) void {
        for (g_start..g_end) |g| {
            const p0 = 2 * g;
            const p1 = p0 + 1;
            const off0 = p0 * kvr;
            const off1 = p1 * kvr;
            var lanes: [32]f32 = @splat(0.0);
            for (0..32) |lane| {
                var sq: f32 = 0.0;
                var c = lane;
                while (c < kvr) : (c += 32) {
                    const w0: f32 = if (has_gate)
                        1.0 / (1.0 + @exp(qs.bf16ToF32(raw_gate[off1 + c]) - qs.bf16ToF32(raw_gate[off0 + c])))
                    else
                        0.5;
                    const w1 = 1.0 - w0;
                    const v = w0 * qs.bf16ToF32(raw_kv[off0 + c]) + w1 * qs.bf16ToF32(raw_kv[off1 + c]);
                    sq = @mulAdd(f32, v, v, sq);
                }
                lanes[lane] = sq;
            }
            const inv_rms: f32 = 1.0 / @sqrt(simd32ButterflySum(&lanes) / @as(f32, @floatFromInt(kvr)) + eps);
            for (0..kvr) |c| {
                const w0: f32 = if (has_gate)
                    1.0 / (1.0 + @exp(qs.bf16ToF32(raw_gate[off1 + c]) - qs.bf16ToF32(raw_gate[off0 + c])))
                else
                    0.5;
                const w1 = 1.0 - w0;
                const v = w0 * qs.bf16ToF32(raw_kv[off0 + c]) + w1 * qs.bf16ToF32(raw_kv[off1 + c]);
                comp_kv[g * kvr + c] = qs.f32ToBf16(v * inv_rms * qs.bf16ToF32(comp_norm[c]));
            }
            for (0..dr) |c| {
                comp_pe[g * dr + c] = qs.f32ToBf16(0.5 * (qs.bf16ToF32(raw_pe[p0 * dr + c]) + qs.bf16ToF32(raw_pe[p1 * dr + c])));
            }
        }
    }

    pub fn q4MaskedSdpaBf16(
        q_buf: []const u16,
        k_buf: []const u16,
        v_buf: []const u16,
        mask_buf: []const u8,
        out_buf: []u16,
        hq: usize,
        hkv: usize,
        sq: usize,
        sk: usize,
        d_head: usize,
        scale: f32,
    ) void {
        const gqa = hq / hkv;
        const d_per_lane = d_head / 32;
        for (0..hq) |h| {
            const hk = h / gqa;
            for (0..sq) |s| {
                const q_base = (h * sq + s) * d_head;
                var o_acc: [256]f32 = @splat(0.0);
                var m_val: f32 = -std.math.inf(f32);
                var l_val: f32 = 0.0;
                for (0..sk) |kp| {
                    if (mask_buf[s * sk + kp] == 0) continue;
                    const kv_base = (hk * sk + kp) * d_head;
                    var lanes: [32]f32 = @splat(0.0);
                    for (0..32) |lane| {
                        var dot: f32 = 0.0;
                        for (0..d_per_lane) |i| {
                            const d = lane * d_per_lane + i;
                            dot = @mulAdd(f32, qs.bf16ToF32(q_buf[q_base + d]), qs.bf16ToF32(k_buf[kv_base + d]), dot);
                        }
                        lanes[lane] = dot;
                    }
                    const score = simd32ButterflySum(&lanes) * scale;
                    const nm = @max(m_val, score);
                    const e1: f32 = if (m_val == -std.math.inf(f32)) 0.0 else @exp(m_val - nm);
                    const e2 = @exp(score - nm);
                    l_val = l_val * e1 + e2;
                    for (0..d_head) |d| {
                        o_acc[d] = o_acc[d] * e1 + e2 * qs.bf16ToF32(v_buf[kv_base + d]);
                    }
                    m_val = nm;
                }
                const inv_l: f32 = if (l_val > 0.0) (1.0 / l_val) else 0.0;
                for (0..d_head) |d| out_buf[q_base + d] = qs.f32ToBf16(o_acc[d] * inv_l);
            }
        }
    }

    pub fn ds41ChunkedMlaAttn(
        q_absorb: []const u16,
        q_pe: []const u16,
        src_kv: []const u16,
        src_pe: []const u16,
        raw_kv: []const u16,
        raw_pe: []const u16,
        topk_ids: ?[]const i32,
        o_lat: []u16,
        h_cnt: usize,
        l_b: usize,
        row_off: usize,
        pos_off: usize,
        kv_len: usize,
        kvr: usize,
        dr: usize,
        ktop: usize,
        ratio: usize,
        scale: f32,
    ) void {
        const attendPair = struct {
            fn call(
                qa_row: []const u16,
                qp_row: []const u16,
                kv_row: []const u16,
                pe_row: []const u16,
                kvr_d: usize,
                dr_d: usize,
                sc: f32,
                o_acc: *[512]f32,
                max_s: *f32,
                sum_e: *f32,
            ) void {
                var lanes: [32]f32 = @splat(0.0);
                for (0..32) |lane| {
                    var dot: f32 = 0.0;
                    var c = lane;
                    while (c < kvr_d) : (c += 32) {
                        dot = @mulAdd(f32, qs.bf16ToF32(qa_row[c]), qs.bf16ToF32(kv_row[c]), dot);
                    }
                    c = lane;
                    while (c < dr_d) : (c += 32) {
                        dot = @mulAdd(f32, qs.bf16ToF32(qp_row[c]), qs.bf16ToF32(pe_row[c]), dot);
                    }
                    lanes[lane] = dot;
                }
                const score = simd32ButterflySum(&lanes) * sc;
                const nm = @max(max_s.*, score);
                const e1: f32 = if (max_s.* == -std.math.inf(f32)) 0.0 else @exp(max_s.* - nm);
                const e2 = @exp(score - nm);
                sum_e.* = sum_e.* * e1 + e2;
                for (0..kvr_d) |c| {
                    o_acc[c] = o_acc[c] * e1 + e2 * qs.bf16ToF32(kv_row[c]);
                }
                max_s.* = nm;
            }
        }.call;

        for (0..l_b) |r| {
            const m_row = row_off + r;
            const q_pos = pos_off + r;
            for (0..h_cnt) |h| {
                const qa_base = (m_row * h_cnt + h) * kvr;
                const qp_base = (m_row * h_cnt + h) * dr;
                var o_acc: [512]f32 = @splat(0.0);
                var max_s: f32 = -std.math.inf(f32);
                var sum_e: f32 = 0.0;

                if (topk_ids) |ids| {
                    for (0..ktop) |bi| {
                        const bid = ids[r * ktop + bi];
                        if (bid < 0) continue;
                        const k: usize = @intCast(bid);
                        if (k >= kv_len) continue;
                        attendPair(
                            q_absorb[qa_base .. qa_base + kvr],
                            q_pe[qp_base .. qp_base + dr],
                            src_kv[k * kvr .. (k + 1) * kvr],
                            src_pe[k * dr .. (k + 1) * dr],
                            kvr,
                            dr,
                            scale,
                            &o_acc,
                            &max_s,
                            &sum_e,
                        );
                    }
                    if (ratio == 2 and (q_pos & 1) == 0) {
                        attendPair(
                            q_absorb[qa_base .. qa_base + kvr],
                            q_pe[qp_base .. qp_base + dr],
                            raw_kv[q_pos * kvr .. (q_pos + 1) * kvr],
                            raw_pe[q_pos * dr .. (q_pos + 1) * dr],
                            kvr,
                            dr,
                            scale,
                            &o_acc,
                            &max_s,
                            &sum_e,
                        );
                    }
                } else {
                    const k_end = if (ratio == 2) @min((q_pos + 1) / 2, kv_len) else @min(q_pos + 1, kv_len);
                    for (0..k_end) |k| {
                        attendPair(
                            q_absorb[qa_base .. qa_base + kvr],
                            q_pe[qp_base .. qp_base + dr],
                            src_kv[k * kvr .. (k + 1) * kvr],
                            src_pe[k * dr .. (k + 1) * dr],
                            kvr,
                            dr,
                            scale,
                            &o_acc,
                            &max_s,
                            &sum_e,
                        );
                    }
                    if (ratio == 2 and (q_pos & 1) == 0) {
                        attendPair(
                            q_absorb[qa_base .. qa_base + kvr],
                            q_pe[qp_base .. qp_base + dr],
                            raw_kv[q_pos * kvr .. (q_pos + 1) * kvr],
                            raw_pe[q_pos * dr .. (q_pos + 1) * dr],
                            kvr,
                            dr,
                            scale,
                            &o_acc,
                            &max_s,
                            &sum_e,
                        );
                    }
                }

                const inv_l: f32 = if (sum_e > 0.0) (1.0 / sum_e) else 0.0;
                for (0..kvr) |c| o_lat[qa_base + c] = qs.f32ToBf16(o_acc[c] * inv_l);
            }
        }
    }

    // ── Family 7 CPU Reference Oracle (1 graph) ──────────────────────────────

    pub fn ds41EngramHint4xlLookupGate(
        records: []const u8,
        row_ids: []const u32,
        x_in: []const u16,
        qk_w: []const f32,
        lut: []const i8,
        out: []u16,
        l_rows: usize,
        hc: usize,
        d_dim: usize,
        n_slots: usize,
        table_rows: usize,
        width: usize,
        eps: f32,
    ) void {
        const d_f: f32 = @floatFromInt(d_dim);
        const inv_d: f32 = 1.0 / d_f;
        const inv_slots: f32 = 1.0 / @as(f32, @floatFromInt(n_slots));
        for (0..l_rows) |l| {
            const id_base = l * n_slots;
            for (0..hc) |j| {
                const x_off = (l * hc + j) * d_dim;
                const qk_off = j * d_dim;
                var th: f32 = 0.0;
                var td: f32 = 0.0;
                for (0..8) |sg| {
                    var hl: [32]f32 = @splat(0.0);
                    var dl: [32]f32 = @splat(0.0);
                    for (0..32) |lane| {
                        var sh: f32 = 0.0;
                        var sd: f32 = 0.0;
                        var d = sg * 32 + lane;
                        while (d < d_dim) : (d += 256) {
                            const hv = qs.bf16ToF32(x_in[x_off + d]);
                            const wv = qk_w[qk_off + d];
                            sh = @mulAdd(f32, hv, hv, sh);
                            sd = @mulAdd(f32, hv * wv, hv, sd);
                        }
                        hl[lane] = sh;
                        dl[lane] = sd;
                    }
                    th += simd32ButterflySum(&hl);
                    td += simd32ButterflySum(&dl);
                }
                const r: f32 = 1.0 / @sqrt(th * inv_d + eps);
                const dot = (td * (r * r)) * (1.0 / @sqrt(d_f));
                const ad = @abs(dot);
                const mg = @sqrt(if (std.math.isNan(ad) or ad > 1e-6) ad else @as(f32, 1e-6));
                const signed_g = if (dot < 0.0) -mg else mg;
                const y = 1.0 / (1.0 + @exp(@abs(signed_g)));
                const g = if (signed_g < 0.0) y else (1.0 - y);

                for (0..d_dim) |d| {
                    const col = d % width;
                    const grp = col >> 4;
                    const byte_idx = col >> 1;
                    const shift: u3 = @intCast((col & 1) << 2);
                    var v_sum: f32 = 0.0;
                    for (0..n_slots) |s| {
                        const rid: usize = @min(@as(usize, row_ids[id_base + s]), table_rows - 1);
                        const rec = records[rid * 148 .. (rid + 1) * 148];
                        const sel: usize = rec[128 + grp];
                        const code: usize = (rec[byte_idx] >> shift) & 0xF;
                        const sc: f32 = @bitCast(std.mem.readInt(u32, rec[144..148], .little));
                        const lv: f32 = @floatFromInt(lut[(sel << 4) | code]);
                        v_sum += qs.bf16ToF32(qs.f32ToBf16(sc * lv));
                    }
                    const v_mean = v_sum * inv_slots;
                    out[x_off + d] = qs.f32ToBf16(@mulAdd(f32, g, v_mean, qs.bf16ToF32(x_in[x_off + d])));
                }
            }
        }
    }
};

/// Typed CBC runtime dispatcher parameterized by build-generated `qs_fusion_generated` for all 23 Wave 2B graphs.
pub fn Dispatcher(comptime fusion_gen: type) type {
    return struct {
        pub const GraphId = enum(u8) {
            ds41_split_kv,
            ds41_pack_q_mla,
            ds41_pack_kv_mla,
            ds41_unpack_o_mla,
            attn_gate_mul_h256_rot_bf16,
            qsa_split_idx_qk,
            qsa_split_q_gate_norm,
            gdn_hf_split_qk_norm_v,
            ple_hf_gate_norm,
            ds41_split_q_yarn_rope,
            ds41_yarn_rope_1h,
            q4_moe_topk_csr_pack,
            ds41_moe_router_csr,
            ds41_weighted_scatter_add,
            ds41_grouped_woa,
            moe_weighted_gather_reduce,
            gdn_causal_conv1d_silu,
            qsa_mean_pool,
            ds41_compress2x_mean,
            ds41_compress2x_kv,
            q4_masked_sdpa_bf16,
            ds41_chunked_mla_attn,
            ds41_engram_hint4xl_lookup_gate,
        };

        pub fn bundleFor(id: GraphId) qs.KernelBundle {
            return switch (id) {
                .ds41_split_kv => .{ .fn_name_z = fusion_gen.wave2_ds41_split_kv_metal_fn, .msl_source = fusion_gen.wave2_ds41_split_kv_metal_msl, .math_mode = fusion_gen.wave2_ds41_split_kv_metal_math_mode },
                .ds41_pack_q_mla => .{ .fn_name_z = fusion_gen.wave2_ds41_pack_q_mla_metal_fn, .msl_source = fusion_gen.wave2_ds41_pack_q_mla_metal_msl, .math_mode = fusion_gen.wave2_ds41_pack_q_mla_metal_math_mode },
                .ds41_pack_kv_mla => .{ .fn_name_z = fusion_gen.wave2_ds41_pack_kv_mla_metal_fn, .msl_source = fusion_gen.wave2_ds41_pack_kv_mla_metal_msl, .math_mode = fusion_gen.wave2_ds41_pack_kv_mla_metal_math_mode },
                .ds41_unpack_o_mla => .{ .fn_name_z = fusion_gen.wave2_ds41_unpack_o_mla_metal_fn, .msl_source = fusion_gen.wave2_ds41_unpack_o_mla_metal_msl, .math_mode = fusion_gen.wave2_ds41_unpack_o_mla_metal_math_mode },
                .attn_gate_mul_h256_rot_bf16 => .{ .fn_name_z = fusion_gen.wave2_attn_gate_mul_h256_rot_bf16_metal_fn, .msl_source = fusion_gen.wave2_attn_gate_mul_h256_rot_bf16_metal_msl, .math_mode = fusion_gen.wave2_attn_gate_mul_h256_rot_bf16_metal_math_mode },
                .qsa_split_idx_qk => .{ .fn_name_z = fusion_gen.wave2_qsa_split_idx_qk_metal_fn, .msl_source = fusion_gen.wave2_qsa_split_idx_qk_metal_msl, .math_mode = fusion_gen.wave2_qsa_split_idx_qk_metal_math_mode },
                .qsa_split_q_gate_norm => .{ .fn_name_z = fusion_gen.wave2_qsa_split_q_gate_norm_metal_fn, .msl_source = fusion_gen.wave2_qsa_split_q_gate_norm_metal_msl, .math_mode = fusion_gen.wave2_qsa_split_q_gate_norm_metal_math_mode },
                .gdn_hf_split_qk_norm_v => .{ .fn_name_z = fusion_gen.wave2_gdn_hf_split_qk_norm_v_metal_fn, .msl_source = fusion_gen.wave2_gdn_hf_split_qk_norm_v_metal_msl, .math_mode = fusion_gen.wave2_gdn_hf_split_qk_norm_v_metal_math_mode },
                .ple_hf_gate_norm => .{ .fn_name_z = fusion_gen.wave2_ple_hf_gate_norm_metal_fn, .msl_source = fusion_gen.wave2_ple_hf_gate_norm_metal_msl, .math_mode = fusion_gen.wave2_ple_hf_gate_norm_metal_math_mode },
                .ds41_split_q_yarn_rope => .{ .fn_name_z = fusion_gen.wave2_ds41_split_q_yarn_rope_metal_fn, .msl_source = fusion_gen.wave2_ds41_split_q_yarn_rope_metal_msl, .math_mode = fusion_gen.wave2_ds41_split_q_yarn_rope_metal_math_mode },
                .ds41_yarn_rope_1h => .{ .fn_name_z = fusion_gen.wave2_ds41_yarn_rope_1h_metal_fn, .msl_source = fusion_gen.wave2_ds41_yarn_rope_1h_metal_msl, .math_mode = fusion_gen.wave2_ds41_yarn_rope_1h_metal_math_mode },
                .q4_moe_topk_csr_pack => .{ .fn_name_z = fusion_gen.wave2_q4_moe_topk_csr_pack_metal_fn, .msl_source = fusion_gen.wave2_q4_moe_topk_csr_pack_metal_msl, .math_mode = fusion_gen.wave2_q4_moe_topk_csr_pack_metal_math_mode },
                .ds41_moe_router_csr => .{ .fn_name_z = fusion_gen.wave2_ds41_moe_router_csr_metal_fn, .msl_source = fusion_gen.wave2_ds41_moe_router_csr_metal_msl, .math_mode = fusion_gen.wave2_ds41_moe_router_csr_metal_math_mode },
                .ds41_weighted_scatter_add => .{ .fn_name_z = fusion_gen.wave2_ds41_weighted_scatter_add_metal_fn, .msl_source = fusion_gen.wave2_ds41_weighted_scatter_add_metal_msl, .math_mode = fusion_gen.wave2_ds41_weighted_scatter_add_metal_math_mode },
                .ds41_grouped_woa => .{ .fn_name_z = fusion_gen.wave2_ds41_grouped_woa_metal_fn, .msl_source = fusion_gen.wave2_ds41_grouped_woa_metal_msl, .math_mode = fusion_gen.wave2_ds41_grouped_woa_metal_math_mode },
                .moe_weighted_gather_reduce => .{ .fn_name_z = fusion_gen.wave2_moe_weighted_gather_reduce_metal_fn, .msl_source = fusion_gen.wave2_moe_weighted_gather_reduce_metal_msl, .math_mode = fusion_gen.wave2_moe_weighted_gather_reduce_metal_math_mode },
                .gdn_causal_conv1d_silu => .{ .fn_name_z = fusion_gen.wave2_gdn_causal_conv1d_silu_metal_fn, .msl_source = fusion_gen.wave2_gdn_causal_conv1d_silu_metal_msl, .math_mode = fusion_gen.wave2_gdn_causal_conv1d_silu_metal_math_mode },
                .qsa_mean_pool => .{ .fn_name_z = fusion_gen.wave2_qsa_mean_pool_metal_fn, .msl_source = fusion_gen.wave2_qsa_mean_pool_metal_msl, .math_mode = fusion_gen.wave2_qsa_mean_pool_metal_math_mode },
                .ds41_compress2x_mean => .{ .fn_name_z = fusion_gen.wave2_ds41_compress2x_mean_metal_fn, .msl_source = fusion_gen.wave2_ds41_compress2x_mean_metal_msl, .math_mode = fusion_gen.wave2_ds41_compress2x_mean_metal_math_mode },
                .ds41_compress2x_kv => .{ .fn_name_z = fusion_gen.wave2_ds41_compress2x_kv_metal_fn, .msl_source = fusion_gen.wave2_ds41_compress2x_kv_metal_msl, .math_mode = fusion_gen.wave2_ds41_compress2x_kv_metal_math_mode },
                .q4_masked_sdpa_bf16 => .{ .fn_name_z = fusion_gen.wave2_q4_masked_sdpa_bf16_metal_fn, .msl_source = fusion_gen.wave2_q4_masked_sdpa_bf16_metal_msl, .math_mode = fusion_gen.wave2_q4_masked_sdpa_bf16_metal_math_mode },
                .ds41_chunked_mla_attn => .{ .fn_name_z = fusion_gen.wave2_ds41_chunked_mla_attn_metal_fn, .msl_source = fusion_gen.wave2_ds41_chunked_mla_attn_metal_msl, .math_mode = fusion_gen.wave2_ds41_chunked_mla_attn_metal_math_mode },
                .ds41_engram_hint4xl_lookup_gate => .{ .fn_name_z = fusion_gen.wave2_ds41_engram_hint4xl_lookup_gate_metal_fn, .msl_source = fusion_gen.wave2_ds41_engram_hint4xl_lookup_gate_metal_msl, .math_mode = fusion_gen.wave2_ds41_engram_hint4xl_lookup_gate_metal_math_mode },
            };
        }

        fn bufSlot(comptime root: tree.Root, comptime name: []const u8) u32 {
            return comptime blk: {
                const abi = params.deriveRootAbiLayout(root, .metal);
                for (abi.buffers) |b| {
                    if (std.mem.eql(u8, b.name, name)) break :blk b.index;
                }
                @compileError("unknown Wave 2B buffer operand: " ++ name);
            };
        }

        fn paramsSlot(comptime root: tree.Root) u32 {
            return comptime blk: {
                const abi = params.deriveRootAbiLayout(root, .metal);
                break :blk abi.params_buffer_index;
            };
        }

        const Wave2bArg = enum {
            r0,
            r1,
            r2,
            r3,
            r4,
            r5,
            r6,
            w0,
            w1,
            w2,
            w3,
            w4,
            w5,
            w6,
            rw0,
        };
        const wave_contract = blk: {
            var kernels = std.enums.EnumArray(GraphId, []const [:0]const u8).initUndefined();
            for (std.enums.values(GraphId)) |id| {
                kernels.set(id, &.{bundleFor(id).fn_name_z});
            }
            const layout_rc = qs.op_contract.LayoutCap(GraphId).initFill(.row_contiguous);
            const ro_opt: qs.op_contract.ArgContract(GraphId) = .{
                .role = .buffer_ro,
                .required = false,
                .rank = .at_least_1,
                .dtypes = .any,
                .dtype_as = null,
                .layout = layout_rc,
                .extent = .at_least,
                .in_place_with = null,
            };
            const wo_opt: qs.op_contract.ArgContract(GraphId) = .{
                .role = .buffer_wo,
                .required = false,
                .rank = .at_least_1,
                .dtypes = .any,
                .dtype_as = null,
                .layout = layout_rc,
                .extent = .at_least,
                .in_place_with = null,
            };
            break :blk qs.op_contract.OpContract(Wave2bArg, GraphId, void, void){
                .args = .init(.{
                    .r0 = .{
                        .role = .buffer_ro,
                        .required = true,
                        .rank = .at_least_1,
                        .dtypes = .any,
                        .dtype_as = null,
                        .layout = layout_rc,
                        .extent = .at_least,
                        .in_place_with = null,
                    },
                    .r1 = ro_opt,
                    .r2 = ro_opt,
                    .r3 = ro_opt,
                    .r4 = ro_opt,
                    .r5 = ro_opt,
                    .r6 = ro_opt,
                    .w0 = wo_opt,
                    .w1 = wo_opt,
                    .w2 = wo_opt,
                    .w3 = wo_opt,
                    .w4 = wo_opt,
                    .w5 = wo_opt,
                    .w6 = wo_opt,
                    .rw0 = .{
                        .role = .buffer_rw,
                        .required = false,
                        .rank = .at_least_1,
                        .dtypes = .any,
                        .dtype_as = null,
                        .layout = layout_rc,
                        .extent = .at_least,
                        .in_place_with = @intFromEnum(Wave2bArg.r0),
                    },
                }),
                .index = .initFill(.unread),
                .kernels = kernels,
                .dims = struct {
                    fn check(_: *const qs.op_contract.Facts(Wave2bArg), _: void) qs.op_contract.Error!qs.op_contract.Need(Wave2bArg, void) {
                        return .{ .dims = {}, .elems = .initFill(0) };
                    }
                }.check,
            };
        };

        fn validateGraph(
            id: GraphId,
            ro: []const qs.Tensor,
            wo: []const qs.Tensor,
            rw0: ?qs.Tensor,
        ) qs.Error!qs.op_contract.Validated(GraphId, void) {
            var facts: qs.op_contract.Facts(Wave2bArg) = .initFill(null);
            const ro_slots = [_]Wave2bArg{ .r0, .r1, .r2, .r3, .r4, .r5, .r6 };
            const wo_slots = [_]Wave2bArg{ .w0, .w1, .w2, .w3, .w4, .w5, .w6 };
            std.debug.assert(ro.len >= 1 and ro.len <= ro_slots.len);
            std.debug.assert(wo.len <= wo_slots.len);
            for (ro, 0..) |t, i| facts.set(ro_slots[i], t.facts());
            for (wo, 0..) |t, i| facts.set(wo_slots[i], t.facts());
            if (rw0) |t| facts.set(.rw0, t.facts());
            return qs.op_contract.validate(&wave_contract, id, &facts, {});
        }

        fn compileGraph(ctx: *qs.Context, id: GraphId) qs.Error!qs.Pipeline {
            return ctx.pipelines.getOrCompileBundle(ctx.dev, bundleFor(id));
        }

        /// Precompile all 23 Wave 2B KGDAG pipelines into `ctx.pipelines`.
        pub fn precompileAll(ctx: *qs.Context) qs.Error!void {
            for (std.enums.values(GraphId)) |id| {
                _ = try compileGraph(ctx, id);
            }
        }

        // ── Family 4: Split / Norm / RoPE / MLA-Pack (11 graphs) ─────────────

        pub fn encodeDs41SplitKv(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            kv_a: qs.Tensor,
            c_kv_raw: qs.Tensor,
            k_pe_raw: qs.Tensor,
            m_rows: u32,
            kvr: u32,
            dr: u32,
            in_stride: u32,
        ) qs.Error!void {
            const v = try validate.ds41SplitKv(kv_a, c_kv_raw, k_pe_raw, m_rows, kvr, dr, in_stride);
            const ticket = (try validateGraph(.ds41_split_kv, &.{kv_a}, &.{ c_kv_raw, k_pe_raw }, null)).ticket();
            const root = w2b.graph_wave2_ds41_split_kv.single;
            const pso = try compileGraph(ctx, .ds41_split_kv);
            const p: w2b.Wave2Ds41SplitKvParams = .{
                .dim0 = m_rows,
                .dim1 = 1,
                .dim2 = v.dk,
                .in_stride = in_stride,
                .src_kvr = kvr,
                .pe_off = v.pe_off,
                .dst_kvr = kvr,
                .dst_dr = dr,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(kv_a, bufSlot(root, "kv_a"));
            try enc.setTensor(c_kv_raw, bufSlot(root, "c_kv_raw"));
            try enc.setTensor(k_pe_raw, bufSlot(root, "k_pe_raw"));
            try enc.setValue(w2b.Wave2Ds41SplitKvParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(v.total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeDs41PackQMla(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            q_absorb: qs.Tensor,
            q_pe: qs.Tensor,
            q_mla: qs.Tensor,
            h_cnt: u32,
            l_b: u32,
            src_row_off: u32,
            kvr: u32,
            dr: u32,
        ) qs.Error!void {
            const v = try validate.ds41PackQMla(q_absorb, q_pe, q_mla, h_cnt, l_b, src_row_off, kvr, dr);
            const ticket = (try validateGraph(.ds41_pack_q_mla, &.{ q_absorb, q_pe }, &.{q_mla}, null)).ticket();
            const root = w2b.graph_wave2_ds41_pack_q_mla.single;
            const pso = try compileGraph(ctx, .ds41_pack_q_mla);
            const p: w2b.Wave2Ds41PackQMlaParams = .{
                .dim0 = h_cnt,
                .dim1 = l_b,
                .dim2 = v.dk,
                .src_row_off = src_row_off,
                .kvr = kvr,
                .dr = dr,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(q_absorb, bufSlot(root, "q_absorb"));
            try enc.setTensorReadOnly(q_pe, bufSlot(root, "q_pe"));
            try enc.setTensor(q_mla, bufSlot(root, "dst_buf"));
            try enc.setValue(w2b.Wave2Ds41PackQMlaParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(v.total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeDs41PackKvMla(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            src_kv: qs.Tensor,
            src_pe: qs.Tensor,
            k_mla: qs.Tensor,
            v_mla: qs.Tensor,
            kv_len: u32,
            kvr: u32,
            dr: u32,
        ) qs.Error!void {
            const v = try validate.ds41PackKvMla(src_kv, src_pe, k_mla, v_mla, kv_len, kvr, dr);
            const ticket = (try validateGraph(.ds41_pack_kv_mla, &.{ src_kv, src_pe }, &.{ k_mla, v_mla }, null)).ticket();
            const root = w2b.graph_wave2_ds41_pack_kv_mla.single;
            const pso = try compileGraph(ctx, .ds41_pack_kv_mla);
            const p: w2b.Wave2Ds41PackKvMlaParams = .{
                .dim0 = kv_len,
                .dim1 = 1,
                .dim2 = v.dk,
                .kvr = kvr,
                .dr = dr,
                .v_kvr = kvr,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(src_kv, bufSlot(root, "src_kv"));
            try enc.setTensorReadOnly(src_pe, bufSlot(root, "src_pe"));
            try enc.setTensor(k_mla, bufSlot(root, "k_mla"));
            try enc.setTensor(v_mla, bufSlot(root, "v_mla"));
            try enc.setValue(w2b.Wave2Ds41PackKvMlaParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(v.total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeDs41UnpackOMla(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            o_mla: qs.Tensor,
            o_lat: qs.Tensor,
            h_cnt: u32,
            l_b: u32,
            dst_row_off: u32,
            kvr: u32,
            dk_mla: u32,
        ) qs.Error!void {
            const total = try validate.ds41UnpackOMla(o_mla, o_lat, h_cnt, l_b, dst_row_off, kvr, dk_mla);
            const ticket = (try validateGraph(.ds41_unpack_o_mla, &.{o_mla}, &.{o_lat}, null)).ticket();
            const root = w2b.graph_wave2_ds41_unpack_o_mla.single;
            const pso = try compileGraph(ctx, .ds41_unpack_o_mla);
            const p: w2b.Wave2Ds41UnpackOMlaParams = .{
                .dim0 = h_cnt,
                .dim1 = l_b,
                .dim2 = kvr,
                .dk_mla = dk_mla,
                .dst_row_off = dst_row_off,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(o_mla, bufSlot(root, "o_mla"));
            try enc.setTensor(o_lat, bufSlot(root, "o_lat"));
            try enc.setValue(w2b.Wave2Ds41UnpackOMlaParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeAttnGateMulH256RotBf16(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            attn_out: qs.Tensor,
            gate_in: qs.Tensor,
            x_rot_out: qs.Tensor,
            h_cnt: u32,
            m_rows: u32,
        ) qs.Error!void {
            const k_dim = try validate.attnGateMulH256RotBf16(attn_out, gate_in, x_rot_out, h_cnt, m_rows);
            const ticket = (try validateGraph(.attn_gate_mul_h256_rot_bf16, &.{ attn_out, gate_in }, &.{x_rot_out}, null)).ticket();
            const root = w2b.graph_wave2_attn_gate_mul_h256_rot_bf16.single;
            const pso = try compileGraph(ctx, .attn_gate_mul_h256_rot_bf16);
            const p: w2b.Wave2AttnGateMulH256RotBf16Params = .{
                .dim0 = m_rows,
                .dim1 = h_cnt,
                .dim2 = k_dim,
                .eps = 0.0,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(attn_out, bufSlot(root, "attn_out"));
            try enc.setTensorReadOnly(gate_in, bufSlot(root, "gate_in"));
            try enc.setTensor(x_rot_out, bufSlot(root, "x_rot_out"));
            try enc.setValue(w2b.Wave2AttnGateMulH256RotBf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ h_cnt, m_rows, 1 }, .{ 32, 1, 1 });
        }

        pub fn encodeQsaSplitIdxQk(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            idx_qk: qs.Tensor,
            q_norm: qs.Tensor,
            k_norm: qs.Tensor,
            q_idx_bhsd: qs.Tensor,
            k_idx_bhsd: qs.Tensor,
            s_len: u32,
            h_idx: u32,
            d_idx: u32,
            eps: f32,
        ) qs.Error!void {
            const tot_h = try validate.qsaSplitIdxQk(idx_qk, q_norm, k_norm, q_idx_bhsd, k_idx_bhsd, s_len, h_idx, d_idx, eps);
            const ticket = (try validateGraph(.qsa_split_idx_qk, &.{ idx_qk, q_norm, k_norm }, &.{ q_idx_bhsd, k_idx_bhsd }, null)).ticket();
            const root = w2b.graph_wave2_qsa_split_idx_qk.single;
            const pso = try compileGraph(ctx, .qsa_split_idx_qk);
            const p: w2b.Wave2QsaSplitIdxQkParams = .{ .dim0 = tot_h, .dim1 = s_len, .dim2 = d_idx, .eps = eps };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(idx_qk, bufSlot(root, "idx_qk"));
            try enc.setTensorReadOnly(q_norm, bufSlot(root, "q_norm"));
            try enc.setTensorReadOnly(k_norm, bufSlot(root, "k_norm"));
            try enc.setTensor(q_idx_bhsd, bufSlot(root, "q_idx_bhsd"));
            try enc.setTensor(k_idx_bhsd, bufSlot(root, "k_idx_bhsd"));
            try enc.setValue(w2b.Wave2QsaSplitIdxQkParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ tot_h, s_len, 1 }, .{ 32, 1, 1 });
        }

        pub fn encodeQsaSplitQGateNorm(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            q_proj: qs.Tensor,
            q_norm: qs.Tensor,
            q_bhsd: qs.Tensor,
            gate_out: qs.Tensor,
            s_len: u32,
            hq: u32,
            d_head: u32,
            eps: f32,
        ) qs.Error!void {
            try validate.qsaSplitQGateNorm(q_proj, q_norm, q_bhsd, gate_out, s_len, hq, d_head, eps);
            const ticket = (try validateGraph(.qsa_split_q_gate_norm, &.{ q_proj, q_norm }, &.{ q_bhsd, gate_out }, null)).ticket();
            const root = w2b.graph_wave2_qsa_split_q_gate_norm.single;
            const pso = try compileGraph(ctx, .qsa_split_q_gate_norm);
            const p: w2b.Wave2QsaSplitQGateNormParams = .{ .dim0 = hq, .dim1 = s_len, .dim2 = d_head, .eps = eps };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(q_proj, bufSlot(root, "q_proj"));
            try enc.setTensorReadOnly(q_norm, bufSlot(root, "q_norm"));
            try enc.setTensor(q_bhsd, bufSlot(root, "q_bhsd"));
            try enc.setTensor(gate_out, bufSlot(root, "gate_out"));
            try enc.setValue(w2b.Wave2QsaSplitQGateNormParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ hq, s_len, 1 }, .{ 32, 1, 1 });
        }

        pub fn encodeGdnHfSplitQkNormV(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            conv_out: qs.Tensor,
            q_out: qs.Tensor,
            k_out: qs.Tensor,
            v_out: qs.Tensor,
            s_len: u32,
            hk: u32,
            hv: u32,
            dk: u32,
            dv: u32,
            eps: f32,
        ) qs.Error!void {
            const tot_heads = try validate.gdnHfSplitQkNormV(conv_out, q_out, k_out, v_out, s_len, hk, hv, dk, dv, eps);
            const ticket = (try validateGraph(.gdn_hf_split_qk_norm_v, &.{conv_out}, &.{ q_out, k_out, v_out }, null)).ticket();
            const root = w2b.graph_wave2_gdn_hf_split_qk_norm_v.single;
            const pso = try compileGraph(ctx, .gdn_hf_split_qk_norm_v);
            const p: w2b.Wave2GdnHfSplitQkNormVParams = .{
                .s_len = s_len,
                .hk = hk,
                .hv = hv,
                .dk = dk,
                .dv = dv,
                .eps = eps,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(conv_out, bufSlot(root, "conv_out"));
            try enc.setTensor(q_out, bufSlot(root, "q_out"));
            try enc.setTensor(k_out, bufSlot(root, "k_out"));
            try enc.setTensor(v_out, bufSlot(root, "v_out"));
            try enc.setValue(w2b.Wave2GdnHfSplitQkNormVParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ tot_heads, s_len, 1 }, .{ 32, 1, 1 });
        }

        pub fn encodePleHfGateNorm(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            key_raw: qs.Tensor,
            val_in: qs.Tensor,
            stream_in: qs.Tensor,
            norm_key: qs.Tensor,
            norm_query: qs.Tensor,
            norm_conv: qs.Tensor,
            gv_out: qs.Tensor,
            gvn_out: qs.Tensor,
            s_len: u32,
            hc: u32,
            hidden: u32,
            eps: f32,
        ) qs.Error!void {
            try validate.pleHfGateNorm(key_raw, val_in, stream_in, norm_key, norm_query, norm_conv, gv_out, gvn_out, s_len, hc, hidden, eps);
            const ticket = (try validateGraph(.ple_hf_gate_norm, &.{ key_raw, val_in, stream_in, norm_key, norm_query, norm_conv }, &.{ gv_out, gvn_out }, null)).ticket();
            const root = w2b.graph_wave2_ple_hf_gate_norm.single;
            const pso = try compileGraph(ctx, .ple_hf_gate_norm);
            const p: w2b.Wave2PleHfGateNormParams = .{ .dim0 = hc, .dim1 = s_len, .dim2 = hidden, .eps = eps };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(key_raw, bufSlot(root, "key_raw"));
            try enc.setTensorReadOnly(val_in, bufSlot(root, "val_in"));
            try enc.setTensorReadOnly(stream_in, bufSlot(root, "stream_in"));
            try enc.setTensorReadOnly(norm_key, bufSlot(root, "norm_key"));
            try enc.setTensorReadOnly(norm_query, bufSlot(root, "norm_query"));
            try enc.setTensorReadOnly(norm_conv, bufSlot(root, "norm_conv"));
            try enc.setTensor(gv_out, bufSlot(root, "gv_out"));
            try enc.setTensor(gvn_out, bufSlot(root, "gvn_out"));
            try enc.setValue(w2b.Wave2PleHfGateNormParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ hc, s_len, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeDs41SplitQYarnRope(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            q_b: qs.Tensor,
            pos_ids: qs.Tensor,
            inv_freq: qs.Tensor,
            q_nope: qs.Tensor,
            q_pe: qs.Tensor,
            m_rows: u32,
            h_cnt: u32,
            dn: u32,
            dr: u32,
            dst_stride: u32,
        ) qs.Error!void {
            const x_dim = try validate.ds41SplitQYarnRope(q_b, pos_ids, inv_freq, q_nope, q_pe, m_rows, h_cnt, dn, dr, dst_stride);
            const ticket = (try validateGraph(.ds41_split_q_yarn_rope, &.{ pos_ids, inv_freq, q_b }, &.{ q_nope, q_pe }, null)).ticket();
            const root = w2b.graph_wave2_ds41_split_q_yarn_rope.single;
            const pso = try compileGraph(ctx, .ds41_split_q_yarn_rope);
            const p: w2b.Wave2Ds41SplitQYarnRopeParams = .{
                .m_rows = m_rows,
                .n_heads = h_cnt,
                .dn = dn,
                .dr = dr,
                .dst_stride = dst_stride,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(pos_ids, bufSlot(root, "pos_ids"));
            try enc.setTensorReadOnly(inv_freq, bufSlot(root, "inv_freq"));
            try enc.setTensorReadOnly(q_b, bufSlot(root, "q_b"));
            try enc.setTensor(q_nope, bufSlot(root, "q_nope"));
            try enc.setTensor(q_pe, bufSlot(root, "q_pe"));
            try enc.setValue(w2b.Wave2Ds41SplitQYarnRopeParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(x_dim, 64), h_cnt, m_rows }, .{ 64, 1, 1 });
        }

        pub fn encodeDs41YarnRope1h(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            src: qs.Tensor,
            pos_ids: qs.Tensor,
            inv_freq: qs.Tensor,
            dst: qs.Tensor,
            m_rows: u32,
            dr: u32,
        ) qs.Error!void {
            const half_dr = try validate.ds41YarnRope1h(src, pos_ids, inv_freq, dst, m_rows, dr);
            const ticket = (try validateGraph(.ds41_yarn_rope_1h, &.{ src, pos_ids, inv_freq }, &.{}, dst)).ticket();
            const root = w2b.graph_wave2_ds41_yarn_rope_1h.single;
            const pso = try compileGraph(ctx, .ds41_yarn_rope_1h);
            const p: w2b.Wave2Ds41YarnRope1hParams = .{
                .m_rows = m_rows,
                .n_heads = 1,
                .dn = 0,
                .dr = dr,
                .dst_stride = 0,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(pos_ids, bufSlot(root, "pos_ids"));
            try enc.setTensorReadOnly(inv_freq, bufSlot(root, "inv_freq"));
            try enc.setTensorReadOnly(src, bufSlot(root, "src_buf"));
            try enc.setTensor(dst, bufSlot(root, "dst_buf"));
            try enc.setValue(w2b.Wave2Ds41YarnRope1hParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(half_dr, 64), 1, m_rows }, .{ 64, 1, 1 });
        }

        // ── Family 5: MoE Router / CSR / Scatter / Grouped-Linear / Weighted Gather-Reduce (5 graphs) ─

        pub fn encodeQ4MoeTopkCsrPack(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            probs: qs.Tensor,
            expert_offsets: qs.Tensor,
            token_indices: qs.Tensor,
            down_token_indices: qs.Tensor,
            scatter_indices: qs.Tensor,
            route_weights: qs.Tensor,
            tok_sorted_slots: qs.Tensor,
            tok_route_weights: qs.Tensor,
            m_rows: u32,
            num_experts: u32,
            top_k: u32,
        ) qs.Error!void {
            try validate.q4MoeTopkCsrPack(
                probs,
                expert_offsets,
                token_indices,
                down_token_indices,
                scatter_indices,
                route_weights,
                tok_sorted_slots,
                tok_route_weights,
                m_rows,
                num_experts,
                top_k,
            );
            const ticket = (try validateGraph(.q4_moe_topk_csr_pack, &.{probs}, &.{
                expert_offsets,
                token_indices,
                down_token_indices,
                scatter_indices,
                route_weights,
                tok_sorted_slots,
                tok_route_weights,
            }, null)).ticket();
            const root = w2b.graph_wave2_q4_moe_topk_csr_pack.single;
            const pso = try compileGraph(ctx, .q4_moe_topk_csr_pack);
            const p: w2b.Wave2Q4MoeTopkCsrPackParams = .{
                .m_rows = m_rows,
                .num_experts = num_experts,
                .top_k = top_k,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(probs, bufSlot(root, "probs"));
            try enc.setTensor(expert_offsets, bufSlot(root, "expert_offsets"));
            try enc.setTensor(token_indices, bufSlot(root, "token_indices"));
            try enc.setTensor(down_token_indices, bufSlot(root, "id_indices"));
            try enc.setTensor(scatter_indices, bufSlot(root, "scatter_indices"));
            try enc.setTensor(route_weights, bufSlot(root, "route_weights"));
            try enc.setTensor(tok_sorted_slots, bufSlot(root, "tok_sorted_slots"));
            try enc.setTensor(tok_route_weights, bufSlot(root, "tok_route_weights"));
            try enc.setValue(w2b.Wave2Q4MoeTopkCsrPackParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        }

        pub fn encodeDs41MoeRouterCsr(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            router_bf16: qs.Tensor,
            router_bias: qs.Tensor,
            expert_offsets: qs.Tensor,
            token_indices: qs.Tensor,
            id_indices: qs.Tensor,
            scatter_indices: qs.Tensor,
            route_weights: qs.Tensor,
            tok_sorted_slots: qs.Tensor,
            tok_route_weights: qs.Tensor,
            m_rows: u32,
            num_experts: u32,
            top_k: u32,
            n_group: u32,
            topk_group: u32,
            scoring_func: u32,
            has_bias: bool,
            norm_topk_prob: bool,
            routed_scaling_factor: f32,
        ) qs.Error!void {
            try validate.ds41MoeRouterCsr(
                router_bf16,
                router_bias,
                expert_offsets,
                token_indices,
                id_indices,
                scatter_indices,
                route_weights,
                tok_sorted_slots,
                tok_route_weights,
                m_rows,
                num_experts,
                top_k,
                n_group,
                topk_group,
                scoring_func,
                has_bias,
                routed_scaling_factor,
            );
            const ro_bufs: []const qs.Tensor = if (has_bias) &.{ router_bf16, router_bias } else &.{router_bf16};
            const ticket = (try validateGraph(.ds41_moe_router_csr, ro_bufs, &.{
                expert_offsets,
                token_indices,
                id_indices,
                scatter_indices,
                route_weights,
                tok_sorted_slots,
                tok_route_weights,
            }, null)).ticket();
            const root = w2b.graph_wave2_ds41_moe_router_csr.single;
            const pso = try compileGraph(ctx, .ds41_moe_router_csr);
            const p: w2b.Wave2Ds41MoeRouterCsrParams = .{
                .m_rows = m_rows,
                .num_experts = num_experts,
                .top_k = top_k,
                .n_group = n_group,
                .topk_group = topk_group,
                .scoring_func = scoring_func,
                .norm_topk_prob = if (norm_topk_prob) 1 else 0,
                .routed_scaling_factor = routed_scaling_factor,
                .scoring_mode = scoring_func,
                .has_bias = if (has_bias) 1 else 0,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(router_bf16, bufSlot(root, "router_bf16"));
            try enc.setTensorReadOnly(router_bias, bufSlot(root, "router_bias"));
            try enc.setTensor(expert_offsets, bufSlot(root, "expert_offsets"));
            try enc.setTensor(token_indices, bufSlot(root, "token_indices"));
            try enc.setTensor(id_indices, bufSlot(root, "id_indices"));
            try enc.setTensor(scatter_indices, bufSlot(root, "scatter_indices"));
            try enc.setTensor(route_weights, bufSlot(root, "route_weights"));
            try enc.setTensor(tok_sorted_slots, bufSlot(root, "tok_sorted_slots"));
            try enc.setTensor(tok_route_weights, bufSlot(root, "tok_route_weights"));
            try enc.setValue(w2b.Wave2Ds41MoeRouterCsrParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        }

        pub fn encodeDs41WeightedScatterAdd(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            down_grp: qs.Tensor,
            scatter_indices: qs.Tensor,
            route_weights: qs.Tensor,
            out_f32: qs.Tensor,
            m_rows: u32,
            d_dim: u32,
            total_assign: u32,
        ) qs.Error!void {
            try validate.ds41WeightedScatterAdd(down_grp, scatter_indices, route_weights, out_f32, m_rows, d_dim, total_assign);
            const ticket = (try validateGraph(.ds41_weighted_scatter_add, &.{ scatter_indices, route_weights, down_grp }, &.{out_f32}, null)).ticket();
            const root = w2b.graph_wave2_ds41_weighted_scatter_add.single;
            const pso = try compileGraph(ctx, .ds41_weighted_scatter_add);
            const p: w2b.Wave2Ds41WeightedScatterAddParams = .{
                .m_rows = m_rows,
                .d_dim = d_dim,
                .total_assign = total_assign,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(scatter_indices, bufSlot(root, "scatter_indices"));
            try enc.setTensorReadOnly(route_weights, bufSlot(root, "route_weights"));
            try enc.setTensorReadOnly(down_grp, bufSlot(root, "down_grp"));
            try enc.setTensor(out_f32, bufSlot(root, "out_f32"));
            try enc.setValue(w2b.Wave2Ds41WeightedScatterAddParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(d_dim, 256), m_rows, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeDs41GroupedWoa(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            o_heads: qs.Tensor,
            wo_a: qs.Tensor,
            o_lora: qs.Tensor,
            m_rows: u32,
            og: u32,
            ol: u32,
            group_in: u32,
        ) qs.Error!void {
            try validate.ds41GroupedWoa(o_heads, wo_a, o_lora, m_rows, og, ol, group_in);
            const ticket = (try validateGraph(.ds41_grouped_woa, &.{ o_heads, wo_a }, &.{o_lora}, null)).ticket();
            const root = w2b.graph_wave2_ds41_grouped_woa.single;
            const pso = try compileGraph(ctx, .ds41_grouped_woa);
            const p: w2b.Wave2Ds41GroupedWoaParams = .{
                .m_rows = m_rows,
                .og = og,
                .ol = ol,
                .group_in = group_in,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(o_heads, bufSlot(root, "o_heads"));
            try enc.setTensorReadOnly(wo_a, bufSlot(root, "wo_a"));
            try enc.setTensor(o_lora, bufSlot(root, "o_lora"));
            try enc.setValue(w2b.Wave2Ds41GroupedWoaParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ol, og, m_rows }, .{ 32, 1, 1 });
        }

        pub fn encodeMoeWeightedGatherReduce(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            moe_down_out: qs.Tensor,
            tok_sorted_slots: qs.Tensor,
            tok_route_weights: qs.Tensor,
            out_bf16: qs.Tensor,
            m_rows: u32,
            d_dim: u32,
            top_k: u32,
            total_assign: u32,
        ) qs.Error!void {
            try validate.moeWeightedGatherReduce(moe_down_out, tok_sorted_slots, tok_route_weights, out_bf16, m_rows, d_dim, top_k, total_assign);
            const ticket = (try validateGraph(.moe_weighted_gather_reduce, &.{ tok_sorted_slots, tok_route_weights, moe_down_out }, &.{out_bf16}, null)).ticket();
            const root = w2b.graph_wave2_moe_weighted_gather_reduce.single;
            const pso = try compileGraph(ctx, .moe_weighted_gather_reduce);
            const p: w2b.Wave2MoeWeightedGatherReduceParams = .{
                .m_rows = m_rows,
                .d_dim = d_dim,
                .top_k = top_k,
                .total_assign = total_assign,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(tok_sorted_slots, bufSlot(root, "tok_sorted_slots"));
            try enc.setTensorReadOnly(tok_route_weights, bufSlot(root, "tok_route_weights"));
            try enc.setTensorReadOnly(moe_down_out, bufSlot(root, "moe_down_out"));
            try enc.setTensor(out_bf16, bufSlot(root, "out_bf16"));
            try enc.setValue(w2b.Wave2MoeWeightedGatherReduceParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(d_dim, 256), m_rows, 1 }, .{ 256, 1, 1 });
        }

        // ── Family 6: Seq Conv / Block-Pool / Attention (6 graphs) ───────────

        pub fn encodeGdnCausalConv1dSilu(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            qkv_in: qs.Tensor,
            prev_state: qs.Tensor,
            conv_w: qs.Tensor,
            conv_out: qs.Tensor,
            next_state: qs.Tensor,
            s_len: u32,
            conv_dim: u32,
            k_conv: u32,
            has_prev: bool,
        ) qs.Error!void {
            const state_len = try validate.gdnCausalConv1dSilu(qkv_in, prev_state, conv_w, conv_out, next_state, s_len, conv_dim, k_conv, has_prev);
            const ro_bufs: []const qs.Tensor = if (has_prev) &.{ qkv_in, prev_state, conv_w } else &.{ qkv_in, conv_w };
            const ticket = (try validateGraph(.gdn_causal_conv1d_silu, ro_bufs, &.{ conv_out, next_state }, null)).ticket();
            const root = w2b.graph_wave2_gdn_causal_conv1d_silu.single;
            const pso = try compileGraph(ctx, .gdn_causal_conv1d_silu);
            const p: w2b.Wave2GdnCausalConv1dSiluParams = .{
                .s_len = s_len,
                .conv_dim = conv_dim,
                .k_conv = k_conv,
                .has_prev = if (has_prev) 1 else 0,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(qkv_in, bufSlot(root, "qkv_in"));
            try enc.setTensorReadOnly(prev_state, bufSlot(root, "prev_state"));
            try enc.setTensorReadOnly(conv_w, bufSlot(root, "conv_w"));
            try enc.setTensor(conv_out, bufSlot(root, "conv_out"));
            try enc.setTensor(next_state, bufSlot(root, "next_state"));
            try enc.setValue(w2b.Wave2GdnCausalConv1dSiluParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(conv_dim, 128), @max(s_len, state_len), 1 }, .{ 128, 1, 1 });
        }

        pub fn encodeQsaMeanPool(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            raw_k: qs.Tensor,
            pool_k: qs.Tensor,
            kv_len: u32,
            blk_size: u32,
            d_idx: u32,
            b_start: u32,
            nb: u32,
        ) qs.Error!void {
            const total = try validate.qsaMeanPool(raw_k, pool_k, kv_len, blk_size, d_idx, b_start, nb);
            const ticket = (try validateGraph(.qsa_mean_pool, &.{raw_k}, &.{pool_k}, null)).ticket();
            const root = w2b.graph_wave2_qsa_mean_pool.single;
            const pso = try compileGraph(ctx, .qsa_mean_pool);
            const p: w2b.Wave2QsaMeanPoolParams = .{
                .kv_len = kv_len,
                .blk_size = blk_size,
                .d_idx = d_idx,
                .b_start = b_start,
                .nb = nb,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(raw_k, bufSlot(root, "raw_in"));
            try enc.setTensor(pool_k, bufSlot(root, "pool_out"));
            try enc.setValue(w2b.Wave2QsaMeanPoolParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeDs41Compress2xMean(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            raw_in: qs.Tensor,
            comp_out: qs.Tensor,
            g_start: u32,
            g_end: u32,
            dim: u32,
        ) qs.Error!void {
            const total = try validate.ds41Compress2xMean(raw_in, comp_out, g_start, g_end, dim);
            const ticket = (try validateGraph(.ds41_compress2x_mean, &.{raw_in}, &.{comp_out}, null)).ticket();
            const root = w2b.graph_wave2_ds41_compress2x_mean.single;
            const pso = try compileGraph(ctx, .ds41_compress2x_mean);
            const p: w2b.Wave2Ds41Compress2xMeanParams = .{ .g_start = g_start, .g_end = g_end, .dim = dim };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(raw_in, bufSlot(root, "raw_in"));
            try enc.setTensor(comp_out, bufSlot(root, "comp_out"));
            try enc.setValue(w2b.Wave2Ds41Compress2xMeanParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeDs41Compress2xKv(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            raw_kv: qs.Tensor,
            raw_gate: qs.Tensor,
            raw_pe: qs.Tensor,
            comp_norm: qs.Tensor,
            comp_kv: qs.Tensor,
            comp_pe: qs.Tensor,
            g_start: u32,
            g_end: u32,
            kvr: u32,
            dr: u32,
            has_gate: bool,
            eps: f32,
        ) qs.Error!void {
            try validate.ds41Compress2xKv(raw_kv, raw_gate, raw_pe, comp_norm, comp_kv, comp_pe, g_start, g_end, kvr, dr, has_gate, eps);
            const ro_bufs: []const qs.Tensor = if (has_gate)
                &.{ raw_kv, raw_gate, raw_pe, comp_norm }
            else
                &.{ raw_kv, raw_pe, comp_norm };
            const ticket = (try validateGraph(.ds41_compress2x_kv, ro_bufs, &.{ comp_kv, comp_pe }, null)).ticket();
            const root = w2b.graph_wave2_ds41_compress2x_kv.single;
            const pso = try compileGraph(ctx, .ds41_compress2x_kv);
            const p: w2b.Wave2Ds41Compress2xKvParams = .{
                .g_start = g_start,
                .g_end = g_end,
                .kvr = kvr,
                .dr = dr,
                .eps = eps,
                .has_gate = if (has_gate) 1 else 0,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(raw_kv, bufSlot(root, "raw_kv"));
            try enc.setTensorReadOnly(raw_gate, bufSlot(root, "raw_gate"));
            try enc.setTensorReadOnly(raw_pe, bufSlot(root, "raw_pe"));
            try enc.setTensorReadOnly(comp_norm, bufSlot(root, "comp_norm"));
            try enc.setTensor(comp_kv, bufSlot(root, "comp_kv"));
            try enc.setTensor(comp_pe, bufSlot(root, "comp_pe"));
            try enc.setValue(w2b.Wave2Ds41Compress2xKvParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ g_end - g_start, 1, 1 }, .{ 32, 1, 1 });
        }

        pub fn encodeQ4MaskedSdpaBf16(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            q_buf: qs.Tensor,
            k_buf: qs.Tensor,
            v_buf: qs.Tensor,
            mask_buf: qs.Tensor,
            out_buf: qs.Tensor,
            hq: u32,
            hkv: u32,
            sq: u32,
            sk: u32,
            d_head: u32,
            scale: f32,
        ) qs.Error!void {
            try validate.q4MaskedSdpaBf16(q_buf, k_buf, v_buf, mask_buf, out_buf, hq, hkv, sq, sk, d_head, scale);
            const ticket = (try validateGraph(.q4_masked_sdpa_bf16, &.{ q_buf, k_buf, v_buf, mask_buf }, &.{out_buf}, null)).ticket();
            const root = w2b.graph_wave2_q4_masked_sdpa_bf16.single;
            const pso = try compileGraph(ctx, .q4_masked_sdpa_bf16);
            const p: w2b.Wave2Q4MaskedSdpaBf16Params = .{
                .hq = hq,
                .hkv = hkv,
                .sq = sq,
                .sk = sk,
                .d_head = d_head,
                .scale = scale,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(q_buf, bufSlot(root, "q_buf"));
            try enc.setTensorReadOnly(k_buf, bufSlot(root, "k_buf"));
            try enc.setTensorReadOnly(v_buf, bufSlot(root, "v_buf"));
            try enc.setTensorReadOnly(mask_buf, bufSlot(root, "mask_buf"));
            try enc.setTensor(out_buf, bufSlot(root, "out_buf"));
            try enc.setValue(w2b.Wave2Q4MaskedSdpaBf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ sq, hq, 1 }, .{ 32, 1, 1 });
        }

        pub fn encodeDs41ChunkedMlaAttn(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            q_absorb: qs.Tensor,
            q_pe: qs.Tensor,
            src_kv: qs.Tensor,
            src_pe: qs.Tensor,
            raw_kv: qs.Tensor,
            raw_pe: qs.Tensor,
            topk_ids: qs.Tensor,
            o_lat: qs.Tensor,
            h_cnt: u32,
            l_b: u32,
            row_off: u32,
            pos_off: u32,
            kv_len: u32,
            kvr: u32,
            dr: u32,
            ktop: u32,
            use_topk: bool,
            ratio: u32,
            scale: f32,
        ) qs.Error!void {
            try validate.ds41ChunkedMlaAttn(
                q_absorb,
                q_pe,
                src_kv,
                src_pe,
                raw_kv,
                raw_pe,
                topk_ids,
                o_lat,
                h_cnt,
                l_b,
                row_off,
                pos_off,
                kv_len,
                kvr,
                dr,
                ktop,
                use_topk,
                ratio,
                scale,
            );
            var ro_arr: [7]qs.Tensor = undefined;
            var ro_n: usize = 0;
            if (use_topk) {
                ro_arr[ro_n] = topk_ids;
                ro_n += 1;
            }
            ro_arr[ro_n] = q_absorb;
            ro_n += 1;
            ro_arr[ro_n] = q_pe;
            ro_n += 1;
            ro_arr[ro_n] = src_kv;
            ro_n += 1;
            ro_arr[ro_n] = src_pe;
            ro_n += 1;
            const uses_raw = ratio == 2 and ((((pos_off + l_b - 1) & 1) == 0) or l_b > 1);
            if (uses_raw) {
                ro_arr[ro_n] = raw_kv;
                ro_n += 1;
                ro_arr[ro_n] = raw_pe;
                ro_n += 1;
            }
            const ticket = (try validateGraph(.ds41_chunked_mla_attn, ro_arr[0..ro_n], &.{o_lat}, null)).ticket();
            const root = w2b.graph_wave2_ds41_chunked_mla_attn.single;
            const pso = try compileGraph(ctx, .ds41_chunked_mla_attn);
            const p: w2b.Wave2Ds41ChunkedMlaAttnParams = .{
                .n_heads = h_cnt,
                .l_b = l_b,
                .row_off = row_off,
                .pos_off = pos_off,
                .kv_len = kv_len,
                .kvr = kvr,
                .dr = dr,
                .ktop = ktop,
                .use_topk = if (use_topk) 1 else 0,
                .ratio = ratio,
                .scale = scale,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(topk_ids, bufSlot(root, "topk_ids"));
            try enc.setTensorReadOnly(q_absorb, bufSlot(root, "q_absorb"));
            try enc.setTensorReadOnly(q_pe, bufSlot(root, "q_pe"));
            try enc.setTensorReadOnly(src_kv, bufSlot(root, "src_kv"));
            try enc.setTensorReadOnly(src_pe, bufSlot(root, "src_pe"));
            try enc.setTensorReadOnly(raw_kv, bufSlot(root, "raw_kv"));
            try enc.setTensorReadOnly(raw_pe, bufSlot(root, "raw_pe"));
            try enc.setTensor(o_lat, bufSlot(root, "o_lat"));
            try enc.setValue(w2b.Wave2Ds41ChunkedMlaAttnParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ l_b, h_cnt, 1 }, .{ 32, 1, 1 });
        }

        // ── Family 7: Table Gather & Quantized Lookup-Gate (1 graph) ─────────

        pub fn encodeDs41EngramHint4xlLookupGate(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            records: qs.Tensor,
            row_ids: qs.Tensor,
            x_in: qs.Tensor,
            qk_w: qs.Tensor,
            lut: qs.Tensor,
            out: qs.Tensor,
            l_rows: u32,
            hc: u32,
            d_dim: u32,
            n_slots: u32,
            table_rows: u32,
            width: u32,
            eps: f32,
        ) qs.Error!void {
            try validate.ds41EngramHint4xlLookupGate(
                records,
                row_ids,
                x_in,
                qk_w,
                lut,
                out,
                l_rows,
                hc,
                d_dim,
                n_slots,
                table_rows,
                width,
                eps,
            );
            const ticket = (try validateGraph(.ds41_engram_hint4xl_lookup_gate, &.{ row_ids, x_in, qk_w, records, lut }, &.{out}, null)).ticket();
            const root = w2b.graph_wave2_ds41_engram_hint4xl_lookup_gate.single;
            const pso = try compileGraph(ctx, .ds41_engram_hint4xl_lookup_gate);
            const p: w2b.Wave2Ds41EngramHint4xlLookupGateParams = .{
                .l_rows = l_rows,
                .hc = hc,
                .d_dim = d_dim,
                .n_slots = n_slots,
                .table_rows = table_rows,
                .width = width,
                .eps = eps,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(row_ids, bufSlot(root, "row_ids"));
            try enc.setTensorReadOnly(x_in, bufSlot(root, "x_in"));
            try enc.setTensorReadOnly(qk_w, bufSlot(root, "qk_w"));
            try enc.setTensorReadOnly(records, bufSlot(root, "records"));
            try enc.setTensorReadOnly(lut, bufSlot(root, "lut"));
            try enc.setTensor(out, bufSlot(root, "out_buf"));
            try enc.setValue(w2b.Wave2Ds41EngramHint4xlLookupGateParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ hc, l_rows, 1 }, .{ 256, 1, 1 });
        }
    };
}

test "wave2b_ops: fail-closed InvalidShape validation across Families 4-7 (PROBE-A, PROBE-B, all kernel limits)" {
    const mk = struct {
        fn t(addr: usize, dims: []const i32, dt: qs.DType) qs.Tensor {
            return qs.Tensor.initContiguous(@ptrFromInt(addr), 0, null, dims, dt) catch unreachable;
        }
    }.t;

    // ── Family 4 (StridedLayoutCore / RowNormQuantCore / RopeSplitCore) ──
    {
        const bf1024 = mk(0x10000, &.{1024}, .bfloat16);
        const bf256 = mk(0x11000, &.{256}, .bfloat16);
        const bf64 = mk(0x12000, &.{64}, .bfloat16);
        const u32_16 = mk(0x13000, &.{16}, .uint32);
        const f32_64 = mk(0x14000, &.{64}, .float32);

        _ = try validate.ds41SplitKv(bf1024, bf256, bf64, 4, 64, 16, 80);
        try std.testing.expectError(error.InvalidShape, validate.ds41SplitKv(bf1024, bf256, bf64, 4, 64, 16, 32)); // in_stride < kvr
        try std.testing.expectError(error.InvalidShape, validate.ds41SplitKv(bf1024, bf256, bf64, 4, 16, 32, 16)); // shared tail kvr < dr

        _ = try validate.ds41PackQMla(bf1024, bf256, bf1024, 2, 2, 1, 32, 16);
        try std.testing.expectError(error.InvalidShape, validate.ds41PackQMla(bf64, bf256, bf1024, 2, 2, 1, 32, 16));

        _ = try validate.ds41PackKvMla(bf256, bf64, bf1024, bf1024, 4, 64, 16);
        try std.testing.expectError(error.InvalidShape, validate.ds41PackKvMla(bf256, bf64, bf64, bf1024, 4, 64, 16));

        _ = try validate.ds41UnpackOMla(bf1024, bf1024, 2, 2, 1, 32, 48);
        try std.testing.expectError(error.InvalidShape, validate.ds41UnpackOMla(bf1024, bf1024, 2, 2, 1, 48, 32)); // dk_mla < kvr

        _ = try validate.attnGateMulH256RotBf16(bf1024, bf1024, bf1024, 2, 2);
        try std.testing.expectError(error.InvalidShape, validate.attnGateMulH256RotBf16(bf1024, bf1024, bf256, 2, 2));

        _ = try validate.qsaSplitIdxQk(bf1024, bf64, bf64, bf256, bf64, 2, 2, 32, 1e-6);
        try std.testing.expectError(error.InvalidShape, validate.qsaSplitIdxQk(bf64, bf64, bf64, bf256, bf64, 2, 2, 32, 1e-6));

        try validate.qsaSplitQGateNorm(bf1024, bf64, bf256, bf256, 2, 2, 32, 1e-6);
        try std.testing.expectError(error.InvalidShape, validate.qsaSplitQGateNorm(bf64, bf64, bf256, bf256, 2, 2, 32, 1e-6));

        _ = try validate.gdnHfSplitQkNormV(bf1024, bf256, bf256, bf256, 2, 2, 2, 16, 16, 1e-6);
        try std.testing.expectError(error.InvalidShape, validate.gdnHfSplitQkNormV(bf64, bf256, bf256, bf256, 2, 2, 2, 16, 16, 1e-6));

        try validate.pleHfGateNorm(bf256, bf64, bf256, bf256, bf256, bf256, bf256, bf256, 2, 4, 32, 1e-6);
        try std.testing.expectError(error.InvalidShape, validate.pleHfGateNorm(bf256, bf64, bf256, bf64, bf256, bf256, bf256, bf256, 2, 4, 32, 1e-6));

        // RopeSplitCore limits: even dr > 0, dst_stride >= dn, exact dtypes
        _ = try validate.ds41SplitQYarnRope(bf1024, u32_16, f32_64, bf1024, bf256, 2, 2, 32, 32, 48);
        try std.testing.expectError(error.InvalidShape, validate.ds41SplitQYarnRope(bf1024, u32_16, f32_64, bf1024, bf256, 2, 2, 32, 31, 48)); // odd dr
        try std.testing.expectError(error.InvalidShape, validate.ds41SplitQYarnRope(bf1024, u32_16, f32_64, bf1024, bf256, 2, 2, 48, 32, 32)); // dst_stride < dn
        try std.testing.expectError(error.InvalidShape, validate.ds41SplitQYarnRope(bf1024, f32_64, f32_64, bf1024, bf256, 2, 2, 32, 32, 48)); // wrong pos_ids dtype

        _ = try validate.ds41YarnRope1h(bf256, u32_16, f32_64, bf256, 4, 64);
        try std.testing.expectError(error.InvalidShape, validate.ds41YarnRope1h(bf256, u32_16, f32_64, bf256, 4, 63)); // odd dr
        try std.testing.expectError(error.InvalidShape, validate.ds41YarnRope1h(bf256, u32_16, f32_64, bf64, 4, 64)); // undersized dst
    }

    // ── Family 5 (MoeRouterScatterCore: PROBE-A & PROBE-B) ───────────────
    {
        const probs_ok = mk(0x20000, &.{ 4, 64 }, .bfloat16);
        const probs_520 = mk(0x20100, &.{ 4, 520 }, .bfloat16);
        const bias_64 = mk(0x20200, &.{64}, .float32);
        const eo_521 = mk(0x20300, &.{521}, .uint32);
        const u32_64 = mk(0x20400, &.{64}, .uint32);
        const f32_64 = mk(0x20500, &.{64}, .float32);
        const u32_4 = mk(0x20600, &.{4}, .uint32);
        const f32_4 = mk(0x20700, &.{4}, .float32);

        // PROBE-A turned around: E=520 (> 512), top_k=17 (> 16), top_k > E, E=0, u32 overflow
        try validate.q4MoeTopkCsrPack(probs_ok, eo_521, u32_64, u32_64, u32_64, f32_64, u32_64, f32_64, 4, 64, 4);
        try std.testing.expectError(error.InvalidShape, validate.q4MoeTopkCsrPack(probs_520, eo_521, u32_64, u32_64, u32_64, f32_64, u32_64, f32_64, 4, 520, 4));
        try std.testing.expectError(error.InvalidShape, validate.q4MoeTopkCsrPack(probs_ok, eo_521, u32_64, u32_64, u32_64, f32_64, u32_64, f32_64, 4, 64, 17));
        try std.testing.expectError(error.InvalidShape, validate.q4MoeTopkCsrPack(probs_ok, eo_521, u32_64, u32_64, u32_64, f32_64, u32_64, f32_64, 4, 4, 8));
        try std.testing.expectError(error.InvalidShape, validate.q4MoeTopkCsrPack(probs_ok, eo_521, u32_64, u32_64, u32_64, f32_64, u32_64, f32_64, 0x40000000, 64, 4)); // m_rows*top_k overflow
        try std.testing.expectError(error.InvalidShape, validate.q4MoeTopkCsrPack(probs_ok, eo_521, u32_64, u32_64, u32_64, f32_64, u32_4, f32_64, 4, 64, 4)); // undersized tok_sorted_slots

        // DS41 router group-mask limits (n_group > 64, E % n_group != 0, topk_group == 0, topk_group > n_group)
        try validate.ds41MoeRouterCsr(probs_ok, bias_64, eo_521, u32_64, u32_64, u32_64, f32_64, u32_64, f32_64, 4, 64, 4, 8, 4, 2, true, 1.0);
        try std.testing.expectError(error.InvalidShape, validate.ds41MoeRouterCsr(probs_520, bias_64, eo_521, u32_64, u32_64, u32_64, f32_64, u32_64, f32_64, 4, 520, 4, 8, 4, 0, false, 1.0));
        try std.testing.expectError(error.InvalidShape, validate.ds41MoeRouterCsr(probs_ok, bias_64, eo_521, u32_64, u32_64, u32_64, f32_64, u32_64, f32_64, 4, 64, 4, 65, 4, 0, true, 1.0));
        try std.testing.expectError(error.InvalidShape, validate.ds41MoeRouterCsr(probs_ok, bias_64, eo_521, u32_64, u32_64, u32_64, f32_64, u32_64, f32_64, 4, 64, 4, 6, 2, 0, true, 1.0)); // 64 % 6 != 0
        try std.testing.expectError(error.InvalidShape, validate.ds41MoeRouterCsr(probs_ok, bias_64, eo_521, u32_64, u32_64, u32_64, f32_64, u32_64, f32_64, 4, 64, 4, 8, 0, 0, true, 1.0)); // topk_group == 0
        try std.testing.expectError(error.InvalidShape, validate.ds41MoeRouterCsr(probs_ok, bias_64, eo_521, u32_64, u32_64, u32_64, f32_64, u32_64, f32_64, 4, 64, 4, 8, 9, 0, true, 1.0)); // topk_group > n_group
        try std.testing.expectError(error.InvalidShape, validate.ds41MoeRouterCsr(probs_ok, bias_64, eo_521, u32_64, u32_64, u32_64, f32_64, u32_64, f32_64, 4, 64, 4, 8, 4, 3, true, 1.0)); // invalid scoring_func

        // PROBE-B turned around: MoeWeightedGatherReduce undersized out / inputs / overflow / dtype
        const down_ok = mk(0x21000, &.{ 16, 64 }, .bfloat16);
        const down_small = mk(0x21100, &.{ 4, 64 }, .bfloat16);
        const out_ok = mk(0x21200, &.{ 4, 64 }, .bfloat16);
        const out_probe_b = mk(0x21300, &.{ 1, 64 }, .bfloat16);
        const out_wrong_dt = mk(0x21400, &.{ 4, 64 }, .float32);

        try validate.moeWeightedGatherReduce(down_ok, u32_64, f32_64, out_ok, 4, 64, 4, 16);
        try std.testing.expectError(error.InvalidShape, validate.moeWeightedGatherReduce(down_ok, u32_64, f32_64, out_probe_b, 4, 64, 4, 16)); // PROBE-B!
        try std.testing.expectError(error.InvalidShape, validate.moeWeightedGatherReduce(down_small, u32_64, f32_64, out_ok, 4, 64, 4, 16));
        try std.testing.expectError(error.InvalidShape, validate.moeWeightedGatherReduce(down_ok, u32_4, f32_64, out_ok, 4, 64, 4, 16));
        try std.testing.expectError(error.InvalidShape, validate.moeWeightedGatherReduce(down_ok, u32_64, f32_4, out_ok, 4, 64, 4, 16));
        try std.testing.expectError(error.InvalidShape, validate.moeWeightedGatherReduce(down_ok, u32_64, f32_64, out_wrong_dt, 4, 64, 4, 16));
        try std.testing.expectError(error.InvalidShape, validate.moeWeightedGatherReduce(down_ok, u32_64, f32_64, out_ok, 0x40000000, 64, 4, 16)); // m_rows*top_k overflow

        // Scatter-add & GroupedWoa
        try validate.ds41WeightedScatterAdd(down_ok, u32_64, f32_64, out_wrong_dt, 4, 64, 16);
        try std.testing.expectError(error.InvalidShape, validate.ds41WeightedScatterAdd(down_ok, u32_4, f32_64, out_wrong_dt, 4, 64, 16));
        try validate.ds41GroupedWoa(down_ok, down_ok, out_ok, 4, 2, 4, 32);
        try std.testing.expectError(error.InvalidShape, validate.ds41GroupedWoa(down_small, down_ok, out_ok, 4, 2, 4, 64));
    }

    // ── Family 6 (SeqPoolConvAttnCore limits) ────────────────────────────
    {
        const bf4096 = mk(0x30000, &.{4096}, .bfloat16);
        const bf256 = mk(0x31000, &.{256}, .bfloat16);
        const bf64 = mk(0x32000, &.{64}, .bfloat16);
        const u8_64 = mk(0x33000, &.{64}, .uint8);
        const i32_64 = mk(0x34000, &.{64}, .int32);

        // gdn_causal_conv1d_silu: k_conv in [2, 8]
        _ = try validate.gdnCausalConv1dSilu(bf256, bf256, bf4096, bf256, bf4096, 4, 64, 4, true);
        try std.testing.expectError(error.InvalidShape, validate.gdnCausalConv1dSilu(bf256, bf256, bf4096, bf256, bf4096, 4, 64, 9, true)); // k_conv > 8
        try std.testing.expectError(error.InvalidShape, validate.gdnCausalConv1dSilu(bf256, bf256, bf4096, bf256, bf4096, 4, 64, 1, true)); // k_conv < 2
        try std.testing.expectError(error.InvalidShape, validate.gdnCausalConv1dSilu(bf256, bf64, bf4096, bf256, bf4096, 4, 64, 4, true)); // prev_state undersized

        // qsa_mean_pool & compress2x
        _ = try validate.qsaMeanPool(bf4096, bf256, 16, 4, 32, 0, 4);
        try std.testing.expectError(error.InvalidShape, validate.qsaMeanPool(bf4096, bf256, 16, 0, 32, 0, 4)); // blk_size == 0
        try std.testing.expectError(error.InvalidShape, validate.qsaMeanPool(bf4096, bf256, 12, 4, 32, 0, 4)); // (nb-1)*blk_size=12 >= kv_len=12

        _ = try validate.ds41Compress2xMean(bf4096, bf256, 0, 4, 32);
        try std.testing.expectError(error.InvalidShape, validate.ds41Compress2xMean(bf64, bf256, 0, 4, 32)); // raw_in needs 2*4*32=256
        try std.testing.expectError(error.InvalidShape, validate.ds41Compress2xMean(bf4096, bf256, 4, 4, 32)); // g_end <= g_start

        try validate.ds41Compress2xKv(bf4096, bf4096, bf4096, bf64, bf256, bf256, 0, 4, 32, 16, true, 1e-6);
        try std.testing.expectError(error.InvalidShape, validate.ds41Compress2xKv(bf4096, bf64, bf4096, bf64, bf256, bf256, 0, 4, 32, 16, true, 1e-6)); // undersized raw_gate

        // q4_masked_sdpa_bf16: d_head in [32..256] multiple of 32, hq % hkv == 0
        const bf_big = mk(0x35000, &.{65536}, .bfloat16);
        try validate.q4MaskedSdpaBf16(bf_big, bf_big, bf_big, u8_64, bf_big, 4, 2, 4, 8, 128, 0.125);
        try std.testing.expectError(error.InvalidShape, validate.q4MaskedSdpaBf16(bf_big, bf_big, bf_big, u8_64, bf_big, 4, 2, 4, 8, 288, 0.125)); // d_per_lane = 9 > 8
        try std.testing.expectError(error.InvalidShape, validate.q4MaskedSdpaBf16(bf_big, bf_big, bf_big, u8_64, bf_big, 4, 2, 4, 8, 48, 0.125)); // not multiple of 32
        try std.testing.expectError(error.InvalidShape, validate.q4MaskedSdpaBf16(bf_big, bf_big, bf_big, u8_64, bf_big, 5, 2, 4, 8, 64, 0.125)); // hq % hkv != 0

        // ds41_chunked_mla_attn: kvr <= 512, dr <= 128, ratio in {1, 2}
        try validate.ds41ChunkedMlaAttn(bf_big, bf_big, bf_big, bf_big, bf_big, bf_big, i32_64, bf_big, 2, 4, 0, 0, 8, 256, 64, 4, true, 2, 0.125);
        try std.testing.expectError(error.InvalidShape, validate.ds41ChunkedMlaAttn(bf_big, bf_big, bf_big, bf_big, bf_big, bf_big, i32_64, bf_big, 2, 4, 0, 0, 8, 544, 64, 4, true, 2, 0.125)); // kvr > 512
        try std.testing.expectError(error.InvalidShape, validate.ds41ChunkedMlaAttn(bf_big, bf_big, bf_big, bf_big, bf_big, bf_big, i32_64, bf_big, 2, 4, 0, 0, 8, 256, 160, 4, true, 2, 0.125)); // dr > 128
        try std.testing.expectError(error.InvalidShape, validate.ds41ChunkedMlaAttn(bf_big, bf_big, bf_big, bf_big, bf_big, bf_big, i32_64, bf_big, 2, 4, 0, 0, 8, 256, 64, 4, true, 3, 0.125)); // invalid ratio
    }

    // ── Family 7 (TableLookupGateCore limits) ────────────────────────────
    {
        const rec_ok = mk(0x40000, &.{ 17 * 148 }, .uint8);
        const rec_small = mk(0x41000, &.{ 16 * 148 }, .uint8);
        const rids_ok = mk(0x42000, &.{ 4, 4 }, .uint32);
        const x_ok = mk(0x43000, &.{ 4, 4, 256 }, .bfloat16);
        const qkw_ok = mk(0x44000, &.{ 4, 256 }, .float32);
        const lut_ok = mk(0x45000, &.{4096}, .int8);
        const lut_small = mk(0x46000, &.{2048}, .int8);

        try validate.ds41EngramHint4xlLookupGate(rec_ok, rids_ok, x_ok, qkw_ok, lut_ok, x_ok, 4, 4, 256, 4, 17, 256, 1e-6);
        try std.testing.expectError(error.InvalidShape, validate.ds41EngramHint4xlLookupGate(rec_ok, rids_ok, x_ok, qkw_ok, lut_ok, x_ok, 4, 4, 256, 4, 17, 257, 1e-6)); // width > 256
        try std.testing.expectError(error.InvalidShape, validate.ds41EngramHint4xlLookupGate(rec_small, rids_ok, x_ok, qkw_ok, lut_ok, x_ok, 4, 4, 256, 4, 17, 256, 1e-6)); // undersized records
        try std.testing.expectError(error.InvalidShape, validate.ds41EngramHint4xlLookupGate(rec_ok, rids_ok, x_ok, qkw_ok, lut_small, x_ok, 4, 4, 256, 4, 17, 256, 1e-6)); // undersized lut
        try std.testing.expectError(error.InvalidShape, validate.ds41EngramHint4xlLookupGate(rec_ok, rids_ok, x_ok, x_ok, lut_ok, x_ok, 4, 4, 256, 4, 17, 256, 1e-6)); // wrong qk_w dtype
    }
}
