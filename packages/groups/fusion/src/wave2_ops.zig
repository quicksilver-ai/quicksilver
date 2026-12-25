// SPDX-License-Identifier: Apache-2.0
//! Wave 2A Typed Runtime Dispatcher + CPU Reference Oracles for Composable KGDAG Model Ops.
//!
//! Covers all 27 Wave 2A KGDAG graphs (replacing 30 of the 52 legacy `gpu_ops.zig` helpers across
//! Qwen4 and DeepSeek-V4.1) using zero standalone kernels:
//! - CBC `enc.setTensorReadOnly` / `enc.setTensor` / `enc.setValue` / `enc.dispatchThreadgroups`
//!   bindings derived strictly from `params.deriveRootAbiLayout(root, .metal)`.
//! - Exact IEEE-754 CPU reference oracles matching Metal/CUDA/HIP tree reduction & RNE semantics.
//! - Zero default field values on all public structs.

const std = @import("std");
const qs = @import("quicksilver");
const graphs = @import("graphs.zig");
const params = @import("params.zig");
const tree = @import("tree.zig");

const w2 = graphs.wave2;

fn ceilDivPos(a: u32, b: u32) u32 {
    return ((a - 1) / b) + 1;
}

pub fn checkedMulU32(a: u32, b: u32) qs.Error!u32 {
    return std.math.mul(u32, a, b) catch return qs.Error.InvalidShape;
}

pub fn checkedMul3U32(a: u32, b: u32, c: u32) qs.Error!u32 {
    return checkedMulU32(try checkedMulU32(a, b), c);
}

pub fn checkedAddU32(a: u32, b: u32) qs.Error!u32 {
    return std.math.add(u32, a, b) catch return qs.Error.InvalidShape;
}

pub fn checkedMulU64(a: u64, b: u64) qs.Error!u64 {
    return std.math.mul(u64, a, b) catch return qs.Error.InvalidShape;
}

pub fn checkedMul3U64(a: u64, b: u64, c: u64) qs.Error!u64 {
    return checkedMulU64(try checkedMulU64(a, b), c);
}

pub fn checkedAddU64(a: u64, b: u64) qs.Error!u64 {
    return std.math.add(u64, a, b) catch return qs.Error.InvalidShape;
}

/// Fail-closed tensor validation for Wave 2 dispatchers: verifies exact `dtype`,
/// row-contiguous layout, non-null backing storage (when `min_elems > 0`), and
/// overflow-safe element count `>= min_elems`. Returns `error.InvalidShape` on any mismatch.
pub fn checkTensor(t: qs.Tensor, expected_dtype: qs.DType, min_elems: u64) qs.Error!void {
    if (t.dtype != expected_dtype) return qs.Error.InvalidShape;
    const f = t.facts();
    const layout = qs.op_contract.layoutOf(f) catch return qs.Error.InvalidShape;
    if (layout != .row_contiguous) return qs.Error.InvalidShape;
    const elems = qs.op_contract.checkedElemCount(f) catch return qs.Error.InvalidShape;
    if (elems < min_elems) return qs.Error.InvalidShape;
    if (min_elems > 0 and t.mtlBuf() == null and t.inlinePtr() == null) return qs.Error.InvalidShape;
}

/// Fail-closed pre-dispatch validators for all 27 Wave 2A KGDAG model-op dispatchers.
pub const validate = struct {
    pub fn siluBf16(src: qs.Tensor, dst: qs.Tensor, count: u32, scale: f32) qs.Error!void {
        if (count == 0 or !std.math.isFinite(scale)) return qs.Error.InvalidShape;
        try checkTensor(src, .bfloat16, count);
        try checkTensor(dst, .bfloat16, count);
    }

    pub fn hcInjActBf16(raw_inj: qs.Tensor, inj_out: qs.Tensor, count: u32, scale: f32) qs.Error!void {
        if (count == 0 or !std.math.isFinite(scale)) return qs.Error.InvalidShape;
        try checkTensor(raw_inj, .bfloat16, count);
        try checkTensor(inj_out, .bfloat16, count);
    }

    pub fn swigluSplitBf16(gate_up: qs.Tensor, act_out: qs.Tensor, m_rows: u32, inter: u32) qs.Error!u32 {
        if (m_rows == 0 or inter == 0) return qs.Error.InvalidShape;
        const total = try checkedMulU32(m_rows, inter);
        const two_inter = try checkedMulU32(inter, 2);
        const gu_elems = try checkedMulU64(m_rows, two_inter);
        try checkTensor(gate_up, .bfloat16, gu_elems);
        try checkTensor(act_out, .bfloat16, total);
        return total;
    }

    pub fn clampedSwigluBf16(gate: qs.Tensor, up: qs.Tensor, out: qs.Tensor, count: u32, limit: f32) qs.Error!void {
        if (count == 0 or !std.math.isFinite(limit)) return qs.Error.InvalidShape;
        try checkTensor(gate, .bfloat16, count);
        try checkTensor(up, .bfloat16, count);
        try checkTensor(out, .bfloat16, count);
    }

    pub fn sharedExpertGateAddBf16(
        routed: qs.Tensor,
        shared_down: qs.Tensor,
        sg_logit: qs.Tensor,
        out: qs.Tensor,
        s_len: u32,
        hidden: u32,
    ) qs.Error!u32 {
        if (s_len == 0 or hidden == 0) return qs.Error.InvalidShape;
        const total = try checkedMulU32(s_len, hidden);
        try checkTensor(routed, .bfloat16, total);
        try checkTensor(shared_down, .bfloat16, total);
        try checkTensor(sg_logit, .bfloat16, s_len);
        try checkTensor(out, .bfloat16, total);
        return total;
    }

    pub fn broadcastRowScaleF32(s_row: qs.Tensor, s_blk: qs.Tensor, m_rows: u32, nb: u32) qs.Error!u32 {
        if (m_rows == 0 or nb == 0) return qs.Error.InvalidShape;
        const total = try checkedMulU32(m_rows, nb);
        try checkTensor(s_row, .float32, m_rows);
        try checkTensor(s_blk, .float32, total);
        return total;
    }

    pub fn broadcastRowBf16(src_row: qs.Tensor, dst: qs.Tensor, rows: u32, cols: u32) qs.Error!u32 {
        if (rows == 0 or cols == 0) return qs.Error.InvalidShape;
        const total = try checkedMulU32(rows, cols);
        try checkTensor(src_row, .bfloat16, cols);
        try checkTensor(dst, .bfloat16, total);
        return total;
    }

    pub fn gdnGatesCompact(a_raw: qs.Tensor, b_raw: qs.Tensor, g_out: qs.Tensor, beta_out: qs.Tensor, count: u32) qs.Error!void {
        if (count == 0) return qs.Error.InvalidShape;
        try checkTensor(a_raw, .bfloat16, count);
        try checkTensor(b_raw, .bfloat16, count);
        try checkTensor(g_out, .float32, count);
        try checkTensor(beta_out, .float32, count);
    }

    pub fn gdnHfGates(
        a_or_ba: qs.Tensor,
        b_sep: qs.Tensor,
        a_log: qs.Tensor,
        dt_bias: qs.Tensor,
        g_out: qs.Tensor,
        beta_out: qs.Tensor,
        s_len: u32,
        hv: u32,
        packed_ba: bool,
    ) qs.Error!u32 {
        if (s_len == 0 or hv == 0) return qs.Error.InvalidShape;
        const total = try checkedMulU32(s_len, hv);
        if (packed_ba) {
            const two_hv = try checkedMulU32(hv, 2);
            const ba_elems = try checkedMulU64(s_len, two_hv);
            try checkTensor(a_or_ba, .bfloat16, ba_elems);
        } else {
            try checkTensor(a_or_ba, .bfloat16, total);
            try checkTensor(b_sep, .bfloat16, total);
        }
        try checkTensor(a_log, .float32, hv);
        try checkTensor(dt_bias, .bfloat16, hv);
        try checkTensor(g_out, .float32, total);
        try checkTensor(beta_out, .float32, total);
        return total;
    }

    pub fn transpose3dBf16(src: qs.Tensor, dst: qs.Tensor, s_len: u32, n_heads: u32, d_head: u32) qs.Error!u32 {
        if (s_len == 0 or n_heads == 0 or d_head == 0) return qs.Error.InvalidShape;
        const total = try checkedMul3U32(s_len, n_heads, d_head);
        try checkTensor(src, .bfloat16, total);
        try checkTensor(dst, .bfloat16, total);
        return total;
    }

    pub fn attnGateMulBhsdToBshd(
        attn_bhsd: qs.Tensor,
        gate_bshd: qs.Tensor,
        out_bshd: qs.Tensor,
        s_len: u32,
        n_heads: u32,
        d_head: u32,
    ) qs.Error!u32 {
        if (s_len == 0 or n_heads == 0 or d_head == 0) return qs.Error.InvalidShape;
        const total = try checkedMul3U32(s_len, n_heads, d_head);
        try checkTensor(attn_bhsd, .bfloat16, total);
        try checkTensor(gate_bshd, .bfloat16, total);
        try checkTensor(out_bshd, .bfloat16, total);
        return total;
    }

    pub fn extractStream0Bf16(h_streams: qs.Tensor, dst: qs.Tensor, s_len: u32, hc: u32, hidden: u32) qs.Error!u32 {
        if (s_len == 0 or hc == 0 or hidden == 0) return qs.Error.InvalidShape;
        const flat = try checkedMulU32(s_len, hidden);
        const full = try checkedMul3U64(s_len, hc, hidden);
        try checkTensor(h_streams, .bfloat16, full);
        try checkTensor(dst, .bfloat16, flat);
        return flat;
    }

    pub fn writeStream0Bf16(src: qs.Tensor, h_streams: qs.Tensor, s_len: u32, hc: u32, hidden: u32) qs.Error!u32 {
        if (s_len == 0 or hc == 0 or hidden == 0) return qs.Error.InvalidShape;
        const flat = try checkedMulU32(s_len, hidden);
        const full = try checkedMul3U64(s_len, hc, hidden);
        try checkTensor(src, .bfloat16, flat);
        try checkTensor(h_streams, .bfloat16, full);
        return flat;
    }

    pub fn hc4ExpandBf16(src: qs.Tensor, dst: qs.Tensor, m_rows: u32, hc: u32, d_dim: u32) qs.Error!u32 {
        if (m_rows == 0 or hc == 0 or d_dim == 0) return qs.Error.InvalidShape;
        const total = try checkedMul3U32(m_rows, hc, d_dim);
        const src_elems = try checkedMulU64(m_rows, d_dim);
        try checkTensor(src, .bfloat16, src_elems);
        try checkTensor(dst, .bfloat16, total);
        return total;
    }

    pub fn copyTapRowsBf16(
        src: qs.Tensor,
        dst: qs.Tensor,
        s_len: u32,
        pos_offset: u32,
        tap_idx: u32,
        n_taps: u32,
        hidden: u32,
    ) qs.Error!u32 {
        if (s_len == 0 or n_taps == 0 or hidden == 0 or tap_idx >= n_taps) return qs.Error.InvalidShape;
        const src_elems = try checkedMulU32(s_len, hidden);
        const end_pos = try checkedAddU64(pos_offset, s_len);
        const dst_elems = try checkedMul3U64(end_pos, n_taps, hidden);
        try checkTensor(src, .bfloat16, src_elems);
        try checkTensor(dst, .bfloat16, dst_elems);
        return src_elems;
    }

    pub fn df2KvRingWriteBf16(
        src_k: qs.Tensor,
        src_v: qs.Tensor,
        dst_k: qs.Tensor,
        dst_v: qs.Tensor,
        hkv: u32,
        delta: u32,
        cap: u32,
        d_head: u32,
        sync_from: u32,
    ) qs.Error!u32 {
        if (hkv == 0 or delta == 0 or cap == 0 or d_head == 0 or delta > cap) return qs.Error.InvalidShape;
        _ = try checkedAddU32(sync_from, delta - 1);
        const src_elems = try checkedMul3U32(hkv, delta, d_head);
        const dst_elems = try checkedMul3U64(hkv, cap, d_head);
        try checkTensor(src_k, .bfloat16, src_elems);
        try checkTensor(src_v, .bfloat16, src_elems);
        try checkTensor(dst_k, .bfloat16, dst_elems);
        try checkTensor(dst_v, .bfloat16, dst_elems);
        return src_elems;
    }

    pub fn kvGatherContiguousBf16(
        src_cache: qs.Tensor,
        dst_contig: qs.Tensor,
        hkv: u32,
        kv_len: u32,
        cap: u32,
        d_head: u32,
    ) qs.Error!u32 {
        if (hkv == 0 or kv_len == 0 or cap == 0 or d_head == 0 or kv_len > cap) return qs.Error.InvalidShape;
        const dst_elems = try checkedMul3U32(hkv, kv_len, d_head);
        const src_elems = try checkedMul3U64(hkv, cap, d_head);
        try checkTensor(src_cache, .bfloat16, src_elems);
        try checkTensor(dst_contig, .bfloat16, dst_elems);
        return dst_elems;
    }

    pub fn writeCacheRowsBf16(
        src: qs.Tensor,
        dst: qs.Tensor,
        l_b: u32,
        src_row_off: u32,
        dst_pos_off: u32,
        dim: u32,
    ) qs.Error!u32 {
        if (l_b == 0 or dim == 0) return qs.Error.InvalidShape;
        const total = try checkedMulU32(l_b, dim);
        const src_end = try checkedAddU64(src_row_off, l_b);
        const dst_end = try checkedAddU64(dst_pos_off, l_b);
        const src_need = try checkedMulU64(src_end, dim);
        const dst_need = try checkedMulU64(dst_end, dim);
        try checkTensor(src, .bfloat16, src_need);
        try checkTensor(dst, .bfloat16, dst_need);
        return total;
    }

    pub fn hcWriteBf16(
        h_cur: qs.Tensor,
        branch_out: qs.Tensor,
        inj: qs.Tensor,
        h_next: qs.Tensor,
        s_len: u32,
        hc: u32,
        hidden: u32,
    ) qs.Error!u32 {
        if (s_len == 0 or hc == 0 or hidden == 0) return qs.Error.InvalidShape;
        const total = try checkedMul3U32(s_len, hc, hidden);
        const branch_elems = try checkedMulU64(s_len, hidden);
        const inj_elems = try checkedMulU64(s_len, hc);
        try checkTensor(h_cur, .bfloat16, total);
        try checkTensor(branch_out, .bfloat16, branch_elems);
        try checkTensor(inj, .bfloat16, inj_elems);
        try checkTensor(h_next, .bfloat16, total);
        return total;
    }

    pub fn headRmsNormBhsd(
        src: qs.Tensor,
        norm_w: qs.Tensor,
        dst: qs.Tensor,
        s_len: u32,
        n_heads: u32,
        d_head: u32,
        eps: f32,
    ) qs.Error!void {
        if (s_len == 0 or n_heads == 0 or d_head == 0 or !std.math.isFinite(eps) or eps < 0.0) {
            return qs.Error.InvalidShape;
        }
        const total = try checkedMul3U64(n_heads, s_len, d_head);
        try checkTensor(src, .bfloat16, total);
        try checkTensor(norm_w, .bfloat16, d_head);
        try checkTensor(dst, .bfloat16, total);
    }

    pub fn h256RotateBf16(x_in: qs.Tensor, x_rot_out: qs.Tensor, m_rows: u32, k_dim: u32) qs.Error!u32 {
        if (m_rows == 0 or k_dim == 0 or (k_dim % 256) != 0) return qs.Error.InvalidShape;
        const total = try checkedMulU64(m_rows, k_dim);
        try checkTensor(x_in, .bfloat16, total);
        try checkTensor(x_rot_out, .bfloat16, total);
        return k_dim / 256;
    }

    pub fn quantActFg32(
        x_in: qs.Tensor,
        x_q: qs.Tensor,
        x_s: qs.Tensor,
        m_rows: u32,
        k_dim: u32,
        floor_s: f32,
    ) qs.Error!u32 {
        if (m_rows == 0 or k_dim == 0 or (k_dim % 32) != 0 or !std.math.isFinite(floor_s) or floor_s < 0.0) {
            return qs.Error.InvalidShape;
        }
        const nb32 = k_dim / 32;
        const total = try checkedMulU64(m_rows, k_dim);
        const s_elems = try checkedMulU64(m_rows, nb32);
        try checkTensor(x_in, .bfloat16, total);
        try checkTensor(x_q, .int8, total);
        try checkTensor(x_s, .float32, s_elems);
        return nb32;
    }

    pub fn quantActB256f(
        x_in: qs.Tensor,
        x_q: qs.Tensor,
        x_s: qs.Tensor,
        m_rows: u32,
        k_dim: u32,
        floor_s: f32,
    ) qs.Error!u32 {
        if (m_rows == 0 or k_dim == 0 or (k_dim % 256) != 0 or !std.math.isFinite(floor_s) or floor_s < 0.0) {
            return qs.Error.InvalidShape;
        }
        const nb256 = k_dim / 256;
        const total = try checkedMulU64(m_rows, k_dim);
        const s_elems = try checkedMulU64(nb256, m_rows);
        try checkTensor(x_in, .bfloat16, total);
        try checkTensor(x_q, .int8, total);
        try checkTensor(x_s, .float32, s_elems);
        return nb256;
    }

    pub fn hc4CollapseBf16(h_in: qs.Tensor, dst: qs.Tensor, s_len: u32, hc: u32, hidden: u32) qs.Error!u32 {
        if (s_len == 0 or hc == 0 or hidden == 0) return qs.Error.InvalidShape;
        const flat = try checkedMulU32(s_len, hidden);
        const full = try checkedMul3U64(s_len, hc, hidden);
        try checkTensor(h_in, .bfloat16, full);
        try checkTensor(dst, .bfloat16, flat);
        return flat;
    }

    pub fn hcGroupNormBf16(
        h_in: qs.Tensor,
        norm_w: qs.Tensor,
        n4_out: qs.Tensor,
        s_len: u32,
        hc: u32,
        hidden: u32,
        eps: f32,
    ) qs.Error!void {
        if (s_len == 0 or hc == 0 or hidden == 0 or !std.math.isFinite(eps) or eps < 0.0) {
            return qs.Error.InvalidShape;
        }
        const full = try checkedMul3U64(s_len, hc, hidden);
        const nw_elems = try checkedMulU64(hc, hidden);
        try checkTensor(h_in, .bfloat16, full);
        try checkTensor(norm_w, .bfloat16, nw_elems);
        try checkTensor(n4_out, .bfloat16, full);
    }

    pub fn hcDynamicMixBf16(
        up_in: qs.Tensor,
        n4_in: qs.Tensor,
        mixed_out: qs.Tensor,
        s_len: u32,
        hc: u32,
        hidden: u32,
    ) qs.Error!u32 {
        if (s_len == 0 or hc == 0 or hidden == 0) return qs.Error.InvalidShape;
        const flat = try checkedMulU32(s_len, hidden);
        const full = try checkedMul3U64(s_len, hc, hidden);
        try checkTensor(up_in, .bfloat16, full);
        try checkTensor(n4_in, .bfloat16, full);
        try checkTensor(mixed_out, .bfloat16, flat);
        return flat;
    }
};

/// Exact CPU reference oracles for every Wave 2A composable KGDAG graph.
pub const cpu_ref = struct {
    pub fn sigmoidF32(x: f32) f32 {
        return 1.0 / (1.0 + @exp(-x));
    }

    pub fn siluF32(x: f32) f32 {
        return x / (1.0 + @exp(-x));
    }

    pub fn softplusF32(x: f32) f32 {
        return if (x > 20.0) x else @log(1.0 + @exp(x));
    }

    pub fn splitmix64Sign(k: u64) f32 {
        var z: u64 = k +% 0x9E3779B97F4A7C15;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        z = z ^ (z >> 31);
        return if ((z & 1) != 0) -1.0 else 1.0;
    }

    pub fn fwht256InPlace(v: *[256]f32) void {
        var bit: usize = 1;
        while (bit < 256) : (bit <<= 1) {
            var i: usize = 0;
            while (i < 256) : (i += 1) {
                if ((i & bit) == 0) {
                    const a = v[i];
                    const b = v[i | bit];
                    v[i] = a + b;
                    v[i | bit] = a - b;
                }
            }
        }
        const inv_s256: f32 = @bitCast(@as(u32, 0x3D800000));
        for (v) |*x| x.* *= inv_s256;
    }

    pub fn quantI8Rne(scaled: f32) i8 {
        const lower = @floor(scaled);
        const frac = scaled - lower;
        const base_i: i32 = @intFromFloat(lower);
        const rne_i: i32 = if (frac > 0.5 or (frac == 0.5 and (@mod(base_i, 2) != 0))) base_i + 1 else base_i;
        return @intCast(std.math.clamp(rne_i, -127, 127));
    }

    fn simd32ButterflySum(lanes: *const [32]f32) f32 {
        var v = lanes.*;
        for ([_]usize{ 16, 8, 4, 2, 1 }) |mask| {
            var nxt: [32]f32 = undefined;
            for (0..32) |l| nxt[l] = v[l] + v[l ^ mask];
            v = nxt;
        }
        return v[0];
    }

    // ── Family 1 CPU Reference Oracles ───────────────────────────────────────

    pub fn siluBf16(src: []const u16, dst: []u16, scale: f32) void {
        for (src, dst) |s, *d| {
            d.* = qs.f32ToBf16(siluF32(qs.bf16ToF32(s) * scale));
        }
    }

    pub fn hcInjActBf16(src: []const u16, dst: []u16, scale: f32) void {
        for (src, dst) |s, *d| {
            d.* = qs.f32ToBf16(2.0 * sigmoidF32(qs.bf16ToF32(s) * scale));
        }
    }

    pub fn swigluSplitBf16(gate_up: []const u16, act_out: []u16, m_rows: usize, inter: usize) void {
        for (0..m_rows) |row| {
            const base = row * 2 * inter;
            for (0..inter) |col| {
                const g = qs.bf16ToF32(gate_up[base + col]);
                const u = qs.bf16ToF32(gate_up[base + inter + col]);
                act_out[row * inter + col] = qs.f32ToBf16(siluF32(g) * u);
            }
        }
    }

    pub fn clampedSwigluBf16(gate: []const u16, up: []const u16, out: []u16, limit: f32) void {
        for (gate, up, out) |gb, ub, *ob| {
            var g = qs.bf16ToF32(gb);
            var u = qs.bf16ToF32(ub);
            if (limit > 0.0) {
                g = @min(g, limit);
                u = std.math.clamp(u, -limit, limit);
            }
            ob.* = qs.f32ToBf16(siluF32(g) * u);
        }
    }

    pub fn sharedExpertGateAddBf16(
        routed: []const u16,
        shared_down: []const u16,
        sg_logit: []const u16,
        out: []u16,
        s_len: usize,
        hidden: usize,
    ) void {
        for (0..s_len) |s| {
            const g = sigmoidF32(qs.bf16ToF32(sg_logit[s]));
            for (0..hidden) |d| {
                const idx = s * hidden + d;
                out[idx] = qs.f32ToBf16(qs.bf16ToF32(routed[idx]) + g * qs.bf16ToF32(shared_down[idx]));
            }
        }
    }

    pub fn broadcastRowScaleF32(s_row: []const f32, s_blk: []f32, m_rows: usize, nb: usize) void {
        for (0..nb) |g| {
            for (0..m_rows) |m| {
                s_blk[g * m_rows + m] = s_row[m];
            }
        }
    }

    pub fn broadcastRowBf16(src_row: []const u16, dst: []u16, rows: usize, cols: usize) void {
        for (0..rows) |r| {
            for (0..cols) |c| {
                dst[r * cols + c] = src_row[c];
            }
        }
    }

    pub fn gdnGatesCompact(a_raw: []const u16, b_raw: []const u16, g_out: []f32, beta_out: []f32) void {
        for (a_raw, b_raw, g_out, beta_out) |a, b, *go, *bo| {
            go.* = -(softplusF32(qs.bf16ToF32(a)) + 0.05);
            bo.* = sigmoidF32(qs.bf16ToF32(b));
        }
    }

    pub fn gdnHfGates(
        a_or_ba: []const u16,
        b_sep: []const u16,
        a_log: []const f32,
        dt_bias: []const u16,
        g_out: []f32,
        beta_out: []f32,
        s_len: usize,
        hv: usize,
        packed_ba: bool,
    ) void {
        for (0..s_len) |t| {
            for (0..hv) |h| {
                const idx = t * hv + h;
                const av: f32 = if (packed_ba)
                    qs.bf16ToF32(a_or_ba[t * 2 * hv + hv + h])
                else
                    qs.bf16ToF32(a_or_ba[idx]);
                const bv: f32 = if (packed_ba)
                    qs.bf16ToF32(a_or_ba[t * 2 * hv + h])
                else
                    qs.bf16ToF32(b_sep[idx]);
                const sp = softplusF32(av + qs.bf16ToF32(dt_bias[h]));
                g_out[idx] = -@exp(a_log[h]) * sp;
                beta_out[idx] = sigmoidF32(bv);
            }
        }
    }

    // ── Family 2 CPU Reference Oracles ───────────────────────────────────────

    pub fn transposeBshdToBhsd(src: []const u16, dst: []u16, s_len: usize, n_heads: usize, d_head: usize) void {
        for (0..s_len) |s| {
            for (0..n_heads) |h| {
                for (0..d_head) |d| {
                    dst[(h * s_len + s) * d_head + d] = src[(s * n_heads + h) * d_head + d];
                }
            }
        }
    }

    pub fn transposeBhsdToBshd(src: []const u16, dst: []u16, s_len: usize, n_heads: usize, d_head: usize) void {
        for (0..s_len) |s| {
            for (0..n_heads) |h| {
                for (0..d_head) |d| {
                    dst[(s * n_heads + h) * d_head + d] = src[(h * s_len + s) * d_head + d];
                }
            }
        }
    }

    pub fn attnGateMulBhsdToBshd(
        attn_bhsd: []const u16,
        gate_bshd: []const u16,
        out_bshd: []u16,
        s_len: usize,
        n_heads: usize,
        d_head: usize,
    ) void {
        for (0..s_len) |s| {
            for (0..n_heads) |h| {
                for (0..d_head) |d| {
                    const out_idx = (s * n_heads + h) * d_head + d;
                    const av = qs.bf16ToF32(attn_bhsd[(h * s_len + s) * d_head + d]);
                    const gv = qs.bf16ToF32(gate_bshd[out_idx]);
                    out_bshd[out_idx] = qs.f32ToBf16(av * sigmoidF32(gv));
                }
            }
        }
    }

    pub fn extractStream0Bf16(h_streams: []const u16, dst: []u16, s_len: usize, hc: usize, hidden: usize) void {
        for (0..s_len) |t| {
            for (0..hidden) |d| {
                dst[t * hidden + d] = h_streams[(t * hc) * hidden + d];
            }
        }
    }

    pub fn writeStream0Bf16(src: []const u16, h_streams: []u16, s_len: usize, hc: usize, hidden: usize) void {
        for (0..s_len) |t| {
            for (0..hidden) |d| {
                h_streams[(t * hc) * hidden + d] = src[t * hidden + d];
            }
        }
    }

    pub fn hc4ExpandBf16(src: []const u16, dst: []u16, m_rows: usize, hc: usize, d_dim: usize) void {
        for (0..m_rows) |m| {
            for (0..hc) |c| {
                for (0..d_dim) |d| {
                    dst[(m * hc + c) * d_dim + d] = src[m * d_dim + d];
                }
            }
        }
    }

    pub fn copyTapRowsBf16(
        src: []const u16,
        dst: []u16,
        s_len: usize,
        pos_offset: usize,
        tap_idx: usize,
        n_taps: usize,
        hidden: usize,
    ) void {
        for (0..s_len) |t| {
            for (0..hidden) |d| {
                dst[((pos_offset + t) * n_taps + tap_idx) * hidden + d] = src[t * hidden + d];
            }
        }
    }

    pub fn df2KvRingWriteBf16(
        src_k: []const u16,
        src_v: []const u16,
        dst_k: []u16,
        dst_v: []u16,
        hkv: usize,
        delta: usize,
        cap: usize,
        d_head: usize,
        sync_from: usize,
    ) void {
        for (0..hkv) |h| {
            for (0..delta) |t| {
                const ring_pos = (sync_from + t) % cap;
                for (0..d_head) |d| {
                    const src_off = (h * delta + t) * d_head + d;
                    const dst_off = (h * cap + ring_pos) * d_head + d;
                    dst_k[dst_off] = src_k[src_off];
                    dst_v[dst_off] = src_v[src_off];
                }
            }
        }
    }

    pub fn kvGatherContiguousBf16(
        src_cache: []const u16,
        dst_contig: []u16,
        hkv: usize,
        kv_len: usize,
        cap: usize,
        d_head: usize,
    ) void {
        for (0..hkv) |h| {
            for (0..kv_len) |t| {
                for (0..d_head) |d| {
                    dst_contig[(h * kv_len + t) * d_head + d] = src_cache[(h * cap + t) * d_head + d];
                }
            }
        }
    }

    pub fn writeCacheRowsBf16(
        src: []const u16,
        dst: []u16,
        l_b: usize,
        src_row_off: usize,
        dst_pos_off: usize,
        dim: usize,
    ) void {
        for (0..l_b) |r| {
            for (0..dim) |c| {
                dst[(dst_pos_off + r) * dim + c] = src[(src_row_off + r) * dim + c];
            }
        }
    }

    pub fn hcWriteBf16(
        h_cur: []const u16,
        branch_out: []const u16,
        inj: []const u16,
        h_next: []u16,
        s_len: usize,
        hc: usize,
        hidden: usize,
    ) void {
        for (0..s_len) |s| {
            for (0..hc) |c| {
                const w = qs.bf16ToF32(inj[s * hc + c]);
                for (0..hidden) |d| {
                    const idx = (s * hc + c) * hidden + d;
                    const h = qs.bf16ToF32(h_cur[idx]);
                    const b = qs.bf16ToF32(branch_out[s * hidden + d]);
                    h_next[idx] = qs.f32ToBf16(h + b * w);
                }
            }
        }
    }

    // ── Family 3 CPU Reference Oracles ───────────────────────────────────────

    pub fn headRmsNormBhsd(
        src: []const u16,
        norm_w: []const u16,
        dst: []u16,
        n_heads: usize,
        s_len: usize,
        d_head: usize,
        eps: f32,
    ) void {
        for (0..n_heads) |h| {
            for (0..s_len) |s| {
                const off = (h * s_len + s) * d_head;
                var lanes: [32]f32 = @splat(0.0);
                for (0..32) |lane| {
                    var sq: f32 = 0.0;
                    var d = lane;
                    while (d < d_head) : (d += 32) {
                        const v = qs.bf16ToF32(src[off + d]);
                        sq += v * v;
                    }
                    lanes[lane] = sq;
                }
                const tot_sq = simd32ButterflySum(&lanes);
                const irms: f32 = 1.0 / @sqrt(tot_sq / @as(f32, @floatFromInt(d_head)) + eps);
                for (0..d_head) |d| {
                    const v = qs.bf16ToF32(src[off + d]);
                    dst[off + d] = qs.f32ToBf16((v * irms) * qs.bf16ToF32(norm_w[d]));
                }
            }
        }
    }

    pub fn h256RotateBf16(x_in: []const u16, x_rot_out: []u16, m_rows: usize, k_dim: usize) void {
        const nb = k_dim / 256;
        for (0..m_rows) |row| {
            for (0..nb) |blk| {
                const k_base = blk * 256;
                const row_off = row * k_dim + k_base;
                var v: [256]f32 = undefined;
                for (0..256) |j| {
                    v[j] = qs.bf16ToF32(x_in[row_off + j]) * splitmix64Sign(@intCast(k_base + j));
                }
                fwht256InPlace(&v);
                for (0..256) |j| {
                    x_rot_out[row_off + j] = qs.f32ToBf16(v[j]);
                }
            }
        }
    }

    pub fn quantActFg32(x_in: []const u16, x_q: []i8, x_s: []f32, m_rows: usize, k_dim: usize, floor_s: f32) void {
        const nb32 = k_dim / 32;
        for (0..m_rows) |m| {
            for (0..nb32) |b| {
                const base = m * k_dim + b * 32;
                var amax: f32 = 0.0;
                for (0..32) |j| {
                    amax = @max(amax, @abs(qs.bf16ToF32(x_in[base + j])));
                }
                const sc = @max(amax / 127.0, floor_s);
                x_s[m * nb32 + b] = sc;
                for (0..32) |j| {
                    x_q[base + j] = quantI8Rne(qs.bf16ToF32(x_in[base + j]) / sc);
                }
            }
        }
    }

    pub fn quantActB256f(x_in: []const u16, x_q: []i8, x_s: []f32, m_rows: usize, k_dim: usize, floor_s: f32) void {
        const nb256 = k_dim / 256;
        for (0..m_rows) |m| {
            for (0..nb256) |b| {
                const base = m * k_dim + b * 256;
                var amax: f32 = 0.0;
                for (0..256) |j| {
                    amax = @max(amax, @abs(qs.bf16ToF32(x_in[base + j])));
                }
                const sc = @max(amax / 127.0, floor_s);
                x_s[b * m_rows + m] = sc;
                const inv = 1.0 / sc;
                for (0..256) |j| {
                    x_q[base + j] = quantI8Rne(qs.bf16ToF32(x_in[base + j]) * inv);
                }
            }
        }
    }

    pub fn hc4CollapseBf16(h_in: []const u16, dst: []u16, s_len: usize, hc: usize, hidden: usize) void {
        const inv_hc: f32 = @as(f32, @floatFromInt(hc));
        for (0..s_len) |s| {
            for (0..hidden) |d| {
                var acc: f32 = 0.0;
                for (0..hc) |c| {
                    acc += qs.bf16ToF32(h_in[(s * hc + c) * hidden + d]);
                }
                dst[s * hidden + d] = qs.f32ToBf16(acc / inv_hc);
            }
        }
    }

    pub fn hcGroupNormBf16(
        h_in: []const u16,
        norm_w: []const u16,
        n4_out: []u16,
        s_len: usize,
        hc: usize,
        hidden: usize,
        eps: f32,
    ) void {
        for (0..s_len) |s| {
            for (0..hc) |c| {
                const row_off = (s * hc + c) * hidden;
                const nw_off = c * hidden;
                var warp_sq: [32]f32 = @splat(0.0);
                for (0..8) |sg| {
                    var lanes: [32]f32 = @splat(0.0);
                    for (0..32) |l| {
                        const tid = sg * 32 + l;
                        var sq: f32 = 0.0;
                        var d = tid;
                        while (d < hidden) : (d += 256) {
                            const v = qs.bf16ToF32(h_in[row_off + d]);
                            sq += v * v;
                        }
                        lanes[l] = sq;
                    }
                    warp_sq[sg] = simd32ButterflySum(&lanes);
                }
                const tot_sq = simd32ButterflySum(&warp_sq);
                const irms: f32 = 1.0 / @sqrt(tot_sq / @as(f32, @floatFromInt(hidden)) + eps);
                for (0..hidden) |d| {
                    const v = qs.bf16ToF32(h_in[row_off + d]);
                    n4_out[row_off + d] = qs.f32ToBf16((v * irms) * qs.bf16ToF32(norm_w[nw_off + d]));
                }
            }
        }
    }

    pub fn hcDynamicMixBf16(
        up_in: []const u16,
        n4_in: []const u16,
        mixed_out: []u16,
        s_len: usize,
        hc: usize,
        hidden: usize,
    ) void {
        const hc_f: f32 = @floatFromInt(hc);
        for (0..s_len) |s| {
            for (0..hidden) |d| {
                var acc: f32 = 0.0;
                for (0..hc) |c| {
                    const off = (s * hc + c) * hidden + d;
                    acc += sigmoidF32(qs.bf16ToF32(up_in[off])) * qs.bf16ToF32(n4_in[off]);
                }
                mixed_out[s * hidden + d] = qs.f32ToBf16(acc / hc_f);
            }
        }
    }
};

/// Typed CBC runtime dispatcher parameterized by build-generated `qs_fusion_generated`.
pub fn Dispatcher(comptime fusion_gen: type) type {
    return struct {
        pub const GraphId = enum(u8) {
            silu_bf16,
            hc_inj_act_bf16,
            swiglu_split_bf16,
            clamped_swiglu_bf16,
            shared_expert_gate_add_bf16,
            broadcast_row_scale_f32,
            broadcast_row_bf16,
            gdn_gates_compact,
            gdn_hf_gates,
            transpose_bshd_to_bhsd,
            transpose_bhsd_to_bshd,
            attn_gate_mul_bhsd_to_bshd,
            extract_stream0_bf16,
            write_stream0_bf16,
            hc4_expand_bf16,
            copy_tap_rows_bf16,
            df2_kv_ring_write_bf16,
            kv_gather_contiguous_bf16,
            write_cache_rows_bf16,
            hc_write_bf16,
            head_rmsnorm_bhsd,
            h256_rotate_bf16,
            quant_act_fg32,
            quant_act_b256f,
            hc4_collapse_bf16,
            hc_group_norm_bf16,
            hc_dynamic_mix_bf16,
        };

        pub fn bundleFor(id: GraphId) qs.KernelBundle {
            return switch (id) {
                .silu_bf16 => .{ .fn_name_z = fusion_gen.wave2_silu_bf16_metal_fn, .msl_source = fusion_gen.wave2_silu_bf16_metal_msl, .math_mode = fusion_gen.wave2_silu_bf16_metal_math_mode },
                .hc_inj_act_bf16 => .{ .fn_name_z = fusion_gen.wave2_hc_inj_act_bf16_metal_fn, .msl_source = fusion_gen.wave2_hc_inj_act_bf16_metal_msl, .math_mode = fusion_gen.wave2_hc_inj_act_bf16_metal_math_mode },
                .swiglu_split_bf16 => .{ .fn_name_z = fusion_gen.wave2_swiglu_split_bf16_metal_fn, .msl_source = fusion_gen.wave2_swiglu_split_bf16_metal_msl, .math_mode = fusion_gen.wave2_swiglu_split_bf16_metal_math_mode },
                .clamped_swiglu_bf16 => .{ .fn_name_z = fusion_gen.wave2_clamped_swiglu_bf16_metal_fn, .msl_source = fusion_gen.wave2_clamped_swiglu_bf16_metal_msl, .math_mode = fusion_gen.wave2_clamped_swiglu_bf16_metal_math_mode },
                .shared_expert_gate_add_bf16 => .{ .fn_name_z = fusion_gen.wave2_shared_expert_gate_add_bf16_metal_fn, .msl_source = fusion_gen.wave2_shared_expert_gate_add_bf16_metal_msl, .math_mode = fusion_gen.wave2_shared_expert_gate_add_bf16_metal_math_mode },
                .broadcast_row_scale_f32 => .{ .fn_name_z = fusion_gen.wave2_broadcast_row_scale_f32_metal_fn, .msl_source = fusion_gen.wave2_broadcast_row_scale_f32_metal_msl, .math_mode = fusion_gen.wave2_broadcast_row_scale_f32_metal_math_mode },
                .broadcast_row_bf16 => .{ .fn_name_z = fusion_gen.wave2_broadcast_row_bf16_metal_fn, .msl_source = fusion_gen.wave2_broadcast_row_bf16_metal_msl, .math_mode = fusion_gen.wave2_broadcast_row_bf16_metal_math_mode },
                .gdn_gates_compact => .{ .fn_name_z = fusion_gen.wave2_gdn_gates_compact_metal_fn, .msl_source = fusion_gen.wave2_gdn_gates_compact_metal_msl, .math_mode = fusion_gen.wave2_gdn_gates_compact_metal_math_mode },
                .gdn_hf_gates => .{ .fn_name_z = fusion_gen.wave2_gdn_hf_gates_metal_fn, .msl_source = fusion_gen.wave2_gdn_hf_gates_metal_msl, .math_mode = fusion_gen.wave2_gdn_hf_gates_metal_math_mode },
                .transpose_bshd_to_bhsd => .{ .fn_name_z = fusion_gen.wave2_transpose_bshd_to_bhsd_metal_fn, .msl_source = fusion_gen.wave2_transpose_bshd_to_bhsd_metal_msl, .math_mode = fusion_gen.wave2_transpose_bshd_to_bhsd_metal_math_mode },
                .transpose_bhsd_to_bshd => .{ .fn_name_z = fusion_gen.wave2_transpose_bhsd_to_bshd_metal_fn, .msl_source = fusion_gen.wave2_transpose_bhsd_to_bshd_metal_msl, .math_mode = fusion_gen.wave2_transpose_bhsd_to_bshd_metal_math_mode },
                .attn_gate_mul_bhsd_to_bshd => .{ .fn_name_z = fusion_gen.wave2_attn_gate_mul_bhsd_to_bshd_metal_fn, .msl_source = fusion_gen.wave2_attn_gate_mul_bhsd_to_bshd_metal_msl, .math_mode = fusion_gen.wave2_attn_gate_mul_bhsd_to_bshd_metal_math_mode },
                .extract_stream0_bf16 => .{ .fn_name_z = fusion_gen.wave2_extract_stream0_bf16_metal_fn, .msl_source = fusion_gen.wave2_extract_stream0_bf16_metal_msl, .math_mode = fusion_gen.wave2_extract_stream0_bf16_metal_math_mode },
                .write_stream0_bf16 => .{ .fn_name_z = fusion_gen.wave2_write_stream0_bf16_metal_fn, .msl_source = fusion_gen.wave2_write_stream0_bf16_metal_msl, .math_mode = fusion_gen.wave2_write_stream0_bf16_metal_math_mode },
                .hc4_expand_bf16 => .{ .fn_name_z = fusion_gen.wave2_hc4_expand_bf16_metal_fn, .msl_source = fusion_gen.wave2_hc4_expand_bf16_metal_msl, .math_mode = fusion_gen.wave2_hc4_expand_bf16_metal_math_mode },
                .copy_tap_rows_bf16 => .{ .fn_name_z = fusion_gen.wave2_copy_tap_rows_bf16_metal_fn, .msl_source = fusion_gen.wave2_copy_tap_rows_bf16_metal_msl, .math_mode = fusion_gen.wave2_copy_tap_rows_bf16_metal_math_mode },
                .df2_kv_ring_write_bf16 => .{ .fn_name_z = fusion_gen.wave2_df2_kv_ring_write_bf16_metal_fn, .msl_source = fusion_gen.wave2_df2_kv_ring_write_bf16_metal_msl, .math_mode = fusion_gen.wave2_df2_kv_ring_write_bf16_metal_math_mode },
                .kv_gather_contiguous_bf16 => .{ .fn_name_z = fusion_gen.wave2_kv_gather_contiguous_bf16_metal_fn, .msl_source = fusion_gen.wave2_kv_gather_contiguous_bf16_metal_msl, .math_mode = fusion_gen.wave2_kv_gather_contiguous_bf16_metal_math_mode },
                .write_cache_rows_bf16 => .{ .fn_name_z = fusion_gen.wave2_write_cache_rows_bf16_metal_fn, .msl_source = fusion_gen.wave2_write_cache_rows_bf16_metal_msl, .math_mode = fusion_gen.wave2_write_cache_rows_bf16_metal_math_mode },
                .hc_write_bf16 => .{ .fn_name_z = fusion_gen.wave2_hc_write_bf16_metal_fn, .msl_source = fusion_gen.wave2_hc_write_bf16_metal_msl, .math_mode = fusion_gen.wave2_hc_write_bf16_metal_math_mode },
                .head_rmsnorm_bhsd => .{ .fn_name_z = fusion_gen.wave2_head_rmsnorm_bhsd_metal_fn, .msl_source = fusion_gen.wave2_head_rmsnorm_bhsd_metal_msl, .math_mode = fusion_gen.wave2_head_rmsnorm_bhsd_metal_math_mode },
                .h256_rotate_bf16 => .{ .fn_name_z = fusion_gen.wave2_h256_rotate_bf16_metal_fn, .msl_source = fusion_gen.wave2_h256_rotate_bf16_metal_msl, .math_mode = fusion_gen.wave2_h256_rotate_bf16_metal_math_mode },
                .quant_act_fg32 => .{ .fn_name_z = fusion_gen.wave2_quant_act_fg32_metal_fn, .msl_source = fusion_gen.wave2_quant_act_fg32_metal_msl, .math_mode = fusion_gen.wave2_quant_act_fg32_metal_math_mode },
                .quant_act_b256f => .{ .fn_name_z = fusion_gen.wave2_quant_act_b256f_metal_fn, .msl_source = fusion_gen.wave2_quant_act_b256f_metal_msl, .math_mode = fusion_gen.wave2_quant_act_b256f_metal_math_mode },
                .hc4_collapse_bf16 => .{ .fn_name_z = fusion_gen.wave2_hc4_collapse_bf16_metal_fn, .msl_source = fusion_gen.wave2_hc4_collapse_bf16_metal_msl, .math_mode = fusion_gen.wave2_hc4_collapse_bf16_metal_math_mode },
                .hc_group_norm_bf16 => .{ .fn_name_z = fusion_gen.wave2_hc_group_norm_bf16_metal_fn, .msl_source = fusion_gen.wave2_hc_group_norm_bf16_metal_msl, .math_mode = fusion_gen.wave2_hc_group_norm_bf16_metal_math_mode },
                .hc_dynamic_mix_bf16 => .{ .fn_name_z = fusion_gen.wave2_hc_dynamic_mix_bf16_metal_fn, .msl_source = fusion_gen.wave2_hc_dynamic_mix_bf16_metal_msl, .math_mode = fusion_gen.wave2_hc_dynamic_mix_bf16_metal_math_mode },
            };
        }

        fn bufSlot(comptime root: tree.Root, comptime name: []const u8) u32 {
            return comptime blk: {
                const abi = params.deriveRootAbiLayout(root, .metal);
                for (abi.buffers) |b| {
                    if (std.mem.eql(u8, b.name, name)) break :blk b.index;
                }
                @compileError("unknown Wave 2A buffer operand: " ++ name);
            };
        }

        fn paramsSlot(comptime root: tree.Root) u32 {
            return comptime blk: {
                const abi = params.deriveRootAbiLayout(root, .metal);
                break :blk abi.params_buffer_index;
            };
        }

        const WaveArg = enum { r0, r1, r2, r3, w0, w1, rw0 };
        const wave_contract = blk: {
            var kernels = std.enums.EnumArray(GraphId, []const [:0]const u8).initUndefined();
            for (std.enums.values(GraphId)) |id| {
                kernels.set(id, &.{bundleFor(id).fn_name_z});
            }
            const layout_rc = qs.op_contract.LayoutCap(GraphId).initFill(.row_contiguous);
            break :blk qs.op_contract.OpContract(WaveArg, GraphId, void, void){
                .args = .init(.{
                    .r0 = .{ .role = .buffer_ro, .required = true, .rank = .at_least_1, .dtypes = .any, .dtype_as = null, .layout = layout_rc, .extent = .at_least, .in_place_with = null },
                    .r1 = .{ .role = .buffer_ro, .required = false, .rank = .at_least_1, .dtypes = .any, .dtype_as = null, .layout = layout_rc, .extent = .at_least, .in_place_with = null },
                    .r2 = .{ .role = .buffer_ro, .required = false, .rank = .at_least_1, .dtypes = .any, .dtype_as = null, .layout = layout_rc, .extent = .at_least, .in_place_with = null },
                    .r3 = .{ .role = .buffer_ro, .required = false, .rank = .at_least_1, .dtypes = .any, .dtype_as = null, .layout = layout_rc, .extent = .at_least, .in_place_with = null },
                    .w0 = .{ .role = .buffer_wo, .required = false, .rank = .at_least_1, .dtypes = .any, .dtype_as = null, .layout = layout_rc, .extent = .at_least, .in_place_with = null },
                    .w1 = .{ .role = .buffer_wo, .required = false, .rank = .at_least_1, .dtypes = .any, .dtype_as = null, .layout = layout_rc, .extent = .at_least, .in_place_with = null },
                    .rw0 = .{ .role = .buffer_rw, .required = false, .rank = .at_least_1, .dtypes = .any, .dtype_as = null, .layout = layout_rc, .extent = .at_least, .in_place_with = @intFromEnum(WaveArg.r0) },
                }),
                .index = .initFill(.unread),
                .kernels = kernels,
                .dims = struct {
                    fn check(_: *const qs.op_contract.Facts(WaveArg), _: void) qs.op_contract.Error!qs.op_contract.Need(WaveArg, void) {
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
            var facts: qs.op_contract.Facts(WaveArg) = .initFill(null);
            const ro_slots = [_]WaveArg{ .r0, .r1, .r2, .r3 };
            const wo_slots = [_]WaveArg{ .w0, .w1 };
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

        /// Precompile all 27 Wave 2A KGDAG pipelines into `ctx.pipelines` (zero runtime JIT during decode).
        pub fn precompileAll(ctx: *qs.Context) qs.Error!void {
            for (std.enums.values(GraphId)) |id| {
                _ = try compileGraph(ctx, id);
            }
        }

        // ── Family 1: Elementwise / Gating (`MapCore`) ───────────────────────

        pub fn encodeSiluBf16(ctx: *qs.Context, enc: *qs.Encoder, src: qs.Tensor, dst: qs.Tensor, count: u32, scale: f32) qs.Error!void {
            try validate.siluBf16(src, dst, count, scale);
            const ticket = (try validateGraph(.silu_bf16, &.{src}, &.{}, dst)).ticket();
            const root = w2.graph_wave2_silu_bf16.single;
            const pso = try compileGraph(ctx, .silu_bf16);
            const p: w2.Wave2SiluBf16Params = .{ .total_elems = count, .scale = scale };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(src, bufSlot(root, "x_in"));
            try enc.setTensor(dst, bufSlot(root, "out_buf"));
            try enc.setValue(w2.Wave2SiluBf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(count, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeHcInjActBf16(ctx: *qs.Context, enc: *qs.Encoder, raw_inj: qs.Tensor, inj_out: qs.Tensor, count: u32, scale: f32) qs.Error!void {
            try validate.hcInjActBf16(raw_inj, inj_out, count, scale);
            const ticket = (try validateGraph(.hc_inj_act_bf16, &.{raw_inj}, &.{}, inj_out)).ticket();
            const root = w2.graph_wave2_hc_inj_act_bf16.single;
            const pso = try compileGraph(ctx, .hc_inj_act_bf16);
            const p: w2.Wave2HcInjActBf16Params = .{ .total_elems = count, .scale = scale };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(raw_inj, bufSlot(root, "x_in"));
            try enc.setTensor(inj_out, bufSlot(root, "out_buf"));
            try enc.setValue(w2.Wave2HcInjActBf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(count, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeSwigluSplitBf16(ctx: *qs.Context, enc: *qs.Encoder, gate_up: qs.Tensor, act_out: qs.Tensor, m_rows: u32, inter: u32) qs.Error!void {
            const total = try validate.swigluSplitBf16(gate_up, act_out, m_rows, inter);
            const ticket = (try validateGraph(.swiglu_split_bf16, &.{gate_up}, &.{act_out}, null)).ticket();
            const root = w2.graph_wave2_swiglu_split_bf16.single;
            const pso = try compileGraph(ctx, .swiglu_split_bf16);
            const p: w2.Wave2SwigluSplitBf16Params = .{ .total_elems = total, .inter = inter };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(gate_up, bufSlot(root, "gate_up"));
            try enc.setTensor(act_out, bufSlot(root, "out_buf"));
            try enc.setValue(w2.Wave2SwigluSplitBf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeClampedSwigluBf16(ctx: *qs.Context, enc: *qs.Encoder, gate: qs.Tensor, up: qs.Tensor, out: qs.Tensor, count: u32, limit: f32) qs.Error!void {
            try validate.clampedSwigluBf16(gate, up, out, count, limit);
            const ticket = (try validateGraph(.clamped_swiglu_bf16, &.{ gate, up }, &.{}, out)).ticket();
            const root = w2.graph_wave2_clamped_swiglu_bf16.single;
            const pso = try compileGraph(ctx, .clamped_swiglu_bf16);
            const p: w2.Wave2ClampedSwigluBf16Params = .{ .total_elems = count, .limit = limit };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(gate, bufSlot(root, "gate"));
            try enc.setTensorReadOnly(up, bufSlot(root, "up"));
            try enc.setTensor(out, bufSlot(root, "out_buf"));
            try enc.setValue(w2.Wave2ClampedSwigluBf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(count, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeSharedExpertGateAddBf16(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            routed: qs.Tensor,
            shared_down: qs.Tensor,
            sg_logit: qs.Tensor,
            out: qs.Tensor,
            s_len: u32,
            hidden: u32,
        ) qs.Error!void {
            const total = try validate.sharedExpertGateAddBf16(routed, shared_down, sg_logit, out, s_len, hidden);
            const ticket = (try validateGraph(.shared_expert_gate_add_bf16, &.{ routed, shared_down, sg_logit }, &.{}, out)).ticket();
            const root = w2.graph_wave2_shared_expert_gate_add_bf16.single;
            const pso = try compileGraph(ctx, .shared_expert_gate_add_bf16);
            const p: w2.Wave2SharedExpertGateAddBf16Params = .{ .total_elems = total, .hidden = hidden };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(routed, bufSlot(root, "routed"));
            try enc.setTensorReadOnly(shared_down, bufSlot(root, "shared_down"));
            try enc.setTensorReadOnly(sg_logit, bufSlot(root, "sg_logit"));
            try enc.setTensor(out, bufSlot(root, "out_buf"));
            try enc.setValue(w2.Wave2SharedExpertGateAddBf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeBroadcastRowScaleF32(ctx: *qs.Context, enc: *qs.Encoder, s_row: qs.Tensor, s_blk: qs.Tensor, m_rows: u32, nb: u32) qs.Error!void {
            const total = try validate.broadcastRowScaleF32(s_row, s_blk, m_rows, nb);
            const ticket = (try validateGraph(.broadcast_row_scale_f32, &.{s_row}, &.{s_blk}, null)).ticket();
            const root = w2.graph_wave2_broadcast_row_scale_f32.single;
            const pso = try compileGraph(ctx, .broadcast_row_scale_f32);
            const p: w2.Wave2BroadcastRowScaleF32Params = .{ .total_elems = total, .m_rows = m_rows };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(s_row, bufSlot(root, "s_row"));
            try enc.setTensor(s_blk, bufSlot(root, "s_blk"));
            try enc.setValue(w2.Wave2BroadcastRowScaleF32Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        /// Alias for `q4_broadcast_f32` (`dst[gid] = src[gid % cols]`).
        pub fn encodeBroadcastF32(ctx: *qs.Context, enc: *qs.Encoder, src: qs.Tensor, dst: qs.Tensor, rows: u32, cols: u32) qs.Error!void {
            return encodeBroadcastRowScaleF32(ctx, enc, src, dst, cols, rows);
        }

        pub fn encodeBroadcastRowBf16(ctx: *qs.Context, enc: *qs.Encoder, src_row: qs.Tensor, dst: qs.Tensor, rows: u32, cols: u32) qs.Error!void {
            const total = try validate.broadcastRowBf16(src_row, dst, rows, cols);
            const ticket = (try validateGraph(.broadcast_row_bf16, &.{src_row}, &.{dst}, null)).ticket();
            const root = w2.graph_wave2_broadcast_row_bf16.single;
            const pso = try compileGraph(ctx, .broadcast_row_bf16);
            const p: w2.Wave2BroadcastRowBf16Params = .{ .total_elems = total, .cols = cols };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(src_row, bufSlot(root, "src_row"));
            try enc.setTensor(dst, bufSlot(root, "out_buf"));
            try enc.setValue(w2.Wave2BroadcastRowBf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeGdnGatesCompact(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            a_raw: qs.Tensor,
            b_raw: qs.Tensor,
            g_out: qs.Tensor,
            beta_out: qs.Tensor,
            count: u32,
        ) qs.Error!void {
            try validate.gdnGatesCompact(a_raw, b_raw, g_out, beta_out, count);
            const ticket = (try validateGraph(.gdn_gates_compact, &.{ a_raw, b_raw }, &.{ g_out, beta_out }, null)).ticket();
            const root = w2.graph_wave2_gdn_gates_compact.single;
            const pso = try compileGraph(ctx, .gdn_gates_compact);
            const p: w2.Wave2GdnGatesCompactParams = .{ .total_elems = count };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(a_raw, bufSlot(root, "a_raw"));
            try enc.setTensorReadOnly(b_raw, bufSlot(root, "b_raw"));
            try enc.setTensor(g_out, bufSlot(root, "g_out"));
            try enc.setTensor(beta_out, bufSlot(root, "beta_out"));
            try enc.setValue(w2.Wave2GdnGatesCompactParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(count, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeGdnHfGates(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            a_or_ba: qs.Tensor,
            b_sep: qs.Tensor,
            a_log: qs.Tensor,
            dt_bias: qs.Tensor,
            g_out: qs.Tensor,
            beta_out: qs.Tensor,
            s_len: u32,
            hv: u32,
            packed_ba: bool,
        ) qs.Error!void {
            const total = try validate.gdnHfGates(a_or_ba, b_sep, a_log, dt_bias, g_out, beta_out, s_len, hv, packed_ba);
            const ticket = (if (packed_ba)
                try validateGraph(.gdn_hf_gates, &.{ a_or_ba, a_log, dt_bias }, &.{ g_out, beta_out }, null)
            else
                try validateGraph(.gdn_hf_gates, &.{ a_or_ba, b_sep, a_log, dt_bias }, &.{ g_out, beta_out }, null)).ticket();
            const root = w2.graph_wave2_gdn_hf_gates.single;
            const pso = try compileGraph(ctx, .gdn_hf_gates);
            const p: w2.Wave2GdnHfGatesParams = .{
                .total_elems = total,
                .hv = hv,
                .packed_ba = if (packed_ba) 1 else 0,
            };
            try enc.bindPipeline(ticket, pso);
            // When `packed_ba == true`, `a_or_ba` has `2 * s_len * hv >= s_len * hv` elements so binding it
            // to `b_sep` guarantees safe in-bounds reads without requiring a separate full-size dummy buffer.
            try enc.setTensorReadOnly(if (packed_ba) a_or_ba else b_sep, bufSlot(root, "b_sep"));
            try enc.setTensorReadOnly(a_or_ba, bufSlot(root, "a_or_ba"));
            try enc.setTensorReadOnly(a_log, bufSlot(root, "a_log"));
            try enc.setTensorReadOnly(dt_bias, bufSlot(root, "dt_bias"));
            try enc.setTensor(g_out, bufSlot(root, "g_out"));
            try enc.setTensor(beta_out, bufSlot(root, "beta_out"));
            try enc.setValue(w2.Wave2GdnHfGatesParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        // ── Family 2: ND Strided Layout / Transpose / Ring-Write (`StridedLayoutCore`) ──

        pub fn encodeTransposeBshdToBhsd(ctx: *qs.Context, enc: *qs.Encoder, src: qs.Tensor, dst: qs.Tensor, s_len: u32, n_heads: u32, d_head: u32) qs.Error!void {
            const total = try validate.transpose3dBf16(src, dst, s_len, n_heads, d_head);
            const ticket = (try validateGraph(.transpose_bshd_to_bhsd, &.{src}, &.{dst}, null)).ticket();
            const root = w2.graph_wave2_transpose_bshd_to_bhsd.single;
            const pso = try compileGraph(ctx, .transpose_bshd_to_bhsd);
            const p: w2.Wave2TransposeBshdToBhsdParams = .{ .dim0 = s_len, .dim1 = n_heads, .dim2 = d_head };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(src, bufSlot(root, "src_buf"));
            try enc.setTensor(dst, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2TransposeBshdToBhsdParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeTransposeBhsdToBshd(ctx: *qs.Context, enc: *qs.Encoder, src: qs.Tensor, dst: qs.Tensor, s_len: u32, n_heads: u32, d_head: u32) qs.Error!void {
            const total = try validate.transpose3dBf16(src, dst, s_len, n_heads, d_head);
            const ticket = (try validateGraph(.transpose_bhsd_to_bshd, &.{src}, &.{dst}, null)).ticket();
            const root = w2.graph_wave2_transpose_bhsd_to_bshd.single;
            const pso = try compileGraph(ctx, .transpose_bhsd_to_bshd);
            const p: w2.Wave2TransposeBhsdToBshdParams = .{ .dim0 = s_len, .dim1 = n_heads, .dim2 = d_head };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(src, bufSlot(root, "src_buf"));
            try enc.setTensor(dst, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2TransposeBhsdToBshdParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeAttnGateMulBhsdToBshd(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            attn_bhsd: qs.Tensor,
            gate_bshd: qs.Tensor,
            out_bshd: qs.Tensor,
            s_len: u32,
            n_heads: u32,
            d_head: u32,
        ) qs.Error!void {
            const total = try validate.attnGateMulBhsdToBshd(attn_bhsd, gate_bshd, out_bshd, s_len, n_heads, d_head);
            const ticket = (try validateGraph(.attn_gate_mul_bhsd_to_bshd, &.{ attn_bhsd, gate_bshd }, &.{out_bshd}, null)).ticket();
            const root = w2.graph_wave2_attn_gate_mul_bhsd_to_bshd.single;
            const pso = try compileGraph(ctx, .attn_gate_mul_bhsd_to_bshd);
            const p: w2.Wave2AttnGateMulBhsdToBshdParams = .{ .dim0 = s_len, .dim1 = n_heads, .dim2 = d_head };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(attn_bhsd, bufSlot(root, "attn_bhsd"));
            try enc.setTensorReadOnly(gate_bshd, bufSlot(root, "gate_bshd"));
            try enc.setTensor(out_bshd, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2AttnGateMulBhsdToBshdParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeExtractStream0Bf16(ctx: *qs.Context, enc: *qs.Encoder, h_streams: qs.Tensor, dst: qs.Tensor, s_len: u32, hc: u32, hidden: u32) qs.Error!void {
            const total = try validate.extractStream0Bf16(h_streams, dst, s_len, hc, hidden);
            const ticket = (try validateGraph(.extract_stream0_bf16, &.{h_streams}, &.{dst}, null)).ticket();
            const root = w2.graph_wave2_extract_stream0_bf16.single;
            const pso = try compileGraph(ctx, .extract_stream0_bf16);
            const p: w2.Wave2ExtractStream0Bf16Params = .{ .dim0 = s_len, .dim1 = 1, .dim2 = hidden, .hc = hc };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(h_streams, bufSlot(root, "h_streams"));
            try enc.setTensor(dst, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2ExtractStream0Bf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeWriteStream0Bf16(ctx: *qs.Context, enc: *qs.Encoder, src: qs.Tensor, h_streams: qs.Tensor, s_len: u32, hc: u32, hidden: u32) qs.Error!void {
            const total = try validate.writeStream0Bf16(src, h_streams, s_len, hc, hidden);
            const ticket = (try validateGraph(.write_stream0_bf16, &.{src}, &.{h_streams}, null)).ticket();
            const root = w2.graph_wave2_write_stream0_bf16.single;
            const pso = try compileGraph(ctx, .write_stream0_bf16);
            const p: w2.Wave2WriteStream0Bf16Params = .{ .dim0 = s_len, .dim1 = 1, .dim2 = hidden, .hc = hc };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(src, bufSlot(root, "src_buf"));
            try enc.setTensor(h_streams, bufSlot(root, "h_streams"));
            try enc.setValue(w2.Wave2WriteStream0Bf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeHc4ExpandBf16(ctx: *qs.Context, enc: *qs.Encoder, src: qs.Tensor, dst: qs.Tensor, m_rows: u32, hc: u32, d_dim: u32) qs.Error!void {
            const total = try validate.hc4ExpandBf16(src, dst, m_rows, hc, d_dim);
            const ticket = (try validateGraph(.hc4_expand_bf16, &.{src}, &.{dst}, null)).ticket();
            const root = w2.graph_wave2_hc4_expand_bf16.single;
            const pso = try compileGraph(ctx, .hc4_expand_bf16);
            const p: w2.Wave2Hc4ExpandBf16Params = .{ .dim0 = m_rows, .dim1 = hc, .dim2 = d_dim };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(src, bufSlot(root, "src_buf"));
            try enc.setTensor(dst, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2Hc4ExpandBf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeCopyTapRowsBf16(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            src: qs.Tensor,
            dst: qs.Tensor,
            s_len: u32,
            pos_offset: u32,
            tap_idx: u32,
            n_taps: u32,
            hidden: u32,
        ) qs.Error!void {
            const total = try validate.copyTapRowsBf16(src, dst, s_len, pos_offset, tap_idx, n_taps, hidden);
            const ticket = (try validateGraph(.copy_tap_rows_bf16, &.{src}, &.{dst}, null)).ticket();
            const root = w2.graph_wave2_copy_tap_rows_bf16.single;
            const pso = try compileGraph(ctx, .copy_tap_rows_bf16);
            const p: w2.Wave2CopyTapRowsBf16Params = .{
                .dim0 = s_len,
                .dim1 = 1,
                .dim2 = hidden,
                .pos_offset = pos_offset,
                .tap_idx = tap_idx,
                .n_taps = n_taps,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(src, bufSlot(root, "src_buf"));
            try enc.setTensor(dst, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2CopyTapRowsBf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeDf2KvRingWriteBf16(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            src_k: qs.Tensor,
            src_v: qs.Tensor,
            dst_k: qs.Tensor,
            dst_v: qs.Tensor,
            hkv: u32,
            delta: u32,
            cap: u32,
            d_head: u32,
            sync_from: u32,
        ) qs.Error!void {
            const total = try validate.df2KvRingWriteBf16(src_k, src_v, dst_k, dst_v, hkv, delta, cap, d_head, sync_from);
            const ticket = (try validateGraph(.df2_kv_ring_write_bf16, &.{ src_k, src_v }, &.{ dst_k, dst_v }, null)).ticket();
            const root = w2.graph_wave2_df2_kv_ring_write_bf16.single;
            const pso = try compileGraph(ctx, .df2_kv_ring_write_bf16);
            const p: w2.Wave2Df2KvRingWriteBf16Params = .{
                .dim0 = hkv,
                .dim1 = delta,
                .dim2 = d_head,
                .cap = cap,
                .sync_from = sync_from,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(src_k, bufSlot(root, "src_buf"));
            try enc.setTensorReadOnly(src_v, bufSlot(root, "src_v"));
            try enc.setTensor(dst_k, bufSlot(root, "dst_k"));
            try enc.setTensor(dst_v, bufSlot(root, "dst_v"));
            try enc.setValue(w2.Wave2Df2KvRingWriteBf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeKvGatherContiguousBf16(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            src_cache: qs.Tensor,
            dst_contig: qs.Tensor,
            hkv: u32,
            kv_len: u32,
            cap: u32,
            d_head: u32,
        ) qs.Error!void {
            const total = try validate.kvGatherContiguousBf16(src_cache, dst_contig, hkv, kv_len, cap, d_head);
            const ticket = (try validateGraph(.kv_gather_contiguous_bf16, &.{src_cache}, &.{dst_contig}, null)).ticket();
            const root = w2.graph_wave2_kv_gather_contiguous_bf16.single;
            const pso = try compileGraph(ctx, .kv_gather_contiguous_bf16);
            const p: w2.Wave2KvGatherContiguousBf16Params = .{
                .dim0 = hkv,
                .dim1 = kv_len,
                .dim2 = d_head,
                .cap = cap,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(src_cache, bufSlot(root, "src_cache"));
            try enc.setTensor(dst_contig, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2KvGatherContiguousBf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeWriteCacheRowsBf16(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            src: qs.Tensor,
            dst: qs.Tensor,
            l_b: u32,
            src_row_off: u32,
            dst_pos_off: u32,
            dim: u32,
        ) qs.Error!void {
            const total = try validate.writeCacheRowsBf16(src, dst, l_b, src_row_off, dst_pos_off, dim);
            const ticket = (try validateGraph(.write_cache_rows_bf16, &.{src}, &.{dst}, null)).ticket();
            const root = w2.graph_wave2_write_cache_rows_bf16.single;
            const pso = try compileGraph(ctx, .write_cache_rows_bf16);
            const p: w2.Wave2WriteCacheRowsBf16Params = .{
                .dim0 = l_b,
                .dim1 = 1,
                .dim2 = dim,
                .src_row_off = src_row_off,
                .dst_pos_off = dst_pos_off,
            };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(src, bufSlot(root, "src_buf"));
            try enc.setTensor(dst, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2WriteCacheRowsBf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        /// Alias for `ds41_capture_row` (`dst[0..d_dim] = src[src_row * d_dim ..]`).
        pub fn encodeCaptureRowBf16(ctx: *qs.Context, enc: *qs.Encoder, src: qs.Tensor, dst: qs.Tensor, src_row: u32, d_dim: u32) qs.Error!void {
            return encodeWriteCacheRowsBf16(ctx, enc, src, dst, 1, src_row, 0, d_dim);
        }

        /// Alias for `q4_copy_bf16` (`dst[dst_off + i] = src[src_off + i]`).
        pub fn encodeCopyBf16(ctx: *qs.Context, enc: *qs.Encoder, src: qs.Tensor, src_off: u32, dst: qs.Tensor, dst_off: u32, count: u32) qs.Error!void {
            return encodeWriteCacheRowsBf16(ctx, enc, src, dst, count, src_off, dst_off, 1);
        }

        pub fn encodeHcWriteBf16(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            h_cur: qs.Tensor,
            branch_out: qs.Tensor,
            inj: qs.Tensor,
            h_next: qs.Tensor,
            s_len: u32,
            hc: u32,
            hidden: u32,
        ) qs.Error!void {
            const total = try validate.hcWriteBf16(h_cur, branch_out, inj, h_next, s_len, hc, hidden);
            const ticket = (try validateGraph(.hc_write_bf16, &.{ h_cur, branch_out, inj }, &.{}, h_next)).ticket();
            const root = w2.graph_wave2_hc_write_bf16.single;
            const pso = try compileGraph(ctx, .hc_write_bf16);
            const p: w2.Wave2HcWriteBf16Params = .{ .dim0 = s_len, .dim1 = hc, .dim2 = hidden };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(h_cur, bufSlot(root, "h_cur"));
            try enc.setTensorReadOnly(branch_out, bufSlot(root, "branch_out"));
            try enc.setTensorReadOnly(inj, bufSlot(root, "inj"));
            try enc.setTensor(h_next, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2HcWriteBf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        // ── Family 3: Row-Reduction / Norm / FWHT / Activation-Quant (`RowNormQuantCore`) ──

        pub fn encodeHeadRmsNormBhsd(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            src: qs.Tensor,
            norm_w: qs.Tensor,
            dst: qs.Tensor,
            s_len: u32,
            n_heads: u32,
            d_head: u32,
            eps: f32,
        ) qs.Error!void {
            try validate.headRmsNormBhsd(src, norm_w, dst, s_len, n_heads, d_head, eps);
            const ticket = (try validateGraph(.head_rmsnorm_bhsd, &.{ src, norm_w }, &.{}, dst)).ticket();
            const root = w2.graph_wave2_head_rmsnorm_bhsd.single;
            const pso = try compileGraph(ctx, .head_rmsnorm_bhsd);
            const p: w2.Wave2HeadRmsNormBhsdParams = .{ .dim0 = n_heads, .dim1 = s_len, .dim2 = d_head, .eps = eps };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(src, bufSlot(root, "src_buf"));
            try enc.setTensorReadOnly(norm_w, bufSlot(root, "norm_w"));
            try enc.setTensor(dst, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2HeadRmsNormBhsdParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ n_heads, s_len, 1 }, .{ 32, 1, 1 });
        }

        pub fn encodeH256RotateBf16(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            x_in: qs.Tensor,
            x_rot_out: qs.Tensor,
            m_rows: u32,
            k_dim: u32,
        ) qs.Error!void {
            const nb = try validate.h256RotateBf16(x_in, x_rot_out, m_rows, k_dim);
            const ticket = (try validateGraph(.h256_rotate_bf16, &.{x_in}, &.{}, x_rot_out)).ticket();
            const root = w2.graph_wave2_h256_rotate_bf16.single;
            const pso = try compileGraph(ctx, .h256_rotate_bf16);
            const p: w2.Wave2H256RotateBf16Params = .{ .dim0 = m_rows, .dim1 = nb, .dim2 = k_dim, .eps = 0.0 };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(x_in, bufSlot(root, "x_in"));
            try enc.setTensor(x_rot_out, bufSlot(root, "x_rot_out"));
            try enc.setValue(w2.Wave2H256RotateBf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ nb, m_rows, 1 }, .{ 32, 1, 1 });
        }

        pub fn encodeQuantActFg32(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            x_in: qs.Tensor,
            x_q: qs.Tensor,
            x_s: qs.Tensor,
            m_rows: u32,
            k_dim: u32,
            floor_s: f32,
        ) qs.Error!void {
            const nb32 = try validate.quantActFg32(x_in, x_q, x_s, m_rows, k_dim, floor_s);
            const ticket = (try validateGraph(.quant_act_fg32, &.{x_in}, &.{ x_q, x_s }, null)).ticket();
            const root = w2.graph_wave2_quant_act_fg32.single;
            const pso = try compileGraph(ctx, .quant_act_fg32);
            const p: w2.Wave2QuantActFg32Params = .{ .dim0 = m_rows, .dim1 = nb32, .dim2 = k_dim, .eps = floor_s };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensor(x_s, bufSlot(root, "x_s"));
            try enc.setTensorReadOnly(x_in, bufSlot(root, "x_in"));
            try enc.setTensor(x_q, bufSlot(root, "x_q"));
            try enc.setValue(w2.Wave2QuantActFg32Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ nb32, m_rows, 1 }, .{ 32, 1, 1 });
        }

        pub fn encodeQuantActB256f(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            x_in: qs.Tensor,
            x_q: qs.Tensor,
            x_s: qs.Tensor,
            m_rows: u32,
            k_dim: u32,
            floor_s: f32,
        ) qs.Error!void {
            const nb256 = try validate.quantActB256f(x_in, x_q, x_s, m_rows, k_dim, floor_s);
            const ticket = (try validateGraph(.quant_act_b256f, &.{x_in}, &.{ x_q, x_s }, null)).ticket();
            const root = w2.graph_wave2_quant_act_b256f.single;
            const pso = try compileGraph(ctx, .quant_act_b256f);
            const p: w2.Wave2QuantActB256fParams = .{ .dim0 = m_rows, .dim1 = nb256, .dim2 = k_dim, .eps = floor_s };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensor(x_s, bufSlot(root, "x_s"));
            try enc.setTensorReadOnly(x_in, bufSlot(root, "x_in"));
            try enc.setTensor(x_q, bufSlot(root, "x_q"));
            try enc.setValue(w2.Wave2QuantActB256fParams, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ nb256, m_rows, 1 }, .{ 32, 1, 1 });
        }

        pub fn encodeHc4CollapseBf16(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            h_in: qs.Tensor,
            dst: qs.Tensor,
            s_len: u32,
            hc: u32,
            hidden: u32,
        ) qs.Error!void {
            const total = try validate.hc4CollapseBf16(h_in, dst, s_len, hc, hidden);
            const ticket = (try validateGraph(.hc4_collapse_bf16, &.{h_in}, &.{dst}, null)).ticket();
            const root = w2.graph_wave2_hc4_collapse_bf16.single;
            const pso = try compileGraph(ctx, .hc4_collapse_bf16);
            const p: w2.Wave2Hc4CollapseBf16Params = .{ .dim0 = hc, .dim1 = s_len, .dim2 = hidden, .eps = 0.0 };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(h_in, bufSlot(root, "h_in"));
            try enc.setTensor(dst, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2Hc4CollapseBf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeHcGroupNormBf16(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            h_in: qs.Tensor,
            norm_w: qs.Tensor,
            n4_out: qs.Tensor,
            s_len: u32,
            hc: u32,
            hidden: u32,
            eps: f32,
        ) qs.Error!void {
            try validate.hcGroupNormBf16(h_in, norm_w, n4_out, s_len, hc, hidden, eps);
            const ticket = (try validateGraph(.hc_group_norm_bf16, &.{ h_in, norm_w }, &.{}, n4_out)).ticket();
            const root = w2.graph_wave2_hc_group_norm_bf16.single;
            const pso = try compileGraph(ctx, .hc_group_norm_bf16);
            const p: w2.Wave2HcGroupNormBf16Params = .{ .dim0 = hc, .dim1 = s_len, .dim2 = hidden, .eps = eps };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(h_in, bufSlot(root, "h_in"));
            try enc.setTensorReadOnly(norm_w, bufSlot(root, "norm_w"));
            try enc.setTensor(n4_out, bufSlot(root, "n4_out"));
            try enc.setValue(w2.Wave2HcGroupNormBf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ hc, s_len, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeHcDynamicMixBf16(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            up_in: qs.Tensor,
            n4_in: qs.Tensor,
            mixed_out: qs.Tensor,
            s_len: u32,
            hc: u32,
            hidden: u32,
        ) qs.Error!void {
            const total = try validate.hcDynamicMixBf16(up_in, n4_in, mixed_out, s_len, hc, hidden);
            const ticket = (try validateGraph(.hc_dynamic_mix_bf16, &.{ up_in, n4_in }, &.{mixed_out}, null)).ticket();
            const root = w2.graph_wave2_hc_dynamic_mix_bf16.single;
            const pso = try compileGraph(ctx, .hc_dynamic_mix_bf16);
            const p: w2.Wave2HcDynamicMixBf16Params = .{ .dim0 = hc, .dim1 = s_len, .dim2 = hidden, .eps = 0.0 };
            try enc.bindPipeline(ticket, pso);
            try enc.setTensorReadOnly(up_in, bufSlot(root, "up_in"));
            try enc.setTensorReadOnly(n4_in, bufSlot(root, "n4_in"));
            try enc.setTensor(mixed_out, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2HcDynamicMixBf16Params, &p, paramsSlot(root));
            try enc.launchThreadgroups(ticket, .{ ceilDivPos(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }
    };
}

test "wave2_ops: fail-closed InvalidShape validation across Families 1-3 (MapCore, StridedLayoutCore, RowNormQuantCore)" {
    const mk = struct {
        fn t(addr: usize, dims: []const i32, dt: qs.DType) qs.Tensor {
            return qs.Tensor.initContiguous(@ptrFromInt(addr), 0, null, dims, dt) catch unreachable;
        }
    }.t;

    // ── Family 1 (MapCore) ───────────────────────────────────────────────
    {
        const bf64 = mk(0x1000, &.{64}, .bfloat16);
        const bf32 = mk(0x2000, &.{32}, .bfloat16);
        const f32_64 = mk(0x3000, &.{64}, .float32);
        const f32_8 = mk(0x4000, &.{8}, .float32);
        const bf128 = mk(0x5000, &.{128}, .bfloat16);
        const bf8 = mk(0x6000, &.{8}, .bfloat16);

        try validate.siluBf16(bf64, bf64, 64, 1.0);
        try std.testing.expectError(error.InvalidShape, validate.siluBf16(bf64, bf32, 64, 1.0));
        try std.testing.expectError(error.InvalidShape, validate.siluBf16(f32_64, bf64, 64, 1.0));
        try std.testing.expectError(error.InvalidShape, validate.siluBf16(bf64, bf64, 0, 1.0));
        try std.testing.expectError(error.InvalidShape, validate.siluBf16(bf64, bf64, 64, std.math.nan(f32)));

        // Non-contiguous tensor rejected
        var strided = bf64;
        strided.ndim = 2;
        strided.shape = .{ 8, 8, 0, 0, 0, 0, 0, 0 };
        strided.strides = .{ 16, 1, 0, 0, 0, 0, 0, 0 };
        try std.testing.expectError(error.InvalidShape, validate.siluBf16(strided, bf64, 64, 1.0));

        try validate.hcInjActBf16(bf64, bf64, 64, 1.0);
        try std.testing.expectError(error.InvalidShape, validate.hcInjActBf16(bf64, bf32, 64, 1.0));

        _ = try validate.swigluSplitBf16(bf128, bf64, 4, 16);
        try std.testing.expectError(error.InvalidShape, validate.swigluSplitBf16(bf64, bf64, 4, 16));
        try std.testing.expectError(error.InvalidShape, validate.swigluSplitBf16(bf128, bf64, 0x10000, 0x10000)); // u32 overflow
        try std.testing.expectError(error.InvalidShape, validate.swigluSplitBf16(bf128, bf64, 1, 0x80000000)); // 2*inter u32 overflow

        try validate.clampedSwigluBf16(bf64, bf64, bf64, 64, 3.0);
        try std.testing.expectError(error.InvalidShape, validate.clampedSwigluBf16(bf64, bf32, bf64, 64, 3.0));

        _ = try validate.sharedExpertGateAddBf16(bf64, bf64, bf8, bf64, 4, 16);
        try std.testing.expectError(error.InvalidShape, validate.sharedExpertGateAddBf16(bf64, bf64, bf8, bf32, 4, 16));
        try std.testing.expectError(error.InvalidShape, validate.sharedExpertGateAddBf16(bf64, bf64, bf8, bf64, 16, 4)); // sg_logit needs 16

        _ = try validate.broadcastRowScaleF32(f32_8, f32_64, 8, 8);
        try std.testing.expectError(error.InvalidShape, validate.broadcastRowScaleF32(bf8, f32_64, 8, 8));
        try std.testing.expectError(error.InvalidShape, validate.broadcastRowScaleF32(f32_8, f32_8, 8, 8));

        _ = try validate.broadcastRowBf16(bf8, bf64, 8, 8);
        try std.testing.expectError(error.InvalidShape, validate.broadcastRowBf16(bf8, bf32, 8, 8));

        try validate.gdnGatesCompact(bf64, bf64, f32_64, f32_64, 64);
        try std.testing.expectError(error.InvalidShape, validate.gdnGatesCompact(bf64, bf64, bf64, f32_64, 64));

        _ = try validate.gdnHfGates(bf64, bf64, f32_8, bf8, f32_64, f32_64, 8, 8, false);
        _ = try validate.gdnHfGates(bf128, bf8, f32_8, bf8, f32_64, f32_64, 8, 8, true);
        try std.testing.expectError(error.InvalidShape, validate.gdnHfGates(bf64, bf8, f32_8, bf8, f32_64, f32_64, 8, 8, true)); // packed needs 2*s*hv=128
        try std.testing.expectError(error.InvalidShape, validate.gdnHfGates(bf64, bf32, f32_8, bf8, f32_64, f32_64, 8, 8, false));
    }

    // ── Family 2 (StridedLayoutCore) ─────────────────────────────────────
    {
        const bf256 = mk(0x10000, &.{256}, .bfloat16);
        const bf64 = mk(0x11000, &.{64}, .bfloat16);
        const bf16 = mk(0x12000, &.{16}, .bfloat16);
        const f32_256 = mk(0x13000, &.{256}, .float32);

        _ = try validate.transpose3dBf16(bf256, bf256, 4, 8, 8);
        try std.testing.expectError(error.InvalidShape, validate.transpose3dBf16(bf256, bf64, 4, 8, 8));
        try std.testing.expectError(error.InvalidShape, validate.transpose3dBf16(f32_256, bf256, 4, 8, 8));
        try std.testing.expectError(error.InvalidShape, validate.transpose3dBf16(bf256, bf256, 4096, 4096, 4096)); // u32 overflow

        _ = try validate.attnGateMulBhsdToBshd(bf256, bf256, bf256, 4, 8, 8);
        try std.testing.expectError(error.InvalidShape, validate.attnGateMulBhsdToBshd(bf256, bf64, bf256, 4, 8, 8));

        _ = try validate.extractStream0Bf16(bf256, bf64, 4, 4, 16);
        try std.testing.expectError(error.InvalidShape, validate.extractStream0Bf16(bf64, bf64, 4, 4, 16));
        _ = try validate.writeStream0Bf16(bf64, bf256, 4, 4, 16);
        try std.testing.expectError(error.InvalidShape, validate.writeStream0Bf16(bf64, bf64, 4, 4, 16));
        _ = try validate.hc4ExpandBf16(bf64, bf256, 4, 4, 16);
        try std.testing.expectError(error.InvalidShape, validate.hc4ExpandBf16(bf64, bf64, 4, 4, 16));

        _ = try validate.copyTapRowsBf16(bf64, bf256, 4, 0, 1, 4, 16);
        try std.testing.expectError(error.InvalidShape, validate.copyTapRowsBf16(bf64, bf256, 4, 0, 4, 4, 16)); // tap_idx >= n_taps
        try std.testing.expectError(error.InvalidShape, validate.copyTapRowsBf16(bf64, bf256, 4, 1, 0, 4, 16)); // dst needs 5*4*16=320

        _ = try validate.df2KvRingWriteBf16(bf64, bf64, bf256, bf256, 2, 4, 8, 8, 6);
        try std.testing.expectError(error.InvalidShape, validate.df2KvRingWriteBf16(bf64, bf64, bf256, bf256, 2, 4, 0, 8, 0)); // cap == 0
        try std.testing.expectError(error.InvalidShape, validate.df2KvRingWriteBf16(bf64, bf64, bf256, bf256, 2, 9, 8, 8, 0)); // delta > cap
        try std.testing.expectError(error.InvalidShape, validate.df2KvRingWriteBf16(bf64, bf64, bf256, bf256, 2, 4, 8, 8, std.math.maxInt(u32))); // sync_from + delta overflow

        _ = try validate.kvGatherContiguousBf16(bf256, bf64, 2, 4, 8, 8);
        try std.testing.expectError(error.InvalidShape, validate.kvGatherContiguousBf16(bf256, bf64, 2, 9, 8, 8)); // kv_len > cap

        _ = try validate.writeCacheRowsBf16(bf64, bf64, 2, 1, 2, 16);
        try std.testing.expectError(error.InvalidShape, validate.writeCacheRowsBf16(bf64, bf64, 2, 3, 0, 16)); // src_off + l_b = 5 > 4 rows
        try std.testing.expectError(error.InvalidShape, validate.writeCacheRowsBf16(bf64, bf64, 2, 0, 3, 16)); // dst_off + l_b = 5 > 4 rows

        _ = try validate.hcWriteBf16(bf256, bf64, bf16, bf256, 4, 4, 16);
        try std.testing.expectError(error.InvalidShape, validate.hcWriteBf16(bf256, bf64, bf16, bf64, 4, 4, 16));
    }

    // ── Family 3 (RowNormQuantCore) ──────────────────────────────────────
    {
        const bf512 = mk(0x20000, &.{ 2, 256 }, .bfloat16);
        const bf256 = mk(0x21000, &.{256}, .bfloat16);
        const bf64 = mk(0x22000, &.{64}, .bfloat16);
        const i8_512 = mk(0x23000, &.{ 2, 256 }, .int8);
        const f32_16 = mk(0x24000, &.{16}, .float32);
        const f32_2 = mk(0x25000, &.{2}, .float32);

        try validate.headRmsNormBhsd(bf512, bf64, bf512, 4, 2, 64, 1e-6);
        try std.testing.expectError(error.InvalidShape, validate.headRmsNormBhsd(bf512, bf64, bf512, 4, 2, 64, -1.0));
        try std.testing.expectError(error.InvalidShape, validate.headRmsNormBhsd(bf512, bf64, bf256, 4, 2, 64, 1e-6));

        // H256 capacity / divisibility check
        _ = try validate.h256RotateBf16(bf512, bf512, 2, 256);
        try std.testing.expectError(error.InvalidShape, validate.h256RotateBf16(bf512, bf512, 1, 260)); // k_dim % 256 != 0
        try std.testing.expectError(error.InvalidShape, validate.h256RotateBf16(bf512, bf256, 2, 256)); // undersized out

        // QuantActFg32 & QuantActB256f divisibility + dtype checks
        _ = try validate.quantActFg32(bf512, i8_512, f32_16, 2, 256, 1e-6);
        try std.testing.expectError(error.InvalidShape, validate.quantActFg32(bf512, i8_512, f32_16, 2, 240, 1e-6)); // k_dim % 32 != 0
        try std.testing.expectError(error.InvalidShape, validate.quantActFg32(bf512, bf512, f32_16, 2, 256, 1e-6)); // wrong dtype for x_q

        _ = try validate.quantActB256f(bf512, i8_512, f32_2, 2, 256, 1e-6);
        try std.testing.expectError(error.InvalidShape, validate.quantActB256f(bf512, i8_512, f32_2, 1, 128, 1e-6)); // k_dim % 256 != 0
        try std.testing.expectError(error.InvalidShape, validate.quantActB256f(bf512, i8_512, f32_2, 4, 256, 1e-6)); // undersized x_s/x_in

        _ = try validate.hc4CollapseBf16(bf512, bf256, 2, 4, 64);
        try std.testing.expectError(error.InvalidShape, validate.hc4CollapseBf16(bf512, bf64, 2, 4, 64));

        try validate.hcGroupNormBf16(bf512, bf256, bf512, 2, 4, 64, 1e-6);
        try std.testing.expectError(error.InvalidShape, validate.hcGroupNormBf16(bf512, bf64, bf512, 2, 4, 64, 1e-6));

        _ = try validate.hcDynamicMixBf16(bf512, bf512, bf256, 2, 4, 64);
        try std.testing.expectError(error.InvalidShape, validate.hcDynamicMixBf16(bf512, bf256, bf256, 2, 4, 64));
    }
}
