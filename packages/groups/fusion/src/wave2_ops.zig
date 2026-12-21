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

fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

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
            if (count == 0) return;
            const root = w2.graph_wave2_silu_bf16.single;
            const pso = try compileGraph(ctx, .silu_bf16);
            const p: w2.Wave2SiluBf16Params = .{ .total_elems = count, .scale = scale };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(src, bufSlot(root, "x_in"));
            try enc.setTensor(dst, bufSlot(root, "out_buf"));
            try enc.setValue(w2.Wave2SiluBf16Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(count, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeHcInjActBf16(ctx: *qs.Context, enc: *qs.Encoder, raw_inj: qs.Tensor, inj_out: qs.Tensor, count: u32, scale: f32) qs.Error!void {
            if (count == 0) return;
            const root = w2.graph_wave2_hc_inj_act_bf16.single;
            const pso = try compileGraph(ctx, .hc_inj_act_bf16);
            const p: w2.Wave2HcInjActBf16Params = .{ .total_elems = count, .scale = scale };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(raw_inj, bufSlot(root, "x_in"));
            try enc.setTensor(inj_out, bufSlot(root, "out_buf"));
            try enc.setValue(w2.Wave2HcInjActBf16Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(count, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeSwigluSplitBf16(ctx: *qs.Context, enc: *qs.Encoder, gate_up: qs.Tensor, act_out: qs.Tensor, m_rows: u32, inter: u32) qs.Error!void {
            const total = m_rows * inter;
            if (total == 0) return;
            const root = w2.graph_wave2_swiglu_split_bf16.single;
            const pso = try compileGraph(ctx, .swiglu_split_bf16);
            const p: w2.Wave2SwigluSplitBf16Params = .{ .total_elems = total, .inter = inter };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(gate_up, bufSlot(root, "gate_up"));
            try enc.setTensor(act_out, bufSlot(root, "out_buf"));
            try enc.setValue(w2.Wave2SwigluSplitBf16Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeClampedSwigluBf16(ctx: *qs.Context, enc: *qs.Encoder, gate: qs.Tensor, up: qs.Tensor, out: qs.Tensor, count: u32, limit: f32) qs.Error!void {
            if (count == 0) return;
            const root = w2.graph_wave2_clamped_swiglu_bf16.single;
            const pso = try compileGraph(ctx, .clamped_swiglu_bf16);
            const p: w2.Wave2ClampedSwigluBf16Params = .{ .total_elems = count, .limit = limit };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(gate, bufSlot(root, "gate"));
            try enc.setTensorReadOnly(up, bufSlot(root, "up"));
            try enc.setTensor(out, bufSlot(root, "out_buf"));
            try enc.setValue(w2.Wave2ClampedSwigluBf16Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(count, 256), 1, 1 }, .{ 256, 1, 1 });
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
            const total = s_len * hidden;
            if (total == 0) return;
            const root = w2.graph_wave2_shared_expert_gate_add_bf16.single;
            const pso = try compileGraph(ctx, .shared_expert_gate_add_bf16);
            const p: w2.Wave2SharedExpertGateAddBf16Params = .{ .total_elems = total, .hidden = hidden };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(routed, bufSlot(root, "routed"));
            try enc.setTensorReadOnly(shared_down, bufSlot(root, "shared_down"));
            try enc.setTensorReadOnly(sg_logit, bufSlot(root, "sg_logit"));
            try enc.setTensor(out, bufSlot(root, "out_buf"));
            try enc.setValue(w2.Wave2SharedExpertGateAddBf16Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeBroadcastRowScaleF32(ctx: *qs.Context, enc: *qs.Encoder, s_row: qs.Tensor, s_blk: qs.Tensor, m_rows: u32, nb: u32) qs.Error!void {
            const total = m_rows * nb;
            if (total == 0) return;
            const root = w2.graph_wave2_broadcast_row_scale_f32.single;
            const pso = try compileGraph(ctx, .broadcast_row_scale_f32);
            const p: w2.Wave2BroadcastRowScaleF32Params = .{ .total_elems = total, .m_rows = m_rows };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(s_row, bufSlot(root, "s_row"));
            try enc.setTensor(s_blk, bufSlot(root, "s_blk"));
            try enc.setValue(w2.Wave2BroadcastRowScaleF32Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        /// Alias for `q4_broadcast_f32` (`dst[gid] = src[gid % cols]`).
        pub fn encodeBroadcastF32(ctx: *qs.Context, enc: *qs.Encoder, src: qs.Tensor, dst: qs.Tensor, rows: u32, cols: u32) qs.Error!void {
            return encodeBroadcastRowScaleF32(ctx, enc, src, dst, cols, rows);
        }

        pub fn encodeBroadcastRowBf16(ctx: *qs.Context, enc: *qs.Encoder, src_row: qs.Tensor, dst: qs.Tensor, rows: u32, cols: u32) qs.Error!void {
            const total = rows * cols;
            if (total == 0) return;
            const root = w2.graph_wave2_broadcast_row_bf16.single;
            const pso = try compileGraph(ctx, .broadcast_row_bf16);
            const p: w2.Wave2BroadcastRowBf16Params = .{ .total_elems = total, .cols = cols };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(src_row, bufSlot(root, "src_row"));
            try enc.setTensor(dst, bufSlot(root, "out_buf"));
            try enc.setValue(w2.Wave2BroadcastRowBf16Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 });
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
            if (count == 0) return;
            const root = w2.graph_wave2_gdn_gates_compact.single;
            const pso = try compileGraph(ctx, .gdn_gates_compact);
            const p: w2.Wave2GdnGatesCompactParams = .{ .total_elems = count };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(a_raw, bufSlot(root, "a_raw"));
            try enc.setTensorReadOnly(b_raw, bufSlot(root, "b_raw"));
            try enc.setTensor(g_out, bufSlot(root, "g_out"));
            try enc.setTensor(beta_out, bufSlot(root, "beta_out"));
            try enc.setValue(w2.Wave2GdnGatesCompactParams, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(count, 256), 1, 1 }, .{ 256, 1, 1 });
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
            const total = s_len * hv;
            if (total == 0) return;
            const root = w2.graph_wave2_gdn_hf_gates.single;
            const pso = try compileGraph(ctx, .gdn_hf_gates);
            const p: w2.Wave2GdnHfGatesParams = .{
                .total_elems = total,
                .hv = hv,
                .packed_ba = if (packed_ba) 1 else 0,
            };
            enc.setPipeline(pso);
            // When `packed_ba == true`, `a_or_ba` has `2 * s_len * hv >= s_len * hv` elements so binding it
            // to `b_sep` guarantees safe in-bounds reads without requiring a separate full-size dummy buffer.
            try enc.setTensorReadOnly(if (packed_ba) a_or_ba else b_sep, bufSlot(root, "b_sep"));
            try enc.setTensorReadOnly(a_or_ba, bufSlot(root, "a_or_ba"));
            try enc.setTensorReadOnly(a_log, bufSlot(root, "a_log"));
            try enc.setTensorReadOnly(dt_bias, bufSlot(root, "dt_bias"));
            try enc.setTensor(g_out, bufSlot(root, "g_out"));
            try enc.setTensor(beta_out, bufSlot(root, "beta_out"));
            try enc.setValue(w2.Wave2GdnHfGatesParams, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        // ── Family 2: ND Strided Layout / Transpose / Ring-Write (`StridedLayoutCore`) ──

        pub fn encodeTransposeBshdToBhsd(ctx: *qs.Context, enc: *qs.Encoder, src: qs.Tensor, dst: qs.Tensor, s_len: u32, n_heads: u32, d_head: u32) qs.Error!void {
            const total = s_len * n_heads * d_head;
            if (total == 0) return;
            const root = w2.graph_wave2_transpose_bshd_to_bhsd.single;
            const pso = try compileGraph(ctx, .transpose_bshd_to_bhsd);
            const p: w2.Wave2TransposeBshdToBhsdParams = .{ .dim0 = s_len, .dim1 = n_heads, .dim2 = d_head };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(src, bufSlot(root, "src_buf"));
            try enc.setTensor(dst, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2TransposeBshdToBhsdParams, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeTransposeBhsdToBshd(ctx: *qs.Context, enc: *qs.Encoder, src: qs.Tensor, dst: qs.Tensor, s_len: u32, n_heads: u32, d_head: u32) qs.Error!void {
            const total = s_len * n_heads * d_head;
            if (total == 0) return;
            const root = w2.graph_wave2_transpose_bhsd_to_bshd.single;
            const pso = try compileGraph(ctx, .transpose_bhsd_to_bshd);
            const p: w2.Wave2TransposeBhsdToBshdParams = .{ .dim0 = s_len, .dim1 = n_heads, .dim2 = d_head };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(src, bufSlot(root, "src_buf"));
            try enc.setTensor(dst, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2TransposeBhsdToBshdParams, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 });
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
            const total = s_len * n_heads * d_head;
            if (total == 0) return;
            const root = w2.graph_wave2_attn_gate_mul_bhsd_to_bshd.single;
            const pso = try compileGraph(ctx, .attn_gate_mul_bhsd_to_bshd);
            const p: w2.Wave2AttnGateMulBhsdToBshdParams = .{ .dim0 = s_len, .dim1 = n_heads, .dim2 = d_head };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(attn_bhsd, bufSlot(root, "attn_bhsd"));
            try enc.setTensorReadOnly(gate_bshd, bufSlot(root, "gate_bshd"));
            try enc.setTensor(out_bshd, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2AttnGateMulBhsdToBshdParams, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeExtractStream0Bf16(ctx: *qs.Context, enc: *qs.Encoder, h_streams: qs.Tensor, dst: qs.Tensor, s_len: u32, hc: u32, hidden: u32) qs.Error!void {
            const total = s_len * hidden;
            if (total == 0) return;
            const root = w2.graph_wave2_extract_stream0_bf16.single;
            const pso = try compileGraph(ctx, .extract_stream0_bf16);
            const p: w2.Wave2ExtractStream0Bf16Params = .{ .dim0 = s_len, .dim1 = 1, .dim2 = hidden, .hc = hc };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(h_streams, bufSlot(root, "h_streams"));
            try enc.setTensor(dst, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2ExtractStream0Bf16Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeWriteStream0Bf16(ctx: *qs.Context, enc: *qs.Encoder, src: qs.Tensor, h_streams: qs.Tensor, s_len: u32, hc: u32, hidden: u32) qs.Error!void {
            const total = s_len * hidden;
            if (total == 0) return;
            const root = w2.graph_wave2_write_stream0_bf16.single;
            const pso = try compileGraph(ctx, .write_stream0_bf16);
            const p: w2.Wave2WriteStream0Bf16Params = .{ .dim0 = s_len, .dim1 = 1, .dim2 = hidden, .hc = hc };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(src, bufSlot(root, "src_buf"));
            try enc.setTensor(h_streams, bufSlot(root, "h_streams"));
            try enc.setValue(w2.Wave2WriteStream0Bf16Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }

        pub fn encodeHc4ExpandBf16(ctx: *qs.Context, enc: *qs.Encoder, src: qs.Tensor, dst: qs.Tensor, m_rows: u32, hc: u32, d_dim: u32) qs.Error!void {
            const total = m_rows * hc * d_dim;
            if (total == 0) return;
            const root = w2.graph_wave2_hc4_expand_bf16.single;
            const pso = try compileGraph(ctx, .hc4_expand_bf16);
            const p: w2.Wave2Hc4ExpandBf16Params = .{ .dim0 = m_rows, .dim1 = hc, .dim2 = d_dim };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(src, bufSlot(root, "src_buf"));
            try enc.setTensor(dst, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2Hc4ExpandBf16Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 });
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
            const total = s_len * hidden;
            if (total == 0) return;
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
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(src, bufSlot(root, "src_buf"));
            try enc.setTensor(dst, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2CopyTapRowsBf16Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 });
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
            const total = hkv * delta * d_head;
            if (total == 0) return;
            const root = w2.graph_wave2_df2_kv_ring_write_bf16.single;
            const pso = try compileGraph(ctx, .df2_kv_ring_write_bf16);
            const p: w2.Wave2Df2KvRingWriteBf16Params = .{
                .dim0 = hkv,
                .dim1 = delta,
                .dim2 = d_head,
                .cap = cap,
                .sync_from = sync_from,
            };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(src_k, bufSlot(root, "src_buf"));
            try enc.setTensorReadOnly(src_v, bufSlot(root, "src_v"));
            try enc.setTensor(dst_k, bufSlot(root, "dst_k"));
            try enc.setTensor(dst_v, bufSlot(root, "dst_v"));
            try enc.setValue(w2.Wave2Df2KvRingWriteBf16Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 });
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
            const total = hkv * kv_len * d_head;
            if (total == 0) return;
            const root = w2.graph_wave2_kv_gather_contiguous_bf16.single;
            const pso = try compileGraph(ctx, .kv_gather_contiguous_bf16);
            const p: w2.Wave2KvGatherContiguousBf16Params = .{
                .dim0 = hkv,
                .dim1 = kv_len,
                .dim2 = d_head,
                .cap = cap,
            };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(src_cache, bufSlot(root, "src_cache"));
            try enc.setTensor(dst_contig, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2KvGatherContiguousBf16Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 });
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
            const total = l_b * dim;
            if (total == 0) return;
            const root = w2.graph_wave2_write_cache_rows_bf16.single;
            const pso = try compileGraph(ctx, .write_cache_rows_bf16);
            const p: w2.Wave2WriteCacheRowsBf16Params = .{
                .dim0 = l_b,
                .dim1 = 1,
                .dim2 = dim,
                .src_row_off = src_row_off,
                .dst_pos_off = dst_pos_off,
            };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(src, bufSlot(root, "src_buf"));
            try enc.setTensor(dst, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2WriteCacheRowsBf16Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 });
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
            const total = s_len * hc * hidden;
            if (total == 0) return;
            const root = w2.graph_wave2_hc_write_bf16.single;
            const pso = try compileGraph(ctx, .hc_write_bf16);
            const p: w2.Wave2HcWriteBf16Params = .{ .dim0 = s_len, .dim1 = hc, .dim2 = hidden };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(h_cur, bufSlot(root, "h_cur"));
            try enc.setTensorReadOnly(branch_out, bufSlot(root, "branch_out"));
            try enc.setTensorReadOnly(inj, bufSlot(root, "inj"));
            try enc.setTensor(h_next, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2HcWriteBf16Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 });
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
            if (s_len == 0 or n_heads == 0 or d_head == 0) return;
            const root = w2.graph_wave2_head_rmsnorm_bhsd.single;
            const pso = try compileGraph(ctx, .head_rmsnorm_bhsd);
            const p: w2.Wave2HeadRmsNormBhsdParams = .{ .dim0 = n_heads, .dim1 = s_len, .dim2 = d_head, .eps = eps };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(src, bufSlot(root, "src_buf"));
            try enc.setTensorReadOnly(norm_w, bufSlot(root, "norm_w"));
            try enc.setTensor(dst, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2HeadRmsNormBhsdParams, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ n_heads, s_len, 1 }, .{ 32, 1, 1 });
        }

        pub fn encodeH256RotateBf16(
            ctx: *qs.Context,
            enc: *qs.Encoder,
            x_in: qs.Tensor,
            x_rot_out: qs.Tensor,
            m_rows: u32,
            k_dim: u32,
        ) qs.Error!void {
            if (m_rows == 0 or k_dim == 0 or (k_dim % 256) != 0) return qs.Error.InvalidShape;
            const nb = k_dim / 256;
            const root = w2.graph_wave2_h256_rotate_bf16.single;
            const pso = try compileGraph(ctx, .h256_rotate_bf16);
            const p: w2.Wave2H256RotateBf16Params = .{ .dim0 = m_rows, .dim1 = nb, .dim2 = k_dim, .eps = 0.0 };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(x_in, bufSlot(root, "x_in"));
            try enc.setTensor(x_rot_out, bufSlot(root, "x_rot_out"));
            try enc.setValue(w2.Wave2H256RotateBf16Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ nb, m_rows, 1 }, .{ 32, 1, 1 });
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
            if (m_rows == 0 or k_dim == 0 or (k_dim % 32) != 0) return qs.Error.InvalidShape;
            const nb32 = k_dim / 32;
            const root = w2.graph_wave2_quant_act_fg32.single;
            const pso = try compileGraph(ctx, .quant_act_fg32);
            const p: w2.Wave2QuantActFg32Params = .{ .dim0 = m_rows, .dim1 = nb32, .dim2 = k_dim, .eps = floor_s };
            enc.setPipeline(pso);
            try enc.setTensor(x_s, bufSlot(root, "x_s"));
            try enc.setTensorReadOnly(x_in, bufSlot(root, "x_in"));
            try enc.setTensor(x_q, bufSlot(root, "x_q"));
            try enc.setValue(w2.Wave2QuantActFg32Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ nb32, m_rows, 1 }, .{ 32, 1, 1 });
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
            if (m_rows == 0 or k_dim == 0 or (k_dim % 256) != 0) return qs.Error.InvalidShape;
            const nb256 = k_dim / 256;
            const root = w2.graph_wave2_quant_act_b256f.single;
            const pso = try compileGraph(ctx, .quant_act_b256f);
            const p: w2.Wave2QuantActB256fParams = .{ .dim0 = m_rows, .dim1 = nb256, .dim2 = k_dim, .eps = floor_s };
            enc.setPipeline(pso);
            try enc.setTensor(x_s, bufSlot(root, "x_s"));
            try enc.setTensorReadOnly(x_in, bufSlot(root, "x_in"));
            try enc.setTensor(x_q, bufSlot(root, "x_q"));
            try enc.setValue(w2.Wave2QuantActB256fParams, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ nb256, m_rows, 1 }, .{ 32, 1, 1 });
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
            const total = s_len * hidden;
            if (total == 0 or hc == 0) return;
            const root = w2.graph_wave2_hc4_collapse_bf16.single;
            const pso = try compileGraph(ctx, .hc4_collapse_bf16);
            const p: w2.Wave2Hc4CollapseBf16Params = .{ .dim0 = hc, .dim1 = s_len, .dim2 = hidden, .eps = 0.0 };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(h_in, bufSlot(root, "h_in"));
            try enc.setTensor(dst, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2Hc4CollapseBf16Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 });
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
            if (s_len == 0 or hc == 0 or hidden == 0) return;
            const root = w2.graph_wave2_hc_group_norm_bf16.single;
            const pso = try compileGraph(ctx, .hc_group_norm_bf16);
            const p: w2.Wave2HcGroupNormBf16Params = .{ .dim0 = hc, .dim1 = s_len, .dim2 = hidden, .eps = eps };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(h_in, bufSlot(root, "h_in"));
            try enc.setTensorReadOnly(norm_w, bufSlot(root, "norm_w"));
            try enc.setTensor(n4_out, bufSlot(root, "n4_out"));
            try enc.setValue(w2.Wave2HcGroupNormBf16Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ hc, s_len, 1 }, .{ 256, 1, 1 });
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
            const total = s_len * hidden;
            if (total == 0 or hc == 0) return;
            const root = w2.graph_wave2_hc_dynamic_mix_bf16.single;
            const pso = try compileGraph(ctx, .hc_dynamic_mix_bf16);
            const p: w2.Wave2HcDynamicMixBf16Params = .{ .dim0 = hc, .dim1 = s_len, .dim2 = hidden, .eps = 0.0 };
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(up_in, bufSlot(root, "up_in"));
            try enc.setTensorReadOnly(n4_in, bufSlot(root, "n4_in"));
            try enc.setTensor(mixed_out, bufSlot(root, "dst_buf"));
            try enc.setValue(w2.Wave2HcDynamicMixBf16Params, &p, paramsSlot(root));
            try enc.dispatchThreadgroups(.{ ceilDiv(total, 256), 1, 1 }, .{ 256, 1, 1 });
        }
    };
}
