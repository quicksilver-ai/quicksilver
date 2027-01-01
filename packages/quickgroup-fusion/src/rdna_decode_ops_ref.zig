// SPDX-License-Identifier: Apache-2.0
//! Single-owner CPU references and ABI parameter structs for standalone `.qk.hpp`
//! Qwen4 RDNA Form A decode kernels in `quickgroup-fusion` (#207):
//!   - `qs_fusion_gdn_norm_gate_q8_f32` (GDN output RMSNorm D=128 * sigmoid(z) -> Q8_1 F32)
//!   - `qs_fusion_ple_conv_add_f32` (PLE dilated causal conv1d k=4, dil=3, hist=9, f16 w + SiLU + add + checkpoints)
//!   - `qs_fusion_hc_comb_norm_q8_f32` (fused HC combine + optional shared expert + grouped RMSNorm D=2048 + Q8_1 F32)

const std = @import("std");
const qf = @import("quickformats");
const common_header = @import("quickgroup_common_header");
pub const standalone_msl = @import("quickgroup_fusion_standalone_msl");

pub const Error = error{
    InvalidShape,
    OutputTooSmall,
};

// ── Single-source ABI parameter structs (`packages/quickgroup-fusion/qs_rdna_decode_ops_abi.zig`, #519 D1) ──

pub const rdna_decode_ops_abi = standalone_msl.rdna_decode_ops_abi;
pub const GdnNormGateQ8Params = rdna_decode_ops_abi.GdnNormGateQ8Params;
pub const PleConvAddParams = rdna_decode_ops_abi.PleConvAddParams;
pub const HcCombNormQ8Params = rdna_decode_ops_abi.HcCombNormQ8Params;

comptime {
    if (@sizeOf(GdnNormGateQ8Params) != 32) @compileError("GdnNormGateQ8Params size mismatch");
    if (@offsetOf(GdnNormGateQ8Params, "B") != 0) @compileError("GdnNormGateQ8Params.B offset");
    if (@offsetOf(GdnNormGateQ8Params, "v_heads") != 4) @compileError("GdnNormGateQ8Params.v_heads offset");
    if (@offsetOf(GdnNormGateQ8Params, "out_row_stride_elems") != 8) @compileError("GdnNormGateQ8Params.out_row_stride_elems offset");
    if (@offsetOf(GdnNormGateQ8Params, "out_offset_elems") != 12) @compileError("GdnNormGateQ8Params.out_offset_elems offset");
    if (@offsetOf(GdnNormGateQ8Params, "z_row_stride_elems") != 16) @compileError("GdnNormGateQ8Params.z_row_stride_elems offset");
    if (@offsetOf(GdnNormGateQ8Params, "out_q8_row_stride_bytes") != 20) @compileError("GdnNormGateQ8Params.out_q8_row_stride_bytes offset");
    if (@offsetOf(GdnNormGateQ8Params, "eps") != 24) @compileError("GdnNormGateQ8Params.eps offset");
    if (@offsetOf(GdnNormGateQ8Params, "_pad") != 28) @compileError("GdnNormGateQ8Params._pad offset");

    if (@sizeOf(PleConvAddParams) != 16) @compileError("PleConvAddParams size mismatch");
    if (@offsetOf(PleConvAddParams, "B") != 0) @compileError("PleConvAddParams.B offset");
    if (@offsetOf(PleConvAddParams, "channels") != 4) @compileError("PleConvAddParams.channels offset");
    if (@offsetOf(PleConvAddParams, "write_checkpoints") != 8) @compileError("PleConvAddParams.write_checkpoints offset");
    if (@offsetOf(PleConvAddParams, "_pad") != 12) @compileError("PleConvAddParams._pad offset");

    if (@sizeOf(HcCombNormQ8Params) != 32) @compileError("HcCombNormQ8Params size mismatch");
    if (@offsetOf(HcCombNormQ8Params, "B") != 0) @compileError("HcCombNormQ8Params.B offset");
    if (@offsetOf(HcCombNormQ8Params, "dim") != 4) @compileError("HcCombNormQ8Params.dim offset");
    if (@offsetOf(HcCombNormQ8Params, "inject_stride_elems") != 8) @compileError("HcCombNormQ8Params.inject_stride_elems offset");
    if (@offsetOf(HcCombNormQ8Params, "shexp_gate_stride_elems") != 12) @compileError("HcCombNormQ8Params.shexp_gate_stride_elems offset");
    if (@offsetOf(HcCombNormQ8Params, "has_shexp") != 16) @compileError("HcCombNormQ8Params.has_shexp offset");
    if (@offsetOf(HcCombNormQ8Params, "eps") != 20) @compileError("HcCombNormQ8Params.eps offset");
    if (@offsetOf(HcCombNormQ8Params, "_pad0") != 24) @compileError("HcCombNormQ8Params._pad0 offset");
    if (@offsetOf(HcCombNormQ8Params, "_pad1") != 28) @compileError("HcCombNormQ8Params._pad1 offset");
}

fn expF32Portable(x: f32) f32 {
    if (std.math.isNan(x)) return x;
    if (x <= -88.72283935546875) return 0.0;
    if (x >= 88.72283935546875) return std.math.inf(f32);
    const scaled = x * 1.4426950408889634;
    // IEEE round-to-nearest-even (mirrors qs_rint_rne)
    const fl = @floor(scaled);
    const frac = scaled - fl;
    const kf: f32 = if (frac > 0.5) fl + 1.0 else if (frac < 0.5) fl else if (@mod(fl, 2.0) == 0.0) fl else fl + 1.0;
    const k: i32 = @intFromFloat(kf);
    const ln2_hi: f32 = 0.693145751953125;
    const ln2_lo: f32 = 1.428606765330187045e-6;
    const r: f32 = (x - kf * ln2_hi) - kf * ln2_lo;
    var p: f32 = 1.98412698e-4;
    p = p * r + 1.38888889e-3;
    p = p * r + 8.33333333e-3;
    p = p * r + 4.16666667e-2;
    p = p * r + 1.66666667e-1;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    if (k < -126) {
        const s1: f32 = @bitCast(@as(u32, @intCast(k + 191)) << 23);
        const s2: f32 = @bitCast(@as(u32, 63) << 23);
        return (p * s1) * s2;
    }
    if (k > 127) {
        const s1: f32 = @bitCast(@as(u32, @intCast(k + 63)) << 23);
        const s2: f32 = @bitCast(@as(u32, 191) << 23);
        return (p * s1) * s2;
    }
    const scale: f32 = @bitCast(@as(u32, @intCast(k + 127)) << 23);
    return p * scale;
}

fn sigmoidF32(x: f32) f32 {
    if (x >= 0.0) return 1.0 / (1.0 + expF32Portable(-x));
    const e = expF32Portable(x);
    return e / (1.0 + e);
}

fn siluF32(x: f32) f32 {
    return x * sigmoidF32(x);
}

fn f16BitsToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

fn treeSum32(vals: *[32]f32) f32 {
    var stride: usize = 16;
    while (stride > 0) : (stride >>= 1) {
        for (0..stride) |i| {
            vals[i] = vals[i] + vals[i + stride];
        }
    }
    return vals[0];
}

fn treeSum256(vals: *[256]f32) f32 {
    var stride: usize = 128;
    while (stride > 0) : (stride >>= 1) {
        for (0..stride) |i| {
            vals[i] = vals[i] + vals[i + stride];
        }
    }
    return vals[0];
}

// ── 1. GDN Output RMSNorm * Sigmoid(z) -> Q8_1 F32 ──────────────────────────

pub fn gdnNormGateQ8Ref(
    out_in: []const f32,
    ssm_norm: []const f32,
    z_in: []const f32,
    out_q8: []u8,
    p: GdnNormGateQ8Params,
) Error!void {
    if (p.B == 0 or p.v_heads == 0) return Error.InvalidShape;
    if (ssm_norm.len < 128) return Error.InvalidShape;
    const need_out = (@as(usize, p.B) - 1) * @as(usize, p.out_row_stride_elems) + @as(usize, p.out_offset_elems) + @as(usize, p.v_heads) * 128;
    const need_z = (@as(usize, p.B) - 1) * @as(usize, p.z_row_stride_elems) + @as(usize, p.v_heads) * 128;
    const need_q8 = (@as(usize, p.B) - 1) * @as(usize, p.out_q8_row_stride_bytes) + @as(usize, p.v_heads) * 4 * 40;
    if (out_in.len < need_out or z_in.len < need_z) return Error.InvalidShape;
    if (out_q8.len < need_q8) return Error.OutputTooSmall;

    for (0..p.B) |tok| {
        for (0..p.v_heads) |hv| {
            const out_base = tok * @as(usize, p.out_row_stride_elems) + @as(usize, p.out_offset_elems) + hv * 128;
            const z_base = tok * @as(usize, p.z_row_stride_elems) + hv * 128;
            var lane_sq: [32]f32 = undefined;
            for (0..32) |lane| {
                const v0 = out_in[out_base + lane];
                const v1 = out_in[out_base + 32 + lane];
                const v2 = out_in[out_base + 64 + lane];
                const v3 = out_in[out_base + 96 + lane];
                lane_sq[lane] = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            }
            const sum_sq = treeSum32(&lane_sq);
            const inv_rms: f32 = 1.0 / @sqrt(sum_sq * (1.0 / 128.0) + p.eps);

            const q8_head_base = tok * @as(usize, p.out_q8_row_stride_bytes) + hv * 4 * 40;
            for (0..4) |c| {
                var blk_y: [32]f32 = undefined;
                for (0..32) |lane| {
                    const idx = c * 32 + lane;
                    blk_y[lane] = out_in[out_base + idx] * inv_rms * ssm_norm[idx] * sigmoidF32(z_in[z_base + idx]);
                }
                const boff = q8_head_base + c * 40;
                const blk = qf.quantizeQ8_1F32(&blk_y);
                @memcpy(out_q8[boff .. boff + 40], std.mem.asBytes(&blk));
            }
        }
    }
}

// ── 2. PLE Dilated Causal Conv1d + SiLU + Residual Add ──────────────────────

pub fn pleConvAddRef(
    hidden: []f32,
    gated: []const f32,
    normed: []const f32,
    hist_in: []const f32,
    w_f16: []const u16,
    hist_out: []f32,
    p: PleConvAddParams,
) Error!void {
    if (p.B == 0 or p.B > 8 or p.channels == 0) return Error.InvalidShape;
    const ch: usize = p.channels;
    const b: usize = p.B;
    if (hidden.len < b * ch or gated.len < b * ch or normed.len < b * ch) return Error.InvalidShape;
    if (hist_in.len < 9 * ch or w_f16.len < 4 * ch) return Error.InvalidShape;
    const need_hist_out = if (p.write_checkpoints != 0) b * 9 * ch else 9 * ch;
    if (hist_out.len < need_hist_out) return Error.OutputTooSmall;

    for (0..ch) |c| {
        const w0 = f16BitsToF32(w_f16[c * 4 + 0]);
        const w1 = f16BitsToF32(w_f16[c * 4 + 1]);
        const w2 = f16BitsToF32(w_f16[c * 4 + 2]);
        const w3 = f16BitsToF32(w_f16[c * 4 + 3]);

        var win: [17]f32 = undefined;
        for (0..9) |h| win[h] = hist_in[h * ch + c];
        for (0..b) |t| win[9 + t] = normed[t * ch + c];

        for (0..b) |t| {
            const y = ((w0 * win[t] + w1 * win[t + 3]) + w2 * win[t + 6]) + w3 * win[t + 9];
            const s = siluF32(y);
            const toff = t * ch + c;
            hidden[toff] = (hidden[toff] + gated[toff]) + s;
            if (p.write_checkpoints != 0) {
                for (0..9) |h| {
                    hist_out[(t * 9 + h) * ch + c] = win[t + 1 + h];
                }
            }
        }
        if (p.write_checkpoints == 0) {
            for (0..9) |h| {
                hist_out[h * ch + c] = win[b + h];
            }
        }
    }
}

// ── 3. Fused HC Combine + Next Grouped RMSNorm + Q8_1 F32 ───────────────────

pub fn hcCombNormQ8Ref(
    res_hc: []f32,
    block_out: []const f32,
    inject: []const f32,
    shexp_out: []const f32,
    shexp_gate: []const f32,
    next_norm_w: []const f32,
    out_xn: []f32,
    out_xn_q8: []u8,
    p: HcCombNormQ8Params,
) Error!void {
    if (p.B == 0 or p.dim != 2048) return Error.InvalidShape;
    const b: usize = p.B;
    const need_stream = b * 4 * 2048;
    const need_tok = b * 2048;
    const need_inj = (b - 1) * @as(usize, p.inject_stride_elems) + 4;
    const need_q8 = b * 4 * 64 * 40;
    if (res_hc.len < need_stream or block_out.len < need_tok or inject.len < need_inj or next_norm_w.len < 4 * 2048) {
        return Error.InvalidShape;
    }
    if (p.has_shexp != 0) {
        const need_sg = (b - 1) * @as(usize, p.shexp_gate_stride_elems) + 1;
        if (shexp_out.len < need_tok or shexp_gate.len < need_sg) return Error.InvalidShape;
    }
    if (out_xn.len < need_stream or out_xn_q8.len < need_q8) return Error.OutputTooSmall;

    for (0..b) |tok| {
        const tok_base = tok * 2048;
        const w_shexp: f32 = if (p.has_shexp != 0)
            sigmoidF32(shexp_gate[tok * @as(usize, p.shexp_gate_stride_elems)])
        else
            0.0;

        for (0..4) |c| {
            const tgid = tok * 4 + c;
            const stream_base = tgid * 2048;
            const norm_base = c * 2048;
            const w_inj = 2.0 * sigmoidF32(inject[tok * @as(usize, p.inject_stride_elems) + c] * 0.25);

            var lane_sq: [256]f32 = undefined;
            for (0..256) |tid| {
                var sq: f32 = 0.0;
                for (0..8) |k| {
                    const col = k * 256 + tid;
                    var br = block_out[tok_base + col];
                    if (p.has_shexp != 0) {
                        br = br + shexp_out[tok_base + col] * w_shexp;
                    }
                    const updated = res_hc[stream_base + col] + br * w_inj;
                    res_hc[stream_base + col] = updated;
                    sq = sq + updated * updated;
                }
                lane_sq[tid] = sq;
            }
            const sum_sq = treeSum256(&lane_sq);
            const inv_rms: f32 = 1.0 / @sqrt(sum_sq * (1.0 / 2048.0) + p.eps);

            for (0..2048) |col| {
                out_xn[stream_base + col] = (res_hc[stream_base + col] * next_norm_w[norm_base + col]) * inv_rms;
            }
            const q8_stream_base = tgid * 64 * 40;
            for (0..64) |bi| {
                const blk = qf.quantizeQ8_1F32(out_xn[stream_base + bi * 32 ..][0..32]);
                @memcpy(out_xn_q8[q8_stream_base + bi * 40 ..][0..40], std.mem.asBytes(&blk));
            }
        }
    }
}

// ── Unit Tests ──────────────────────────────────────────────────────────────

test "rdna_decode_ops: portable source embeds cleanly, matches manifest, and exports all 3 entries" {
    const a = std.testing.allocator;
    const extra_hdrs = [_]common_header.InlineHeader{.{
        .marker = rdna_decode_ops_abi.HEADER_MARKER,
        .path = rdna_decode_ops_abi.HEADER_PATH,
        .source = rdna_decode_ops_abi.PORTABLE_HEADER,
    }};
    const m = try common_header.assemblePortableMslWithHeaders(a, common_header.QS_KERNEL_HEADER, standalone_msl.RDNA_DECODE_OPS_SOURCE, &extra_hdrs);
    defer a.free(m);
    try std.testing.expectEqualStrings(m, standalone_msl.RDNA_DECODE_OPS_MSL);
    try std.testing.expectEqualStrings(rdna_decode_ops_abi.PORTABLE_HEADER, standalone_msl.RDNA_DECODE_OPS_ABI_HEADER_DISK);
    try std.testing.expect(std.mem.indexOf(u8, standalone_msl.RDNA_DECODE_OPS_MSL, rdna_decode_ops_abi.PORTABLE_HEADER) != null);
    try std.testing.expect(std.mem.indexOf(u8, standalone_msl.RDNA_DECODE_OPS_SOURCE, "metal::") == null);
    try std.testing.expect(std.mem.indexOf(u8, standalone_msl.RDNA_DECODE_OPS_SOURCE, "define QS_FP_CONTRACT_ON") == null);

    for (standalone_msl.RDNA_DECODE_OPS_ENTRIES) |entry| {
        try std.testing.expect(std.mem.indexOf(u8, standalone_msl.RDNA_DECODE_OPS_SOURCE, entry) != null);
        try std.testing.expect(std.mem.indexOf(u8, standalone_msl.RDNA_DECODE_OPS_MSL, entry) != null);
    }

    try std.testing.expectEqual(
        common_header.backends_tsv.UnitMathMode.precise,
        try common_header.backends_tsv.lookupMathMode(standalone_msl.BACKENDS_MANIFEST, "kernels/qs_fusion_rdna_decode_ops.qk.hpp"),
    );
}

test "rdna_decode_ops: gdnNormGateQ8Ref matches independent f64 math and Q8_1 dequant roundtrip" {
    const a = std.testing.allocator;
    const B: usize = 2;
    const H: usize = 4;
    const out_stride: usize = 1024;
    const out_off: usize = 128;
    const z_stride: usize = 768;
    const q8_stride: usize = H * 4 * 40;

    const out_in = try a.alloc(f32, B * out_stride);
    defer a.free(out_in);
    const z_in = try a.alloc(f32, B * z_stride);
    defer a.free(z_in);
    var ssm_norm: [128]f32 = undefined;
    const out_q8 = try a.alloc(u8, B * q8_stride);
    defer a.free(out_q8);

    var prng = std.Random.DefaultPrng.init(0x5153_4744_4e51_3831);
    const rng = prng.random();
    for (out_in) |*v| v.* = (rng.float(f32) - 0.5) * 3.0;
    for (z_in) |*v| v.* = (rng.float(f32) - 0.5) * 4.0;
    for (&ssm_norm) |*v| v.* = 0.5 + rng.float(f32);

    try gdnNormGateQ8Ref(out_in, &ssm_norm, z_in, out_q8, .{
        .B = B,
        .v_heads = H,
        .out_row_stride_elems = out_stride,
        .out_offset_elems = out_off,
        .z_row_stride_elems = z_stride,
        .out_q8_row_stride_bytes = q8_stride,
        .eps = 1e-6,
        ._pad = 0,
    });

    for (0..B) |tok| {
        for (0..H) |hv| {
            const ob = tok * out_stride + out_off + hv * 128;
            const zb = tok * z_stride + hv * 128;
            var sq64: f64 = 0.0;
            for (0..128) |j| {
                const x: f64 = out_in[ob + j];
                sq64 += x * x;
            }
            const inv_rms64 = 1.0 / @sqrt(sq64 / 128.0 + 1e-6);

            const q8_base = tok * q8_stride + hv * 4 * 40;
            var dq: [128]f32 = undefined;
            for (0..4) |bi| {
                var blk: qf.Q8_1F32Block = undefined;
                @memcpy(std.mem.asBytes(&blk), out_q8[q8_base + bi * 40 ..][0..40]);
                qf.dequantizeQ8_1F32(blk, dq[bi * 32 ..][0..32]);
            }
            for (0..128) |j| {
                const want = @as(f64, out_in[ob + j]) * inv_rms64 * @as(f64, ssm_norm[j]) / (1.0 + @exp(-@as(f64, z_in[zb + j])));
                try std.testing.expect(@abs(@as(f64, dq[j]) - want) < 0.05);
            }
        }
    }
}

test "rdna_decode_ops: pleConvAddRef B=8 checkpoint mode matches 8 sequential B=1 calls bit-for-bit" {
    const a = std.testing.allocator;
    const ch: usize = 64;
    const B: usize = 8;

    const hidden_seq = try a.alloc(f32, B * ch);
    defer a.free(hidden_seq);
    const hidden_b8 = try a.alloc(f32, B * ch);
    defer a.free(hidden_b8);
    const gated = try a.alloc(f32, B * ch);
    defer a.free(gated);
    const normed = try a.alloc(f32, B * ch);
    defer a.free(normed);
    const hist0 = try a.alloc(f32, 9 * ch);
    defer a.free(hist0);
    const w_f16 = try a.alloc(u16, 4 * ch);
    defer a.free(w_f16);
    const ckpts = try a.alloc(f32, B * 9 * ch);
    defer a.free(ckpts);

    var prng = std.Random.DefaultPrng.init(0x5153_504c_4543_4f4e);
    const rng = prng.random();
    for (hidden_seq) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    @memcpy(hidden_b8, hidden_seq);
    for (gated) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    for (normed) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    for (hist0) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    for (w_f16) |*w| {
        const fh: f16 = @floatCast((rng.float(f32) - 0.5) * 1.5);
        w.* = @bitCast(fh);
    }

    // Batched B=8 with checkpoints
    try pleConvAddRef(hidden_b8, gated, normed, hist0, w_f16, ckpts, .{
        .B = B,
        .channels = ch,
        .write_checkpoints = 1,
        ._pad = 0,
    });

    // Sequential 8 x B=1
    const h_cur = try a.dupe(f32, hist0);
    defer a.free(h_cur);
    const h_nxt = try a.alloc(f32, 9 * ch);
    defer a.free(h_nxt);
    for (0..B) |t| {
        try pleConvAddRef(
            hidden_seq[t * ch .. (t + 1) * ch],
            gated[t * ch .. (t + 1) * ch],
            normed[t * ch .. (t + 1) * ch],
            h_cur,
            w_f16,
            h_nxt,
            .{ .B = 1, .channels = ch, .write_checkpoints = 0, ._pad = 0 },
        );
        try std.testing.expectEqualSlices(f32, h_nxt, ckpts[t * 9 * ch .. (t + 1) * 9 * ch]);
        @memcpy(h_cur, h_nxt);
    }
    try std.testing.expectEqualSlices(f32, hidden_seq, hidden_b8);
}

test "rdna_decode_ops: hcCombNormQ8Ref with and without shared expert matches direct f64 math and Q8_1" {
    const a = std.testing.allocator;
    const B: usize = 2;
    const D: usize = 2048;

    const res_hc = try a.alloc(f32, B * 4 * D);
    defer a.free(res_hc);
    const res_orig = try a.alloc(f32, B * 4 * D);
    defer a.free(res_orig);
    const block_out = try a.alloc(f32, B * D);
    defer a.free(block_out);
    const inject = try a.alloc(f32, B * 512);
    defer a.free(inject);
    const shexp_out = try a.alloc(f32, B * D);
    defer a.free(shexp_out);
    const shexp_gate = try a.alloc(f32, B * 4);
    defer a.free(shexp_gate);
    const norm_w = try a.alloc(f32, 4 * D);
    defer a.free(norm_w);
    const out_xn = try a.alloc(f32, B * 4 * D);
    defer a.free(out_xn);
    const out_xn_q8 = try a.alloc(u8, B * 4 * 64 * 40);
    defer a.free(out_xn_q8);

    var prng = std.Random.DefaultPrng.init(0x5153_4843_434f_4d42);
    const rng = prng.random();
    for (res_orig) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    for (block_out) |*v| v.* = (rng.float(f32) - 0.5) * 1.5;
    for (inject) |*v| v.* = (rng.float(f32) - 0.5) * 3.0;
    for (shexp_out) |*v| v.* = (rng.float(f32) - 0.5) * 1.5;
    for (shexp_gate) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    for (norm_w) |*v| v.* = 0.5 + rng.float(f32);

    for ([_]u32{ 0, 1 }) |has_sh| {
        @memcpy(res_hc, res_orig);
        try hcCombNormQ8Ref(res_hc, block_out, inject, shexp_out, shexp_gate, norm_w, out_xn, out_xn_q8, .{
            .B = B,
            .dim = D,
            .inject_stride_elems = 512,
            .shexp_gate_stride_elems = 4,
            .has_shexp = has_sh,
            .eps = 1e-6,
            ._pad0 = 0,
            ._pad1 = 0,
        });

        for (0..B) |tok| {
            const w_sh64: f64 = if (has_sh != 0) 1.0 / (1.0 + @exp(-@as(f64, shexp_gate[tok * 4]))) else 0.0;
            for (0..4) |c| {
                const tgid = tok * 4 + c;
                const sb = tgid * D;
                const w_inj64: f64 = 2.0 / (1.0 + @exp(-@as(f64, inject[tok * 512 + c]) * 0.25));
                var sq64: f64 = 0.0;
                for (0..D) |col| {
                    const br64 = @as(f64, block_out[tok * D + col]) + w_sh64 * @as(f64, shexp_out[tok * D + col]);
                    const want_res = @as(f64, res_orig[sb + col]) + br64 * w_inj64;
                    try std.testing.expect(@abs(@as(f64, res_hc[sb + col]) - want_res) < 1e-5);
                    sq64 += want_res * want_res;
                }
                const inv_rms64 = 1.0 / @sqrt(sq64 / @as(f64, D) + 1e-6);
                const q8_sb = tgid * 64 * 40;
                var dq: [D]f32 = undefined;
                for (0..64) |bi| {
                    var blk: qf.Q8_1F32Block = undefined;
                    @memcpy(std.mem.asBytes(&blk), out_xn_q8[q8_sb + bi * 40 ..][0..40]);
                    qf.dequantizeQ8_1F32(blk, dq[bi * 32 ..][0..32]);
                }
                for (0..D) |col| {
                    const want_xn = @as(f64, res_hc[sb + col]) * @as(f64, norm_w[c * D + col]) * inv_rms64;
                    try std.testing.expect(@abs(@as(f64, out_xn[sb + col]) - want_xn) < 1e-5);
                    try std.testing.expect(@abs(@as(f64, dq[col]) - want_xn) < 0.05);
                }
            }
        }
    }
}

test "rdna_decode_ops: shared-memory reduction broadcasts use barrier-safe single-owner helpers" {
    // 1. Default single-owner helpers in qs_kernel.h must barrier after reading slot [0] before return.
    const hdr = common_header.QS_KERNEL_HEADER;
    const helpers = [_]struct { sig: []const u8, read: []const u8 }{
        .{ .sig = "qs_tg_reduce_sum_f32(", .read = "qs_tg_reduce_sum_f32_last_use(" },
        .{ .sig = "qs_tg_reduce_max_f32(", .read = "const float out = smem[0];" },
        .{ .sig = "qs_tg_reduce_argmax_f32(", .read = "qs_tg_reduce_argmax_f32_last_use(" },
    };
    for (helpers) |h| {
        const s_idx = std.mem.indexOf(u8, hdr, h.sig) orelse return error.TestUnexpectedResult;
        const r_rel = std.mem.indexOf(u8, hdr[s_idx..], h.read) orelse return error.TestUnexpectedResult;
        const ret_rel = std.mem.indexOf(u8, hdr[s_idx + r_rel ..], "return out;") orelse return error.TestUnexpectedResult;
        const between = hdr[s_idx + r_rel .. s_idx + r_rel + ret_rel];
        try std.testing.expect(std.mem.indexOf(u8, between, "QS_BARRIER_TG();") != null);
    }

    // 2. Single-owner Q8_1 block quantizer in qs_kernel.h uses safe max (barrier before reuse) + sum,
    //    and default qs_tg_store_q8_1_f32_block adds the trailing barrier after *_last_use.
    const q8_lu_idx = std.mem.indexOf(u8, hdr, "qs_tg_store_q8_1_f32_block_last_use(") orelse return error.TestUnexpectedResult;
    const q8_lu_end = std.mem.indexOfPos(u8, hdr, q8_lu_idx, "\n}\n") orelse return error.TestUnexpectedResult;
    const q8_lu_body = hdr[q8_lu_idx..q8_lu_end];
    try std.testing.expect(std.mem.indexOf(u8, q8_lu_body, "qs_tg_reduce_max_f32(") != null);
    try std.testing.expect(std.mem.indexOf(u8, q8_lu_body, "qs_tg_reduce_sum_f32_last_use(") != null);

    const q8_idx = std.mem.indexOf(u8, hdr, "qs_tg_store_q8_1_f32_block(") orelse return error.TestUnexpectedResult;
    const q8_end = std.mem.indexOfPos(u8, hdr, q8_idx, "\n}\n") orelse return error.TestUnexpectedResult;
    const q8_body = hdr[q8_idx..q8_end];
    try std.testing.expect(std.mem.indexOf(u8, q8_body, "qs_tg_store_q8_1_f32_block_last_use(") != null);
    try std.testing.expect(std.mem.indexOf(u8, q8_body, "QS_BARRIER_TG();") != null);

    // 3. Neither RDNA fusion file keeps hand-rolled reduction trees or duplicated Q8_1 quantizers.
    const sources = [_][]const u8{
        standalone_msl.RDNA_DECODE_OPS_SOURCE,
        standalone_msl.RDNA_QWEN4_AUX_SOURCE,
    };
    for (sources) |src| {
        try std.testing.expect(std.mem.indexOf(u8, src, ">>= 1u") == null);
        try std.testing.expect(std.mem.indexOf(u8, src, "qs_q8_1_f32_compute_scale(") == null);
        try std.testing.expect(std.mem.indexOf(u8, src, "qs_tg_reduce_sum_f32(") != null);
        try std.testing.expect(std.mem.indexOf(u8, src, "qs_tg_store_q8_1_f32_block(") != null);
    }
}
