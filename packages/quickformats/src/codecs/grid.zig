//! Format-aware scalar quantization grids for block-wise quantizers (e.g., GPTQ).
//!
//! Single source of truth for per-subgroup grid parameters and scalar quantize-dequantize
//! across all `QuantFormat` targets, reusing `quickformats` scalar tables without duplication.

const std = @import("std");
const registry = @import("../registry.zig");
const common = @import("common.zig");
const float_fp8 = @import("float_fp8.zig");
const gguf_codecs = @import("gguf_codecs.zig");
const hint = @import("hint.zig");
const ocp_mx = @import("ocp_mx.zig");
const nf4 = @import("nf4.zig");

pub const QuantFormat = registry.QuantFormat;

pub const GroupGridKind = enum {
    passthrough_f32,
    passthrough_f16,
    passthrough_bf16,
    uniform_int,
    uniform_int_rne_inv,
    fp8_e4m3,
    fp8_e5m2,
    fp6_e3m2,
    e2m1,
    nf4,
    iq4_nl,
    hint4_lut_g16,
    hint4_lut_g32,
};

pub const GroupParam = struct {
    kind: GroupGridKind,
    scale: f32,
    inv_scale: f32 = 0.0,
    bias: f32,
    qmin: f32,
    qmax: f32,
    /// The table row of a HINT4 group.
    lut_row: u4 = 0,
};

pub fn isHintFormat(fmt: QuantFormat) bool {
    return fmt == .hint8_h256 or fmt == .hint4l_g16_h256 or fmt == .hint4m_g32_h256;
}

/// Sub-group granularity sharing one scalar grid inside `fmt.blockSize()`.
pub fn subGroupSize(fmt: QuantFormat) usize {
    return switch (fmt) {
        .fp32, .fp16, .bf16 => 1,
        .nvfp4, .hint4l_g16_h256, .gguf_q6_k, .gguf_q3_k, .gguf_q2_k => 16,
        .mxfp8_e4m3, .mxfp6_e3m2, .mxfp4, .hint4m_g32_h256, .mlx_q4_g32, .gguf_q8_0, .q8_1_f32, .gguf_q4_0, .gguf_q5_k, .gguf_q4_k, .gguf_iq4_xs => 32,
        .mlx_q8_g64, .mlx_q6_g64, .mlx_q4_g64, .mlx_q3_g64, .mlx_q2_g64, .nf4_g64 => 64,
        .fp8_e4m3, .fp8_e5m2, .awq_int4_g128 => 128,
        .hint8_h256, .bitnet_i2_s => 256,
    };
}

fn affineParam(src: []const f32, max_q: f32) GroupParam {
    const mm = common.finiteMinMax(src);
    const span_f64: f64 = @as(f64, mm.hi) - @as(f64, mm.lo);
    const raw_scale: f32 = if (span_f64 > 0.0) @floatCast(span_f64 / @as(f64, max_q)) else 0.0;
    const eff_s = common.roundToBf16(if (std.math.isFinite(raw_scale)) raw_scale else 0.0);
    const eff_b = common.roundToBf16(mm.lo);
    return .{ .kind = .uniform_int, .scale = eff_s, .bias = eff_b, .qmin = 0.0, .qmax = max_q };
}

/// Computes per-subgroup `GroupParam`s for one contiguous format block of length `fmt.blockSize()`.
pub fn computeBlockParams(fmt: QuantFormat, blk_src: []const f32, out_params: []GroupParam) void {
    switch (fmt) {
        .fp32 => out_params[0] = .{ .kind = .passthrough_f32, .scale = 1.0, .bias = 0.0, .qmin = 0.0, .qmax = 0.0 },
        .fp16 => out_params[0] = .{ .kind = .passthrough_f16, .scale = 1.0, .bias = 0.0, .qmin = 0.0, .qmax = 0.0 },
        .bf16 => out_params[0] = .{ .kind = .passthrough_bf16, .scale = 1.0, .bias = 0.0, .qmin = 0.0, .qmax = 0.0 },
        .fp8_e4m3 => {
            const am = common.finiteAmax(blk_src);
            const raw_s: f32 = if (am > 0.0) am / 448.0 else 0.0;
            out_params[0] = .{ .kind = .fp8_e4m3, .scale = if (common.safeInvScale(raw_s) > 0.0) raw_s else 0.0, .bias = 0.0, .qmin = 0.0, .qmax = 0.0 };
        },
        .fp8_e5m2 => {
            const am = common.finiteAmax(blk_src);
            const raw_s: f32 = if (am > 0.0) am / 57344.0 else 0.0;
            out_params[0] = .{ .kind = .fp8_e5m2, .scale = if (common.safeInvScale(raw_s) > 0.0) raw_s else 0.0, .bias = 0.0, .qmin = 0.0, .qmax = 0.0 };
        },
        .mxfp8_e4m3 => {
            const s = common.e8m0Scale(common.finiteAmax(blk_src), 448.0);
            out_params[0] = .{ .kind = .fp8_e4m3, .scale = s, .bias = 0.0, .qmin = 0.0, .qmax = 0.0 };
        },
        .mxfp6_e3m2 => {
            const s = common.e8m0Scale(common.finiteAmax(blk_src), 28.0);
            out_params[0] = .{ .kind = .fp6_e3m2, .scale = s, .bias = 0.0, .qmin = 0.0, .qmax = 0.0 };
        },
        .mxfp4 => {
            const s = common.e8m0Scale(common.finiteAmax(blk_src), 6.0);
            out_params[0] = .{ .kind = .e2m1, .scale = s, .bias = 0.0, .qmin = 0.0, .qmax = 0.0 };
        },
        .nvfp4 => {
            var g_amax: [16]f32 = @splat(0.0);
            var max_g: f32 = 0.0;
            for (0..16) |g| {
                const am = common.finiteAmax(blk_src[g * 16 .. (g + 1) * 16]);
                g_amax[g] = am;
                max_g = @max(max_g, am);
            }
            const raw_super: f32 = if (max_g > 0.0) max_g / (6.0 * 448.0) else 0.0;
            const inv_super = common.safeInvScale(raw_super);
            const super_s: f32 = if (inv_super > 0.0) raw_super else 0.0;
            for (0..16) |g| {
                const eff_s: f32 = if (super_s > 0.0) blk: {
                    const ideal_ms = (g_amax[g] / 6.0) * inv_super;
                    const ms_bits = float_fp8.encodeFp8E4M3(if (std.math.isFinite(ideal_ms)) ideal_ms else 0.0);
                    break :blk float_fp8.decodeFp8E4M3(ms_bits) * super_s;
                } else 0.0;
                out_params[g] = .{ .kind = .e2m1, .scale = eff_s, .bias = 0.0, .qmin = 0.0, .qmax = 0.0 };
            }
        },
        .hint8_h256 => {
            const am = common.finiteAmax(blk_src);
            const s: f32 = if (am > 0.0) am / 127.0 else 0.0;
            out_params[0] = .{ .kind = .uniform_int, .scale = s, .bias = 0.0, .qmin = -127.0, .qmax = 127.0 };
        },
        .hint4l_g16_h256 => {
            const s = common.finiteAmax(blk_src) / 127.0;
            const inv = common.safeInvScale(s);
            for (0..16) |g| {
                const row = if (inv > 0.0) hint.selectBestModulus(hint.HINT4_LUT_G16, blk_src[g * 16 .. (g + 1) * 16], inv) else 0;
                out_params[g] = .{ .kind = .hint4_lut_g16, .scale = s, .bias = 0.0, .qmin = 0.0, .qmax = 0.0, .lut_row = row };
            }
        },
        .hint4m_g32_h256 => {
            const s = common.finiteAmax(blk_src) / 127.0;
            const inv = common.safeInvScale(s);
            for (0..8) |g| {
                const row = if (inv > 0.0) hint.selectBestModulus(hint.HINT4_LUT_G32, blk_src[g * 32 .. (g + 1) * 32], inv) else 0;
                out_params[g] = .{ .kind = .hint4_lut_g32, .scale = s, .bias = 0.0, .qmin = 0.0, .qmax = 0.0, .lut_row = row };
            }
        },
        .mlx_q8_g64 => out_params[0] = affineParam(blk_src, 255.0),
        .mlx_q6_g64 => out_params[0] = affineParam(blk_src, 63.0),
        .mlx_q4_g64, .mlx_q4_g32 => out_params[0] = affineParam(blk_src, 15.0),
        .mlx_q3_g64 => out_params[0] = affineParam(blk_src, 7.0),
        .mlx_q2_g64 => out_params[0] = affineParam(blk_src, 3.0),
        .gguf_q8_0 => {
            const d = common.roundScaleToF16(common.finiteAmax(blk_src) / 127.0);
            out_params[0] = .{ .kind = .uniform_int, .scale = d, .bias = 0.0, .qmin = -127.0, .qmax = 127.0 };
        },
        .q8_1_f32 => {
            var amax: f32 = 0.0;
            for (blk_src) |raw_x| {
                const ax = @abs(gguf_codecs.q8_1F32SanitizeLane(raw_x));
                if (ax > amax) amax = ax;
            }
            const sc = gguf_codecs.q8_1F32ComputeScale(amax);
            out_params[0] = .{
                .kind = .uniform_int_rne_inv,
                .scale = sc.d,
                .inv_scale = sc.inv,
                .bias = 0.0,
                .qmin = -127.0,
                .qmax = 127.0,
            };
        },
        .gguf_q4_0 => {
            const d = common.roundScaleToF16(common.finiteAmax(blk_src) / 7.0);
            out_params[0] = .{ .kind = .uniform_int, .scale = d, .bias = 0.0, .qmin = -8.0, .qmax = 7.0 };
        },
        .gguf_q6_k => {
            var sub_sc: [16]f32 = @splat(0.0);
            var max_sc: f32 = 0.0;
            for (0..16) |g| {
                sub_sc[g] = common.finiteAmax(blk_src[g * 16 .. (g + 1) * 16]) / 31.0;
                max_sc = @max(max_sc, sub_sc[g]);
            }
            const d = common.roundScaleToF16(max_sc / 127.0);
            for (0..16) |g| {
                const sc = common.safeDivRoundClamp(sub_sc[g], d, -127.0, 127.0);
                out_params[g] = .{ .kind = .uniform_int, .scale = d * sc, .bias = 0.0, .qmin = -32.0, .qmax = 31.0 };
            }
        },
        .gguf_q5_k, .gguf_q4_k => {
            const max_q: f32 = if (fmt == .gguf_q5_k) 31.0 else 15.0;
            var sub_sc: [8]f32 = @splat(0.0);
            var sub_mn: [8]f32 = @splat(0.0);
            var max_sc: f32 = 0.0;
            var max_mn: f32 = 0.0;
            for (0..8) |g| {
                const mm = common.finiteMinMax(blk_src[g * 32 .. (g + 1) * 32]);
                const neg_min = @max(-mm.lo, 0.0);
                const span = mm.hi + neg_min;
                sub_sc[g] = if (span > 0.0) span / max_q else 0.0;
                sub_mn[g] = neg_min;
                max_sc = @max(max_sc, sub_sc[g]);
                max_mn = @max(max_mn, sub_mn[g]);
            }
            const d = common.roundScaleToF16(max_sc / 63.0);
            const dmin = common.roundScaleToF16(max_mn / 63.0);
            for (0..8) |g| {
                const qsc = common.safeDivRoundClamp(sub_sc[g], d, 0.0, 63.0);
                const qmn = common.safeDivRoundClamp(sub_mn[g], dmin, 0.0, 63.0);
                out_params[g] = .{ .kind = .uniform_int, .scale = d * qsc, .bias = -(dmin * qmn), .qmin = 0.0, .qmax = max_q };
            }
        },
        .gguf_q3_k => {
            var sub_sc: [16]f32 = @splat(0.0);
            var max_sc: f32 = 0.0;
            for (0..16) |g| {
                const mm = common.finiteMinMax(blk_src[g * 16 .. (g + 1) * 16]);
                const need_neg: f32 = if (mm.lo < 0.0) (-mm.lo) / 4.0 else 0.0;
                const need_pos: f32 = if (mm.hi > 0.0) mm.hi / 3.0 else 0.0;
                sub_sc[g] = @max(need_neg, need_pos);
                max_sc = @max(max_sc, sub_sc[g]);
            }
            const d = common.roundScaleToF16(max_sc / 31.0);
            for (0..16) |g| {
                const sc = common.safeDivRoundClamp(sub_sc[g], d, -32.0, 31.0);
                out_params[g] = .{ .kind = .uniform_int, .scale = d * sc, .bias = 0.0, .qmin = -4.0, .qmax = 3.0 };
            }
        },
        .gguf_q2_k => {
            var sub_sc: [16]f32 = @splat(0.0);
            var sub_mn: [16]f32 = @splat(0.0);
            var max_sc: f32 = 0.0;
            var max_mn: f32 = 0.0;
            for (0..16) |g| {
                const mm = common.finiteMinMax(blk_src[g * 16 .. (g + 1) * 16]);
                const neg_min = @max(-mm.lo, 0.0);
                const span = mm.hi + neg_min;
                sub_sc[g] = if (span > 0.0) span / 3.0 else 0.0;
                sub_mn[g] = neg_min;
                max_sc = @max(max_sc, sub_sc[g]);
                max_mn = @max(max_mn, sub_mn[g]);
            }
            const d = common.roundScaleToF16(max_sc / 15.0);
            const dmin = common.roundScaleToF16(max_mn / 15.0);
            for (0..16) |g| {
                const qsc = common.safeDivRoundClamp(sub_sc[g], d, 0.0, 15.0);
                const qmn = common.safeDivRoundClamp(sub_mn[g], dmin, 0.0, 15.0);
                out_params[g] = .{ .kind = .uniform_int, .scale = d * qsc, .bias = -(dmin * qmn), .qmin = 0.0, .qmax = 3.0 };
            }
        },
        .gguf_iq4_xs => {
            var sub_sc: [8]f32 = @splat(0.0);
            var max_sc: f32 = 0.0;
            for (0..8) |ib| {
                const mm = common.finiteMinMax(blk_src[ib * 32 .. (ib + 1) * 32]);
                const need_neg: f32 = if (mm.lo < 0.0) (-mm.lo) / 127.0 else 0.0;
                const need_pos: f32 = if (mm.hi > 0.0) mm.hi / 113.0 else 0.0;
                sub_sc[ib] = @max(need_neg, need_pos);
                max_sc = @max(max_sc, sub_sc[ib]);
            }
            const d = common.roundScaleToF16(max_sc / 31.0);
            for (0..8) |ib| {
                const qsc = common.safeDivRoundClamp(sub_sc[ib], d, 0.0, 31.0);
                out_params[ib] = .{ .kind = .iq4_nl, .scale = d * qsc, .bias = 0.0, .qmin = -127.0, .qmax = 113.0 };
            }
        },
        .awq_int4_g128 => {
            const mm = common.finiteMinMax(blk_src);
            const adj_lo = @min(mm.lo, 0.0);
            const adj_hi = @max(mm.hi, 0.0);
            const span = adj_hi - adj_lo;
            const eff_s = common.roundScaleToF16(if (span > 0.0) span / 15.0 else 0.0);
            const zp = common.safeDivRoundClamp(-adj_lo, eff_s, 0.0, 15.0);
            out_params[0] = .{ .kind = .uniform_int, .scale = eff_s, .bias = -(zp * eff_s), .qmin = 0.0, .qmax = 15.0 };
        },
        .nf4_g64 => {
            const eff_am = common.roundScaleToF16(common.finiteAmax(blk_src));
            out_params[0] = .{ .kind = .nf4, .scale = eff_am, .bias = 0.0, .qmin = 0.0, .qmax = 15.0 };
        },
        .bitnet_i2_s => {
            var sum_abs: f64 = 0.0;
            for (blk_src) |v| {
                if (std.math.isFinite(v)) sum_abs += @abs(v);
            }
            const gamma: f32 = @floatCast(sum_abs / @as(f64, @floatFromInt(blk_src.len)));
            out_params[0] = .{ .kind = .uniform_int, .scale = gamma, .bias = 0.0, .qmin = -1.0, .qmax = 1.0 };
        },
    }
}

/// Scalar quantize-and-dequantize matching `param`'s exact grid.
pub fn quantizeScalar(v: f32, param: GroupParam) f32 {
    if (!std.math.isFinite(v)) return 0.0;
    return switch (param.kind) {
        .passthrough_f32 => v,
        .passthrough_f16 => common.bitsToF16(common.f32ToF16Bits(v)),
        .passthrough_bf16 => common.roundToBf16(v),
        .uniform_int => blk: {
            if (!(param.scale > 0.0)) break :blk param.bias;
            const diff: f32 = @floatCast(@as(f64, v) - @as(f64, param.bias));
            const q = common.safeDivRoundClamp(diff, param.scale, param.qmin, param.qmax);
            break :blk q * param.scale + param.bias;
        },
        .uniform_int_rne_inv => blk: {
            if (!(param.scale > 0.0) or !(param.inv_scale > 0.0)) break :blk 0.0;
            const x = gguf_codecs.q8_1F32SanitizeLane(v);
            const q = std.math.clamp(common.rintEvenF32(x * param.inv_scale), param.qmin, param.qmax);
            if (q == 0.0) break :blk 0.0;
            break :blk q * param.scale;
        },
        .fp8_e4m3 => blk: {
            const inv = common.safeInvScale(param.scale);
            if (!(inv > 0.0)) break :blk 0.0;
            break :blk float_fp8.decodeFp8E4M3(float_fp8.encodeFp8E4M3(v * inv)) * param.scale;
        },
        .fp8_e5m2 => blk: {
            const inv = common.safeInvScale(param.scale);
            if (!(inv > 0.0)) break :blk 0.0;
            break :blk float_fp8.decodeFp8E5M2(float_fp8.encodeFp8E5M2(v * inv)) * param.scale;
        },
        .fp6_e3m2 => blk: {
            const inv = common.safeInvScale(param.scale);
            if (!(inv > 0.0)) break :blk 0.0;
            break :blk float_fp8.decodeFp6E3M2(float_fp8.encodeFp6E3M2(v * inv)) * param.scale;
        },
        .e2m1 => blk: {
            const inv = common.safeInvScale(param.scale);
            if (!(inv > 0.0)) break :blk 0.0;
            break :blk ocp_mx.E2M1_LUT[ocp_mx.encodeE2M1(v * inv)] * param.scale;
        },
        .nf4 => blk: {
            const inv = common.safeInvScale(param.scale);
            if (!(inv > 0.0)) break :blk 0.0;
            break :blk nf4.NF4_LUT[nf4.encodeNf4(v * inv)] * param.scale;
        },
        .hint4_lut_g16, .hint4_lut_g32 => blk: {
            const inv = common.safeInvScale(param.scale);
            if (!(inv > 0.0)) break :blk 0.0;
            const row = if (param.kind == .hint4_lut_g16) &hint.HINT4_LUT_G16[param.lut_row] else &hint.HINT4_LUT_G32[param.lut_row];
            break :blk @as(f32, @floatFromInt(row[hint.encodeLut16(row, v * inv)])) * param.scale;
        },
        .iq4_nl => blk: {
            const inv = common.safeInvScale(param.scale);
            if (!(inv > 0.0)) break :blk 0.0;
            break :blk param.scale * @as(f32, @floatFromInt(gguf_codecs.KVALUES_IQ4NL[gguf_codecs.encodeIq4Nl(v * inv)]));
        },
    };
}
