// SPDX-License-Identifier: Apache-2.0
//! Bit-exact GPU parity tests for `qs_kernel.h` single-owner primitives (#922 PR 0).
//!
//! Compiles `qs_owner_probe.qk.hpp` in every caller math mode (`precise`, `mlx_safe`, `fast`)
//! and verifies each owner bit-for-bit against its CPU twin across exhaustive / edge inputs.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const qf = @import("quickformats");
const kg_common = @import("quickgroup_common");
const test_operands = @import("qs_test_support").test_operands;
const common = @import("qs_test_support").gpu_common;
const llm_ref = @import("qs_test_support").llm_ref;
const f32BitsToOrderKeyMlx = @import("quickmlx").mlx.f32BitsToOrderKeyMlx;

const OwnerProbeParams = kg_common.OwnerProbeParams;

fn f32ToOrdRef(bits: u32, fp32_mode: common.Fp32SubnormalMode) u32 {
    // Metal `qs_f32_to_ord` checks `if (x == 0.0f) x = 0.0f;`, which matches subnormals on `.ftz`
    // (DAZ) hosts and matches only +/-0.0 on `.ieee_subnormals` hosts.
    const u: u32 = switch (fp32_mode) {
        .ftz => @bitCast(qf.codecs.common.ftzF32(@bitCast(bits))),
        .ieee_subnormals => bits,
    };
    if ((u & 0x7FFF_FFFF) == 0) return 0x8000_0000;
    return if ((u & 0x8000_0000) != 0) ~u else (u ^ 0x8000_0000);
}

// Edge f32 set covering +-0, +-subnormals, normals, RNE ties, +-127.5, +-inf, +-qNaN, +-sNaN.
const OWNER_EDGE_F32 = [_]u32{
    0x0000_0000, // +0.0
    0x8000_0000, // -0.0
    0x0000_0001, // +min subnormal
    0x8000_0001, // -min subnormal
    0x0000_9700, // +subnormal rounding to bf16 0x0001 in SW, 0x0000 in HW
    0x8000_9700, // -subnormal rounding to bf16 0x8001 in SW, 0x8000 in HW
    0x007F_FFFF, // +max subnormal
    0x807F_FFFF, // -max subnormal
    0x0080_0000, // +min normal
    0x8080_0000, // -min normal
    0x3F00_0000, // +0.5 (RNE -> 0)
    0xBF00_0000, // -0.5 (RNE -> 0)
    0x3FC0_0000, // +1.5 (RNE -> 2)
    0xBFC0_0000, // -1.5 (RNE -> -2)
    0x4020_0000, // +2.5 (RNE -> 2)
    0x42FE_0000, // +127.0
    0x42FF_0000, // +127.5 (RNE tie at clamp edge -> 128 -> clamp 127)
    0x4300_0000, // +128.0 (clamp 127)
    0xC2FE_0000, // -127.0
    0xC2FF_0000, // -127.5 (RNE tie at clamp edge -> -128 -> clamp -127)
    0xC300_0000, // -128.0 (clamp -127)
    0x7F80_0000, // +inf
    0xFF80_0000, // -inf
    0x7FC0_0000, // +canonical qNaN
    0x7FC1_0020, // +payload qNaN
    0xFFC0_0000, // -canonical qNaN
    0x7F81_0000, // +sNaN
    0xFF81_0000, // -sNaN
};

test "gpu: #922 PR 0 owners.zig: qs_kernel.h device owners bit-exact across precise, mlx_safe, and fast" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    const fp32_mode = try common.probeFp32SubnormalMode(&ctx, qs.op_contract.mintTestTicket());

    const modes = [_]qs.types.MathMode{ .precise, .mlx_safe, .fast };

    // 1. FP8 E4M3 decode: all 256 codes vs float_fp8.decodeFp8E4M3 (incl. 0x7F/0xFF -> +qNaN).
    var fp8_codes: [256]u8 = undefined;
    var want_fp8: [256]u32 = undefined;
    for (0..256) |i| {
        fp8_codes[i] = @intCast(i);
        want_fp8[i] = @bitCast(qf.codecs.float_fp8.decodeFp8E4M3(@intCast(i)));
    }

    // 2. f16 -> f32: all 65536 codes vs exact IEEE bit conversion (`f16BitsToF32Sw` CPU twin).
    const f16_codes = try std.testing.allocator.alloc(u16, 65536);
    defer std.testing.allocator.free(f16_codes);
    const want_f16 = try std.testing.allocator.alloc(u32, 65536);
    defer std.testing.allocator.free(want_f16);
    const want_f16_hw = try std.testing.allocator.alloc(u32, 65536);
    defer std.testing.allocator.free(want_f16_hw);
    for (0..65536) |i| {
        const bits: u16 = @intCast(i);
        f16_codes[i] = bits;
        want_f16[i] = qf.codecs.common.f16BitsToF32Sw(bits);
        want_f16_hw[i] = qf.codecs.common.f16BitsToF32Hw(bits);
    }

    // 3. Edge f32 set covering +-0, +-subnormals, normals, RNE ties, +-127.5, +-inf, +-qNaN, +-sNaN.
    const edge_f32 = OWNER_EDGE_F32;
    var want_bf_rne: [edge_f32.len]u16 = undefined;
    var want_ord: [edge_f32.len]u32 = undefined;
    var want_i8_round: [edge_f32.len]i8 = undefined;
    var want_i8_turbonax: [edge_f32.len]i8 = undefined;
    var want_u2: [edge_f32.len]u32 = undefined;
    var want_s4_bias8: [edge_f32.len]u32 = undefined;
    for (edge_f32, 0..) |bits, i| {
        const f: f32 = @bitCast(bits);
        want_bf_rne[i] = qs.f32ToBf16(f);
        want_ord[i] = f32ToOrdRef(bits, fp32_mode);
        want_i8_round[i] = qf.codecs.common.roundRneClampI8(f);
        want_i8_turbonax[i] = qf.codecs.common.roundRneClampI8Turbonax(f);
        want_u2[i] = qf.codecs.common.quantRneU2(f);
        want_s4_bias8[i] = qf.codecs.common.quantRneS4Bias8(f);
    }

    // 4. Edge i32 set covering 0, +-1, small exact integers, RNE ties, double-rounding traps
    //    (e.g. 0x0102_FFFF where i32->f32->bf16 would double-round), INT32_MAX, and INT32_MIN.
    const edge_i32 = [_]i32{
        0,
        1,
        -1,
        127,
        -127,
        255,
        256,
        257,
        258,
        259,
        -257,
        -259,
        0x00FF_FFFF,
        0x0100_FFFF,
        0x0101_0000,
        0x0102_FFFF,
        0x0103_0000,
        -0x0102_FFFF,
        std.math.maxInt(i32),
        std.math.minInt(i32),
    };
    var want_i32_bf16: [edge_i32.len]u16 = undefined;
    for (edge_i32, 0..) |v, i| {
        want_i32_bf16[i] = qf.codecs.common.i32ToBf16Rne(v);
    }

    for (modes, 0..) |mode, mi| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x9220_0100 + @as(u64, mi) });
        defer case.deinit();

        const pso_fp8 = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_fp8_e4m3_decode",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });
        const pso_f16 = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_f16_to_f32",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });
        const pso_f16_hw = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_f16_bits_to_f32_hw",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });
        const pso_bf_rne = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_f32_to_bf16_rne",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });
        const pso_ord = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_f32_to_ord",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });
        const pso_i8r = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_round_rne_clamp_i8",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });
        const pso_i8t = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_round_rne_clamp_i8_turbonax",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });
        const pso_u2 = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_quant_rne_u2",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });
        const pso_s4 = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_quant_rne_s4_bias8",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });
        const pso_i32_bf = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_i32_to_nbf16",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });

        const in_fp8 = try case.input("fp8_codes", .uint8, &.{256}, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = &fp8_codes } });
        const out_fp8 = try case.output("fp8_out", .uint32, &.{256}, .{ .layout = .packed_no_contract });

        const in_f16 = try case.input("f16_codes", .uint16, &.{65536}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = f16_codes } });
        const out_f16 = try case.output("f16_out", .uint32, &.{65536}, .{ .layout = .packed_no_contract });
        const out_f16_hw = try case.output("f16_hw_out", .uint32, &.{65536}, .{ .layout = .packed_no_contract });

        const in_edge = try case.input("edge_f32", .uint32, &.{edge_f32.len}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &edge_f32 } });
        const out_bf_rne = try case.output("bf_rne", .uint16, &.{edge_f32.len}, .{ .layout = .packed_no_contract });
        const out_ord = try case.output("ord", .uint32, &.{edge_f32.len}, .{ .layout = .packed_no_contract });
        const out_i8r = try case.output("i8_round", .int8, &.{edge_f32.len}, .{ .layout = .packed_no_contract });
        const out_i8t = try case.output("i8_turbonax", .int8, &.{edge_f32.len}, .{ .layout = .packed_no_contract });
        const out_u2 = try case.output("u2_quant", .uint32, &.{edge_f32.len}, .{ .layout = .packed_no_contract });
        const out_s4 = try case.output("s4_quant", .uint32, &.{edge_f32.len}, .{ .layout = .packed_no_contract });

        const in_i32 = try case.input("edge_i32", .int32, &.{edge_i32.len}, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &edge_i32 } });
        const out_i32_bf = try case.output("i32_bf16", .uint16, &.{edge_i32.len}, .{ .layout = .packed_no_contract });

        const p256: OwnerProbeParams = .{ .count = 256 };
        const p65k: OwnerProbeParams = .{ .count = 65536 };
        const pedge: OwnerProbeParams = .{ .count = edge_f32.len };
        const pi32: OwnerProbeParams = .{ .count = edge_i32.len };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_fp8);
        try enc.setTensorReadOnly(in_fp8.tensor, 0);
        try enc.setTensor(out_fp8.tensor, 1);
        try enc.setValue(OwnerProbeParams, &p256, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 4, 1, 1 }, .{ 64, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_f16);
        try enc.setTensorReadOnly(in_f16.tensor, 0);
        try enc.setTensor(out_f16.tensor, 1);
        try enc.setValue(OwnerProbeParams, &p65k, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 256, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_f16_hw);
        try enc.setTensorReadOnly(in_f16.tensor, 0);
        try enc.setTensor(out_f16_hw.tensor, 1);
        try enc.setValue(OwnerProbeParams, &p65k, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 256, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_bf_rne);
        try enc.setTensorReadOnly(in_edge.tensor, 0);
        try enc.setTensor(out_bf_rne.tensor, 1);
        try enc.setValue(OwnerProbeParams, &pedge, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_ord);
        try enc.setTensorReadOnly(in_edge.tensor, 0);
        try enc.setTensor(out_ord.tensor, 1);
        try enc.setValue(OwnerProbeParams, &pedge, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_i8r);
        try enc.setTensorReadOnly(in_edge.tensor, 0);
        try enc.setTensor(out_i8r.tensor, 1);
        try enc.setValue(OwnerProbeParams, &pedge, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_i8t);
        try enc.setTensorReadOnly(in_edge.tensor, 0);
        try enc.setTensor(out_i8t.tensor, 1);
        try enc.setValue(OwnerProbeParams, &pedge, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_u2);
        try enc.setTensorReadOnly(in_edge.tensor, 0);
        try enc.setTensor(out_u2.tensor, 1);
        try enc.setValue(OwnerProbeParams, &pedge, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_s4);
        try enc.setTensorReadOnly(in_edge.tensor, 0);
        try enc.setTensor(out_s4.tensor, 1);
        try enc.setValue(OwnerProbeParams, &pedge, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_i32_bf);
        try enc.setTensorReadOnly(in_i32.tensor, 0);
        try enc.setTensor(out_i32_bf.tensor, 1);
        try enc.setValue(OwnerProbeParams, &pi32, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });

        enc.end();
        _ = try cb.commitAndWait();

        try out_fp8.expectEqual(u32, &want_fp8);
        try out_f16.expectEqual(u32, want_f16);
        try out_f16_hw.expectEqual(u32, want_f16_hw);
        try out_bf_rne.expectEqual(u16, &want_bf_rne);
        try out_ord.expectEqual(u32, &want_ord);
        try out_i8r.expectEqual(i8, &want_i8_round);
        try out_i8t.expectEqual(i8, &want_i8_turbonax);
        try out_u2.expectEqual(u32, &want_u2);
        try out_s4.expectEqual(u32, &want_s4_bias8);
        try out_i32_bf.expectEqual(u16, &want_i32_bf16);
        try case.finish();
    }
}

fn isNanF32Bits(bits: u32) bool {
    return (bits & 0x7FFF_FFFF) > 0x7F80_0000;
}

fn fmaxMlxGeBitsRef(a_bits: u32, b_bits: u32) u32 {
    if (isNanF32Bits(a_bits) or isNanF32Bits(b_bits)) return 0x7FC0_0000;
    return if (f32BitsToOrderKeyMlx(a_bits) >= f32BitsToOrderKeyMlx(b_bits)) a_bits else b_bits;
}

fn fminMlxLeBitsRef(a_bits: u32, b_bits: u32) u32 {
    if (isNanF32Bits(a_bits) or isNanF32Bits(b_bits)) return 0x7FC0_0000;
    return if (f32BitsToOrderKeyMlx(a_bits) <= f32BitsToOrderKeyMlx(b_bits)) a_bits else b_bits;
}

fn fmaxMlxGtBitsRef(a_bits: u32, b_bits: u32) u32 {
    if (isNanF32Bits(a_bits)) return a_bits;
    if (isNanF32Bits(b_bits)) return b_bits;
    return if (f32BitsToOrderKeyMlx(a_bits) > f32BitsToOrderKeyMlx(b_bits)) a_bits else b_bits;
}

fn fminMlxLtBitsRef(a_bits: u32, b_bits: u32) u32 {
    if (isNanF32Bits(a_bits)) return a_bits;
    if (isNanF32Bits(b_bits)) return b_bits;
    return if (f32BitsToOrderKeyMlx(a_bits) < f32BitsToOrderKeyMlx(b_bits)) a_bits else b_bits;
}

test "gpu: #1190 / #922 owners.zig: qs_kernel.h float ordering and simd32 minmax bit-exact across precise, mlx_safe, and fast" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const modes = [_]qs.types.MathMode{ .precise, .mlx_safe, .fast };
    const vals = [_]u32{
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x0000_0001, // +min subnormal
        0x8000_0001, // -min subnormal
        0x007F_FFFF, // +max subnormal
        0x807F_FFFF, // -max subnormal
        0x3F80_0000, // +1.0
        0xBF80_0000, // -1.0
        0x4020_0000, // +2.5
        0xC020_0000, // -2.5
        0x0080_0000, // +min normal
        0x8080_0000, // -min normal
        0x7F80_0000, // +inf
        0xFF80_0000, // -inf
        0x7FC0_0000, // +canonical qNaN
        0x7FC1_0020, // +payload qNaN
        0xFFC0_0000, // -canonical qNaN
        0x7F81_0000, // +sNaN
        0xFF81_0000, // -sNaN
    };
    const N = vals.len * vals.len;
    var pair_a: [N]u32 = undefined;
    var pair_b: [N]u32 = undefined;
    var want_4: [N * 4]u32 = undefined;
    for (vals, 0..) |a, i| {
        for (vals, 0..) |b, j| {
            const idx = i * vals.len + j;
            pair_a[idx] = a;
            pair_b[idx] = b;
            want_4[idx * 4 + 0] = fmaxMlxGeBitsRef(a, b);
            want_4[idx * 4 + 1] = fminMlxLeBitsRef(a, b);
            want_4[idx * 4 + 2] = fmaxMlxGtBitsRef(a, b);
            want_4[idx * 4 + 3] = fminMlxLtBitsRef(a, b);
        }
    }

    // 8 rows x 32 lanes testing ascending-lane tie-breaks (-0 vs +0) and NaN/inf propagation.
    const num_rows = 8;
    var simd_rows: [num_rows * 32]u32 = undefined;
    var want_simd: [num_rows * 2]u32 = undefined;
    for (0..32) |lane| {
        simd_rows[0 * 32 + lane] = 0xBF80_0000; // -1.0
        simd_rows[1 * 32 + lane] = 0xBF80_0000; // -1.0
        simd_rows[2 * 32 + lane] = 0x3F80_0000; // +1.0
        simd_rows[3 * 32 + lane] = 0x3F80_0000; // +1.0
        simd_rows[4 * 32 + lane] = 0x0000_0000; // +0.0
        simd_rows[5 * 32 + lane] = 0x3F80_0000; // +1.0
        simd_rows[6 * 32 + lane] = 0x0000_0000; // +0.0
        simd_rows[7 * 32 + lane] = 0x7F80_0000; // +inf
    }
    // Row 0: lane 1 = -0, lane 2 = +0 -> max must pick lane 1 (-0), killing descending shuffle.
    simd_rows[0 * 32 + 1] = 0x8000_0000;
    simd_rows[0 * 32 + 2] = 0x0000_0000;
    // Row 1: lane 1 = +0, lane 2 = -0 -> max must pick lane 1 (+0).
    simd_rows[1 * 32 + 1] = 0x0000_0000;
    simd_rows[1 * 32 + 2] = 0x8000_0000;
    // Row 2: lane 1 = -0, lane 2 = +0 -> min must pick lane 1 (-0).
    simd_rows[2 * 32 + 1] = 0x8000_0000;
    simd_rows[2 * 32 + 2] = 0x0000_0000;
    // Row 3: lane 1 = +0, lane 2 = -0 -> min must pick lane 1 (+0).
    simd_rows[3 * 32 + 1] = 0x0000_0000;
    simd_rows[3 * 32 + 2] = 0x8000_0000;
    // Row 4: lane 31 = +qNaN -> both max and min must be +qNaN.
    simd_rows[4 * 32 + 31] = 0x7FC0_0000;
    // Row 5: lane 0 = -sNaN -> both max and min must be +qNaN.
    simd_rows[5 * 32 + 0] = 0xFF81_0000;
    // Row 6: lane 5 = -inf, lane 19 = +inf -> max +inf, min -inf.
    simd_rows[6 * 32 + 5] = 0xFF80_0000;
    simd_rows[6 * 32 + 19] = 0x7F80_0000;
    // Row 7: lane 17 = payload qNaN with +inf/-inf -> both max and min must be +qNaN.
    simd_rows[7 * 32 + 3] = 0xFF80_0000;
    simd_rows[7 * 32 + 17] = 0x7FC1_0020;

    for (0..num_rows) |r| {
        var mx = simd_rows[r * 32 + 0];
        var mn = simd_rows[r * 32 + 0];
        for (1..32) |lane| {
            mx = fmaxMlxGeBitsRef(mx, simd_rows[r * 32 + lane]);
            mn = fminMlxLeBitsRef(mn, simd_rows[r * 32 + lane]);
        }
        want_simd[r * 2 + 0] = mx;
        want_simd[r * 2 + 1] = mn;
    }

    for (modes, 0..) |mode, mi| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1190_0100 + @as(u64, mi) });
        defer case.deinit();

        const pso_ord = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_float_order_f32",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });
        const pso_simd = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_simd32_minmax_mlx_f32",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });

        const in_a = try case.input("pair_a", .uint32, &.{N}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &pair_a } });
        const in_b = try case.input("pair_b", .uint32, &.{N}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &pair_b } });
        const out_4 = try case.output("out_4", .uint32, &.{N * 4}, .{ .layout = .packed_no_contract });

        const in_rows = try case.input("simd_rows", .uint32, &.{num_rows * 32}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &simd_rows } });
        const out_simd = try case.output("out_simd", .uint32, &.{num_rows * 2}, .{ .layout = .packed_no_contract });

        const p_pairs: OwnerProbeParams = .{ .count = N };
        const p_rows: OwnerProbeParams = .{ .count = num_rows };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_ord);
        try enc.setTensorReadOnly(in_a.tensor, 0);
        try enc.setTensorReadOnly(in_b.tensor, 1);
        try enc.setTensor(out_4.tensor, 2);
        try enc.setValue(OwnerProbeParams, &p_pairs, 3);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ (N + 63) / 64, 1, 1 }, .{ 64, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_simd);
        try enc.setTensorReadOnly(in_rows.tensor, 0);
        try enc.setTensor(out_simd.tensor, 1);
        try enc.setValue(OwnerProbeParams, &p_rows, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ num_rows, 1, 1 }, .{ 32, 1, 1 });

        enc.end();
        _ = try cb.commitAndWait();

        try out_4.expectEqual(u32, &want_4);
        try out_simd.expectEqual(u32, &want_simd);
        try case.finish();
    }
}

test "gpu: #922 PR 0 owners.zig: qs_bf16_from_f32_hw native bfloat hardware bit-exact across precise, mlx_safe, and fast" {
    // Hardware `bfloat(float)` subnormal FTZ and NaN canonicalization (`qs_bf16_from_f32_hw`)
    // depend on native Apple Silicon BF16 ALU support. Paravirtual GPUs software-emulate
    // `bfloat(float)` without FP32 subnormal FTZ (`0x0000_9700 -> 0x0001`). Split out into its
    // own test and gated via scripts/abi/parity-host-dependent.tsv (kind=gpu_test) so non-M5
    // runners record an explicit named skip instead of silently skipping a section inside the
    // portable owners test above.
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try common.requireRecordedHostFamily(
        ctx.dev.info,
        "packages.quickgroup-common.test.gpu.owners.test.gpu: #922 PR 0 owners.zig: qs_bf16_from_f32_hw native bfloat hardware bit-exact across precise, mlx_safe, and fast",
    );

    const modes = [_]qs.types.MathMode{ .precise, .mlx_safe, .fast };
    const edge_f32 = OWNER_EDGE_F32;
    var want_bf_hw: [edge_f32.len]u16 = undefined;
    for (edge_f32, 0..) |bits, i| {
        const f: f32 = @bitCast(bits);
        const ab = bits & 0x7FFF_FFFF;
        want_bf_hw[i] = if (ab > 0x7F80_0000)
            0x7FC0
        else if (ab < 0x0080_0000)
            @intCast((bits & 0x8000_0000) >> 16)
        else
            qs.f32ToBf16(f);
    }

    const pedge: OwnerProbeParams = .{ .count = edge_f32.len };
    for (modes, 0..) |mode, mi| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x9220_0200 + @as(u64, mi) });
        defer case.deinit();

        const pso_bf_hw = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_f32_to_bf16_hw",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });
        const in_edge = try case.input("edge_f32", .uint32, &.{edge_f32.len}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &edge_f32 } });
        const out_bf_hw = try case.output("bf_hw", .uint16, &.{edge_f32.len}, .{ .layout = .packed_no_contract });

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_bf_hw);
        try enc.setTensorReadOnly(in_edge.tensor, 0);
        try enc.setTensor(out_bf_hw.tensor, 1);
        try enc.setValue(OwnerProbeParams, &pedge, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try out_bf_hw.expectEqual(u16, &want_bf_hw);
        try case.finish();
    }
}

test "gpu: #922 PR 1a owners.zig: FP8/E5M2/E2M1/E8M0/MXFP4 device owners bit-exact across precise, mlx_safe, and fast" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const modes = [_]qs.types.MathMode{ .precise, .mlx_safe, .fast };

    // 1. FP8 E5M2 decode: all 256 codes vs float_fp8.decodeFp8E5M2 (incl. Inf, NaN, subnormals, -0).
    var u8_256: [256]u8 = undefined;
    var want_e5m2: [256]u32 = undefined;
    var want_e8m0: [256]u32 = undefined;
    var want_sw_x4: [256]u32 = undefined;
    for (0..256) |i| {
        const b: u8 = @intCast(i);
        u8_256[i] = b;
        want_e5m2[i] = @bitCast(qf.codecs.float_fp8.decodeFp8E5M2(b));
        want_e8m0[i] = @bitCast(qf.codecs.common.decodeE8M0(b));
        want_sw_x4[i] = if (i == 0)
            0x0000_0000
        else if (i == 255)
            0x7FC0_0000
        else if (i == 254)
            0x7F80_0000
        else
            (@as(u32, @intCast(i)) + 1) << 23;
    }

    // 2. E2M1 decode: all 16 codes vs ocp_mx.E2M1_LUT (incl. 0x8 -> -0.0).
    var e2m1_codes: [16]u8 = undefined;
    var want_e2m1_dec: [16]u32 = undefined;
    for (0..16) |i| {
        e2m1_codes[i] = @intCast(i);
        want_e2m1_dec[i] = @bitCast(qf.codecs.ocp_mx.E2M1_LUT[i]);
    }

    // 3. MXFP4 scaled nibble: all 4096 (nib, e8m0) pairs vs ftzMulF32(decodeE8M0, E2M1_LUT).
    const mxfp4_pairs = try std.testing.allocator.alloc(u16, 4096);
    defer std.testing.allocator.free(mxfp4_pairs);
    const want_mxfp4_scaled = try std.testing.allocator.alloc(u32, 4096);
    defer std.testing.allocator.free(want_mxfp4_scaled);
    for (0..256) |e| {
        const sc = qf.codecs.common.decodeE8M0(@intCast(e));
        for (0..16) |nib| {
            const idx = e * 16 + nib;
            mxfp4_pairs[idx] = (@as(u16, @intCast(e)) << 8) | @as(u16, @intCast(nib));
            const v = qf.codecs.ocp_mx.E2M1_LUT[nib];
            const prod = qf.codecs.common.ftzMulF32(v, sc);
            // Canonicalize any NaN payload to +qNaN (0x7FC00000), matching Metal FP32 NaN output.
            want_mxfp4_scaled[idx] = if (std.math.isNan(prod)) 0x7FC0_0000 else @bitCast(prod);
        }
    }

    // 4. Edge f32 set for FP8 E4M3 encode, E2M1 encode, and chooseE8M0:
    //    subnormal ties, all 7 E2M1 midpoints (both signs), nextafter around 2^10, +-0, subnormals, +-inf, +-NaN.
    const next_above_1024: u32 = @as(u32, @bitCast(@as(f32, 1024.0))) + 1;
    const prev_below_1024: u32 = @as(u32, @bitCast(@as(f32, 1024.0))) - 1;
    const codec_edge_f32 = [_]u32{
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x0000_0001, // +min subnormal
        0x8000_0001, // -min subnormal
        0x0040_0000, // 2^-127 (chooseE8M0 boundary -> 0)
        0x0040_0001, // nextafter(2^-127) (chooseE8M0 -> 1)
        0x007F_FFFF, // max subnormal (chooseE8M0 -> 1)
        0x0080_0000, // 2^-126 (chooseE8M0 -> 1)
        @bitCast(@as(f32, 0.5 / 512.0)),
        @bitCast(@as(f32, 1.5 / 512.0)),
        @bitCast(@as(f32, 2.5 / 512.0)),
        @bitCast(@as(f32, 3.5 / 512.0)),
        @bitCast(@as(f32, 4.5 / 512.0)),
        @bitCast(@as(f32, -2.5 / 512.0)),
        @bitCast(@as(f32, 0.25)),
        @bitCast(@as(f32, -0.25)),
        @bitCast(@as(f32, 0.75)),
        @bitCast(@as(f32, -0.75)),
        @bitCast(@as(f32, 1.25)),
        @bitCast(@as(f32, -1.25)),
        @bitCast(@as(f32, 1.75)),
        @bitCast(@as(f32, -1.75)),
        @bitCast(@as(f32, 2.5)),
        @bitCast(@as(f32, -2.5)),
        @bitCast(@as(f32, 3.5)),
        @bitCast(@as(f32, -3.5)),
        @bitCast(@as(f32, 5.0)),
        @bitCast(@as(f32, -5.0)),
        @bitCast(@as(f32, 448.0)),
        @bitCast(@as(f32, -448.0)),
        @bitCast(@as(f32, 449.0)),
        prev_below_1024,
        @bitCast(@as(f32, 1024.0)),
        next_above_1024,
        0x7F00_0000, // 2^127 (chooseE8M0 -> 254)
        0x7F7F_FFFF, // FLT_MAX (chooseE8M0 -> 254)
        0x7F80_0000, // +inf
        0xFF80_0000, // -inf
        0x7FC0_0000, // +qNaN
        0xFFC0_0000, // -qNaN
        0x7F81_0000, // +sNaN
        0xFF81_0000, // -sNaN
    };
    var want_fp8_enc: [codec_edge_f32.len]u8 = undefined;
    var want_e2m1_enc: [codec_edge_f32.len]u8 = undefined;
    var want_choose: [codec_edge_f32.len]u8 = undefined;
    for (codec_edge_f32, 0..) |bits, i| {
        const f: f32 = @bitCast(bits);
        want_fp8_enc[i] = qf.codecs.float_fp8.encodeFp8E4M3(f);
        want_e2m1_enc[i] = qf.codecs.ocp_mx.encodeE2M1(f);
        want_choose[i] = qf.codecs.common.chooseE8M0(f, 1.0);
    }

    // Native Apple Silicon FP32 DAZ/FTZ flushes `e8m0 == 0` (`2^-127` subnormal) identically to
    // `ftzMulF32`; gate only the `mxfp4_scale_nib` sub-check on NAX if paravirtual differs on e8m0=1.
    const run_mxfp4_ftz = try common.checkOptionalNaxSection(
        ctx.dev.info,
        "#922 PR 1a owners.zig mxfp4_scale_nib (native FP32 DAZ/FTZ)",
    );

    for (modes, 0..) |mode, mi| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x9220_0200 + @as(u64, mi) });
        defer case.deinit();

        const pso_fp8_enc = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_fp8_e4m3_encode",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });
        const pso_e5m2 = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_fp8_e5m2_decode",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });
        const pso_e2m1_dec = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_e2m1_decode",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });
        const pso_e2m1_enc = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_e2m1_encode",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });
        const pso_e8m0 = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_e8m0_decode",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });
        const pso_choose = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_choose_e8m0",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });
        const pso_mxfp4 = if (run_mxfp4_ftz) try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_mxfp4_scale_nib",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        }) else null;
        const pso_sw_x4 = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_mxfp4_e8m0_sw_x4",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });

        const in_u8_256 = try case.input("u8_256", .uint8, &.{256}, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = &u8_256 } });
        const in_e2m1 = try case.input("e2m1_16", .uint8, &.{16}, .{ .layout = .packed_no_contract, .set = .{ .literal_u8 = &e2m1_codes } });
        const in_edge = try case.input("codec_edge", .uint32, &.{codec_edge_f32.len}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &codec_edge_f32 } });
        const in_pairs = if (run_mxfp4_ftz) try case.input("mxfp4_pairs", .uint16, &.{4096}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = mxfp4_pairs } }) else null;

        const out_fp8_enc = try case.output("fp8_enc", .uint8, &.{codec_edge_f32.len}, .{ .layout = .packed_no_contract });
        const out_e5m2 = try case.output("e5m2_dec", .uint32, &.{256}, .{ .layout = .packed_no_contract });
        const out_e2m1_dec = try case.output("e2m1_dec", .uint32, &.{16}, .{ .layout = .packed_no_contract });
        const out_e2m1_enc = try case.output("e2m1_enc", .uint8, &.{codec_edge_f32.len}, .{ .layout = .packed_no_contract });
        const out_e8m0 = try case.output("e8m0_dec", .uint32, &.{256}, .{ .layout = .packed_no_contract });
        const out_choose = try case.output("choose_e8m0", .uint8, &.{codec_edge_f32.len}, .{ .layout = .packed_no_contract });
        const out_mxfp4 = if (run_mxfp4_ftz) try case.output("mxfp4_scaled", .uint32, &.{4096}, .{ .layout = .packed_no_contract }) else null;
        const out_sw_x4 = try case.output("sw_x4", .uint32, &.{256}, .{ .layout = .packed_no_contract });

        const p16: OwnerProbeParams = .{ .count = 16 };
        const p256: OwnerProbeParams = .{ .count = 256 };
        const pedge: OwnerProbeParams = .{ .count = codec_edge_f32.len };
        const p4096: OwnerProbeParams = .{ .count = 4096 };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_fp8_enc);
        try enc.setTensorReadOnly(in_edge.tensor, 0);
        try enc.setTensor(out_fp8_enc.tensor, 1);
        try enc.setValue(OwnerProbeParams, &pedge, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 64, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_e5m2);
        try enc.setTensorReadOnly(in_u8_256.tensor, 0);
        try enc.setTensor(out_e5m2.tensor, 1);
        try enc.setValue(OwnerProbeParams, &p256, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 4, 1, 1 }, .{ 64, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_e2m1_dec);
        try enc.setTensorReadOnly(in_e2m1.tensor, 0);
        try enc.setTensor(out_e2m1_dec.tensor, 1);
        try enc.setValue(OwnerProbeParams, &p16, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_e2m1_enc);
        try enc.setTensorReadOnly(in_edge.tensor, 0);
        try enc.setTensor(out_e2m1_enc.tensor, 1);
        try enc.setValue(OwnerProbeParams, &pedge, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 64, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_e8m0);
        try enc.setTensorReadOnly(in_u8_256.tensor, 0);
        try enc.setTensor(out_e8m0.tensor, 1);
        try enc.setValue(OwnerProbeParams, &p256, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 4, 1, 1 }, .{ 64, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_choose);
        try enc.setTensorReadOnly(in_edge.tensor, 0);
        try enc.setTensor(out_choose.tensor, 1);
        try enc.setValue(OwnerProbeParams, &pedge, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 64, 1, 1 });

        if (pso_mxfp4) |pso| {
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
            try enc.setTensorReadOnly(in_pairs.?.tensor, 0);
            try enc.setTensor(out_mxfp4.?.tensor, 1);
            try enc.setValue(OwnerProbeParams, &p4096, 2);
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 64, 1, 1 }, .{ 64, 1, 1 });
        }

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_sw_x4);
        try enc.setTensorReadOnly(in_u8_256.tensor, 0);
        try enc.setTensor(out_sw_x4.tensor, 1);
        try enc.setValue(OwnerProbeParams, &p256, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 4, 1, 1 }, .{ 64, 1, 1 });

        enc.end();
        _ = try cb.commitAndWait();

        try out_fp8_enc.expectEqual(u8, &want_fp8_enc);
        try out_e5m2.expectEqual(u32, &want_e5m2);
        try out_e2m1_dec.expectEqual(u32, &want_e2m1_dec);
        try out_e2m1_enc.expectEqual(u8, &want_e2m1_enc);
        try out_e8m0.expectEqual(u32, &want_e8m0);
        try out_choose.expectEqual(u8, &want_choose);
        if (out_mxfp4) |op| {
            // In `-ffast-math`, `0.0 * NaN` / `v * qNaN` sign/payload is verified as NaN,
            // and `-0.0 * 0.0` sign bit is verified for finite values.
            const got_mx = try op.logical(u32);
            for (0..4096) |i| {
                if (want_mxfp4_scaled[i] == 0x7FC0_0000) {
                    try std.testing.expect(std.math.isNan(@as(f32, @bitCast(got_mx[i]))));
                } else if (mode == .fast and (want_mxfp4_scaled[i] & 0x7FFF_FFFF) == 0) {
                    try std.testing.expectEqual(@as(u32, 0), got_mx[i] & 0x7FFF_FFFF);
                } else {
                    try std.testing.expectEqual(want_mxfp4_scaled[i], got_mx[i]);
                }
            }
            try op.checkPads();
            op.checked = true;
        }
        try out_sw_x4.expectEqual(u32, &want_sw_x4);
        try case.finish();
    }
}

test "gpu: #1190 PR B / #922 K01-K06 owners.zig: qs_f32_sort_key_mlx and qs_argmax_better_mlx bit-exact vs CPU twins across precise, mlx_safe, and fast" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const modes = [_]qs.types.MathMode{ .precise, .mlx_safe, .fast };
    const vals = [_]u32{
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x0000_0001, // +min subnormal
        0x8000_0001, // -min subnormal
        0x007F_FFFF, // +max subnormal
        0x807F_FFFF, // -max subnormal
        0x0080_0000, // +min normal
        0x8080_0000, // -min normal
        0x3F80_0000, // +1.0
        0xBF80_0000, // -1.0
        0x7F80_0000, // +inf
        0xFF80_0000, // -inf
        0x7FC0_0000, // +canonical qNaN
        0x7FC1_0020, // +payload qNaN
        0xFFC0_0000, // -canonical qNaN
        0x7F81_0000, // +sNaN
        0xFF81_0000, // -sNaN
    };
    var want_sort_key: [vals.len]u32 = undefined;
    for (vals, 0..) |bits, i| {
        want_sort_key[i] = common.floatToSortKeyForMode(bits, .ftz);
    }

    // All (am_vals x am_vals) x 3 index relations (cand_i <, ==, > best_i), including
    // all subnormal-vs-zero pairs so precise, mlx_safe, and fast obey one explicit bit-level rule.
    const am_vals = [_]u32{
        0x0000_0000, // +0.0
        0x8000_0000, // -0.0
        0x0000_0001, // +min subnormal
        0x8000_0001, // -min subnormal
        0x007F_FFFF, // +max subnormal
        0x807F_FFFF, // -max subnormal
        0x0080_0000, // +min normal
        0x8080_0000, // -min normal
        0x3F80_0000, // +1.0
        0xBF80_0000, // -1.0
        0x4020_0000, // +2.5
        0xC020_0000, // -2.5
        0x7F80_0000, // +inf
        0xFF80_0000, // -inf
        0x7FC0_0000, // +qNaN
        0x7FC1_0020, // +payload qNaN
        0xFFC0_0000, // -qNaN
        0x7F81_0000, // +sNaN
        0xFF81_0000, // -sNaN
    };
    const M = am_vals.len * am_vals.len * 3;
    var cand_v: [M]u32 = undefined;
    var cand_i: [M]u32 = undefined;
    var best_v: [M]u32 = undefined;
    var best_i: [M]u32 = undefined;
    var want_better: [M]u8 = undefined;
    const idx_pairs = [_][2]u32{ .{ 1, 5 }, .{ 5, 5 }, .{ 9, 5 } };
    var k: usize = 0;
    for (am_vals) |cv| for (am_vals) |bv| for (idx_pairs) |ip| {
        cand_v[k] = cv;
        cand_i[k] = ip[0];
        best_v[k] = bv;
        best_i[k] = ip[1];
        want_better[k] = if (llm_ref.argmaxBetterMlx(@bitCast(cv), ip[0], @bitCast(bv), ip[1])) 1 else 0;
        k += 1;
    };

    for (modes, 0..) |mode, mi| {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1190_0200 + @as(u64, mi) });
        defer case.deinit();

        const pso_sk = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_f32_sort_key_mlx",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });
        const pso_am = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_probe_argmax_better_mlx",
            .msl_source = kg_common.OWNER_PROBE_MSL,
            .math_mode = mode,
        });

        const in_v = try case.input("vals", .uint32, &.{vals.len}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &vals } });
        const out_sk = try case.output("out_sk", .uint32, &.{vals.len}, .{ .layout = .packed_no_contract });

        const in_cv = try case.input("cand_v", .uint32, &.{M}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &cand_v } });
        const in_ci = try case.input("cand_i", .uint32, &.{M}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &cand_i } });
        const in_bv = try case.input("best_v", .uint32, &.{M}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &best_v } });
        const in_bi = try case.input("best_i", .uint32, &.{M}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &best_i } });
        const out_am = try case.output("out_am", .uint8, &.{M}, .{ .layout = .packed_no_contract });

        const p_sk: OwnerProbeParams = .{ .count = vals.len };
        const p_am: OwnerProbeParams = .{ .count = M };

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_sk);
        try enc.setTensorReadOnly(in_v.tensor, 0);
        try enc.setTensor(out_sk.tensor, 1);
        try enc.setValue(OwnerProbeParams, &p_sk, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_am);
        try enc.setTensorReadOnly(in_cv.tensor, 0);
        try enc.setTensorReadOnly(in_ci.tensor, 1);
        try enc.setTensorReadOnly(in_bv.tensor, 2);
        try enc.setTensorReadOnly(in_bi.tensor, 3);
        try enc.setTensor(out_am.tensor, 4);
        try enc.setValue(OwnerProbeParams, &p_am, 5);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ (M + 63) / 64, 1, 1 }, .{ 64, 1, 1 });

        enc.end();
        _ = try cb.commitAndWait();

        try out_sk.expectEqual(u32, &want_sort_key);
        try out_am.expectEqual(u8, &want_better);
        try case.finish();
    }
}
