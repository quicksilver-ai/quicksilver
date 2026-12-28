//! Kernel bundles, precompiled metallibs and math modes. The kernels of a group are tested in packages/groups/<group>/test/gpu/.
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const ops_host = @import("quickgroup_ops_host");
const test_operands = @import("qs_test_support").test_operands;
const common = @import("qs_test_support").gpu_common;
const checkOptionalNaxSection = common.checkOptionalNaxSection;

test "gpu: KernelBundle preflight and metallib loader reject missing/empty/precise/corrupt binaries cleanly" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const missing_metal: qs.KernelBundle = .{
        .fn_name_z = "k_cuda_only",
        .ptx_source = ".version 8.0\n",
    };
    try std.testing.expectError(qs.Error.UnsupportedOperation, ctx.dev.compileBundle(missing_metal));

    const empty_metallib: qs.KernelBundle = .{
        .fn_name_z = "k_empty_metallib",
        .metallib_binary = "",
    };
    try std.testing.expectError(qs.Error.PipelineCompileFailed, ctx.dev.compileBundle(empty_metallib));

    // Prebuilt metallib math mode is unknown: `.precise` is unconditionally refused.
    const precise_metallib: qs.KernelBundle = .{
        .fn_name_z = "k_precise_metallib",
        .metallib_binary = "MTLB_UNKNOWN",
        .math_mode = .precise,
    };
    try std.testing.expectError(qs.Error.PipelineCompileFailed, ctx.dev.compileBundle(precise_metallib));
    try std.testing.expectError(
        qs.Error.PipelineCompileFailed,
        ctx.dev.compileKernel(.metallib, "MTLB_UNKNOWN", "k_precise_metallib", .precise),
    );

    const corrupt_metallib: qs.KernelBundle = .{
        .fn_name_z = "k_corrupt_metallib",
        .metallib_binary = "NOT_A_VALID_MTLB_BINARY_PAYLOAD",
    };
    try std.testing.expectError(qs.Error.PipelineCompileFailed, ctx.dev.compileBundle(corrupt_metallib));
}

test "gpu: KernelBundle prebuilt metallib loader compiles, dispatches, and verifies output on Metal" {
    const allocator = std.testing.allocator;
    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const metallib = catalog.precompiled_catalog.precompiledMetallibBytes("qs_mlx_nax_qmm.metal") orelse {
        return error.MissingPrecompiledMetallib;
    };
    try std.testing.expect(std.mem.startsWith(u8, metallib, "MTLB"));

    // Valid metallib with a non-existent entry name must fail cleanly.
    const missing_fn_bundle: qs.KernelBundle = .{
        .fn_name_z = "qs_no_such_kernel_xyz",
        .metallib_binary = metallib,
        .math_mode = .fast,
    };
    try std.testing.expectError(qs.Error.PipelineCompileFailed, ctx.dev.compileBundle(missing_fn_bundle));

    // C35 (#239): isolate the `math_mode.forbidsPrebuilt()` gate (`backend.zig` / `metal.zig`) using
    // the exact valid `(metallib, "qs_mlx_bf16_copy")` pair proven to compile and run under `.fast` below.
    for ([_]qs.MathMode{ .precise, .mlx_safe, .mlx_stock }) |disallowed_mode| {
        const mismatched_bundle: qs.KernelBundle = .{
            .fn_name_z = "qs_mlx_bf16_copy",
            .metallib_binary = metallib,
            .math_mode = disallowed_mode,
        };
        try std.testing.expectError(qs.Error.PipelineCompileFailed, ctx.dev.compileBundle(mismatched_bundle));
        try std.testing.expectError(
            qs.Error.PipelineCompileFailed,
            ctx.dev.compileKernel(.metallib, metallib, "qs_mlx_bf16_copy", disallowed_mode),
        );
    }

    // Compile strictly from raw prebuilt `.metallib` bytes (no `.msl_source`), dispatch, and check output.
    const bundle: qs.KernelBundle = .{
        .fn_name_z = "qs_mlx_bf16_copy",
        .metallib_binary = metallib,
        .math_mode = .fast,
    };
    var pipe = try ctx.dev.compileBundle(bundle);
    defer pipe.deinit();

    const CopyParams = ops_host.mlx_nax_qmm.QsMlxCopyParams;
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x4b42_0001 });
    defer case.deinit();

    const n: usize = 8;
    const expected_bf16 = [_]u16{ 0x3f80, 0x4000, 0xc040, 0x3f00, 0x0000, 0x8000, 0x7f80, 0x4120 };
    const src = try case.input("src", .bfloat16, &.{@intCast(n)}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u16 = &expected_bf16 },
    });
    const dst = try case.output("dst", .bfloat16, &.{@intCast(n)}, .{ .layout = .packed_no_contract });

    const params: CopyParams = .{ .count = n };

    const tt = qs.op_contract.mintTestTicket();
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pipe);
    try enc.setTensorReadOnly(src.tensor, 0);
    try enc.setTensor(dst.tensor, 1);
    try enc.setValue(CopyParams, &params, 2);
    try enc.launchThreads(tt, .{ @intCast(n), 1, 1 }, .{ @intCast(n), 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    try dst.expectEqual(u16, &expected_bf16);
    try case.finish();
}

test "gpu: MathMode.mlx_safe compiles with MTLMathModeSafe + FMA contraction ON and strict IEEE fdiv" {
    const kg_common = @import("quickgroup_common");
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const probe_body =
        \\QS_KERNEL qs_gpu_mlx_safe_probe(
        \\    QS_BUF_IN(float, in_vals, 0),
        \\    QS_BUF_OUT(float, out_vals, 1)
        \\    QS_METAL_ATTRS
        \\) {
        \\    if (QS_THREAD_IDX_X() == 0u) {
        \\        const float a = in_vals[0];
        \\        const float b = in_vals[1];
        \\        const float c = in_vals[2];
        \\        const float num = in_vals[3];
        \\        const float den = in_vals[4];
        \\        out_vals[0] = a * b + c;
        \\        out_vals[1] = num / den;
        \\    }
        \\}
        \\
    ;
    const src = try kg_common.assemblePortableUnits(std.testing.allocator, &.{
        .{ .name = "qs_kernel.h", .source = kg_common.QS_KERNEL_HEADER },
        .{ .name = "mlx_safe_probe.qk.hpp", .source = probe_body },
    });
    defer std.testing.allocator.free(src);

    const pso_safe = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_gpu_mlx_safe_probe",
        .msl_source = src,
        .math_mode = .mlx_safe,
    });
    const pso_stock = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_gpu_mlx_safe_probe",
        .msl_source = src,
        .math_mode = .mlx_stock,
    });
    const pso_prec = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_gpu_mlx_safe_probe",
        .msl_source = src,
        .math_mode = .precise,
    });
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, pso_safe.math_mode);
    try std.testing.expectEqual(qs.types.MathMode.mlx_stock, pso_stock.math_mode);
    try std.testing.expectEqual(qs.types.MathMode.precise, pso_prec.math_mode);
    try std.testing.expect(pso_safe.raw != pso_prec.raw);
    try std.testing.expect(pso_stock.raw != pso_safe.raw and pso_stock.raw != pso_prec.raw);

    // a = 1 + 2^-23, b = 1 + 2^-23, c = -(1 + 2^-22):
    //   - FMA (mlx_safe): fma(a, b, c) == 2^-46 (0x28800000)
    //   - Non-FMA (precise): round(a * b) + c == 0.0 (0x00000000)
    // num = den = 1.0e38f (normal whose reciprocal 1.0e-38f is subnormal):
    //   - IEEE safe fdiv (both mlx_safe and precise): num / den == 1.0f (0x3F800000)
    const in_vals = [_]f32{
        @bitCast(@as(u32, 0x3F800001)), // 1 + 2^-23
        @bitCast(@as(u32, 0x3F800001)), // 1 + 2^-23
        @bitCast(@as(u32, 0xBF800002)), // -(1 + 2^-22)
        1.0e38,
        1.0e38,
    };
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6D78_0001 });
    defer case.deinit();

    const in_op = try case.input("in", .float32, &.{5}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &in_vals },
    });
    const safe_op = try case.output("out_safe", .float32, &.{2}, .{ .layout = .packed_no_contract });
    const stock_op = try case.output("out_stock", .float32, &.{2}, .{ .layout = .packed_no_contract });
    const prec_op = try case.output("out_prec", .float32, &.{2}, .{ .layout = .packed_no_contract });

    const tt = qs.op_contract.mintTestTicket();
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pso_safe);
    try enc.setTensorReadOnly(in_op.tensor, 0);
    try enc.setTensor(safe_op.tensor, 1);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    try enc.bindPipeline(tt, pso_stock);
    try enc.setTensorReadOnly(in_op.tensor, 0);
    try enc.setTensor(stock_op.tensor, 1);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    try enc.bindPipeline(tt, pso_prec);
    try enc.setTensorReadOnly(in_op.tensor, 0);
    try enc.setTensor(prec_op.tensor, 1);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();

    try safe_op.expectEqual(f32, &.{
        @bitCast(@as(u32, 0x28800000)), // 2^-46 (FMA contracted)
        @bitCast(@as(u32, 0x3F800000)), // 1.0f (strict IEEE fdiv)
    });
    try stock_op.expectEqual(f32, &.{
        @bitCast(@as(u32, 0x28800000)), // 2^-46 (FMA contracted under .mlx_stock)
        @bitCast(@as(u32, 0x3F800000)), // 1.0f (strict IEEE fdiv)
    });
    try prec_op.expectEqual(f32, &.{
        @bitCast(@as(u32, 0x00000000)), // 0.0f (FP_CONTRACT OFF)
        @bitCast(@as(u32, 0x3F800000)), // 1.0f (strict IEEE fdiv)
    });
    try case.finish();
}

test "gpu: qs_relu_nan_f32 and qs_floor_nonfinite_f32 bit-exact across all Metal math modes" {
    const kg_common = @import("quickgroup_common");
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const probe_body =
        \\QS_KERNEL qs_gpu_nonfinite_relu_floor_probe(
        \\    QS_BUF_IN(uint, in_bits, 0),
        \\    QS_BUF_OUT(uint, out_relu, 1),
        \\    QS_BUF_OUT(uint, out_floor, 2),
        \\    QS_BUF_OUT(uint, out_floor_nan_lo, 3)
        \\    QS_METAL_ATTRS
        \\) {
        \\    const uint i = QS_THREAD_IDX_X();
        \\    const float x = qs_bits_to_f32(in_bits[i]);
        \\    out_relu[i] = qs_f32_to_bits(qs_relu_nan_f32(x));
        \\    out_floor[i] = qs_f32_to_bits(qs_floor_nonfinite_f32(x, 1e-20f));
        \\    out_floor_nan_lo[i] = qs_f32_to_bits(qs_floor_nonfinite_f32(x, qs_bits_to_f32(0x7FC12345u)));
        \\}
        \\
    ;
    const src = try kg_common.assemblePortableUnits(std.testing.allocator, &.{
        .{ .name = "qs_kernel.h", .source = kg_common.QS_KERNEL_HEADER },
        .{ .name = "nonfinite_relu_floor_probe.qk.hpp", .source = probe_body },
    });
    defer std.testing.allocator.free(src);

    const inputs = [_]u32{
        0xFF800000, // -Inf
        0xFF7FFFFF, // -FLT_MAX
        0xBF800000, // -1.0
        0x80800000, // -min_normal
        0x80000001, // -subnormal
        0x80000000, // -0.0
        0x00000000, // +0.0
        0x00000001, // +subnormal (Apple GPU DAZ/FTZ -> +0.0)
        0x007FFFFF, // +max_subnormal (Apple GPU DAZ/FTZ -> +0.0)
        0x00800000, // +min_normal
        0x3F800000, // +1.0
        0x7F7FFFFF, // +FLT_MAX
        0x7F800000, // +Inf
        0x7FC00000, // +qNaN
        0xFFC00000, // -qNaN
        0x7F800001, // +sNaN
        0x7FC12345, // payload NaN
    };
    const want_relu = [_]u32{
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x00800000, 0x3F800000, 0x7F7FFFFF, 0x7F800000,
        0x7FC00000, 0xFFC00000, 0x7F800001, 0x7FC12345,
    };
    const lo_bits: u32 = @bitCast(@as(f32, 1e-20));
    const want_floor = [_]u32{
        0xFF800000, lo_bits, lo_bits, lo_bits, lo_bits, lo_bits, lo_bits,
        lo_bits, lo_bits, lo_bits, 0x3F800000, 0x7F7FFFFF, 0x7F800000,
        0x7FC00000, 0xFFC00000, 0x7F800001, 0x7FC12345,
    };
    const nan_lo: u32 = 0x7FC12345;
    const want_floor_nan_lo = [_]u32{
        nan_lo, nan_lo, nan_lo, nan_lo, nan_lo, nan_lo, nan_lo,
        nan_lo, nan_lo, nan_lo, nan_lo, nan_lo, nan_lo,
        0x7FC00000, 0xFFC00000, 0x7F800001, 0x7FC12345,
    };

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x6E66_1001 });
    defer case.deinit();
    const in_op = try case.input("in_bits", .uint32, &.{inputs.len}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_u32 = &inputs },
    });

    const modes = [_]qs.types.MathMode{ .precise, .mlx_safe, .mlx_stock, .fast };
    for (modes) |mode| {
        const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_gpu_nonfinite_relu_floor_probe",
            .msl_source = src,
            .math_mode = mode,
        });
        const out_relu = try case.output("out_relu", .uint32, &.{inputs.len}, .{ .layout = .packed_no_contract });
        const out_floor = try case.output("out_floor", .uint32, &.{inputs.len}, .{ .layout = .packed_no_contract });
        const out_floor_nan_lo = try case.output("out_floor_nan_lo", .uint32, &.{inputs.len}, .{ .layout = .packed_no_contract });

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso);
        try enc.setTensorReadOnly(in_op.tensor, 0);
        try enc.setTensor(out_relu.tensor, 1);
        try enc.setTensor(out_floor.tensor, 2);
        try enc.setTensor(out_floor_nan_lo.tensor, 3);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ inputs.len, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try out_relu.expectEqual(u32, &want_relu);
        try out_floor.expectEqual(u32, &want_floor);
        try out_floor_nan_lo.expectEqual(u32, &want_floor_nan_lo);
    }
    try case.finish();
}

test "gpu: the int8 scale helpers keep NaN and Inf and give the float max's bits on finite blocks, in all Metal math modes" {
    const kg_common = @import("quickgroup_common");
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // One simdgroup per block of 32 lanes x 2 values. `out_float` is the old float form. Each block has its own
    // floor. A NaN scale is written as the canonical NaN.
    const probe_body =
        \\QS_KERNEL qs_gpu_int8_scale_probe(
        \\    QS_BUF_IN(uint, in_bits, 0),
        \\    QS_BUF_IN(uint, floor_bits, 1),
        \\    QS_BUF_OUT(uint, out_new, 2),
        \\    QS_BUF_OUT(uint, out_float, 3)
        \\    QS_METAL_ATTRS
        \\) {
        \\    const uint blk = QS_BLOCK_IDX_X();
        \\    const uint lane = QS_HW_LANE_ID();
        \\    const float v0 = qs_bits_to_f32(in_bits[blk * 64u + lane * 2u]);
        \\    const float v1 = qs_bits_to_f32(in_bits[blk * 64u + lane * 2u + 1u]);
        \\    const float lo = qs_bits_to_f32(floor_bits[blk]);
        \\    const float a = qs_simd_absmax_f32(qs_absmax_bits_f32(qs_abs_bits_f32(v0), v1));
        \\    const float s = qs_floor_scale_f32(metal::precise::divide(a, 127.0f), lo);
        \\    const float fa = metal::simd_max(metal::max(metal::abs(v0), metal::abs(v1)));
        \\    const float fs = metal::max(metal::precise::divide(fa, 127.0f), lo);
        \\    if (lane == 0u) {
        \\        out_new[blk] = qs_isnan_f32(s) ? 0x7FC00000u : qs_f32_to_bits(s);
        \\        out_float[blk] = qs_f32_to_bits(fs);
        \\    }
        \\}
        \\
    ;
    const src = try kg_common.assemblePortableUnits(std.testing.allocator, &.{
        .{ .name = "qs_kernel.h", .source = kg_common.QS_KERNEL_HEADER },
        .{ .name = "int8_scale_probe.qk.hpp", .source = probe_body },
    });
    defer std.testing.allocator.free(src);

    const VALUES = 64;
    const SPECIALS = [_]u32{ 0x7FC00000, 0xFFC00000, 0x7F800001, 0x7FC12345, 0x7F800000, 0xFF800000 };
    const FLOORS = [_]f32{ 1e-20, 1e-12, 1.0, @bitCast(@as(u32, 0x00800000)) };
    // Magnitudes of the finite blocks: 0, subnormal, the smallest normal, below and above each floor, FLT_MAX.
    const MAGS = [_]f32{ 0.0, @bitCast(@as(u32, 0x00000001)), @bitCast(@as(u32, 0x007FFFFF)), @bitCast(@as(u32, 0x00800000)), 1e-36, 1e-19, 1e-11, 1.0, 126.9, 1e4, std.math.floatMax(f32) };
    const N_FINITE = FLOORS.len * MAGS.len;
    // One special value among finite ones at the first, a middle and the last place, and a block full of it.
    const N_SPECIAL = SPECIALS.len * 4;
    const BLOCKS = N_FINITE + N_SPECIAL;

    var in_bits: [BLOCKS * VALUES]u32 = undefined;
    var floor_bits: [BLOCKS]u32 = undefined;
    var rng: test_operands.Rng = .init(0x1108_0001);
    for (0..BLOCKS) |b| {
        const row = in_bits[b * VALUES ..][0..VALUES];
        const finite = b < N_FINITE;
        const mag: f32 = if (finite) MAGS[b % MAGS.len] else 3.0;
        floor_bits[b] = @bitCast(FLOORS[if (finite) b / MAGS.len else b % FLOORS.len]);
        for (row) |*v| v.* = @bitCast(mag * rng.nextUnitF32());
        row[@intCast(rng.nextU64() % VALUES)] = @bitCast(-mag);
        if (finite) continue;
        const s = b - N_FINITE;
        const special = SPECIALS[s / 4];
        switch (s % 4) {
            0 => row[0] = special,
            1 => row[37] = special,
            2 => row[VALUES - 1] = special,
            else => @memset(row, special),
        }
    }

    // The expected scales, computed here: max(max|x| / 127, floor). A subnormal quotient is below every floor.
    var want: [BLOCKS]u32 = undefined;
    for (&want, 0..) |*w, b| {
        if (b >= N_FINITE) {
            const is_nan = SPECIALS[(b - N_FINITE) / 4] & 0x7FFFFFFF > 0x7F800000;
            w.* = if (is_nan) 0x7FC00000 else 0x7F800000;
            continue;
        }
        var a: f32 = 0;
        for (in_bits[b * VALUES ..][0..VALUES]) |v| a = @max(a, @abs(@as(f32, @bitCast(v))));
        w.* = @bitCast(@max(a / 127.0, @as(f32, @bitCast(floor_bits[b]))));
    }

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x1108_0002 });
    defer case.deinit();
    const in_op = try case.input("in_bits", .uint32, &.{in_bits.len}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &in_bits } });
    const floor_op = try case.input("floor_bits", .uint32, &.{BLOCKS}, .{ .layout = .packed_no_contract, .set = .{ .literal_u32 = &floor_bits } });

    for ([_]qs.types.MathMode{ .precise, .mlx_safe, .mlx_stock, .fast }) |mode| {
        const pso = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_gpu_int8_scale_probe",
            .msl_source = src,
            .math_mode = mode,
        });
        const out_new = try case.output("out_new", .uint32, &.{BLOCKS}, .{ .layout = .packed_no_contract });
        const out_float = try case.scratch("out_float", .uint32, &.{BLOCKS}, .{ .layout = .packed_no_contract });

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso);
        try enc.setTensorReadOnly(in_op.tensor, 0);
        try enc.setTensorReadOnly(floor_op.tensor, 1);
        try enc.setTensor(out_new.tensor, 2);
        try enc.setTensor(out_float.tensor, 3);
        try enc.launchThreadgroups(tt, .{ BLOCKS, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try out_new.expectEqual(u32, &want);
        // The float form has the same bits on every finite block, and turns NaN blocks into finite scales. If it
        // did not lose any NaN, this test would prove nothing.
        const old = out_float.tensor.hostSlice(u32) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(u32, want[0..N_FINITE], old[0..N_FINITE]);
        var old_lost: usize = 0;
        for (N_FINITE..BLOCKS) |b| {
            if (want[b] == 0x7FC00000 and old[b] & 0x7FFFFFFF < 0x7F800000) old_lost += 1;
        }
        try std.testing.expect(old_lost > 0);
    }
    try case.finish();
}

test "gpu: metal_units precompiled metallibs hit on Metal for all declared units and modes (B-T2)" {
    const allocator = std.testing.allocator;
    const kg_common = @import("quickgroup_common");
    const kg_elem = @import("quickgroup_elem");
    const kg_formats = @import("quickgroup_formats");
    const kg_ops = @import("quickgroup_ops");
    const fusion_gen = @import("qs_fusion_generated");
    const precompiled_metallibs = @import("precompiled_metallibs");

    // Skip explicitly ONLY when built with -Dprecompile-metal=false; never silently pass on missing metallibs.
    if (!precompiled_metallibs.precompile_enabled) return error.SkipZigTest;

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    // Every declared unit must have non-null embedded metallib bytes (single-owner table walk).
    for (catalog.metal_units.units) |u| {
        if (u.aot != .precompiled) continue;
        try std.testing.expect(catalog.precompiled_catalog.precompiledMetallibBytes(u.name) != null);
    }

    const mc = qs.backend.metal.c;
    const misses_before = mc.C.call(.qs_library_precompiled_miss_count, .{});
    const cat_misses_before = catalog.precompiled_catalog.missCount();
    const dev_lv = ctx.dev.info.api_version;
    var checks_run: usize = 0;

    // 1. quickgroup-ops units across all declared modes (including .mlx_stock).
    const ops_checks = [_]struct { id: catalog.metal_units.UnitId, src: []const u8, fn_z: [:0]const u8 }{
        .{ .id = .kg_ops_copy, .src = kg_ops.COPY_MSL, .fn_z = "qs_embed_take_bf16" },
        .{ .id = .kg_ops_layout, .src = kg_ops.LAYOUT_MSL, .fn_z = "qs_elemwise_bf16" },
        .{ .id = .kg_ops_matmul_mlx, .src = kg_ops.MATMUL_MLX_MSL, .fn_z = "qs_bf16_mlx_gemv_nt_m1_bf16" },
        .{ .id = .kg_ops_sdpa, .src = kg_ops.SDPA_MSL, .fn_z = "qs_dense_sdpa_mlx_bf16" },
    };
    var expected_checks: usize = 9 + 1;
    for (ops_checks) |chk| {
        const u = catalog.metal_units.get(chk.id);
        expected_checks += u.modes.len;
        for (u.modes) |mode| {
            _ = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
                .fn_name_z = chk.fn_z,
                .msl_source = chk.src,
                .math_mode = mode,
            });
            try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
                ctx.dev.raw,
                chk.src.ptr,
                chk.src.len,
                dev_lv,
                @intFromEnum(mode),
            }));
            checks_run += 1;
        }
    }

    // 1b. quickgroup-elem KGDAG units across all declared modes (.mlx_safe + .mlx_stock).
    for (kg_elem.GATHER_MM_ENTRIES) |entry| {
        const u = catalog.metal_units.elemUnitFor(entry) orelse return error.MissingElemUnitForEntry;
        expected_checks += u.modes.len;
        for (u.modes) |mode| {
            _ = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
                .fn_name_z = entry,
                .msl_source = u.source,
                .math_mode = mode,
            });
            try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
                ctx.dev.raw,
                u.source.ptr,
                u.source.len,
                dev_lv,
                @intFromEnum(mode),
            }));
            checks_run += 1;
        }
    }

    const reg_count = mc.C.call(.qs_library_precompiled_count, .{});
    try std.testing.expectEqual(@as(c_int, @intCast(catalog.precompiled_catalog.expectedRegisteredCountForApiVersion(dev_lv))), reg_count);

    // 2. Kernel-group LLM units through production bundle helpers (KGDAG core precise, transcendental mlx_safe) and argmax_partials.
    const kg_llm = @import("quickgroup_llm");
    const core_b = try @import("quickgroup_llm_host").llm.groupLlmCoreBundle(.metal, "qs_fus__llm_greedy_argmax_bf16");
    _ = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, core_b);
    try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw,
        core_b.msl_source.?.ptr,
        core_b.msl_source.?.len,
        dev_lv,
        @intFromEnum(qs.types.MathMode.precise),
    }));
    checks_run += 1;

    _ = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_llm_argmax_partials_f32",
        .msl_source = kg_llm.ARGMAX_PARTIALS_MSL,
        .math_mode = .precise,
    });
    try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw,
        kg_llm.ARGMAX_PARTIALS_MSL.ptr,
        kg_llm.ARGMAX_PARTIALS_MSL.len,
        dev_lv,
        @intFromEnum(qs.types.MathMode.precise),
    }));
    checks_run += 1;

    const tr_b = try @import("quickgroup_llm_host").llm.groupLlmTranscendentalBundle(.metal, "qs_fus__llm_fused_gate_up_bf16");
    _ = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, tr_b);
    try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw,
        tr_b.msl_source.?.ptr,
        tr_b.msl_source.?.len,
        dev_lv,
        @intFromEnum(qs.types.MathMode.mlx_safe),
    }));
    checks_run += 1;

    // 3. Kernel-group formats (G03 decode + quant), fusion standalone units, and common smoke (G04).
    const kg_fusion = @import("quickgroup_fusion");
    _ = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fusion_pf_gemm_moe_group_u32",
        .msl_source = kg_fusion.rdna_routing_ref.standalone_msl.MOE_GROUP_DEDUP_MSL,
        .math_mode = .precise,
    });
    try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw,
        kg_fusion.rdna_routing_ref.standalone_msl.MOE_GROUP_DEDUP_MSL.ptr,
        kg_fusion.rdna_routing_ref.standalone_msl.MOE_GROUP_DEDUP_MSL.len,
        dev_lv,
        @intFromEnum(qs.types.MathMode.precise),
    }));
    checks_run += 1;

    _ = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fusion_head_pick_toph_f32",
        .msl_source = kg_fusion.rdna_routing_ref.standalone_msl.HEAD_PICK_MSL,
        .math_mode = .precise,
    });
    try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw,
        kg_fusion.rdna_routing_ref.standalone_msl.HEAD_PICK_MSL.ptr,
        kg_fusion.rdna_routing_ref.standalone_msl.HEAD_PICK_MSL.len,
        dev_lv,
        @intFromEnum(qs.types.MathMode.precise),
    }));
    checks_run += 1;

    _ = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fusion_gdn_norm_gate_q8_f32",
        .msl_source = kg_fusion.rdna_decode_ops_ref.standalone_msl.RDNA_DECODE_OPS_MSL,
        .math_mode = .precise,
    });
    try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw,
        kg_fusion.rdna_decode_ops_ref.standalone_msl.RDNA_DECODE_OPS_MSL.ptr,
        kg_fusion.rdna_decode_ops_ref.standalone_msl.RDNA_DECODE_OPS_MSL.len,
        dev_lv,
        @intFromEnum(qs.types.MathMode.precise),
    }));
    checks_run += 1;

    _ = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fusion_init_hc_f32",
        .msl_source = kg_fusion.rdna_qwen4_aux_ref.standalone_msl.RDNA_QWEN4_AUX_MSL,
        .math_mode = .precise,
    });
    try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw,
        kg_fusion.rdna_qwen4_aux_ref.standalone_msl.RDNA_QWEN4_AUX_MSL.ptr,
        kg_fusion.rdna_qwen4_aux_ref.standalone_msl.RDNA_QWEN4_AUX_MSL.len,
        dev_lv,
        @intFromEnum(qs.types.MathMode.precise),
    }));
    checks_run += 1;
    const fmt_quant_msl = try kg_formats.assembleFormatsQuantMsl(allocator);
    defer allocator.free(fmt_quant_msl);
    _ = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fmt_quant_q8_1_f32",
        .msl_source = fmt_quant_msl,
        .math_mode = .precise,
    });
    try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw,
        fmt_quant_msl.ptr,
        fmt_quant_msl.len,
        dev_lv,
        @intFromEnum(qs.types.MathMode.precise),
    }));
    checks_run += 1;

    const smoke_msl = try kg_common.assembleSmokeMsl(allocator);
    defer allocator.free(smoke_msl);
    _ = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_common_smoke_bf16",
        .msl_source = smoke_msl,
        .math_mode = .precise,
    });
    try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw,
        smoke_msl.ptr,
        smoke_msl.len,
        dev_lv,
        @intFromEnum(qs.types.MathMode.precise),
    }));
    checks_run += 1;

    // 4. Metal 4 NAX units + Tier 2 collapsed split-K/fused/accum across all declared modes (incl. .mlx_stock).
    const accum_modes = catalog.metal_units.get(.qs_mlx_nax_splitk_accum).modes;
    expected_checks += accum_modes.len;
    for (accum_modes) |mode| {
        const accum_src = ops_host.mlx_nax_gemm.SPLITK_ACCUM_SOURCE;
        _ = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_mlx_gemm_splitk_accum_bf16_f32",
            .msl_source = accum_src,
            .math_mode = mode,
        });
        try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
            ctx.dev.raw,
            accum_src.ptr,
            accum_src.len,
            dev_lv,
            @intFromEnum(mode),
        }));
        checks_run += 1;
    }

    const has_nax = try checkOptionalNaxSection(ctx.dev.info, "metal_units precompiled Metal 4 NAX metallibs");
    if (has_nax) {
        const nax_checks = [_]struct { id: catalog.metal_units.UnitId, src: []const u8, fn_z: [:0]const u8 }{
            .{ .id = .qs_mlx_nax_qmm, .src = ops_host.mlx_nax_qmm.SOURCE, .fn_z = "qs_q4_g64_mlx_qmv_fast_bf16" },
            .{ .id = .qs_mlx_nax_sdpa, .src = ops_host.mlx_nax_sdpa.SOURCE, .fn_z = "qs_mlx_attn_split_nax_bf16_d256" },
            .{ .id = .qs_mlx_nax_gemm_thin, .src = ops_host.mlx_nax_gemm.THIN_SOURCE, .fn_z = "qs_mlx_gemm_thin_nax_nt_sn1_bf16" },
            .{ .id = .qs_mlx_nax_gemm_splitk, .src = ops_host.mlx_nax_gemm.SPLITK_SOURCE, .fn_z = "qs_mlx_gemm_splitk_nax_nt_bm128_bn128_bk512_wm4_wn4_am0_an0_bf16" },
            .{ .id = .qs_mlx_nax_gemm_splitk, .src = ops_host.mlx_nax_gemm.SPLITK_SOURCE, .fn_z = "qs_mlx_gemm_splitk_nax_nn_bm64_bn64_bk256_wm2_wn2_am1_an1_bf16" },
            .{ .id = .qs_mlx_nax_gemm_fused, .src = ops_host.mlx_nax_gemm.FUSED_SOURCE, .fn_z = "qs_mlx_gemm_fused_nax_nt_bm128_bn128_bk512_wm4_wn4_am0_an0_bf16" },
            .{ .id = .qs_mlx_nax_gemm_fused, .src = ops_host.mlx_nax_gemm.FUSED_SOURCE, .fn_z = "qs_mlx_gemm_fused_nax_nn_bm64_bn128_bk64_wm2_wn4_am1_an1_bf16" },
        };
        for (nax_checks) |chk| {
            const u = catalog.metal_units.get(chk.id);
            expected_checks += u.modes.len;
            for (u.modes) |mode| {
                _ = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
                    .fn_name_z = chk.fn_z,
                    .msl_source = chk.src,
                    .math_mode = mode,
                });
                try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
                    ctx.dev.raw,
                    chk.src.ptr,
                    chk.src.len,
                    dev_lv,
                    @intFromEnum(mode),
                }));
                checks_run += 1;
            }
        }
    }

    // 4b. Generated fusion units (#851): every Metal 3.2 unit (and every Metal 4.0 unit on NAX)
    // in the single `metal_units.units` list must load from the precompiled metallib with zero JIT.
    var generated_checked: usize = 0;
    for (catalog.metal_units.units) |u| {
        if (!u.is_generated or u.aot != .precompiled) continue;
        if (u.metal_std == .metal4_0 and !has_nax) continue;
        const fn_z = u.fn_name orelse return error.MissingGeneratedFnName;
        for (u.modes) |rt_mode| {
            _ = try catalog.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
                .fn_name_z = fn_z,
                .msl_source = u.source,
                .math_mode = rt_mode,
            });
            try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
                ctx.dev.raw,
                u.source.ptr,
                u.source.len,
                dev_lv,
                @intFromEnum(rt_mode),
            }));
            checks_run += 1;
            expected_checks += 1;
            generated_checked += 1;
        }
    }
    try std.testing.expect(generated_checked > 0);

    // Verify `qs_fusion_generated` caller surface hits the exact same precompiled entries.
    try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw,
        fusion_gen.smoke_map_identity_metal_msl.ptr,
        fusion_gen.smoke_map_identity_metal_msl.len,
        dev_lv,
        @intFromEnum(fusion_gen.smoke_map_identity_metal_math_mode),
    }));
    if (has_nax) {
        try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
            ctx.dev.raw,
            fusion_gen.nax_gemm_i8_b256f_bf16_metal_msl.ptr,
            fusion_gen.nax_gemm_i8_b256f_bf16_metal_msl.len,
            dev_lv,
            @intFromEnum(fusion_gen.nax_gemm_i8_b256f_bf16_metal_math_mode),
        }));
        try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
            ctx.dev.raw,
            fusion_gen.nax_bf16_gemm_nt_residual_bf16_metal_msl.ptr,
            fusion_gen.nax_bf16_gemm_nt_residual_bf16_metal_msl.len,
            dev_lv,
            @intFromEnum(fusion_gen.nax_bf16_gemm_nt_residual_bf16_metal_math_mode),
        }));
        try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
            ctx.dev.raw,
            fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_msl.ptr,
            fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_msl.len,
            dev_lv,
            @intFromEnum(fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_math_mode),
        }));
        try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
            ctx.dev.raw,
            fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_msl.ptr,
            fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_msl.len,
            dev_lv,
            @intFromEnum(fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_math_mode),
        }));
        try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
            ctx.dev.raw,
            fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_msl.ptr,
            fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_msl.len,
            dev_lv,
            @intFromEnum(fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_math_mode),
        }));
    }

    // Zero precompiled misses across every declared unit and mode.
    try std.testing.expectEqual(misses_before, mc.C.call(.qs_library_precompiled_miss_count, .{}));
    try std.testing.expectEqual(cat_misses_before, catalog.precompiled_catalog.missCount());

    // 5. Negative control: uncataloged inline MSL reports JIT (0) without triggering miss counter.
    const inline_msl =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void qs_precompile_neg_ctrl_noop(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        \\    if (i == 0) x[0] = x[0];
        \\}
    ;
    _ = try ctx.pipelines.getOrCompile(ctx.dev, inline_msl, "qs_precompile_neg_ctrl_noop", .precise);
    try std.testing.expectEqual(@as(c_int, 0), mc.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw,
        inline_msl.ptr,
        inline_msl.len,
        dev_lv,
        @intFromEnum(qs.types.MathMode.precise),
    }));
    checks_run += 1;
    try std.testing.expectEqual(misses_before, mc.C.call(.qs_library_precompiled_miss_count, .{}));
    try std.testing.expectEqual(cat_misses_before, catalog.precompiled_catalog.missCount());

    // Anti-vacuous gate: prove every declared unit + negative control actually executed.
    try std.testing.expectEqual(expected_checks, checks_run);
}

test "gpu: metal_units production getters hit precompiled metallibs under default and mlx math orders (A1)" {
    const precompiled_metallibs = @import("precompiled_metallibs");
    if (!precompiled_metallibs.precompile_enabled) return error.SkipZigTest;

    var ctx = qs.Context.init(std.testing.allocator) catch |err| return common.handleMissingDevice(err);
    defer ctx.deinit();

    const mc = qs.backend.metal.c;
    const misses_before = mc.C.call(.qs_library_precompiled_miss_count, .{});
    const cat_misses_before = catalog.precompiled_catalog.missCount();
    const has_nax = try checkOptionalNaxSection(ctx.dev.info, "metal_units A1 production getters NAX");

    const dev_lv = ctx.dev.info.api_version;

    inline for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |order| {
        const order_mode = qs.math_mode.fromOrder(order);
        const mm_u = catalog.metal_units.getFusion("qs_fus__ops_bf16_gemm_nt");
        const mm_expected = mm_u.modes[0];
        const p_mm = try ops_host.ops.getGroupOpsMatmulFastPsoForTest(ctx.dev, &ctx.pipelines, "qs_fus__ops_bf16_gemm_nt", order);
        try std.testing.expectEqual(mm_expected, p_mm.math_mode);
        try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
            ctx.dev.raw,
            mm_u.source.ptr,
            mm_u.source.len,
            dev_lv,
            @intFromEnum(mm_expected),
        }));

        if (has_nax) {
            const ops_nax_u = catalog.metal_units.getFusion("qs_fus__nax_bf16_gemm_nt_nax");
            const ops_nax_expected = ops_nax_u.modes[0];
            const p_nax = try ops_host.ops.getNaxOpPsoForTest(ctx.dev, &ctx.pipelines, "qs_fus__nax_bf16_gemm_nt_nax", order);
            try std.testing.expectEqual(ops_nax_expected, p_nax.math_mode);
            try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
                ctx.dev.raw,
                ops_nax_u.source.ptr,
                ops_nax_u.source.len,
                dev_lv,
                @intFromEnum(ops_nax_expected),
            }));

            const gemm_expected = catalog.metal_units.primaryMode(.qs_mlx_nax_gemm_thin);
            const p_thin = try ops_host.mlx_nax_gemm.getThinPsoForTest(ctx.dev, &ctx.pipelines, "qs_mlx_gemm_thin_nax_nt_sn1_bf16", order);
            try std.testing.expectEqual(gemm_expected, p_thin.math_mode);
            try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
                ctx.dev.raw,
                ops_host.mlx_nax_gemm.THIN_SOURCE.ptr,
                ops_host.mlx_nax_gemm.THIN_SOURCE.len,
                dev_lv,
                @intFromEnum(gemm_expected),
            }));

            const qmm_expected = catalog.metal_units.primaryMode(.qs_mlx_nax_qmm);
            const p_qmm = try ops_host.mlx_nax_qmm.getPsoForTest(ctx.dev, &ctx.pipelines, "qs_q4_g64_mlx_qmv_fast_bf16", order);
            try std.testing.expectEqual(qmm_expected, p_qmm.math_mode);
            try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
                ctx.dev.raw,
                ops_host.mlx_nax_qmm.SOURCE.ptr,
                ops_host.mlx_nax_qmm.SOURCE.len,
                dev_lv,
                @intFromEnum(qmm_expected),
            }));

            // Site 6 (`mlx_nax_qmm.naxOpsBundle`) moved to `.mlx_safe` (#520 MM-2b, M5 Ultra confirmed).
            const qmm_ops_u = catalog.metal_units.getFusion("qs_fus__nax_q4_g64_mlx_qmv_nax_bf16");
            const qmm_ops_expected = qmm_ops_u.modes[0];
            const p_qmm_ops = try ops_host.mlx_nax_qmm.getNaxOpsPsoForTest(ctx.dev, &ctx.pipelines, "qs_fus__nax_q4_g64_mlx_qmv_nax_bf16", order);
            try std.testing.expectEqual(qmm_ops_expected, p_qmm_ops.math_mode);
            try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
                ctx.dev.raw,
                qmm_ops_u.source.ptr,
                qmm_ops_u.source.len,
                dev_lv,
                @intFromEnum(qmm_ops_expected),
            }));

            // Site 7 (`mlx_nax_sdpa`) stays order-dependent (#520 D5 exception).
            const p_sdpa = try ops_host.mlx_nax_sdpa.getPsoForTest(ctx.dev, &ctx.pipelines, "qs_mlx_attn_split_nax_bf16_d256", order);
            try std.testing.expectEqual(order_mode, p_sdpa.math_mode);
            try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
                ctx.dev.raw,
                ops_host.mlx_nax_sdpa.SOURCE.ptr,
                ops_host.mlx_nax_sdpa.SOURCE.len,
                dev_lv,
                @intFromEnum(order_mode),
            }));
        }
    }

    try std.testing.expectEqual(misses_before, mc.C.call(.qs_library_precompiled_miss_count, .{}));
    try std.testing.expectEqual(cat_misses_before, catalog.precompiled_catalog.missCount());
}

test "gpu: fc-specialize T1-T5 and function-constant specialization across MSL, metallib, and precompiled cache" {
    const fc_probe_metallib = @import("fc_probe_metallib");
    const fc_probe_msl: []const u8 = @embedFile("fixtures/fc_probe.metal");

    var ctx = try qs.Context.initBackend(std.testing.allocator, .metal);
    defer ctx.deinit();

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x0700_0001 });
    defer case.deinit();
    const out_op = try case.output("out", .uint32, &.{16}, .{ .layout = .packed_no_contract });
    const tt = qs.op_contract.mintTestTicket();

    const RunOne = struct {
        fn exec(c: *qs.Context, pso: qs.Pipeline, op: *test_operands.Operand, ticket: qs.op_contract.DispatchTicket) !u32 {
            return execWithFc(c, pso, null, op, ticket);
        }

        fn execFc(c: *qs.Context, pso: qs.Pipeline, fc: *const qs.FnConstants, op: *test_operands.Operand, ticket: qs.op_contract.DispatchTicket) !u32 {
            return execWithFc(c, pso, fc, op, ticket);
        }

        fn execWithFc(c: *qs.Context, pso: qs.Pipeline, fc: ?*const qs.FnConstants, op: *test_operands.Operand, ticket: qs.op_contract.DispatchTicket) !u32 {
            const raw_u32: []u32 = @alignCast(std.mem.bytesAsSlice(
                u32,
                op.rawBytes()[op.layout.byte_offset .. op.layout.byte_offset + 16 * @sizeOf(u32)],
            ));
            raw_u32[0] = 0xdeadbeef;
            const buf = op.gpu_buf.?;
            var cb = try c.beginCommandBuffer(false);
            defer cb.release();
            var enc = try cb.beginCompute();
            if (fc) |expected_fc| {
                try enc.bindSpecializedPipeline(ticket, pso, expected_fc);
            } else {
                try enc.bindPipeline(ticket, pso);
            }
            try enc.setBufferHeld(buf.raw, buf.ownerHold().?, op.tensor.byteOffset(), 0);
            try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();
            try op.checkPads();
            op.checked = true;
            return (try op.logical(u32))[0];
        }
    };

    // #700 core specialization: separate cached pipelines per constant set + required/undeclared refusal.
    var fc_a: qs.FnConstants = .{};
    try fc_a.putBool(0, true);
    try fc_a.putUint32(1, 5);
    try fc_a.putUint32(2, 7);
    var fc_b: qs.FnConstants = .{};
    try fc_b.putUint32(1, 5);
    try fc_b.putBool(0, false);
    try fc_b.putUint32(2, 7);

    const before_cnt = ctx.pipelines.count();
    const pa = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_shared_a_k", .precise, &fc_a);
    const pb = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_shared_a_k", .precise, &fc_b);
    const pa_again = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_shared_a_k", .precise, &fc_a);
    try std.testing.expect(pa.raw != pb.raw);
    try std.testing.expectEqual(pa.raw, pa_again.raw);
    try std.testing.expectEqual(before_cnt + 2, ctx.pipelines.count());
    try std.testing.expectEqual(@as(u32, 22), try RunOne.execFc(&ctx, pa, &fc_a, out_op, tt));
    try std.testing.expectEqual(@as(u32, 13), try RunOne.execFc(&ctx, pb, &fc_b, out_op, tt));

    // Signed int32 function constant (`fc_signed_k`, MTLDataTypeInt bitcast check).
    var fc_signed: qs.FnConstants = .{};
    try fc_signed.putInt32(3, -7);
    const p_signed = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_signed_k", .precise, &fc_signed);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFF9), try RunOne.execFc(&ctx, p_signed, &fc_signed, out_op, tt));

    // Required constant missing on MSL -> PipelineCompileFailed naming the missing constant.
    try std.testing.expectError(
        qs.Error.PipelineCompileFailed,
        catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_u_k", .precise),
    );
    try std.testing.expect(std.mem.indexOf(u8, ctx.dev.vt.lastError(), "fc_mul") != null);

    // Undeclared constant index refused strictly (D5) naming the library kind.
    var fc_undecl: qs.FnConstants = .{};
    try fc_undecl.putBool(0, true);
    try fc_undecl.putUint32(1, 5);
    try std.testing.expectError(
        qs.Error.PipelineCompileFailed,
        catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_shared_b_k", .precise, &fc_undecl),
    );
    try std.testing.expect(std.mem.indexOf(u8, ctx.dev.vt.lastError(), "index 1") != null);

    // T1 (P04): MSL function with ONLY optional constants (`fc_opt_k`), called with NO values:
    // compiles via `newFunctionWithName:constantValues:` (never aborts), `is_function_constant_defined` is false.
    const p_t1 = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_opt_k", .precise);
    try std.testing.expectEqual(@as(u32, 15), try RunOne.exec(&ctx, p_t1, out_op, tt));

    // T2: Same `fc_opt_k` with optional value `fc_add = 100`: kernel sees 100 -> 15 + 100 = 115.
    var fc_opt100: qs.FnConstants = .{};
    try fc_opt100.putUint32(5, 100);
    const p_t2 = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_opt_k", .precise, &fc_opt100);
    try std.testing.expectEqual(@as(u32, 115), try RunOne.execFc(&ctx, p_t2, &fc_opt100, out_op, tt));

    // T3-T5 require the precompiled `.metallib` fixture built via `qs-aot --test-unit`.
    // Guard with `comptime` so `-Dprecompile-metal=false` builds still compile other filtered
    // GPU tests while failing closed if this test itself runs without precompiled metallibs.
    if (comptime !fc_probe_metallib.precompile_enabled or fc_probe_metallib.entries.len != 1) {
        return error.TestUnexpectedResult;
    }
    const probe_entry = fc_probe_metallib.entries[0];
    try std.testing.expect(std.mem.startsWith(u8, probe_entry.metallib, "MTLB"));

    // T3 (P08): `.metallib` function with ONLY optional constants (`fc_opt_k`), called with NO values
    // (must specialize with empty values, never abort), AND specialized with `fc_add = 100`.
    var p_t3_empty = try ctx.dev.compileKernel(.metallib, probe_entry.metallib, "fc_opt_k", .fast);
    defer p_t3_empty.deinit();
    try std.testing.expectEqual(@as(u32, 15), try RunOne.exec(&ctx, p_t3_empty, out_op, tt));

    var p_t3_val = try ctx.dev.compileKernelFc(.metallib, probe_entry.metallib, "fc_opt_k", .fast, &fc_opt100);
    defer p_t3_val.deinit();
    try std.testing.expectEqual(@as(u32, 115), try RunOne.execFc(&ctx, p_t3_val, &fc_opt100, out_op, tt));

    // `.metallib` with `.precise`, `.mlx_safe`, or `.mlx_stock` stays refused even through `compileKernelFc`.
    try std.testing.expectError(
        qs.Error.PipelineCompileFailed,
        ctx.dev.compileKernelFc(.metallib, probe_entry.metallib, "fc_opt_k", .precise, &fc_opt100),
    );
    try std.testing.expectError(
        qs.Error.PipelineCompileFailed,
        ctx.dev.compileKernelFc(.metallib, probe_entry.metallib, "fc_opt_k", .mlx_safe, &fc_opt100),
    );
    try std.testing.expectError(
        qs.Error.PipelineCompileFailed,
        ctx.dev.compileKernelFc(.metallib, probe_entry.metallib, "fc_opt_k", .mlx_stock, &fc_opt100),
    );

    // T4 (P08): `.metallib` function with a required constant (`fc_u_k`), called with NO values:
    // refused cleanly with `PipelineCompileFailed` naming `fc_mul` (never aborts).
    try std.testing.expectError(
        qs.Error.PipelineCompileFailed,
        ctx.dev.compileKernel(.metallib, probe_entry.metallib, "fc_u_k", .fast),
    );
    try std.testing.expect(std.mem.indexOf(u8, ctx.dev.vt.lastError(), "fc_mul") != null);

    // T5 (P07 + #520 MM-1):
    // 1. Registering for a mismatched `lang_ver` MUST NOT match via wildcard (runtime JIT compiles instead).
    const mismatch_msl = fc_probe_msl ++ "\n// mismatch_lang_ver_probe\n";
    const mismatch_sha = catalog.metal_units.sourceSha256(mismatch_msl);
    const mismatch_lv: u32 = if (ctx.dev.info.api_version == 0x00030002) 0x00030001 else 0x00030002;
    try std.testing.expectEqual(@as(c_int, 0), qs.backend.metal.c.C.call(.qs_library_register_precompiled, .{
        &mismatch_sha,
        mismatch_lv,
        probe_entry.math_mode,
        probe_entry.metallib.ptr,
        probe_entry.metallib.len,
    }));
    const p_mismatch = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, mismatch_msl, "fc_opt_k", .fast);
    try std.testing.expectEqual(@as(u32, 15), try RunOne.exec(&ctx, p_mismatch, out_op, tt));
    try std.testing.expectEqual(@as(c_int, 0), qs.backend.metal.c.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw,
        mismatch_msl.ptr,
        mismatch_msl.len,
        ctx.dev.info.api_version,
        @intFromEnum(qs.MathMode.fast),
    }));

    // 2. Exact `lang_ver` hits the precompiled library; requesting a missing function fails closed
    //    without mixed-path JIT fallback or cache eviction (`qs_library_is_precompiled` stays 1).
    try std.testing.expectEqual(@as(c_int, 0), qs.backend.metal.c.C.call(.qs_library_register_precompiled, .{
        &probe_entry.source_sha256,
        ctx.dev.info.api_version,
        probe_entry.math_mode,
        probe_entry.metallib.ptr,
        probe_entry.metallib.len,
    }));
    const p_pre = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_opt_k", .fast);
    try std.testing.expectEqual(@as(u32, 15), try RunOne.exec(&ctx, p_pre, out_op, tt));
    try std.testing.expectEqual(@as(c_int, 1), qs.backend.metal.c.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw,
        fc_probe_msl.ptr,
        fc_probe_msl.len,
        ctx.dev.info.api_version,
        @intFromEnum(qs.MathMode.fast),
    }));

    try std.testing.expectError(
        qs.Error.PipelineCompileFailed,
        catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_nonexistent_in_either_lib", .fast),
    );
    try std.testing.expectEqual(@as(c_int, 1), qs.backend.metal.c.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw,
        fc_probe_msl.ptr,
        fc_probe_msl.len,
        ctx.dev.info.api_version,
        @intFromEnum(qs.MathMode.fast),
    }));
    try case.finish();
}

test "gpu: #520 MM-1 T4 AOT precompiled vs runtime JIT bit-exact parity and MTLMathFloatingPointFunctionsPrecise" {
    const precompiled_metallibs = @import("precompiled_metallibs");
    if (!precompiled_metallibs.precompile_enabled) return error.SkipZigTest;

    const allocator = std.testing.allocator;
    const kg_ops = @import("quickgroup_ops");
    var ctx = qs.Context.init(allocator) catch |err| return common.handleMissingDevice(err);
    defer ctx.deinit();

    const mc = qs.backend.metal.c;
    const dev_lv = ctx.dev.info.api_version;

    // 1. T4 (design §9.12): compile a cataloged Metal 3.2 unit (`qs_fus__ops_rms_norm_bf16`) as-is
    //    (AOT precompiled hit) and with one trailing newline appended (different SHA -> runtime JIT),
    //    run `qs_fus__ops_rms_norm_bf16` on identical inputs, and verify bit-identical BF16 outputs.
    const rms_u = catalog.metal_units.getFusion("qs_fus__ops_rms_norm_bf16");
    const aot_src = rms_u.source;
    const jit_src = try std.mem.concat(allocator, u8, &.{ aot_src, "\n" });
    defer allocator.free(jit_src);

    const pso_aot = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, aot_src, "qs_fus__ops_rms_norm_bf16", .mlx_safe);
    const pso_jit = try ctx.pipelines.getOrCompile(ctx.dev, jit_src, "qs_fus__ops_rms_norm_bf16", .mlx_safe);
    try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw, aot_src.ptr, aot_src.len, dev_lv, @backingInt(qs.MathMode.mlx_safe),
    }));
    try std.testing.expectEqual(@as(c_int, 0), mc.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw, jit_src.ptr, jit_src.len, dev_lv, @backingInt(qs.MathMode.mlx_safe),
    }));

    var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x5d9a_5204 });
    defer case.deinit();
    const d = try case.dims(.{ .rows = 4, .cols = 128, .sig_n = 8, .probe_n = 2 });

    const x_op = try case.input("x", .bfloat16, &.{ d.rows, d.cols }, .{ .layout = .packed_no_contract });
    const w_op = try case.input("w", .bfloat16, &.{d.cols}, .{ .layout = .packed_no_contract });
    const out_aot_op = try case.scratch("out_aot", .bfloat16, &.{ d.rows, d.cols }, .{ .layout = .packed_no_contract });
    const out_jit_op = try case.scratch("out_jit", .bfloat16, &.{ d.rows, d.cols }, .{ .layout = .packed_no_contract });

    const RmsParams = ops_host.ops.OpsRmsNormParams;
    const params: RmsParams = .{ .m_dim = @intCast(d.rows), .h_dim = @intCast(d.cols), .eps = 1e-6, .has_weight = 1 };
    const tt = qs.op_contract.mintTestTicket();

    inline for (.{ .{ pso_aot, out_aot_op }, .{ pso_jit, out_jit_op } }) |run| {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, run[0]);
        try enc.setBufferHeld(x_op.gpu_buf.?.raw, x_op.gpu_buf.?.ownerHold().?, x_op.layout.byte_offset, 0);
        try enc.setBufferHeld(w_op.gpu_buf.?.raw, w_op.gpu_buf.?.ownerHold().?, w_op.layout.byte_offset, 1);
        try enc.setBufferHeld(run[1].gpu_buf.?.raw, run[1].gpu_buf.?.ownerHold().?, run[1].layout.byte_offset, 2);
        try enc.setBytes(&params, @sizeOf(RmsParams), 3);
        try enc.launchThreadgroups(tt, .{ @intCast(d.rows), 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try out_aot_op.expectSameAs(u16, out_jit_op);

    // 1b. T4 (.precise unit whose AIR changed under `-fmetal-math-fp32-functions=precise`):
    //     compile `kg_ops_layout` (`qs_ops_sigmoid_f32`) as-is (AOT hit) vs trailing-newline (JIT),
    //     run on inputs including `-14.0f` where fast vs precise `exp` differ by 5 ULPs, and
    //     assert bit-identical f32 outputs between AOT and JIT.
    const layout_aot_src = kg_ops.LAYOUT_MSL;
    const layout_jit_src = try std.mem.concat(allocator, u8, &.{ layout_aot_src, "\n" });
    defer allocator.free(layout_jit_src);

    const pso_lay_aot = try catalog.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, layout_aot_src, "qs_ops_sigmoid_f32", .precise);
    const pso_lay_jit = try ctx.pipelines.getOrCompile(ctx.dev, layout_jit_src, "qs_ops_sigmoid_f32", .precise);
    const pso_lay_fast = try ctx.pipelines.getOrCompile(ctx.dev, layout_jit_src, "qs_ops_sigmoid_f32", .fast);
    try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw, layout_aot_src.ptr, layout_aot_src.len, dev_lv, @backingInt(qs.MathMode.precise),
    }));
    try std.testing.expectEqual(@as(c_int, 0), mc.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw, layout_jit_src.ptr, layout_jit_src.len, dev_lv, @backingInt(qs.MathMode.precise),
    }));

    const sig_inputs = [_]f32{ -14.0, -13.72, -10.5, -1.25, 0.0, 1.25, 10.5, 14.0 };
    const sig_in_op = try case.input("sig_in", .float32, &.{d.sig_n}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &sig_inputs },
    });
    const sig_aot_op = try case.scratch("sig_aot", .float32, &.{d.sig_n}, .{ .layout = .packed_no_contract });
    const sig_jit_op = try case.scratch("sig_jit", .float32, &.{d.sig_n}, .{ .layout = .packed_no_contract });
    const sig_fast_op = try case.scratch("sig_fast", .float32, &.{d.sig_n}, .{ .layout = .packed_no_contract });

    const ElemParams = ops_host.ops.QsElemParams;
    const ep: ElemParams = .{ .count = @intCast(d.sig_n), .op = 0, .val_f = 0.0, .val_u = 0 };
    inline for (.{ .{ pso_lay_aot, sig_aot_op }, .{ pso_lay_jit, sig_jit_op }, .{ pso_lay_fast, sig_fast_op } }) |run| {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, run[0]);
        try enc.setBufferHeld(sig_in_op.gpu_buf.?.raw, sig_in_op.gpu_buf.?.ownerHold().?, sig_in_op.layout.byte_offset, 0);
        try enc.setBufferHeld(run[1].gpu_buf.?.raw, run[1].gpu_buf.?.ownerHold().?, run[1].layout.byte_offset, 1);
        try enc.setBytes(&ep, @sizeOf(ElemParams), 2);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ @intCast(d.sig_n), 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }
    try sig_aot_op.expectSameAs(f32, sig_jit_op);
    try sig_aot_op.expectSameAs(f32, sig_fast_op);
    const sig_aot_bits: u32 = @bitCast((try sig_aot_op.logical(f32))[0]);

    // 2. Hardware proof of `MTLMathFloatingPointFunctionsPrecise` under `.precise` vs
    //    `MTLMathFloatingPointFunctionsFast` under `.mlx_safe` / `.fast` (design §9.5).
    //    At x = -14.0f, `metal::precise::exp` and `metal::fast::exp` differ by multiple ULPs
    //    on Apple Silicon (exact IEEE exp vs exp2(x * log2e)). Also computes same-GPU
    //    explicit `metal::precise::exp` sigmoid so `sig_aot_bits` is pinned bit-exact
    //    to `.precise` on every GPU without a host-recorded literal.
    const fp_probe_src =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void qs_mm1_fp32_fn_probe(
        \\    device const float* inp [[buffer(0)]],
        \\    device float* out_default [[buffer(1)]],
        \\    device float* out_precise [[buffer(2)]],
        \\    device float* out_fast [[buffer(3)]],
        \\    device float* out_sig_precise [[buffer(4)]],
        \\    uint tid [[thread_position_in_grid]]) {
        \\    if (tid == 0u) {
        \\        const float x = inp[0];
        \\        const float ep = metal::precise::exp(x);
        \\        out_default[0] = exp(x);
        \\        out_precise[0] = ep;
        \\        out_fast[0] = metal::fast::exp(x);
        \\        const float tail = 1.0f / (1.0f + metal::precise::exp(metal::fabs(x)));
        \\        out_sig_precise[0] = (x < 0.0f) ? tail : (1.0f - tail);
        \\    }
        \\}
        \\
    ;
    const p_fp_prec = try ctx.pipelines.getOrCompile(ctx.dev, fp_probe_src, "qs_mm1_fp32_fn_probe", .precise);
    const p_fp_mlx = try ctx.pipelines.getOrCompile(ctx.dev, fp_probe_src, "qs_mm1_fp32_fn_probe", .mlx_safe);
    const p_fp_stock = try ctx.pipelines.getOrCompile(ctx.dev, fp_probe_src, "qs_mm1_fp32_fn_probe", .mlx_stock);

    const inp_op = try case.input("probe_inp", .float32, &.{d.probe_n}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &.{ -14.0, 0.0 } },
    });
    const def_op = try case.scratch("probe_def", .float32, &.{d.probe_n}, .{ .layout = .packed_no_contract });
    const prc_op = try case.scratch("probe_prc", .float32, &.{d.probe_n}, .{ .layout = .packed_no_contract });
    const fst_op = try case.scratch("probe_fst", .float32, &.{d.probe_n}, .{ .layout = .packed_no_contract });
    const sig_prc_op = try case.scratch("probe_sig_prc", .float32, &.{d.probe_n}, .{ .layout = .packed_no_contract });

    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, p_fp_prec);
        try enc.setBufferHeld(inp_op.gpu_buf.?.raw, inp_op.gpu_buf.?.ownerHold().?, inp_op.layout.byte_offset, 0);
        try enc.setBufferHeld(def_op.gpu_buf.?.raw, def_op.gpu_buf.?.ownerHold().?, def_op.layout.byte_offset, 1);
        try enc.setBufferHeld(prc_op.gpu_buf.?.raw, prc_op.gpu_buf.?.ownerHold().?, prc_op.layout.byte_offset, 2);
        try enc.setBufferHeld(fst_op.gpu_buf.?.raw, fst_op.gpu_buf.?.ownerHold().?, fst_op.layout.byte_offset, 3);
        try enc.setBufferHeld(sig_prc_op.gpu_buf.?.raw, sig_prc_op.gpu_buf.?.ownerHold().?, sig_prc_op.layout.byte_offset, 4);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const def_prec_bits: u32 = @bitCast((try def_op.logical(f32))[0]);
    const ref_prec_bits: u32 = @bitCast((try prc_op.logical(f32))[0]);
    const ref_fast_bits: u32 = @bitCast((try fst_op.logical(f32))[0]);
    const ref_sig_prec_bits: u32 = @bitCast((try sig_prc_op.logical(f32))[0]);
    try std.testing.expect(ref_prec_bits != ref_fast_bits);
    try std.testing.expectEqual(ref_prec_bits, def_prec_bits);
    try std.testing.expectEqual(ref_sig_prec_bits, sig_aot_bits);

    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, p_fp_mlx);
        try enc.setBufferHeld(inp_op.gpu_buf.?.raw, inp_op.gpu_buf.?.ownerHold().?, inp_op.layout.byte_offset, 0);
        try enc.setBufferHeld(def_op.gpu_buf.?.raw, def_op.gpu_buf.?.ownerHold().?, def_op.layout.byte_offset, 1);
        try enc.setBufferHeld(prc_op.gpu_buf.?.raw, prc_op.gpu_buf.?.ownerHold().?, prc_op.layout.byte_offset, 2);
        try enc.setBufferHeld(fst_op.gpu_buf.?.raw, fst_op.gpu_buf.?.ownerHold().?, fst_op.layout.byte_offset, 3);
        try enc.setBufferHeld(sig_prc_op.gpu_buf.?.raw, sig_prc_op.gpu_buf.?.ownerHold().?, sig_prc_op.layout.byte_offset, 4);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const def_mlx_bits: u32 = @bitCast((try def_op.logical(f32))[0]);
    try std.testing.expectEqual(ref_fast_bits, def_mlx_bits);
    {
        var cb = try ctx.beginCommandBuffer(false);
        defer cb.release();
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, p_fp_stock);
        try enc.setBufferHeld(inp_op.gpu_buf.?.raw, inp_op.gpu_buf.?.ownerHold().?, inp_op.layout.byte_offset, 0);
        try enc.setBufferHeld(def_op.gpu_buf.?.raw, def_op.gpu_buf.?.ownerHold().?, def_op.layout.byte_offset, 1);
        try enc.setBufferHeld(prc_op.gpu_buf.?.raw, prc_op.gpu_buf.?.ownerHold().?, prc_op.layout.byte_offset, 2);
        try enc.setBufferHeld(fst_op.gpu_buf.?.raw, fst_op.gpu_buf.?.ownerHold().?, fst_op.layout.byte_offset, 3);
        try enc.setBufferHeld(sig_prc_op.gpu_buf.?.raw, sig_prc_op.gpu_buf.?.ownerHold().?, sig_prc_op.layout.byte_offset, 4);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();
    }
    const def_stock_bits: u32 = @bitCast((try def_op.logical(f32))[0]);
    try std.testing.expectEqual(ref_prec_bits, def_stock_bits);
    try case.finish();
}

var g_shared_lib_test_buf: [131072]u8 = undefined;

test "gpu: registerPrecompiledLibrary shares one MTLLibrary handle and tracks runtime JIT compiles by name" {
    const fc_probe_metallib = @import("fc_probe_metallib");

    var ctx = qs.Context.initBackend(std.testing.allocator, .metal) catch |err| return common.handleMissingDevice(err);
    defer ctx.deinit();

    const mc = qs.backend.metal.c;
    const lv = ctx.dev.info.api_version;

    // 1. Fail-closed validation on empty metallib, lang_ver=0, and invalid MathMode(2).
    const bad_sha: [32]u8 = @splat(0x5a);
    const dummy_lib = "MTLB";
    try std.testing.expectError(qs.Error.PipelineCompileFailed, ctx.dev.registerPrecompiledLibrary(&.{}, &.{}));
    try std.testing.expectError(qs.Error.PipelineCompileFailed, ctx.dev.registerPrecompiledLibrary(
        dummy_lib,
        &.{.{ .source_sha256 = bad_sha, .lang_ver = 0, .math_mode = 0 }},
    ));
    try std.testing.expectError(qs.Error.PipelineCompileFailed, ctx.dev.registerPrecompiledLibrary(
        dummy_lib,
        &.{.{ .source_sha256 = bad_sha, .lang_ver = lv, .math_mode = 2 }},
    ));

    // 2. Register ONE metallib with TWO distinct source digests; compiling both must hit the
    //    precompiled registry with zero runtime JIT compiles and load only ONE MTLLibrary handle.
    if (comptime fc_probe_metallib.precompile_enabled and fc_probe_metallib.entries.len >= 1) {
        const probe_bytes = fc_probe_metallib.entries[0].metallib;
        try std.testing.expect(std.mem.startsWith(u8, probe_bytes, "MTLB"));
        try std.testing.expect(probe_bytes.len <= g_shared_lib_test_buf.len);
        // Copy into a distinct process-lifetime buffer so this test is independent of whether
        // earlier tests in the same process already loaded `fc_probe_metallib.entries[0].metallib`.
        @memcpy(g_shared_lib_test_buf[0..probe_bytes.len], probe_bytes);
        const owned_probe = g_shared_lib_test_buf[0..probe_bytes.len];
        const fake_src_a = "// qs-aot-shared-lib-test-unit-A\n";
        const fake_src_b = "// qs-aot-shared-lib-test-unit-B\n";
        const manifest = [_]qs.PrecompiledEntry{
            qs.PrecompiledEntry.init(catalog.metal_units.sourceSha256(fake_src_a), lv, .fast),
            qs.PrecompiledEntry.init(catalog.metal_units.sourceSha256(fake_src_b), lv, .mlx_safe),
        };
        try ctx.dev.registerPrecompiledLibrary(owned_probe, &manifest);

        const rt_mark = ctx.dev.markRuntimeCompiles();
        const loaded_before = mc.C.call(.qs_library_precompiled_loaded_count, .{});

        var fc_a: qs.FnConstants = .{};
        try fc_a.putBool(0, true);
        try fc_a.putUint32(1, 5);
        try fc_a.putUint32(2, 7);
        var p_a = try ctx.dev.compileKernelFc(.msl, fake_src_a, "fc_shared_a_k", .fast, &fc_a);
        defer p_a.deinit();
        const loaded_after_a = mc.C.call(.qs_library_precompiled_loaded_count, .{});
        try std.testing.expectEqual(loaded_before + 1, loaded_after_a);

        var fc_signed: qs.FnConstants = .{};
        try fc_signed.putInt32(3, -7);
        var p_b = try ctx.dev.compileKernelFc(.msl, fake_src_b, "fc_signed_k", .mlx_safe, &fc_signed);
        defer p_b.deinit();

        try std.testing.expectEqual(@as(u64, 0), try ctx.dev.runtimeCompileCountForNames(rt_mark, &.{ "fc_shared_a_k", "fc_signed_k" }));
        try std.testing.expectEqual(loaded_after_a, mc.C.call(.qs_library_precompiled_loaded_count, .{}));
        try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
            ctx.dev.raw,
            fake_src_a.ptr,
            fake_src_a.len,
            lv,
            @intFromEnum(qs.MathMode.fast),
        }));
        try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
            ctx.dev.raw,
            fake_src_b.ptr,
            fake_src_b.len,
            lv,
            @intFromEnum(qs.MathMode.mlx_safe),
        }));

        // B1 (#1644): re-registering identical metallib bytes from a distinct address is a strict
        // no-op (zero count growth, zero duplicate MTLLibrary load, lookup order preserved).
        const reg_before_dup = mc.C.call(.qs_library_precompiled_count, .{});
        const loaded_before_dup = mc.C.call(.qs_library_precompiled_loaded_count, .{});
        const dup_bytes = try std.testing.allocator.dupe(u8, probe_bytes);
        defer std.testing.allocator.free(dup_bytes);
        try ctx.dev.registerPrecompiledLibrary(dup_bytes, &manifest);
        try std.testing.expectEqual(reg_before_dup, mc.C.call(.qs_library_precompiled_count, .{}));
        try std.testing.expectEqual(loaded_before_dup, mc.C.call(.qs_library_precompiled_loaded_count, .{}));

        // D2b (#1644): catalog-free backstop in qs_metal.m counts a JIT compile whose
        // (source_sha256, math_mode) matches a registered entry under a different lang_ver,
        // while leaving intentional undeclared-mode compiles uncounted.
        const d2b_src =
            \\#include <metal_stdlib>
            \\using namespace metal;
            \\kernel void qs_1644_d2b_backstop_k(device uint* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            \\    if (i == 0u) out[0] = 42u;
            \\}
        ;
        const d2b_sha = catalog.metal_units.sourceSha256(d2b_src);
        const other_lv: u32 = if (lv == 0x00030002) 0x00040000 else 0x00030002;
        try ctx.dev.registerPrecompiledLibrary(probe_bytes, &.{
            qs.PrecompiledEntry.init(d2b_sha, other_lv, .precise),
        });
        const backstop_before = mc.C.call(.qs_library_precompiled_miss_count, .{});
        // Different mode (.fast vs registered .precise): not a miss.
        var p_undecl_mode = try ctx.dev.compileKernel(.msl, d2b_src, "qs_1644_d2b_backstop_k", .fast);
        defer p_undecl_mode.deinit();
        try std.testing.expectEqual(backstop_before, mc.C.call(.qs_library_precompiled_miss_count, .{}));
        // Same mode (.precise) with mismatched lang_ver (lv vs other_lv): counts as a miss.
        var p_backstop = try ctx.dev.compileKernel(.msl, d2b_src, "qs_1644_d2b_backstop_k", .precise);
        defer p_backstop.deinit();
        try std.testing.expectEqual(backstop_before + 1, mc.C.call(.qs_library_precompiled_miss_count, .{}));
    }

    // 2b. Zero-copy embedded .metallib open + cached static SHA on a large stock unit (all_reduce).
    {
        const ar_src = catalog.metal_units.get(.kg_ops_mlx_all_reduce).source;
        const rt_mark_ar = ctx.dev.markRuntimeCompiles();
        const p_ar1 = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, ar_src, "all_reduce_sumfloat16", .mlx_stock, &.none);
        const p_ar2 = try catalog.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, ar_src, "all_reduce_maxfloat16", .mlx_stock, &.none);
        try std.testing.expect(p_ar1.raw != p_ar2.raw);
        if (comptime @import("precompiled_metallibs").precompile_enabled) {
            try std.testing.expectEqual(@as(u64, 0), try ctx.dev.runtimeCompileCountForNames(rt_mark_ar, &.{ "all_reduce_sumfloat16", "all_reduce_maxfloat16" }));
        }
    }

    // 3. Unregistered MSL kernel triggers exactly one runtime compile and records its exact fn_name.
    const jit_src =
        \\#include <metal_stdlib>
        \\using namespace metal;
        \\kernel void qs_test_aot_jit_probe_kernel(device uint* out [[buffer(0)]]) { out[0] = 42u; }
    ;
    const rt_mark_jit = ctx.dev.markRuntimeCompiles();
    var p_jit = try ctx.dev.compileKernel(.msl, jit_src, "qs_test_aot_jit_probe_kernel", .fast);
    defer p_jit.deinit();
    try std.testing.expectEqual(@as(u64, 1), try ctx.dev.runtimeCompileCountForName(rt_mark_jit, "qs_test_aot_jit_probe_kernel"));

    // Re-compiling the same source hits the in-memory library cache (no second runtime compile).
    var p_jit2 = try ctx.dev.compileKernel(.msl, jit_src, "qs_test_aot_jit_probe_kernel", .fast);
    defer p_jit2.deinit();
    try std.testing.expectEqual(@as(u64, 1), try ctx.dev.runtimeCompileCountForName(rt_mark_jit, "qs_test_aot_jit_probe_kernel"));
}

test "gpu: precompiled_catalog staticUnitSha256 matches SHA-256 of u.source for every unit (#1644 D3)" {
    if (comptime !catalog.precompiled_catalog.precompile_enabled) return error.SkipZigTest;
    var checked: usize = 0;
    for (catalog.metal_units.units) |u| {
        const hint = catalog.precompiled_catalog.staticUnitSha256(u.source) orelse continue;
        const actual = catalog.metal_units.sourceSha256(u.source);
        try std.testing.expectEqualSlices(u8, &actual, hint);
        checked += 1;
    }
    try std.testing.expect(checked > 0);
}

test "gpu: report declared runtime kernels not dispatched during GPU suite" {
    const summary = catalog.metal_units.declaredDispatchSummary();
    try std.testing.expectEqual(@as(usize, 79), summary.declared_core);
    try std.testing.expectEqual(@as(usize, 13), summary.declared_mlx);
    catalog.metal_units.logUntestedDeclaredKernels();
}
