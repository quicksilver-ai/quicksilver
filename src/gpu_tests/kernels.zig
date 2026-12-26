//! Kernel bundles, precompiled metallibs, math modes and quickgroup-common/quickgroup-formats kernels.
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const quickmlx = @import("quickmlx");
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

    const metallib = qs.precompiled_catalog.precompiledMetallibBytes("qs_mlx_nax_qmm.metal") orelse {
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

    const CopyParams = qs.mlx_nax_qmm.QsMlxCopyParams;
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

test "gpu: quickgroup-common portable qs_kernel.h smoke kernel bit-exact sum/max/BF16 NaN parity on Metal" {
    const kg = @import("quickgroup_common");
    const allocator = std.testing.allocator;
    const msl = try kg.assembleSmokeMsl(allocator);
    defer allocator.free(msl);

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    var pipe = try ctx.dev.compileKernel(.msl, msl, "qs_common_smoke_bf16", .precise);
    defer pipe.deinit();
    var id_pipe = try ctx.dev.compileKernel(.msl, msl, "qs_common_smoke_identity_bf16", .precise);
    defer id_pipe.deinit();
    var sync_pipe = try ctx.dev.compileKernel(.msl, msl, "qs_common_smoke_sync_u32", .precise);
    defer sync_pipe.deinit();

    // Runtime Metal `.precise` sets `QS_REQUIRE_PRECISE=1`, rejecting `#define QS_FAST_MATH 1`.
    {
        const bad_msl = try std.fmt.allocPrint(allocator, "#define QS_FAST_MATH 1\n{s}", .{msl});
        defer allocator.free(bad_msl);
        try std.testing.expectError(
            qs.Error.PipelineCompileFailed,
            ctx.dev.compileKernel(.msl, bad_msl, "qs_common_smoke_bf16", .precise),
        );
    }

    // Exact butterfly XOR reduction CPU reference matching qs_simd32_*_precise bit-for-bit.
    const ButterflyRef = struct {
        fn reduce32Sum(lanes: *[32]f32) f32 {
            @setFloatMode(.strict);
            var cur = lanes.*;
            var mask: usize = 16;
            while (mask > 0) : (mask >>= 1) {
                var next: [32]f32 = undefined;
                for (0..32) |i| next[i] = cur[i] + cur[i ^ mask];
                cur = next;
            }
            return cur[0];
        }
        fn reduce32Max(lanes: *[32]f32) f32 {
            @setFloatMode(.strict);
            var cur = lanes.*;
            var mask: usize = 16;
            while (mask > 0) : (mask >>= 1) {
                var next: [32]f32 = undefined;
                for (0..32) |i| next[i] = @max(cur[i], cur[i ^ mask]);
                cur = next;
            }
            return cur[0];
        }
    };

    // 1. Exact BF16 subnormal & NaN-payload preservation via identity kernel (zero relaxation).
    {
        const special_x = [_]u16{
            0x7fc5, // quiet NaN with payload 5 -> exact 0x7fc5
            0x7f81, // signaling NaN with payload 1 -> exact quieted 0x7fc1
            0x8000, // -0.0
            0x0080, // smallest positive normal BF16 (2^-126)
            0x7f80, // +Inf
            0xff80, // -Inf
            0x4040, // 3.0
            0x3fc0, // 1.5
            0x0001, // smallest positive subnormal BF16 (2^-133) -> exact 0x0001 (NOT flushed)
        };
        const expected_y = [_]u16{
            0x7fc5,
            0x7fc1,
            0x8000,
            0x0080,
            0x7f80,
            0xff80,
            0x4040,
            0x3fc0,
            0x0001,
        };
        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x2210_0001 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
        const gx = try case.input("gx", .bfloat16, &.{ 1, @as(i32, special_x.len) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &special_x },
        });
        const gy = try case.output("gy", .bfloat16, &.{ 1, @as(i32, special_x.len) }, .{ .layout = .packed_no_contract });
        const gmax = try case.scratch("gmax", .float32, &.{1}, .{ .layout = .packed_no_contract });
        const gsum = try case.scratch("gsum", .float32, &.{1}, .{ .layout = .packed_no_contract });

        const tt = qs.op_contract.mintTestTicket();
        const params: kg.SmokeParams = .{ .rows = 1, .width = special_x.len, .scale = 1.0 };
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, id_pipe);
        try enc.setTensorReadOnly(gx.tensor, 0);
        try enc.setTensor(gy.tensor, 1);
        try enc.setTensor(gmax.tensor, 2);
        try enc.setTensor(gsum.tensor, 3);
        try enc.setValue(kg.SmokeParams, &params, 4);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try gy.expectEqual(u16, &expected_y);
        try case.finish();
    }

    // 1b. Scaled subnormal & boundary-normal arithmetic on Metal (`MTLMathModeSafe`):
    //     Matches the live probed GPU FP32 subnormal mode (MSL §§8.1/8.5):
    //     - `.ftz`: subnormal input 0x0001 and underflow 0x0080 * 0.5 flush to 0x0000.
    //     - `.ieee_subnormals`: exact IEEE-754 subnormals (0x0001 * 2 -> 0x0002, 0x0080 * 0.5 -> 0x0040;
    //       0x0001 * 0.5 = 2^-134 rounds to even 0x0000 in both modes).
    {
        const fp32_mode = try common.probeFp32SubnormalMode(&ctx, qs.op_contract.mintTestTicket());
        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x2210_0002 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
        const sub_x = [_]u16{
            0x0001, // smallest BF16 subnormal (2^-133)
            0x0080, // smallest positive normal BF16 (2^-126)
            0x0100, // 2^-125 (normal)
            0x3f80, // 1.0 (normal)
        };
        const gx = try case.input("gx", .bfloat16, &.{ 1, @as(i32, sub_x.len) }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = &sub_x },
        });
        const gy_x2 = try case.output("gy_x2", .bfloat16, &.{ 1, @as(i32, sub_x.len) }, .{ .layout = .packed_no_contract });
        const gy_half = try case.output("gy_half", .bfloat16, &.{ 1, @as(i32, sub_x.len) }, .{ .layout = .packed_no_contract });
        const gmax = try case.scratch("gmax", .float32, &.{1}, .{ .layout = .packed_no_contract });
        const gsum = try case.scratch("gsum", .float32, &.{1}, .{ .layout = .packed_no_contract });

        // scale = 2.0f: subnormal input 0x0001 flushes to 0x0000; normals double exactly.
        {
            const tt = qs.op_contract.mintTestTicket();
            const params: kg.SmokeParams = .{ .rows = 1, .width = sub_x.len, .scale = 2.0 };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(tt, pipe);
            try enc.setTensorReadOnly(gx.tensor, 0);
            try enc.setTensor(gy_x2.tensor, 1);
            try enc.setTensor(gmax.tensor, 2);
            try enc.setTensor(gsum.tensor, 3);
            try enc.setValue(kg.SmokeParams, &params, 4);
            try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            const exp_x2: [4]u16 = switch (fp32_mode) {
                .ftz => .{ 0x0000, 0x0100, 0x0180, 0x4000 },
                .ieee_subnormals => .{ 0x0002, 0x0100, 0x0180, 0x4000 },
            };
            try gy_x2.expectEqual(u16, &exp_x2);
        }

        // scale = 0.5f: 0x0080 * 0.5 underflows to subnormal -> flushed to 0x0000; 0x0100 * 0.5 -> exact 0x0080.
        {
            const tt = qs.op_contract.mintTestTicket();
            const params: kg.SmokeParams = .{ .rows = 1, .width = sub_x.len, .scale = 0.5 };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(tt, pipe);
            try enc.setTensorReadOnly(gx.tensor, 0);
            try enc.setTensor(gy_half.tensor, 1);
            try enc.setTensor(gmax.tensor, 2);
            try enc.setTensor(gsum.tensor, 3);
            try enc.setValue(kg.SmokeParams, &params, 4);
            try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            const exp_half: [4]u16 = switch (fp32_mode) {
                .ftz => .{ 0x0000, 0x0000, 0x0080, 0x3f00 },
                .ieee_subnormals => .{ 0x0000, 0x0040, 0x0080, 0x3f00 },
            };
            try gy_half.expectEqual(u16, &exp_half);
        }
        try case.finish();
    }

    // 2. Device & threadgroup fences, barriers, 32-lane OR, and device atomics on live Metal.
    {
        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x2210_0003 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
        var src_vals: [32]u32 = undefined;
        var expected_or: u32 = 0;
        for (&src_vals, 0..) |*slot, i| {
            const bit: u32 = @as(u32, 1) << @intCast(i % 31);
            slot.* = bit;
            expected_or |= bit;
        }
        const gsrc = try case.input("gsrc", .uint32, &.{32}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &src_vals },
        });
        const gdst = try case.output("gdst", .uint32, &.{1}, .{ .layout = .packed_no_contract });
        const gacc = try case.inout("gacc", .uint32, &.{1}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u32 = &.{0} },
        });

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, sync_pipe);
        try enc.setTensorReadOnly(gsrc.tensor, 0);
        try enc.setTensor(gdst.tensor, 1);
        try enc.setTensor(gacc.tensor, 2);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try gdst.expectEqual(u32, &.{expected_or});
        try gacc.expectEqual(u32, &.{expected_or});
        try case.finish();
    }

    // 3. Sweep widths verifying 0-ULP bit-exact 32-lane butterfly sum, max, and BF16 output.
    var rng = test_operands.Rng.init(0x2210_beef_1357_2468);
    const scale: f32 = 1.25;
    const rows: u32 = 4;
    for ([_]u32{ 1, 17, 32, 33, 129, 513 }, 0..) |width, wi| {
        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x2210_0100 + @as(u64, wi) * 16 });
        defer case.deinit();
        _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
        const rows_i: i32 = @intCast(rows);
        const width_i: i32 = @intCast(width);
        const x_vals = try allocator.alloc(u16, rows * width);
        defer allocator.free(x_vals);
        for (x_vals) |*v| v.* = qs.f32ToBf16(rng.nextUnitF32() * 3.0);

        const gx = try case.input("gx", .bfloat16, &.{ rows_i, width_i }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = x_vals },
        });
        const gy = try case.output("gy", .bfloat16, &.{ rows_i, width_i }, .{ .layout = .packed_no_contract });
        const gmax = try case.output("gmax", .float32, &.{rows_i}, .{ .layout = .packed_no_contract });
        const gsum = try case.output("gsum", .float32, &.{rows_i}, .{ .layout = .packed_no_contract });

        const tg_x: u32 = if (width <= 32) 32 else if (width <= 128) 128 else 256;
        const params: kg.SmokeParams = .{ .rows = rows, .width = width, .scale = scale };

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pipe);
        try enc.setTensorReadOnly(gx.tensor, 0);
        try enc.setTensor(gy.tensor, 1);
        try enc.setTensor(gmax.tensor, 2);
        try enc.setTensor(gsum.tensor, 3);
        try enc.setValue(kg.SmokeParams, &params, 4);
        try enc.launchThreadgroups(tt, .{ rows, 1, 1 }, .{ tg_x, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        const exp_y = try allocator.alloc(u16, rows * width);
        defer allocator.free(exp_y);
        var exp_maxs: [rows]f32 = undefined;
        var exp_sums: [rows]f32 = undefined;
        const nwarps = tg_x / 32;
        for (0..rows) |r| {
            var warp_maxs: [32]f32 = @splat(0.0);
            var warp_sums: [32]f32 = @splat(0.0);
            for (0..nwarps) |w| {
                var lane_max: [32]f32 = @splat(0.0);
                var lane_sum: [32]f32 = @splat(0.0);
                for (0..32) |l| {
                    const tid = w * 32 + l;
                    var c: usize = tid;
                    while (c < width) : (c += tg_x) {
                        const idx = r * width + c;
                        const scaled = qs.bf16ToF32(x_vals[idx]) * scale;
                        exp_y[idx] = qs.f32ToBf16(scaled);
                        lane_max[l] = @max(lane_max[l], @abs(scaled));
                        lane_sum[l] = lane_sum[l] + scaled;
                    }
                }
                warp_maxs[w] = ButterflyRef.reduce32Max(&lane_max);
                warp_sums[w] = ButterflyRef.reduce32Sum(&lane_sum);
            }
            exp_maxs[r] = ButterflyRef.reduce32Max(&warp_maxs);
            exp_sums[r] = ButterflyRef.reduce32Sum(&warp_sums);
        }
        // Exact 0-ULP bit-for-bit equality on BF16 output, max, and butterfly sum!
        try gy.expectEqual(u16, exp_y);
        try gmax.expectEqual(f32, &exp_maxs);
        try gsum.expectEqual(f32, &exp_sums);
        try case.finish();
    }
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

    const pso_safe = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_gpu_mlx_safe_probe",
        .msl_source = src,
        .math_mode = .mlx_safe,
    });
    const pso_stock = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_gpu_mlx_safe_probe",
        .msl_source = src,
        .math_mode = .mlx_stock,
    });
    const pso_prec = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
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

test "gpu: quickgroup-formats Metal bit-exact parity on served shapes against quickformats CPU reference" {
    const kg_fmt = @import("quickgroup_formats");
    const qf = @import("quickformats");
    const allocator = std.testing.allocator;

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    // Served LLM weight matrix shape: 4 rows x 2048 cols = 8192 elements (64 FP8-128 blocks,
    // 256 GGUF Q4_0/Q8_0 blocks, 32 GGUF Q4_K super-blocks).
    const rows: usize = 4;
    const cols: usize = 2048;
    const n_served: usize = rows * cols;
    const src_f32 = try allocator.alloc(f32, n_served);
    defer allocator.free(src_f32);
    for (0..n_served) |i| {
        const centered: i32 = @as(i32, @intCast((i * 37 + 11) % 257)) - 128;
        src_f32[i] = @as(f32, @floatFromInt(centered)) * 0.03125;
    }

    // 6. Q8_1 F32 activation quantize (`qs_fmt_quant_q8_1_f32`, 40-byte `{f32 d, f32 s, i8 qs[32]}`)
    //    bit-exact against `quickformats.quantizeRow(.q8_1_f32, ...)` across random + edge blocks
    //    (all-zero, constant, half-integer RNE ties, NaN/Inf sanitization, and #1120 subnormal/amax limits).
    {
        const quant_msl = try kg_fmt.assembleFormatsQuantMsl(allocator);
        defer allocator.free(quant_msl);

        const edge_blocks: usize = 11;
        const total_elems: u32 = n_served + @as(u32, edge_blocks * 32);
        const q_src = try allocator.alloc(f32, total_elems);
        defer allocator.free(q_src);
        @memcpy(q_src[0..n_served], src_f32);

        // Edge block 0: all zeros
        @memset(q_src[n_served .. n_served + 32], 0.0);
        // Edge block 1: constant negative
        @memset(q_src[n_served + 32 .. n_served + 64], -7.25);
        // Edge block 2: exact half-integer RNE ties (amax = 127.0 -> inv = 1.0 exactly)
        {
            const b2 = q_src[n_served + 64 .. n_served + 96];
            @memset(b2, 0.0);
            b2[0] = 127.0;
            b2[1] = 0.5;
            b2[2] = 1.5;
            b2[3] = 2.5;
            b2[4] = 3.5;
            b2[5] = -0.5;
            b2[6] = -1.5;
            b2[7] = -2.5;
            b2[8] = -3.5;
            b2[9] = 126.5;
            b2[10] = -126.5;
        }
        // Edge block 3: NaN / +inf / -inf mixed with finite values
        {
            const b3 = q_src[n_served + 96 .. n_served + 128];
            for (0..32) |i| b3[i] = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 16)) * 0.5;
            b3[0] = std.math.nan(f32);
            b3[1] = std.math.inf(f32);
            b3[2] = -std.math.inf(f32);
        }
        // Edge block 4: all non-finite (must yield zero block)
        @memset(q_src[n_served + 128 .. n_served + 160], std.math.nan(f32));
        // Edge block 5 (#1120 upper limit): amax = FLT_MAX (1/amax would be subnormal on Metal FTZ)
        {
            const b5 = q_src[n_served + 160 .. n_served + 192];
            @memset(b5, 0.0);
            b5[0] = std.math.floatMax(f32);
            b5[1] = -std.math.floatMax(f32);
            b5[2] = std.math.floatMax(f32) * 0.5;
            b5[3] = -1.0;
        }
        // Edge block 6 (#1120 upper 1-ULP limit): amax = 2^126 + 1 ULP (0x7E80_0001)
        {
            const b6 = q_src[n_served + 192 .. n_served + 224];
            @memset(b6, 0.0);
            const above_2p126: f32 = @bitCast(@as(u32, 0x7E80_0001));
            b6[0] = above_2p126;
            b6[1] = -above_2p126;
            b6[2] = @bitCast(@as(u32, 0x7E00_0000)); // 2^125
        }
        // Edge block 7 (#1120 exact 2^126 switchover): amax = 2^126 (0x7E80_0000)
        {
            const b7 = q_src[n_served + 224 .. n_served + 256];
            @memset(b7, 0.0);
            const at_2p126: f32 = @bitCast(@as(u32, 0x7E80_0000));
            b7[0] = at_2p126;
            b7[1] = -at_2p126;
            b7[2] = @bitCast(@as(u32, 0x7D80_0000)); // 2^124
        }
        // Edge block 8 (#1120 lower 1-ULP limit): amax = Q8_1_F32_MIN_NORMAL_AMAX - 1 ULP (0x03FE_0000 = 127 * FLT_MIN,
        // where unrounded amax * inv_127 < 2^-126 triggers before-rounding FTZ on Apple GPU).
        // Must underflow to canonical zero block { d = 0, s = 0, qs = 0 } on all targets.
        {
            const b8 = q_src[n_served + 256 .. n_served + 288];
            @memset(b8, 0.0);
            b8[0] = @bitCast(@as(u32, 0x03FE_0000));
            b8[1] = 4.0e-37;
            b8[2] = 1.0e-37;
        }
        // Edge block 9 (#1120 lower normal boundary + mixed subnormal DAZ lanes):
        // amax = Q8_1_F32_MIN_NORMAL_AMAX (0x03FE_0001) -> d = FLT_MIN (normal before rounding), subnormal lanes sanitize to 0.
        {
            const b9 = q_src[n_served + 288 .. n_served + 320];
            @memset(b9, 0.0);
            const min_norm_amax: f32 = @bitCast(@as(u32, 0x03FE_0001));
            b9[0] = min_norm_amax;
            b9[1] = -min_norm_amax;
            b9[2] = @bitCast(@as(u32, 0x007F_FFFF)); // max positive FP32 subnormal (~1.175e-38)
            b9[3] = -@as(f32, @bitCast(@as(u32, 0x007F_FFFF)));
            b9[4] = @bitCast(@as(u32, 0x0000_0001)); // min positive FP32 subnormal
        }
        // Edge block 10 (#1120 same-sign huge block): all 32 lanes = -FLT_MAX -> finite clamped s.
        @memset(q_src[n_served + 320 .. n_served + 352], -std.math.floatMax(f32));

        const out_bytes = try qf.codecs.row_codec.serializedBytes(.q8_1_f32, total_elems);
        const ref_bytes = try allocator.alloc(u8, out_bytes);
        defer allocator.free(ref_bytes);
        _ = try qf.codecs.row_codec.quantizeRow(.q8_1_f32, q_src, ref_bytes);

        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x666D_0400 });
        defer case.deinit();
        const in_op = try case.input("q_src", .float32, &.{@intCast(total_elems)}, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_f32 = q_src },
        });
        const out_op = try case.output("q_out", .uint8, &.{@intCast(out_bytes)}, .{ .layout = .packed_no_contract });

        const p: kg_fmt.Q8_1F32QuantParams = .{ .num_elems = total_elems };
        const geo = kg_fmt.launchGeometryQ8_1F32(total_elems);
        const pso = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
            .fn_name_z = "qs_fmt_quant_q8_1_f32",
            .msl_source = quant_msl,
            .math_mode = .precise,
        });
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setBufferHeld(in_op.gpu_buf.?.raw, in_op.gpu_buf.?.ownerHold().?, in_op.layout.byte_offset, 0);
        try enc.setBufferHeld(out_op.gpu_buf.?.raw, out_op.gpu_buf.?.ownerHold().?, out_op.layout.byte_offset, 1);
        try enc.setValue(kg_fmt.Q8_1F32QuantParams, &p, 2);
        try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ geo.grid_x, 1, 1 }, .{ geo.tg_x, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try out_op.expectEqual(u8, ref_bytes);

        // Explicit spot-checks on GPU output bytes at every #1120 boundary so a shared CPU+GPU
        // regression (e.g. both collapsing FLT_MAX to zero or keeping subnormal d) cannot pass.
        const got_bytes: []align(@alignOf(qf.Q8_1F32Block)) const u8 = @alignCast(
            out_op.rawBytes()[out_op.layout.byte_offset .. out_op.layout.byte_offset + out_bytes],
        );
        const got_blocks = std.mem.bytesAsSlice(qf.Q8_1F32Block, got_bytes);
        const base_blk: usize = n_served / 32;
        // Block 5: amax = FLT_MAX -> non-zero quantized lanes +-127, 64, 0.
        try std.testing.expectEqual(@as(i8, 127), got_blocks[base_blk + 5].qs[0]);
        try std.testing.expectEqual(@as(i8, -127), got_blocks[base_blk + 5].qs[1]);
        try std.testing.expectEqual(@as(i8, 64), got_blocks[base_blk + 5].qs[2]);
        try std.testing.expectEqual(@as(i8, 0), got_blocks[base_blk + 5].qs[3]);
        // Block 6: amax = 2^126 + 1 ULP -> rescaled reciprocal path yields +-127, 63 (2^125 < 0.5 * amax).
        try std.testing.expectEqual(@as(i8, 127), got_blocks[base_blk + 6].qs[0]);
        try std.testing.expectEqual(@as(i8, -127), got_blocks[base_blk + 6].qs[1]);
        try std.testing.expectEqual(@as(i8, 63), got_blocks[base_blk + 6].qs[2]);
        // Block 8: amax = Q8_1_F32_MIN_NORMAL_AMAX - 1 ULP (0x03FE_0000) -> canonical zero block { d = 0, s = 0, qs = 0 }.
        try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(got_blocks[base_blk + 8].d)));
        try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(got_blocks[base_blk + 8].s)));
        for (got_blocks[base_blk + 8].qs) |q| try std.testing.expectEqual(@as(i8, 0), q);
        // Block 9: amax = Q8_1_F32_MIN_NORMAL_AMAX (0x03FE_0001) + subnormal lanes -> d == FLT_MIN, +-127, subnormals == 0.
        try std.testing.expectEqual(@as(u32, 0x0080_0000), @as(u32, @bitCast(got_blocks[base_blk + 9].d)));
        try std.testing.expectEqual(@as(i8, 127), got_blocks[base_blk + 9].qs[0]);
        try std.testing.expectEqual(@as(i8, -127), got_blocks[base_blk + 9].qs[1]);
        try std.testing.expectEqual(@as(i8, 0), got_blocks[base_blk + 9].qs[2]);
        try std.testing.expectEqual(@as(i8, 0), got_blocks[base_blk + 9].qs[3]);
        try std.testing.expectEqual(@as(i8, 0), got_blocks[base_blk + 9].qs[4]);
        // Block 10: 32 lanes of -FLT_MAX -> finite clamped s == -FLT_MAX, all qs == -127.
        try std.testing.expectEqual(-std.math.floatMax(f32), got_blocks[base_blk + 10].s);
        for (got_blocks[base_blk + 10].qs) |q| try std.testing.expectEqual(@as(i8, -127), q);
        try case.finish();
    }
}

test "gpu: quickgroup-fusion standalone RDNA routing kernels bit-exact parity vs rdna_routing_ref" {
    const allocator = std.testing.allocator;
    const kg_fusion = @import("quickgroup_fusion");
    const ref = kg_fusion.rdna_routing_ref;
    const fbits = struct {
        fn f(bits: u32) f32 {
            return @bitCast(bits);
        }
        fn u(val: f32) u32 {
            return @bitCast(val);
        }
    };

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const pso_group = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fusion_pf_gemm_moe_group_u32",
        .msl_source = ref.standalone_msl.MOE_GROUP_DEDUP_MSL,
        .math_mode = .precise,
    });
    const pso_dedup = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fusion_moe_dedup_u32",
        .msl_source = ref.standalone_msl.MOE_GROUP_DEDUP_MSL,
        .math_mode = .precise,
    });
    const pso_toph = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fusion_head_pick_toph_f32",
        .msl_source = ref.standalone_msl.HEAD_PICK_MSL,
        .math_mode = .precise,
    });
    const pso_top4 = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fusion_head_pick_top4x64_f32",
        .msl_source = ref.standalone_msl.HEAD_PICK_MSL,
        .math_mode = .precise,
    });

    const pos_zero = fbits.f(0x0000_0000);
    const neg_zero = fbits.f(0x8000_0000);
    const pos_sub = fbits.f(0x0000_0001);
    const neg_sub = fbits.f(0x8000_0001);
    const pos_inf = fbits.f(0x7f80_0000);
    const neg_inf = fbits.f(0xff80_0000);
    const qnan_a = fbits.f(0x7fc0_0001);
    const qnan_b = fbits.f(0xffc0_0007);
    const snan = fbits.f(0x7f80_0001);

    // 1. `qs_fusion_pf_gemm_moe_group_u32` (C=1, 33, 512; K=8; E=256; bit-exact weights + M-tile lists)
    {
        const special_w = [_]f32{ neg_zero, pos_zero, pos_sub, neg_sub, qnan_a, neg_inf, pos_inf, 0.375 };
        var rng = test_operands.Rng.init(0x5153_4750_554d_4f45);

        for ([_]struct { c: u32, k: u32, e: u32 }{
            .{ .c = 1, .k = 1, .e = 1 },
            .{ .c = 33, .k = 8, .e = 32 },
            .{ .c = 512, .k = 8, .e = 256 },
        }, 0..) |tc, ti| {
            const total: usize = @as(usize, tc.c) * @as(usize, tc.k);
            const ids = try allocator.alloc(u32, total);
            defer allocator.free(ids);
            const w = try allocator.alloc(f32, total);
            defer allocator.free(w);

            for (0..tc.c) |tok| {
                var picked: [8]u32 = undefined;
                for (0..tc.k) |ki| {
                    var cand: u32 = @intCast((tok * 13 + ki * 7 + @as(usize, @intCast(rng.nextU64() % tc.e))) % tc.e);
                    while (true) {
                        var dup = false;
                        for (0..ki) |pj| {
                            if (picked[pj] == cand) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) break;
                        cand = @intCast((cand + 1) % tc.e);
                    }
                    picked[ki] = cand;
                    ids[tok * @as(usize, tc.k) + ki] = cand;
                    w[tok * @as(usize, tc.k) + ki] = special_w[(tok + ki) % special_w.len];
                }
            }

            const t16_cap: usize = (@as(usize, tc.e) + total / 16 + 1) * 4;
            const t32_cap: usize = (@as(usize, tc.e) + total / 32 + 1) * 4;
            const ref_einfo = try allocator.alloc(u32, 2 * @as(usize, tc.e));
            defer allocator.free(ref_einfo);
            const ref_st = try allocator.alloc(u32, total);
            defer allocator.free(ref_st);
            const ref_sw = try allocator.alloc(f32, total);
            defer allocator.free(ref_sw);
            const ref_ts = try allocator.alloc(u32, total);
            defer allocator.free(ref_ts);
            var ref_tc: [2]u32 = .{ 0, 0 };
            const ref_t16 = try allocator.alloc(u32, t16_cap);
            defer allocator.free(ref_t16);
            const ref_t32 = try allocator.alloc(u32, t32_cap);
            defer allocator.free(ref_t32);
            @memset(ref_t16, 0);
            @memset(ref_t32, 0);

            try ref.pfGemmMoeGroup(ids, w, ref_einfo, ref_st, ref_sw, ref_ts, &ref_tc, ref_t16, ref_t32, tc.c, tc.k, tc.e);

            var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0100 + @as(u64, ti) });
            defer case.deinit();
            if (total == 1) {
                _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
            }
            const op_ids = try case.input("ids", .uint32, &.{@intCast(total)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u32 = ids },
            });
            const op_w = try case.input("w", .float32, &.{@intCast(total)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = w },
            });
            const op_einfo = try case.output("einfo", .uint32, &.{@intCast(2 * @as(usize, tc.e))}, .{ .layout = .packed_no_contract });
            const op_st = try case.output("st", .uint32, &.{@intCast(total)}, .{ .layout = .packed_no_contract });
            const op_sw = try case.output("sw", .float32, &.{@intCast(total)}, .{ .layout = .packed_no_contract });
            const op_ts = try case.output("ts", .uint32, &.{@intCast(total)}, .{ .layout = .packed_no_contract });
            const op_tc = try case.output("tc", .uint32, &.{2}, .{ .layout = .packed_no_contract });
            const op_t16 = try case.output("t16", .uint32, &.{@intCast(t16_cap)}, .{ .layout = .packed_no_contract });
            const op_t32 = try case.output("t32", .uint32, &.{@intCast(t32_cap)}, .{ .layout = .packed_no_contract });

            const params: ref.MoeGroupParams = .{ .C = tc.c, .K = tc.k, .E = tc.e, ._pad = 0 };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_group);
            try enc.setTensorReadOnly(op_ids.tensor, 0);
            try enc.setTensorReadOnly(op_w.tensor, 1);
            try enc.setTensor(op_einfo.tensor, 2);
            try enc.setTensor(op_st.tensor, 3);
            try enc.setTensor(op_sw.tensor, 4);
            try enc.setTensor(op_ts.tensor, 5);
            try enc.setTensor(op_tc.tensor, 6);
            try enc.setTensor(op_t16.tensor, 7);
            try enc.setTensor(op_t32.tensor, 8);
            try enc.setValue(ref.MoeGroupParams, &params, 9);
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            try op_einfo.expectEqual(u32, ref_einfo);
            try op_st.expectEqual(u32, ref_st);
            try op_ts.expectEqual(u32, ref_ts);
            const got_sw = try op_sw.logical(f32);
            for (0..total) |i| try std.testing.expectEqual(fbits.u(ref_sw[i]), fbits.u(got_sw[i]));
            try op_sw.checkPads();
            op_sw.checked = true;
            try op_tc.expectEqual(u32, &ref_tc);
            const got_t16 = try op_t16.logical(u32);
            try std.testing.expectEqualSlices(u32, ref_t16[0 .. @as(usize, ref_tc[0]) * 4], got_t16[0 .. @as(usize, ref_tc[0]) * 4]);
            try op_t16.checkPads();
            op_t16.checked = true;
            const got_t32 = try op_t32.logical(u32);
            try std.testing.expectEqualSlices(u32, ref_t32[0 .. @as(usize, ref_tc[1]) * 4], got_t32[0 .. @as(usize, ref_tc[1]) * 4]);
            try op_t32.checkPads();
            op_t32.checked = true;
            try case.finish();
        }
    }

    // 2. `qs_fusion_moe_dedup_u32` (B=4/K=4 incl. 0xffffffff + B=8/K=8 full 64 pairs)
    {
        const topk = [_]u32{
            200, 5,   0xffff_ffff, 0,
            0,   200, 12,          5,
            99,  0,   5,           12,
            12,  99,  0xffff_ffff, 200,
        };
        var ref_uids: [64]u32 = undefined;
        var ref_umask: [64]u32 = undefined;
        var ref_uslots: [64]u32 = undefined;
        var ref_ucnt: u32 = 0;
        try ref.moeDedup(&topk, &ref_uids, &ref_umask, &ref_uslots, &ref_ucnt, 4, 4, 64);

        {
            var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0200 });
            defer case.deinit();
            _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
            const op_in = try case.input("topk", .uint32, &.{@intCast(topk.len)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u32 = &topk },
            });
            const op_uids = try case.output("uids", .uint32, &.{64}, .{ .layout = .packed_no_contract });
            const op_umask = try case.output("umask", .uint32, &.{64}, .{ .layout = .packed_no_contract });
            const op_uslots = try case.output("uslots", .uint32, &.{64}, .{ .layout = .packed_no_contract });
            const op_ucnt = try case.output("ucnt", .uint32, &.{1}, .{ .layout = .packed_no_contract });

            const params: ref.MoeDedupParams = .{ .B = 4, .K = 4, .out_cap = 64, ._pad = 0 };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_dedup);
            try enc.setTensorReadOnly(op_in.tensor, 0);
            try enc.setTensor(op_uids.tensor, 1);
            try enc.setTensor(op_umask.tensor, 2);
            try enc.setTensor(op_uslots.tensor, 3);
            try enc.setTensor(op_ucnt.tensor, 4);
            try enc.setValue(ref.MoeDedupParams, &params, 5);
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            try op_ucnt.expectEqual(u32, &.{ref_ucnt});
            try op_uids.expectEqual(u32, &ref_uids);
            try op_umask.expectEqual(u32, &ref_umask);
            try op_uslots.expectEqual(u32, &ref_uslots);
            try case.finish();
        }

        // B=8, K=8 full 64-pair dispatch: >32 unique IDs (exercises `j += 32` store stride) with
        // cross-token overlaps across tokens 0..7 (exercises mask bits 4..7 and slot nibbles 4..7).
        var topk8: [64]u32 = undefined;
        for (0..8) |t| {
            // Slots 0..1: shared across tokens (slot 0 shared by all 8 tokens, slot 1 shared by t and t^4).
            topk8[t * 8 + 0] = 500;
            topk8[t * 8 + 1] = @intCast(510 + (t & 3));
            // Slots 2..6: 5 unique IDs per token => 40 per-token IDs (total 45 unique IDs > 32).
            for (0..5) |s| {
                topk8[t * 8 + 2 + s] = @intCast(100 + (7 - t) * 10 + (4 - s));
            }
            // Slot 7: mix of shared ID on odd tokens and invalid padding on even tokens.
            topk8[t * 8 + 7] = if ((t & 1) == 0) 0xffff_ffff else 777;
        }
        try ref.moeDedup(&topk8, &ref_uids, &ref_umask, &ref_uslots, &ref_ucnt, 8, 8, 64);
        try std.testing.expect(ref_ucnt > 32);

        {
            var case8 = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0201 });
            defer case8.deinit();
            _ = try case8.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
            const op_in8 = try case8.input("topk8", .uint32, &.{@intCast(topk8.len)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u32 = &topk8 },
            });
            const op_uids8 = try case8.output("uids", .uint32, &.{64}, .{ .layout = .packed_no_contract });
            const op_umask8 = try case8.output("umask", .uint32, &.{64}, .{ .layout = .packed_no_contract });
            const op_uslots8 = try case8.output("uslots", .uint32, &.{64}, .{ .layout = .packed_no_contract });
            const op_ucnt8 = try case8.output("ucnt", .uint32, &.{1}, .{ .layout = .packed_no_contract });

            const params8: ref.MoeDedupParams = .{ .B = 8, .K = 8, .out_cap = 64, ._pad = 0 };
            var cb8 = try ctx.beginCommandBuffer(true);
            var enc8 = try cb8.beginCompute();
            try enc8.bindPipeline(qs.op_contract.mintTestTicket(), pso_dedup);
            try enc8.setTensorReadOnly(op_in8.tensor, 0);
            try enc8.setTensor(op_uids8.tensor, 1);
            try enc8.setTensor(op_umask8.tensor, 2);
            try enc8.setTensor(op_uslots8.tensor, 3);
            try enc8.setTensor(op_ucnt8.tensor, 4);
            try enc8.setValue(ref.MoeDedupParams, &params8, 5);
            try enc8.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });
            enc8.end();
            _ = try cb8.commitAndWait();

            try op_ucnt8.expectEqual(u32, &.{ref_ucnt});
            try op_uids8.expectEqual(u32, &ref_uids);
            try op_umask8.expectEqual(u32, &ref_umask);
            try op_uslots8.expectEqual(u32, &ref_uslots);
            try case8.finish();
        }
    }

    // 3. `qs_fusion_head_pick_toph_f32` (ties, -0/+0, NaN, +/-inf, subnormals, n_chunks=10 & 1940)
    {
        const pv = [_]f32{ qnan_a, neg_zero, pos_inf, neg_inf, neg_sub, pos_sub, pos_zero, pos_inf, neg_inf, snan };
        const pi = [_]u32{ 100, 101, 102, 103, 104, 105, 106, 107, 108, 109 };
        var ref_hc: [10]u32 = undefined;
        var ref_hr: [10]u32 = undefined;
        try ref.headPickTopH(&pv, &pi, &ref_hc, &ref_hr, 1, 10, 10);

        {
            var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0300 });
            defer case.deinit();
            const op_pv = try case.input("pv", .float32, &.{@intCast(pv.len)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = &pv },
            });
            const op_pi = try case.input("pi", .uint32, &.{@intCast(pi.len)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u32 = &pi },
            });
            const op_hc = try case.output("hc", .uint32, &.{10}, .{ .layout = .packed_no_contract });
            const op_hr = try case.output("hr", .uint32, &.{10}, .{ .layout = .packed_no_contract });

            const params: ref.HeadPickTopHParams = .{ .B = 1, .n_chunks = 10, .H = 10, ._pad = 0 };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_toph);
            try enc.setTensorReadOnly(op_pv.tensor, 0);
            try enc.setTensorReadOnly(op_pi.tensor, 1);
            try enc.setTensor(op_hc.tensor, 2);
            try enc.setTensor(op_hr.tensor, 3);
            try enc.setValue(ref.HeadPickTopHParams, &params, 4);
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 64, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            try op_hc.expectEqual(u32, &ref_hc);
            try op_hr.expectEqual(u32, &ref_hr);
            try case.finish();
        }

        // Large case: B=2, n_chunks=1940, H=32 with dense specials mix.
        const specials = [_]f32{ qnan_a, qnan_b, snan, neg_inf, -50.0, neg_sub, neg_zero, pos_zero, pos_sub, 1.5, 1.5, pos_inf };
        var rng = test_operands.Rng.init(0x5153_4750_5554_4f50);
        const pv_big = try allocator.alloc(f32, 2 * 1940);
        defer allocator.free(pv_big);
        const pi_big = try allocator.alloc(u32, 2 * 1940);
        defer allocator.free(pi_big);
        const ref_hc_big = try allocator.alloc(u32, 2 * 32);
        defer allocator.free(ref_hc_big);
        const ref_hr_big = try allocator.alloc(u32, 2 * 32);
        defer allocator.free(ref_hr_big);
        for (0..2 * 1940) |i| {
            pv_big[i] = specials[@intCast(rng.nextU64() % specials.len)];
            pi_big[i] = @intCast(i * 3 + 7);
        }
        try ref.headPickTopH(pv_big, pi_big, ref_hc_big, ref_hr_big, 2, 1940, 32);

        {
            var case2 = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0301 });
            defer case2.deinit();
            const op_pvb = try case2.input("pv_big", .float32, &.{@intCast(pv_big.len)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = pv_big },
            });
            const op_pib = try case2.input("pi_big", .uint32, &.{@intCast(pi_big.len)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u32 = pi_big },
            });
            const op_hcb = try case2.output("hc_big", .uint32, &.{2 * 32}, .{ .layout = .packed_no_contract });
            const op_hrb = try case2.output("hr_big", .uint32, &.{2 * 32}, .{ .layout = .packed_no_contract });

            const params_b: ref.HeadPickTopHParams = .{ .B = 2, .n_chunks = 1940, .H = 32, ._pad = 0 };
            var cb2 = try ctx.beginCommandBuffer(true);
            var enc2 = try cb2.beginCompute();
            try enc2.bindPipeline(qs.op_contract.mintTestTicket(), pso_toph);
            try enc2.setTensorReadOnly(op_pvb.tensor, 0);
            try enc2.setTensorReadOnly(op_pib.tensor, 1);
            try enc2.setTensor(op_hcb.tensor, 2);
            try enc2.setTensor(op_hrb.tensor, 3);
            try enc2.setValue(ref.HeadPickTopHParams, &params_b, 4);
            try enc2.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 2, 1, 1 }, .{ 64, 1, 1 });
            enc2.end();
            _ = try cb2.commitAndWait();

            try op_hcb.expectEqual(u32, ref_hc_big);
            try op_hrb.expectEqual(u32, ref_hr_big);
            try case2.finish();
        }
    }

    // 4. `qs_fusion_head_pick_top4x64_f32` (draft-only 64x4: ties, -0/+0, NaN, +/-inf, n_chunks=70 & 512)
    {
        for ([_]u32{ 70, 512 }, 0..) |nc, ni| {
            const pv = try allocator.alloc(f32, nc);
            defer allocator.free(pv);
            const pi = try allocator.alloc(u32, nc);
            defer allocator.free(pi);
            @memset(pv, -100.0);
            for (0..nc) |i| pi[i] = @intCast(1000 + i);
            pv[0] = qnan_a;
            pv[1] = snan;
            pv[64] = neg_zero;
            pv[65] = neg_sub;
            if (nc >= 512) {
                pv[128] = pos_inf;
                pv[192] = pos_sub;
                pv[256] = pos_zero;
                pv[320] = pos_inf;
                pv[384] = neg_inf;
                pv[448] = 10.0;
            }

            var ref_out: [256]u32 = undefined;
            try ref.headPickTop4x64(pv, pi, &ref_out, 1, nc);

            var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0400 + @as(u64, ni) });
            defer case.deinit();
            const op_pv = try case.input("pv", .float32, &.{@intCast(nc)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = pv },
            });
            const op_pi = try case.input("pi", .uint32, &.{@intCast(nc)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u32 = pi },
            });
            const op_out = try case.output("out", .uint32, &.{256}, .{ .layout = .packed_no_contract });

            const params: ref.HeadPickTop4x64Params = .{ .B = 1, .n_chunks = nc };
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_top4);
            try enc.setTensorReadOnly(op_pv.tensor, 0);
            try enc.setTensorReadOnly(op_pi.tensor, 1);
            try enc.setTensor(op_out.tensor, 2);
            try enc.setValue(ref.HeadPickTop4x64Params, &params, 3);
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 64, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            try op_out.expectEqual(u32, &ref_out);
            try case.finish();
        }
    }
}

test "gpu: quickgroup-llm qs_llm_argmax_partials_f32 bit-exact parity vs llm_ref (ties, -0/+0, NaN, +/-inf, subnormals, 0xffffffff)" {
    const allocator = std.testing.allocator;
    const kg_llm = @import("quickgroup_llm");
    const fbits = struct {
        fn f(bits: u32) f32 {
            return @bitCast(bits);
        }
        fn u(val: f32) u32 {
            return @bitCast(val);
        }
    };

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const pso = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_llm_argmax_partials_f32",
        .msl_source = kg_llm.ARGMAX_PARTIALS_MSL,
        .math_mode = .precise,
    });

    const pos_zero = fbits.f(0x0000_0000);
    const neg_zero = fbits.f(0x8000_0000);
    const pos_sub = fbits.f(0x0000_0001);
    const neg_sub = fbits.f(0x8000_0001);
    const pos_inf = fbits.f(0x7f80_0000);
    const neg_inf = fbits.f(0xff80_0000);
    const qnan_a = fbits.f(0x7fc0_0001);
    const qnan_b = fbits.f(0xffc0_0007);
    const snan = fbits.f(0x7f80_0001);

    const runCase = struct {
        fn call(
            c: *qs.Context,
            p_pso: qs.Pipeline,
            alloc: std.mem.Allocator,
            pval: []const f32,
            pid: []const u32,
            b: u32,
            n: u32,
        ) !void {
            const total: usize = @as(usize, b) * @as(usize, n);
            const ref_id = try alloc.alloc(u32, b);
            defer alloc.free(ref_id);
            const ref_val = try alloc.alloc(f32, b);
            defer alloc.free(ref_val);
            try qs.llm_ref.greedyArgmaxPartials(pval, pid, ref_id, ref_val, b, n);

            var case = try test_operands.Case.init(c, alloc, .{
                .seed = 0x6172_6700 ^ (@as(u64, b) << 16) ^ @as(u64, n),
            });
            defer case.deinit();
            if (b == 1 or total == 1) {
                _ = try case.dimsAllow(.{ .ONE = 1 }, .{ .one = &.{.ONE} });
            }

            const val_op = try case.input("pval", .float32, &.{@intCast(total)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_f32 = pval[0..total] },
            });
            const id_op = try case.input("pid", .uint32, &.{@intCast(total)}, .{
                .layout = .packed_no_contract,
                .set = .{ .literal_u32 = pid[0..total] },
            });
            const out_id_op = try case.output("out_id", .uint32, &.{@intCast(b)}, .{ .layout = .packed_no_contract });
            const out_val_op = try case.output("out_val", .float32, &.{@intCast(b)}, .{ .layout = .packed_no_contract });

            const params: kg_llm.ArgmaxPartialsParams = .{ .B = b, .N = n };
            var cb = try c.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), p_pso);
            try enc.setBufferHeld(val_op.gpu_buf.?.raw, val_op.gpu_buf.?.ownerHold().?, val_op.layout.byte_offset, 0);
            try enc.setBufferHeld(id_op.gpu_buf.?.raw, id_op.gpu_buf.?.ownerHold().?, id_op.layout.byte_offset, 1);
            try enc.setBufferHeld(out_id_op.gpu_buf.?.raw, out_id_op.gpu_buf.?.ownerHold().?, out_id_op.layout.byte_offset, 2);
            try enc.setBufferHeld(out_val_op.gpu_buf.?.raw, out_val_op.gpu_buf.?.ownerHold().?, out_val_op.layout.byte_offset, 3);
            try enc.setValue(kg_llm.ArgmaxPartialsParams, &params, 4);
            try enc.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ b, 1, 1 }, .{ 256, 1, 1 });
            enc.end();
            _ = try cb.commitAndWait();

            try out_id_op.expectEqual(u32, ref_id);
            try out_val_op.expectEqual(f32, ref_val);
            try case.finish();
        }
    }.call;

    // 1. Deterministic edge-case batch (B=8, N=6):
    //    row 0: exact finite ties with unsorted IDs incl. 0xffffffff -> lowest id wins
    //    row 1: -0.0 (id=2) vs +0.0 (id=5) -> id=2 wins with -0.0 bits
    //    row 2: +0.0 (id=2) vs -0.0 (id=5) -> id=2 wins with +0.0 bits
    //    row 3: duplicate id=9 (-0.0 before +0.0) -> +0.0 wins
    //    row 4: duplicate id=9 (+0.0 before -0.0) -> +0.0 wins
    //    row 5: NaN (id=0) vs -inf (id=0xffffffff) -> -inf beats NaN
    //    row 6: all-NaN with duplicate id=5 -> lowest id, lowest raw bits
    //    row 7: +inf tie vs +subnormal vs -subnormal -> lowest id +inf wins
    {
        const pval = [_]f32{
            3.5,      4.25,     4.25,    4.25,    -1.0,   4.25,
            neg_zero, pos_zero, -1.0,    neg_inf, qnan_a, neg_sub,
            pos_zero, neg_zero, -1.0,    neg_inf, qnan_a, neg_sub,
            neg_zero, pos_zero, neg_sub, neg_inf, qnan_a, -10.0,
            pos_zero, neg_zero, neg_sub, neg_inf, qnan_a, -10.0,
            qnan_a,   neg_inf,  snan,    qnan_b,  qnan_a, snan,
            qnan_b,   snan,     qnan_a,  qnan_b,  qnan_a, snan,
            pos_sub,  pos_inf,  neg_sub, pos_inf, qnan_a, std.math.floatMax(f32),
        };
        const pid = [_]u32{
            0,  0xffff_ffff, 42, 7, 1, 99,
            2,  5,           0,  1, 3, 4,
            2,  5,           0,  1, 3, 4,
            9,  9,           1,  2, 3, 4,
            9,  9,           1,  2, 3, 4,
            0,  0xffff_ffff, 1,  2, 3, 4,
            10, 5,           5,  8, 9, 6,
            0,  100,         1,  3, 2, 4,
        };
        try runCase(&ctx, pso, allocator, &pval, &pid, 8, 6);
    }

    // 2. Boundary & full-scale sizes N = 1, 2, 3, 31, 32, 33, 255, 256, 257, 515, 3157
    //    plus reversed-row order invariance on GPU.
    const sizes = [_]u32{ 1, 2, 3, 31, 32, 33, 255, 256, 257, 515, 3157 };
    const specials = [_]f32{
        qnan_a,   qnan_b,   snan,    neg_inf, -1000.0, -1.25,  neg_sub,
        neg_zero, pos_zero, pos_sub, 1.25,    1.25,    1000.0, pos_inf,
    };
    var rng = test_operands.Rng.init(0x5153_4750_5541_5247);

    for (sizes) |n| {
        const b: u32 = 3;
        const total: usize = @as(usize, b) * @as(usize, n);
        const pv = try allocator.alloc(f32, total);
        defer allocator.free(pv);
        const pi = try allocator.alloc(u32, total);
        defer allocator.free(pi);
        const pv_rev = try allocator.alloc(f32, total);
        defer allocator.free(pv_rev);
        const pi_rev = try allocator.alloc(u32, total);
        defer allocator.free(pi_rev);

        for (0..b) |bi| {
            for (0..n) |ni| {
                const idx = bi * @as(usize, n) + ni;
                if (bi == 0) {
                    pv[idx] = specials[@intCast(rng.nextU64() % specials.len)];
                    pi[idx] = if (ni % 17 == 0) 0xffff_ffff else @intCast(rng.nextU64() % 16);
                } else if (bi == 1) {
                    pv[idx] = if (ni % 2 == 0) qnan_a else qnan_b;
                    pi[idx] = @truncate(rng.nextU64());
                } else {
                    pv[idx] = if (ni % 2 == 0) neg_zero else pos_zero;
                    pi[idx] = @intCast(rng.nextU64() % 32);
                }
            }
            for (0..n) |ni| {
                pv_rev[bi * @as(usize, n) + ni] = pv[bi * @as(usize, n) + (@as(usize, n) - 1 - ni)];
                pi_rev[bi * @as(usize, n) + ni] = pi[bi * @as(usize, n) + (@as(usize, n) - 1 - ni)];
            }
        }

        try runCase(&ctx, pso, allocator, pv, pi, b, n);
        try runCase(&ctx, pso, allocator, pv_rev, pi_rev, b, n);
    }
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
    for (qs.metal_units.units) |u| {
        if (u.aot != .precompiled) continue;
        try std.testing.expect(qs.precompiled_catalog.precompiledMetallibBytes(u.name) != null);
    }

    const mc = qs.backend.metal.c;
    const misses_before = mc.C.call(.qs_library_precompiled_miss_count, .{});
    const cat_misses_before = qs.precompiled_catalog.missCount();
    const dev_lv = ctx.dev.info.api_version;
    var checks_run: usize = 0;

    // 1. quickgroup-elem + quickgroup-ops units across all declared modes (including .mlx_stock).
    const ops_checks = [_]struct { id: qs.metal_units.UnitId, src: []const u8, fn_z: [:0]const u8 }{
        .{ .id = .kg_elem_index_sort_quant, .src = kg_elem.INDEX_SORT_QUANT_MSL, .fn_z = "qs_gather_mm_bf16" },
        .{ .id = .kg_ops_copy, .src = kg_ops.COPY_MSL, .fn_z = "qs_embed_take_bf16" },
        .{ .id = .kg_ops_layout, .src = kg_ops.LAYOUT_MSL, .fn_z = "qs_elemwise_bf16" },
        .{ .id = .kg_ops_matmul_mlx, .src = kg_ops.MATMUL_MLX_MSL, .fn_z = "qs_bf16_mlx_gemv_nt_m1_bf16" },
        .{ .id = .kg_ops_sdpa, .src = kg_ops.SDPA_MSL, .fn_z = "qs_dense_sdpa_mlx_bf16" },
    };
    var expected_checks: usize = 9 + 1;
    for (ops_checks) |chk| {
        const u = qs.metal_units.get(chk.id);
        expected_checks += u.modes.len;
        for (u.modes) |mode| {
            _ = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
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

    const reg_count = mc.C.call(.qs_library_precompiled_count, .{});
    try std.testing.expectEqual(@as(c_int, @intCast(qs.precompiled_catalog.expectedRegisteredCountForApiVersion(dev_lv))), reg_count);

    // 2. Kernel-group LLM units through production bundle helpers (KGDAG core precise, transcendental mlx_safe) and argmax_partials.
    const kg_llm = @import("quickgroup_llm");
    const core_b = try qs.ext.llm.groupLlmCoreBundle(.metal, "qs_fus__llm_greedy_argmax_bf16");
    _ = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, core_b);
    try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw,
        core_b.msl_source.?.ptr,
        core_b.msl_source.?.len,
        dev_lv,
        @intFromEnum(qs.types.MathMode.precise),
    }));
    checks_run += 1;

    _ = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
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

    const tr_b = try qs.ext.llm.groupLlmTranscendentalBundle(.metal, "qs_fus__llm_fused_gate_up_bf16");
    _ = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, tr_b);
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
    _ = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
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

    _ = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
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

    _ = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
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

    _ = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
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
    _ = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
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
    _ = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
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
    const accum_modes = qs.metal_units.get(.qs_mlx_nax_splitk_accum).modes;
    expected_checks += accum_modes.len;
    for (accum_modes) |mode| {
        const accum_src = qs.mlx_nax_gemm.SPLITK_ACCUM_SOURCE;
        _ = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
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
        const nax_checks = [_]struct { id: qs.metal_units.UnitId, src: []const u8, fn_z: [:0]const u8 }{
            .{ .id = .qs_mlx_nax_qmm, .src = qs.mlx_nax_qmm.SOURCE, .fn_z = "qs_q4_g64_mlx_qmv_fast_bf16" },
            .{ .id = .qs_mlx_nax_sdpa, .src = qs.mlx_nax_sdpa.SOURCE, .fn_z = "qs_mlx_attn_split_nax_bf16_d256" },
            .{ .id = .qs_mlx_nax_gemm_thin, .src = qs.mlx_nax_gemm.THIN_SOURCE, .fn_z = "qs_mlx_gemm_thin_nax_nt_sn1_bf16" },
            .{ .id = .qs_mlx_nax_gemm_splitk, .src = qs.mlx_nax_gemm.SPLITK_SOURCE, .fn_z = "qs_mlx_gemm_splitk_nax_nt_bm128_bn128_bk512_wm4_wn4_am0_an0_bf16" },
            .{ .id = .qs_mlx_nax_gemm_splitk, .src = qs.mlx_nax_gemm.SPLITK_SOURCE, .fn_z = "qs_mlx_gemm_splitk_nax_nn_bm64_bn64_bk256_wm2_wn2_am1_an1_bf16" },
            .{ .id = .qs_mlx_nax_gemm_fused, .src = qs.mlx_nax_gemm.FUSED_SOURCE, .fn_z = "qs_mlx_gemm_fused_nax_nt_bm128_bn128_bk512_wm4_wn4_am0_an0_bf16" },
            .{ .id = .qs_mlx_nax_gemm_fused, .src = qs.mlx_nax_gemm.FUSED_SOURCE, .fn_z = "qs_mlx_gemm_fused_nax_nn_bm64_bn128_bk64_wm2_wn4_am1_an1_bf16" },
        };
        for (nax_checks) |chk| {
            const u = qs.metal_units.get(chk.id);
            expected_checks += u.modes.len;
            for (u.modes) |mode| {
                _ = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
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
    for (qs.metal_units.units) |u| {
        if (!u.is_generated or u.aot != .precompiled) continue;
        if (u.metal_std == .metal4_0 and !has_nax) continue;
        const fn_z = u.fn_name orelse return error.MissingGeneratedFnName;
        for (u.modes) |rt_mode| {
            _ = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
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
    try std.testing.expectEqual(cat_misses_before, qs.precompiled_catalog.missCount());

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
    try std.testing.expectEqual(cat_misses_before, qs.precompiled_catalog.missCount());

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
    const cat_misses_before = qs.precompiled_catalog.missCount();
    const has_nax = try checkOptionalNaxSection(ctx.dev.info, "metal_units A1 production getters NAX");

    const dev_lv = ctx.dev.info.api_version;

    inline for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |order| {
        const order_mode = qs.math_mode.fromOrder(order);
        const mm_u = qs.metal_units.getFusion("qs_fus__ops_bf16_gemm_nt");
        const mm_expected = mm_u.modes[0];
        const p_mm = try qs.ops.getGroupOpsMatmulFastPsoForTest(ctx.dev, &ctx.pipelines, "qs_fus__ops_bf16_gemm_nt", order);
        try std.testing.expectEqual(mm_expected, p_mm.math_mode);
        try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
            ctx.dev.raw,
            mm_u.source.ptr,
            mm_u.source.len,
            dev_lv,
            @intFromEnum(mm_expected),
        }));

        if (has_nax) {
            const ops_nax_u = qs.metal_units.getFusion("qs_fus__nax_bf16_gemm_nt_nax");
            const ops_nax_expected = ops_nax_u.modes[0];
            const p_nax = try qs.ops.getNaxOpPsoForTest(ctx.dev, &ctx.pipelines, "qs_fus__nax_bf16_gemm_nt_nax", order);
            try std.testing.expectEqual(ops_nax_expected, p_nax.math_mode);
            try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
                ctx.dev.raw,
                ops_nax_u.source.ptr,
                ops_nax_u.source.len,
                dev_lv,
                @intFromEnum(ops_nax_expected),
            }));

            const gemm_expected = qs.metal_units.primaryMode(.qs_mlx_nax_gemm_thin);
            const p_thin = try qs.mlx_nax_gemm.getThinPsoForTest(ctx.dev, &ctx.pipelines, "qs_mlx_gemm_thin_nax_nt_sn1_bf16", order);
            try std.testing.expectEqual(gemm_expected, p_thin.math_mode);
            try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
                ctx.dev.raw,
                qs.mlx_nax_gemm.THIN_SOURCE.ptr,
                qs.mlx_nax_gemm.THIN_SOURCE.len,
                dev_lv,
                @intFromEnum(gemm_expected),
            }));

            const qmm_expected = qs.metal_units.primaryMode(.qs_mlx_nax_qmm);
            const p_qmm = try qs.mlx_nax_qmm.getPsoForTest(ctx.dev, &ctx.pipelines, "qs_q4_g64_mlx_qmv_fast_bf16", order);
            try std.testing.expectEqual(qmm_expected, p_qmm.math_mode);
            try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
                ctx.dev.raw,
                qs.mlx_nax_qmm.SOURCE.ptr,
                qs.mlx_nax_qmm.SOURCE.len,
                dev_lv,
                @intFromEnum(qmm_expected),
            }));

            // Site 6 (`mlx_nax_qmm.naxOpsBundle`) moved to `.mlx_safe` (#520 MM-2b, M5 Ultra confirmed).
            const qmm_ops_u = qs.metal_units.getFusion("qs_fus__nax_q4_g64_mlx_qmv_nax_bf16");
            const qmm_ops_expected = qmm_ops_u.modes[0];
            const p_qmm_ops = try qs.mlx_nax_qmm.getNaxOpsPsoForTest(ctx.dev, &ctx.pipelines, "qs_fus__nax_q4_g64_mlx_qmv_nax_bf16", order);
            try std.testing.expectEqual(qmm_ops_expected, p_qmm_ops.math_mode);
            try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
                ctx.dev.raw,
                qmm_ops_u.source.ptr,
                qmm_ops_u.source.len,
                dev_lv,
                @intFromEnum(qmm_ops_expected),
            }));

            // Site 7 (`mlx_nax_sdpa`) stays order-dependent (#520 D5 exception).
            const p_sdpa = try qs.mlx_nax_sdpa.getPsoForTest(ctx.dev, &ctx.pipelines, "qs_mlx_attn_split_nax_bf16_d256", order);
            try std.testing.expectEqual(order_mode, p_sdpa.math_mode);
            try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
                ctx.dev.raw,
                qs.mlx_nax_sdpa.SOURCE.ptr,
                qs.mlx_nax_sdpa.SOURCE.len,
                dev_lv,
                @intFromEnum(order_mode),
            }));
        }
    }

    try std.testing.expectEqual(misses_before, mc.C.call(.qs_library_precompiled_miss_count, .{}));
    try std.testing.expectEqual(cat_misses_before, qs.precompiled_catalog.missCount());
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
    const pa = try qs.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_shared_a_k", .precise, &fc_a);
    const pb = try qs.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_shared_a_k", .precise, &fc_b);
    const pa_again = try qs.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_shared_a_k", .precise, &fc_a);
    try std.testing.expect(pa.raw != pb.raw);
    try std.testing.expectEqual(pa.raw, pa_again.raw);
    try std.testing.expectEqual(before_cnt + 2, ctx.pipelines.count());
    try std.testing.expectEqual(@as(u32, 22), try RunOne.execFc(&ctx, pa, &fc_a, out_op, tt));
    try std.testing.expectEqual(@as(u32, 13), try RunOne.execFc(&ctx, pb, &fc_b, out_op, tt));

    // Signed int32 function constant (`fc_signed_k`, MTLDataTypeInt bitcast check).
    var fc_signed: qs.FnConstants = .{};
    try fc_signed.putInt32(3, -7);
    const p_signed = try qs.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_signed_k", .precise, &fc_signed);
    try std.testing.expectEqual(@as(u32, 0xFFFF_FFF9), try RunOne.execFc(&ctx, p_signed, &fc_signed, out_op, tt));

    // Required constant missing on MSL -> PipelineCompileFailed naming the missing constant.
    try std.testing.expectError(
        qs.Error.PipelineCompileFailed,
        qs.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_u_k", .precise),
    );
    try std.testing.expect(std.mem.indexOf(u8, ctx.dev.vt.lastError(), "fc_mul") != null);

    // Undeclared constant index refused strictly (D5) naming the library kind.
    var fc_undecl: qs.FnConstants = .{};
    try fc_undecl.putBool(0, true);
    try fc_undecl.putUint32(1, 5);
    try std.testing.expectError(
        qs.Error.PipelineCompileFailed,
        qs.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_shared_b_k", .precise, &fc_undecl),
    );
    try std.testing.expect(std.mem.indexOf(u8, ctx.dev.vt.lastError(), "index 1") != null);

    // T1 (P04): MSL function with ONLY optional constants (`fc_opt_k`), called with NO values:
    // compiles via `newFunctionWithName:constantValues:` (never aborts), `is_function_constant_defined` is false.
    const p_t1 = try qs.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_opt_k", .precise);
    try std.testing.expectEqual(@as(u32, 15), try RunOne.exec(&ctx, p_t1, out_op, tt));

    // T2: Same `fc_opt_k` with optional value `fc_add = 100`: kernel sees 100 -> 15 + 100 = 115.
    var fc_opt100: qs.FnConstants = .{};
    try fc_opt100.putUint32(5, 100);
    const p_t2 = try qs.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_opt_k", .precise, &fc_opt100);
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
    const mismatch_sha = qs.metal_units.sourceSha256(mismatch_msl);
    const mismatch_lv: u32 = if (ctx.dev.info.api_version == 0x00030002) 0x00030001 else 0x00030002;
    try std.testing.expectEqual(@as(c_int, 0), qs.backend.metal.c.C.call(.qs_library_register_precompiled, .{
        &mismatch_sha,
        mismatch_lv,
        probe_entry.math_mode,
        probe_entry.metallib.ptr,
        probe_entry.metallib.len,
    }));
    const p_mismatch = try qs.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, mismatch_msl, "fc_opt_k", .fast);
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
    const p_pre = try qs.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_opt_k", .fast);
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
        qs.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, fc_probe_msl, "fc_nonexistent_in_either_lib", .fast),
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
    const rms_u = qs.metal_units.getFusion("qs_fus__ops_rms_norm_bf16");
    const aot_src = rms_u.source;
    const jit_src = try std.mem.concat(allocator, u8, &.{ aot_src, "\n" });
    defer allocator.free(jit_src);

    const pso_aot = try qs.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, aot_src, "qs_fus__ops_rms_norm_bf16", .mlx_safe);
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

    const RmsParams = qs.ops.OpsRmsNormParams;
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

    const pso_lay_aot = try qs.precompiled_catalog.compileUnit(&ctx.pipelines, ctx.dev, .msl, layout_aot_src, "qs_ops_sigmoid_f32", .precise);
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

    const ElemParams = qs.ops.QsElemParams;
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

test "gpu: #562 D1 custom kernel compiles .mlx_safe under both fast_lossless and mlx math orders" {
    const m = quickmlx.mlx;
    defer qs.types.setMathOrder(null);

    const s = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(s);

    const in_names = [_][*:0]const u8{"inp"};
    const out_names = [_][*:0]const u8{"out"};
    const iv = m.mlx_vector_string_new_data(&in_names, 1);
    defer _ = m.mlx_vector_string_free(iv);
    const ov = m.mlx_vector_string_new_data(&out_names, 1);
    defer _ = m.mlx_vector_string_free(ov);

    const src: [*:0]const u8 =
        \\uint tid = thread_position_in_grid.x;
        \\if (tid == 0u) {
        \\    const float x = inp[0];
        \\#ifdef __FAST_MATH__
        \\    out[0] = 1u;
        \\#else
        \\    out[0] = 0u;
        \\#endif
        \\    out[1] = as_type<uint>(exp(x));
        \\    out[2] = as_type<uint>(metal::precise::exp(x));
        \\    out[3] = as_type<uint>(metal::fast::exp(x));
        \\}
    ;

    const k = m.mlx_fast_metal_kernel_new("qs_ck_mlx_safe_probe", iv, ov, src, "", true, false);
    try std.testing.expect(k.ctx != null);
    defer _ = m.mlx_fast_metal_kernel_free(k);

    const cfg = m.mlx_fast_metal_kernel_config_new();
    try std.testing.expect(cfg.ctx != null);
    defer _ = m.mlx_fast_metal_kernel_config_free(cfg);

    const out_shape = [_]c_int{4};
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &out_shape, 1, .uint32));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, 1, 1, 1));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(cfg, 1, 1, 1));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_verbose(cfg, false));

    const ctx = try m.getContext();
    var case = try test_operands.Case.init(ctx, std.testing.allocator, .{ .seed = 0x5d9a_5621 });
    defer case.deinit();
    const d = try case.dimsAllow(.{ .N = 1 }, .{ .one = &.{.N} });
    const inp_op = try case.mlxInput("inp", .float32, &.{d.N}, .{
        .layout = .packed_no_contract,
        .set = .{ .literal_f32 = &.{-14.0} },
    });

    const inputs = m.mlx_vector_array_new_value(inp_op.mlx_arr.?);
    defer _ = m.mlx_vector_array_free(inputs);

    inline for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |order| {
        qs.types.setMathOrder(order);
        var outputs = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(outputs);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outputs, k, inputs, cfg, s));
        var out_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(out_arr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&out_arr, outputs, 0));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(out_arr));
        const p = m.mlx_array_data_uint32(out_arr).?;
        // 1. Safe math (MTLMathModeSafe): __FAST_MATH__ must NOT be defined (refuses .fast).
        try std.testing.expectEqual(@as(u32, 0), p[0]);
        // 2. Fast fp32 functions (MTLMathFloatingPointFunctionsFast): unqualified exp(-14.0f)
        //    must match metal::fast::exp(-14.0f) and differ from metal::precise::exp(-14.0f)
        //    (refuses .precise, matching Stock MLX fast::metal_kernel JIT).
        try std.testing.expect(p[2] != p[3]);
        try std.testing.expectEqual(p[3], p[1]);
    }

    // An empty grid runs no thread, as in MLX: the output holds the init value.
    try std.testing.expect(m.mlx_fast_metal_kernel_config_set_grid(cfg, -1, 1, 1) != 0);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, 0, 1, 1));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_init_value(cfg, 7));
    var idle = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(idle);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&idle, k, inputs, cfg, s));
    var idle_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(idle_out);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&idle_out, idle, 0));
    try std.testing.expectEqualSlices(u32, &.{ 7, 7, 7, 7 }, m.mlx_array_data_uint32(idle_out).?[0..4]);
    try case.finish();
}

test "gpu: a custom kernel's init_value fills every output dtype, with and without threads (#1484)" {
    const m = quickmlx.mlx;
    const s = m.gpuStream();
    const in_names = m.mlx_vector_string_new_data(&[_]?[*:0]const u8{"inp"}, 1);
    defer _ = m.mlx_vector_string_free(in_names);
    const out_names = m.mlx_vector_string_new_data(&[_]?[*:0]const u8{"out"}, 1);
    defer _ = m.mlx_vector_string_free(out_names);
    const k = m.mlx_fast_metal_kernel_new("qs_ck_init_value", in_names, out_names, "out[thread_position_in_grid.x + 1] = T(inp[0]);", "", true, false);
    defer _ = m.mlx_fast_metal_kernel_free(k);
    var one = m.mlx_array_new();
    defer _ = m.mlx_array_free(one);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&one, &[_]c_int{1}, 1, .float32, s));
    const inputs = m.mlx_vector_array_new_value(one);
    defer _ = m.mlx_vector_array_free(inputs);

    // `seven` is the bits of the cast init value (7 by default), `one` the bits of 1. Stock casts on the host: a value out
    // of uint8's range keeps the low byte of its int32.
    const Case = struct { dt: m.mlx_dtype, size: usize, init: f32 = 7, seven: u64, one: u64 };
    const cases = [_]Case{
        .{ .dt = .bool_, .size = 1, .seven = 1, .one = 1 },
        .{ .dt = .uint8, .size = 1, .seven = 7, .one = 1 },
        .{ .dt = .int8, .size = 1, .seven = 7, .one = 1 },
        .{ .dt = .uint16, .size = 2, .seven = 7, .one = 1 },
        .{ .dt = .int16, .size = 2, .seven = 7, .one = 1 },
        .{ .dt = .uint32, .size = 4, .seven = 7, .one = 1 },
        .{ .dt = .int32, .size = 4, .seven = 7, .one = 1 },
        .{ .dt = .uint64, .size = 8, .seven = 7, .one = 1 },
        .{ .dt = .int64, .size = 8, .seven = 7, .one = 1 },
        .{ .dt = .float16, .size = 2, .seven = 0x4700, .one = 0x3c00 },
        .{ .dt = .bfloat16, .size = 2, .seven = 0x40e0, .one = 0x3f80 },
        .{ .dt = .float32, .size = 4, .seven = 0x40e0_0000, .one = 0x3f80_0000 },
        .{ .dt = .float16, .size = 2, .init = std.math.nan(f32), .seven = 0x7e00, .one = 0x3c00 },
        // Stock's host bfloat16 has one NaN; float32 keeps the bits.
        .{ .dt = .bfloat16, .size = 2, .init = @bitCast(@as(u32, 0xffc0_0000)), .seven = 0x7fc0, .one = 0x3f80 },
        .{ .dt = .bfloat16, .size = 2, .init = @bitCast(@as(u32, 0x7fa0_1234)), .seven = 0x7fc0, .one = 0x3f80 },
        .{ .dt = .float32, .size = 4, .init = @bitCast(@as(u32, 0x7fa0_1234)), .seven = 0x7fa0_1234, .one = 0x3f80_0000 },
        .{ .dt = .bool_, .size = 1, .init = 0.4, .seven = 1, .one = 1 },
        .{ .dt = .uint8, .size = 1, .init = 300.5, .seven = 44, .one = 1 },
    };
    const len = 35;
    for (cases) |c| for ([_]c_int{ 1, 0 }) |grid| {
        const cfg = m.mlx_fast_metal_kernel_config_new();
        defer _ = m.mlx_fast_metal_kernel_config_free(cfg);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{len}, 1, c.dt));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", c.dt));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_grid(cfg, grid, 1, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_thread_group(cfg, 1, 1, 1));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_config_set_init_value(cfg, c.init));
        var outputs = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(outputs);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_metal_kernel_apply(&outputs, k, inputs, cfg, s));
        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&out, outputs, 0));
        const bytes = m.mlx_array_data_uint8(out).?[0 .. len * c.size];
        for (0..len) |i| {
            var got: u64 = 0;
            for (bytes[i * c.size ..][0..c.size], 0..) |b, j| got |= @as(u64, b) << @intCast(8 * j);
            try std.testing.expectEqual(if (i == 1 and grid == 1) c.one else c.seven, got);
        }
    };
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
            qs.PrecompiledEntry.init(qs.metal_units.sourceSha256(fake_src_a), lv, .fast),
            qs.PrecompiledEntry.init(qs.metal_units.sourceSha256(fake_src_b), lv, .mlx_safe),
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
        const d2b_sha = qs.metal_units.sourceSha256(d2b_src);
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
        const ar_src = qs.metal_units.get(.kg_ops_mlx_all_reduce).source;
        const rt_mark_ar = ctx.dev.markRuntimeCompiles();
        const p_ar1 = try qs.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, ar_src, "all_reduce_sumfloat16", .mlx_stock, &.none);
        const p_ar2 = try qs.precompiled_catalog.compileUnitFc(&ctx.pipelines, ctx.dev, .msl, ar_src, "all_reduce_maxfloat16", .mlx_stock, &.none);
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

test "gpu: #1477 prewarm schedule compiles every eligible unit and hot PSO cleanly with zero runtime JIT" {
    const pw = quickmlx.mlx.prewarm;
    const precompiled = @import("precompiled_metallibs");

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    const supports_nax = ctx.dev.info.supportsNax();
    const rt_mark = ctx.dev.markRuntimeCompiles();
    var compiled_names: [pw.SCHEDULE.len][]const u8 = undefined;
    var compiled_count: usize = 0;

    for (pw.SCHEDULE) |item| {
        if (!pw.itemEligibleForDevice(item, supports_nax)) continue;
        // Under `-Dprecompile-metal=false`, compiling all 24 full-size stock MLX MSL units from
        // source takes minutes of Clang JIT; exercise a fast representative subset (fc=1 RoPE,
        // 0-fc RMSNorm, fc=8 SDPA vector, mlx_safe compiled_act) while `-Dprecompile-metal=true`
        // verifies the entire build-generated schedule with zero runtime JIT.
        if (comptime !precompiled.precompile_enabled) {
            const is_fast_subset = item.unit_id == .kg_ops_rope_mlx or
                item.unit_id == .kg_ops_rms_norm_mlx or
                item.unit_id == .kg_ops_mlx_scaled_dot_product_attention or
                item.unit_id == .kg_ops_softmax_mlx;
            if (!is_fast_subset) continue;
        }
        const resolved = pw.resolveItemForDevice(item, ctx.dev.info);
        const pso = try qs.precompiled_catalog.compileUnitFcBackground(&ctx.pipelines,
            ctx.dev,
            .msl,
            resolved.source,
            resolved.fn_name,
            resolved.math_mode,
            &resolved.fc,
        );
        try std.testing.expect(pso.maxTotalThreadsPerThreadgroup() > 0);
        compiled_names[compiled_count] = resolved.fn_name;
        compiled_count += 1;
    }

    const min_expected: usize = if (comptime precompiled.precompile_enabled) 10 else 4;
    try std.testing.expect(compiled_count >= min_expected);
    if (comptime precompiled.precompile_enabled) {
        // Every build-generated prewarm unit MUST hit an AOT precompiled .metallib (zero JIT).
        try std.testing.expectEqual(@as(u64, 0), try ctx.dev.runtimeCompileCountForNames(rt_mark, compiled_names[0..compiled_count]));
    }
}

test "gpu: #1477 concurrent foreground mlx ops + background prewarm + immediate shutdown race test" {
    const pw = quickmlx.mlx.prewarm;
    const m = quickmlx.mlx;

    // Ensure clean start and cleanup across cycles.
    m.shutdown();
    defer m.shutdown();

    for (0..3) |_| {
        const s = m.mlx_default_gpu_stream_new();
        defer _ = m.mlx_stream_free(s);

        var a: m.mlx_array = .{};
        defer _ = m.mlx_array_free(a);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&a, 1.0, 5.0, 1.0, .float32, s));

        // First GPU op initializes Runtime (and launches background prewarm when AOT is enabled).
        var b: m.mlx_array = .{};
        defer _ = m.mlx_array_free(b);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&b, a, a, s));

        var c: m.mlx_array = .{};
        defer _ = m.mlx_array_free(c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_sum(&c, b, false, s));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(c));

        var sum_val: f32 = 0.0;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_float32(&sum_val, c));
        try std.testing.expectApproxEqAbs(@as(f32, 20.0), sum_val, 1e-5);

        // Immediate shutdown while background prewarm may still be running must complete cleanly.
        m.shutdown();
    }

    waitPrewarmWorkersQuiesced();
    try std.testing.expectEqual(@as(u32, 0), pw.activeWorkerCount());
}

/// Bounded wait for any previously stopped detached `QOS_CLASS_UTILITY` prewarm thread to run its
/// final `g_active_workers.fetchSub(1, .release)`. `m.shutdown()` already drains every active
/// `RuntimeLease` under `TEARING_DOWN` (`drainReadersLocked()`) before destroying `Runtime`/`Context`/
/// `Device`, so any worker still counted here has already released its lease and cannot touch the
/// torn-down runtime (it is strictly between `lease.release()` or `sleepBriefMs(1)` and thread exit).
fn waitPrewarmWorkersQuiesced() void {
    const pw = quickmlx.mlx.prewarm;
    var spins: usize = 0;
    while (pw.activeWorkerCount() > 0 and spins < 500) : (spins += 1) {
        var ts: std.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
        _ = std.c.nanosleep(&ts, null);
    }
}

test "gpu: #1477 runtime lease and CPU-only ops never start background prewarm; warmed bf16 ops hit cache with 0 new compiles" {
    const pw = quickmlx.mlx.prewarm;
    const m = quickmlx.mlx;

    m.shutdown();
    waitPrewarmWorkersQuiesced();
    defer {
        m.shutdown();
        waitPrewarmWorkersQuiesced();
    }
    try std.testing.expectEqual(@as(u32, 0), pw.activeWorkerCount());
    const gen_before = pw.generation();

    // 1. Acquiring the runtime lease + running true CPU-only ops (host array creation + CPU-stream
    //    float64 add, which executes `runBinaryOpHostF64` with zero GPU command buffers) must leave
    //    activeWorkerCount() == 0 and generation() unchanged (proves library-only tools, safetensors
    //    loaders, and CPU-stream callers never trigger prewarm).
    const ctx = try m.getContext();
    try std.testing.expectEqual(@as(u32, 0), pw.activeWorkerCount());
    try std.testing.expectEqual(gen_before, pw.generation());
    const cs = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cs);
    const host_f64 = [_]f64{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0 };
    const ca = test_operands.mlxValuesF64(&host_f64, &.{8});
    defer _ = m.mlx_array_free(ca);
    var cb: m.mlx_array = .{};
    defer _ = m.mlx_array_free(cb);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_add(&cb, ca, ca, cs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(cb));
    const cb_ptr = m.mlx_array_data_float64(cb) orelse return error.TestUnexpectedResult;
    try std.testing.expectApproxEqAbs(@as(f64, 16.0), cb_ptr[7], 1e-12);
    try std.testing.expectEqual(@as(u32, 0), pw.activeWorkerCount());
    try std.testing.expectEqual(gen_before, pw.generation());

    // 2. Warm the hot rms_norm, rope, SDPA (causal steel + 2-pass vector), and batched affine
    //    quantized PSOs through the exact prewarm schedule entries (with device-tier resolution),
    //    then execute each op on the GPU and assert 0 new PipelineCache entries were compiled.
    const supports_nax = ctx.dev.info.supportsNax();
    for (pw.SCHEDULE) |raw_item| {
        if (!pw.itemEligibleForDevice(raw_item, supports_nax)) continue;
        const warm_target = raw_item.unit_id == .kg_ops_rms_norm_mlx or
            raw_item.unit_id == .kg_ops_rope_mlx or
            raw_item.unit_id == .kg_ops_mlx_steel_attention_nax or
            raw_item.unit_id == .kg_ops_mlx_steel_attention or
            raw_item.unit_id == .kg_ops_mlx_scaled_dot_product_attention or
            raw_item.unit_id == .kg_ops_mlx_all_quantized_nax or
            raw_item.unit_id == .kg_ops_mlx_all_quantized;
        if (!warm_target) continue;
        const item = pw.resolveItemForDevice(raw_item, ctx.dev.info);
        _ = try qs.precompiled_catalog.compileUnitFcBackground(&ctx.pipelines,
            ctx.dev,
            .msl,
            item.source,
            item.fn_name,
            item.math_mode,
            &item.fc,
        );
    }
    // Pre-seed pass-2 (`sdpa_vector_2pass_2_bfloat16_t_128`, not in prewarm SCHEDULE) before
    // snapshotting `pipelines.count()` so pass-1 cache hit is verified strictly at 0 new compiles.
    const sdpa_vec_unit = qs.metal_units.get(.kg_ops_mlx_scaled_dot_product_attention);
    _ = try qs.precompiled_catalog.compileUnitFcBackground(&ctx.pipelines,
        ctx.dev,
        .msl,
        sdpa_vec_unit.source,
        "sdpa_vector_2pass_2_bfloat16_t_128",
        qs.metal_units.primaryMode(.kg_ops_mlx_scaled_dot_product_attention),
        &.none,
    );

    const gs = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(gs);

    // Prepare inputs BEFORE snapshotting `pipelines.count()` so setup/quantize compiles are excluded.
    var x_f32: m.mlx_array = .{};
    defer _ = m.mlx_array_free(x_f32);
    var x_bf16: m.mlx_array = .{};
    defer _ = m.mlx_array_free(x_bf16);
    var x_4d: m.mlx_array = .{};
    defer _ = m.mlx_array_free(x_4d);
    var w_f32: m.mlx_array = .{};
    defer _ = m.mlx_array_free(w_f32);
    var w_bf16: m.mlx_array = .{};
    defer _ = m.mlx_array_free(w_bf16);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_arange(&x_f32, 0.0, 128.0, 1.0, .float32, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&x_bf16, x_f32, .bfloat16, gs));
    const shape_4d = [_]c_int{ 1, 1, 1, 128 };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&x_4d, x_bf16, &shape_4d, shape_4d.len, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&w_f32, &[_]c_int{128}, 1, .float32, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_astype(&w_bf16, w_f32, .bfloat16, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(x_4d));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(w_bf16));

    // Causal no-mask steel attention inputs: float16 [1, 4, 64, 128] (hits prewarm on both NAX & non-NAX).
    var q_steel: m.mlx_array = .{};
    defer _ = m.mlx_array_free(q_steel);
    var k_steel: m.mlx_array = .{};
    defer _ = m.mlx_array_free(k_steel);
    var v_steel: m.mlx_array = .{};
    defer _ = m.mlx_array_free(v_steel);
    const steel_shape = [_]c_int{ 1, 4, 64, 128 };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&q_steel, &steel_shape, steel_shape.len, .float16, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&k_steel, &steel_shape, steel_shape.len, .float16, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&v_steel, &steel_shape, steel_shape.len, .float16, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(q_steel));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(k_steel));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(v_steel));

    // 2-pass decode SDPA inputs: bfloat16 q [1, 4, 1, 128], k/v [1, 1, 4096, 128] (gqa=4, kL=4096
    // activates 2-pass on every Apple Silicon tier including base/Pro/Paravirtual).
    var q_2p: m.mlx_array = .{};
    defer _ = m.mlx_array_free(q_2p);
    var k_2p: m.mlx_array = .{};
    defer _ = m.mlx_array_free(k_2p);
    var v_2p: m.mlx_array = .{};
    defer _ = m.mlx_array_free(v_2p);
    const q2p_shape = [_]c_int{ 1, 4, 1, 128 };
    const kv2p_shape = [_]c_int{ 1, 1, 4096, 128 };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&q_2p, &q2p_shape, q2p_shape.len, .bfloat16, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&k_2p, &kv2p_shape, kv2p_shape.len, .bfloat16, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&v_2p, &kv2p_shape, kv2p_shape.len, .bfloat16, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(q_2p));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(k_2p));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(v_2p));

    // Batched affine quantized inputs: w_raw [2, 64, 512] bf16 -> 4-bit gs=64; x_qmm [2, 64, 512], x_qmv [2, 1, 512].
    var qw_src: m.mlx_array = .{};
    defer _ = m.mlx_array_free(qw_src);
    var q_vec = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(q_vec);
    var qw_packed: m.mlx_array = .{};
    defer _ = m.mlx_array_free(qw_packed);
    var qw_scales: m.mlx_array = .{};
    defer _ = m.mlx_array_free(qw_scales);
    var qw_biases: m.mlx_array = .{};
    defer _ = m.mlx_array_free(qw_biases);
    var x_qmm: m.mlx_array = .{};
    defer _ = m.mlx_array_free(x_qmm);
    var x_qmv: m.mlx_array = .{};
    defer _ = m.mlx_array_free(x_qmv);
    const qw_shape = [_]c_int{ 2, 64, 512 };
    const x_qmm_shape = [_]c_int{ 2, 64, 512 };
    const x_qmv_shape = [_]c_int{ 2, 1, 512 };
    const opt_gs: m.mlx_optional_int = .{ .value = 64, .has_value = true };
    const opt_bits: m.mlx_optional_int = .{ .value = 4, .has_value = true };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&qw_src, &qw_shape, qw_shape.len, .bfloat16, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantize(&q_vec, qw_src, opt_gs, opt_bits, "affine", .{}, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&qw_packed, q_vec, 0));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&qw_scales, q_vec, 1));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&qw_biases, q_vec, 2));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&x_qmm, &x_qmm_shape, x_qmm_shape.len, .bfloat16, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_ones(&x_qmv, &x_qmv_shape, x_qmv_shape.len, .bfloat16, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(qw_packed));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(qw_scales));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(qw_biases));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(x_qmm));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(x_qmv));

    // Stop any background worker triggered by the setup GPU eval so `pipelines.count()` measures
    // strictly the foreground ops below.
    pw.stop();
    waitPrewarmWorkersQuiesced();
    const count_before = ctx.pipelines.count();

    var y_norm: m.mlx_array = .{};
    defer _ = m.mlx_array_free(y_norm);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rms_norm(&y_norm, x_4d, w_bf16, 1e-6, gs));

    var y_rope: m.mlx_array = .{};
    defer _ = m.mlx_array_free(y_rope);
    const no_freqs: m.mlx_array = .{};
    const rope_base: m.mlx_optional_float = .{ .value = 10000.0, .has_value = true };
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_rope(&y_rope, y_norm, 128, false, rope_base, 1.0, 0, no_freqs, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_rope));
    try std.testing.expectEqual(count_before, ctx.pipelines.count());

    // Causal no-mask steel_attention (NAX or non-NAX) MUST hit pre-warmed PSO with 0 new compiles.
    var y_steel: m.mlx_array = .{};
    defer _ = m.mlx_array_free(y_steel);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&y_steel, q_steel, k_steel, v_steel, 0.08838835, "causal", .{}, .{}, true, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_steel));
    try std.testing.expectEqual(count_before, ctx.pipelines.count());

    // 2-pass decode SDPA MUST hit device-tier-resolved pass-1 PSO with 0 new compiles.
    var y_2p: m.mlx_array = .{};
    defer _ = m.mlx_array_free(y_2p);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_fast_scaled_dot_product_attention(&y_2p, q_2p, k_2p, v_2p, 0.08838835, "", .{}, .{}, true, gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_2p));
    try std.testing.expectEqual(count_before, ctx.pipelines.count());

    // Batched affine QMV (`_batch_1`) MUST hit pre-warmed PSO with 0 new compiles.
    var y_qmv: m.mlx_array = .{};
    defer _ = m.mlx_array_free(y_qmv);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&y_qmv, x_qmv, qw_packed, qw_scales, qw_biases, true, opt_gs, opt_bits, "affine", gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_qmv));
    try std.testing.expectEqual(count_before, ctx.pipelines.count());

    // Batched affine NAX QMM (`_batch_1`, `wm_4_wn_1`) MUST hit pre-warmed PSO with 0 new compiles on NAX.
    if (supports_nax) {
        var y_qmm: m.mlx_array = .{};
        defer _ = m.mlx_array_free(y_qmm);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_quantized_matmul(&y_qmm, x_qmm, qw_packed, qw_scales, qw_biases, true, opt_gs, opt_bits, "affine", gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_eval(y_qmm));
        try std.testing.expectEqual(count_before, ctx.pipelines.count());
    }
}

test "gpu: rdna_decode_ops (gdn_norm_gate_q8, ple_conv_add, hc_comb_norm_q8) parity" {
    const allocator = std.testing.allocator;
    const ref = @import("quickgroup_fusion").rdna_decode_ops_ref;

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const pso_gdn = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fusion_gdn_norm_gate_q8_f32",
        .msl_source = ref.standalone_msl.RDNA_DECODE_OPS_MSL,
        .math_mode = .precise,
    });
    const pso_ple = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fusion_ple_conv_add_f32",
        .msl_source = ref.standalone_msl.RDNA_DECODE_OPS_MSL,
        .math_mode = .precise,
    });
    const pso_hc = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{
        .fn_name_z = "qs_fusion_hc_comb_norm_q8_f32",
        .msl_source = ref.standalone_msl.RDNA_DECODE_OPS_MSL,
        .math_mode = .precise,
    });

    var rng = test_operands.Rng.init(0x5153_4750_5552_444e);

    // 1. `qs_fusion_gdn_norm_gate_q8_f32`
    {
        const B: u32 = 2;
        const H: u32 = 4;
        const out_stride: u32 = 1024;
        const out_off: u32 = 128;
        const z_stride: u32 = 768;
        const q8_stride: u32 = H * 4 * 40;

        const out_in = try allocator.alloc(f32, B * out_stride);
        defer allocator.free(out_in);
        const z_in = try allocator.alloc(f32, B * z_stride);
        defer allocator.free(z_in);
        var ssm_norm: [128]f32 = undefined;
        const ref_q8 = try allocator.alloc(u8, B * q8_stride);
        defer allocator.free(ref_q8);
        for (out_in) |*v| v.* = rng.nextUnitF32() * 1.5;
        for (z_in) |*v| v.* = rng.nextUnitF32() * 2.0;
        for (&ssm_norm) |*v| v.* = 0.5 + @abs(rng.nextUnitF32());

        const params: ref.GdnNormGateQ8Params = .{
            .B = B,
            .v_heads = H,
            .out_row_stride_elems = out_stride,
            .out_offset_elems = out_off,
            .z_row_stride_elems = z_stride,
            .out_q8_row_stride_bytes = q8_stride,
            .eps = 1e-6,
            ._pad = 0,
        };
        try ref.gdnNormGateQ8Ref(out_in, &ssm_norm, z_in, ref_q8, params);

        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0201 });
        defer case.deinit();
        const op_out = try case.input("out_in", .float32, &.{@intCast(out_in.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = out_in } });
        const op_norm = try case.input("ssm_norm", .float32, &.{@intCast(ssm_norm.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &ssm_norm } });
        const op_z = try case.input("z_in", .float32, &.{@intCast(z_in.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = z_in } });
        const op_q8 = try case.output("out_q8", .uint8, &.{@intCast(ref_q8.len)}, .{ .layout = .packed_no_contract });

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_gdn);
        try enc.setTensorReadOnly(op_out.tensor, 0);
        try enc.setTensorReadOnly(op_norm.tensor, 1);
        try enc.setTensorReadOnly(op_z.tensor, 2);
        try enc.setTensor(op_q8.tensor, 3);
        try enc.setValue(ref.GdnNormGateQ8Params, &params, 4);
        try enc.launchThreadgroups(tt, .{ B * H, 1, 1 }, .{ 32, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try op_q8.expectEqual(u8, ref_q8);
        try case.finish();
    }

    // 2. `qs_fusion_ple_conv_add_f32` (B=8 checkpoints)
    {
        const B: u32 = 8;
        const ch: u32 = 512;
        const hidden_ref = try allocator.alloc(f32, B * ch);
        defer allocator.free(hidden_ref);
        const hidden_init = try allocator.alloc(f32, B * ch);
        defer allocator.free(hidden_init);
        const gated = try allocator.alloc(f32, B * ch);
        defer allocator.free(gated);
        const normed = try allocator.alloc(f32, B * ch);
        defer allocator.free(normed);
        const hist_in = try allocator.alloc(f32, 9 * ch);
        defer allocator.free(hist_in);
        const w_f16 = try allocator.alloc(u16, 4 * ch);
        defer allocator.free(w_f16);
        const hist_ref = try allocator.alloc(f32, B * 9 * ch);
        defer allocator.free(hist_ref);

        for (hidden_init) |*v| v.* = rng.nextUnitF32();
        @memcpy(hidden_ref, hidden_init);
        for (gated) |*v| v.* = rng.nextUnitF32();
        for (normed) |*v| v.* = rng.nextUnitF32();
        for (hist_in) |*v| v.* = rng.nextUnitF32();
        for (w_f16) |*w| {
            const fh: f16 = @floatCast(rng.nextUnitF32() * 0.75);
            w.* = @bitCast(fh);
        }

        const params: ref.PleConvAddParams = .{ .B = B, .channels = ch, .write_checkpoints = 1, ._pad = 0 };
        try ref.pleConvAddRef(hidden_ref, gated, normed, hist_in, w_f16, hist_ref, params);

        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0202 });
        defer case.deinit();
        const op_hid = try case.inout("hidden", .float32, &.{@intCast(hidden_init.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = hidden_init } });
        const op_gate = try case.input("gated", .float32, &.{@intCast(gated.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = gated } });
        const op_norm = try case.input("normed", .float32, &.{@intCast(normed.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = normed } });
        const op_hin = try case.input("hist_in", .float32, &.{@intCast(hist_in.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = hist_in } });
        const op_w = try case.input("w_f16", .uint16, &.{@intCast(w_f16.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = w_f16 } });
        const op_hout = try case.output("hist_out", .float32, &.{@intCast(hist_ref.len)}, .{ .layout = .packed_no_contract });

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_ple);
        try enc.setTensor(op_hid.tensor, 0);
        try enc.setTensorReadOnly(op_gate.tensor, 1);
        try enc.setTensorReadOnly(op_norm.tensor, 2);
        try enc.setTensorReadOnly(op_hin.tensor, 3);
        try enc.setTensorReadOnly(op_w.tensor, 4);
        try enc.setTensor(op_hout.tensor, 5);
        try enc.setValue(ref.PleConvAddParams, &params, 6);
        try enc.launchThreadgroups(tt, .{ (ch + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try op_hid.expectEqual(f32, hidden_ref);
        try op_hout.expectEqual(f32, hist_ref);
        try case.finish();
    }

    // 3. `qs_fusion_hc_comb_norm_q8_f32` (with shared expert)
    {
        const B: u32 = 2;
        const D: u32 = 2048;
        const res_ref = try allocator.alloc(f32, B * 4 * D);
        defer allocator.free(res_ref);
        const res_init = try allocator.alloc(f32, B * 4 * D);
        defer allocator.free(res_init);
        const blk_out = try allocator.alloc(f32, B * D);
        defer allocator.free(blk_out);
        const inj = try allocator.alloc(f32, B * 512);
        defer allocator.free(inj);
        const sh_out = try allocator.alloc(f32, B * D);
        defer allocator.free(sh_out);
        const sh_gate = try allocator.alloc(f32, B * 4);
        defer allocator.free(sh_gate);
        const nw = try allocator.alloc(f32, 4 * D);
        defer allocator.free(nw);
        const xn_ref = try allocator.alloc(f32, B * 4 * D);
        defer allocator.free(xn_ref);
        const q8_ref = try allocator.alloc(u8, B * 4 * 64 * 40);
        defer allocator.free(q8_ref);

        for (res_init) |*v| v.* = rng.nextUnitF32();
        @memcpy(res_ref, res_init);
        for (blk_out) |*v| v.* = rng.nextUnitF32() * 0.75;
        for (inj) |*v| v.* = rng.nextUnitF32() * 1.5;
        for (sh_out) |*v| v.* = rng.nextUnitF32() * 0.75;
        for (sh_gate) |*v| v.* = rng.nextUnitF32();
        for (nw) |*v| v.* = 0.5 + @abs(rng.nextUnitF32());

        const params: ref.HcCombNormQ8Params = .{
            .B = B,
            .dim = D,
            .inject_stride_elems = 512,
            .shexp_gate_stride_elems = 4,
            .has_shexp = 1,
            .eps = 1e-6,
            ._pad0 = 0,
            ._pad1 = 0,
        };
        try ref.hcCombNormQ8Ref(res_ref, blk_out, inj, sh_out, sh_gate, nw, xn_ref, q8_ref, params);

        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0203 });
        defer case.deinit();
        const op_res = try case.inout("res_hc", .float32, &.{@intCast(res_init.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = res_init } });
        const op_blk = try case.input("blk_out", .float32, &.{@intCast(blk_out.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = blk_out } });
        const op_inj = try case.input("inject", .float32, &.{@intCast(inj.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = inj } });
        const op_sho = try case.input("shexp_out", .float32, &.{@intCast(sh_out.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = sh_out } });
        const op_shg = try case.input("shexp_gate", .float32, &.{@intCast(sh_gate.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = sh_gate } });
        const op_nw = try case.input("next_norm_w", .float32, &.{@intCast(nw.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = nw } });
        const op_xn = try case.output("out_xn", .float32, &.{@intCast(xn_ref.len)}, .{ .layout = .packed_no_contract });
        const op_q8 = try case.output("out_q8", .uint8, &.{@intCast(q8_ref.len)}, .{ .layout = .packed_no_contract });

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_hc);
        try enc.setTensor(op_res.tensor, 0);
        try enc.setTensorReadOnly(op_blk.tensor, 1);
        try enc.setTensorReadOnly(op_inj.tensor, 2);
        try enc.setTensorReadOnly(op_sho.tensor, 3);
        try enc.setTensorReadOnly(op_shg.tensor, 4);
        try enc.setTensorReadOnly(op_nw.tensor, 5);
        try enc.setTensor(op_xn.tensor, 6);
        try enc.setTensor(op_q8.tensor, 7);
        try enc.setValue(ref.HcCombNormQ8Params, &params, 8);
        try enc.launchThreadgroups(tt, .{ B * 4, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try op_res.expectEqual(f32, res_ref);
        try op_xn.expectEqual(f32, xn_ref);
        try op_q8.expectEqual(u8, q8_ref);
        try case.finish();
    }
}

test "gpu: rdna_qwen4_aux (all 16 portable Qwen4 Form A ops) parity" {
    const allocator = std.testing.allocator;
    const ref = @import("quickgroup_fusion").rdna_qwen4_aux_ref;
    const msl = ref.standalone_msl.RDNA_QWEN4_AUX_MSL;

    var ctx = try qs.Context.init(allocator);
    defer ctx.deinit();

    const pso_init_hc = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_init_hc_f32", .msl_source = msl, .math_mode = .precise });
    const pso_hc_norm = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_hc_norm_q8_f32", .msl_source = msl, .math_mode = .precise });
    const pso_hc_premix = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_hc_pre_mix_q8_f32", .msl_source = msl, .math_mode = .precise });
    const pso_scale_silu = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_scale_silu_q8_f32", .msl_source = msl, .math_mode = .precise });
    const pso_conv4 = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_conv4_silu_f32", .msl_source = msl, .math_mode = .precise });
    const pso_ple_gate = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_ple_gate_f32", .msl_source = msl, .math_mode = .precise });
    const pso_qk_rope = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_qsa_qk_rope_f32", .msl_source = msl, .math_mode = .precise });
    const pso_iprep = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_qsa_iprep_f32", .msl_source = msl, .math_mode = .precise });
    const pso_pool = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_qsa_pool_f16", .msl_source = msl, .math_mode = .precise });
    const pso_router = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_moe_router_f32", .msl_source = msl, .math_mode = .precise });
    const pso_swiglu = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_swiglu_q8_f32", .msl_source = msl, .math_mode = .precise });
    const pso_rowdot = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_rowdot_f32", .msl_source = msl, .math_mode = .precise });
    const pso_gemv_bf16 = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_gemv_bf16_f32", .msl_source = msl, .math_mode = .precise });
    const pso_gemv_f32 = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_gemv_f32_f32", .msl_source = msl, .math_mode = .precise });
    const pso_rmsnorm = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_rmsnorm_q8_f32", .msl_source = msl, .math_mode = .precise });
    const pso_df_rope = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_df_qk_norm_rope_f32", .msl_source = msl, .math_mode = .precise });
    const pso_copy_strided = try qs.precompiled_catalog.compileUnitBundle(&ctx.pipelines, ctx.dev, .{ .fn_name_z = "qs_fusion_copy_strided_f32", .msl_source = msl, .math_mode = .precise });

    var rng = test_operands.Rng.init(0x5153_4750_5541_5558);

    // 1-4. init_hc -> hc_norm_q8 (dim=512 > 256, both write_q8=1 & 0) -> hc_pre_mix_q8 (wg > 0) -> scale_silu_q8 (n_elems=96 < 256)
    {
        const B: u32 = 2;
        const D: u32 = 512;
        const emb = try allocator.alloc(f32, B * D);
        defer allocator.free(emb);
        const w_hc = try allocator.alloc(f32, 4 * D);
        defer allocator.free(w_hc);
        const gate = try allocator.alloc(f32, B * 4 * D);
        defer allocator.free(gate);
        for (emb) |*v| v.* = rng.nextUnitF32();
        for (w_hc) |*v| v.* = 0.5 + @abs(rng.nextUnitF32());
        for (gate) |*v| v.* = rng.nextUnitF32() * 1.5;

        const p1: ref.InitHcParams = .{ .B = B, .dim = D };
        const p2: ref.HcNormQ8Params = .{ .B = B, .dim = D, .write_q8 = 1, .eps = 1e-6 };
        const p2_noq8: ref.HcNormQ8Params = .{ .B = B, .dim = D, .write_q8 = 0, .eps = 1e-6 };
        const p3: ref.HcPreMixQ8Params = .{ .B = B, .dim = D };
        const p4: ref.ScaleSiluQ8Params = .{ .B = B, .in_stride_elems = D, .n_elems = 96 };

        const exp_hc = try allocator.alloc(f32, B * 4 * D);
        defer allocator.free(exp_hc);
        const exp_xn = try allocator.alloc(f32, B * 4 * D);
        defer allocator.free(exp_xn);
        const exp_xn_noq8 = try allocator.alloc(f32, B * 4 * D);
        defer allocator.free(exp_xn_noq8);
        const exp_xn_q8 = try allocator.alloc(u8, B * 4 * (D / 32) * 40);
        defer allocator.free(exp_xn_q8);
        const exp_cur = try allocator.alloc(f32, B * D);
        defer allocator.free(exp_cur);
        const exp_cur_q8 = try allocator.alloc(u8, B * (D / 32) * 40);
        defer allocator.free(exp_cur_q8);
        const exp_lo_q8 = try allocator.alloc(u8, B * (96 / 32) * 40);
        defer allocator.free(exp_lo_q8);

        try ref.initHcRef(exp_hc, emb, p1);
        try ref.hcNormQ8Ref(exp_xn, exp_hc, w_hc, exp_xn_q8, p2);
        try ref.hcNormQ8Ref(exp_xn_noq8, exp_hc, w_hc, null, p2_noq8);
        try ref.hcPreMixQ8Ref(exp_cur, exp_xn, gate, exp_cur_q8, p3);
        try ref.scaleSiluQ8Ref(exp_lo_q8, exp_cur, p4);

        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0301 });
        defer case.deinit();
        const op_emb = try case.input("emb", .float32, &.{@intCast(emb.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = emb } });
        const op_w = try case.input("w_hc", .float32, &.{@intCast(w_hc.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = w_hc } });
        const op_gate = try case.input("gate", .float32, &.{@intCast(gate.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = gate } });
        const op_hc = try case.output("hc", .float32, &.{@intCast(exp_hc.len)}, .{ .layout = .packed_no_contract });
        const op_xn = try case.output("xn", .float32, &.{@intCast(exp_xn.len)}, .{ .layout = .packed_no_contract });
        const op_xn_noq8 = try case.output("xn_noq8", .float32, &.{@intCast(exp_xn_noq8.len)}, .{ .layout = .packed_no_contract });
        const op_xn_q8 = try case.output("xn_q8", .uint8, &.{@intCast(exp_xn_q8.len)}, .{ .layout = .packed_no_contract });
        const op_cur = try case.output("cur", .float32, &.{@intCast(exp_cur.len)}, .{ .layout = .packed_no_contract });
        const op_cur_q8 = try case.output("cur_q8", .uint8, &.{@intCast(exp_cur_q8.len)}, .{ .layout = .packed_no_contract });
        const op_lo_q8 = try case.output("lo_q8", .uint8, &.{@intCast(exp_lo_q8.len)}, .{ .layout = .packed_no_contract });

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try enc.bindPipeline(tt, pso_init_hc);
        try enc.setTensor(op_hc.tensor, 0);
        try enc.setTensorReadOnly(op_emb.tensor, 1);
        try enc.setValue(ref.InitHcParams, &p1, 2);
        try enc.launchThreadgroups(tt, .{ (B * D + 255) / 256, 1, 1 }, .{ 256, 1, 1 });
        enc.memoryBarrierBuffers();

        try enc.bindPipeline(tt, pso_hc_norm);
        try enc.setTensor(op_xn.tensor, 0);
        try enc.setTensorReadOnly(op_hc.tensor, 1);
        try enc.setTensorReadOnly(op_w.tensor, 2);
        try enc.setTensor(op_xn_q8.tensor, 3);
        try enc.setValue(ref.HcNormQ8Params, &p2, 4);
        try enc.launchThreadgroups(tt, .{ B * 4, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_hc_norm);
        try enc.setTensor(op_xn_noq8.tensor, 0);
        try enc.setTensorReadOnly(op_hc.tensor, 1);
        try enc.setTensorReadOnly(op_w.tensor, 2);
        try enc.setTensor(op_xn_q8.tensor, 3);
        try enc.setValue(ref.HcNormQ8Params, &p2_noq8, 4);
        try enc.launchThreadgroups(tt, .{ B * 4, 1, 1 }, .{ 256, 1, 1 });
        enc.memoryBarrierBuffers();

        try enc.bindPipeline(tt, pso_hc_premix);
        try enc.setTensor(op_cur.tensor, 0);
        try enc.setTensorReadOnly(op_xn.tensor, 1);
        try enc.setTensorReadOnly(op_gate.tensor, 2);
        try enc.setTensor(op_cur_q8.tensor, 3);
        try enc.setValue(ref.HcPreMixQ8Params, &p3, 4);
        try enc.launchThreadgroups(tt, .{ B * (D / 256), 1, 1 }, .{ 256, 1, 1 });
        enc.memoryBarrierBuffers();

        try enc.bindPipeline(tt, pso_scale_silu);
        try enc.setTensor(op_lo_q8.tensor, 0);
        try enc.setTensorReadOnly(op_cur.tensor, 1);
        try enc.setValue(ref.ScaleSiluQ8Params, &p4, 2);
        try enc.launchThreadgroups(tt, .{ B, 1, 1 }, .{ 256, 1, 1 });
        enc.end();
        _ = try cb.commitAndWait();

        try op_hc.expectEqual(f32, exp_hc);
        try op_xn.expectEqual(f32, exp_xn);
        try op_xn_noq8.expectEqual(f32, exp_xn_noq8);
        try op_xn_q8.expectEqual(u8, exp_xn_q8);
        try op_cur.expectEqual(f32, exp_cur);
        try op_cur_q8.expectEqual(u8, exp_cur_q8);
        try op_lo_q8.expectEqual(u8, exp_lo_q8);
        try case.finish();
    }

    // 5-15. Exact bit-for-bit parity covering ALL previously untested branches (A1-A5, not-blocking #4)
    {
        const C: u32 = 320; // > 256 -> multi-TG conv4
        const IN_STRIDE: u32 = 384; // > C -> strided QKVZ input (A2)
        const qin = try allocator.alloc(f32, 4 * IN_STRIDE);
        defer allocator.free(qin);
        const st_in = try allocator.alloc(f32, 3 * C);
        defer allocator.free(st_in);
        const cw = try allocator.alloc(f32, 4 * C);
        defer allocator.free(cw);
        for (qin) |*v| v.* = rng.nextUnitF32();
        for (st_in) |*v| v.* = rng.nextUnitF32();
        for (cw) |*v| v.* = rng.nextUnitF32() * 0.75;

        const pg_k = try allocator.alloc(f32, 4 * 512);
        defer allocator.free(pg_k);
        const pg_q = try allocator.alloc(f32, 4 * 512);
        defer allocator.free(pg_q);
        const pg_v = try allocator.alloc(f32, 512);
        defer allocator.free(pg_v);
        for (pg_k) |*v| v.* = rng.nextUnitF32();
        for (pg_q) |*v| v.* = rng.nextUnitF32();
        for (pg_v) |*v| v.* = rng.nextUnitF32();

        const qf = try allocator.alloc(f32, 2 * 8192);
        defer allocator.free(qf);
        const ki = try allocator.alloc(f32, 2 * 512);
        defer allocator.free(ki);
        const vi = try allocator.alloc(f32, 2 * 512);
        defer allocator.free(vi);
        var norm256: [256]f32 = @splat(1.0);
        for (&norm256, 0..) |*v, i| v.* = 0.75 + @as(f32, @floatFromInt(i & 7)) * 0.05;
        for (qf) |*v| v.* = rng.nextUnitF32();
        for (ki) |*v| v.* = rng.nextUnitF32();
        for (vi) |*v| v.* = rng.nextUnitF32();

        // B=12 tokens (3 pooled blocks), pool runs first_block=1, n_blocks=2
        const iqk = try allocator.alloc(f32, 12 * 640);
        defer allocator.free(iqk);
        for (iqk) |*v| v.* = rng.nextUnitF32();

        var rlog: [2 * 256]f32 = undefined;
        for (&rlog) |*v| v.* = rng.nextUnitF32() * 3.0;

        // SwiGLU: 300 elems (% 256 != 0 -> exercises A5 non-divergent Q8 barrier path!)
        const sw_g = try allocator.alloc(f32, 300);
        defer allocator.free(sw_g);
        const sw_u = try allocator.alloc(f32, 300);
        defer allocator.free(sw_u);
        for (sw_g) |*v| v.* = rng.nextUnitF32();
        for (sw_u) |*v| v.* = rng.nextUnitF32();

        // RowDot: B=2, K=512 (> 256), out_stride=4 (> 1)
        const rdx = try allocator.alloc(f32, 2 * 512);
        defer allocator.free(rdx);
        const rdw = try allocator.alloc(f32, 512);
        defer allocator.free(rdw);
        for (rdx) |*v| v.* = rng.nextUnitF32();
        for (rdw) |*v| v.* = rng.nextUnitF32();

        var gw: [16 * 64]u16 = undefined;
        var gx: [2 * 64]f32 = undefined;
        for (&gw) |*w| {
            const bits: u32 = @bitCast(rng.nextUnitF32());
            w.* = @intCast(bits >> 16);
        }
        for (&gx) |*v| v.* = rng.nextUnitF32();

        // RMSNorm: B=2, dim=512, both write_q8=1 and write_q8=0
        const rn_x = try allocator.alloc(f32, 2 * 512);
        defer allocator.free(rn_x);
        const rn_w = try allocator.alloc(f32, 512);
        defer allocator.free(rn_w);
        for (rn_x) |*v| v.* = rng.nextUnitF32();
        for (rn_w) |*v| v.* = 0.5 + @abs(rng.nextUnitF32());

        // DFlash-2: BOTH mode=0 (in-place Q/K, A3!) and mode=1 (KV ring inject)
        const df0_q = try allocator.alloc(f32, 16 * 128);
        defer allocator.free(df0_q);
        const df0_k = try allocator.alloc(f32, 2 * 128);
        defer allocator.free(df0_k);
        const df1_q = try allocator.alloc(f32, 16 * 128);
        defer allocator.free(df1_q);
        const df1_k = try allocator.alloc(f32, 2 * 128);
        defer allocator.free(df1_k);
        const df1_v = try allocator.alloc(f32, 2 * 128);
        defer allocator.free(df1_v);
        for (df0_q) |*v| v.* = rng.nextUnitF32();
        for (df0_k) |*v| v.* = rng.nextUnitF32();
        for (df1_q) |*v| v.* = rng.nextUnitF32();
        for (df1_k) |*v| v.* = rng.nextUnitF32();
        for (df1_v) |*v| v.* = rng.nextUnitF32();

        const pc1: ref.Conv4SiluParams = .{ .B = 4, .channels = C, .write_checkpoints = 1, .in_row_stride = IN_STRIDE, .out_row_stride = C };
        const pc0: ref.Conv4SiluParams = .{ .B = 4, .channels = C, .write_checkpoints = 0, .in_row_stride = IN_STRIDE, .out_row_stride = C };
        const ppg: ref.PleGateParams = .{ .B = 1, .dim = 512 };
        const pqr: ref.QsaQkRopeParams = .{ .B = 2, .pos0 = 1, .rope_theta = 1e7, .eps = 1e-6 };
        const pip: ref.QsaIprepParams = .{ .B = 12, .pos0 = 0, .rope_theta = 1e7, .eps = 1e-6 };
        const ppl: ref.QsaPoolF16Params = .{ .first_block = 1, .n_blocks = 2 };
        const prt: ref.MoeRouterParams = .{ .B = 2 };
        const psw0: ref.SwigluQ8Params = .{ .n_elems = 300, .write_q8 = 0 };
        const psw1: ref.SwigluQ8Params = .{ .n_elems = 300, .write_q8 = 1 };
        const prd: ref.RowDotParams = .{ .B = 2, .K = 512, .out_stride_elems = 4 };
        const pgv: ref.GemvBf16Params = .{ .B = 2, .M = 16, .K = 64, .y_stride_elems = 16, .x_stride_elems = 64 };
        const prn1: ref.RmsNormQ8Params = .{ .B = 2, .dim = 512, .write_q8 = 1, .eps = 1e-6 };
        const prn0: ref.RmsNormQ8Params = .{ .B = 2, .dim = 512, .write_q8 = 0, .eps = 1e-6 };
        const pdf0: ref.DfQkNormRopeParams = .{ .B = 1, .pos0 = 7, .mode = 0, .rope_theta = 1e7, .eps = 1e-6 };
        const pdf1: ref.DfQkNormRopeParams = .{ .B = 1, .pos0 = 3, .mode = 1, .rope_theta = 1e7, .eps = 1e-6 };

        var case = try test_operands.Case.init(&ctx, allocator, .{ .seed = 0x7264_0302 });
        defer case.deinit();
        const op_qin = try case.input("qin", .float32, &.{@intCast(qin.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = qin } });
        const op_qout1 = try case.output("qout1", .float32, &.{@intCast(4 * C)}, .{ .layout = .packed_no_contract });
        const op_qout0 = try case.output("qout0", .float32, &.{@intCast(4 * C)}, .{ .layout = .packed_no_contract });
        const op_stin = try case.input("stin", .float32, &.{@intCast(st_in.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = st_in } });
        const op_cw = try case.input("cw", .float32, &.{@intCast(cw.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = cw } });
        const op_stout1 = try case.output("stout1", .float32, &.{@intCast(4 * 3 * C)}, .{ .layout = .packed_no_contract });
        const op_stout0 = try case.output("stout0", .float32, &.{@intCast(3 * C)}, .{ .layout = .packed_no_contract });

        const op_pgo = try case.output("pgo", .float32, &.{4 * 512}, .{ .layout = .packed_no_contract });
        const op_pgk = try case.input("pgk", .float32, &.{@intCast(pg_k.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = pg_k } });
        const op_pgq = try case.input("pgq", .float32, &.{@intCast(pg_q.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = pg_q } });
        const op_pgv = try case.input("pgv", .float32, &.{@intCast(pg_v.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = pg_v } });

        const op_qo = try case.output("qo", .float32, &.{2 * 4096}, .{ .layout = .packed_no_contract });
        const op_go = try case.output("go", .float32, &.{2 * 4096}, .{ .layout = .packed_no_contract });
        const op_qf = try case.input("qf", .float32, &.{@intCast(qf.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = qf } });
        const op_ki = try case.input("ki", .float32, &.{@intCast(ki.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = ki } });
        const op_vi = try case.input("vi", .float32, &.{@intCast(vi.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = vi } });
        const zeros_kv = try allocator.alloc(f32, 4 * 512);
        defer allocator.free(zeros_kv);
        @memset(zeros_kv, 0.0);
        const op_kc = try case.inout("kc", .float32, &.{4 * 512}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = zeros_kv } });
        const op_vc = try case.inout("vc", .float32, &.{4 * 512}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = zeros_kv } });
        const op_n256 = try case.input("n256", .float32, &.{256}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &norm256 } });

        const op_iqk = try case.input("iqk", .float32, &.{@intCast(iqk.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = iqk } });
        const op_iqo = try case.output("iqo", .float32, &.{12 * 512}, .{ .layout = .packed_no_contract });
        const op_ikc = try case.output("ikc", .float32, &.{12 * 128}, .{ .layout = .packed_no_contract });
        var zeros_ip16: [3 * 128]u16 = @splat(0);
        const op_ip16 = try case.inout("ip16", .uint16, &.{3 * 128}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &zeros_ip16 } });

        const op_rids = try case.output("rids", .uint32, &.{2 * 8}, .{ .layout = .packed_no_contract });
        const op_rw = try case.output("rw", .float32, &.{2 * 8}, .{ .layout = .packed_no_contract });
        const op_rlog = try case.input("rlog", .float32, &.{2 * 256}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &rlog } });

        const op_swg = try case.input("swg", .float32, &.{300}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = sw_g } });
        const op_swu = try case.input("swu", .float32, &.{300}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = sw_u } });
        const op_swf = try case.output("swf", .float32, &.{300}, .{ .layout = .packed_no_contract });
        const op_swq = try case.output("swq", .uint8, &.{10 * 40}, .{ .layout = .packed_no_contract });

        var zeros_rd: [8]f32 = @splat(0.0);
        const op_rdx = try case.input("rdx", .float32, &.{2 * 512}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = rdx } });
        const op_rdw = try case.input("rdw", .float32, &.{512}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = rdw } });
        const op_rdo = try case.inout("rdo", .float32, &.{8}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &zeros_rd } });

        const op_gw = try case.input("gw", .uint16, &.{@intCast(gw.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &gw } });
        const op_gx = try case.input("gx", .float32, &.{@intCast(gx.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gx } });
        const op_gy = try case.output("gy", .float32, &.{2 * 16}, .{ .layout = .packed_no_contract });

        var gwf: [16 * 64]f32 = undefined;
        var gxf: [11 * 72]f32 = undefined;
        var gyf_init: [11 * 20]f32 = @splat(-7.25);
        for (&gwf) |*v| v.* = rng.nextUnitF32();
        for (&gxf) |*v| v.* = rng.nextUnitF32();
        const pgvf: ref.GemvBf16Params = .{ .B = 11, .M = 16, .K = 64, .x_stride_elems = 72, .y_stride_elems = 20 };
        const op_gwf = try case.input("gwf", .float32, &.{@intCast(gwf.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gwf } });
        const op_gxf = try case.input("gxf", .float32, &.{@intCast(gxf.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gxf } });
        const op_gyf = try case.inout("gyf", .float32, &.{11 * 20}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gyf_init } });

        // B == 1 fast path + tail coverage (K = 295 = 2*128 main loop + 39 non-multiple-of-32 tail)
        var gw_b1: [16 * 295]u16 = undefined;
        var gwf_b1: [16 * 295]f32 = undefined;
        var gx_b1: [295]f32 = undefined;
        for (&gw_b1) |*v| v.* = @as(u16, @truncate(@as(u32, @bitCast(rng.nextUnitF32())) >> 16));
        for (&gwf_b1) |*v| v.* = rng.nextUnitF32();
        for (&gx_b1) |*v| v.* = rng.nextUnitF32();
        const pgv_b1: ref.GemvBf16Params = .{ .B = 1, .M = 16, .K = 295, .x_stride_elems = 295, .y_stride_elems = 16 };
        const op_gw_b1 = try case.input("gw_b1", .uint16, &.{@intCast(gw_b1.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_u16 = &gw_b1 } });
        const op_gwf_b1 = try case.input("gwf_b1", .float32, &.{@intCast(gwf_b1.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gwf_b1 } });
        const op_gx_b1 = try case.input("gx_b1", .float32, &.{@intCast(gx_b1.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &gx_b1 } });
        const op_gy_b1 = try case.output("gy_b1", .float32, &.{16}, .{ .layout = .packed_no_contract });
        const op_gyf_b1 = try case.output("gyf_b1", .float32, &.{16}, .{ .layout = .packed_no_contract });

        const op_rnx = try case.input("rnx", .float32, &.{2 * 512}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = rn_x } });
        const op_rnw = try case.input("rnw", .float32, &.{512}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = rn_w } });
        const op_rno1 = try case.output("rno1", .float32, &.{2 * 512}, .{ .layout = .packed_no_contract });
        const op_rno0 = try case.output("rno0", .float32, &.{2 * 512}, .{ .layout = .packed_no_contract });
        const op_rnq = try case.output("rnq", .uint8, &.{2 * 16 * 40}, .{ .layout = .packed_no_contract });

        const zeros_ring = try allocator.alloc(f32, 2048 * 2 * 128);
        defer allocator.free(zeros_ring);
        @memset(zeros_ring, 0.0);
        const op_df0q = try case.inout("df0q", .float32, &.{@intCast(df0_q.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = df0_q } });
        const op_df0k = try case.inout("df0k", .float32, &.{@intCast(df0_k.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = df0_k } });
        const op_df1q = try case.input("df1q", .float32, &.{@intCast(df1_q.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = df1_q } });
        const op_df1k = try case.input("df1k", .float32, &.{@intCast(df1_k.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = df1_k } });
        const op_df1v = try case.input("df1v", .float32, &.{@intCast(df1_v.len)}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = df1_v } });
        const op_dfkr = try case.inout("dfkr", .float32, &.{2048 * 2 * 128}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = zeros_ring } });
        const op_dfvr = try case.inout("dfvr", .float32, &.{2048 * 2 * 128}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = zeros_ring } });

        var cp_src: [3 * 352]f32 = @splat(9999.0);
        var cp_dst_init: [3 * 640]f32 = @splat(-77.5);
        for (0..3) |r| {
            for (0..300) |c| cp_src[r * 352 + c] = rng.nextUnitF32();
        }
        const pcp: ref.CopyStridedParams = .{ .B = 3, .cols = 300, .src_stride = 352, .dst_stride = 640 };
        const op_cpsrc = try case.input("cpsrc", .float32, &.{3 * 352}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &cp_src } });
        const op_cpdst = try case.inout("cpdst", .float32, &.{3 * 640}, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &cp_dst_init } });

        const tt = qs.op_contract.mintTestTicket();
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();

        try enc.bindPipeline(tt, pso_conv4);
        try enc.setTensor(op_qout1.tensor, 0);
        try enc.setTensorReadOnly(op_qin.tensor, 1);
        try enc.setTensorReadOnly(op_stin.tensor, 2);
        try enc.setTensorReadOnly(op_cw.tensor, 3);
        try enc.setTensor(op_stout1.tensor, 4);
        try enc.setValue(ref.Conv4SiluParams, &pc1, 5);
        try enc.launchThreadgroups(tt, .{ (C + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_conv4);
        try enc.setTensor(op_qout0.tensor, 0);
        try enc.setTensorReadOnly(op_qin.tensor, 1);
        try enc.setTensorReadOnly(op_stin.tensor, 2);
        try enc.setTensorReadOnly(op_cw.tensor, 3);
        try enc.setTensor(op_stout0.tensor, 4);
        try enc.setValue(ref.Conv4SiluParams, &pc0, 5);
        try enc.launchThreadgroups(tt, .{ (C + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_ple_gate);
        try enc.setTensor(op_pgo.tensor, 0);
        try enc.setTensorReadOnly(op_pgk.tensor, 1);
        try enc.setTensorReadOnly(op_pgq.tensor, 2);
        try enc.setTensorReadOnly(op_pgv.tensor, 3);
        try enc.setValue(ref.PleGateParams, &ppg, 4);
        try enc.launchThreadgroups(tt, .{ 4, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_qk_rope);
        try enc.setTensor(op_qo.tensor, 0);
        try enc.setTensor(op_go.tensor, 1);
        try enc.setTensorReadOnly(op_qf.tensor, 2);
        try enc.setTensorReadOnly(op_ki.tensor, 3);
        try enc.setTensorReadOnly(op_vi.tensor, 4);
        try enc.setTensor(op_kc.tensor, 5);
        try enc.setTensor(op_vc.tensor, 6);
        try enc.setTensorReadOnly(op_n256.tensor, 7);
        try enc.setTensorReadOnly(op_n256.tensor, 8);
        try enc.setValue(ref.QsaQkRopeParams, &pqr, 9);
        try enc.launchThreadgroups(tt, .{ 2 * 18, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_iprep);
        try enc.setTensorReadOnly(op_iqk.tensor, 0);
        try enc.setTensor(op_iqo.tensor, 1);
        try enc.setTensor(op_ikc.tensor, 2);
        try enc.setTensorReadOnly(op_n256.tensor, 3);
        try enc.setTensorReadOnly(op_n256.tensor, 4);
        try enc.setValue(ref.QsaIprepParams, &pip, 5);
        try enc.launchThreadgroups(tt, .{ 12 * 5, 1, 1 }, .{ 128, 1, 1 });
        enc.memoryBarrierBuffers();

        try enc.bindPipeline(tt, pso_pool);
        try enc.setTensor(op_ip16.tensor, 0);
        try enc.setTensorReadOnly(op_ikc.tensor, 1);
        try enc.setValue(ref.QsaPoolF16Params, &ppl, 2);
        try enc.launchThreadgroups(tt, .{ 2, 1, 1 }, .{ 128, 1, 1 });

        try enc.bindPipeline(tt, pso_router);
        try enc.setTensor(op_rids.tensor, 0);
        try enc.setTensor(op_rw.tensor, 1);
        try enc.setTensorReadOnly(op_rlog.tensor, 2);
        try enc.setValue(ref.MoeRouterParams, &prt, 3);
        try enc.launchThreadgroups(tt, .{ 2, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_swiglu);
        try enc.setTensor(op_swf.tensor, 0);
        try enc.setTensorReadOnly(op_swg.tensor, 1);
        try enc.setTensorReadOnly(op_swu.tensor, 2);
        try enc.setTensor(op_swq.tensor, 3);
        try enc.setValue(ref.SwigluQ8Params, &psw0, 4);
        try enc.launchThreadgroups(tt, .{ (300 + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_swiglu);
        try enc.setTensor(op_swf.tensor, 0);
        try enc.setTensorReadOnly(op_swg.tensor, 1);
        try enc.setTensorReadOnly(op_swu.tensor, 2);
        try enc.setTensor(op_swq.tensor, 3);
        try enc.setValue(ref.SwigluQ8Params, &psw1, 4);
        try enc.launchThreadgroups(tt, .{ (300 + 255) / 256, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_rowdot);
        try enc.setTensor(op_rdo.tensor, 0);
        try enc.setTensorReadOnly(op_rdx.tensor, 1);
        try enc.setTensorReadOnly(op_rdw.tensor, 2);
        try enc.setValue(ref.RowDotParams, &prd, 3);
        try enc.launchThreadgroups(tt, .{ 2, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_gemv_bf16);
        try enc.setTensor(op_gy.tensor, 0);
        try enc.setTensorReadOnly(op_gw.tensor, 1);
        try enc.setTensorReadOnly(op_gx.tensor, 2);
        try enc.setValue(ref.GemvBf16Params, &pgv, 3);
        try enc.launchThreadgroups(tt, .{ 16, 1, 1 }, .{ 32, 1, 1 });

        try enc.bindPipeline(tt, pso_gemv_f32);
        try enc.setTensor(op_gyf.tensor, 0);
        try enc.setTensorReadOnly(op_gwf.tensor, 1);
        try enc.setTensorReadOnly(op_gxf.tensor, 2);
        try enc.setValue(ref.GemvBf16Params, &pgvf, 3);
        try enc.launchThreadgroups(tt, .{ 16, 1, 1 }, .{ 32, 1, 1 });

        try enc.bindPipeline(tt, pso_gemv_bf16);
        try enc.setTensor(op_gy_b1.tensor, 0);
        try enc.setTensorReadOnly(op_gw_b1.tensor, 1);
        try enc.setTensorReadOnly(op_gx_b1.tensor, 2);
        try enc.setValue(ref.GemvBf16Params, &pgv_b1, 3);
        try enc.launchThreadgroups(tt, .{ 16, 1, 1 }, .{ 32, 1, 1 });

        try enc.bindPipeline(tt, pso_gemv_f32);
        try enc.setTensor(op_gyf_b1.tensor, 0);
        try enc.setTensorReadOnly(op_gwf_b1.tensor, 1);
        try enc.setTensorReadOnly(op_gx_b1.tensor, 2);
        try enc.setValue(ref.GemvBf16Params, &pgv_b1, 3);
        try enc.launchThreadgroups(tt, .{ 16, 1, 1 }, .{ 32, 1, 1 });

        try enc.bindPipeline(tt, pso_rmsnorm);
        try enc.setTensor(op_rno1.tensor, 0);
        try enc.setTensorReadOnly(op_rnx.tensor, 1);
        try enc.setTensorReadOnly(op_rnw.tensor, 2);
        try enc.setTensor(op_rnq.tensor, 3);
        try enc.setValue(ref.RmsNormQ8Params, &prn1, 4);
        try enc.launchThreadgroups(tt, .{ 2, 1, 1 }, .{ 256, 1, 1 });

        try enc.bindPipeline(tt, pso_rmsnorm);
        try enc.setTensor(op_rno0.tensor, 0);
        try enc.setTensorReadOnly(op_rnx.tensor, 1);
        try enc.setTensorReadOnly(op_rnw.tensor, 2);
        try enc.setTensor(op_rnq.tensor, 3);
        try enc.setValue(ref.RmsNormQ8Params, &prn0, 4);
        try enc.launchThreadgroups(tt, .{ 2, 1, 1 }, .{ 256, 1, 1 });

        // DFlash-2 mode=0 (in-place Q & K, 18 heads/tok)
        try enc.bindPipeline(tt, pso_df_rope);
        try enc.setTensor(op_df0q.tensor, 0);
        try enc.setTensor(op_df0k.tensor, 1);
        try enc.setTensorReadOnly(op_df1v.tensor, 2);
        try enc.setTensor(op_dfkr.tensor, 3);
        try enc.setTensor(op_dfvr.tensor, 4);
        try enc.setTensorReadOnly(op_n256.tensor, 5);
        try enc.setTensorReadOnly(op_n256.tensor, 6);
        try enc.setValue(ref.DfQkNormRopeParams, &pdf0, 7);
        try enc.launchThreadgroups(tt, .{ 18, 1, 1 }, .{ 128, 1, 1 });

        // DFlash-2 mode=1 (absorb K/V into 2048 ring, 2 heads/tok)
        try enc.bindPipeline(tt, pso_df_rope);
        try enc.setTensorReadOnly(op_df1q.tensor, 0);
        try enc.setTensorReadOnly(op_df1k.tensor, 1);
        try enc.setTensorReadOnly(op_df1v.tensor, 2);
        try enc.setTensor(op_dfkr.tensor, 3);
        try enc.setTensor(op_dfvr.tensor, 4);
        try enc.setTensorReadOnly(op_n256.tensor, 5);
        try enc.setTensorReadOnly(op_n256.tensor, 6);
        try enc.setValue(ref.DfQkNormRopeParams, &pdf1, 7);
        try enc.launchThreadgroups(tt, .{ 2, 1, 1 }, .{ 128, 1, 1 });

        // 2D strided F32 copy (non-multiple-of-256 cols=300, padded src_stride 352 -> dst_stride 640)
        try enc.bindPipeline(tt, pso_copy_strided);
        try enc.setTensor(op_cpdst.tensor, 0);
        try enc.setTensorReadOnly(op_cpsrc.tensor, 1);
        try enc.setValue(ref.CopyStridedParams, &pcp, 2);
        try enc.launchThreadgroups(tt, .{ 3 * ((300 + 255) / 256), 1, 1 }, .{ 256, 1, 1 });

        enc.end();
        _ = try cb.commitAndWait();

        const exp_qout1 = try allocator.alloc(f32, 4 * C);
        defer allocator.free(exp_qout1);
        const exp_qout0 = try allocator.alloc(f32, 4 * C);
        defer allocator.free(exp_qout0);
        const exp_st1 = try allocator.alloc(f32, 4 * 3 * C);
        defer allocator.free(exp_st1);
        const exp_st0 = try allocator.alloc(f32, 3 * C);
        defer allocator.free(exp_st0);
        try ref.conv4SiluRef(exp_qout1, qin, st_in, cw, exp_st1, pc1);
        try ref.conv4SiluRef(exp_qout0, qin, st_in, cw, exp_st0, pc0);
        try op_qout1.expectEqual(f32, exp_qout1);
        try op_qout0.expectEqual(f32, exp_qout0);
        try op_stout1.expectEqual(f32, exp_st1);
        try op_stout0.expectEqual(f32, exp_st0);

        const exp_pg = try allocator.alloc(f32, 4 * 512);
        defer allocator.free(exp_pg);
        try ref.pleGateRef(exp_pg, pg_k, pg_q, pg_v, ppg);
        try op_pgo.expectEqual(f32, exp_pg);

        const exp_qo = try allocator.alloc(f32, 2 * 4096);
        defer allocator.free(exp_qo);
        const exp_go = try allocator.alloc(f32, 2 * 4096);
        defer allocator.free(exp_go);
        const exp_kc = try allocator.dupe(f32, zeros_kv);
        defer allocator.free(exp_kc);
        const exp_vc = try allocator.dupe(f32, zeros_kv);
        defer allocator.free(exp_vc);
        try ref.qsaQkRopeRef(exp_qo, exp_go, qf, ki, vi, exp_kc, exp_vc, &norm256, &norm256, pqr);
        try op_qo.expectEqual(f32, exp_qo);
        try op_go.expectEqual(f32, exp_go);
        try op_kc.expectEqual(f32, exp_kc);
        try op_vc.expectEqual(f32, exp_vc);

        const exp_iqo = try allocator.alloc(f32, 12 * 512);
        defer allocator.free(exp_iqo);
        const exp_ikc = try allocator.alloc(f32, 12 * 128);
        defer allocator.free(exp_ikc);
        var exp_ip16: [3 * 128]u16 = @splat(0);
        try ref.qsaIprepRef(iqk, exp_iqo, exp_ikc, &norm256, &norm256, pip);
        try ref.qsaPoolF16Ref(&exp_ip16, exp_ikc, ppl);
        try op_iqo.expectEqual(f32, exp_iqo);
        try op_ikc.expectEqual(f32, exp_ikc);
        try op_ip16.expectEqual(u16, &exp_ip16);

        var exp_rids: [2 * 8]u32 = undefined;
        var exp_rw: [2 * 8]f32 = undefined;
        try ref.moeRouterRef(&exp_rids, &exp_rw, &rlog, prt);
        try op_rids.expectEqual(u32, &exp_rids);
        try op_rw.expectEqual(f32, &exp_rw);

        var exp_sw: [300]f32 = undefined;
        var exp_swq: [10 * 40]u8 = undefined;
        try ref.swigluQ8Ref(&exp_sw, sw_g, sw_u, null, psw0);
        try ref.swigluQ8Ref(null, sw_g, sw_u, &exp_swq, psw1);
        try op_swf.expectEqual(f32, &exp_sw);
        try op_swq.expectEqual(u8, &exp_swq);

        var exp_rd: [8]f32 = @splat(0.0);
        try ref.rowDotRef(&exp_rd, rdx, rdw, prd);
        try op_rdo.expectEqual(f32, &exp_rd);

        var exp_gy: [2 * 16]f32 = undefined;
        try ref.gemvBf16Ref(&exp_gy, &gw, &gx, pgv);
        try op_gy.expectEqual(f32, &exp_gy);

        var exp_gyf: [11 * 20]f32 = @splat(-7.25);
        try ref.gemvF32Ref(&exp_gyf, &gwf, &gxf, pgvf);
        try op_gyf.expectEqual(f32, &exp_gyf);

        var exp_gy_b1: [16]f32 = undefined;
        try ref.gemvBf16Ref(&exp_gy_b1, &gw_b1, &gx_b1, pgv_b1);
        try op_gy_b1.expectEqual(f32, &exp_gy_b1);

        var exp_gyf_b1: [16]f32 = undefined;
        try ref.gemvF32Ref(&exp_gyf_b1, &gwf_b1, &gx_b1, pgv_b1);
        try op_gyf_b1.expectEqual(f32, &exp_gyf_b1);

        const exp_rn1 = try allocator.alloc(f32, 2 * 512);
        defer allocator.free(exp_rn1);
        const exp_rn0 = try allocator.alloc(f32, 2 * 512);
        defer allocator.free(exp_rn0);
        const exp_rnq = try allocator.alloc(u8, 2 * 16 * 40);
        defer allocator.free(exp_rnq);
        try ref.rmsNormQ8Ref(exp_rn1, rn_x, rn_w, exp_rnq, prn1);
        try ref.rmsNormQ8Ref(exp_rn0, rn_x, rn_w, null, prn0);
        try op_rno1.expectEqual(f32, exp_rn1);
        try op_rno0.expectEqual(f32, exp_rn0);
        try op_rnq.expectEqual(u8, exp_rnq);

        const exp_df0q = try allocator.dupe(f32, df0_q);
        defer allocator.free(exp_df0q);
        const exp_df0k = try allocator.dupe(f32, df0_k);
        defer allocator.free(exp_df0k);
        const exp_df_kr = try allocator.dupe(f32, zeros_ring);
        defer allocator.free(exp_df_kr);
        const exp_df_vr = try allocator.dupe(f32, zeros_ring);
        defer allocator.free(exp_df_vr);
        try ref.dfQkNormRopeRef(exp_df0q, exp_df0k, df1_v, exp_df_kr, exp_df_vr, &norm256, &norm256, pdf0);
        try ref.dfQkNormRopeRef(df1_q, df1_k, df1_v, exp_df_kr, exp_df_vr, &norm256, &norm256, pdf1);
        try op_df0q.expectEqual(f32, exp_df0q);
        try op_df0k.expectEqual(f32, exp_df0k);
        try op_dfkr.expectEqual(f32, exp_df_kr);
        try op_dfvr.expectEqual(f32, exp_df_vr);

        var exp_cpdst = cp_dst_init;
        try ref.copyStridedF32Ref(&exp_cpdst, &cp_src, pcp);
        try op_cpdst.expectEqual(f32, &exp_cpdst);
        try case.finish();
    }
}

test "gpu: report declared runtime kernels not dispatched during GPU suite" {
    const summary = qs.metal_units.declaredDispatchSummary();
    try std.testing.expectEqual(@as(usize, 77), summary.declared_core);
    try std.testing.expectEqual(@as(usize, 13), summary.declared_mlx);
    qs.metal_units.logUntestedDeclaredKernels();
}
