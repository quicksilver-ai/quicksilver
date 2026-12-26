//! The portable qs_kernel.h smoke kernel of quickgroup-common on Metal.
//! gpu_tests.zig imports this file.

const std = @import("std");
const qs = @import("quicksilver");
const test_operands = @import("qs_test_support").test_operands;
const common = @import("qs_test_support").gpu_common;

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
