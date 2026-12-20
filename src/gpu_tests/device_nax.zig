//! Device info, the QS_REQUIRE_NAX policy, and Metal 4.0 NAX (MPP matmul2d, accumulator boundaries, Wave 22/23 NAX kernels).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const common = @import("common.zig");
const RequireNaxMode = common.RequireNaxMode;
const parseRequireNaxValue = common.parseRequireNaxValue;
const requireNaxFromEnv = common.requireNaxFromEnv;
const checkOptionalNaxSectionWithMode = common.checkOptionalNaxSectionWithMode;
const checkOptionalNaxSection = common.checkOptionalNaxSection;
const requireNax = common.requireNax;
const checkResidencySetsWithMode = common.checkResidencySetsWithMode;
const handleMissingDeviceWithMode = common.handleMissingDeviceWithMode;
const handleMissingDevice = common.handleMissingDevice;
const lcgNext = common.lcgNext;
const randUniform = common.randUniform;

test "gpu: QS_REQUIRE_NAX policy fails closed on missing NAX or device and refuses invalid values" {
    try std.testing.expectEqual(RequireNaxMode.optional, try parseRequireNaxValue(null));
    try std.testing.expectEqual(RequireNaxMode.optional, try parseRequireNaxValue(""));
    try std.testing.expectEqual(RequireNaxMode.optional, try parseRequireNaxValue("0"));
    try std.testing.expectEqual(RequireNaxMode.required, try parseRequireNaxValue("1"));
    try std.testing.expectError(error.InvalidEnvValue, parseRequireNaxValue("true"));
    try std.testing.expectError(error.InvalidEnvValue, parseRequireNaxValue("yes"));
    try std.testing.expectError(error.InvalidEnvValue, parseRequireNaxValue("2"));

    const non_nax: qs.backend.DeviceInfo = .{ .matrix_accel = .none };
    const nax_dev: qs.backend.DeviceInfo = .{ .matrix_accel = .apple_nax };

    try std.testing.expectEqual(true, try checkOptionalNaxSectionWithMode(nax_dev.supportsNax(), .optional, "policy-sec"));
    try std.testing.expectEqual(true, try checkOptionalNaxSectionWithMode(nax_dev.supportsNax(), .required, "policy-sec"));
    try std.testing.expectEqual(false, try checkOptionalNaxSectionWithMode(non_nax.supportsNax(), .optional, "policy-sec"));
    try std.testing.expectError(error.NaxRequired, checkOptionalNaxSectionWithMode(non_nax.supportsNax(), .required, "policy-sec"));

    try std.testing.expectEqual(error.SkipZigTest, handleMissingDeviceWithMode(error.NoMetalDevice, .optional));
    try std.testing.expectEqual(error.SkipZigTest, handleMissingDeviceWithMode(error.BackendUnavailable, .optional));
    try std.testing.expectEqual(error.NoMetalDevice, handleMissingDeviceWithMode(error.NoMetalDevice, .required));
    try std.testing.expectEqual(error.BackendUnavailable, handleMissingDeviceWithMode(error.BackendUnavailable, .required));
    try std.testing.expectEqual(error.OutOfMemory, handleMissingDeviceWithMode(error.OutOfMemory, .optional));
    try std.testing.expectEqual(error.OutOfMemory, handleMissingDeviceWithMode(error.OutOfMemory, .required));

    try checkResidencySetsWithMode(true, .optional, "rset-policy", "Apple M5 Max");
    try checkResidencySetsWithMode(true, .required, "rset-policy", "Apple M5 Max");
    try std.testing.expectError(error.SkipZigTest, checkResidencySetsWithMode(false, .optional, "rset-policy", "Apple Paravirtual device"));
    try std.testing.expectError(error.ResidencySetUnsupported, checkResidencySetsWithMode(false, .required, "rset-policy", "Apple Paravirtual device"));
}

test "gpu: QS_REQUIRE_NAX env integration obeys process environment" {
    const raw = if (std.c.getenv("QS_REQUIRE_NAX")) |p| std.mem.span(p) else null;
    const mode = try requireNaxFromEnv();
    const non_nax: qs.backend.DeviceInfo = .{ .matrix_accel = .none };
    const nax_dev: qs.backend.DeviceInfo = .{ .matrix_accel = .apple_nax };

    try requireNax(nax_dev, "env-probe-nax");
    try std.testing.expectEqual(true, try checkOptionalNaxSection(nax_dev, "env-probe-nax"));

    if (raw != null and std.mem.eql(u8, raw.?, "1")) {
        try std.testing.expectEqual(RequireNaxMode.required, mode);
        try std.testing.expectError(error.NaxRequired, requireNax(non_nax, "env-probe-non-nax"));
        try std.testing.expectError(error.NaxRequired, checkOptionalNaxSection(non_nax, "env-probe-non-nax"));
        try std.testing.expectEqual(error.NoMetalDevice, handleMissingDevice(error.NoMetalDevice));
    } else {
        try std.testing.expectEqual(RequireNaxMode.optional, mode);
        try std.testing.expectError(error.SkipZigTest, requireNax(non_nax, "env-probe-non-nax"));
        try std.testing.expectEqual(false, try checkOptionalNaxSection(non_nax, "env-probe-non-nax"));
        try std.testing.expectEqual(error.SkipZigTest, handleMissingDevice(error.NoMetalDevice));
    }
}

test "gpu: device info & Metal 4.0 NAX capability" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    std.debug.print(
        "\n[quicksilver] GPU: {s} | backend={s} | API {d}.{d} | unified={} | NAX={} | max_buf={d} GiB\n",
        .{
            ctx.dev.info.name(),
            @tagName(ctx.dev.info.backend),
            ctx.dev.info.apiMajor(),
            ctx.dev.info.apiMinor(),
            ctx.dev.info.has_unified_memory,
            ctx.dev.info.supportsNax(),
            ctx.dev.info.max_buffer_bytes / (1024 * 1024 * 1024),
        },
    );
    try std.testing.expect(ctx.dev.info.has_unified_memory);
    try std.testing.expect(ctx.dev.info.max_buffer_bytes >= 1024 * 1024 * 1024);
    _ = try checkOptionalNaxSection(ctx.dev.info, "device info & Metal 4.0 NAX capability");
}

test "gpu: Metal 4.0 NAX MetalPerformancePrimitives (mpp::tensor_ops::matmul2d)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "NAX MPP matmul2d");

    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();

    // 32x32x32 FP16/BF16 -> FP32 NAX matmul2d using Apple MetalPerformancePrimitives!
    const A = try arena.allocTensor(&.{ 32, 32 }, .float16);
    const B = try arena.allocTensor(&.{ 32, 32 }, .float16);
    const C = try arena.allocTensor(&.{ 32, 32 }, .float32);

    const a_h = A.hostSlice(f16).?;
    const b_h = B.hostSlice(f16).?;
    for (0..32) |r| {
        for (0..32) |c_idx| {
            a_h[r * 32 + c_idx] = if (r == c_idx) @as(f16, 2.0) else @as(f16, 0.0);
            b_h[r * 32 + c_idx] = @floatFromInt(r + c_idx + 1);
        }
    }

    const nax_msl =
        \\#include <metal_stdlib>
        \\#include <metal_tensor>
        \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        \\using namespace metal;
        \\using namespace mpp::tensor_ops;
        \\
        \\kernel void qs_nax_matmul32(
        \\    device half* A [[buffer(0)]],
        \\    device half* B [[buffer(1)]],
        \\    device float* C [[buffer(2)]]) {
        \\    auto tA = tensor<device half, dextents<int, 2>, tensor_inline>(A, dextents<int, 2>(32, 32));
        \\    auto tB = tensor<device half, dextents<int, 2>, tensor_inline>(B, dextents<int, 2>(32, 32));
        \\    auto tC = tensor<device float, dextents<int, 2>, tensor_inline>(C, dextents<int, 2>(32, 32));
        \\    constexpr auto desc = matmul2d_descriptor(32, 32, 32, false, false, false, matmul2d_descriptor::mode::multiply);
        \\    matmul2d<desc, execution_simdgroups<4>> op;
        \\    auto c = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
        \\    op.run(tA, tB, c);
        \\    c.store(tC);
        \\}
    ;

    const pso = ctx.pipelines.getOrCompile(ctx.dev, nax_msl, "qs_nax_matmul32", .fast) catch |err| {
        std.debug.print("[quicksilver] NAX compile error: {s}\n", .{qs.lastError()});
        return err;
    };

    const tt = qs.op_contract.mintTestTicket();
    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try enc.bindPipeline(tt, pso);
    try enc.setTensor(A, 0);
    try enc.setTensor(B, 1);
    try enc.setTensor(C, 2);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });
    enc.end();
    const timing = try cb.commitAndWait();
    std.debug.print("[quicksilver] Native Metal 4.0 NAX matmul2d 32x32x32 PASS ({d:.4} ms)\n", .{timing.elapsedMs()});

    const c_f = C.hostSlice(f32).?;
    for (0..32) |r| {
        for (0..32) |c_idx| {
            const exp: f32 = 2.0 * @as(f32, @floatFromInt(r + c_idx + 1));
            try std.testing.expectApproxEqAbs(exp, c_f[r * 32 + c_idx], 1e-3);
        }
    }

    // Also verify high-M auto-dispatched NAX BF16 GEMM (`M=80, K=256, N=96` — both full 64x64 and edge tiles!).
    const M_nax: i32 = 80;
    const K_nax: i32 = 256;
    const N_nax: i32 = 96;
    const X = try arena.allocTensor(&.{ M_nax, K_nax }, .bfloat16);
    const W = try arena.allocTensor(&.{ N_nax, K_nax }, .bfloat16);
    const Y1 = try arena.allocTensor(&.{ M_nax, N_nax }, .bfloat16);
    const Y2 = try arena.allocTensor(&.{ M_nax, N_nax }, .bfloat16);
    var rng: u64 = 0x1122_3344_5566_7788;
    for (X.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.25, 0.25));
    for (W.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.25, 0.25));
    inline for (.{ Y1, Y2 }) |dst| {
        var cb_n = try ctx.beginCommandBuffer(true);
        var enc_n = try cb_n.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc_n, X, W, dst);
        enc_n.end();
        _ = try cb_n.commitAndWait();
    }
    const y1s = Y1.hostSlice(u16).?;
    const y2s = Y2.hostSlice(u16).?;
    try std.testing.expectEqualSlices(u16, y1s, y2s);
    const xs = X.hostSlice(u16).?;
    const ws = W.hostSlice(u16).?;
    var max_err: f32 = 0.0;
    for (0..@intCast(M_nax)) |m| {
        for (0..@intCast(N_nax)) |n| {
            var acc: f64 = 0.0;
            for (0..@intCast(K_nax)) |k| {
                acc += @as(f64, qs.bf16ToF32(xs[m * @as(usize, @intCast(K_nax)) + k])) *
                    @as(f64, qs.bf16ToF32(ws[n * @as(usize, @intCast(K_nax)) + k]));
            }
            const got = qs.bf16ToF32(y1s[m * @as(usize, @intCast(N_nax)) + n]);
            max_err = @max(max_err, @abs(@as(f32, @floatCast(acc)) - got));
        }
    }
    try std.testing.expect(max_err <= 0.15);
    std.debug.print("[quicksilver] NAX BF16 GEMM (80x256x96 full+edge tiles) PASS (max_err={d:.4}, 0-ULP repeat)\n", .{max_err});
}

test "gpu: NAX bf16->fp32 accumulator boundary exactness (+-2^24)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "NAX bf16->fp32 accumulator boundary");

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    // Drive FP32 accumulator right to +-2^24 (16,777,216) using exact BF16 integers across K=4096:
    // Each term is a[m,k] * b[n,k] = (+-64.0) * 64.0 = +-4096.0 -> 4096 * 4096 = +-16,777,216 = +-2^24.
    // Also test alternating cancellation (+2^23 - (2^23 - 4096) + 64 = 4160) to catch truncated internal accumulators.
    const M: i32 = 64;
    const N: i32 = 64;
    const K: i32 = 4096;
    const a = try arena.allocTensor(&.{ M, K }, .bfloat16);
    const b = try arena.allocTensor(&.{ N, K }, .bfloat16);
    const y = try arena.allocTensor(&.{ M, N }, .bfloat16);

    const a_sl = a.hostSlice(u16).?;
    const b_sl = b.hostSlice(u16).?;
    const bf_64 = qs.f32ToBf16(64.0);
    const bf_neg64 = qs.f32ToBf16(-64.0);
    const bf_1 = qs.f32ToBf16(1.0);
    const bf_0 = qs.f32ToBf16(0.0);

    for (0..@intCast(M)) |m| {
        for (0..@intCast(K)) |k| {
            a_sl[m * @as(usize, @intCast(K)) + k] = switch (m % 4) {
                0 => bf_64, // sum = +2^24
                1 => bf_neg64, // sum = -2^24
                2 => if (k < 2048) bf_64 else if (k < 4095) bf_neg64 else bf_1, // +2^23 - (2^23 - 4096) + 64 = 4160
                else => if (k < 4095) bf_0 else bf_64, // exact 4096
            };
        }
    }
    for (b_sl) |*v| v.* = bf_64;

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.mlx_nax_gemm.bf16GemmMlxNax(ctx.dev, &ctx.pipelines, &enc, a, b, y, null, true);
    enc.end();
    _ = try cb.commitAndWait();

    const y_sl = y.hostSlice(u16).?;
    const exp_rows = [4]u16{
        qs.f32ToBf16(16_777_216.0),
        qs.f32ToBf16(-16_777_216.0),
        qs.f32ToBf16(4160.0),
        qs.f32ToBf16(4096.0),
    };
    for (0..@intCast(M)) |m| {
        const exp = exp_rows[m % 4];
        for (0..@intCast(N)) |n| {
            try std.testing.expectEqual(exp, y_sl[m * @as(usize, @intCast(N)) + n]);
        }
    }
}

test "gpu: NAX int8->int32 Q4-G64 accumulator boundary" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "NAX int8->int32 Q4-G64 accumulator boundary");

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    // Large enough to trigger `qmm_int_nax` (M >= 32, 2*tiles >= 3*cores on M5 Ultra: M=520 -> tiles_m=9,
    // N=1024 -> tiles_n=16, 144 tiles).
    const M: u32 = 520;
    const N: u32 = 1024;
    const K: u32 = 512;
    const ng64: u32 = K / 64;
    const k_words: u32 = K / 8;

    const x = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
    const w_q = try arena.allocTensor(&.{ @intCast(N), @intCast(k_words) }, .uint32);
    const scales = try arena.allocTensor(&.{ @intCast(N), @intCast(ng64) }, .bfloat16);
    const biases = try arena.allocTensor(&.{ @intCast(N), @intCast(ng64) }, .bfloat16);
    const y = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
    const scratch_bytes = qs.mlx_nax_qmm.scratchBytesNeededWithMode(ctx.dev, M, N, K, 4, x.byte_offset, w_q.byte_offset, scales.byte_offset, .int8_auto);
    const scratch = try arena.allocTensor(&.{@intCast(@max(scratch_bytes, 4096))}, .uint8);

    var rng: u64 = 0x55AA_1234_9876_CAFE;
    const x_sl = x.hostSlice(u16).?;
    for (0..M) |m| {
        for (0..K) |k| {
            // Row 0 stresses max positive saturation (`+127.0` * `q=15`), others random in `[-2, 2]`.
            x_sl[m * K + k] = if (m == 0) qs.f32ToBf16(127.0) else qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
        }
    }
    const wq_sl = w_q.hostSlice(u32).?;
    for (0..N) |n| {
        for (0..k_words) |kw| {
            wq_sl[n * k_words + kw] = if (n == 0) 0xFFFF_FFFF else lcgNext(&rng);
        }
    }
    const sc_sl = scales.hostSlice(u16).?;
    const bi_sl = biases.hostSlice(u16).?;
    for (0..N) |n| {
        for (0..ng64) |g| {
            sc_sl[n * ng64 + g] = if (n == 0) qs.f32ToBf16(1.0) else qs.f32ToBf16(randUniform(&rng, 0.01, 0.25));
            bi_sl[n * ng64 + g] = if (n == 0) qs.f32ToBf16(0.0) else qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
        }
    }

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.mlx_nax_qmm.q4G64Mlx(ctx.dev, &ctx.pipelines, &enc, x, w_q, scales, biases, y, M, N, K, scratch, .int8_auto);
    enc.end();
    _ = try cb.commitAndWait();

    // Boundary check: row 0 x col 0 = 512 * (127 * 15) = 975,360 (exact, zero INT32 saturation/truncation).
    try std.testing.expectEqual(qs.f32ToBf16(975_360.0), y.hostSlice(u16).?[0]);

    // Default served path (`ops.q4G64GemmWithScratch` / `q4G64Mlx(..., .bf16)`) on the same
    // M=520, N=1024, K=512 shape must select BF16-activation `qs_q4_g64_mlx_qmm_t_nax_staged_bf16`
    // and never compile `qmm_int_nax` kernels.
    var served_cache = qs.PipelineCache.init(std.testing.allocator);
    defer served_cache.deinit();
    const staged_key = qs.PipelineCache.hashStaticKey(
        ctx.dev.vt.kind,
        .msl,
        qs.mlx_nax_qmm.SOURCE,
        "qs_q4_g64_mlx_qmm_t_nax_staged_bf16",
        .precise,
    );
    const int8_key = qs.PipelineCache.hashStaticKey(
        ctx.dev.vt.kind,
        .msl,
        qs.mlx_nax_qmm.SOURCE,
        "qs_q4_g64_mlx_qmm_t_int_nax_bf16",
        .precise,
    );
    const int8_q_key = qs.PipelineCache.hashStaticKey(
        ctx.dev.vt.kind,
        .msl,
        qs.mlx_nax_qmm.SOURCE,
        "qs_q4_g64_mlx_quantize_rows_bf16",
        .precise,
    );
    qs.types.setMathOrder(.mlx);
    defer qs.types.setMathOrder(null);
    try std.testing.expectEqual(@as(usize, 0), qs.mlx_nax_qmm.scratchBytesNeeded(ctx.dev, M, N, K, 4, x.byte_offset, w_q.byte_offset, scales.byte_offset));
    var cb_bf16 = try ctx.beginCommandBuffer(true);
    var enc_bf16 = try cb_bf16.beginCompute();
    try qs.ops.q4G64GemmWithScratch(ctx.dev, &served_cache, &enc_bf16, x, w_q, scales, biases, y, null);
    enc_bf16.end();
    _ = try cb_bf16.commitAndWait();
    try std.testing.expect(served_cache.map.contains(staged_key));
    try std.testing.expect(!served_cache.map.contains(int8_key));
    try std.testing.expect(!served_cache.map.contains(int8_q_key));
    try std.testing.expectEqual(qs.f32ToBf16(975_360.0), y.hostSlice(u16).?[0]);

    // Same guarantee under `.fast_lossless` (`ops.q4G64GemmWithScratch` fast path).
    var fast_cache = qs.PipelineCache.init(std.testing.allocator);
    defer fast_cache.deinit();
    const staged_fast_key = qs.PipelineCache.hashStaticKey(
        ctx.dev.vt.kind,
        .msl,
        qs.mlx_nax_qmm.SOURCE,
        "qs_q4_g64_mlx_qmm_t_nax_staged_bf16",
        .fast,
    );
    const int8_fast_key = qs.PipelineCache.hashStaticKey(
        ctx.dev.vt.kind,
        .msl,
        qs.mlx_nax_qmm.SOURCE,
        "qs_q4_g64_mlx_qmm_t_int_nax_bf16",
        .fast,
    );
    qs.types.setMathOrder(.fast_lossless);
    var cb_fast = try ctx.beginCommandBuffer(true);
    var enc_fast = try cb_fast.beginCompute();
    try qs.ops.q4G64GemmWithScratch(ctx.dev, &fast_cache, &enc_fast, x, w_q, scales, biases, y, null);
    enc_fast.end();
    _ = try cb_fast.commitAndWait();
    try std.testing.expect(fast_cache.map.contains(staged_fast_key));
    try std.testing.expect(!fast_cache.map.contains(int8_fast_key));
    try std.testing.expectEqual(qs.f32ToBf16(975_360.0), y.hostSlice(u16).?[0]);
}

test "gpu 35: Wave 22 BM=128 WM=8 Q4-G64 INT8 NAX 0-ULP parity & 4 KiB MedConstRing roundtrip" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    if (try checkOptionalNaxSection(ctx.dev.info, "Wave 22 BM=128 WM=8 Q4-G64 INT8 NAX")) {
        var arena = try ctx.createArena(64 * 1024 * 1024);
        defer arena.deinit();

        // Verify 0-ULP bit-for-bit parity between BM=64 (WM=4) and BM=128 (WM=8) on aligned (M=256)
        // and unaligned edge (M=133, M=193) shapes at N=10240 (tiles_n=160, triggers BM=128).
        const N: u32 = 10240;
        const K: u32 = 256;
        const ng64: u32 = K / 64;
        const k_words: u32 = K / 8;

        const w_q = try arena.allocTensor(&.{ @intCast(N), @intCast(k_words) }, .uint32);
        const scales = try arena.allocTensor(&.{ @intCast(N), @intCast(ng64) }, .bfloat16);
        const biases = try arena.allocTensor(&.{ @intCast(N), @intCast(ng64) }, .bfloat16);

        var rng: u64 = 0x22AA_9988_7766_5544;
        for (w_q.hostSlice(u32).?) |*v| v.* = lcgNext(&rng);
        for (scales.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.01, 0.25));
        for (biases.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));

        var bm64_cache = qs.PipelineCache.init(std.testing.allocator);
        defer bm64_cache.deinit();
        var bm128_cache = qs.PipelineCache.init(std.testing.allocator);
        defer bm128_cache.deinit();
        var auto_hi_cache = qs.PipelineCache.init(std.testing.allocator);
        defer auto_hi_cache.deinit();
        var auto_lo_cache = qs.PipelineCache.init(std.testing.allocator);
        defer auto_lo_cache.deinit();
        var bm128_lo_cache = qs.PipelineCache.init(std.testing.allocator);
        defer bm128_lo_cache.deinit();

        const math_mode: qs.MathMode = if (try qs.isMlxMathOrder()) .precise else .fast;
        const bm64_key = qs.PipelineCache.hashStaticKey(
            ctx.dev.vt.kind,
            .msl,
            qs.mlx_nax_qmm.SOURCE,
            "qs_q4_g64_mlx_qmm_t_int_nax_bf16",
            math_mode,
        );
        const bm128_key = qs.PipelineCache.hashStaticKey(
            ctx.dev.vt.kind,
            .msl,
            qs.mlx_nax_qmm.SOURCE,
            "qs_q4_g64_mlx_qmm_t_int_nax_bm128_bf16",
            math_mode,
        );

        for ([_]u32{ 256, 133, 193, 64 }) |M| {
            const x = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
            const y64 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
            const y128 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
            const y_auto = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
            for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -2.0, 2.0));
            @memset(y64.hostSlice(u16).?, 0x1234);
            @memset(y128.hostSlice(u16).?, 0x5678);
            @memset(y_auto.hostSlice(u16).?, 0x9abc);
            const sb = qs.mlx_nax_qmm.scratchBytesNeededWithMode(ctx.dev, M, N, K, 4, x.byte_offset, w_q.byte_offset, scales.byte_offset, .int8_auto);
            const scratch = try arena.allocTensor(&.{@intCast(@max(sb, 4096))}, .uint8);

            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.mlx_nax_qmm.q4G64Mlx(ctx.dev, &bm64_cache, &enc, x, w_q, scales, biases, y64, M, N, K, scratch, .int8_bm64);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expect(bm64_cache.map.contains(bm64_key));
            try std.testing.expect(!bm64_cache.map.contains(bm128_key));
            {
                const cache128 = if (M < 128) &bm128_lo_cache else &bm128_cache;
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.mlx_nax_qmm.q4G64Mlx(ctx.dev, cache128, &enc, x, w_q, scales, biases, y128, M, N, K, scratch, .int8_bm128);
                enc.end();
                _ = try cb.commitAndWait();
                try std.testing.expect(cache128.map.contains(bm128_key));
                try std.testing.expect(!cache128.map.contains(bm64_key));
            }
            if (M == 256 or M == 64) {
                const auto_cache = if (M >= 128) &auto_hi_cache else &auto_lo_cache;
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.mlx_nax_qmm.q4G64Mlx(ctx.dev, auto_cache, &enc, x, w_q, scales, biases, y_auto, M, N, K, scratch, .int8_auto);
                enc.end();
                _ = try cb.commitAndWait();
                if (M >= 128) {
                    try std.testing.expect(auto_cache.map.contains(bm128_key));
                    try std.testing.expect(!auto_cache.map.contains(bm64_key));
                } else {
                    try std.testing.expect(auto_cache.map.contains(bm64_key));
                    try std.testing.expect(!auto_cache.map.contains(bm128_key));
                }
                try std.testing.expectEqualSlices(u16, y64.hostSlice(u16).?, y_auto.hostSlice(u16).?);
            }
            try std.testing.expectEqualSlices(u16, y64.hostSlice(u16).?, y128.hostSlice(u16).?);
        }
    }

    // Verify TinyConstRing/MedConstRing/HostBox boundary payloads (256 B, 260 B, 4096 B, 4100 B)
    // and >64 consecutive pinned MedConstRing slots (cursor advance past busy run).
    const m = qs.mlx;
    const gs = m.gpuStream();
    for ([_]usize{ 64, 65, 1024, 1025 }) |n_elems| {
        var host_buf: [1025]i32 = undefined;
        for (host_buf[0..n_elems], 0..) |*v, i| v.* = @as(i32, @intCast(i)) * 3 - 512;
        const arr = m.mlx_array_new_data(&host_buf, &[_]c_int{@intCast(n_elems)}, 1, .int32);
        defer _ = m.mlx_array_free(arr);
        var copy_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(copy_arr);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&copy_arr, arr, gs));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
        const got = m.mlx_array_data_int32(copy_arr).?;
        for (host_buf[0..n_elems], 0..) |exp, i| {
            try std.testing.expectEqual(exp, got[i]);
        }
    }
    var pinned: [80]m.mlx_array = undefined;
    var p_count: usize = 0;
    defer for (pinned[0..p_count]) |a| {
        _ = m.mlx_array_free(a);
    };
    var med_payload: [128]i32 = undefined; // 512 B -> MedConstRing tier
    for (&pinned, 0..) |*slot, k| {
        for (&med_payload, 0..) |*v, i| v.* = @as(i32, @intCast(k * 1000 + i));
        slot.* = m.mlx_array_new_data(&med_payload, &[_]c_int{128}, 1, .int32);
        p_count += 1;
    }
    var last_copy = m.mlx_array_new();
    defer _ = m.mlx_array_free(last_copy);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_copy(&last_copy, pinned[pinned.len - 1], gs));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_synchronize(gs));
    const got_last = m.mlx_array_data_int32(last_copy).?;
    for (0..128) |i| {
        try std.testing.expectEqual(@as(i32, @intCast((pinned.len - 1) * 1000 + i)), got_last[i]);
    }
}

test "gpu 36: Wave 23 MathOrder.fast_lossless NAX QMM/GEMM/SDPA repeat determinism & accuracy" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "Wave 23 MathOrder.fast_lossless NAX QMM/GEMM/SDPA");

    var arena = try ctx.createArena(64 * 1024 * 1024);
    defer arena.deinit();

    defer qs.types.setMathOrder(null);

    // 1. Q4-G64 NAX QMM (`qmm_nax_staged`, M=128, N=8192, K=256)
    const M: u32 = 128;
    const N: u32 = 8192;
    const K: u32 = 256;
    const x = try arena.allocTensor(&.{ @intCast(M), @intCast(K) }, .bfloat16);
    const w_q = try arena.allocTensor(&.{ @intCast(N), @intCast(K / 8) }, .uint32);
    const scales = try arena.allocTensor(&.{ @intCast(N), @intCast(K / 64) }, .bfloat16);
    const biases = try arena.allocTensor(&.{ @intCast(N), @intCast(K / 64) }, .bfloat16);
    const y_mlx = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
    const y_fast1 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);
    const y_fast2 = try arena.allocTensor(&.{ @intCast(M), @intCast(N) }, .bfloat16);

    var rng: u64 = 0x23FF_1122_3344_5566;
    for (x.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.5, 1.5));
    for (w_q.hostSlice(u32).?) |*v| v.* = lcgNext(&rng);
    for (scales.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, 0.01, 0.25));
    for (biases.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -0.5, 0.5));
    @memset(y_mlx.hostSlice(u16).?, 0x1111);
    @memset(y_fast1.hostSlice(u16).?, 0x2222);
    @memset(y_fast2.hostSlice(u16).?, 0x3333);

    const sb = qs.mlx_nax_qmm.scratchBytesNeeded(ctx.dev, M, N, K, 4, x.byte_offset, w_q.byte_offset, scales.byte_offset);
    const scratch = try arena.allocTensor(&.{@intCast(@max(sb, 4096))}, .uint8);

    qs.types.setMathOrder(.mlx);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x, w_q, scales, biases, y_mlx, scratch);
        enc.end();
        _ = try cb.commitAndWait();
    }
    qs.types.setMathOrder(.fast_lossless);
    for ([_]qs.Tensor{ y_fast1, y_fast2 }) |yo| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x, w_q, scales, biases, yo, scratch);
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqualSlices(u16, y_fast1.hostSlice(u16).?, y_fast2.hostSlice(u16).?);
    for (y_mlx.hostSlice(u16).?, y_fast1.hostSlice(u16).?) |rb, fb| {
        const rv = qs.bf16ToF32(rb);
        const diff = @abs(rv - qs.bf16ToF32(fb));
        try std.testing.expect(diff <= @max(@as(f32, 0.125), 0.01 * @abs(rv)));
    }

    // 2. BF16 NAX GEMM (`M=64, N=128, K=256`, `.fast` vs `.precise`)
    const gx = try arena.allocTensor(&.{ 64, 256 }, .bfloat16);
    const gw = try arena.allocTensor(&.{ 128, 256 }, .bfloat16);
    const gy_mlx = try arena.allocTensor(&.{ 64, 128 }, .bfloat16);
    const gy_f1 = try arena.allocTensor(&.{ 64, 128 }, .bfloat16);
    const gy_f2 = try arena.allocTensor(&.{ 64, 128 }, .bfloat16);
    for (gx.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    for (gw.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    @memset(gy_mlx.hostSlice(u16).?, 0x1111);
    @memset(gy_f1.hostSlice(u16).?, 0x2222);
    @memset(gy_f2.hostSlice(u16).?, 0x3333);
    qs.types.setMathOrder(.mlx);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, gx, gw, gy_mlx);
        enc.end();
        _ = try cb.commitAndWait();
    }
    qs.types.setMathOrder(.fast_lossless);
    for ([_]qs.Tensor{ gy_f1, gy_f2 }) |yo| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, gx, gw, yo);
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqualSlices(u16, gy_f1.hostSlice(u16).?, gy_f2.hostSlice(u16).?);
    for (gy_mlx.hostSlice(u16).?, gy_f1.hostSlice(u16).?) |rb, fb| {
        const rv = qs.bf16ToF32(rb);
        const diff = @abs(rv - qs.bf16ToF32(fb));
        try std.testing.expect(diff <= @max(@as(f32, 0.125), 0.01 * @abs(rv)));
    }

    // 3. Full NAX Flash SDPA (`B=1, HQ=4, HKV=2, SQ=64, SK=64, D=128` causal, `.fast` vs `.precise`)
    const sq = try arena.allocTensor(&.{ 1, 4, 64, 128 }, .bfloat16);
    const sk = try arena.allocTensor(&.{ 1, 2, 64, 128 }, .bfloat16);
    const sv = try arena.allocTensor(&.{ 1, 2, 64, 128 }, .bfloat16);
    const so_mlx = try arena.allocTensor(&.{ 1, 4, 64, 128 }, .bfloat16);
    const so_f1 = try arena.allocTensor(&.{ 1, 4, 64, 128 }, .bfloat16);
    const so_f2 = try arena.allocTensor(&.{ 1, 4, 64, 128 }, .bfloat16);
    for (sq.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    for (sk.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    for (sv.hostSlice(u16).?) |*v| v.* = qs.f32ToBf16(randUniform(&rng, -1.0, 1.0));
    @memset(so_mlx.hostSlice(u16).?, 0x1111);
    @memset(so_f1.hostSlice(u16).?, 0x2222);
    @memset(so_f2.hostSlice(u16).?, 0x3333);
    const sc: f32 = 1.0 / @sqrt(@as(f32, 128.0));
    qs.types.setMathOrder(.mlx);
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, sq, sk, sv, so_mlx, sc, true);
        enc.end();
        _ = try cb.commitAndWait();
    }
    qs.types.setMathOrder(.fast_lossless);
    for ([_]qs.Tensor{ so_f1, so_f2 }) |yo| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, sq, sk, sv, yo, sc, true);
        enc.end();
        _ = try cb.commitAndWait();
    }
    try std.testing.expectEqualSlices(u16, so_f1.hostSlice(u16).?, so_f2.hostSlice(u16).?);
    for (so_mlx.hostSlice(u16).?, so_f1.hostSlice(u16).?) |rb, fb| {
        const rv = qs.bf16ToF32(rb);
        const diff = @abs(rv - qs.bf16ToF32(fb));
        try std.testing.expect(diff <= @max(@as(f32, 0.05), 0.01 * @abs(rv)));
    }
}

test "gpu: D09 (#302) Apple M1-M4 never report supportsNax()" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // Single observer & rule parity (#858 / N1 / N20 / D5):
    // 1. Live device observation matches default observation (runtime and quickdevice share qd_observe).
    // 2. Observed @available(macOS 15/26/26.2/27) flags are monotonic and match sysctl on this SDK-current test binary.
    // 3. ctx.dev.info.api_version matches the raw @available ladder directly (non-circular), and supportsNax() matches capability.naxEligible.
    const obs_dev = qs.qd_observe.observeDevice(ctx.dev.raw) orelse return error.MissingObservation;
    const obs_def = qs.qd_observe.observeDefault() orelse return error.MissingObservation;
    try std.testing.expectEqualStrings(obs_dev.nameSlice(), obs_def.nameSlice());
    try std.testing.expectEqualStrings(obs_dev.archNameSlice(), obs_def.archNameSlice());
    try std.testing.expectEqual(obs_dev.os_major, obs_def.os_major);
    try std.testing.expectEqual(obs_dev.os_minor, obs_def.os_minor);
    try std.testing.expectEqual(obs_dev.supports_apple10, obs_def.supports_apple10);
    try std.testing.expectEqual(obs_dev.os_at_least_macos_15, obs_def.os_at_least_macos_15);
    try std.testing.expectEqual(obs_dev.os_at_least_macos_26, obs_def.os_at_least_macos_26);
    try std.testing.expectEqual(obs_dev.os_at_least_macos_26_2, obs_def.os_at_least_macos_26_2);
    try std.testing.expectEqual(obs_dev.os_at_least_macos_27, obs_def.os_at_least_macos_27);

    // Monotonicity of @available bands and agreement with kern.osproductversion on this current-SDK binary.
    if (obs_dev.os_at_least_macos_27 != 0) try std.testing.expect(obs_dev.os_at_least_macos_26_2 != 0);
    if (obs_dev.os_at_least_macos_26_2 != 0) try std.testing.expect(obs_dev.os_at_least_macos_26 != 0);
    if (obs_dev.os_at_least_macos_26 != 0) try std.testing.expect(obs_dev.os_at_least_macos_15 != 0);
    try std.testing.expectEqual(obs_dev.os_major >= 15, obs_dev.os_at_least_macos_15 != 0);
    try std.testing.expectEqual(obs_dev.os_major >= 26, obs_dev.os_at_least_macos_26 != 0);
    try std.testing.expectEqual(
        obs_dev.os_major > 26 or (obs_dev.os_major == 26 and obs_dev.os_minor >= 2),
        obs_dev.os_at_least_macos_26_2 != 0,
    );
    try std.testing.expectEqual(obs_dev.os_major >= 27, obs_dev.os_at_least_macos_27 != 0);

    const expected_api: u32 = if (obs_dev.os_at_least_macos_27 != 0)
        (4 << 16) | 1
    else if (obs_dev.os_at_least_macos_26 != 0)
        4 << 16
    else if (obs_dev.os_at_least_macos_15 != 0)
        (3 << 16) | 2
    else
        (3 << 16) | 1;
    try std.testing.expectEqual(expected_api, ctx.dev.info.api_version);
    try std.testing.expectEqual(qs.capability.metalLanguageVersion(obs_dev), ctx.dev.info.api_version);

    const expected_nax = qs.capability.naxEligible(obs_dev);
    try std.testing.expectEqual(expected_nax, ctx.dev.info.supportsNax());

    if (qs.capability.appleFamily(obs_dev) < 10) {
        try std.testing.expect(!ctx.dev.info.supportsNax());
    }
    if (ctx.dev.info.supportsNax()) {
        try std.testing.expect(ctx.dev.info.apiMajor() >= 4);
        try std.testing.expectEqual(qs.backend.MatrixAccel.apple_nax, ctx.dev.info.matrix_accel);
    }
}
