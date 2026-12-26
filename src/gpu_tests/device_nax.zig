//! Device info, the QS_REQUIRE_NAX policy, and Metal 4.0 NAX (MPP matmul2d, accumulator boundaries, Wave 22/23 NAX kernels).
//! New tests go in the matching src/gpu_tests/<area>.zig file.

const std = @import("std");
const qs = @import("quicksilver");
const quickmlx = @import("quickmlx");
const test_operands = @import("qs_test_support").test_operands;
const common = @import("qs_test_support").gpu_common;
const RequireNaxMode = common.RequireNaxMode;
const parseRequireNaxValue = common.parseRequireNaxValue;
const requireNaxFromEnv = common.requireNaxFromEnv;
const checkOptionalNaxSectionWithMode = common.checkOptionalNaxSectionWithMode;
const checkOptionalNaxSection = common.checkOptionalNaxSection;
const requireNax = common.requireNax;
const checkResidencySetsWithMode = common.checkResidencySetsWithMode;
const handleMissingDeviceWithMode = common.handleMissingDeviceWithMode;
const handleMissingDevice = common.handleMissingDevice;

/// Round-to-nearest-even matching Metal `rint(float)`.
inline fn rintF32(v: f32) f32 {
    const f = @floor(v);
    const d = v - f;
    if (d > 0.5) return f + 1.0;
    if (d < 0.5) return f;
    return if (@mod(f, 2.0) != 0.0) f + 1.0 else f;
}

/// Fast SIMD host Q4-G64 reference + analytical per-element Higham/quantization floors.
/// - `quantize_int8 = false`: BF16-activation Q4-G64 (`qmm_nax_staged` stages dequantized weights in BF16,
///   so weight rounding contributes ≤ `BF16_1ULP_REL · Σ|x·w|` and accumulation adds `2·γ_K · Σ|x·w|`).
/// - `quantize_int8 = true`: group-64 symmetric INT8 activation quantization matching
///   `qs_q4_g64_mlx_quantize_rows_bf16` (`rint(v * (127 / amax))`); fast-math reciprocal tie-breaks
///   contribute at most 1 INT8 LSB (`(1/127) · Σ|x·w|`) plus `2·γ_K · Σ|x·w|`.
fn hostRefQ4G64(
    allocator: std.mem.Allocator,
    x_bf16: []const u16,
    w_q: []const u32,
    scales: []const u16,
    biases: []const u16,
    out: []u16,
    floors: []f32,
    M: usize,
    N: usize,
    K: usize,
    quantize_int8: bool,
) !void {
    @setRuntimeSafety(false);
    const ng64 = K / 64;
    const k_words = K / 8;
    const Vec8 = @Vector(8, f32);
    const floor_coeff: f64 = 2.0 * @as(f64, test_operands.fp32Gamma(K)) +
        (if (quantize_int8) (1.0 / 127.0) else @as(f64, test_operands.BF16_1ULP_REL));

    const x_f = try allocator.alloc(f32, M * K);
    defer allocator.free(x_f);
    for (0..M) |m| {
        const x_row_in = x_bf16[m * K ..][0..K];
        const x_row_out = x_f[m * K ..][0..K];
        if (!quantize_int8) {
            for (0..K) |k| x_row_out[k] = qs.bf16ToF32(x_row_in[k]);
        } else {
            for (0..ng64) |g| {
                const base = g * 64;
                var amax: f32 = 0.0;
                for (0..64) |j| {
                    const av = @abs(qs.bf16ToF32(x_row_in[base + j]));
                    if (av > amax) amax = av;
                }
                const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                const deq_s: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                for (0..64) |j| {
                    const qv = rintF32(qs.bf16ToF32(x_row_in[base + j]) * inv);
                    x_row_out[base + j] = qv * deq_s;
                }
            }
        }
    }

    const w_row = try allocator.alloc(f32, K);
    defer allocator.free(w_row);
    for (0..N) |n| {
        for (0..ng64) |g| {
            const s_val = qs.bf16ToF32(scales[n * ng64 + g]);
            const b_val = qs.bf16ToF32(biases[n * ng64 + g]);
            const base_k = g * 64;
            for (0..8) |w_off| {
                const word = w_q[n * k_words + g * 8 + w_off];
                inline for (0..8) |nib_i| {
                    const q: f32 = @floatFromInt((word >> @as(u5, @intCast(nib_i * 4))) & 0xF);
                    w_row[base_k + w_off * 8 + nib_i] = q * s_val + b_val;
                }
            }
        }
        for (0..M) |m| {
            const xr = x_f[m * K ..][0..K];
            var v_acc: Vec8 = @splat(0.0);
            var v_abs: Vec8 = @splat(0.0);
            var k: usize = 0;
            while (k < K) : (k += 8) {
                const xv: Vec8 = xr[k..][0..8].*;
                const wv: Vec8 = w_row[k..][0..8].*;
                v_acc = @mulAdd(Vec8, xv, wv, v_acc);
                v_abs += @abs(xv * wv);
            }
            out[m * N + n] = qs.f32ToBf16(@reduce(.Add, v_acc));
            floors[m * N + n] = @floatCast(floor_coeff * @as(f64, @reduce(.Add, v_abs)));
        }
    }
}

test "gpu: fresh-process first plain PipelineCache.getOrCompileBundle hits AOT with zero runtime compiles (#1644)" {
    if (comptime !qs.precompiled_catalog.precompile_enabled) return error.SkipZigTest;

    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    // Runs as Test #1 before any `precompiled_catalog.compileUnit*` call in this process,
    // simulating an out-of-tree caller invoking `PipelineCache.getOrCompileBundle` directly.
    const copy_src = qs.metal_units.get(.kg_ops_copy).source;
    const rt_mark = ctx.dev.markRuntimeCompiles();
    _ = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = "qs_embed_take_bf16",
        .msl_source = copy_src,
        .math_mode = .precise,
    });
    try std.testing.expectEqual(
        @as(u64, 0),
        try ctx.dev.runtimeCompileCountForName(rt_mark, "qs_embed_take_bf16"),
    );
    const mc = qs.backend.metal.c;
    const dev_lv = qs.backend.effectiveMetalLangVer(ctx.dev.info.api_version);
    try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_library_is_precompiled, .{
        ctx.dev.raw,
        copy_src.ptr,
        copy_src.len,
        dev_lv,
        @intFromEnum(qs.MathMode.precise),
    }));
}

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

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_3101 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    // 32x32x32 FP16 -> FP32 NAX matmul2d with seeded asymmetric A and B (transposing either changes C).
    // Raw inline MPP kernel binds `dextents<int, 2>(32, 32)` packed row-major, so `.packed_no_contract`.
    const d32 = try case.dimsAllow(.{ .M = 32, .K = 32, .N = 32 }, .{ .equal = &.{ .{ .M, .K }, .{ .M, .N }, .{ .K, .N } } });
    const A = try case.input("A", .float16, &.{ d32.M, d32.K }, .{ .layout = .packed_no_contract });
    const B = try case.input("B", .float16, &.{ d32.K, d32.N }, .{ .layout = .packed_no_contract });
    const C = try case.output("C", .float32, &.{ d32.M, d32.N }, .{ .layout = .packed_no_contract });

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
    try enc.setTensor(A.tensor, 0);
    try enc.setTensor(B.tensor, 1);
    try enc.setTensor(C.tensor, 2);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 128, 1, 1 });
    enc.end();
    _ = try cb.commitAndWait();
    std.debug.print("[quicksilver] Native Metal 4.0 NAX matmul2d 32x32x32 PASS\n", .{});

    const a_h = try A.logical(f16);
    const b_h = try B.logical(f16);
    var c_ref: [32 * 32]f32 = undefined;
    var c_floors: [32 * 32]f32 = undefined;
    for (0..32) |r| {
        for (0..32) |c_idx| {
            var acc: f64 = 0.0;
            var abs_sum: f64 = 0.0;
            for (0..32) |k| {
                const term = @as(f64, @floatCast(a_h[r * 32 + k])) * @as(f64, @floatCast(b_h[k * 32 + c_idx]));
                acc += term;
                abs_sum += @abs(term);
            }
            c_ref[r * 32 + c_idx] = @floatCast(acc);
            c_floors[r * 32 + c_idx] = test_operands.dotFloor(32, abs_sum);
        }
    }
    try C.expectF32Floors(&c_ref, &c_floors, 0.0);

    // Also verify high-M auto-dispatched NAX BF16 GEMM (`M=80, K=256, N=96` — both full 64x64 and edge tiles!).
    const dn = try case.dims(.{ .M = 80, .K = 256, .N = 96 });
    const X = try case.input("X", .bfloat16, &.{ dn.M, dn.K }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .x, .fast_nax_mlx) });
    const W = try case.input("W", .bfloat16, &.{ dn.N, dn.K }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .w, .fast_nax_mlx) });
    const Y1 = try case.output("Y1", .bfloat16, &.{ dn.M, dn.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .fast_nax_mlx) });
    const Y2 = try case.output("Y2", .bfloat16, &.{ dn.M, dn.N }, .{ .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .fast_nax_mlx) });
    for ([_]*test_operands.Operand{ Y1, Y2 }) |dst| {
        var cb_n = try ctx.beginCommandBuffer(true);
        var enc_n = try cb_n.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc_n, X.tensor, W.tensor, dst.tensor, .fast_lossless);
        enc_n.end();
        _ = try cb_n.commitAndWait();
    }
    try Y1.expectSameAs(u16, Y2);

    const M_nax: usize = @intCast(dn.M);
    const K_nax: usize = @intCast(dn.K);
    const N_nax: usize = @intCast(dn.N);
    const xs = try X.logical(u16);
    const ws = try W.logical(u16);
    const ref_y = try std.testing.allocator.alloc(u16, M_nax * N_nax);
    defer std.testing.allocator.free(ref_y);
    const y_floors = try std.testing.allocator.alloc(f32, M_nax * N_nax);
    defer std.testing.allocator.free(y_floors);
    for (0..M_nax) |m| {
        for (0..N_nax) |n| {
            var acc: f64 = 0.0;
            var abs_sum: f64 = 0.0;
            for (0..K_nax) |k| {
                const term = @as(f64, qs.bf16ToF32(xs[m * K_nax + k])) *
                    @as(f64, qs.bf16ToF32(ws[n * K_nax + k]));
                acc += term;
                abs_sum += @abs(term);
            }
            ref_y[m * N_nax + n] = qs.f32ToBf16(@floatCast(acc));
            y_floors[m * N_nax + n] = test_operands.dotFloor(K_nax, abs_sum);
        }
    }
    try Y1.expectBf16Floors(ref_y, y_floors, test_operands.BF16_1ULP_REL);
    try Y2.expectBf16Floors(ref_y, y_floors, test_operands.BF16_1ULP_REL);
    try case.finish();
}

test "gpu: NAX bf16->fp32 accumulator boundary exactness (+-2^24)" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "NAX bf16->fp32 accumulator boundary");

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_3201 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    // Drive FP32 accumulator right to +-2^24 (16,777,216) using exact BF16 integers across K=4096 on
    // row 0..3 x col 0, AND vary A across row tiles (m >= 4) and B across columns (n >= 1) using exact
    // powers-of-2 / small integers so every (m, n) is 0-ULP exact while pinning A m_off and B n_off
    // on the `.thin` NAX path (`M <= 64, N <= 64`, two 32-row and two 32-col tiles).
    const d = try case.dims(.{ .M = 60, .N = 64, .K = 4096 });
    const M: usize = @intCast(d.M);
    const N: usize = @intCast(d.N);
    const K: usize = @intCast(d.K);

    const a_host = try std.testing.allocator.alloc(u16, M * K);
    defer std.testing.allocator.free(a_host);
    const b_host = try std.testing.allocator.alloc(u16, N * K);
    defer std.testing.allocator.free(b_host);

    const bf_64 = qs.f32ToBf16(64.0);
    const bf_neg64 = qs.f32ToBf16(-64.0);
    const bf_1 = qs.f32ToBf16(1.0);
    const bf_0 = qs.f32ToBf16(0.0);
    const row_scales = [_]f32{ 1.0, -2.0, 4.0, -8.0, 16.0, -32.0, 3.0, -5.0 };
    const col_scales = [_]f32{ 64.0, -32.0, 16.0, -8.0, 4.0, -2.0, 1.0, 32.0 };

    // Per-row constant sums over K=4096:
    // - m=0..3: exact +-2^24, cancellation 4160, exact 4096 (when paired with col 0 = 64.0).
    // - m>=4: distinct per-row exact integer value (varies across 32-row tiles!) at every k so
    //         sum_k A[m,k]*B[n,k] is an exact small integer <= 2^24 representable cleanly in FP32.
    var row_sum: [60]f64 = undefined;
    for (0..M) |m| {
        if (m < 4) {
            for (0..K) |k| {
                a_host[m * K + k] = switch (m) {
                    0 => bf_64,
                    1 => bf_neg64,
                    2 => if (k < 2048) bf_64 else if (k < 4095) bf_neg64 else bf_1,
                    else => if (k < 4095) bf_0 else bf_64,
                };
            }
            row_sum[m] = switch (m) {
                0 => 4096.0 * 64.0,
                1 => -4096.0 * 64.0,
                2 => 64.0 + 1.0,
                else => 64.0,
            };
        } else {
            // Vary both the constant value and the active K window across rows and 32-row tiles.
            const tile_factor: f32 = if (m >= 32) -1.0 else 1.0;
            const val: f32 = row_scales[m % row_scales.len] * tile_factor;
            const active_k: usize = 64 + ((m * 19) % 512);
            const bf_v = qs.f32ToBf16(val);
            for (0..K) |k| {
                a_host[m * K + k] = if (k < active_k) bf_v else bf_0;
            }
            row_sum[m] = @as(f64, val) * @as(f64, @floatFromInt(active_k));
        }
    }
    var col_val: [64]f64 = undefined;
    for (0..N) |n| {
        // Col 0 is 64.0 (drives +-2^24 boundary); n >= 1 varies across columns and 32-col tiles.
        const v: f32 = if (n == 0) 64.0 else col_scales[n % col_scales.len] * (if (n >= 32) @as(f32, -1.0) else @as(f32, 1.0));
        col_val[n] = v;
        @memset(b_host[n * K ..][0..K], qs.f32ToBf16(v));
    }

    const a = try case.input("a", .bfloat16, &.{ d.M, d.K }, .{
        .layout = LS.fromContract(qs.mlx_nax_gemm.bf16_gemm_mlx_nax_contract, .x, .thin),
        .set = .{ .literal_u16 = a_host },
    });
    const b = try case.input("b", .bfloat16, &.{ d.N, d.K }, .{
        .layout = LS.fromContract(qs.mlx_nax_gemm.bf16_gemm_mlx_nax_contract, .w, .thin),
        .set = .{ .literal_u16 = b_host },
    });
    const y = try case.output("y", .bfloat16, &.{ d.M, d.N }, .{
        .layout = LS.fromContract(qs.mlx_nax_gemm.bf16_gemm_mlx_nax_contract, .y, .thin),
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.mlx_nax_gemm.bf16GemmMlxNax(ctx.dev, &ctx.pipelines, &enc, a.tensor, b.tensor, y.tensor, null, true, .fast_lossless);
    enc.end();
    _ = try cb.commitAndWait();

    const ref_y = try std.testing.allocator.alloc(u16, M * N);
    defer std.testing.allocator.free(ref_y);
    for (0..M) |m| {
        for (0..N) |n| {
            ref_y[m * N + n] = qs.f32ToBf16(@floatCast(row_sum[m] * col_val[n]));
        }
    }
    try std.testing.expectEqual(qs.f32ToBf16(16_777_216.0), ref_y[0 * N + 0]);
    try std.testing.expectEqual(qs.f32ToBf16(-16_777_216.0), ref_y[1 * N + 0]);
    try std.testing.expectEqual(qs.f32ToBf16(4160.0), ref_y[2 * N + 0]);
    try std.testing.expectEqual(qs.f32ToBf16(4096.0), ref_y[3 * N + 0]);
    try y.expectEqual(u16, ref_y);
    try case.finish();
}

test "gpu: NAX int8->int32 Q4-G64 accumulator boundary" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "NAX int8->int32 Q4-G64 accumulator boundary");

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_3301 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    // Large enough to trigger `qmm_int_nax` (M >= 32, 2*tiles >= 3*cores on M5 Ultra: M=520 -> tiles_m=9,
    // N=1024 -> tiles_n=16, 144 tiles).
    const d = try case.dims(.{ .M = 520, .N = 1024, .K = 512, .KW = 64, .NG = 8 });
    const M: u32 = @intCast(d.M);
    const N: u32 = @intCast(d.N);
    const K: u32 = @intCast(d.K);
    const ng64: u32 = @intCast(d.NG);
    const k_words: u32 = @intCast(d.KW);

    var rng = test_operands.Rng.init(0x55AA_1234_9876_CAFE);
    const x_host = try std.testing.allocator.alloc(u16, M * K);
    defer std.testing.allocator.free(x_host);
    for (0..M) |m| {
        for (0..K) |k| {
            // Row 0 stresses max positive saturation (`+127.0` * `q=15`), others seeded in `[-2, 2]`.
            x_host[m * K + k] = if (m == 0) qs.f32ToBf16(127.0) else qs.f32ToBf16(rng.nextUnitF32() * 2.0);
        }
    }
    const wq_host = try std.testing.allocator.alloc(u32, N * k_words);
    defer std.testing.allocator.free(wq_host);
    for (0..N) |n| {
        for (0..k_words) |kw| {
            wq_host[n * k_words + kw] = if (n == 0) 0xFFFF_FFFF else @truncate(rng.nextU64());
        }
    }
    const sc_host = try std.testing.allocator.alloc(u16, N * ng64);
    defer std.testing.allocator.free(sc_host);
    const bi_host = try std.testing.allocator.alloc(u16, N * ng64);
    defer std.testing.allocator.free(bi_host);
    for (0..N) |n| {
        for (0..ng64) |g| {
            sc_host[n * ng64 + g] = if (n == 0) qs.f32ToBf16(1.0) else qs.f32ToBf16(0.01 + (rng.nextUnitF32() + 1.0) * 0.12);
            bi_host[n * ng64 + g] = if (n == 0) qs.f32ToBf16(0.0) else qs.f32ToBf16(rng.nextUnitF32() * 0.5);
        }
    }

    const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .x, .mlx_qmm),
        .set = .{ .literal_u16 = x_host },
    });
    const w_q = try case.input("w_q", .uint32, &.{ d.N, d.KW }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .w_q, .mlx_qmm),
        .set = .{ .literal_u32 = wq_host },
    });
    const scales = try case.input("scales", .bfloat16, &.{ d.N, d.NG }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .scales, .mlx_qmm),
        .set = .{ .literal_u16 = sc_host },
    });
    const biases = try case.input("biases", .bfloat16, &.{ d.N, d.NG }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .biases, .mlx_qmm),
        .set = .{ .literal_u16 = bi_host },
    });
    const y_int8 = try case.output("y_int8", .bfloat16, &.{ d.M, d.N }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .y, .mlx_qmm),
    });
    const y_bf16 = try case.output("y_bf16", .bfloat16, &.{ d.M, d.N }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .y, .mlx_qmm),
    });
    const y_fast = try case.output("y_fast", .bfloat16, &.{ d.M, d.N }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .y, .mlx_qmm),
    });
    const scratch_bytes = qs.mlx_nax_qmm.scratchBytesNeededWithMode(ctx.dev, M, N, K, 4, x.tensor.byteOffset(), w_q.tensor.byteOffset(), scales.tensor.byteOffset(), .int8_auto);
    const scratch = try case.scratch("scratch", .uint8, &.{@intCast(@max(scratch_bytes, 4096))}, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .scratch, .mlx_qmm),
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.mlx_nax_qmm.q4G64Mlx(ctx.dev, &ctx.pipelines, &enc, x.tensor, w_q.tensor, scales.tensor, biases.tensor, y_int8.tensor, M, N, K, scratch.tensor, .int8_auto, .fast_lossless);
    enc.end();
    _ = try cb.commitAndWait();

    // Compute independent host CPU references + analytical floors (both INT8 and BF16 activations) over ALL M*N elements.
    const ref_int8 = try std.testing.allocator.alloc(u16, M * N);
    defer std.testing.allocator.free(ref_int8);
    const fl_int8 = try std.testing.allocator.alloc(f32, M * N);
    defer std.testing.allocator.free(fl_int8);
    try hostRefQ4G64(std.testing.allocator, x_host, wq_host, sc_host, bi_host, ref_int8, fl_int8, M, N, K, true);
    const ref_bf16 = try std.testing.allocator.alloc(u16, M * N);
    defer std.testing.allocator.free(ref_bf16);
    const fl_bf16 = try std.testing.allocator.alloc(f32, M * N);
    defer std.testing.allocator.free(fl_bf16);
    try hostRefQ4G64(std.testing.allocator, x_host, wq_host, sc_host, bi_host, ref_bf16, fl_bf16, M, N, K, false);

    // Boundary check: row 0 x col 0 = 512 * (127 * 15) = 975,360 (exact, zero INT32 saturation/truncation),
    // plus full-matrix parity across all 520 * 1024 outputs (kills scales + y_col * K_g -> scales).
    try std.testing.expectEqual(qs.f32ToBf16(975_360.0), (try y_int8.logical(u16))[0]);
    try y_int8.expectBf16Floors(ref_int8, fl_int8, test_operands.BF16_2ULP_REL);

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
    try std.testing.expectEqual(@as(usize, 0), qs.mlx_nax_qmm.scratchBytesNeeded(ctx.dev, M, N, K, 4, x.tensor.byteOffset(), w_q.tensor.byteOffset(), scales.tensor.byteOffset()));
    var cb_bf16 = try ctx.beginCommandBuffer(true);
    var enc_bf16 = try cb_bf16.beginCompute();
    try qs.ops.q4G64GemmWithScratch(ctx.dev, &served_cache, &enc_bf16, x.tensor, w_q.tensor, scales.tensor, biases.tensor, y_bf16.tensor, null, .mlx);
    enc_bf16.end();
    _ = try cb_bf16.commitAndWait();
    try std.testing.expect(served_cache.map.contains(staged_key));
    try std.testing.expect(!served_cache.map.contains(int8_key));
    try std.testing.expect(!served_cache.map.contains(int8_q_key));
    try std.testing.expectEqual(qs.f32ToBf16(975_360.0), (try y_bf16.logical(u16))[0]);
    try y_bf16.expectBf16Floors(ref_bf16, fl_bf16, test_operands.BF16_2ULP_REL);

    // Same guarantee under `.fast_lossless` (`ops.q4G64GemmWithScratch` fast path; MM-2b Site 5 compiles `.precise`).
    var fast_cache = qs.PipelineCache.init(std.testing.allocator);
    defer fast_cache.deinit();
    const fast_qmm_mode = qs.mlx_nax_qmm.bundle("qs_q4_g64_mlx_qmm_t_nax_staged_bf16", .fast_lossless, .native).math_mode;
    const staged_fast_key = qs.PipelineCache.hashStaticKey(
        ctx.dev.vt.kind,
        .msl,
        qs.mlx_nax_qmm.SOURCE,
        "qs_q4_g64_mlx_qmm_t_nax_staged_bf16",
        fast_qmm_mode,
    );
    const int8_fast_key = qs.PipelineCache.hashStaticKey(
        ctx.dev.vt.kind,
        .msl,
        qs.mlx_nax_qmm.SOURCE,
        "qs_q4_g64_mlx_qmm_t_int_nax_bf16",
        fast_qmm_mode,
    );
    var cb_fast = try ctx.beginCommandBuffer(true);
    var enc_fast = try cb_fast.beginCompute();
    try qs.ops.q4G64GemmWithScratch(ctx.dev, &fast_cache, &enc_fast, x.tensor, w_q.tensor, scales.tensor, biases.tensor, y_fast.tensor, null, .fast_lossless);
    enc_fast.end();
    _ = try cb_fast.commitAndWait();
    try std.testing.expect(fast_cache.map.contains(staged_fast_key));
    try std.testing.expect(!fast_cache.map.contains(int8_fast_key));
    try std.testing.expectEqual(qs.f32ToBf16(975_360.0), (try y_fast.logical(u16))[0]);
    try y_fast.expectBf16Floors(ref_bf16, fl_bf16, test_operands.BF16_2ULP_REL);
    try case.finish();
}

test "gpu 35: Wave 22 BM=128 WM=8 Q4-G64 INT8 NAX 0-ULP parity & 4 KiB MedConstRing roundtrip" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();

    if (try checkOptionalNaxSection(ctx.dev.info, "Wave 22 BM=128 WM=8 Q4-G64 INT8 NAX")) {
        var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_3401 });
        defer case.deinit();
        const LS = test_operands.LayoutSpec;

        // Verify 0-ULP bit-for-bit parity between BM=64 (WM=4) and BM=128 (WM=8) AND independent
        // host Q4-G64 INT8 reference on aligned (M=256, 64) and unaligned edge (M=133, 193) shapes
        // at N=10240 (tiles_n=160, triggers BM=128).
        const dw = try case.dims(.{ .N = 10240, .K = 256, .KW = 32, .NG = 4 });
        const N: u32 = @intCast(dw.N);
        const K: u32 = @intCast(dw.K);

        var sc_rng = test_operands.Rng.init(0x22AA_9988_7766_5544);
        const sc_host = try std.testing.allocator.alloc(u16, @intCast(dw.N * dw.NG));
        defer std.testing.allocator.free(sc_host);
        for (sc_host) |*v| v.* = qs.f32ToBf16(0.01 + (sc_rng.nextUnitF32() + 1.0) * 0.12);
        const w_q = try case.input("w_q", .uint32, &.{ dw.N, dw.KW }, .{
            .layout = LS.fromContract(qs.mlx_nax_qmm.q4_g64_mlx_contract, .w_q, .qmm_int_nax),
        });
        const scales = try case.input("scales", .bfloat16, &.{ dw.N, dw.NG }, .{
            .layout = LS.fromContract(qs.mlx_nax_qmm.q4_g64_mlx_contract, .scales, .qmm_int_nax),
            .set = .{ .literal_u16 = sc_host },
        });
        const biases = try case.input("biases", .bfloat16, &.{ dw.N, dw.NG }, .{
            .layout = LS.fromContract(qs.mlx_nax_qmm.q4_g64_mlx_contract, .biases, .qmm_int_nax),
        });
        const wq_s = try w_q.logical(u32);
        const sc_s = try scales.logical(u16);
        const bi_s = try biases.logical(u16);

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

        const order: qs.MathOrder = .fast_lossless;
        const math_mode: qs.MathMode = qs.mlx_nax_qmm.bundle("qs_q4_g64_mlx_qmm_t_int_nax_bf16", order, .native).math_mode;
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

        const m_specs = [_]struct { m: u32, xn: []const u8, y64n: []const u8, y128n: []const u8, yan: []const u8, sn: []const u8 }{
            .{ .m = 256, .xn = "x256", .y64n = "y64_256", .y128n = "y128_256", .yan = "ya_256", .sn = "sc256" },
            .{ .m = 133, .xn = "x133", .y64n = "y64_133", .y128n = "y128_133", .yan = "ya_133", .sn = "sc133" },
            .{ .m = 193, .xn = "x193", .y64n = "y64_193", .y128n = "y128_193", .yan = "ya_193", .sn = "sc193" },
            .{ .m = 64, .xn = "x64", .y64n = "y64_64", .y128n = "y128_64", .yan = "ya_64", .sn = "sc64" },
        };
        for (m_specs) |ms| {
            const M = ms.m;
            if (M == K) {
                _ = try case.dimsAllow(.{ .M = @as(i32, @intCast(M)), .K = dw.K }, .{ .equal = &.{.{ .M, .K }} });
            } else {
                _ = try case.dims(.{ .M = @as(i32, @intCast(M)), .K = dw.K });
            }
            const x = try case.input(ms.xn, .bfloat16, &.{ @intCast(M), dw.K }, .{
                .layout = LS.fromContract(qs.mlx_nax_qmm.q4_g64_mlx_contract, .x, .qmm_int_nax),
            });
            const y64 = try case.output(ms.y64n, .bfloat16, &.{ @intCast(M), dw.N }, .{
                .layout = LS.fromContract(qs.mlx_nax_qmm.q4_g64_mlx_contract, .y, .qmm_int_nax),
            });
            const y128 = try case.output(ms.y128n, .bfloat16, &.{ @intCast(M), dw.N }, .{
                .layout = LS.fromContract(qs.mlx_nax_qmm.q4_g64_mlx_contract, .y, .qmm_int_nax),
            });
            const sb = qs.mlx_nax_qmm.scratchBytesNeededWithMode(ctx.dev, M, N, K, 4, x.tensor.byteOffset(), w_q.tensor.byteOffset(), scales.tensor.byteOffset(), .int8_auto);
            const scratch = try case.scratch(ms.sn, .uint8, &.{@intCast(@max(sb, 4096))}, .{
                .layout = LS.fromContract(qs.mlx_nax_qmm.q4_g64_mlx_contract, .scratch, .qmm_int_nax),
            });

            {
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.mlx_nax_qmm.q4G64Mlx(ctx.dev, &bm64_cache, &enc, x.tensor, w_q.tensor, scales.tensor, biases.tensor, y64.tensor, M, N, K, scratch.tensor, .int8_bm64, order);
                enc.end();
                _ = try cb.commitAndWait();
            }
            try std.testing.expect(bm64_cache.map.contains(bm64_key));
            try std.testing.expect(!bm64_cache.map.contains(bm128_key));
            {
                const cache128 = if (M < 128) &bm128_lo_cache else &bm128_cache;
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.mlx_nax_qmm.q4G64Mlx(ctx.dev, cache128, &enc, x.tensor, w_q.tensor, scales.tensor, biases.tensor, y128.tensor, M, N, K, scratch.tensor, .int8_bm128, order);
                enc.end();
                _ = try cb.commitAndWait();
                try std.testing.expect(cache128.map.contains(bm128_key));
                try std.testing.expect(!cache128.map.contains(bm64_key));
            }
            try y64.expectSameAs(u16, y128);

            // Independent host Q4-G64 INT8 reference + analytical floors over EVERY element (kills self-oracle mutants).
            const ref_y = try std.testing.allocator.alloc(u16, M * N);
            defer std.testing.allocator.free(ref_y);
            const fl_y = try std.testing.allocator.alloc(f32, M * N);
            defer std.testing.allocator.free(fl_y);
            try hostRefQ4G64(std.testing.allocator, try x.logical(u16), wq_s, sc_s, bi_s, ref_y, fl_y, M, N, K, true);
            try y64.expectBf16Floors(ref_y, fl_y, test_operands.BF16_2ULP_REL);
            try y128.expectBf16Floors(ref_y, fl_y, test_operands.BF16_2ULP_REL);

            if (M == 256 or M == 64) {
                const y_auto = try case.output(ms.yan, .bfloat16, &.{ @intCast(M), dw.N }, .{
                    .layout = LS.fromContract(qs.mlx_nax_qmm.q4_g64_mlx_contract, .y, .qmm_int_nax),
                });
                const auto_cache = if (M >= 128) &auto_hi_cache else &auto_lo_cache;
                var cb = try ctx.beginCommandBuffer(true);
                var enc = try cb.beginCompute();
                try qs.mlx_nax_qmm.q4G64Mlx(ctx.dev, auto_cache, &enc, x.tensor, w_q.tensor, scales.tensor, biases.tensor, y_auto.tensor, M, N, K, scratch.tensor, .int8_auto, order);
                enc.end();
                _ = try cb.commitAndWait();
                if (M >= 128) {
                    try std.testing.expect(auto_cache.map.contains(bm128_key));
                    try std.testing.expect(!auto_cache.map.contains(bm64_key));
                } else {
                    try std.testing.expect(auto_cache.map.contains(bm64_key));
                    try std.testing.expect(!auto_cache.map.contains(bm128_key));
                }
                try y64.expectSameAs(u16, y_auto);
                try y_auto.expectBf16Floors(ref_y, fl_y, test_operands.BF16_2ULP_REL);
            }
        }
        try case.finish();
    }
}

test "gpu 36: Wave 23 MathOrder.fast_lossless NAX QMM/GEMM/SDPA repeat determinism & accuracy" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "Wave 23 MathOrder.fast_lossless NAX QMM/GEMM/SDPA");

    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_3501 });
    defer case.deinit();
    const LS = test_operands.LayoutSpec;

    // 1. Q4-G64 NAX QMM (`qmm_nax_staged`, M=128, N=8192, K=256)
    const dq = try case.dims(.{ .M = 128, .N = 8192, .K = 256, .KW = 32, .NG = 4 });
    const M: u32 = @intCast(dq.M);
    const N: u32 = @intCast(dq.N);
    const K: u32 = @intCast(dq.K);
    var qsc_rng = test_operands.Rng.init(0x23FF_1122_3344_5566);
    const qsc_host = try std.testing.allocator.alloc(u16, @intCast(dq.N * dq.NG));
    defer std.testing.allocator.free(qsc_host);
    for (qsc_host) |*v| v.* = qs.f32ToBf16(0.01 + (qsc_rng.nextUnitF32() + 1.0) * 0.12);
    const x = try case.input("q_x", .bfloat16, &.{ dq.M, dq.K }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .x, .mlx_qmm),
    });
    const w_q = try case.input("q_wq", .uint32, &.{ dq.N, dq.KW }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .w_q, .mlx_qmm),
    });
    const scales = try case.input("q_sc", .bfloat16, &.{ dq.N, dq.NG }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .scales, .mlx_qmm),
        .set = .{ .literal_u16 = qsc_host },
    });
    const biases = try case.input("q_bi", .bfloat16, &.{ dq.N, dq.NG }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .biases, .mlx_qmm),
    });
    const y_mlx = try case.output("q_ymlx", .bfloat16, &.{ dq.M, dq.N }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .y, .mlx_qmm),
    });
    const y_fast1 = try case.output("q_yf1", .bfloat16, &.{ dq.M, dq.N }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .y, .mlx_qmm),
    });
    const y_fast2 = try case.output("q_yf2", .bfloat16, &.{ dq.M, dq.N }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .y, .mlx_qmm),
    });
    const sb = qs.mlx_nax_qmm.scratchBytesNeeded(ctx.dev, M, N, K, 4, x.tensor.byteOffset(), w_q.tensor.byteOffset(), scales.tensor.byteOffset());
    const scratch = try case.scratch("q_scr", .uint8, &.{@intCast(@max(sb, 4096))}, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .scratch, .mlx_qmm),
    });

    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x.tensor, w_q.tensor, scales.tensor, biases.tensor, y_mlx.tensor, scratch.tensor, .mlx);
        enc.end();
        _ = try cb.commitAndWait();
    }
    for ([_]*test_operands.Operand{ y_fast1, y_fast2 }) |yo| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.q4G64GemmWithScratch(ctx.dev, &ctx.pipelines, &enc, x.tensor, w_q.tensor, scales.tensor, biases.tensor, yo.tensor, scratch.tensor, .fast_lossless);
        enc.end();
        _ = try cb.commitAndWait();
    }
    try y_fast1.expectSameAs(u16, y_fast2);
    // Independent CPU reference + analytical floors over EVERY element (kills self-oracle scales + y_col * K_g -> scales).
    const ref_qmm = try std.testing.allocator.alloc(u16, M * N);
    defer std.testing.allocator.free(ref_qmm);
    const fl_qmm = try std.testing.allocator.alloc(f32, M * N);
    defer std.testing.allocator.free(fl_qmm);
    try hostRefQ4G64(std.testing.allocator, try x.logical(u16), try w_q.logical(u32), try scales.logical(u16), try biases.logical(u16), ref_qmm, fl_qmm, M, N, K, false);
    try y_mlx.expectBf16Floors(ref_qmm, fl_qmm, test_operands.BF16_2ULP_REL);
    try y_fast1.expectBf16Floors(ref_qmm, fl_qmm, test_operands.BF16_2ULP_REL);
    try y_fast2.expectBf16Floors(ref_qmm, fl_qmm, test_operands.BF16_2ULP_REL);
    for (try y_mlx.logical(u16), try y_fast1.logical(u16)) |rb, fb| {
        const rv = qs.bf16ToF32(rb);
        const diff = @abs(rv - qs.bf16ToF32(fb));
        try std.testing.expect(diff <= @max(@as(f32, 0.125), 0.01 * @abs(rv)));
    }

    // 2. BF16 NAX GEMM (`M=64, N=128, K=256`, `.fast` vs `.precise` + independent CPU ref with dotFloor)
    const dg = try case.dims(.{ .M = 64, .N = 128, .K = 256 });
    const gx = try case.input("g_x", .bfloat16, &.{ dg.M, dg.K }, .{
        .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .x, .fast_nax_mlx),
    });
    const gw = try case.input("g_w", .bfloat16, &.{ dg.N, dg.K }, .{
        .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .w, .fast_nax_mlx),
    });
    const gy_mlx = try case.output("g_ymlx", .bfloat16, &.{ dg.M, dg.N }, .{
        .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .fast_nax_mlx),
    });
    const gy_f1 = try case.output("g_yf1", .bfloat16, &.{ dg.M, dg.N }, .{
        .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .fast_nax_mlx),
    });
    const gy_f2 = try case.output("g_yf2", .bfloat16, &.{ dg.M, dg.N }, .{
        .layout = LS.fromContract(qs.ops.bf16_gemm_nt_contract, .y, .fast_nax_mlx),
    });
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, gx.tensor, gw.tensor, gy_mlx.tensor, .mlx);
        enc.end();
        _ = try cb.commitAndWait();
    }
    for ([_]*test_operands.Operand{ gy_f1, gy_f2 }) |yo| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.ops.bf16GemmNt(ctx.dev, &ctx.pipelines, &enc, gx.tensor, gw.tensor, yo.tensor, .fast_lossless);
        enc.end();
        _ = try cb.commitAndWait();
    }
    try gy_f1.expectSameAs(u16, gy_f2);
    const gx_l = try gx.logical(u16);
    const gw_l = try gw.logical(u16);
    const ref_gemm = try std.testing.allocator.alloc(u16, 64 * 128);
    defer std.testing.allocator.free(ref_gemm);
    const fl_gemm = try std.testing.allocator.alloc(f32, 64 * 128);
    defer std.testing.allocator.free(fl_gemm);
    for (0..64) |m| {
        for (0..128) |n| {
            var acc: f64 = 0.0;
            var abs_sum: f64 = 0.0;
            for (0..256) |k| {
                const term = @as(f64, qs.bf16ToF32(gx_l[m * 256 + k])) * @as(f64, qs.bf16ToF32(gw_l[n * 256 + k]));
                acc += term;
                abs_sum += @abs(term);
            }
            ref_gemm[m * 128 + n] = qs.f32ToBf16(@floatCast(acc));
            fl_gemm[m * 128 + n] = test_operands.dotFloor(256, abs_sum);
        }
    }
    try gy_mlx.expectBf16Floors(ref_gemm, fl_gemm, test_operands.BF16_1ULP_REL);
    try gy_f1.expectBf16Floors(ref_gemm, fl_gemm, test_operands.BF16_1ULP_REL);
    try gy_f2.expectBf16Floors(ref_gemm, fl_gemm, test_operands.BF16_1ULP_REL);
    for (try gy_mlx.logical(u16), try gy_f1.logical(u16)) |rb, fb| {
        const rv = qs.bf16ToF32(rb);
        const diff = @abs(rv - qs.bf16ToF32(fb));
        try std.testing.expect(diff <= @max(@as(f32, 0.125), 0.01 * @abs(rv)));
    }

    // 3. Full NAX Flash SDPA (`B=2, HQ=6, HKV=3, SQ=64, SK=72, D=128` causal, `.fast` vs `.precise` + CPU ref)
    const ds = try case.dims(.{ .B = 2, .HQ = 6, .HKV = 3, .SQ = 64, .SK = 72, .D = 128 });
    const sB: usize = @intCast(ds.B);
    const sHQ: usize = @intCast(ds.HQ);
    const sHKV: usize = @intCast(ds.HKV);
    const sSQ: usize = @intCast(ds.SQ);
    const sSK: usize = @intCast(ds.SK);
    const sD: usize = @intCast(ds.D);
    const sq = try case.input("s_q", .bfloat16, &.{ ds.B, ds.HQ, ds.SQ, ds.D }, .{
        .layout = LS.fromContract(qs.mlx_nax_sdpa.full_sdpa_nax_contract, .q, .metal_nax),
    });
    const sk = try case.input("s_k", .bfloat16, &.{ ds.B, ds.HKV, ds.SK, ds.D }, .{
        .layout = LS.fromContract(qs.mlx_nax_sdpa.full_sdpa_nax_contract, .k, .metal_nax),
    });
    const sv = try case.input("s_v", .bfloat16, &.{ ds.B, ds.HKV, ds.SK, ds.D }, .{
        .layout = LS.fromContract(qs.mlx_nax_sdpa.full_sdpa_nax_contract, .v, .metal_nax),
    });
    const so_mlx = try case.output("s_omlx", .bfloat16, &.{ ds.B, ds.HQ, ds.SQ, ds.D }, .{
        .layout = LS.fromContract(qs.mlx_nax_sdpa.full_sdpa_nax_contract, .o, .metal_nax),
    });
    const so_f1 = try case.output("s_of1", .bfloat16, &.{ ds.B, ds.HQ, ds.SQ, ds.D }, .{
        .layout = LS.fromContract(qs.mlx_nax_sdpa.full_sdpa_nax_contract, .o, .metal_nax),
    });
    const so_f2 = try case.output("s_of2", .bfloat16, &.{ ds.B, ds.HQ, ds.SQ, ds.D }, .{
        .layout = LS.fromContract(qs.mlx_nax_sdpa.full_sdpa_nax_contract, .o, .metal_nax),
    });
    const sc: f32 = 1.0 / @sqrt(@as(f32, 128.0));
    {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, sq.tensor, sk.tensor, sv.tensor, so_mlx.tensor, sc, true, .mlx);
        enc.end();
        _ = try cb.commitAndWait();
    }
    for ([_]*test_operands.Operand{ so_f1, so_f2 }) |yo| {
        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try qs.mlx_nax_sdpa.fullSdpaMlxNax(ctx.dev, &ctx.pipelines, &enc, sq.tensor, sk.tensor, sv.tensor, yo.tensor, sc, true, .fast_lossless);
        enc.end();
        _ = try cb.commitAndWait();
    }
    try so_f1.expectSameAs(u16, so_f2);

    const sq_l = try sq.logical(u16);
    const sk_l = try sk.logical(u16);
    const sv_l = try sv.logical(u16);
    const ref_sdpa = try std.testing.allocator.alloc(u16, sB * sHQ * sSQ * sD);
    defer std.testing.allocator.free(ref_sdpa);
    try qs.llm_ref.attention(sq_l, sk_l, sv_l, ref_sdpa, sB, sHQ, sHKV, sSQ, sSK, sD, .{
        .scale = sc,
        .causal = true,
        .causal_offset = @intCast(sSK - sSQ),
    });
    const sdpa_floors = try std.testing.allocator.alloc(f32, sB * sHQ * sSQ * sD);
    defer std.testing.allocator.free(sdpa_floors);
    for (0..sB) |bi| {
        for (0..sHQ) |hi| {
            for (0..sSQ) |si| {
                for (0..sD) |dd| {
                    sdpa_floors[((bi * sHQ + hi) * sSQ + si) * sD + dd] = test_operands.denseAttentionFloor(
                        sq_l,
                        sk_l,
                        sv_l,
                        sHQ,
                        sHKV,
                        sSQ,
                        sSK,
                        sD,
                        sc,
                        true,
                        sSK - sSQ,
                        0,
                        bi,
                        hi,
                        si,
                        dd,
                        true,
                    );
                }
            }
        }
    }
    try so_mlx.expectBf16Floors(ref_sdpa, sdpa_floors, test_operands.BF16_2ULP_REL);
    try so_f1.expectBf16Floors(ref_sdpa, sdpa_floors, test_operands.BF16_2ULP_REL);
    try so_f2.expectBf16Floors(ref_sdpa, sdpa_floors, test_operands.BF16_2ULP_REL);
    for (try so_mlx.logical(u16), try so_f1.logical(u16)) |rb, fb| {
        const rv = qs.bf16ToF32(rb);
        const diff = @abs(rv - qs.bf16ToF32(fb));
        try std.testing.expect(diff <= @max(@as(f32, 0.05), 0.01 * @abs(rv)));
    }
    try case.finish();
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

    const hidden = qs.backend.metal.naxHiddenForTest() orelse return error.InvalidEnvValue;
    const expected_nax = !hidden and qs.capability.naxEligible(obs_dev);
    try std.testing.expectEqual(expected_nax, ctx.dev.info.supportsNax());

    if (qs.capability.appleFamily(obs_dev) < 10) {
        try std.testing.expect(!ctx.dev.info.supportsNax());
    }
    if (ctx.dev.info.supportsNax()) {
        try std.testing.expect(ctx.dev.info.apiMajor() >= 4);
        try std.testing.expectEqual(qs.backend.MatrixAccel.apple_nax, ctx.dev.info.matrix_accel);
    }
}

test "gpu: NAX QMM bfloat store 0-ULP RNE rounding on exact power-of-two grid" {
    var ctx = try qs.Context.init(std.testing.allocator);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "NAX QMM bfloat store 0-ULP RNE rounding");

    const LS = test_operands.LayoutSpec;
    var case = try test_operands.Case.init(&ctx, std.testing.allocator, .{ .seed = 0x5d9a_9331 });
    defer case.deinit();

    // Distinct tile-aligned dims (M=64, N=128, K=192 -> 3 G64 groups, 24 u32 words/row)
    // route through `Dtile.store(y, N)` -> `NAXFrag::store` (bfloat16_t store path).
    const d = try case.dims(.{ .M = 64, .N = 128, .K = 192, .KW = 24, .NG = 3 });
    const M: usize = @intCast(d.M);
    const N: usize = @intCast(d.N);
    const K: usize = @intCast(d.K);
    const kw: usize = @intCast(d.KW);
    const ng: usize = @intCast(d.NG);

    // Exact dyadic inputs: x in multiples of 2^-2, scale = 2^-9, bias = 2^-10.
    // Every product is an exact multiple of 2^-12 and the K=192 sum has <= 16 mantissa bits,
    // so the FP32 accumulator is 100% exact (zero accumulation rounding) while BF16 storage
    // must apply round-to-nearest-even rather than truncation.
    const x_grid = [_]f32{ -1.5, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 1.75 };
    var rng = test_operands.Rng.init(0x5d9a_9332);
    const x_host = try std.testing.allocator.alloc(u16, M * K);
    defer std.testing.allocator.free(x_host);
    for (x_host) |*v| v.* = qs.f32ToBf16(x_grid[@intCast(rng.nextU64() & 7)]);

    const wq_host = try std.testing.allocator.alloc(u32, N * kw);
    defer std.testing.allocator.free(wq_host);
    for (wq_host) |*w| w.* = @truncate(rng.nextU64());

    const sc_host = try std.testing.allocator.alloc(u16, N * ng);
    defer std.testing.allocator.free(sc_host);
    const bi_host = try std.testing.allocator.alloc(u16, N * ng);
    defer std.testing.allocator.free(bi_host);
    for (sc_host) |*v| v.* = qs.f32ToBf16(1.0 / 512.0);
    for (bi_host) |*v| v.* = qs.f32ToBf16(1.0 / 1024.0);

    const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .x, .mlx_qmm),
        .set = .{ .literal_u16 = x_host },
    });
    const w_q = try case.input("w_q", .uint32, &.{ d.N, d.KW }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .w_q, .mlx_qmm),
        .set = .{ .literal_u32 = wq_host },
    });
    const scales = try case.input("scales", .bfloat16, &.{ d.N, d.NG }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .scales, .mlx_qmm),
        .set = .{ .literal_u16 = sc_host },
    });
    const biases = try case.input("biases", .bfloat16, &.{ d.N, d.NG }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .biases, .mlx_qmm),
        .set = .{ .literal_u16 = bi_host },
    });
    const y = try case.output("y", .bfloat16, &.{ d.M, d.N }, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .y, .mlx_qmm),
    });
    const sb = qs.mlx_nax_qmm.scratchBytesNeededWithMode(ctx.dev, M, N, K, 4, x.tensor.byteOffset(), w_q.tensor.byteOffset(), scales.tensor.byteOffset(), .bf16);
    const scratch = try case.scratch("scratch", .uint8, &.{@intCast(@max(sb, 4096))}, .{
        .layout = LS.fromContract(qs.ops.q4_g64_gemm_contract, .scratch, .mlx_qmm),
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try qs.mlx_nax_qmm.q4G64Mlx(ctx.dev, &ctx.pipelines, &enc, x.tensor, w_q.tensor, scales.tensor, biases.tensor, y.tensor, M, N, K, scratch.tensor, .bf16, .fast_lossless);
    enc.end();
    _ = try cb.commitAndWait();

    const want = try std.testing.allocator.alloc(u16, M * N);
    defer std.testing.allocator.free(want);
    var rne_vs_trunc_diffs: usize = 0;
    for (0..M) |m_i| {
        for (0..N) |n_i| {
            var acc: f32 = 0.0;
            for (0..ng) |g| {
                const sc: f32 = qs.bf16ToF32(sc_host[n_i * ng + g]);
                const bi: f32 = qs.bf16ToF32(bi_host[n_i * ng + g]);
                for (0..64) |k_in| {
                    const k_i = g * 64 + k_in;
                    const word = wq_host[n_i * kw + (k_i >> 3)];
                    const nib: f32 = @floatFromInt((word >> @intCast((k_i & 7) * 4)) & 0xf);
                    const w_val: f32 = nib * sc + bi;
                    acc += qs.bf16ToF32(x_host[m_i * K + k_i]) * w_val;
                }
            }
            const rne_bits = qs.f32ToBf16(acc);
            const trunc_bits: u16 = @truncate(@as(u32, @bitCast(acc)) >> 16);
            if (rne_bits != trunc_bits) rne_vs_trunc_diffs += 1;
            want[m_i * N + n_i] = rne_bits;
        }
    }
    // Guarantee the seeded dyadic grid actually exercises BF16 RNE-vs-truncation rounding.
    try std.testing.expect(rne_vs_trunc_diffs >= 100);
    try y.expectEqual(u16, want);
    try case.finish();
}

test "gpu: mlx_device_info matches quickdevice observation and raw OS sysctls (#296/#303)" {
    const builtin = @import("builtin");
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;

    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();

    const m = quickmlx.mlx;
    const dev_gpu = m.mlx_device_new_type(.gpu, 0);
    defer _ = m.mlx_device_free(dev_gpu);
    var dev_info = m.mlx_device_info_new();
    try std.testing.expect(dev_info.ctx != null);
    defer _ = m.mlx_device_info_free(dev_info);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_device_info_get(&dev_info, dev_gpu));

    // 1. Architecture string: mlx_device_info == Context.deviceArchName == Metal's own `MTLDevice.architecture.name`
    var arch_ptr: [*:0]const u8 = undefined;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_device_info_get_string(&arch_ptr, dev_info, "architecture"));
    const got_arch = std.mem.span(arch_ptr);
    var ctx_arch_buf: [64]u8 = @splat(0);
    const ctx_arch = ctx.deviceArchName(&ctx_arch_buf);
    const cap_arch = ctx.dev.info.observation.archNameSlice();
    try std.testing.expectEqualStrings(cap_arch, ctx_arch);
    try std.testing.expectEqualStrings(cap_arch, got_arch);
    try std.testing.expect(got_arch.len > 0);

    // 2. Device name: mlx_device_info == DeviceInfo.name()
    var name_ptr: [*:0]const u8 = undefined;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_device_info_get_string(&name_ptr, dev_info, "device_name"));
    try std.testing.expectEqualStrings(ctx.dev.info.name(), std.mem.span(name_ptr));

    // 3. Memory size: mlx_device_info == DeviceInfo.memory_size_bytes == raw sysctl("hw.memsize")
    var got_mem: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_device_info_get_size(&got_mem, dev_info, "memory_size"));
    var raw_mem: u64 = 0;
    var raw_mem_len: usize = @sizeOf(u64);
    try std.testing.expectEqual(@as(c_int, 0), std.c.sysctlbyname("hw.memsize", &raw_mem, &raw_mem_len, null, 0));
    try std.testing.expect(raw_mem > 0);
    try std.testing.expectEqual(raw_mem, ctx.dev.info.memory_size_bytes);
    try std.testing.expectEqual(@as(usize, @intCast(raw_mem)), got_mem);

    // 4. Resource limit: mlx_device_info == DeviceInfo.resource_limit == capability.resourceLimit(obs) == raw sysctl("iogpu.rsrc_limit") / 499000
    var got_rsrc: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_device_info_get_size(&got_rsrc, dev_info, "resource_limit"));
    var raw_rsrc: u64 = 0;
    var raw_rsrc_len: usize = @sizeOf(u64);
    const rsrc_rc = std.c.sysctlbyname("iogpu.rsrc_limit", &raw_rsrc, &raw_rsrc_len, null, 0);
    const want_rsrc: usize = if (rsrc_rc == 0 and raw_rsrc > 0) @intCast(raw_rsrc) else qs.capability.DEFAULT_RESOURCE_LIMIT;
    try std.testing.expectEqual(@as(u32, @intCast(want_rsrc)), ctx.dev.info.resource_limit);
    try std.testing.expectEqual(want_rsrc, got_rsrc);

    // 5. Max buffer length & threadgroup memory length match DeviceInfo
    var got_max_buf: usize = 0;
    var got_tg_mem: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_device_info_get_size(&got_max_buf, dev_info, "max_buffer_length"));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_device_info_get_size(&got_tg_mem, dev_info, "max_threadgroup_memory_length"));
    try std.testing.expectEqual(@as(usize, @intCast(ctx.dev.info.max_buffer_bytes)), got_max_buf);
    try std.testing.expectEqual(@as(usize, ctx.dev.info.shared_mem_per_block_bytes), got_tg_mem);
}


/// Host Q2-G64 reference + analytical per-element Higham floors matching `hostRefQ4G64`.
fn hostRefQ2G64(
    allocator: std.mem.Allocator,
    x_bf16: []const u16,
    w_q: []const u32,
    scales: []const u16,
    biases: []const u16,
    out: []u16,
    floors: []f32,
    M: usize,
    N: usize,
    K: usize,
) !void {
    @setRuntimeSafety(false);
    const ng64 = K / 64;
    const k_words = K / 16;
    const floor_coeff: f64 = 2.0 * @as(f64, test_operands.fp32Gamma(K)) + @as(f64, test_operands.BF16_1ULP_REL);

    const w_row = try allocator.alloc(f32, K);
    defer allocator.free(w_row);
    for (0..N) |n| {
        for (0..ng64) |g| {
            const s_val = qs.bf16ToF32(scales[n * ng64 + g]);
            const b_val = qs.bf16ToF32(biases[n * ng64 + g]);
            const base_k = g * 64;
            for (0..4) |w_off| {
                const word = w_q[n * k_words + g * 4 + w_off];
                inline for (0..16) |q_i| {
                    const q: f32 = @floatFromInt((word >> @as(u5, @intCast(q_i * 2))) & 0x3);
                    w_row[base_k + w_off * 16 + q_i] = q * s_val + b_val;
                }
            }
        }
        for (0..M) |m| {
            var acc: f64 = 0.0;
            var abs_sum: f64 = 0.0;
            const xr = x_bf16[m * K ..][0..K];
            for (0..K) |k| {
                const term = @as(f64, qs.bf16ToF32(xr[k])) * @as(f64, w_row[k]);
                acc += term;
                abs_sum += @abs(term);
            }
            out[m * N + n] = qs.f32ToBf16(@floatCast(acc));
            floors[m * N + n] = @floatCast(floor_coeff * abs_sum);
        }
    }
}

test "gpu: #667 quickgroup-nax qs_mlx_nax_qmm all 33 remaining Q4/Q2 kernels vs CPU f64" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "#667 quickgroup-nax qs_mlx_nax_qmm");
    const LS = test_operands.LayoutSpec;
    const qmm = qs.mlx_nax_qmm;
    const dev_class = qmm.detectDeviceClass(ctx.dev);
    const cores = qmm.gpuCoreCount(ctx.dev);

    const QmmSpec = struct {
        bits: u32,
        M: u32,
        N: u32,
        K: u32,
        x_unaligned2: bool,
        mode: qmm.QmmDispatchMode,
        expect_plan: qmm.DispatchPlan,
        expect_split_k_gt1: bool = false,
        expect_copy_x: bool = false,
        seed: u64,
    };

    // SKU-independent N for qmm_int_nax split_k=2: 1.5*cores <= tiles_n <= 2.0*cores with M=35 (tiles_m=1), K=512.
    const int_splitk_tiles_n: u32 = @max(@as(u32, 1), (3 * cores + 1) / 2);
    const int_splitk_N: u32 = int_splitk_tiles_n * 64;

    const specs = [_]QmmSpec{
        // Q4 & Q2 qmv_quad_d64 (edge N=67 non-multiple of 64)
        .{ .bits = 4, .M = 1, .N = 67, .K = 64, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_quad, .seed = 0x0667_5001 },
        .{ .bits = 2, .M = 1, .N = 67, .K = 64, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_quad, .seed = 0x0667_5002 },
        // Q4 & Q2 qmv_general (M=1, K%512!=0, edge N=37)
        .{ .bits = 4, .M = 1, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_general, .seed = 0x0667_5003 },
        .{ .bits = 2, .M = 1, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_general, .seed = 0x0667_5004 },
        // Q4 & Q2 qmv_fast (M=1, K%512==0, edge N=37)
        .{ .bits = 4, .M = 1, .N = 37, .K = 512, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_fast, .seed = 0x0667_5005 },
        .{ .bits = 2, .M = 1, .N = 37, .K = 512, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_fast, .seed = 0x0667_5006 },
        // Q4 qmv_wide_vec nv2,5,6,7 + unaligned u32_nv8
        .{ .bits = 4, .M = 2, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_5007 },
        .{ .bits = 4, .M = 5, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_5008 },
        .{ .bits = 4, .M = 6, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_5009 },
        .{ .bits = 4, .M = 7, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_500A },
        .{ .bits = 4, .M = 5, .N = 37, .K = 192, .x_unaligned2 = true, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_500B },
        // Q2 qmv_wide nv2..nv8 + unaligned u16_nv8
        .{ .bits = 2, .M = 2, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_500C },
        .{ .bits = 2, .M = 3, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_500D },
        .{ .bits = 2, .M = 4, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_500E },
        .{ .bits = 2, .M = 5, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_500F },
        .{ .bits = 2, .M = 6, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_5010 },
        .{ .bits = 2, .M = 7, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_5011 },
        .{ .bits = 2, .M = 8, .N = 37, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_5012 },
        .{ .bits = 2, .M = 5, .N = 37, .K = 192, .x_unaligned2 = true, .mode = .bf16, .expect_plan = .qmv_wide, .seed = 0x0667_5013 },
        // Q4 & Q2 qmm_nax_tgp bm32_aln0, bm32_aln1, bm64_aln0, bm64_aln1
        .{ .bits = 4, .M = 17, .N = 67, .K = 4160, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmm_nax_tgp, .seed = 0x0667_5014 },
        .{ .bits = 4, .M = 17, .N = 64, .K = 4160, .x_unaligned2 = true, .mode = .bf16, .expect_plan = .qmm_nax_tgp, .seed = 0x0667_5015 },
        .{ .bits = 4, .M = 35, .N = 67, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmm_nax_tgp, .seed = 0x0667_5016 },
        .{ .bits = 4, .M = 35, .N = 64, .K = 192, .x_unaligned2 = true, .mode = .bf16, .expect_plan = .qmm_nax_tgp, .seed = 0x0667_5017 },
        .{ .bits = 2, .M = 17, .N = 67, .K = 4160, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmm_nax_tgp, .seed = 0x0667_5018 },
        .{ .bits = 2, .M = 17, .N = 64, .K = 4160, .x_unaligned2 = true, .mode = .bf16, .expect_plan = .qmm_nax_tgp, .seed = 0x0667_5019 },
        .{ .bits = 2, .M = 35, .N = 67, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmm_nax_tgp, .seed = 0x0667_501A },
        .{ .bits = 2, .M = 35, .N = 64, .K = 192, .x_unaligned2 = true, .mode = .bf16, .expect_plan = .qmm_nax_tgp, .seed = 0x0667_501B },
        // Q2 qmm_nax_staged
        .{ .bits = 2, .M = 35, .N = 64, .K = 192, .x_unaligned2 = false, .mode = .bf16, .expect_plan = .qmm_nax_staged, .seed = 0x0667_501C },
        // Q4 & Q2 qmm_splitk_nax + qs_mlx_bf16_copy + qs_mlx_qmm_splitk_accum_bf16_f32
        .{ .bits = 4, .M = 35, .N = 64, .K = 512, .x_unaligned2 = true, .mode = .bf16, .expect_plan = .qmm_splitk_nax, .expect_split_k_gt1 = true, .expect_copy_x = true, .seed = 0x0667_501D },
        .{ .bits = 2, .M = 35, .N = 64, .K = 512, .x_unaligned2 = true, .mode = .bf16, .expect_plan = .qmm_splitk_nax, .expect_split_k_gt1 = true, .expect_copy_x = true, .seed = 0x0667_501E },
        // Q4 qmm_int_nax split-K (qs_q4_g64_mlx_qmm_t_int_nax_splitk_bf16)
        .{ .bits = 4, .M = 35, .N = int_splitk_N, .K = 512, .x_unaligned2 = false, .mode = .int8_auto, .expect_plan = .qmm_int_nax, .expect_split_k_gt1 = true, .seed = 0x0667_501F },
    };

    for (specs) |sp| {
        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = sp.seed });
        defer case.deinit();

        const M: usize = sp.M;
        const N: usize = sp.N;
        const K: usize = sp.K;
        const pack: usize = 32 / sp.bits;
        const KW: usize = K / pack;
        const NG: usize = K / 64;

        const MNK = struct { M: i32, N: i32, K: i32 };
        const mnk: MNK = .{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
        const d = if (sp.M == 1)
            try case.dimsAllow(mnk, .{ .one = &.{.M} })
        else
            try case.dims(mnk);
        const kw_i32: i32 = @intCast(KW);
        const ng_i32: i32 = @intCast(NG);

        const sc_h = try alloc.alloc(u16, N * NG);
        defer alloc.free(sc_h);
        for (sc_h, 0..) |*v, i| v.* = qs.f32ToBf16(0.015 + 0.004 * @as(f32, @floatFromInt(i % 5)));

        const x_pad_len: i32 = @intCast(M * K + (if (sp.x_unaligned2) @as(usize, 1) else @as(usize, 0)));
        const x_op = try case.input("x", .bfloat16, if (sp.x_unaligned2) &.{x_pad_len} else &.{ d.M, d.K }, .{
            .layout = .packed_no_contract,
        });
        var x_ten = x_op.tensor;
        if (sp.x_unaligned2) {
            x_ten = try x_op.tensor.subviewBytes(2, M * K * 2);
            x_ten.ndim = 2;
            x_ten.shape[0] = d.M;
            x_ten.shape[1] = d.K;
            x_ten.strides[0] = d.K;
            x_ten.strides[1] = 1;
        }
        const wq_op = try case.input("wq", .uint32, &.{ d.N, kw_i32 }, .{
            .layout = .packed_no_contract,
        });
        const sc_op = try case.input("sc", .bfloat16, &.{ d.N, ng_i32 }, .{
            .layout = .packed_no_contract,
            .set = .{ .literal_u16 = sc_h },
        });
        const bi_op = try case.input("bi", .bfloat16, &.{ d.N, ng_i32 }, .{
            .layout = .packed_no_contract,
        });
        const y1 = try case.output("y1", .bfloat16, &.{ d.M, d.N }, .{
            .layout = .packed_no_contract,
        });
        const y2 = try case.output("y2", .bfloat16, &.{ d.M, d.N }, .{
            .layout = .packed_no_contract,
        });

        const details = qmm.selectDispatchPlanDetailsWithMode(
            dev_class,
            ctx.dev.info.supportsNax(),
            cores,
            x_ten.byteOffset(),
            wq_op.tensor.byteOffset(),
            sc_op.tensor.byteOffset(),
            sp.M,
            sp.N,
            sp.K,
            sp.bits,
            sp.mode,
        );
        try std.testing.expectEqual(sp.expect_plan, details.plan);
        try std.testing.expectEqual(sp.expect_split_k_gt1, details.split_k > 1);
        try std.testing.expectEqual(sp.expect_copy_x, details.copy_x);

        const sb = qmm.scratchBytesNeededWithMode(
            ctx.dev,
            sp.M,
            sp.N,
            sp.K,
            sp.bits,
            x_ten.byteOffset(),
            wq_op.tensor.byteOffset(),
            sc_op.tensor.byteOffset(),
            sp.mode,
        );
        const scratch_ten: ?qs.Tensor = if (sb > 0) (try case.scratch("scratch", .uint8, &.{@intCast(sb)}, .{
            .layout = LS.packed_no_contract,
        })).tensor else null;

        for ([_]*test_operands.Operand{ y1, y2 }) |dst| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            if (sp.bits == 4) {
                try qmm.q4G64Mlx(ctx.dev, &ctx.pipelines, &enc, x_ten, wq_op.tensor, sc_op.tensor, bi_op.tensor, dst.tensor, sp.M, sp.N, sp.K, scratch_ten, sp.mode, .mlx);
            } else {
                try qmm.q2G64Mlx(ctx.dev, &ctx.pipelines, &enc, x_ten, wq_op.tensor, sc_op.tensor, bi_op.tensor, dst.tensor, sp.M, sp.N, sp.K, scratch_ten, .mlx);
            }
            enc.end();
            _ = try cb.commitAndWait();
        }
        try y1.expectSameAs(u16, y2);

        const xs_full = try x_op.logical(u16);
        const xs = if (sp.x_unaligned2) xs_full[1 .. 1 + M * K] else xs_full;
        const wqs = try wq_op.logical(u32);
        const scs = try sc_op.logical(u16);
        const bis = try bi_op.logical(u16);
        const want = try alloc.alloc(u16, M * N);
        defer alloc.free(want);
        const fl = try alloc.alloc(f32, M * N);
        defer alloc.free(fl);
        if (sp.bits == 4) {
            try hostRefQ4G64(alloc, xs, wqs, scs, bis, want, fl, M, N, K, sp.mode.int8Enabled());
        } else {
            try hostRefQ2G64(alloc, xs, wqs, scs, bis, want, fl, M, N, K);
        }
        try y1.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try y2.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try case.finish();
    }
}


/// Fast SIMD host BF16 GEMM reference (`Y[M, N] = X[M, K] @ W[K, N]` when `!tb` else `X[M, K] @ W[N, K]^T`)
/// with Higham analytical error floors (`2 * gamma_K * sum|x*w|`).
fn hostRefBf16Gemm(
    allocator: std.mem.Allocator,
    x_bf16: []const u16,
    w_bf16: []const u16,
    out: []u16,
    floors: []f32,
    M: usize,
    N: usize,
    K: usize,
    transpose_b: bool,
) !void {
    @setRuntimeSafety(false);
    const Vec8 = @Vector(8, f32);
    const k_pad = ((K + 7) / 8) * 8;
    const floor_coeff: f64 = 2.0 * @as(f64, test_operands.fp32Gamma(K));

    const x_f = try allocator.alloc(f32, M * k_pad);
    defer allocator.free(x_f);
    @memset(x_f, 0.0);
    for (0..M) |m| {
        for (0..K) |k| x_f[m * k_pad + k] = qs.bf16ToF32(x_bf16[m * K + k]);
    }

    const w_t = try allocator.alloc(f32, N * k_pad);
    defer allocator.free(w_t);
    @memset(w_t, 0.0);
    if (transpose_b) {
        for (0..N) |n| {
            for (0..K) |k| w_t[n * k_pad + k] = qs.bf16ToF32(w_bf16[n * K + k]);
        }
    } else {
        for (0..K) |k| {
            for (0..N) |n| w_t[n * k_pad + k] = qs.bf16ToF32(w_bf16[k * N + n]);
        }
    }

    for (0..M) |m| {
        const xr = x_f[m * k_pad ..][0..k_pad];
        for (0..N) |n| {
            const wr = w_t[n * k_pad ..][0..k_pad];
            var v_acc: Vec8 = @splat(0.0);
            var v_abs: Vec8 = @splat(0.0);
            var k: usize = 0;
            while (k < k_pad) : (k += 8) {
                const xv: Vec8 = xr[k..][0..8].*;
                const wv: Vec8 = wr[k..][0..8].*;
                v_acc = @mulAdd(Vec8, xv, wv, v_acc);
                v_abs += @abs(xv * wv);
            }
            out[m * N + n] = qs.f32ToBf16(@reduce(.Add, v_acc));
            floors[m * N + n] = @floatCast(floor_coeff * @as(f64, @reduce(.Add, v_abs)));
        }
    }
}

test "gpu: #667 quickgroup-nax qs_mlx_nax_gemm all 81 thin/fused/splitk kernels vs CPU f64" {
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.init(alloc);
    defer ctx.deinit();
    try requireNax(ctx.dev.info, "#667 quickgroup-nax qs_mlx_nax_gemm");
    const gemm = qs.mlx_nax_gemm;
    const LS = test_operands.LayoutSpec;

    // 1. All 8 thin kernels (sn in {1,2} x aligned_nk in {0,1} x {NN,NT}) + production fused & splitk end-to-end.
    const ProdCase = struct {
        M: u32,
        N: u32,
        K: u32,
        tb: bool,
        want_kind: gemm.DispatchKind,
        seed: u64,
    };
    const prod_cases = [_]ProdCase{
        // thin sn=1, ank=0 (NN, NT)
        .{ .M = 19, .N = 37, .K = 140, .tb = false, .want_kind = .thin, .seed = 0x0667_6001 },
        .{ .M = 19, .N = 37, .K = 140, .tb = true, .want_kind = .thin, .seed = 0x0667_6002 },
        // thin sn=1, ank=1 (NN, NT)
        .{ .M = 35, .N = 32, .K = 256, .tb = false, .want_kind = .thin, .seed = 0x0667_6003 },
        .{ .M = 35, .N = 32, .K = 256, .tb = true, .want_kind = .thin, .seed = 0x0667_6004 },
        // thin sn=2, ank=0 (NN, NT)
        .{ .M = 2051, .N = 37, .K = 140, .tb = false, .want_kind = .thin, .seed = 0x0667_6005 },
        .{ .M = 2051, .N = 37, .K = 140, .tb = true, .want_kind = .thin, .seed = 0x0667_6006 },
        // thin sn=2, ank=1 (NN, NT)
        .{ .M = 2048, .N = 64, .K = 128, .tb = false, .want_kind = .thin, .seed = 0x0667_6007 },
        .{ .M = 2048, .N = 64, .K = 128, .tb = true, .want_kind = .thin, .seed = 0x0667_6008 },
        // production selector splitk & fused end-to-end
        .{ .M = 67, .N = 69, .K = 525, .tb = false, .want_kind = .splitk, .seed = 0x0667_6009 },
        .{ .M = 67, .N = 69, .K = 525, .tb = true, .want_kind = .splitk, .seed = 0x0667_600A },
        .{ .M = 131, .N = 129, .K = 140, .tb = false, .want_kind = .fused, .seed = 0x0667_600B },
        .{ .M = 131, .N = 129, .K = 140, .tb = true, .want_kind = .fused, .seed = 0x0667_600C },
    };

    for (prod_cases) |pc| {
        try std.testing.expectEqual(pc.want_kind, gemm.selectKind(pc.M, pc.N, pc.K, pc.tb));
        var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = pc.seed });
        defer case.deinit();
        const d = try case.dims(.{ .M = @as(i32, @intCast(pc.M)), .N = @as(i32, @intCast(pc.N)), .K = @as(i32, @intCast(pc.K)) });
        const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
        const w = try case.input("w", .bfloat16, if (pc.tb) &.{ d.N, d.K } else &.{ d.K, d.N }, .{ .layout = .packed_no_contract });
        const y1 = try case.output("y1", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
        const y2 = try case.output("y2", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
        const sc_elems = gemm.splitKScratchElemsFor(pc.M, pc.N, pc.K, pc.tb);
        const sc_ten: ?qs.Tensor = if (sc_elems > 0) (try case.scratch("sc", .float32, &.{@intCast(sc_elems)}, .{ .layout = LS.packed_no_contract })).tensor else null;

        for ([_]*test_operands.Operand{ y1, y2 }) |dst| {
            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try gemm.bf16GemmMlxNax(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, dst.tensor, sc_ten, pc.tb, .mlx);
            enc.end();
            _ = try cb.commitAndWait();
        }
        try y1.expectSameAs(u16, y2);

        const M: usize = pc.M;
        const N: usize = pc.N;
        const K: usize = pc.K;
        const want = try alloc.alloc(u16, M * N);
        defer alloc.free(want);
        const fl = try alloc.alloc(f32, M * N);
        defer alloc.free(fl);
        try hostRefBf16Gemm(alloc, try x.logical(u16), try w.logical(u16), want, fl, M, N, K, pc.tb);
        try y1.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try y2.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
        try case.finish();
    }

    // 2. All 40 fused tile variants (5 FusedTileCfg x {NN,NT} x {am0,am1} x {an0,an1}).
    var seed_idx: u64 = 0x0667_6100;
    for (std.enums.values(gemm.FusedTileCfg)) |cfg| {
        const ti = gemm.fusedTileInfo(cfg);
        const K: u32 = ti.bk + 13;
        for ([_]bool{ false, true }) |tb| {
            for ([_]bool{ false, true }) |am| {
                for ([_]bool{ false, true }) |an| {
                    seed_idx += 1;
                    const M: u32 = if (am) ti.bm else ti.bm - 3;
                    const N: u32 = if (an) (if (ti.bn == ti.bm and am) 2 * ti.bn else ti.bn) else ti.bn - 5;
                    var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = seed_idx });
                    defer case.deinit();
                    const d = try case.dims(.{ .M = @as(i32, @intCast(M)), .N = @as(i32, @intCast(N)), .K = @as(i32, @intCast(K)) });
                    const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
                    const w = try case.input("w", .bfloat16, if (tb) &.{ d.N, d.K } else &.{ d.K, d.N }, .{ .layout = .packed_no_contract });
                    const y1 = try case.output("y1", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
                    const y2 = try case.output("y2", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });

                    for ([_]*test_operands.Operand{ y1, y2 }) |dst| {
                        var cb = try ctx.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        try gemm.dispatchFusedTileForTest(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, dst.tensor, tb, cfg, .mlx);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    try y1.expectSameAs(u16, y2);

                    const want = try alloc.alloc(u16, @as(usize, M) * @as(usize, N));
                    defer alloc.free(want);
                    const fl = try alloc.alloc(f32, @as(usize, M) * @as(usize, N));
                    defer alloc.free(fl);
                    try hostRefBf16Gemm(alloc, try x.logical(u16), try w.logical(u16), want, fl, M, N, K, tb);
                    try y1.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
                    try y2.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
                    try case.finish();
                }
            }
        }
    }

    // 3. All 32 split-K tile variants (4 SplitkTileCfg x {NN,NT} x {am0,am1} x {an0,an1}) + splitk_accum.
    seed_idx = 0x0667_6200;
    const sk_K: u32 = 1041; // part_size = 1024, partitions = 2 on all SKUs (main bk loops + 17-elem K-tail)
    for (std.enums.values(gemm.SplitkTileCfg)) |cfg| {
        const ti = gemm.splitkTileInfo(cfg);
        for ([_]bool{ false, true }) |tb| {
            for ([_]bool{ false, true }) |am| {
                for ([_]bool{ false, true }) |an| {
                    seed_idx += 1;
                    const M: u32 = if (am) ti.bm else ti.bm - 3;
                    const N: u32 = if (an) (if (ti.bn == ti.bm and am) 2 * ti.bn else ti.bn) else ti.bn - 5;
                    var case = try test_operands.Case.init(&ctx, alloc, .{ .seed = seed_idx });
                    defer case.deinit();
                    const d = try case.dims(.{ .M = @as(i32, @intCast(M)), .N = @as(i32, @intCast(N)), .K = @as(i32, @intCast(sk_K)) });
                    const x = try case.input("x", .bfloat16, &.{ d.M, d.K }, .{ .layout = .packed_no_contract });
                    const w = try case.input("w", .bfloat16, if (tb) &.{ d.N, d.K } else &.{ d.K, d.N }, .{ .layout = .packed_no_contract });
                    const y1 = try case.output("y1", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
                    const y2 = try case.output("y2", .bfloat16, &.{ d.M, d.N }, .{ .layout = .packed_no_contract });
                    const sc = try case.scratch("sc", .float32, &.{@intCast(2 * M * N)}, .{ .layout = LS.packed_no_contract });

                    for ([_]*test_operands.Operand{ y1, y2 }) |dst| {
                        var cb = try ctx.beginCommandBuffer(true);
                        var enc = try cb.beginCompute();
                        try gemm.dispatchSplitkTileForTest(ctx.dev, &ctx.pipelines, &enc, x.tensor, w.tensor, dst.tensor, sc.tensor, tb, cfg, .mlx);
                        enc.end();
                        _ = try cb.commitAndWait();
                    }
                    try y1.expectSameAs(u16, y2);

                    const want = try alloc.alloc(u16, @as(usize, M) * @as(usize, N));
                    defer alloc.free(want);
                    const fl = try alloc.alloc(f32, @as(usize, M) * @as(usize, N));
                    defer alloc.free(fl);
                    try hostRefBf16Gemm(alloc, try x.logical(u16), try w.logical(u16), want, fl, M, N, sk_K, tb);
                    try y1.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
                    try y2.expectBf16Floors(want, fl, test_operands.BF16_2ULP_REL);
                    try case.finish();
                }
            }
        }
    }
}
