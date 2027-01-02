// SPDX-License-Identifier: Apache-2.0
//! Headless contract tests of the MLX layer (custom kernels, stock SDPA and matmul routes) using a
//! counting mock backend that records every compiled and bound pipeline name.

const std = @import("std");
const qs = @import("quicksilver");
const quickmlx = @import("quickmlx");
const op_contract = @import("op_contract");
const llm = @import("quickgroup_llm_host").llm;

const Error = qs.Error;
const DType = qs.DType;

const counting_mock = @import("qs_test_support").counting_mock;
const CountingMock = counting_mock.CountingMock;
const makeBufTensor = counting_mock.makeBufTensor;
const makeStridedTensor = counting_mock.makeStridedTensor;

test "op_contract T1R: custom_kernel enforces family kernel_id and refuses non-family pipelines with zero dispatches" {
    CountingMock.resetAll();
    const vt = CountingMock.makeVTable(.metal);
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };
    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();

    const cuda_vt = CountingMock.makeVTable(.cuda);
    const cuda_dev: qs.Device = .{ .vt = &cuda_vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };

    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    const in0 = makeBufTensor(0x10000, 0, &.{ 2, 8 }, .float32);
    const out0 = makeBufTensor(0x20000, 0, &.{ 2, 8 }, .float32);
    const shape_infos = [_]quickmlx.custom_kernel.ShapeInfo{.{}};

    const pso_ck = try dev.compileKernel(.msl, "", "qs_ck_demo_float_float", .precise);
    try std.testing.expectEqual(op_contract.kernelId(op_contract.CUSTOM_KERNEL_FAMILY_NAME), pso_ck.kernel_id);
    const pso_builtin = try dev.compileKernel(.msl, "", "qs_llm_rmsnorm_residual_bf16", .precise);
    try std.testing.expect(pso_builtin.kernel_id != pso_ck.kernel_id);
    const pso_other = try dev.compileKernel(.msl, "", "arbitrary_user_kernel", .precise);
    const pso_zero: qs.Pipeline = .{
        .vt = &vt,
        .raw = @ptrFromInt(0x109999),
        .max_tg_threads = 1024,
        .simd_width = 32,
        .static_tg_memory_bytes = null,
        .math_mode = .precise,
    };

    // Cross-op isolation: a custom_kernel family pipeline is refused by an ext/llm validated ticket.
    {
        const x_bf = makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16);
        const res_bf = makeBufTensor(0x20000, 0, &.{ 2, 8 }, .bfloat16);
        const xo_bf = makeBufTensor(0x30000, 0, &.{ 2, 8 }, .bfloat16);
        const no_bf = makeBufTensor(0x40000, 0, &.{ 2, 8 }, .bfloat16);
        const rms_facts: op_contract.Facts(llm.RmsNormResidualArg) = .init(.{
            .x = x_bf.facts(),
            .residual = res_bf.facts(),
            .weight = null,
            .x_out = xo_bf.facts(),
            .normed = no_bf.facts(),
        });
        const v_rms = try op_contract.validate(&llm.rms_norm_residual_contract, .metal, &rms_facts, {});
        CountingMock.resetCounts();
        try std.testing.expectError(Error.UnvalidatedDispatch, enc.bindPipeline(v_rms.ticket(), pso_ck));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Non-custom-kernel pipelines (built-in, arbitrary, synthetic kernel_id=0)
    // must be refused by custom_kernel.dispatchPsoRw with 0 vtable calls,
    // even when init_value != null.
    for ([_]qs.Pipeline{ pso_builtin, pso_other, pso_zero }) |bad_pso| {
        CountingMock.resetCounts();
        try std.testing.expectError(
            Error.UnvalidatedDispatch,
            quickmlx.custom_kernel.dispatchPsoRw(dev, &cache, &enc, bad_pso, &shape_infos, &.{in0}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, 0.0),
        );
        try std.testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Custom-kernel pipeline without reflection metadata (`written_slots == null`) must be
    // refused fail-closed with `Error.UnsupportedOperation` and 0 vtable calls (#875).
    {
        var pso_no_refl = pso_ck;
        pso_no_refl.written_slots = null;
        CountingMock.resetCounts();
        try std.testing.expectError(
            Error.UnsupportedOperation,
            quickmlx.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_no_refl, &shape_infos, &.{in0}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, 0.0),
        );
        try std.testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Invalid contract inputs: empty outputs, short shape_infos, zero grid, odd byte_offset on input/output, unsupported backend.
    CountingMock.resetCounts();
    try std.testing.expectError(
        Error.InvalidShape,
        quickmlx.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{in0}, &.{}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null),
    );
    try std.testing.expectError(
        Error.InvalidShape,
        quickmlx.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{makeBufTensor(0x10000, 1, &.{ 2, 8 }, .float32)}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null),
    );
    try std.testing.expectError(
        Error.InvalidShape,
        quickmlx.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{in0}, &.{makeBufTensor(0x20000, 1, &.{ 2, 8 }, .float32)}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null),
    );
    try op_contract.probeContractAlignment(&quickmlx.custom_kernel.custom_kernel_contract);
    try std.testing.expectError(
        Error.InvalidShape,
        quickmlx.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &.{}, &.{in0}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null),
    );
    try std.testing.expectError(
        Error.InvalidShape,
        quickmlx.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{in0}, &.{out0}, .{ 0, 1, 1 }, .{ 16, 1, 1 }, null),
    );
    try std.testing.expectError(
        Error.UnsupportedOperation,
        quickmlx.custom_kernel.dispatchPsoRw(cuda_dev, &cache, &enc, pso_ck, &shape_infos, &.{in0}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null),
    );
    try std.testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
    try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    // Valid custom_kernel pipeline succeeds via dispatchPsoRw and dispatch (or refuses live
    // caller-owned encoders under `-Dverify-readonly-inputs`, where recorder-only encoders work).
    if (comptime qs.verify_readonly.VERIFY_READONLY_INPUTS) {
        CountingMock.resetCounts();
        try std.testing.expectError(
            Error.UnsupportedOperation,
            quickmlx.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{in0}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null),
        );
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    } else {
        CountingMock.resetCounts();
        try quickmlx.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{in0}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.set_kernel_calls);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    }

    // 64-bit lookup-table input (> u32::max elements, e.g. 56.85 GB uint8 [13_880_000, 4096])
    // succeeds for custom Metal kernels that use 64-bit `ulong` byte indexing, while malformed
    // per-dimension values (>= 2^31 wrapped to i32 / negative) and u64 byte-span overflows still
    // fail closed with zero dispatches.
    const big_in = makeBufTensor(0x30000, 0, &.{ 13_880_000, 4096 }, .uint8);
    const big_span = try op_contract.computeSpanWithLimit(big_in.facts(), std.math.maxInt(u64));
    try std.testing.expectEqual(@as(u64, 13_880_000 * 4096), big_span.elems);
    try std.testing.expectEqual(@as(u64, 13_880_000 * 4096), big_span.byte_hi);
    try std.testing.expectError(Error.InvalidShape, op_contract.computeSpan(big_in.facts()));

    if (comptime !qs.verify_readonly.VERIFY_READONLY_INPUTS) {
        const want_repeat_binds: usize = 0;
        CountingMock.resetCounts();
        try quickmlx.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{big_in}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null);
        try std.testing.expectEqual(want_repeat_binds, CountingMock.set_kernel_calls);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);

        // Per-dimension boundary: maxInt(i32) (2^31 - 1) x 3 exceeds u32::max total elements but
        // every dimension fits in signed 32-bit `const constant int* <name>_shape`, so it succeeds.
        const max_i32_dim_in = makeBufTensor(0x30000, 0, &.{ std.math.maxInt(i32), 3 }, .uint8);
        CountingMock.resetCounts();
        try quickmlx.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{max_i32_dim_in}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null);
        try std.testing.expectEqual(want_repeat_binds, CountingMock.set_kernel_calls);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    }

    // Negative dimension (e.g. a 2^31 value wrapped into signed 32-bit `i32` shape storage)
    // must be refused with InvalidShape and zero dispatches.
    const dim_neg_wrap: i32 = @bitCast(@as(u32, 1 << 31));
    var bad_dim_in = big_in;
    bad_dim_in.shape[0] = dim_neg_wrap;
    bad_dim_in.shape[1] = 1;
    bad_dim_in.strides[0] = 1;
    bad_dim_in.strides[1] = 1;
    CountingMock.resetCounts();
    try std.testing.expectError(
        Error.InvalidShape,
        quickmlx.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{bad_dim_in}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null),
    );
    try std.testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
    try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    const bad_big_in = try big_in.rebindBuffer(big_in.mtlBuf().?, null, std.math.maxInt(u64) - 16, big_in.owner);
    CountingMock.resetCounts();
    try std.testing.expectError(
        Error.InvalidShape,
        quickmlx.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{bad_big_in}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null),
    );
    try std.testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
    try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    if (comptime !qs.verify_readonly.VERIFY_READONLY_INPUTS) {
        CountingMock.resetCounts();
        try quickmlx.custom_kernel.dispatch(
            std.testing.allocator,
            dev,
            &cache,
            &enc,
            .{
                .name = "demo_add",
                .input_names = &.{"x"},
                .output_names = &.{"y"},
                .source = "y[0] = x[0];",
            },
            &.{in0},
            &.{out0},
            &.{},
            .{ 16, 1, 1 },
            .{ 16, 1, 1 },
        );
        try std.testing.expectEqual(@as(usize, 1), CountingMock.set_kernel_calls);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    }
}

test "op_contract: #1358 #1374 1-to-1 MLX v0.33.0 use_split, has_fused_kernel, use_fallback, and single-owner plan" {
    const stock = @import("quickgroup_ops_host").mlx_sdpa_stock;
    const makeInfo = struct {
        fn build(backend: qs.backend.BackendKind, name_str: []const u8, arch_str: []const u8, nax: bool, cores: u32) qs.device.DeviceInfo {
            var info: qs.device.DeviceInfo = .{
                .backend = backend,
                .gpu_core_count = cores,
                .matrix_accel = if (nax) .apple_nax else .apple_simdgroup,
            };
            @memcpy(info.name_buf[0..name_str.len], name_str);
            info.name_len = name_str.len;
            @memcpy(info.arch_name_buf[0..arch_str.len], arch_str);
            info.arch_name_len = arch_str.len;
            info.observation.setArchName(arch_str);
            return info;
        }
    }.build;
    const cpu_info = makeInfo(.cuda, "Non-Metal", "", false, 0);
    const unknown_arch = makeInfo(.metal, "Apple Paravirtual device", "", false, 0);
    const m1_base = makeInfo(.metal, "Apple M1", "applegpu_g13g", false, 8);
    const m2_pro = makeInfo(.metal, "Apple M2 Pro", "applegpu_g14s", false, 19);
    const m3_max = makeInfo(.metal, "Apple M3 Max", "applegpu_g15s", false, 40);
    const m5_max = makeInfo(.metal, "Apple M5 Max", "applegpu_g17s", true, 40);
    const mk = struct {
        fn shape(B: u32, H: u32, kvH: u32, qL: u32, kL: u32, D: u32, V_D: u32, dt: DType) stock.StockSdpaShape {
            return .{ .B = B, .H = H, .kvH = kvH, .qL = qL, .kL = kL, .D = D, .V_D = V_D, .dtype = dt };
        }
    }.shape;

    // 1. use_split (scaled_dot_product_attention.cpp:45-68): one row per branch.
    // Non-metal -> false.
    try std.testing.expect(!stock.use_split(cpu_info, mk(1, 16, 2, 6, 256, 128, 128, .bfloat16), false, false, -1, false, false));
    // All 7 supported head dims {64, 72, 80, 96, 128, 192, 256} accepted; unsupported D=32 / V_D!=D rejected.
    for ([_]u32{ 64, 72, 80, 96, 128, 192, 256 }) |d| {
        try std.testing.expect(stock.use_split(m5_max, mk(1, 16, 2, 6, 256, d, d, .bfloat16), false, false, -1, false, false));
    }
    try std.testing.expect(!stock.use_split(m5_max, mk(1, 16, 2, 6, 256, 32, 32, .bfloat16), false, false, -1, false, false));
    try std.testing.expect(!stock.use_split(m5_max, mk(1, 16, 2, 6, 256, 96, 64, .bfloat16), false, false, -1, false, false));
    // qL > 8 -> false.
    try std.testing.expect(!stock.use_split(m5_max, mk(1, 16, 2, 9, 256, 128, 128, .bfloat16), false, false, -1, false, false));
    // arch_gen < 15 (M1/M2 and empty/unknown arch_name -> gpuArchGen() == 0 < 15): max_vector_rows = 8.
    try std.testing.expectEqual(@as(u32, 0), unknown_arch.gpuArchGen());
    try std.testing.expect(!stock.use_split(unknown_arch, mk(1, 16, 2, 1, 256, 128, 128, .bfloat16), false, false, -1, false, false));
    try std.testing.expect(stock.use_split(unknown_arch, mk(1, 16, 2, 2, 256, 128, 128, .bfloat16), false, false, -1, false, false));
    try std.testing.expect(!stock.use_split(m1_base, mk(1, 16, 2, 1, 256, 128, 128, .bfloat16), false, false, -1, false, false));
    try std.testing.expect(stock.use_split(m1_base, mk(1, 16, 2, 2, 256, 128, 128, .bfloat16), false, false, -1, false, false));
    try std.testing.expect(stock.use_split(m2_pro, mk(1, 16, 2, 2, 256, 128, 128, .bfloat16), false, false, -1, false, false));
    try std.testing.expect(!stock.use_split(m3_max, mk(1, 16, 2, 2, 256, 128, 128, .bfloat16), false, false, -1, false, false));
    // arch_gen >= 15: max_vector_rows = 32 (rows=32 false, rows=33..128 true, rows=129 false).
    try std.testing.expect(!stock.use_split(m5_max, mk(1, 16, 2, 4, 256, 128, 128, .bfloat16), false, false, -1, false, false));
    try std.testing.expect(stock.use_split(m5_max, mk(1, 32, 2, 8, 256, 128, 128, .bfloat16), false, false, -1, false, false));
    try std.testing.expect(!stock.use_split(m5_max, mk(1, 34, 2, 8, 256, 128, 128, .bfloat16), false, false, -1, false, false));
    // (use_nax_split || kvH > 1): kvH == 1 allowed on NAX when D % 32 == 0 (incl. D=96, D=192), rejected on NAX D=72/80 or non-NAX, and f32 needs enable_tf32.
    try std.testing.expect(stock.use_split(m5_max, mk(1, 16, 1, 4, 256, 96, 96, .bfloat16), false, false, -1, false, false));
    try std.testing.expect(stock.use_split(m5_max, mk(1, 16, 1, 4, 256, 192, 192, .bfloat16), false, false, -1, false, false));
    try std.testing.expect(!stock.use_split(m5_max, mk(1, 16, 1, 4, 256, 80, 80, .bfloat16), false, false, -1, false, false));
    try std.testing.expect(!stock.use_split(m5_max, mk(1, 16, 1, 4, 256, 128, 128, .float32), false, false, -1, false, false));
    try std.testing.expect(stock.use_split(m5_max, mk(1, 16, 1, 4, 256, 128, 128, .float32), false, false, -1, false, true));
    try std.testing.expect(!stock.use_split(m3_max, mk(1, 16, 1, 4, 256, 128, 128, .bfloat16), false, false, -1, false, false));
    try std.testing.expect(stock.use_split(m3_max, mk(1, 32, 2, 4, 256, 128, 128, .bfloat16), false, false, -1, false, false));
    // kL < 128, has_arr_mask, has_sinks, window_size > 0, output_logsumexp -> false.
    try std.testing.expect(!stock.use_split(m5_max, mk(1, 16, 2, 6, 127, 128, 128, .bfloat16), false, false, -1, false, false));
    try std.testing.expect(!stock.use_split(m5_max, mk(1, 16, 2, 6, 256, 128, 128, .bfloat16), true, false, -1, false, false));
    try std.testing.expect(!stock.use_split(m5_max, mk(1, 16, 2, 6, 256, 128, 128, .bfloat16), false, true, -1, false, false));
    try std.testing.expect(!stock.use_split(m5_max, mk(1, 16, 2, 6, 256, 128, 128, .bfloat16), false, false, 64, false, false));
    try std.testing.expect(!stock.use_split(m5_max, mk(1, 16, 2, 6, 256, 128, 128, .bfloat16), false, false, -1, true, false));

    // 2. has_fused_kernel (scaled_dot_product_attention.cpp:1173-1305): one row per branch.
    try std.testing.expect(!stock.has_fused_kernel(cpu_info, mk(1, 8, 4, 16, 64, 128, 128, .bfloat16), false, false, false, false, -1, false, false));
    try std.testing.expect(!stock.has_fused_kernel(m5_max, mk(1, 8, 4, 16, 8, 128, 128, .bfloat16), false, false, false, false, 32, false, false));
    try std.testing.expect(!stock.has_fused_kernel(m5_max, mk(1, 8, 4, 16, 64, 128, 128, .bfloat16), false, false, false, false, 32, true, false));
    try std.testing.expect(!stock.has_fused_kernel(m5_max, mk(1, 8, 4, 16, 64, 128, 128, .bfloat16), true, true, false, false, -1, true, false));
    // Full (qL > 8): asymmetric (96, 64), D=512 NAX vs non-NAX/f32, unsupported D=32, causal qL > kL.
    try std.testing.expect(stock.has_fused_kernel(m5_max, mk(1, 8, 4, 16, 64, 96, 64, .bfloat16), false, false, false, false, -1, false, false));
    try std.testing.expect(stock.has_fused_kernel(m5_max, mk(1, 8, 4, 16, 64, 512, 512, .bfloat16), false, false, false, false, -1, false, false));
    try std.testing.expect(!stock.has_fused_kernel(m3_max, mk(1, 8, 4, 16, 64, 512, 512, .bfloat16), false, false, false, false, -1, false, false));
    try std.testing.expect(!stock.has_fused_kernel(m5_max, mk(1, 8, 4, 16, 64, 512, 512, .float32), false, false, false, false, -1, false, false));
    try std.testing.expect(stock.has_fused_kernel(m5_max, mk(1, 8, 4, 16, 64, 512, 512, .float32), false, false, false, false, -1, false, true));
    try std.testing.expect(!stock.has_fused_kernel(m5_max, mk(1, 8, 4, 16, 64, 32, 32, .bfloat16), false, false, false, false, -1, false, false));
    try std.testing.expect(!stock.has_fused_kernel(m5_max, mk(1, 8, 4, 16, 8, 128, 128, .bfloat16), true, false, true, false, -1, false, false));
    try std.testing.expect(stock.has_fused_kernel(m5_max, mk(1, 8, 4, 16, 8, 128, 128, .bfloat16), true, true, false, false, -1, false, false));
    // Vector (qL <= 8): asymmetric (192,128)/(96,64), D=80 unsupported, qL > kL, split unlocks rows > 32, D=512 gates.
    try std.testing.expect(stock.has_fused_kernel(m5_max, mk(1, 8, 4, 1, 64, 192, 128, .bfloat16), false, false, false, false, -1, false, false));
    try std.testing.expect(stock.has_fused_kernel(m5_max, mk(1, 8, 4, 1, 64, 96, 64, .bfloat16), false, false, false, false, -1, false, false));
    try std.testing.expect(!stock.has_fused_kernel(m5_max, mk(1, 8, 4, 1, 64, 80, 80, .bfloat16), false, false, false, false, -1, false, false));
    try std.testing.expect(!stock.has_fused_kernel(m5_max, mk(1, 8, 4, 4, 2, 128, 128, .bfloat16), false, false, false, false, -1, false, false));
    try std.testing.expect(stock.has_fused_kernel(m5_max, mk(1, 16, 1, 4, 256, 96, 96, .bfloat16), false, false, false, false, -1, false, false));
    try std.testing.expect(!stock.has_fused_kernel(m5_max, mk(1, 16, 1, 4, 64, 96, 96, .bfloat16), false, false, false, false, -1, false, false));
    try std.testing.expect(stock.has_fused_kernel(m5_max, mk(1, 16, 2, 1, 1024, 512, 512, .bfloat16), false, false, false, false, -1, false, false));
    try std.testing.expect(!stock.has_fused_kernel(m5_max, mk(1, 16, 2, 2, 1024, 512, 512, .bfloat16), false, false, false, false, -1, false, false));
    try std.testing.expect(!stock.has_fused_kernel(m5_max, mk(1, 8, 2, 1, 1024, 512, 512, .bfloat16), false, false, false, false, -1, false, false));
    try std.testing.expect(!stock.has_fused_kernel(m5_max, mk(1, 16, 2, 1, 1024, 512, 512, .bfloat16), true, true, false, false, -1, false, false));
    try std.testing.expect(!stock.has_fused_kernel(m5_max, mk(1, 16, 2, 1, 512, 512, 512, .bfloat16), false, false, false, false, -1, false, false));

    // 3. use_fallback (scaled_dot_product_attention.cpp:1674-1776): one row per branch.
    try std.testing.expect(!stock.use_fallback(m5_max, mk(1, 8, 4, 16, 64, 256, 256, .bfloat16), false, false, false, false, -1, false, false, true, false));
    // use_blocked_d512 on non-NAX returns false even though has_fused_kernel is false for non-NAX D=512.
    try std.testing.expect(!stock.use_fallback(m3_max, mk(1, 8, 4, 1024, 1024, 512, 512, .bfloat16), true, false, true, false, -1, false, false, false, false));
    // output_logsumexp -> false when has_fused_kernel is true.
    try std.testing.expect(!stock.use_fallback(m5_max, mk(1, 8, 4, 16, 64, 256, 256, .bfloat16), false, false, false, false, -1, false, true, false, false));
    // NAX D=256 and D=512 thresholds.
    try std.testing.expect(!stock.use_fallback(m5_max, mk(1, 4, 2, 1024, 1024, 256, 256, .bfloat16), true, true, false, false, -1, false, false, false, false));
    try std.testing.expect(!stock.use_fallback(m5_max, mk(1, 8, 4, 512, 640, 256, 256, .bfloat16), true, true, false, false, -1, false, false, false, false));
    try std.testing.expect(stock.use_fallback(m5_max, mk(1, 4, 2, 512, 640, 256, 256, .bfloat16), true, true, false, false, -1, false, false, false, false));
    try std.testing.expect(!stock.use_fallback(m5_max, mk(1, 32, 4, 1024, 1024, 512, 512, .bfloat16), true, false, true, false, -1, false, false, false, false));
    try std.testing.expect(stock.use_fallback(m5_max, mk(1, 16, 4, 1024, 1024, 512, 512, .bfloat16), true, false, true, false, -1, false, false, false, false));
    // Non-NAX D=256 causal SQ >= 2048 && SQ == SK.
    try std.testing.expect(!stock.use_fallback(m3_max, mk(1, 8, 4, 2048, 2048, 256, 256, .bfloat16), true, false, true, false, -1, false, false, false, false));
    try std.testing.expect(stock.use_fallback(m3_max, mk(1, 8, 4, 2048, 3071, 256, 256, .bfloat16), true, false, true, false, -1, false, false, false, false));
    // Full / split / vector tail.
    try std.testing.expect(stock.use_fallback(m5_max, mk(1, 8, 4, 16, 64, 192, 192, .bfloat16), false, false, false, false, -1, false, false, false, false));
    try std.testing.expect(!stock.use_fallback(m5_max, mk(1, 8, 4, 16, 64, 128, 128, .bfloat16), false, false, false, false, -1, false, false, false, false));
    try std.testing.expect(!stock.use_fallback(m5_max, mk(1, 16, 1, 4, 256, 96, 96, .bfloat16), false, false, false, false, -1, false, false, false, false));
    try std.testing.expect(stock.use_fallback(m5_max, mk(1, 8, 4, 1, 64, 192, 192, .bfloat16), false, false, false, false, -1, false, false, false, false));
    try std.testing.expect(!stock.use_fallback(m5_max, mk(1, 8, 4, 1, 64, 192, 128, .bfloat16), false, false, false, false, -1, false, false, false, false));

    // 4. Single-owner `plan(...)`: D=96/192 split_nax and D=72/80 full_nax_pad96 are available (#1468 Row 5).
    stock.resetSdpaStockUnavailableCounts();
    const p_d96_split = stock.plan(m5_max, mk(1, 16, 1, 4, 256, 96, 96, .bfloat16), .{});
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).split_nax, std.meta.activeTag(p_d96_split));
    const p_d192_split = stock.plan(m5_max, mk(1, 16, 1, 4, 256, 192, 192, .bfloat16), .{});
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).split_nax, std.meta.activeTag(p_d192_split));
    try std.testing.expectEqual(@as(u64, 0), stock.sdpaStockUnavailableCount(.split_nax));

    // Non-NAX SQ=6, HQ=16, HKV=2, SK=256, D=256: MLX chooses .split_metal -> .split_steel.
    const p_non_nax_split = stock.plan(m3_max, mk(1, 16, 2, 6, 256, 256, 256, .bfloat16), .{ .is_causal = true });
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).split_steel, std.meta.activeTag(p_non_nax_split));
    try std.testing.expectEqual(@as(u32, 32), p_non_nax_split.split_steel.bq);
    try std.testing.expectEqual(@as(u32, 32), p_non_nax_split.split_steel.bk);

    // Arch gen < 15 (M1), HKV=2, rows=16 (9..32), SK=256/4096, D=128: MLX chooses .split_metal -> .split_steel.
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).split_steel, std.meta.activeTag(stock.plan(m1_base, mk(1, 16, 2, 2, 256, 128, 128, .bfloat16), .{})));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).split_steel, std.meta.activeTag(stock.plan(m1_base, mk(1, 16, 2, 2, 4096, 128, 128, .bfloat16), .{})));
    // Pre-M3 bf16 D=256 with rows<=48 and SK>=8192 selects bq=48, bk=32, wm=6, wn=2.
    const p_m1_d256_long = stock.plan(m1_base, mk(1, 16, 2, 6, 8192, 256, 256, .bfloat16), .{ .is_causal = true });
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).split_steel, std.meta.activeTag(p_m1_d256_long));
    try std.testing.expectEqual(@as(u32, 48), p_m1_d256_long.split_steel.bq);
    try std.testing.expectEqual(@as(u32, 6), p_m1_d256_long.split_steel.wm);
    try std.testing.expectEqual(@as(u32, 2), p_m1_d256_long.split_steel.wn);

    // #1352 / #1434 gen-0 contract row: arch_gen == 0 ("Apple Paravirtual device") satisfies
    // Stock's `gen < 15`, so planSplitSteel selects bq=48, wm=6, wn=2 for bf16 D=256 kL>=8192.
    try std.testing.expectEqual(@as(u32, 0), unknown_arch.gpuArchGen());
    const gen0_sp = stock.planSplitSteel(unknown_arch, mk(1, 8, 2, 1, 8192, 256, 256, .bfloat16)).?;
    try std.testing.expectEqual(@as(u32, 48), gen0_sp.bq);
    try std.testing.expectEqual(@as(u32, 6), gen0_sp.wm);
    try std.testing.expectEqual(@as(u32, 2), gen0_sp.wn);
    const p_pv_d256_long = stock.plan(unknown_arch, mk(1, 8, 2, 3, 8192, 256, 256, .bfloat16), .{ .is_causal = true });
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).split_steel, std.meta.activeTag(p_pv_d256_long));
    try std.testing.expectEqual(@as(u32, 48), p_pv_d256_long.split_steel.bq);
    try std.testing.expectEqual(@as(u32, 6), p_pv_d256_long.split_steel.wm);
    try std.testing.expectEqual(@as(u32, 2), p_pv_d256_long.split_steel.wn);

    // #1352 / #1383 condition (a): d128_sq3 HKV=2 on arch_gen == 0 -> `.split_metal` -> `.split_steel`.
    try std.testing.expectEqual(
        stock.StockSdpaChoice.split_metal,
        stock.stockSdpaChoice(unknown_arch, mk(1, 8, 2, 3, 4099, 128, 128, .bfloat16), true, false, true, false, -1, false, false, false),
    );
    try std.testing.expectEqual(
        std.meta.Tag(stock.StockSdpaPlan).split_steel,
        std.meta.activeTag(stock.plan(unknown_arch, mk(1, 8, 2, 3, 4099, 128, 128, .bfloat16), .{ .is_causal = true })),
    );

    // NAX D=72/80 pad-to-96 (`sdpa_full_self_attention_metal` pad_default: qL>=512 && kL>=512 && !causal && !mask && !sinks && !lse && half/bf16).
    try std.testing.expectEqual(stock.StockSdpaChoice.full_nax_pad96, stock.stockSdpaChoice(m5_max, mk(1, 8, 4, 512, 512, 80, 80, .bfloat16), false, false, false, false, -1, false, false, false));
    try std.testing.expectEqual(stock.StockSdpaChoice.full_nax_pad96, stock.stockSdpaChoice(m5_max, mk(1, 8, 4, 512, 512, 72, 72, .float16), false, false, false, false, -1, false, false, false));
    // Not padded: short qL/kL, causal, array mask, sinks, lse, f32, or non-NAX -> .full_steel.
    try std.testing.expectEqual(stock.StockSdpaChoice.full_steel, stock.stockSdpaChoice(m5_max, mk(1, 8, 4, 12, 64, 80, 80, .bfloat16), false, false, false, false, -1, false, false, false));
    try std.testing.expectEqual(stock.StockSdpaChoice.full_steel, stock.stockSdpaChoice(m5_max, mk(1, 8, 4, 512, 512, 80, 80, .bfloat16), true, false, true, false, -1, false, false, false));
    try std.testing.expectEqual(stock.StockSdpaChoice.full_steel, stock.stockSdpaChoice(m5_max, mk(1, 8, 4, 512, 512, 80, 80, .bfloat16), true, true, false, false, -1, false, false, false));
    try std.testing.expectEqual(stock.StockSdpaChoice.full_steel, stock.stockSdpaChoice(m5_max, mk(1, 8, 4, 512, 512, 80, 80, .bfloat16), false, false, false, true, -1, false, false, false));
    try std.testing.expectEqual(stock.StockSdpaChoice.full_steel, stock.stockSdpaChoice(m5_max, mk(1, 8, 4, 512, 512, 80, 80, .bfloat16), false, false, false, false, -1, true, false, false));
    try std.testing.expectEqual(stock.StockSdpaChoice.full_steel, stock.stockSdpaChoice(m5_max, mk(1, 8, 4, 512, 512, 80, 80, .float32), false, false, false, false, -1, false, false, false));
    try std.testing.expectEqual(stock.StockSdpaChoice.full_steel, stock.stockSdpaChoice(m3_max, mk(1, 8, 4, 512, 512, 80, 80, .bfloat16), false, false, false, false, -1, false, false, false));
    try std.testing.expectEqual(stock.StockSdpaPlan{ .full_nax_pad96 = stock.FULL_NAX_PAD96_PARAMS }, stock.plan(m5_max, mk(1, 8, 4, 512, 512, 80, 80, .bfloat16), .{}));

    // Non-NAX SQ=12, SK=64, D=128: MLX chooses .full_steel (#1260).
    const p_non_nax_steel = stock.plan(m3_max, mk(1, 16, 2, 12, 64, 128, 128, .bfloat16), .{ .is_causal = true });
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_steel, std.meta.activeTag(p_non_nax_steel));
    try std.testing.expectEqual(@as(u32, 16), p_non_nax_steel.full_steel.bk);
    // D=256 Ultra ('d') uses bk=32; non-Ultra ('s') uses bk=16.
    var m3_ultra = m3_max;
    m3_ultra.name_buf = @splat(0);
    @memcpy(m3_ultra.name_buf[0.."Apple M3 Ultra".len], "Apple M3 Ultra");
    m3_ultra.name_len = "Apple M3 Ultra".len;
    m3_ultra.arch_name_buf = @splat(0);
    @memcpy(m3_ultra.arch_name_buf[0.."applegpu_g15d".len], "applegpu_g15d");
    m3_ultra.arch_name_len = "applegpu_g15d".len;
    m3_ultra.observation.setArchName("applegpu_g15d");
    try std.testing.expectEqual(@as(u32, 16), stock.plan(m3_max, mk(1, 16, 2, 2048, 2048, 256, 256, .bfloat16), .{ .is_causal = true }).full_steel.bk);
    try std.testing.expectEqual(@as(u32, 32), stock.plan(m3_ultra, mk(1, 16, 2, 2048, 2048, 256, 256, .bfloat16), .{ .is_causal = true }).full_steel.bk);

    // #1420: D=384 and D=512 with sinks or window route through single-owner plan -> .unfused.
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, mk(1, 4, 2, 2, 64, 384, 384, .bfloat16), .{ .is_causal = true, .has_sinks = true }));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, mk(1, 4, 2, 2, 64, 384, 384, .bfloat16), .{ .is_causal = true, .window_size = 16 }));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, mk(1, 4, 2, 2, 64, 512, 512, .bfloat16), .{ .is_causal = true, .has_sinks = true }));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, mk(1, 4, 2, 2, 64, 512, 512, .bfloat16), .{ .is_causal = true, .window_size = 16 }));

    // #1420: Stock MLX `has_backing_rows` check (`tensorHasBackingRows`).
    {
        const kv_sliced = makeStridedTensor(0x20000, 0, &.{ 1, 2, 520, 256 }, &.{ 2 * 544 * 256, 544 * 256, 256, 1 }, .bfloat16);
        try std.testing.expect(stock.tensorHasBackingRows(kv_sliced, 2 * 544 * 256 * 2, 544));
        // Insufficient underlying buffer fails closed.
        try std.testing.expect(!stock.tensorHasBackingRows(kv_sliced, 2 * 520 * 256 * 2, 544));
        // Tightly packed contiguous [1, 2, 520, 256] (head stride 520*256 < 544*256) returns false even with slack avail_bytes.
        const kv_tight = makeBufTensor(0x20000, 0, &.{ 1, 2, 520, 256 }, .bfloat16);
        try std.testing.expect(!stock.tensorHasBackingRows(kv_tight, 2 * 544 * 256 * 2, 544));
        // Transposed [1, 544, 2, 256] sliced to [1, 2, 520, 256] has backing rows.
        const kv_t = makeStridedTensor(0x20000, 0, &.{ 1, 2, 520, 256 }, &.{ 544 * 2 * 256, 256, 2 * 256, 1 }, .bfloat16);
        try std.testing.expect(stock.tensorHasBackingRows(kv_t, 544 * 2 * 256 * 2, 544));
    }

    // D=512 stock plans across bf16/f16/f32: NAX prefill, non-NAX blocked_d512, and decode vector_2pass.
    const p_nax512_bf16 = stock.plan(m5_max, mk(1, 32, 4, 1024, 1024, 512, 512, .bfloat16), .{ .is_causal = true });
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax, std.meta.activeTag(p_nax512_bf16));
    try std.testing.expectEqual(@as(u32, 32), p_nax512_bf16.full_nax.bq);
    try std.testing.expectEqual(@as(u32, 2), p_nax512_bf16.full_nax.wm);
    try std.testing.expectEqual(@as(u32, 4), p_nax512_bf16.full_nax.wn);
    try std.testing.expect(p_nax512_bf16.full_nax.dsplit);

    const p_nax512_f16 = stock.plan(m5_max, mk(1, 32, 4, 1024, 1024, 512, 512, .float16), .{ .is_causal = true });
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax, std.meta.activeTag(p_nax512_f16));
    try std.testing.expectEqual(@as(u32, 32), p_nax512_f16.full_nax.bq);
    try std.testing.expectEqual(@as(u32, 4), p_nax512_f16.full_nax.wn);

    try std.testing.expectEqual(stock.StockSdpaPlan.full_blocked_d512, stock.plan(m3_max, mk(1, 8, 2, 2048, 2048, 512, 512, .bfloat16), .{ .is_causal = true }));
    try std.testing.expectEqual(stock.StockSdpaPlan.full_blocked_d512, stock.plan(m3_max, mk(1, 8, 2, 2048, 2048, 512, 512, .float16), .{ .is_causal = true }));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).vector_2pass, std.meta.activeTag(stock.plan(m5_max, mk(1, 16, 2, 1, 1024, 512, 512, .bfloat16), .{})));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).vector_2pass, std.meta.activeTag(stock.plan(m5_max, mk(1, 16, 2, 1, 1024, 512, 512, .float16), .{})));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).vector_2pass, std.meta.activeTag(stock.plan(m5_max, mk(1, 16, 2, 1, 1024, 512, 512, .float32), .{})));

    // When Stock's own `use_fallback` returns true, plan returns `.unfused` (intended).
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, mk(1, 8, 2, 32, 64, 384, 384, .bfloat16), .{ .is_causal = true }));
    // When force_fused=true refuses a shape without a fused kernel, plan returns `.refuse_force_fused`.
    const p_refuse_ff = stock.plan(m5_max, mk(1, 8, 2, 32, 64, 384, 384, .bfloat16), .{ .is_causal = true, .force_fused = true });
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).refuse_force_fused, std.meta.activeTag(p_refuse_ff));
    try std.testing.expect(std.mem.indexOf(u8, p_refuse_ff.refuse_force_fused, "supports head dims") != null);
    // Unavailable counter tracks recorded unavailable choices cleanly.
    stock.resetSdpaStockUnavailableCounts();
    stock.recordSdpaStockUnavailable(.full_nax);
    try std.testing.expectEqual(@as(u64, 1), stock.sdpaStockUnavailableCount(.full_nax));
    stock.resetSdpaStockUnavailableCounts();

    // Large B*H*qL*kL (> u32 max) MUST still route to `.unfused` (never `.unavailable`) whenever
    // Stock MLX `has_fused_kernel()` is false: MLA prefill (D=192, V_D=128), non-NAX D=512 with
    // array mask, f32 D=512 without TF32, and odd head dims.
    const mla_prefill = mk(1, 128, 128, 8192, 8192, 192, 128, .bfloat16);
    for ([_]qs.device.DeviceInfo{ m5_max, m3_max }) |dev_i| {
        try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(dev_i, mla_prefill, .{ .is_causal = true }));
        const odd_d = mk(1, 128, 128, 8192, 8192, 48, 48, .bfloat16);
        try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(dev_i, odd_d, .{ .is_causal = true }));
    }
    const d512_masked = mk(1, 128, 128, 8192, 8192, 512, 512, .bfloat16);
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m3_max, d512_masked, .{ .has_arr_mask = true }));
    const d512_f32_notf32 = mk(1, 128, 128, 8192, 8192, 512, 512, .float32);
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, d512_f32_notf32, .{ .is_causal = true, .enable_tf32 = false }));
    // Positive control: valid fused large prefill (D=128, B*H*qL*kL > u32 max) keeps fused route.
    const d128_large = mk(1, 128, 128, 8192, 8192, 128, 128, .bfloat16);
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax, std.meta.activeTag(stock.plan(m5_max, d128_large, .{ .is_causal = true })));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_steel, std.meta.activeTag(stock.plan(m3_max, d128_large, .{ .is_causal = true })));

    // Direct `steel_matmul` caller (`allow_m1 = true`) accepts M=1 trailing blocked_d512 tiles,
    // while default `routeMatmul` (`allow_m1 = false`) keeps refusing M <= 1 (#1395).
    const m1_call: quickmlx.mlx.stock_route.MatmulCall = .{
        .dtype = .bfloat16,
        .m = 1,
        .n = 1025,
        .k = 512,
        .ldb = 512,
        .batch_size_out = 2,
        .batch_ndim = 1,
        .transpose_a = false,
        .transpose_b = true,
        .supports_nax = false,
        .arch_size = 's',
    };
    try std.testing.expectEqual(std.meta.Tag(quickmlx.mlx.stock_route.MatmulRoute).invalid, std.meta.activeTag(quickmlx.mlx.stock_route.routeMatmul(m1_call)));
    var m1_direct = m1_call;
    m1_direct.allow_m1 = true;
    try std.testing.expectEqual(std.meta.Tag(quickmlx.mlx.stock_route.MatmulRoute).fused, std.meta.activeTag(quickmlx.mlx.stock_route.routeMatmul(m1_direct)));
}

test "op_contract: contract-table alignment probe covers every quickmlx module contract automatically" {
    const sr = quickmlx.mlx.stock_route;
    try std.testing.expectEqual(@as(usize, 1), try counting_mock.probeAllModuleContracts(quickmlx.custom_kernel));
    try std.testing.expectEqual(@as(usize, 2), try counting_mock.probeAllModuleContracts(quickmlx.mlx_mxfp));
    try std.testing.expectEqual(@as(usize, 1), try counting_mock.probeAllModuleContracts(quickmlx.mlx.stock_fft));
    try std.testing.expectEqual(@as(usize, 1), try counting_mock.probeAllModuleContracts(quickmlx.mlx.stock_gather_qmm));
    try std.testing.expectEqual(@as(usize, 13), try counting_mock.probeAllModuleContracts(quickmlx.mlx.stock_matmul_ext));
    try std.testing.expectEqual(@as(usize, 6), try counting_mock.probeAllModuleContracts(quickmlx.mlx.stock_qqmm));
    try std.testing.expectEqual(@as(usize, 21), try counting_mock.probeAllModuleContracts(sr));
    inline for (std.enums.values(sr.FloatDType)) |fdt| {
        try std.testing.expectEqual(@as(usize, 6), try counting_mock.probeAllModuleContracts(sr.MatmulContracts(fdt)));
    }
    try std.testing.expectEqual(@as(usize, 4), try counting_mock.probeAllModuleContracts(sr.Complex64MatmulContracts));
}
