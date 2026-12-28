//! Custom kernel math modes and init values, and the background prewarm of the `mlx_*` runtime (#1477).
//! New tests go in the matching packages/quickmlx/test/gpu/<area>.zig file. gpu_tests.zig imports each of them.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const quickmlx = @import("quickmlx");
const test_operands = @import("qs_test_support").test_operands;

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
        const pso = try catalog.precompiled_catalog.compileUnitFcBackground(
            &ctx.pipelines,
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
        _ = try catalog.precompiled_catalog.compileUnitFcBackground(
            &ctx.pipelines,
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
    const sdpa_vec_unit = catalog.metal_units.get(.kg_ops_mlx_scaled_dot_product_attention);
    _ = try catalog.precompiled_catalog.compileUnitFcBackground(
        &ctx.pipelines,
        ctx.dev,
        .msl,
        sdpa_vec_unit.source,
        "sdpa_vector_2pass_2_bfloat16_t_128",
        catalog.metal_units.primaryMode(.kg_ops_mlx_scaled_dot_product_attention),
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
