//! Headless CPU unit tests for Quicksilver (zero Metal / GPU calls — safe in headless CI).

const std = @import("std");
const qs = @import("quicksilver");

test "mlx_nax_gemm & mlx_nax_sdpa: headless dispatch tests" {
    _ = qs.mlx_nax_gemm;
    _ = qs.mlx_nax_sdpa;
    try std.testing.expectEqual(qs.mlx_nax_gemm.DispatchKind.thin, qs.mlx_nax_gemm.selectKind(17724, 32, 2048, true));
    try std.testing.expectEqual(qs.mlx_nax_gemm.DispatchKind.splitk, qs.mlx_nax_gemm.selectKind(8, 256, 2048, false));
    try std.testing.expectEqual(qs.mlx_nax_gemm.DispatchKind.fused, qs.mlx_nax_gemm.selectKind(17724, 256, 2048, false));
    try std.testing.expect(qs.mlx_nax_sdpa.supportsFullNax(256));
    try std.testing.expect(qs.mlx_nax_sdpa.supportsFullNax(128));
    try std.testing.expect(qs.mlx_nax_sdpa.supportsFullNax(64));
    try std.testing.expect(!qs.mlx_nax_sdpa.supportsFullNax(96));
}

test "types: Tensor contiguous shape, strides, reshape, and sliceDim0" {
    const t = try qs.Tensor.initContiguous(null, 256, null, &.{ 4, 8, 2048 }, .bfloat16);
    try std.testing.expectEqual(@as(u8, 3), t.ndim);
    try std.testing.expectEqual(@as(usize, 4 * 8 * 2048), t.elemCount());
    try std.testing.expectEqual(@as(usize, 4 * 8 * 2048 * 2), t.nbytes());
    try std.testing.expectEqual(@as(i64, 8 * 2048), t.strides[0]);
    try std.testing.expectEqual(@as(i64, 2048), t.strides[1]);
    try std.testing.expectEqual(@as(i64, 1), t.strides[2]);
    try std.testing.expect(t.isRowContiguous());

    const r = try t.reshape(&.{ 32, 2048 });
    try std.testing.expectEqual(@as(u8, 2), r.ndim);
    try std.testing.expectEqual(@as(i32, 32), r.shape[0]);
    try std.testing.expectEqual(@as(usize, 256), r.byte_offset);

    const dummy_buf: usize = 0x1000;
    var owned_view = t;
    owned_view.mtl_buf = @ptrFromInt(dummy_buf);
    const s = try owned_view.sliceDim0(2, 2);
    try std.testing.expectEqual(@as(i32, 2), s.shape[0]);
    try std.testing.expectEqual(@as(usize, 256 + 2 * 8 * 2048 * 2), s.byte_offset);
}

test "types: IEEE-754 RNE f32 <-> bf16 round-trip" {
    const cases = [_]f32{ 0.0, -0.0, 1.0, -1.5, 3.140625, 1024.0, -65536.0 };
    for (cases) |v| {
        const bf = qs.f32ToBf16(v);
        const back = qs.bf16ToF32(bf);
        try std.testing.expectEqual(v, back);
    }
    // Round-to-nearest-even tie check: 1.0 + 2^-8 (exact midpoint between 0x3f80 and 0x3f81 -> even 0x3f80)
    const tie_even: f32 = @bitCast(@as(u32, 0x3f80_8000));
    try std.testing.expectEqual(@as(u16, 0x3f80), qs.f32ToBf16(tie_even));
    // Tie to odd -> rounds up to even 0x3f82
    const tie_odd: f32 = @bitCast(@as(u32, 0x3f81_8000));
    try std.testing.expectEqual(@as(u16, 0x3f82), qs.f32ToBf16(tie_odd));
}

test "buffer: WrapCache 16KB page boundary math" {
    const b1 = qs.WrapCache.computePageBounds(0x10004000, 32768);
    try std.testing.expectEqual(@as(usize, 0x10004000), b1.base);
    try std.testing.expectEqual(@as(usize, 0), b1.off);
    try std.testing.expectEqual(@as(usize, 32768), b1.len);

    // Unaligned pointer crossing page boundary
    const b2 = qs.WrapCache.computePageBounds(0x10003f00, 512);
    try std.testing.expectEqual(@as(usize, 0x10000000), b2.base);
    try std.testing.expectEqual(@as(usize, 0x3f00), b2.off);
    try std.testing.expectEqual(@as(usize, 32768), b2.len);
}

test "custom_kernel: MLX-compatible signature, shape_infos, attributes, and 31-slot guard" {
    const allocator = std.testing.allocator;
    const x = try qs.Tensor.initContiguous(null, 0, null, &.{ 4, 2048 }, .bfloat16);
    const meta = try qs.Tensor.initContiguous(null, 0, null, &.{4}, .int32);
    const y = try qs.Tensor.initContiguous(null, 0, null, &.{ 4, 2048 }, .bfloat16);

    const desc: qs.custom_kernel.KernelDesc = .{
        .name = "unit_test_kern",
        .input_names = &.{ "x", "meta" },
        .output_names = &.{"y"},
        .source =
        \\  const int M = x_shape[0];
        \\  const uint tid = thread_position_in_grid.x;
        \\  const uint lane = thread_index_in_simdgroup;
        \\  if (tid < uint(M) && lane == 0) y[tid] = x[tid] + bfloat16_t(meta[0] + K_DIM);
        ,
    };

    var gen = try qs.custom_kernel.generateSource(
        allocator,
        desc,
        &.{ x, meta },
        &.{y},
        &.{
            .{ .name = "K_DIM", .value = .{ .int = 64 } },
            .{ .name = "XT", .value = .{ .dtype = .bfloat16 } },
        },
    );
    defer gen.deinit(allocator);

    try std.testing.expect(gen.shape_infos[0].has_shape);
    try std.testing.expect(!gen.shape_infos[0].has_strides);
    try std.testing.expect(!gen.shape_infos[1].has_shape);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "const device bfloat16_t* x [[buffer(0)]]") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "const constant int* x_shape [[buffer(1)]]") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "const constant int32_t* meta [[buffer(2)]]") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "device bfloat16_t* y [[buffer(3)]]") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "uint3 thread_position_in_grid [[thread_position_in_grid]]") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "template <int K_DIM, typename XT>") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "<64, bfloat16_t>(") != null);
}

test "replay: command recording, inline bytes pool, and patch slot bounds" {
    var g = qs.ReplayGraph.init(std.testing.allocator);
    defer g.deinit();

    const dummy_pso: qs.Pipeline = .{
        .vt = qs.backend.defaultVTable(),
        .raw = @ptrFromInt(0x1234),
        .max_tg_threads = 1024,
        .simd_width = 32,
    };
    var b = g.beginCmd();
    try b.bindBuffer(0, @ptrFromInt(0x2000), 512);
    const param: u32 = 42;
    try b.bindBytes(1, std.mem.asBytes(&param));
    try b.bindPatchSlot(2, 0);
    b.setSharedMem(1024, 0);
    try b.finish(dummy_pso, .{ 16, 1, 1 }, .{ 64, 1, 1 }, true, false);

    try std.testing.expectEqual(@as(usize, 1), g.cmdCount());
    try std.testing.expectEqual(@as(usize, 3), g.bindings.items.len);
    try std.testing.expectEqual(@as(usize, 4), g.bytes_pool.items.len);
    try std.testing.expectEqual(@as(usize, 1024), g.cmds.items[0].tgmem_len);
    try std.testing.expectError(qs.Error.BufferSlotOverflow, b.bindPatchSlot(31, 0));
}

test "backend: HAL VTable selection and KernelBundle multi-target routing" {
    const bundle: qs.KernelBundle = .{
        .fn_name_z = "qs_rms_norm_bf16",
        .msl_source = "kernel void qs_rms_norm_bf16() {}",
        .cuda_source = "__global__ void qs_rms_norm_bf16() {}",
        .hip_source = "__global__ void qs_rms_norm_bf16() {}",
        .hsaco_binary = "HSACO_ELF",
    };
    try std.testing.expectEqual(qs.KernelLanguage.msl, bundle.sourceFor(.metal).?.lang);
    try std.testing.expectEqual(qs.KernelLanguage.cuda_c, bundle.sourceFor(.cuda).?.lang);
    try std.testing.expectEqual(qs.KernelLanguage.hip_c, bundle.sourceFor(.hip).?.lang);
    try std.testing.expectEqual(qs.KernelLanguage.hsaco, bundle.sourceFor(.rdna4_hsa).?.lang);

    // Canonical endpoint names & strict RDNA 4 parsing (reject generic "rdna" / "rdna3").
    try std.testing.expectEqualStrings("metal", qs.BackendKind.metal.endpointName());
    try std.testing.expectEqualStrings("cuda", qs.BackendKind.cuda.endpointName());
    try std.testing.expectEqualStrings("hip", qs.BackendKind.hip.endpointName());
    try std.testing.expectEqualStrings("rdna4", qs.BackendKind.rdna4_hsa.endpointName());
    try std.testing.expectEqual(@as(?qs.BackendKind, .metal), qs.BackendKind.fromEndpointName("metal"));
    try std.testing.expectEqual(@as(?qs.BackendKind, .cuda), qs.BackendKind.fromEndpointName("cuda"));
    try std.testing.expectEqual(@as(?qs.BackendKind, .hip), qs.BackendKind.fromEndpointName("hip"));
    try std.testing.expectEqual(@as(?qs.BackendKind, .rdna4_hsa), qs.BackendKind.fromEndpointName("rdna4"));
    try std.testing.expectEqual(@as(?qs.BackendKind, .rdna4_hsa), qs.BackendKind.fromEndpointName("rdna4_hsa"));
    try std.testing.expectEqual(@as(?qs.BackendKind, null), qs.BackendKind.fromEndpointName("rdna"));
    try std.testing.expectEqual(@as(?qs.BackendKind, null), qs.BackendKind.fromEndpointName("rdna3"));
    try std.testing.expectEqual(@as(?qs.BackendKind, null), qs.BackendKind.fromEndpointName(""));
    try std.testing.expectEqual(@as(u8, 4), @intFromEnum(qs.MatrixAccel.amd_rdna4_wmma));

    // Keep the headless suite driver-free. Real device creation is covered by cuda_driver_test.
    try std.testing.expectEqual(qs.BackendKind.cuda, qs.backend.cuda.vtable.kind);
    if (comptime @import("builtin").os.tag != .linux) {
        try std.testing.expectError(qs.Error.UnsupportedOperation, qs.Device.initBackend(.cuda));
    }
    try std.testing.expectError(qs.Error.UnsupportedOperation, qs.Device.initBackend(.hip));
    try std.testing.expectError(qs.Error.UnsupportedOperation, qs.Device.initBackend(.rdna4_hsa));
}

test "backend.rdna4_hsa: strict GFX12 ISA guard accepts RDNA 4 and rejects RDNA 1-3.5 / CDNA" {
    const rdna4 = qs.backend.rdna4_hsa;
    try std.testing.expectEqualStrings("gfx1201", rdna4.DEFAULT_MCPU);
    try std.testing.expectEqual(@as(u32, 32), rdna4.WAVE_SIZE);
    try std.testing.expectEqual(@as(u32, 64 * 1024), rdna4.LDS_BYTES_PER_CU);
    try std.testing.expect(rdna4.SUPPORTS_DYNAMIC_VGPR);

    try std.testing.expect(rdna4.isSupportedRdna4Isa("gfx1200"));
    try std.testing.expect(rdna4.isSupportedRdna4Isa("gfx1201"));
    try std.testing.expect(rdna4.isSupportedRdna4Isa("gfx1202"));
    try std.testing.expect(rdna4.isSupportedRdna4Isa("gfx120x"));
    try std.testing.expect(rdna4.isSupportedRdna4Isa("gfx12"));
    try std.testing.expect(rdna4.isSupportedRdna4Isa("gfx1201:xnack-"));

    // Explicitly reject RDNA 1/2/3/3.5 and CDNA ISAs.
    try std.testing.expect(!rdna4.isSupportedRdna4Isa("gfx1010"));
    try std.testing.expect(!rdna4.isSupportedRdna4Isa("gfx1030"));
    try std.testing.expect(!rdna4.isSupportedRdna4Isa("gfx1100"));
    try std.testing.expect(!rdna4.isSupportedRdna4Isa("gfx1101"));
    try std.testing.expect(!rdna4.isSupportedRdna4Isa("gfx1151"));
    try std.testing.expect(!rdna4.isSupportedRdna4Isa("gfx90a"));
    try std.testing.expect(!rdna4.isSupportedRdna4Isa("gfx942"));
    try std.testing.expect(!rdna4.isSupportedRdna4Isa(""));
    try std.testing.expect(!rdna4.isSupportedRdna4Isa("gfx1201:"));
    try std.testing.expect(!rdna4.isSupportedRdna4Isa("gfx12000"));
    try std.testing.expect(!rdna4.isSupportedRdna4Isa("GFX1201"));
}

test "ext.plugin_registry: register, invoke, re-entrant compose, arity/backend/determinism guards, deinit" {
    const ext = qs.ext;
    var reg = ext.PluginRegistry.init(std.testing.allocator);
    defer reg.deinit();

    const State = struct {
        calls: usize = 0,
        deinit_calls: usize = 0,
    };
    var st: State = .{};

    const addOp = struct {
        fn invoke(ctx: *ext.QsOpContext, ud: ?*anyopaque) callconv(.c) c_int {
            const s: *State = @ptrCast(@alignCast(ud.?));
            s.calls += 1;
            if (ctx.params_ptr) |pp| {
                if (ctx.params_len == @sizeOf(u32)) {
                    const delta = @as(*const u32, @ptrCast(@alignCast(pp))).*;
                    s.calls += delta;
                }
            }
            return 0;
        }
        fn deinit(ud: ?*anyopaque) callconv(.c) void {
            const s: *State = @ptrCast(@alignCast(ud.?));
            s.deinit_calls += 1;
        }
    };

    const compositeOp = struct {
        fn invoke(ctx: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            const host = ctx.host orelse return -1;
            var sub_in: [1]ext.QsTensorView = .{.{}};
            var sub_out: [1]ext.QsTensorView = .{.{}};
            var sub_ctx = ctx.*;
            sub_ctx.inputs = &sub_in;
            sub_ctx.num_inputs = 1;
            sub_ctx.outputs = &sub_out;
            sub_ctx.num_outputs = 1;
            return host.invoke_op(host.registry, "acme.add_one", &sub_ctx);
        }
    };

    try reg.registerOp(.{
        .name = "acme.add_one",
        .backends_mask = ext.QS_BACKEND_MASK_METAL | ext.QS_BACKEND_MASK_CUDA,
        .min_inputs = 1,
        .max_inputs = 2,
        .num_outputs = 1,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC | ext.QS_OP_FLAG_REPLAYABLE,
        .userdata = @ptrCast(&st),
        .invoke = &addOp.invoke,
        .deinit = &addOp.deinit,
    });
    try std.testing.expect(reg.hasOp("acme.add_one"));
    try std.testing.expectEqual(@as(usize, 1), reg.opCount());

    // Duplicate registration without ALLOW_OVERRIDE fails.
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.registerOp(.{
        .name = "acme.add_one",
        .invoke = &addOp.invoke,
    }));

    // Invoke with matching arity + backend + params.
    const delta: u32 = 4;
    var in_tvs: [1]ext.QsTensorView = .{.{}};
    var out_tvs: [1]ext.QsTensorView = .{.{}};
    var ctx: ext.QsOpContext = .{
        .backend_kind = @intFromEnum(ext.BackendKind.metal),
        .inputs = &in_tvs,
        .num_inputs = 1,
        .outputs = &out_tvs,
        .num_outputs = 1,
        .params_ptr = @ptrCast(&delta),
        .params_len = @sizeOf(u32),
    };
    try reg.invokeOp("acme.add_one", &ctx);
    try std.testing.expectEqual(@as(usize, 5), st.calls);

    // Arity mismatch and unsupported backend are rejected before calling invoke.
    var bad_arity = ctx;
    bad_arity.num_inputs = 0;
    try std.testing.expectError(qs.Error.InvalidShape, reg.invokeOp("acme.add_one", &bad_arity));
    var bad_be = ctx;
    bad_be.backend_kind = @intFromEnum(ext.BackendKind.rdna4_hsa);
    try std.testing.expectError(qs.Error.BackendUnavailable, reg.invokeOp("acme.add_one", &bad_be));

    // Re-entrant composite op invoking another registered op must not deadlock.
    try reg.registerOp(.{
        .name = "acme.composite",
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 4,
        .num_outputs = 1,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .invoke = &compositeOp.invoke,
    });
    var comp_ctx: ext.QsOpContext = .{
        .backend_kind = @intFromEnum(ext.BackendKind.metal),
        .num_inputs = 0,
        .outputs = &out_tvs,
        .num_outputs = 1,
    };
    try reg.invokeOp("acme.composite", &comp_ctx);
    try std.testing.expectEqual(@as(usize, 6), st.calls);

    // Determinism policy rejects nondeterministic ops.
    reg.require_deterministic = true;
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.registerOp(.{
        .name = "acme.nondet",
        .flags = 0,
        .invoke = &compositeOp.invoke,
    }));

    // List op names & verify unregister invokes `deinit`.
    var names: [4][*:0]const u8 = undefined;
    try std.testing.expectEqual(@as(usize, 2), reg.listOpNames(&names));
    try std.testing.expect(reg.unregisterOp("acme.add_one"));
    try std.testing.expectEqual(@as(usize, 1), st.deinit_calls);
    try std.testing.expect(!reg.hasOp("acme.add_one"));

    // Verify `QsTensorView.fromTensor`/`toTensor` round-trip, negative shape rejection, and `invokeTensors`.
    const sample_t = try qs.Tensor.initContiguous(@ptrFromInt(0x4000), 64, null, &.{ 2, 8 }, .bfloat16);
    var tv = ext.QsTensorView.fromTensor(sample_t);
    const rt_t = try tv.toTensor();
    try std.testing.expectEqual(sample_t.dtype, rt_t.dtype);
    try std.testing.expectEqualSlices(i32, sample_t.shape[0..2], rt_t.shape[0..2]);

    var bad_dt = tv;
    bad_dt.dtype = 250;
    try std.testing.expectError(qs.Error.InvalidDType, bad_dt.toTensor());
    var bad_sh = tv;
    bad_sh.shape[0] = -1;
    try std.testing.expectError(qs.Error.InvalidShape, bad_sh.toTensor());

    var out_t = sample_t;
    out_t.patch_id = 3;
    out_t.patch_rel_offset = 128;
    const noopOp = struct {
        fn run(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    };
    try reg.registerOp(.{
        .name = "acme.tensor_noop",
        .min_inputs = 1,
        .max_inputs = 1,
        .num_outputs = 1,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .invoke = &noopOp.run,
    });
    var outs = [_]qs.Tensor{out_t};
    try reg.invokeTensors("acme.tensor_noop", null, null, null, null, &.{sample_t}, &outs, null);
    try std.testing.expectEqual(@as(?u16, 3), outs[0].patch_id);
    try std.testing.expectEqual(@as(usize, 128), outs[0].patch_rel_offset);
}

test "ext.plugin_registry: per-backend and hierarchical endpoint symbol resolution" {
    const ext = qs.ext;
    const allocator = std.testing.allocator;

    try std.testing.expectEqualStrings("qs_plugin_init_metal", ext.initSymbolForBackend(.metal));
    try std.testing.expectEqualStrings("qs_plugin_init_cuda", ext.initSymbolForBackend(.cuda));
    try std.testing.expectEqualStrings("qs_plugin_init_hip", ext.initSymbolForBackend(.hip));
    try std.testing.expectEqualStrings("qs_plugin_init_rdna4", ext.initSymbolForBackend(.rdna4_hsa));

    try std.testing.expectEqualStrings("qs_plugin_shutdown_metal", ext.shutdownSymbolForBackend(.metal));
    try std.testing.expectEqualStrings("qs_plugin_shutdown_cuda", ext.shutdownSymbolForBackend(.cuda));
    try std.testing.expectEqualStrings("qs_plugin_shutdown_hip", ext.shutdownSymbolForBackend(.hip));
    try std.testing.expectEqualStrings("qs_plugin_shutdown_rdna4", ext.shutdownSymbolForBackend(.rdna4_hsa));

    const cpu_init = try ext.initSymbolForEndpoint(allocator, "cpu");
    defer allocator.free(cpu_init);
    try std.testing.expectEqualStrings("qs_plugin_init_cpu", cpu_init);

    const nax_init = try ext.initSymbolForEndpoint(allocator, "metal-nax");
    defer allocator.free(nax_init);
    try std.testing.expectEqualStrings("qs_plugin_init_metal_nax", nax_init);

    const nax_shut = try ext.shutdownSymbolForEndpoint(allocator, "metal-nax");
    defer allocator.free(nax_shut);
    try std.testing.expectEqualStrings("qs_plugin_shutdown_metal_nax", nax_shut);

    try std.testing.expectError(qs.Error.InvalidShape, ext.initSymbolForEndpoint(allocator, ""));
    try std.testing.expectError(qs.Error.InvalidShape, ext.initSymbolForEndpoint(allocator, "Metal-NAX"));
    try std.testing.expectError(qs.Error.InvalidShape, ext.initSymbolForEndpoint(allocator, "-metal"));
    try std.testing.expectError(qs.Error.InvalidShape, ext.initSymbolForEndpoint(allocator, "metal-"));
    try std.testing.expectError(qs.Error.InvalidShape, ext.initSymbolForEndpoint(allocator, "metal--nax"));
    try std.testing.expectError(qs.Error.InvalidShape, ext.initSymbolForEndpoint(allocator, "rdna4_-gfx1201"));
    try std.testing.expectError(qs.Error.InvalidShape, ext.initSymbolForEndpoint(allocator, "metal/nax"));

    // Hierarchical fallback chain: rdna4-gfx1201 -> rdna4 -> default
    const cands = try ext.resolveEndpointCandidates(allocator, "rdna4-gfx1201");
    defer ext.freeEndpointCandidates(allocator, cands);
    try std.testing.expectEqual(@as(usize, 3), cands.len);
    try std.testing.expectEqualStrings("rdna4-gfx1201", cands[0].endpoint);
    try std.testing.expectEqualStrings("qs_plugin_init_rdna4_gfx1201", cands[0].init_symbol);
    try std.testing.expectEqualStrings("qs_plugin_shutdown_rdna4_gfx1201", cands[0].shutdown_symbol);
    try std.testing.expectEqualStrings("rdna4", cands[1].endpoint);
    try std.testing.expectEqualStrings("qs_plugin_init_rdna4", cands[1].init_symbol);
    try std.testing.expectEqualStrings("qs_plugin_shutdown_rdna4", cands[1].shutdown_symbol);
    try std.testing.expectEqualStrings("default", cands[2].endpoint);
    try std.testing.expectEqualStrings("qs_plugin_init", cands[2].init_symbol);
    try std.testing.expectEqualStrings("qs_plugin_shutdown", cands[2].shutdown_symbol);

    // Single-level endpoint: metal -> default
    const m_cands = try ext.resolveEndpointCandidates(allocator, "metal");
    defer ext.freeEndpointCandidates(allocator, m_cands);
    try std.testing.expectEqual(@as(usize, 2), m_cands.len);
    try std.testing.expectEqualStrings("metal", m_cands[0].endpoint);
    try std.testing.expectEqualStrings("qs_plugin_init_metal", m_cands[0].init_symbol);
    try std.testing.expectEqualStrings("default", m_cands[1].endpoint);
    try std.testing.expectEqualStrings("qs_plugin_init", m_cands[1].init_symbol);

    // 3-level hierarchy: metal-apple10-nax -> metal-apple10 -> metal -> default
    const deep = try ext.resolveEndpointCandidates(allocator, "metal-apple10-nax");
    defer ext.freeEndpointCandidates(allocator, deep);
    try std.testing.expectEqual(@as(usize, 4), deep.len);
    try std.testing.expectEqualStrings("qs_plugin_init_metal_apple10_nax", deep[0].init_symbol);
    try std.testing.expectEqualStrings("qs_plugin_init_metal_apple10", deep[1].init_symbol);
    try std.testing.expectEqualStrings("qs_plugin_init_metal", deep[2].init_symbol);
    try std.testing.expectEqualStrings("qs_plugin_init", deep[3].init_symbol);

    // Headless loader guard paths (invalid args / nonexistent library).
    var reg = ext.PluginRegistry.init(allocator);
    defer reg.deinit();
    var inspect_buf: [64]u8 = undefined;
    try std.testing.expectEqual(@as(?[]const u8, null), reg.pluginEndpoint(0, &inspect_buf));
    try std.testing.expectEqual(@as(?[]const u8, null), reg.pluginEntrySymbol(0, &inspect_buf));

    try std.testing.expectError(qs.Error.InvalidShape, reg.loadPluginWithEntrypoint("/nonexistent.dylib", "", null));
    try std.testing.expectError(qs.Error.InvalidShape, reg.loadPluginWithEntrypoint("/nonexistent.dylib", "qs_plugin_init", ""));
    try std.testing.expectError(qs.Error.PluginLoadFailed, reg.loadPluginWithEntrypoint("/nonexistent/qs_missing.dylib", "qs_plugin_init_rdna4", null));
    try std.testing.expectError(qs.Error.PluginLoadFailed, reg.loadPluginForBackend("/nonexistent/qs_missing.dylib", .rdna4_hsa));
    try std.testing.expectError(qs.Error.InvalidShape, reg.loadPluginForEndpoint("/nonexistent/qs_missing.dylib", "INVALID!"));
    try std.testing.expectError(qs.Error.PluginLoadFailed, reg.loadPluginForEndpoint("/nonexistent/qs_missing.dylib", "rdna4-gfx1201"));
}

test "mlx_compat: exact mlx-c enum values and optional struct ABI layout" {
    try std.testing.expectEqual(@as(c_int, 11), @intFromEnum(qs.mlx.mlx_dtype.float64));
    try std.testing.expectEqual(@as(c_int, 12), @intFromEnum(qs.mlx.mlx_dtype.bfloat16));
    try std.testing.expectEqual(@as(c_int, 13), @intFromEnum(qs.mlx.mlx_dtype.complex64));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(qs.mlx.mlx_optional_int));
}

test "weights: SafetensorsFile.parseBuffer valid BF16/F32 and malformed bounds rejection" {
    const hdr =
        \\{"__metadata__":{"format":"pt"},"w":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[8,16]}}
    ;
    var raw: [512]u8 align(std.heap.page_size_min) = @splat(0);
    std.mem.writeInt(u64, raw[0..8], hdr.len, .little);
    @memcpy(raw[8 .. 8 + hdr.len], hdr);
    const base = 8 + hdr.len;
    // Write recognizable bytes in w (8 bytes) and b (8 bytes).
    raw[base + 0] = 0x80;
    raw[base + 1] = 0x3F;
    raw[base + 8] = 0x00;
    raw[base + 11] = 0x40;

    var sf = try qs.weights.SafetensorsFile.parseBuffer(std.testing.allocator, raw[0 .. base + 16], false);
    defer sf.deinit(null);
    try std.testing.expectEqual(@as(usize, 2), sf.tensorCount());

    const w_meta = sf.getMeta("w").?;
    try std.testing.expectEqual(qs.DType.bfloat16, w_meta.dtype);
    try std.testing.expectEqual(@as(u8, 2), w_meta.ndim);
    try std.testing.expectEqual(@as(i32, 2), w_meta.shape[0]);
    try std.testing.expectEqual(@as(i32, 2), w_meta.shape[1]);
    const w_bytes = sf.getBytes("w").?;
    try std.testing.expectEqual(@as(usize, 8), w_bytes.len);
    try std.testing.expectEqual(@as(u8, 0x80), w_bytes[0]);
    try std.testing.expectEqual(@as(u8, 0x3F), w_bytes[1]);

    // Truncated payload must be rejected with InvalidShape.
    try std.testing.expectError(
        qs.Error.InvalidShape,
        qs.weights.SafetensorsFile.parseBuffer(std.testing.allocator, raw[0 .. base + 12], false),
    );

    // Mismatched byte span vs shape*dtype must be rejected.
    const bad_hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,4]}}";
    std.mem.writeInt(u64, raw[0..8], bad_hdr.len, .little);
    @memcpy(raw[8 .. 8 + bad_hdr.len], bad_hdr);
    try std.testing.expectError(
        qs.Error.InvalidShape,
        qs.weights.SafetensorsFile.parseBuffer(std.testing.allocator, raw[0 .. 8 + bad_hdr.len + 8], false),
    );

    // `__metadata__` string entries are retained and exposed.
    try std.testing.expectEqualStrings("pt", sf.getMetadata("format").?);
    try std.testing.expect(sf.getMetadata("missing") == null);
}

test "weights: Safetensors __metadata__ validation and F8_E4M3/F8_E5M2/F64 dtypes" {
    const alloc = std.testing.allocator;
    const hdr =
        \\{"__metadata__":{"format":"pt","quant":"hint8"},"a":{"dtype":"F8_E4M3","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"F8_E5M2","shape":[1,2],"data_offsets":[2,4]},"c":{"dtype":"F64","shape":[1],"data_offsets":[4,12]}}
    ;
    const buf = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), 8 + hdr.len + 12);
    defer alloc.free(buf);
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8 .. 8 + hdr.len], hdr);
    @memset(buf[8 + hdr.len ..], 0);

    var sf = try qs.weights.SafetensorsFile.parseBuffer(alloc, buf, false);
    defer sf.deinit(null);
    try std.testing.expectEqual(@as(usize, 3), sf.tensorCount());
    try std.testing.expectEqualStrings("pt", sf.getMetadata("format").?);
    try std.testing.expectEqualStrings("hint8", sf.getMetadata("quant").?);

    // FP8 and F64 have no exact qs.DType: `dtype` is null so consumers never
    // silently treat them as uint8/uint64; `raw_dtype` is the truth.
    const a = sf.getMeta("a").?;
    try std.testing.expect(a.dtype == null);
    try std.testing.expectEqual(qs.weights.DTypeTag.f8_e4m3, a.raw_dtype);
    try std.testing.expect(a.raw_dtype.isFp8());
    try std.testing.expect(qs.weights.dtypeTagToDType(a.raw_dtype) == null);
    try std.testing.expectEqual(@as(usize, 1), a.raw_dtype.byteSize());
    try std.testing.expectEqual(@as(usize, 2), sf.getBytes("a").?.len);

    const b = sf.getMeta("b").?;
    try std.testing.expect(b.dtype == null);
    try std.testing.expectEqual(qs.weights.DTypeTag.f8_e5m2, b.raw_dtype);
    try std.testing.expect(qs.weights.dtypeTagToDType(b.raw_dtype) == null);
    try std.testing.expectEqual(@as(usize, 2), sf.getBytes("b").?.len);

    const c = sf.getMeta("c").?;
    try std.testing.expect(c.dtype == null);
    try std.testing.expectEqual(qs.weights.DTypeTag.float64, c.raw_dtype);
    try std.testing.expect(qs.weights.dtypeTagToDType(c.raw_dtype) == null);
    try std.testing.expectEqual(@as(usize, 8), sf.getBytes("c").?.len);

    // F8 payload length must match one byte per element (not 4 like F32).
    const bad_f8 = "{\"w\":{\"dtype\":\"F8_E4M3\",\"shape\":[2],\"data_offsets\":[0,4]}}";
    const buf2 = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), 8 + bad_f8.len + 8);
    defer alloc.free(buf2);
    std.mem.writeInt(u64, buf2[0..8], bad_f8.len, .little);
    @memcpy(buf2[8 .. 8 + bad_f8.len], bad_f8);
    @memset(buf2[8 + bad_f8.len ..], 0);
    try std.testing.expectError(qs.Error.InvalidShape, qs.weights.SafetensorsFile.parseBuffer(alloc, buf2, false));

    // Non-object `__metadata__` and non-string metadata values are rejected.
    const bad_meta_1 = "{\"__metadata__\":[\"x\"],\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}";
    const bad_meta_2 = "{\"__metadata__\":{\"k\":1},\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}";
    for ([_][]const u8{ bad_meta_1, bad_meta_2 }) |text| {
        const b3 = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), 8 + text.len + 1);
        defer alloc.free(b3);
        std.mem.writeInt(u64, b3[0..8], text.len, .little);
        @memcpy(b3[8 .. 8 + text.len], text);
        b3[8 + text.len] = 0;
        try std.testing.expectError(qs.Error.InvalidShape, qs.weights.SafetensorsFile.parseBuffer(alloc, b3, false));
    }
}

test "backend.registry: QsBackendVTable C ABI exporter and dynamic registration" {
    const reg = qs.BackendRegistry;
    const metal_c = reg.exportZigVTable(&qs.backend.metal.vtable, "quickmetal", "0.1.0");
    const cuda_c = reg.exportZigVTable(&qs.backend.cuda.vtable, "quickcuda", "0.1.0");
    const rdna4_c = reg.exportZigVTable(&qs.backend.rdna4_hsa.vtable, "quickrdna4", "0.1.0");
    const hip_c = reg.exportZigVTable(&qs.backend.hip.vtable, "quickhip", "0.1.0");

    try std.testing.expectEqual(@as(u32, @sizeOf(reg.QsBackendVTable)), metal_c.struct_size);
    try std.testing.expectEqual(@as(u8, @intFromEnum(qs.BackendKind.metal)), metal_c.kind);
    try std.testing.expectEqual(@as(u8, @intFromEnum(qs.BackendKind.cuda)), cuda_c.kind);
    try std.testing.expectEqual(@as(u8, @intFromEnum(qs.BackendKind.rdna4_hsa)), rdna4_c.kind);
    try std.testing.expectEqual(@as(u8, @intFromEnum(qs.BackendKind.hip)), hip_c.kind);
    try std.testing.expectEqualStrings("quickrdna4", std.mem.span(rdna4_c.name));

    // Backend filename discovery accepts quickrdna4 and rejects generic quickrdna.
    try std.testing.expect(reg.isBackendLibFilename("libquickrdna4.dylib", ".dylib"));
    try std.testing.expect(reg.isBackendLibFilename("libquickrdna4.so", ".so"));
    try std.testing.expect(reg.isBackendLibFilename("quickrdna4.dylib", ".dylib"));
    try std.testing.expect(reg.isBackendLibFilename("quickrdna4.so", ".so"));
    try std.testing.expect(reg.isBackendLibFilename("libquickmetal.dylib", ".dylib"));
    try std.testing.expect(!reg.isBackendLibFilename("libquickrdna.dylib", ".dylib"));
    try std.testing.expect(!reg.isBackendLibFilename("libquickrdna.so", ".so"));
    try std.testing.expect(!reg.isBackendLibFilename("libquickstream.dylib", ".dylib"));

    // In-process VTable override & lookup.
    qs.registerBackendVTable(&qs.backend.rdna4_hsa.vtable);
    try std.testing.expect(reg.isDynamicallyLoaded(.rdna4_hsa));
    try std.testing.expectEqual(qs.BackendKind.rdna4_hsa, qs.backend.getVTable(.rdna4_hsa).kind);
}

test "native llm: projection contracts and backend preflight" {
    const llm = qs.llm;
    const w = try qs.Tensor.initContiguous(null, 0, null, &.{ 8, 64 }, .bfloat16);
    try std.testing.expectEqual(8, try llm.outputWidth(.{ .weight = w, .format = .bf16_nt }, 64));
    try std.testing.expectEqual(64, try llm.outputWidth(.{ .weight = w, .format = .bf16_nn }, 8));
    try std.testing.expectError(error.InvalidShape, llm.outputWidth(.{ .weight = w, .format = .bf16_nt }, 8));
    const codes = try qs.Tensor.initContiguous(null, 0, null, &.{ 8, 8 }, .uint32);
    const sb = try qs.Tensor.initContiguous(null, 0, null, &.{ 8, 1 }, .bfloat16);
    var q: llm.Weight = .{ .format = .q4_g64_affine, .weight = codes, .scales = sb };
    try std.testing.expectError(error.InvalidShape, llm.outputWidth(q, 64));
    q.biases = sb;
    try std.testing.expectEqual(8, try llm.outputWidth(q, 64));
    q.scales = w;
    try std.testing.expectError(error.InvalidShape, llm.outputWidth(q, 64));
    try std.testing.expect(llm.firstUnsupported(.metal, .fast_lossless, &.{ .{ .op = .linear }, .{ .op = .gated } }) == null);
    const cuda_ops = [_]llm.Requirement{ .{ .op = .rms_norm }, .{ .op = .gated } };
    try std.testing.expect(llm.firstUnsupported(.cuda, .fast_lossless, &cuda_ops) == null);
    try std.testing.expectEqual(0, llm.firstUnsupported(.cuda, .fast_lossless, &.{.{ .op = .gated, .dtype = .float32 }}).?);
    try std.testing.expectEqual(1, llm.firstUnsupported(.cuda, .fast_lossless, &.{ .{ .op = .rms_norm, .dtype = .float32 }, .{ .op = .linear } }).?);
}

test "Tensor.tryReshapeView zero-copy strided views and copy fallbacks" {
    // 1. Full-Attn q_proj slice [1, 17724, 8192] from joined_qkvi [1, 17724, 9856] -> [1, 17724, 16, 512]
    const dummy_inline: u32 = 0x12345678;
    const q_proj: qs.Tensor = .{
        .byte_offset = 1024,
        .inline_ptr = &dummy_inline,
        .patch_id = 7,
        .patch_rel_offset = 256,
        .dtype = .bfloat16,
        .ndim = 3,
        .shape = .{ 1, 17724, 8192, 0, 0, 0, 0, 0 },
        .strides = .{ 17724 * 9856, 9856, 1, 0, 0, 0, 0, 0 },
    };
    const qg = q_proj.tryReshapeView(&.{ 1, 17724, 16, 512 }) orelse return error.ExpectedZeroCopyView;
    try std.testing.expectEqual(@as(u8, 4), qg.ndim);
    try std.testing.expectEqualSlices(i32, &.{ 1, 17724, 16, 512 }, qg.shapeSlice());
    try std.testing.expectEqualSlices(i64, &.{ 17724 * 9856, 9856, 512, 1 }, qg.stridesSlice());
    try std.testing.expectEqual(@as(usize, 1024), qg.byte_offset);
    try std.testing.expectEqual(@as(?*const anyopaque, &dummy_inline), qg.inline_ptr);
    try std.testing.expectEqual(@as(?u16, 7), qg.patch_id);
    try std.testing.expectEqual(@as(usize, 256), qg.patch_rel_offset);

    // 2. Non-contiguous outer + inner split with inserted/removed unit axes
    const gdn_z: qs.Tensor = .{
        .dtype = .bfloat16,
        .ndim = 3,
        .shape = .{ 1, 128, 4096, 0, 0, 0, 0, 0 },
        .strides = .{ 128 * 12352, 12352, 1, 0, 0, 0, 0, 0 },
    };
    const z4 = gdn_z.tryReshapeView(&.{ 128, 1, 32, 128, 1 }) orelse return error.ExpectedZeroCopyView;
    try std.testing.expectEqual(@as(u8, 5), z4.ndim);
    try std.testing.expectEqualSlices(i32, &.{ 128, 1, 32, 128, 1 }, z4.shapeSlice());
    try std.testing.expectEqual(@as(i64, 12352), z4.strides[0]);
    try std.testing.expectEqual(@as(i64, 128), z4.strides[2]);
    try std.testing.expectEqual(@as(i64, 1), z4.strides[3]);

    // 3. Merging across a non-contiguous stride boundary MUST return null (forces copy)
    try std.testing.expect(gdn_z.tryReshapeView(&.{ 128 * 32, 128 }) == null);

    // 4. Broadcasted stride=0 dim split is valid; cross-boundary merge with non-zero stride is rejected
    const bcast: qs.Tensor = .{
        .dtype = .float32,
        .ndim = 2,
        .shape = .{ 4, 8, 0, 0, 0, 0, 0, 0 },
        .strides = .{ 0, 1, 0, 0, 0, 0, 0, 0 },
    };
    const b_split = bcast.tryReshapeView(&.{ 2, 2, 8 }) orelse return error.ExpectedZeroCopyView;
    try std.testing.expectEqualSlices(i64, &.{ 0, 0, 1 }, b_split.stridesSlice());
    try std.testing.expect(bcast.tryReshapeView(&.{ 8, 4 }) == null);

    // 5. Negative stride split is exact
    const neg_t: qs.Tensor = .{
        .dtype = .float32,
        .ndim = 1,
        .shape = .{ 4, 0, 0, 0, 0, 0, 0, 0 },
        .strides = .{ -1, 0, 0, 0, 0, 0, 0, 0 },
    };
    const neg2 = neg_t.tryReshapeView(&.{ 2, 2 }) orelse return error.ExpectedZeroCopyView;
    try std.testing.expectEqualSlices(i64, &.{ -2, -1 }, neg2.stridesSlice());

    // 6. 0-D scalar <-> [1] round-trip, row-contiguous, and non-contiguous zero-element tensor
    const scalar = try qs.Tensor.initContiguous(null, 64, null, &.{}, .float32);
    const s1 = scalar.tryReshapeView(&.{1}) orelse return error.ExpectedZeroCopyView;
    try std.testing.expectEqualSlices(i32, &.{1}, s1.shapeSlice());
    const s0 = s1.tryReshapeView(&.{}) orelse return error.ExpectedZeroCopyView;
    try std.testing.expectEqual(@as(u8, 0), s0.ndim);
    try std.testing.expectEqual(@as(usize, 64), s0.byte_offset);

    const empty_strided: qs.Tensor = .{
        .dtype = .bfloat16,
        .ndim = 2,
        .shape = .{ 0, 4, 0, 0, 0, 0, 0, 0 },
        .strides = .{ 16, 1, 0, 0, 0, 0, 0, 0 },
    };
    const e2 = empty_strided.tryReshapeView(&.{ 0, 2, 2 }) orelse return error.ExpectedZeroCopyView;
    try std.testing.expectEqualSlices(i32, &.{ 0, 2, 2 }, e2.shapeSlice());
}

test "mlx_compat: parseBoolEnvDefaultTrue defaults ON and honors 0/false/off" {
    try std.testing.expect(qs.mlx.parseBoolEnvDefaultTrue(null));
    try std.testing.expect(qs.mlx.parseBoolEnvDefaultTrue(""));
    try std.testing.expect(qs.mlx.parseBoolEnvDefaultTrue("1"));
    try std.testing.expect(qs.mlx.parseBoolEnvDefaultTrue("true"));
    try std.testing.expect(qs.mlx.parseBoolEnvDefaultTrue("on"));
    try std.testing.expect(!qs.mlx.parseBoolEnvDefaultTrue("0"));
    try std.testing.expect(!qs.mlx.parseBoolEnvDefaultTrue(" 0 \n"));
    try std.testing.expect(!qs.mlx.parseBoolEnvDefaultTrue("false"));
    try std.testing.expect(!qs.mlx.parseBoolEnvDefaultTrue("\toff\r\n"));
}

test "pool: parseWarmPoolEnv handles null, zero, valid MB, whitespace, invalid, and overflow" {
    const def = qs.pool.DEFAULT_WARM_POOL_BYTES;
    try std.testing.expectEqual(@as(usize, 64 * 1024 * 1024), def);
    try std.testing.expectEqual(@as(usize, 16 * 1024), qs.pool.WARM_PAGE_STRIDE);
    try std.testing.expectEqual(qs.pool.WarmSpec, qs.SlabPool.WarmSpec);
    try std.testing.expectEqual(qs.pool.WarmSpec, qs.WarmSpec);

    // Default fallback on null or blank
    try std.testing.expectEqual(def, qs.pool.parseWarmPoolEnv(null));
    try std.testing.expectEqual(def, qs.pool.parseWarmPoolEnv(""));
    try std.testing.expectEqual(def, qs.pool.parseWarmPoolEnv("   \t\r\n "));

    // Explicit disable via "0"
    try std.testing.expectEqual(@as(usize, 0), qs.pool.parseWarmPoolEnv("0"));
    try std.testing.expectEqual(@as(usize, 0), qs.pool.parseWarmPoolEnv("  0\t\n"));

    // Valid MiB values (with and without surrounding whitespace)
    try std.testing.expectEqual(@as(usize, 1024 * 1024), qs.pool.parseWarmPoolEnv("1"));
    try std.testing.expectEqual(@as(usize, 128 * 1024 * 1024), qs.pool.parseWarmPoolEnv("128"));
    try std.testing.expectEqual(@as(usize, 256 * 1024 * 1024), qs.pool.parseWarmPoolEnv(" \t256\r\n "));

    // Invalid strings fall back to default 64 MiB
    try std.testing.expectEqual(def, qs.pool.parseWarmPoolEnv("-1"));
    try std.testing.expectEqual(def, qs.pool.parseWarmPoolEnv("-64"));
    try std.testing.expectEqual(def, qs.pool.parseWarmPoolEnv("abc"));
    try std.testing.expectEqual(def, qs.pool.parseWarmPoolEnv("128mb"));
    try std.testing.expectEqual(def, qs.pool.parseWarmPoolEnv("12.5"));
    try std.testing.expectEqual(def, qs.pool.parseWarmPoolEnv("999999999999999999999999999999abc"));

    // Saturating overflow on MiB multiply and > maxInt(usize) digit strings
    try std.testing.expectEqual(std.math.maxInt(usize), qs.pool.parseWarmPoolEnv("17592186044416"));
    try std.testing.expectEqual(std.math.maxInt(usize), qs.pool.parseWarmPoolEnv("18446744073709551615"));
    try std.testing.expectEqual(std.math.maxInt(usize), qs.pool.parseWarmPoolEnv("999999999999999999999999999999"));
}

test "pool: half-step sizeClassFor (4 KiB..1 GiB) & unpooled >1 GiB exactness" {
    const MiB: usize = 1024 * 1024;
    // Strictly ascending & exact self-mapping across all 37 classes.
    try std.testing.expectEqual(@as(usize, 37), qs.pool.NUM_CLASSES);
    for (qs.pool.CLASS_SIZES, 0..) |sz, i| {
        if (i > 0) try std.testing.expect(sz > qs.pool.CLASS_SIZES[i - 1]);
        try std.testing.expectEqual(@as(?u8, @intCast(i)), qs.pool.sizeClassFor(sz));
        if (i > 0) {
            try std.testing.expectEqual(@as(?u8, @intCast(i)), qs.pool.sizeClassFor(qs.pool.CLASS_SIZES[i - 1] + 1));
        }
    }
    try std.testing.expectEqual(@as(?usize, 768 * MiB), qs.pool.classSize(qs.pool.sizeClassFor(576 * MiB).?));
    try std.testing.expectEqual(@as(?usize, 1024 * MiB), qs.pool.classSize(qs.pool.sizeClassFor(1024 * MiB).?));
    // >1 GiB bypasses pooling with exact allocation.
    try std.testing.expectEqual(@as(?u8, null), qs.pool.sizeClassFor(1024 * MiB + 1));
}

test "custom_kernel: computeShapeInfosWithHeader ignores inactive #if branches & comments (31-buffer QSA)" {
    const in_names = [_][]const u8{
        "qb", "nkb", "nvb", "blkb", "metab",
        "tk0", "tk1", "tk2", "tk3", "tk4", "tk5", "tk6", "tk7", "tk8", "tk9", "tk10", "tk11",
        "tv0", "tv1", "tv2", "tv3", "tv4", "tv5", "tv6", "tv7", "tv8", "tv9", "tv10", "tv11",
    };
    const src =
        \\#define QSA_KERNEL 37
        \\#define QSA_TREE_BATCH_NO_STRIDES 1
        \\#ifndef QSA_TREE_BATCH_SOLO
        \\#define QSA_TREE_BATCH_SOLO 0
        \\#endif
        \\// comment mentioning qb_shape and tk0_strides
        \\#if QSA_KERNEL == 1
        \\  int s = qb_shape[0] + blkb_ndim;
        \\#elif QSA_KERNEL == 37
        \\  #if QSA_TREE_BATCH_SOLO != 0
        \\    long st_s = qb_strides[1];
        \\  #elif QSA_TREE_BATCH_NO_STRIDES != 0
        \\    float acc = float(qb[0]) + float(tk0[0]) + float(tv11[0]);
        \\    pacc[0] = acc; pml[0] = acc;
        \\  #else
        \\    long st0 = tk0_strides[1] + tv0_strides[1];
        \\  #endif
        \\#endif
    ;
    var infos: [in_names.len]qs.custom_kernel.ShapeInfo = undefined;
    qs.custom_kernel.computeShapeInfosWithHeader("", src, &in_names, &infos);
    for (infos) |si| {
        try std.testing.expect(!si.has_shape);
        try std.testing.expect(!si.has_strides);
        try std.testing.expect(!si.has_ndim);
    }

    // Without QSA_TREE_BATCH_NO_STRIDES defined, conservative scanning must detect tk0_strides/tv0_strides.
    const src_with_strides =
        \\#define QSA_KERNEL 37
        \\#if QSA_KERNEL == 37
        \\  #if !QSA_TREE_BATCH_NO_STRIDES
        \\    long st0 = tk0_strides[1] + tv0_strides[1];
        \\  #endif
        \\#endif
    ;
    qs.custom_kernel.computeShapeInfosWithHeader("", src_with_strides, &in_names, &infos);
    try std.testing.expect(infos[5].has_strides); // tk0
    try std.testing.expect(infos[17].has_strides); // tv0
    try std.testing.expect(!infos[0].has_shape); // qb

    // Verify 29 inputs + 2 outputs = 31 buffers passes generateSource without BufferSlotOverflow!
    var ins: [29]qs.Tensor = undefined;
    for (&ins) |*t| {
        t.* = .{ .dtype = .bfloat16, .ndim = 2, .shape = .{ 4, 16, 0, 0, 0, 0, 0, 0 }, .strides = .{ 16, 1, 0, 0, 0, 0, 0, 0 } };
    }
    var outs: [2]qs.Tensor = undefined;
    for (&outs) |*t| {
        t.* = .{ .dtype = .float32, .ndim = 2, .shape = .{ 4, 16, 0, 0, 0, 0, 0, 0 }, .strides = .{ 16, 1, 0, 0, 0, 0, 0, 0 } };
    }
    var gen = try qs.custom_kernel.generateSource(std.testing.allocator, .{
        .name = "test_qsa_k37_ns",
        .input_names = &in_names,
        .output_names = &.{ "pacc", "pml" },
        .source = src,
        .header = "",
        .atomic_outputs = false,
    }, &ins, &outs, &.{});
    defer gen.deinit(std.testing.allocator);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "[[buffer(30)]]") != null);
    try std.testing.expect(std.mem.indexOf(u8, gen.source, "[[buffer(31)]]") == null);

    // Active `#define` macro RHS referencing `<iname>_shape` must be detected, while inactive `#define` is ignored.
    const macro_ins = [_][]const u8{ "ORDER", "DEAD" };
    const macro_src =
        \\#define MODE 2
        \\#if MODE == 1
        \\  #define BAD_LIM (int(DEAD_shape[0]))
        \\#elif MODE == 2
        \\  #define TNX_M2_ROW_LIM (int(ORDER_shape[0]) / 8)
        \\  int lim = TNX_M2_ROW_LIM;
        \\#endif
    ;
    var minfos: [2]qs.custom_kernel.ShapeInfo = undefined;
    qs.custom_kernel.computeShapeInfosWithHeader("", macro_src, &macro_ins, &minfos);
    try std.testing.expect(minfos[0].has_shape);
    try std.testing.expect(!minfos[1].has_shape);

    // Audit regression checks (P0-1, P0-2, P1-1, P2-1):
    // 1. Multi-line `\` continuations in `#if` and `#define`
    // 2. Function-like macro `#ifdef MY_OP`, `PRELUDE_MSL` `#ifdef METAL_FUNC`, and `__METAL_VERSION__`
    // 3. File-scope helper locals in `desc.header` (`const int64_t Q_strides[3]`) must NOT mark `has_strides`
    // 4. String literals `"bad Q_shape"` and `"/*"` must NOT pollute shape infos or block-comment state
    const hdr_helper =
        \\#define MY_OP(v) ((v) + 1)
        \\#define HDR_ROW_LIM \
        \\  (int(A_shape[0]))
        \\inline void helper_fn() {
        \\  const int64_t Q_strides[3] = {1, 2, 3};
        \\  (void)Q_strides;
        \\}
    ;
    const edge_src =
        \\#define K_SEL 2
        \\#if K_SEL == 1 \
        \\ || K_SEL == 2
        \\  int n = B_shape[0];
        \\#endif
        \\#ifdef MY_OP
        \\  int m = C_ndim;
        \\#endif
        \\#ifdef METAL_FUNC
        \\  int p = D_shape[0];
        \\#endif
        \\#if __METAL_VERSION__ >= 320
        \\  int mv = E_strides[0];
        \\#endif
        \\const char* s = "ignore Q_shape /* not a comment";
        \\int after_str = F_ndim;
    ;
    const edge_ins = [_][]const u8{ "A", "B", "C", "D", "E", "F", "Q" };
    var einfos: [edge_ins.len]qs.custom_kernel.ShapeInfo = undefined;
    qs.custom_kernel.computeShapeInfosWithHeader(hdr_helper, edge_src, &edge_ins, &einfos);
    try std.testing.expect(einfos[0].has_shape); // A from header `#define` RHS continuation
    try std.testing.expect(einfos[1].has_shape); // B from multi-line `#if`
    try std.testing.expect(einfos[2].has_ndim); // C from `#ifdef MY_OP` (function-like macro)
    try std.testing.expect(einfos[3].has_shape); // D from `#ifdef METAL_FUNC` (PRELUDE_MSL)
    try std.testing.expect(einfos[4].has_strides); // E from `__METAL_VERSION__` (unknown builtin -> conservative)
    try std.testing.expect(einfos[5].has_ndim); // F after string containing `/*`
    try std.testing.expect(!einfos[6].has_shape); // Q in string literal ignored
    try std.testing.expect(!einfos[6].has_strides); // Q_strides in header helper ignored
}

test "ext.scheduler: single-recording, abort, overlap, poison/reset, overflow, and Lean trace fixtures" {
    const Mock = struct {
        var fail_commit: bool = false;
        var fail_wait: bool = false;
        var event_counter: usize = 0;

        fn deviceInitDefault(_: *qs.DeviceInfo) qs.Error!*anyopaque {
            return @ptrFromInt(0x3000);
        }
        fn deviceRelease(_: *anyopaque) void {}
        fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x3100);
        }
        fn streamRelease(_: *anyopaque) void {}
        fn bufferAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            return .{ .raw = @ptrFromInt(0x1000), .host_ptr = null, .len = len, .domain = domain };
        }
        fn bufferWrapHostNoCopy(_: *anyopaque, _: *anyopaque, _: usize) qs.Error!*anyopaque {
            return @ptrFromInt(0x1100);
        }
        fn bufferRetain(buf: *anyopaque) ?*anyopaque {
            return buf;
        }
        fn bufferRelease(_: *anyopaque) void {}
        fn copyH2D(_: *anyopaque, _: *anyopaque, _: usize, _: []const u8) qs.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: usize) qs.Error!void {}
        fn kernelCompile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            return .{ .raw = @ptrFromInt(0x1200), .max_threads_per_block = 1024, .warp_size = 32 };
        }
        fn kernelRelease(_: *anyopaque) void {}
        fn eventCreate(_: *anyopaque) qs.Error!*anyopaque {
            event_counter += 1;
            return @ptrFromInt(0x2000 + event_counter * 16);
        }
        fn eventRelease(_: *anyopaque) void {}
        fn eventValue(_: *anyopaque) u64 {
            return 0;
        }
        fn eventSignalCpu(_: *anyopaque, _: u64) void {}
        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            return @ptrFromInt(0x4000);
        }
        fn cmdWaitEvent(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {}
        fn cmdSignalEvent(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {}
        fn cmdBeginCompute(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x4100);
        }
        fn encSetKernel(_: *anyopaque, _: *anyopaque) void {}
        fn encSetBuffer(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
        fn encSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
        fn encSetSharedMem(_: *anyopaque, _: usize, _: u32) void {}
        fn encBarrier(_: *anyopaque) void {}
        fn encLaunchBlocks(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn encLaunchThreads(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn encEnd(_: *anyopaque) void {}
        fn cmdCommitAsync(_: *anyopaque) qs.Error!void {
            if (fail_commit) return qs.Error.CommandBufferCommitFailed;
        }
        fn cmdWait(_: *anyopaque) qs.Error!qs.backend.Timing {
            if (fail_wait) return qs.Error.CommandBufferExecutionFailed;
            return .{};
        }
        fn cmdCommitAndWait(_: *anyopaque) qs.Error!qs.backend.Timing {
            if (fail_commit) return qs.Error.CommandBufferCommitFailed;
            if (fail_wait) return qs.Error.CommandBufferExecutionFailed;
            return .{};
        }
        fn cmdRelease(_: *anyopaque) void {}
        fn lastError() []const u8 {
            return "";
        }

        const vtable: qs.backend.VTable = .{
            .kind = .metal,
            .deviceInitDefault = deviceInitDefault,
            .deviceRelease = deviceRelease,
            .streamCreate = streamCreate,
            .streamRelease = streamRelease,
            .bufferAlloc = bufferAlloc,
            .bufferWrapHostNoCopy = bufferWrapHostNoCopy,
            .bufferRetain = bufferRetain,
            .bufferRelease = bufferRelease,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .kernelCompile = kernelCompile,
            .kernelRelease = kernelRelease,
            .eventCreate = eventCreate,
            .eventRelease = eventRelease,
            .eventValue = eventValue,
            .eventSignalCpu = eventSignalCpu,
            .cmdBegin = cmdBegin,
            .cmdWaitEvent = cmdWaitEvent,
            .cmdSignalEvent = cmdSignalEvent,
            .cmdBeginCompute = cmdBeginCompute,
            .encSetKernel = encSetKernel,
            .encSetBuffer = encSetBuffer,
            .encSetBytes = encSetBytes,
            .encSetSharedMem = encSetSharedMem,
            .encBarrier = encBarrier,
            .encLaunchBlocks = encLaunchBlocks,
            .encLaunchThreads = encLaunchThreads,
            .encEnd = encEnd,
            .cmdCommitAsync = cmdCommitAsync,
            .cmdWait = cmdWait,
            .cmdCommitAndWait = cmdCommitAndWait,
            .cmdRelease = cmdRelease,
            .lastError = lastError,
        };
    };

    const Recorder = struct {
        alloc: std.mem.Allocator,
        buf: std.ArrayListUnmanaged(u8) = .empty,

        fn record(ctx: *anyopaque, ev: qs.ext.DoubleBufferedScheduler.TraceEvent) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            var line_buf: [128]u8 = undefined;
            const line = std.fmt.bufPrint(&line_buf, "{s}\t{d}\t{d}\t{d}\t{d}\t{s}\n", .{
                @tagName(ev.op),
                @as(u8, ev.slot),
                ev.gen,
                ev.wait_value,
                ev.signal_value,
                @tagName(ev.terminal),
            }) catch unreachable;
            self.buf.appendSlice(self.alloc, line) catch @panic("oom");
        }
    };

    const expectMatchesFixture = struct {
        fn check(a: std.mem.Allocator, rel_path: []const u8, actual: []const u8) !void {
            const raw = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, rel_path, a, .limited(65536));
            defer a.free(raw);
            var stripped: std.ArrayListUnmanaged(u8) = .empty;
            defer stripped.deinit(a);
            var it = std.mem.splitScalar(u8, raw, '\n');
            while (it.next()) |line| {
                if (line.len == 0 or line[0] == '#') continue;
                try stripped.appendSlice(a, line);
                try stripped.append(a, '\n');
            }
            try std.testing.expectEqualStrings(stripped.items, actual);
        }
    }.check;

    Mock.fail_commit = false;
    Mock.fail_wait = false;
    Mock.event_counter = 0;

    const dev: qs.Device = .{ .vt = &Mock.vtable, .raw = @ptrFromInt(0x3000), .info = .{} };
    const alloc = std.testing.allocator;

    // 1. Corrected L3 vertical slice: acquire -> double-acquire rejected -> abort -> acquire ->
    //    commit -> overlapped acquire -> commit -> wait/retire both slots.
    {
        var rec: Recorder = .{ .alloc = alloc };
        defer rec.buf.deinit(alloc);
        var sched = try qs.ext.DoubleBufferedScheduler.init(dev, 16384);
        defer sched.deinit();
        const sink: qs.ext.DoubleBufferedScheduler.TraceSink = .{ .ctx = @ptrCast(&rec), .recordFn = Recorder.record };
        sched.trace_sink = &sink;
        defer sched.trace_sink = null;

        const t0 = try sched.beginRound();
        try std.testing.expectEqual(@as(u1, 0), t0.slot);
        try std.testing.expectEqual(@as(u64, 1), t0.gen);
        try std.testing.expectEqual(@as(u64, 0), t0.wait_value);
        try std.testing.expectEqual(@as(u64, 1), t0.signal_value);

        // Second acquisition before commit/abort MUST be rejected (prevents duplicate signal_value).
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.beginRound());
        // Reset while recording MUST be rejected.
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.resetTimeline(dev));

        // Abort releases reservation without advancing committed_timeline.
        try sched.abortRound(t0);
        try std.testing.expectEqual(@as(u64, 0), sched.committed_timeline);

        // Second acquisition now succeeds on slot 1 with wait=0, signal=1.
        const t1 = try sched.beginRound();
        try std.testing.expectEqual(@as(u1, 1), t1.slot);
        try std.testing.expectEqual(@as(u64, 1), t1.gen);
        try std.testing.expectEqual(@as(u64, 0), t1.wait_value);
        try std.testing.expectEqual(@as(u64, 1), t1.signal_value);

        // Stale aborted ticket t0 MUST be rejected.
        var cb_stale: qs.CommandBuffer = .{ .vt = &Mock.vtable, .raw = @ptrFromInt(0x4001) };
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.submitAsync(t0, &cb_stale));
        try std.testing.expect(cb_stale.raw != null);

        // Commit slot 1 -> committed_timeline advances to 1.
        var cb1: qs.CommandBuffer = .{ .vt = &Mock.vtable, .raw = @ptrFromInt(0x4002) };
        try sched.submitAsync(t1, &cb1);
        try std.testing.expect(cb1.raw == null);
        try std.testing.expectEqual(@as(u64, 1), sched.committed_timeline);

        // Double commit of t1 MUST be rejected.
        var cb_dup: qs.CommandBuffer = .{ .vt = &Mock.vtable, .raw = @ptrFromInt(0x4003) };
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.submitAsync(t1, &cb_dup));

        // Overlapped acquisition on slot 0 while slot 1 is still in flight.
        const t2 = try sched.beginRound();
        try std.testing.expectEqual(@as(u1, 0), t2.slot);
        try std.testing.expectEqual(@as(u64, 2), t2.gen);
        try std.testing.expectEqual(@as(u64, 1), t2.wait_value);
        try std.testing.expectEqual(@as(u64, 2), t2.signal_value);

        // Forged repeated signal_value=1 MUST be rejected.
        var forged = t2;
        forged.signal_value = 1;
        var cb_forged: qs.CommandBuffer = .{ .vt = &Mock.vtable, .raw = @ptrFromInt(0x4004) };
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.submitAsync(forged, &cb_forged));

        // Commit slot 0 -> committed_timeline advances to 2.
        var cb2: qs.CommandBuffer = .{ .vt = &Mock.vtable, .raw = @ptrFromInt(0x4005) };
        try sched.submitAsync(t2, &cb2);
        try std.testing.expectEqual(@as(u64, 2), sched.committed_timeline);

        // Reset while in-flight MUST be rejected.
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.resetTimeline(dev));

        _ = try sched.waitSlot(1);
        _ = try sched.waitSlot(0);

        const expected =
            "acquire\t0\t1\t0\t1\tnone\n" ++
            "abort\t0\t1\t0\t1\tnone\n" ++
            "acquire\t1\t1\t0\t1\tnone\n" ++
            "commit\t1\t1\t0\t1\tnone\n" ++
            "acquire\t0\t2\t1\t2\tnone\n" ++
            "commit\t0\t2\t1\t2\tnone\n" ++
            "complete\t1\t1\t0\t1\tcompleted\n" ++
            "retire\t1\t1\t0\t1\tcompleted\n" ++
            "complete\t0\t2\t1\t2\tcompleted\n" ++
            "retire\t0\t2\t1\t2\tcompleted\n";
        try std.testing.expectEqualStrings(expected, rec.buf.items);
        try expectMatchesFixture(alloc, "packages/quicklean/quicksilver/fixtures/scheduler-traces/corrected.tsv", rec.buf.items);
    }

    // 2. GPU failure poisons timeline until drained + resetTimeline installs a fresh event.
    {
        var rec: Recorder = .{ .alloc = alloc };
        defer rec.buf.deinit(alloc);
        var sched = try qs.ext.DoubleBufferedScheduler.init(dev, 16384);
        defer sched.deinit();
        const sink: qs.ext.DoubleBufferedScheduler.TraceSink = .{ .ctx = @ptrCast(&rec), .recordFn = Recorder.record };
        sched.trace_sink = &sink;
        defer sched.trace_sink = null;

        const old_ev_raw = sched.event.raw;
        const t0 = try sched.beginRound();
        var cb0: qs.CommandBuffer = .{ .vt = &Mock.vtable, .raw = @ptrFromInt(0x4010) };
        try sched.submitAsync(t0, &cb0);

        Mock.fail_wait = true;
        defer Mock.fail_wait = false;
        try std.testing.expectError(qs.Error.CommandBufferExecutionFailed, sched.waitSlot(0));
        try std.testing.expect(sched.poisoned);
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.beginRound());

        Mock.fail_wait = false;
        try sched.resetTimeline(dev);
        try std.testing.expect(!sched.poisoned);
        try std.testing.expectEqual(@as(u64, 0), sched.committed_timeline);
        try std.testing.expect(sched.event.raw != old_ev_raw);

        const t1 = try sched.beginRound();
        var cb1: qs.CommandBuffer = .{ .vt = &Mock.vtable, .raw = @ptrFromInt(0x4011) };
        try sched.submitAsync(t1, &cb1);

        const expected_recovery =
            "acquire\t0\t1\t0\t1\tnone\n" ++
            "commit\t0\t1\t0\t1\tnone\n" ++
            "complete\t0\t1\t0\t1\tfailed\n" ++
            "retire\t0\t1\t0\t1\tfailed\n" ++
            "reset\t0\t0\t0\t0\tnone\n" ++
            "acquire\t1\t1\t0\t1\tnone\n" ++
            "commit\t1\t1\t0\t1\tnone\n";
        try std.testing.expectEqualStrings(expected_recovery, rec.buf.items);
        try expectMatchesFixture(alloc, "packages/quicklean/quicksilver/fixtures/scheduler-traces/reset-recovery.tsv", rec.buf.items);
    }

    // 3. u64 timeline overflow MUST reject acquisition without wrapping.
    {
        var sched = try qs.ext.DoubleBufferedScheduler.init(dev, 16384);
        defer sched.deinit();
        sched.committed_timeline = std.math.maxInt(u64);
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.beginRound());
    }
}

test "native llm: backend-neutral CPU reference oracle (llm_ref)" {
    const ref = qs.llm_ref;
    const bf = qs.f32ToBf16;

    // rmsNorm (bf16, weighted): sum of squares 18 over H=2, eps 16 -> inv 1/sqrt(9+16) = 0.2.
    const x = [_]u16{ bf(3.0), bf(3.0) };
    const w1 = [_]u16{ bf(1.5), bf(1.5) };
    var norm_out: [2]u16 = undefined;
    try ref.rmsNorm(u16, &x, &w1, &norm_out, 1, 2, 16.0);
    const inv = @as(f32, 1.0) / @sqrt(@as(f32, 9.0) + 16.0);
    try std.testing.expectEqual(bf(3.0 * inv * 1.5), norm_out[0]);
    try std.testing.expectEqual(bf(3.0 * inv * 1.5), norm_out[1]);
    try std.testing.expectError(error.InvalidShape, ref.rmsNorm(u16, &x, null, &norm_out, 1, 0, 1e-5));
    try std.testing.expectError(error.InvalidShape, ref.rmsNorm(u16, &x, &w1, &norm_out, 1, 2, -1.0));

    // rmsNormResidual: x_out = bf16(x + residual), normed uses the rounded x_out.
    var x_out: [1]u16 = undefined;
    var normed: [1]u16 = undefined;
    try ref.rmsNormResidual(&[_]u16{bf(1.0)}, &[_]u16{bf(-1.0)}, null, &x_out, &normed, 1, 1, 1e-5);
    try std.testing.expectEqual(@as(u16, 0), x_out[0]);
    try std.testing.expectEqual(@as(u16, 0), normed[0]);

    // gated: SwiGLU and GeGLU (clamped tanh approximation).
    const pair = [_]u16{ bf(1.0), bf(0.0), bf(2.0), bf(3.0) };
    var act_out: [2]u16 = undefined;
    try ref.gated(&pair, &act_out, 1, 2, .silu);
    const sig = 1.0 / (1.0 + @exp(-1.0));
    try std.testing.expectEqual(bf(1.0 * sig * 2.0), act_out[0]);
    const g2 = @as(f32, 0.0);
    const c2 = std.math.clamp(0.7978845608 * (g2 + 0.044715 * g2 * g2 * g2), -15.0, 15.0);
    try std.testing.expectEqual(bf(0.5 * g2 * (1.0 + std.math.tanh(c2)) * 3.0), act_out[1]);
    try std.testing.expectError(error.InvalidShape, ref.gated(&pair, &act_out, 2, 2, .silu));

    // add / cast (RNE, truncation toward zero).
    var add_out: [2]u16 = undefined;
    try ref.add(&[_]u16{ bf(1.5), bf(-2.0) }, &[_]u16{ bf(0.25), bf(0.5) }, &add_out);
    try std.testing.expectEqual(bf(1.75), add_out[0]);
    try std.testing.expectEqual(bf(-1.5), add_out[1]);
    var f32_out: [2]f32 = undefined;
    try ref.cast(u16, f32, &add_out, &f32_out);
    try std.testing.expectEqual(@as(f32, 1.75), f32_out[0]);
    var bf_out: [2]u16 = undefined;
    try ref.cast(f32, u16, &[_]f32{ 1.0 / 3.0, -0.0 }, &bf_out);
    try std.testing.expectEqual(bf(1.0 / 3.0), bf_out[0]);
    try std.testing.expectEqual(bf(-0.0), bf_out[1]);
    var i32_out: [2]i32 = undefined;
    try ref.cast(f32, i32, &[_]f32{ 2.9, -2.9 }, &i32_out);
    try std.testing.expectEqualSlices(i32, &.{ 2, -2 }, &i32_out);
    try ref.cast(i32, f32, &[_]i32{ -3, 7 }, &f32_out);
    try std.testing.expectEqualSlices(f32, &.{ -3.0, 7.0 }, &f32_out);
    try ref.cast(u16, i32, &[_]u16{bf(4.0)}, i32_out[0..1]);
    try std.testing.expectEqual(@as(i32, 4), i32_out[0]);

    // gather: negative indices wrap, out-of-range maps to row 0.
    const table = [_]u16{ bf(10), bf(11), bf(20), bf(21) };
    var gather_out: [6]u16 = undefined;
    try ref.gather(u16, &table, &[_]i32{ 1, -1, 5 }, &gather_out, 2, 2);
    try std.testing.expectEqualSlices(u16, &.{ bf(20), bf(21), bf(20), bf(21), bf(10), bf(11) }, &gather_out);

    // linearBf16Nt / linearBf16Nn.
    const lx = [_]u16{ bf(1.0), bf(2.0) };
    var ly: [2]u16 = undefined;
    try ref.linearBf16Nt(&lx, &[_]u16{ bf(1), bf(2), bf(3), bf(4) }, &ly, 1, 2, 2);
    try std.testing.expectEqualSlices(u16, &.{ bf(5.0), bf(11.0) }, &ly);
    try ref.linearBf16Nn(&lx, &[_]u16{ bf(1), bf(3), bf(2), bf(4) }, &ly, 1, 2, 2);
    try std.testing.expectEqualSlices(u16, &.{ bf(5.0), bf(11.0) }, &ly);
    try std.testing.expectError(error.InvalidShape, ref.linearBf16Nt(&lx, &[_]u16{bf(1)}, &ly, 1, 2, 2));

    // linearQ4G64: group 64, unsigned nibbles little-endian; value = q*scale+bias.
    var codes: [8]u32 = undefined;
    for (&codes, 0..) |*c, wi| {
        var word: u32 = 0;
        for (0..8) |ni| {
            const kk = wi * 8 + ni;
            const q: u32 = @intCast(kk % 16);
            word |= q << @intCast(ni * 4);
        }
        c.* = word;
    }
    const scales = [_]u16{bf(0.5)};
    const biases = [_]u16{bf(1.0)};
    var qx: [64]u16 = undefined;
    for (&qx) |*v| v.* = bf(1.0);
    var qy: [1]u16 = undefined;
    try ref.linearQ4G64(&qx, &codes, &scales, &biases, &qy, 1, 1, 64);
    var expect_acc: f32 = 0.0;
    for (0..64) |kk| expect_acc = @mulAdd(f32, 1.0, @as(f32, @floatFromInt(kk % 16)) * 0.5 + 1.0, expect_acc);
    try std.testing.expectEqual(bf(expect_acc), qy[0]);
    try std.testing.expectError(error.InvalidShape, ref.linearQ4G64(&qx, &codes, &scales, &biases, &qy, 1, 1, 32));

    // quantLinear dispatch matches the direct calls.
    var qy2: [1]u16 = undefined;
    try ref.quantLinear(&qx, .{ .format = .q4_g64_affine, .codes = &codes, .scales = &scales, .biases = &biases }, &qy2, 1, 1, 64);
    try std.testing.expectEqual(qy[0], qy2[0]);
    try ref.quantLinear(&lx, .{ .format = .bf16_nt, .weight = &[_]u16{ bf(1), bf(2), bf(3), bf(4) } }, &ly, 1, 2, 2);
    try std.testing.expectEqualSlices(u16, &.{ bf(5.0), bf(11.0) }, &ly);

    // rope: traditional pair (2i, 2i+1) at pos 0 is identity; offset 1 rotates pair 0.
    var rope_out: [4]u16 = undefined;
    const rx = [_]u16{ bf(1), bf(0), bf(0), bf(1) };
    try ref.rope(u16, &rx, &rope_out, 1, 1, 1, 4, .{ .dims = 4, .offset = 0, .traditional = true });
    try std.testing.expectEqualSlices(u16, &rx, &rope_out);
    try ref.rope(u16, &rx, &rope_out, 1, 1, 1, 4, .{ .dims = 4, .offset = 1, .traditional = true });
    const th0 = @exp2(@as(f32, 0.0) * (-2.0 * 2.0 / 4.0));
    try std.testing.expectEqual(bf(@cos(th0)), rope_out[0]);
    try std.testing.expectEqual(bf(@sin(th0)), rope_out[1]);
    try std.testing.expectError(error.InvalidShape, ref.rope(u16, &rx, &rope_out, 1, 1, 1, 4, .{ .dims = 3 }));

    // appendKV copies the new rows at the active length.
    var kcache = [_]u16{ bf(9), bf(9), bf(9), bf(9), bf(0), bf(0), bf(0), bf(0) };
    try ref.appendKV(&[_]u16{ bf(1), bf(2) }, &kcache, 1, 1, 1, 2, 2, 0);
    try std.testing.expectEqualSlices(u16, &.{ bf(1), bf(2), bf(9), bf(9), bf(0), bf(0), bf(0), bf(0) }, &kcache);
    try ref.appendKV(&[_]u16{ bf(3), bf(4) }, &kcache, 1, 1, 1, 2, 2, 1);
    try std.testing.expectEqualSlices(u16, &.{ bf(1), bf(2), bf(3), bf(4), bf(0), bf(0), bf(0), bf(0) }, &kcache);
    try std.testing.expectError(error.InvalidShape, ref.appendKV(&[_]u16{ bf(1), bf(2) }, &kcache, 1, 1, 1, 2, 2, 2));

    // attention: single query against 2 keys, scale 0.5; causal attends only key 0.
    const aq = [_]u16{ bf(1.0), bf(1.0) };
    const ak = [_]u16{ bf(1.0), bf(0.0), bf(1.0), bf(0.0) };
    const av = [_]u16{ bf(2.0), bf(2.0), bf(4.0), bf(4.0) };
    var ao: [2]u16 = undefined;
    try ref.attention(&aq, &ak, &av, &ao, 1, 1, 1, 1, 2, 2, .{ .scale = 0.5, .causal = false });
    try std.testing.expectEqual(bf(3.0), ao[0]);
    try std.testing.expectEqual(bf(3.0), ao[1]);
    try ref.attention(&aq, &ak, &av, &ao, 1, 1, 1, 1, 2, 2, .{ .scale = 0.5, .causal = true, .causal_offset = 0 });
    try std.testing.expectEqual(bf(2.0), ao[0]);

    // pagedGqaAttention: page_size 2, one page, seq_len 2.
    const pk = [_]u16{ bf(1), bf(0), bf(1), bf(0) };
    const pv = [_]u16{ bf(2), bf(2), bf(4), bf(4) };
    var po: [2]u16 = undefined;
    try ref.pagedGqaAttention(&aq, &pk, &pv, &[_]i32{0}, &[_]i32{2}, &po, 1, 1, 1, 1, 2, 1, 1, .{ .page_size = 2, .scale = 0.5, .is_causal = false });
    try std.testing.expectEqual(bf(3.0), po[0]);
    try std.testing.expectEqual(bf(3.0), po[1]);

    // ropePagedKvAppend: qkv [1, (1 + 2*1) * 2] with no norm, positions 0, slot 0.
    const qkv = [_]u16{ bf(1), bf(0), bf(3), bf(0), bf(5), bf(0) };
    var q_out: [2]u16 = undefined;
    var rk: [2]u16 = undefined;
    var rv: [2]u16 = undefined;
    try ref.ropePagedKvAppend(&qkv, null, null, &[_]i32{0}, &[_]i32{0}, &q_out, &rk, &rv, 1, 1, .{ .hq = 1, .hkv = 1, .head_dim = 2, .rope_dims = 2 });
    try std.testing.expectEqual(bf(1.0), q_out[0]);
    try std.testing.expectEqual(bf(3.0), rk[0]);
    try std.testing.expectEqual(bf(5.0), rv[0]);
    try std.testing.expectError(error.InvalidShape, ref.ropePagedKvAppend(&qkv, qx[0..2], null, &[_]i32{0}, &[_]i32{0}, &q_out, &rk, &rv, 1, 1, .{ .hq = 1, .hkv = 1, .head_dim = 2, .rope_dims = 2 }));

    // greedyArgmax: lowest-index tie break.
    var g_ids: [2]i32 = undefined;
    var g_vals: [2]f32 = undefined;
    try ref.greedyArgmax(u16, &[_]u16{ bf(1), bf(2), bf(2), bf(0) }, &g_ids, &g_vals, 2, 2);
    try std.testing.expectEqualSlices(i32, &.{ 1, 0 }, &g_ids);
    try std.testing.expectEqual(@as(f32, 2.0), g_vals[0]);

    // moeRouteTopK: softmax renorm, lowest-index tie break; sigmoid+bias.
    var m_ids: [2]i32 = undefined;
    var m_w: [2]f32 = undefined;
    try ref.moeRouteTopK(&[_]u16{ bf(1), bf(1), bf(0) }, null, &m_ids, &m_w, 1, 3, .{ .top_k = 2, .renorm = true, .route_scale = 1.0 });
    try std.testing.expectEqualSlices(i32, &.{ 0, 1 }, &m_ids);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), m_w[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), m_w[1], 1e-5);
    try ref.moeRouteTopK(&[_]u16{ bf(0), bf(0) }, &[_]f32{ 0.0, 2.0 }, &m_ids, m_w[0..1], 1, 2, .{ .top_k = 1, .use_sigmoid = true, .route_scale = 2.0 });
    try std.testing.expectEqual(@as(i32, 1), m_ids[0]);
    // K=1 renorm: w_sum = p = 0.5, scale = route_scale / 0.5 = 4, weight = 0.5 * 4 = 2.
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), m_w[0], 1e-4);
    try std.testing.expectError(error.InvalidShape, ref.moeRouteTopK(&[_]u16{ bf(1), bf(0) }, null, &m_ids, m_w[0..1], 1, 2, .{ .top_k = 3 }));
    var m_wb: [2]u16 = undefined;
    try std.testing.expectError(error.InvalidDType, ref.moeRouteTopKBf16Weights(&[_]u16{ bf(1), bf(0) }, null, &m_ids, &m_wb, 1, 2, .{ .top_k = 1, .use_sigmoid = true }));
    try ref.moeRouteTopKBf16Weights(&[_]u16{ bf(1), bf(1) }, null, &m_ids, &m_wb, 1, 2, .{ .top_k = 2, .renorm = true });
    try std.testing.expectEqualSlices(i32, &.{ 0, 1 }, &m_ids);
    try std.testing.expectEqual(bf(0.5), m_wb[0]);

    // combine: weighted sum in route order.
    var comb_out: [2]u16 = undefined;
    try ref.combine(&[_]u16{ bf(1), bf(2), bf(3), bf(4) }, &[_]f32{ 0.25, 0.75 }, &comb_out, 1, 2, 2);
    try std.testing.expectEqual(bf(2.5), comb_out[0]);
    try std.testing.expectEqual(bf(3.5), comb_out[1]);

    // gdnStep: decay 1, beta 1, state 0, v=2 -> pred 0, delta 2, state = k*2, out = state.q.
    const gq = [_]u16{bf(1.0)};
    const gk = [_]u16{bf(3.0)};
    const gv = [_]u16{bf(2.0)};
    var gstate = [_]f32{0.0};
    var gout: [1]u16 = undefined;
    try ref.gdnStep(&gq, &gk, &gv, &[_]f32{1.0}, &[_]f32{1.0}, &gstate, &gout, 1, 1, 1, 1);
    try std.testing.expectEqual(@as(f32, 6.0), gstate[0]);
    try std.testing.expectEqual(bf(6.0), gout[0]);

    // groupedLinear: routes {1, 0} select experts in token-major order.
    const gx = [_]u16{ bf(1), bf(2) };
    const gb = [_]u16{ bf(1), bf(0), bf(0), bf(1), bf(2), bf(0), bf(0), bf(2) };
    var gwd: [4]u16 = undefined;
    try ref.groupedLinear(&gx, .{ .format = .bf16_nt, .weight = &gb }, &[_]i32{ 1, 0 }, &gwd, 1, 2, 2, 2, null);
    try std.testing.expectEqualSlices(u16, &.{ bf(2.0), bf(4.0), bf(1.0), bf(2.0) }, &gwd);
}

test "native llm: view, slice and structured preflight errors" {
    const llm = qs.llm;
    var base: qs.Tensor = .{
        .mtl_buf = @ptrFromInt(0x1000),
        .dtype = .bfloat16,
        .ndim = 3,
        .shape = .{ 2, 4, 8, 0, 0, 0, 0, 0 },
        .strides = .{ 32, 8, 1, 0, 0, 0, 0, 0 },
    };
    const v = try llm.view(base, &.{ 8, 8 });
    try std.testing.expectEqual(@as(u8, 2), v.ndim);
    try std.testing.expectEqualSlices(i32, &.{ 8, 8 }, v.shapeSlice());
    try std.testing.expectEqual(@as(usize, 0), v.byte_offset);
    try std.testing.expectError(error.InvalidShape, llm.view(base, &.{ 3, 21 }));
    try std.testing.expectError(error.InvalidShape, llm.view(base, &.{}));
    const sl = try llm.slice(base, 1, 1);
    try std.testing.expectEqual(@as(i32, 1), sl.shape[0]);
    try std.testing.expectEqual(@as(usize, 32 * 2), sl.byte_offset);
    try std.testing.expectError(error.InvalidShape, llm.slice(base, 3, 1));

    // Non-contiguous strided view splits within a stride block but rejects cross-boundary merges.
    base.strides = .{ 40, 10, 1, 0, 0, 0, 0, 0 };
    const split = try llm.view(base, &.{ 2, 4, 4, 2 });
    try std.testing.expectEqualSlices(i64, &.{ 40, 10, 2, 1 }, split.stridesSlice());
    const merged = try llm.view(base, &.{ 8, 8 });
    try std.testing.expectEqualSlices(i64, &.{ 10, 1 }, merged.stridesSlice());
    try std.testing.expectError(error.InvalidShape, llm.view(base, &.{ 2, 32 }));

    // Structured preflight.
    const shape_ok = try llm.Shape.from(&.{ 4, 64 });
    try std.testing.expectEqualSlices(i32, &.{ 4, 64 }, shape_ok.slice());
    try std.testing.expectError(error.InvalidShape, llm.Shape.from(&.{ 4, 0 }));
    try std.testing.expect(llm.preflight(.metal, .fast_lossless, &.{
        .{ .layer = 0, .op = .rope, .dtype = .float32 },
        .{ .op = .linear, .weight_format = .q4_g64_affine, .max_shape = shape_ok },
    }) == null);
    const cuda_err = llm.preflight(.cuda, .fast_lossless, &.{
        .{ .layer = 2, .op = .rms_norm, .dtype = .float32 },
        .{ .layer = 3, .op = .linear, .weight_format = .bf16_nt },
    }).?;
    try std.testing.expectEqual(@as(u32, 3), cuda_err.layer);
    try std.testing.expectEqual(llm.Op.linear, cuda_err.op);
    try std.testing.expectEqual(llm.PreflightReason.unsupported_op, cuda_err.reason);
    try std.testing.expectEqual(qs.BackendKind.cuda, cuda_err.backend);
    const rdna_err = llm.preflight(.rdna4_hsa, .fast_lossless, &.{.{ .op = .rms_norm }}).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_backend, rdna_err.reason);
    try std.testing.expectEqual(qs.BackendKind.rdna4_hsa, rdna_err.backend);
    const dt_err = llm.preflight(.metal, .fast_lossless, &.{.{ .layer = 1, .op = .linear, .dtype = .float16 }}).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_dtype, dt_err.reason);
    const wf_err = llm.preflight(.metal, .fast_lossless, &.{.{ .op = .add, .weight_format = .q4_g64_affine }}).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_weight_format, wf_err.reason);
    const st_err = llm.preflight(.metal, .fast_lossless, &.{.{ .op = .linear, .state_mode = .recurrent }}).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_state_mode, st_err.reason);
    const mo_err = llm.preflight(.cuda, .mlx, &.{.{ .op = .rms_norm }}).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_math_order, mo_err.reason);
    const too_big = try llm.Shape.from(&.{ 65536, 65536 });
    const sh_err = llm.preflight(.metal, .fast_lossless, &.{.{ .op = .linear, .max_shape = too_big }}).?;
    try std.testing.expectEqual(llm.PreflightReason.shape_exceeds_limit, sh_err.reason);
    try std.testing.expectEqual(@as(?usize, 1), llm.firstUnsupported(.cuda, .fast_lossless, &.{ .{ .op = .rms_norm, .dtype = .float32 }, .{ .op = .linear } }));
}

test "kv ledger P07/P08: close refuses active lease, closed ledger refuses ops, idempotent complete" {
    const kv = qs.kv;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
    });
    defer ledger.deinit();

    const h = try ledger.open();
    const toks = [_]i32{ 10, 11, 12, 13 };
    const lid = try ledger.bind(1, &.{.{ .seq = h, .append = 4, .tokens = &toks }}, .{});
    try std.testing.expectEqual(@as(u32, 1), ledger.activeLeaseCount());
    // P08: close refuses while any lease is open.
    try std.testing.expectError(kv.Error.ActiveLease, ledger.close());

    // Invalid/unknown lease IDs rejected, and lease-id exhaustion (`maxInt(u64)`) refuses bind without mutating state.
    try std.testing.expectError(kv.Error.InvalidLease, ledger.complete(0, .ok));
    try std.testing.expectError(kv.Error.InvalidLease, ledger.complete(lid + 1, .ok));
    {
        var exh = try kv.Ledger.init(std.testing.allocator, .{ .max_slots = 1, .num_pages = 2, .page_size = 4 });
        defer exh.deinit();
        const hx = try exh.open();
        try exh.setNextLeaseIdForTest(std.math.maxInt(kv.LeaseId));
        try std.testing.expectError(kv.Error.InvalidLease, exh.bind(1, &.{.{ .seq = hx, .append = 4, .tokens = &toks }}, .{}));
        try std.testing.expectEqual(@as(u32, 2), exh.stats().free_pages);
        try std.testing.expectEqual(@as(u32, 0), try exh.seqPendingLen(hx));
        _ = try exh.end(hx, 0, null);
    }

    // Complete once, then verify idempotency on second complete.
    try ledger.complete(lid, .ok);
    try ledger.complete(lid, .ok);
    try ledger.complete(lid, .failed);
    try std.testing.expectEqual(@as(u32, 0), ledger.activeLeaseCount());
    try std.testing.expectEqual(@as(u32, 4), try ledger.seqLen(h));

    // Keep h live and h_empty open, close the ledger, and verify closed ledger refuses all mutating ops.
    const h_empty = try ledger.open();
    var donated: [1]u32 = undefined;
    try std.testing.expectEqual(@as(u32, 1), try ledger.retainCommittedPages(h, 4, &donated));
    try ledger.close();
    try std.testing.expectError(kv.Error.InvalidState, ledger.open());
    try std.testing.expectError(kv.Error.InvalidState, ledger.bind(1, &.{.{ .seq = h }}, .{}));
    try std.testing.expectError(kv.Error.InvalidState, ledger.planBind(&.{.{ .seq = h }}, .{}, null));
    try std.testing.expectError(kv.Error.InvalidState, ledger.rewind(h, 0));
    try std.testing.expectError(kv.Error.InvalidState, ledger.attachPrefix(h_empty, &donated, &toks));
    try std.testing.expectError(kv.Error.InvalidState, ledger.retainCommittedPages(h, 4, &donated));
    try std.testing.expectError(kv.Error.InvalidState, ledger.retainRadixPage(donated[0]));
    try ledger.releaseRadixPage(donated[0]);
    _ = try ledger.end(h, 0, null);
    _ = try ledger.end(h_empty, 0, null);
}

test "kv ledger P11/B08: SeqHandle generation rejects stale reuse and retires at maxInt(u32) (immediate and via ending)" {
    const kv = qs.kv;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 2,
        .num_pages = 8,
        .page_size = 4,
    });
    defer ledger.deinit();

    const h1 = try ledger.open();
    const h_other = try ledger.open();
    try std.testing.expectEqual(@as(u32, 0), h1.slot);
    try std.testing.expectEqual(@as(u32, 1), h1.generation);
    try std.testing.expect(h1.isValid());
    try std.testing.expect(kv.SeqHandle.eql(h1, kv.SeqHandle.fromU64(h1.toU64())));
    try std.testing.expectError(kv.Error.PoolExhausted, ledger.open());

    const end1 = try ledger.end(h1, 0, null);
    try std.testing.expect(end1.finalized);
    // Old handle is permanently stale while free and after slot reuse.
    try std.testing.expectError(kv.Error.StaleHandle, ledger.seqLen(h1));
    try std.testing.expectError(kv.Error.StaleHandle, ledger.bind(1, &.{.{ .seq = h1 }}, .{}));

    const h2 = try ledger.open();
    try std.testing.expectEqual(@as(u32, 0), h2.slot);
    try std.testing.expectEqual(@as(u32, 2), h2.generation);
    try std.testing.expectError(kv.Error.StaleHandle, ledger.seqLen(h1));
    try std.testing.expectError(kv.Error.StaleHandle, ledger.end(h1, 0, null));

    // Case A: Generation maxInt(u32) immediate retirement on end().
    const h_max = try ledger.setSlotGenerationForTest(h2, std.math.maxInt(u32));
    const end_max = try ledger.end(h_max, 0, null);
    try std.testing.expect(end_max.finalized);
    try std.testing.expectEqual(@as(u32, 1), ledger.stats().retired_slots);
    try std.testing.expectError(kv.Error.PoolExhausted, ledger.open());
    try std.testing.expectError(kv.Error.StaleHandle, ledger.seqLen(h_max));

    // Case B: Generation maxInt(u32) retirement when the LAST open lease completes in `.ending`.
    const h_end_max = try ledger.setSlotGenerationForTest(h_other, std.math.maxInt(u32));
    const t2 = [_]i32{ 5, 6 };
    const lid = try ledger.bind(1, &.{.{ .seq = h_end_max, .append = 2, .tokens = &t2 }}, .{});
    const end_pending = try ledger.end(h_end_max, 0, null);
    try std.testing.expect(!end_pending.finalized);
    try std.testing.expectEqual(kv.SeqState.ending, try ledger.seqState(h_end_max));
    try std.testing.expectEqual(@as(u32, 1), ledger.stats().retired_slots);
    // Double end while already `.ending` is rejected.
    try std.testing.expectError(kv.Error.InvalidState, ledger.end(h_end_max, 0, null));
    try ledger.complete(lid, .ok);
    try std.testing.expectEqual(@as(u32, 2), ledger.stats().retired_slots);
    try std.testing.expectError(kv.Error.PoolExhausted, ledger.open());
    try std.testing.expectError(kv.Error.StaleHandle, ledger.seqState(h_end_max));
}

test "kv ledger S03/S04/C02: auto-bind queue affinity, pipelined pending-len reads, completion-only len advance" {
    const kv = qs.kv;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
    });
    defer ledger.deinit();

    // queue_id == 0 is refused by both bindQueue and bind WITHOUT locking the queue;
    // then the first valid bind(0xAAA1) locks the ledger to 0xAAA1 and refuses any different queue.
    const h1 = try ledger.open();
    const t1 = [_]i32{ 1, 2, 3, 4 };
    try std.testing.expectError(kv.Error.InvalidArgument, ledger.bindQueue(0));
    try std.testing.expectError(kv.Error.InvalidArgument, ledger.bind(0, &.{.{ .seq = h1, .append = 4, .tokens = &t1 }}, .{}));
    const l1 = try ledger.bind(0xAAA1, &.{.{ .seq = h1, .append = 4, .tokens = &t1 }}, .{});
    try std.testing.expectError(kv.Error.WrongQueue, ledger.bindQueue(0xBBB2));
    try std.testing.expectError(kv.Error.WrongQueue, ledger.bind(0xBBB2, &.{.{ .seq = h1 }}, .{}));
    try std.testing.expectError(kv.Error.InvalidArgument, ledger.bind(0, &.{.{ .seq = h1 }}, .{}));
    try ledger.bindQueue(0xAAA1); // idempotent on the auto-bound queue

    // Committed len is still 0 until completion; pending_len is 4.
    try std.testing.expectEqual(@as(u32, 0), try ledger.seqLen(h1));
    try std.testing.expectEqual(@as(u32, 4), try ledger.seqPendingLen(h1));
    const v1 = ledger.leaseView(l1).?;
    try std.testing.expectEqualSlices(i32, &.{4}, v1.seq_lens);
    try std.testing.expectEqual(@as(usize, 4), v1.slot_mapping.len);

    // Second lease on the SAME sequence before l1 completes reads len (0) + earlier pending writes (4) = 4 (read-only)
    // and appends at start_pos=4 (effective_len=6).
    const l1_ro = try ledger.bind(0xAAA1, &.{.{ .seq = h1, .append = 0 }}, .{});
    const v1_ro = ledger.leaseView(l1_ro).?;
    try std.testing.expectEqualSlices(i32, &.{4}, v1_ro.seq_lens);
    try std.testing.expectEqual(@as(u32, 4), v1_ro.entries[0].start_pos);

    const t1_more = [_]i32{ 5, 6 };
    const l1_next = try ledger.bind(0xAAA1, &.{.{ .seq = h1, .append = 2, .tokens = &t1_more }}, .{});
    const v1_next = ledger.leaseView(l1_next).?;
    try std.testing.expectEqualSlices(i32, &.{6}, v1_next.seq_lens);
    try std.testing.expectEqual(@as(u32, 4), v1_next.entries[0].start_pos);

    try ledger.complete(l1, .ok);
    try std.testing.expectEqual(@as(u32, 4), try ledger.seqLen(h1));
    try ledger.complete(l1_ro, .ok);
    try ledger.complete(l1_next, .ok);
    try std.testing.expectEqual(@as(u32, 6), try ledger.seqLen(h1));
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 3, 4, 5, 6 }, try ledger.seqTokens(h1));

    // S04/C02: freeing h1's pages and opening h2 starts h2 at ledger len=0 (cannot read h1's tokens).
    const p0 = (try ledger.seqPages(h1))[0];
    _ = try ledger.end(h1, 0, null);
    const h2 = try ledger.open();
    try std.testing.expectEqual(@as(u32, 0), try ledger.seqLen(h2));
    const l2 = try ledger.bind(0xAAA1, &.{.{ .seq = h2, .append = 0 }}, .{});
    const v2 = ledger.leaseView(l2).?;
    try std.testing.expectEqualSlices(i32, &.{0}, v2.seq_lens);
    try std.testing.expectEqual(@as(usize, 0), v2.block_tables.len);
    try ledger.complete(l2, .ok);

    // Next append on h2 reuses physical memory cleanly and only exposes h2's 1 newly written token.
    const t2 = [_]i32{99};
    const l3 = try ledger.bind(0xAAA1, &.{.{ .seq = h2, .append = 1, .tokens = &t2 }}, .{});
    const v3 = ledger.leaseView(l3).?;
    try std.testing.expect(v3.block_tables[0] >= 0);
    _ = p0;
    try std.testing.expectEqualSlices(i32, &.{1}, v3.seq_lens);
    try ledger.complete(l3, .ok);
    _ = try ledger.end(h2, 0, null);
}

test "kv ledger S05: rewind is shrink-only, releases tail pages, refuses open lease" {
    const kv = qs.kv;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 2,
        .num_pages = 8,
        .page_size = 4,
    });
    defer ledger.deinit();

    const h = try ledger.open();
    const toks = [_]i32{ 10, 20, 30, 40, 50, 60 };
    const l1 = try ledger.bind(1, &.{.{ .seq = h, .append = 6, .tokens = &toks }}, .{});
    // Cannot rewind while a lease is open.
    try std.testing.expectError(kv.Error.ActiveLease, ledger.rewind(h, 0));
    try ledger.complete(l1, .ok);
    try std.testing.expectEqual(@as(u32, 6), try ledger.seqLen(h));
    try std.testing.expectEqual(@as(usize, 2), (try ledger.seqPages(h)).len);

    // Growing via rewind is refused (S05).
    try std.testing.expectError(kv.Error.InvalidRewind, ledger.rewind(h, 7));

    // Speculative reject rewind 6 -> 3 drops trailing page 1 cleanly.
    const rw = try ledger.rewind(h, 3);
    try std.testing.expectEqual(@as(u32, 3), rw.new_len);
    try std.testing.expectEqual(@as(u32, 3), rw.rewound_tokens);
    try std.testing.expectEqual(@as(u32, 1), rw.freed_pages);
    try std.testing.expectEqual(@as(u32, 3), try ledger.seqLen(h));
    try std.testing.expectEqualSlices(i32, &.{ 10, 20, 30 }, try ledger.seqTokens(h));
    try std.testing.expectEqual(@as(usize, 1), (try ledger.seqPages(h)).len);
    _ = try ledger.end(h, 0, null);
}

test "kv ledger S09: lease owns independent table memory across interleaved steps" {
    const kv = qs.kv;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 16,
        .page_size = 4,
    });
    defer ledger.deinit();

    const ha = try ledger.open();
    const hb = try ledger.open();
    const ta = [_]i32{ 1, 2, 3, 4, 5 };
    const tb = [_]i32{ 10, 20 };

    const la = try ledger.bind(1, &.{.{ .seq = ha, .append = 5, .tokens = &ta }}, .{});
    const lb = try ledger.bind(1, &.{.{ .seq = hb, .append = 2, .tokens = &tb }}, .{});

    const va = ledger.leaseView(la).?;
    const vb = ledger.leaseView(lb).?;
    try std.testing.expect(va.block_tables.ptr != vb.block_tables.ptr);
    try std.testing.expect(va.slot_mapping.ptr != vb.slot_mapping.ptr);
    try std.testing.expect(va.seq_lens.ptr != vb.seq_lens.ptr);
    try std.testing.expectEqual(@as(u32, 2), va.max_pages);
    try std.testing.expectEqual(@as(u32, 1), vb.max_pages);

    // Completing la early leaves lb's tables untouched and valid.
    try ledger.complete(la, .ok);
    const vb_after = ledger.leaseView(lb).?;
    try std.testing.expectEqualSlices(i32, &.{2}, vb_after.seq_lens);
    try std.testing.expectEqual(@as(usize, 2), vb_after.slot_mapping.len);
    try ledger.complete(lb, .ok);
    _ = try ledger.end(ha, 0, null);
    _ = try ledger.end(hb, 0, null);
}

test "kv ledger C01: contiguous_mode caps sequences to one page and pins until complete" {
    const kv = qs.kv;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 2,
        .num_pages = 2,
        .page_size = 8,
        .contiguous_mode = true,
    });
    defer ledger.deinit();

    const h = try ledger.open();
    const t5 = [_]i32{ 1, 2, 3, 4, 5 };
    const l1 = try ledger.bind(1, &.{.{ .seq = h, .append = 5, .tokens = &t5 }}, .{});
    const pid = (try ledger.seqPages(h))[0];
    try std.testing.expectEqual(@as(u32, 1), try ledger.pagePins(pid));

    // Appending 4 more exceeds contiguous capacity 8 -> refused without mutating state.
    const t4 = [_]i32{ 6, 7, 8, 9 };
    try std.testing.expectError(kv.Error.SequenceTooLong, ledger.bind(1, &.{.{ .seq = h, .append = 4, .tokens = &t4 }}, .{}));

    // Appending 3 more fits capacity 8 in the same single page.
    const t3 = [_]i32{ 6, 7, 8 };
    const l2 = try ledger.bind(1, &.{.{ .seq = h, .append = 3, .tokens = &t3 }}, .{});
    try std.testing.expectEqual(@as(usize, 1), (try ledger.seqPages(h)).len);
    try std.testing.expectEqual(@as(u32, 2), try ledger.pagePins(pid));

    try ledger.complete(l1, .ok);
    try ledger.complete(l2, .ok);
    try std.testing.expectEqual(@as(u32, 0), try ledger.pagePins(pid));
    try std.testing.expectEqual(@as(u32, 8), try ledger.seqLen(h));
    _ = try ledger.end(h, 0, null);
}

test "kv ledger E02/B05: copy-on-write on shared page preserves peer/radix page and rolls back cleanly on cancel" {
    const kv = qs.kv;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
    });
    defer ledger.deinit();

    // Seed 2 full committed pages [0..8) and donate them to radix.
    const ha = try ledger.open();
    const prompt = [_]i32{ 10, 11, 12, 13, 14, 15, 16, 17 };
    const la = try ledger.bind(1, &.{.{ .seq = ha, .append = 8, .tokens = &prompt }}, .{});
    try ledger.complete(la, .ok);
    var donated: [2]u32 = undefined;
    const end_a = try ledger.end(ha, 8, &donated);
    try std.testing.expectEqual(@as(u32, 2), end_a.donated_pages);
    try std.testing.expectEqual(@as(u32, 1), try ledger.pageRefs(donated[1]));

    // B attaches full prefix (E02) and rewinds to 7 (last token inside shared page 1), or B05 mid-page rewind to 6.
    const hb = try ledger.open();
    const attached = try ledger.attachPrefix(hb, &donated, &prompt);
    try std.testing.expectEqual(@as(u32, 8), attached);
    try std.testing.expectEqual(@as(u32, 2), try ledger.pageRefs(donated[1]));

    _ = try ledger.rewind(hb, 6);
    // Page 1 is still shared with radix (refs == 2) until B actually writes into it.
    try std.testing.expectEqual(donated[1], (try ledger.seqPages(hb))[1]);
    try std.testing.expectEqual(@as(u32, 2), try ledger.pageRefs(donated[1]));

    // Bind 2 new tokens on B -> MUST copy-on-write donated[1] (copy_tokens == 2) to a fresh private page!
    const new_toks = [_]i32{ 77, 88 };
    const lb_cancel = try ledger.bind(1, &.{.{ .seq = hb, .append = 2, .tokens = &new_toks }}, .{});
    const vc = ledger.leaseView(lb_cancel).?;
    try std.testing.expectEqual(@as(usize, 1), vc.cow_copies.len);
    try std.testing.expectEqual(donated[1], vc.cow_copies[0].src_page);
    const dst_cancel = vc.cow_copies[0].dst_page;
    try std.testing.expect(dst_cancel != donated[1]);
    try std.testing.expectEqual(@as(u32, 2), vc.cow_copies[0].copy_tokens);
    // Both src and dst are pinned; radix page retains its original committed tokens!
    try std.testing.expectEqual(@as(u32, 1), try ledger.pagePins(donated[1]));
    try std.testing.expectEqual(@as(u32, 1), try ledger.pagePins(dst_cancel));
    try std.testing.expectEqual(@as(u32, 1), try ledger.pageRefs(donated[1]));
    try std.testing.expectEqual(@as(u32, 1), try ledger.pageRefs(dst_cancel));
    try std.testing.expectEqualSlices(i32, &.{ 14, 15, 16, 17 }, ledger.pageCommittedTokens(donated[1]).?);

    // Cancelling the unsubmitted trailing step restores shared page donated[1] and frees dst_cancel!
    try ledger.complete(lb_cancel, .cancelled);
    try std.testing.expectEqual(donated[1], (try ledger.seqPages(hb))[1]);
    try std.testing.expectEqual(@as(u32, 2), try ledger.pageRefs(donated[1]));
    try std.testing.expectEqual(kv.PageState.free, try ledger.pageState(dst_cancel));
    try std.testing.expectEqual(@as(u32, 6), try ledger.seqLen(hb));

    // Re-bind and complete OK -> B now owns private page dst_ok with updated tokens, while radix page is untouched!
    const lb_ok = try ledger.bind(1, &.{.{ .seq = hb, .append = 2, .tokens = &new_toks }}, .{});
    const vok = ledger.leaseView(lb_ok).?;
    try std.testing.expectEqual(@as(usize, 1), vok.cow_copies.len);
    const dst_ok = vok.cow_copies[0].dst_page;
    try ledger.complete(lb_ok, .ok);
    try std.testing.expectEqual(dst_ok, (try ledger.seqPages(hb))[1]);
    try std.testing.expectEqualSlices(i32, &.{ 10, 11, 12, 13, 14, 15, 77, 88 }, try ledger.seqTokens(hb));
    try std.testing.expectEqualSlices(i32, &.{ 14, 15, 16, 17 }, ledger.pageCommittedTokens(donated[1]).?);

    _ = try ledger.end(hb, 0, null);
    for (donated) |pid| try ledger.releaseRadixPage(pid);
    try std.testing.expectEqual(@as(u32, 8), ledger.stats().free_pages);

    // Same-batch dual-COW: A and B are the ONLY two holders of shared page P (refs == 2 after radix release);
    // both rewind mid-page and bind in ONE batch -> BOTH must COW off P into distinct dst pages,
    // P enters draining while pinned, cancel restores P.refs == 2, and ok recycles P cleanly!
    {
        const h_seed = try ledger.open();
        const t4 = [_]i32{ 1, 2, 3, 4 };
        const l_seed = try ledger.bind(1, &.{.{ .seq = h_seed, .append = 4, .tokens = &t4 }}, .{});
        try ledger.complete(l_seed, .ok);
        var shared: [1]u32 = undefined;
        _ = try ledger.end(h_seed, 4, &shared);
        const p = shared[0];

        const sa = try ledger.open();
        const sb = try ledger.open();
        try std.testing.expectEqual(@as(u32, 4), try ledger.attachPrefix(sa, &shared, &t4));
        try std.testing.expectEqual(@as(u32, 4), try ledger.attachPrefix(sb, &shared, &t4));
        try ledger.releaseRadixPage(p); // Now ONLY sa and sb hold p (refs == 2)
        try std.testing.expectEqual(@as(u32, 2), try ledger.pageRefs(p));
        _ = try ledger.rewind(sa, 2);
        _ = try ledger.rewind(sb, 2);

        const ta = [_]i32{ 101, 102 };
        const tb = [_]i32{ 201, 202 };
        const l_cancel = try ledger.bind(1, &.{
            .{ .seq = sa, .append = 2, .tokens = &ta },
            .{ .seq = sb, .append = 2, .tokens = &tb },
        }, .{});
        const vc2 = ledger.leaseView(l_cancel).?;
        try std.testing.expectEqual(@as(usize, 2), vc2.cow_copies.len);
        try std.testing.expectEqual(p, vc2.cow_copies[0].src_page);
        try std.testing.expectEqual(p, vc2.cow_copies[1].src_page);
        try std.testing.expect(vc2.cow_copies[0].dst_page != p);
        try std.testing.expect(vc2.cow_copies[1].dst_page != p);
        try std.testing.expect(vc2.cow_copies[0].dst_page != vc2.cow_copies[1].dst_page);
        try std.testing.expectEqual(@as(u32, 2), vc2.cow_copies[0].copy_tokens);
        try std.testing.expectEqual(@as(u32, 2), vc2.cow_copies[1].copy_tokens);
        try std.testing.expectEqual(kv.PageState.draining, try ledger.pageState(p));
        try std.testing.expectEqual(@as(u32, 1), try ledger.pagePins(p));

        // Cancel restores p back to .held with refs == 2 and recycles both dst pages.
        try ledger.complete(l_cancel, .cancelled);
        try std.testing.expectEqual(kv.PageState.held, try ledger.pageState(p));
        try std.testing.expectEqual(@as(u32, 2), try ledger.pageRefs(p));
        try std.testing.expectEqual(p, (try ledger.seqPages(sa))[0]);
        try std.testing.expectEqual(p, (try ledger.seqPages(sb))[0]);

        // Re-bind and complete OK -> both sequences have distinct private pages and p is recycled free.
        const l_ok = try ledger.bind(1, &.{
            .{ .seq = sa, .append = 2, .tokens = &ta },
            .{ .seq = sb, .append = 2, .tokens = &tb },
        }, .{});
        try ledger.complete(l_ok, .ok);
        try std.testing.expectEqual(kv.PageState.free, try ledger.pageState(p));
        try std.testing.expect((try ledger.seqPages(sa))[0] != (try ledger.seqPages(sb))[0]);
        try std.testing.expectEqualSlices(i32, &.{ 1, 2, 101, 102 }, try ledger.seqTokens(sa));
        try std.testing.expectEqualSlices(i32, &.{ 1, 2, 201, 202 }, try ledger.seqTokens(sb));
        _ = try ledger.end(sa, 0, null);
        _ = try ledger.end(sb, 0, null);
        try std.testing.expectEqual(@as(u32, 8), ledger.stats().free_pages);
    }

    // Explicit `draining -> held` undo: radix evicts `src` while B's COW lease is open (`src` becomes `.draining`
    // with refs==0, pins==1), then B's trailing lease is `.cancelled` -> `src` returns `.draining -> .held`!
    {
        const hs = try ledger.open();
        const t4 = [_]i32{ 21, 22, 23, 24 };
        const ls = try ledger.bind(1, &.{.{ .seq = hs, .append = 4, .tokens = &t4 }}, .{});
        try ledger.complete(ls, .ok);
        var rp: [1]u32 = undefined;
        _ = try ledger.end(hs, 4, &rp);
        const src = rp[0];

        const hb2 = try ledger.open();
        try std.testing.expectEqual(@as(u32, 4), try ledger.attachPrefix(hb2, &rp, &t4));
        _ = try ledger.rewind(hb2, 2);
        const t_add = [_]i32{ 91, 92 };
        const lb2 = try ledger.bind(1, &.{.{ .seq = hb2, .append = 2, .tokens = &t_add }}, .{});
        const dst = ledger.leaseView(lb2).?.cow_copies[0].dst_page;
        // Radix releases its ref on `src` while lb2 pins `src` -> `src` transitions `held -> draining`!
        try ledger.releaseRadixPage(src);
        try std.testing.expectEqual(kv.PageState.draining, try ledger.pageState(src));
        try std.testing.expectEqual(@as(u32, 0), try ledger.pageRefs(src));
        try std.testing.expectEqual(@as(u32, 1), try ledger.pagePins(src));
        try std.testing.expectEqual(@as(u32, 1), ledger.stats().draining_pages);

        // Trailing `.cancelled` executes cow_undo: `src` moves `draining -> held` (refs==1, pins==0) and `dst` frees!
        try ledger.complete(lb2, .cancelled);
        try std.testing.expectEqual(kv.PageState.held, try ledger.pageState(src));
        try std.testing.expectEqual(@as(u32, 1), try ledger.pageRefs(src));
        try std.testing.expectEqual(@as(u32, 0), try ledger.pagePins(src));
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().draining_pages);
        try std.testing.expectEqual(kv.PageState.free, try ledger.pageState(dst));
        try std.testing.expectEqual(src, (try ledger.seqPages(hb2))[0]);
        _ = try ledger.end(hb2, 0, null);
        try std.testing.expectEqual(@as(u32, 8), ledger.stats().free_pages);
    }
}

test "kv ledger E07/B03: end(keep_len) donates only full committed pages under min(keep_len,len) and attachPrefix verifies tokens" {
    const kv = qs.kv;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
    });
    defer ledger.deinit();

    // B03: Sequence has 7 committed tokens (1 full page + 3 tokens in partial page 1).
    // Even if caller passes keep_len=8 (e.g., counting an unfed sampled token), only 1 full page (4 tokens) is donated!
    const h1 = try ledger.open();
    const toks7 = [_]i32{ 1, 2, 3, 4, 5, 6, 7 };
    const l1 = try ledger.bind(1, &.{.{ .seq = h1, .append = 7, .tokens = &toks7 }}, .{});
    try ledger.complete(l1, .ok);
    var donated1: [2]u32 = undefined;
    const end1 = try ledger.end(h1, 8, &donated1);
    try std.testing.expectEqual(@as(u32, 1), end1.donated_pages);
    try std.testing.expectEqual(@as(u32, 4), end1.donated_tokens);
    try ledger.releaseRadixPage(donated1[0]);

    // E07: Turn 1 wrote 8 tokens (2 full pages), including accepted drafts [5,6,7,8] after EOS at token 5.
    // Even if turn 1 donates both pages (keep_len=8), turn 2 with diverging token 6 reuses ONLY page 0 (4 tokens)!
    const h2 = try ledger.open();
    const turn1 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const l2 = try ledger.bind(1, &.{.{ .seq = h2, .append = 8, .tokens = &turn1 }}, .{});
    try ledger.complete(l2, .ok);
    var donated2: [2]u32 = undefined;
    const end2 = try ledger.end(h2, 8, &donated2);
    try std.testing.expectEqual(@as(u32, 2), end2.donated_pages);

    const h3 = try ledger.open();
    const turn2 = [_]i32{ 1, 2, 3, 4, 5, 999, 7, 8 };
    const matched = try ledger.attachPrefix(h3, &donated2, &turn2);
    try std.testing.expectEqual(@as(u32, 4), matched);
    try std.testing.expectEqual(@as(u32, 4), try ledger.seqLen(h3));
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 3, 4 }, try ledger.seqTokens(h3));

    _ = try ledger.end(h3, 0, null);
    for (donated2) |pid| try ledger.releaseRadixPage(pid);
    try std.testing.expectEqual(@as(u32, 8), ledger.stats().free_pages);
}

test "kv ledger B02/B07/B10/B11: bind allocates pre-execute, cancel mid-step drains until unpin, radix refs stay live" {
    const kv = qs.kv;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 2,
        .num_pages = 4,
        .page_size = 4,
    });
    defer ledger.deinit();

    // B02: Pages are allocated at bind time BEFORE execution.
    const h = try ledger.open();
    try std.testing.expectEqual(@as(u32, 4), ledger.stats().free_pages);
    const t4 = [_]i32{ 1, 2, 3, 4 };
    const l1 = try ledger.bind(1, &.{.{ .seq = h, .append = 4, .tokens = &t4 }}, .{});
    try std.testing.expectEqual(@as(u32, 3), ledger.stats().free_pages);
    const p0 = (try ledger.seqPages(h))[0];
    try std.testing.expectEqual(kv.PageState.held, try ledger.pageState(p0));
    try std.testing.expectEqual(@as(u32, 1), try ledger.pagePins(p0));

    // B07: Cancel (end with keep_len=0) while l1 is in flight -> seq enters ending, p0 enters draining (not free!).
    // Cannot donate while open lease exists.
    var dummy: [1]u32 = undefined;
    try std.testing.expectError(kv.Error.ActiveLease, ledger.end(h, 4, &dummy));
    const end_res = try ledger.end(h, 0, null);
    try std.testing.expect(!end_res.finalized);
    try std.testing.expectEqual(kv.SeqState.ending, try ledger.seqState(h));
    try std.testing.expectEqual(kv.PageState.draining, try ledger.pageState(p0));
    try std.testing.expectEqual(@as(u32, 3), ledger.stats().free_pages);
    try std.testing.expectEqual(@as(u32, 1), ledger.stats().draining_pages);
    // New bind on ending handle is refused.
    try std.testing.expectError(kv.Error.InvalidState, ledger.bind(1, &.{.{ .seq = h }}, .{}));

    // Completing l1 drops pin -> p0 returns to free_pages AND slot transitions ending -> free with bumped gen!
    try ledger.complete(l1, .ok);
    try std.testing.expectEqual(kv.PageState.free, try ledger.pageState(p0));
    try std.testing.expectEqual(@as(u32, 4), ledger.stats().free_pages);
    try std.testing.expectEqual(@as(u32, 0), ledger.stats().draining_pages);
    try std.testing.expectError(kv.Error.StaleHandle, ledger.seqState(h));

    // B11: Radix cannot retain a free or uncommitted page; valid radix refs keep pages alive across sequence end.
    try std.testing.expectError(kv.Error.InvalidPage, ledger.retainRadixPage(p0));
    const h2 = try ledger.open();
    const l2 = try ledger.bind(1, &.{.{ .seq = h2, .append = 4, .tokens = &t4 }}, .{});
    try ledger.complete(l2, .ok);
    var rpages: [1]u32 = undefined;
    try std.testing.expectEqual(@as(u32, 1), try ledger.retainCommittedPages(h2, 4, &rpages));
    try ledger.retainRadixPage(rpages[0]);
    try std.testing.expectEqual(@as(u32, 2), try ledger.pageRadixRefs(rpages[0]));
    _ = try ledger.end(h2, 0, null);
    try std.testing.expectEqual(kv.PageState.held, try ledger.pageState(rpages[0]));
    try ledger.releaseRadixPage(rpages[0]);
    try std.testing.expectEqual(kv.PageState.held, try ledger.pageState(rpages[0]));
    try ledger.releaseRadixPage(rpages[0]);
    try std.testing.expectEqual(kv.PageState.free, try ledger.pageState(rpages[0]));
}

test "kv ledger D02: out-of-order completion advances len strictly in bind order and failed writer poisons sequence" {
    const kv = qs.kv;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
    });
    defer ledger.deinit();

    // Case 1: N+1 completes OK before N fails -> len stays at N's start (0), sequence becomes failed.
    {
        const h = try ledger.open();
        const t1 = [_]i32{ 1, 2 };
        const t2 = [_]i32{ 3, 4 };
        const l1 = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t1 }}, .{});
        const l2 = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t2 }}, .{});

        try ledger.complete(l2, .ok);
        // l1 is still open at head -> len MUST remain 0.
        try std.testing.expectEqual(@as(u32, 0), try ledger.seqLen(h));

        try ledger.complete(l1, .failed);
        try std.testing.expectEqual(kv.SeqState.failed, try ledger.seqState(h));
        try std.testing.expectEqual(@as(u32, 0), try ledger.seqLen(h));
        try std.testing.expectEqual(@as(usize, 0), (try ledger.seqTokens(h)).len);
        // Failed sequence refuses further binds and refuses prefix donation (keep_len > 0); end(h, 0, null) succeeds.
        try std.testing.expectError(kv.Error.InvalidState, ledger.bind(1, &.{.{ .seq = h }}, .{}));
        var dummy: [1]u32 = undefined;
        try std.testing.expectError(kv.Error.InvalidState, ledger.end(h, 4, &dummy));
        const er = try ledger.end(h, 0, null);
        try std.testing.expectEqual(@as(u32, 0), er.donated_pages);
        try std.testing.expect(er.finalized);
    }

    // Case 2: N+1 completes OK before N completes OK -> len advances by N + (N+1) once N completes.
    {
        const h = try ledger.open();
        const t1 = [_]i32{ 10, 20 };
        const t2 = [_]i32{ 30, 40 };
        const l1 = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t1 }}, .{});
        const l2 = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t2 }}, .{});

        try ledger.complete(l2, .ok);
        try std.testing.expectEqual(@as(u32, 0), try ledger.seqLen(h));
        try ledger.complete(l1, .ok);
        try std.testing.expectEqual(@as(u32, 4), try ledger.seqLen(h));
        try std.testing.expectEqualSlices(i32, &.{ 10, 20, 30, 40 }, try ledger.seqTokens(h));
        _ = try ledger.end(h, 0, null);
    }

    // Case 3: `.cancelled` on a NON-TAIL writing lease poisons the sequence to `.failed` so later lease adds nothing.
    {
        const h = try ledger.open();
        const t1 = [_]i32{ 1, 2 };
        const t2 = [_]i32{ 3, 4 };
        const l1 = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t1 }}, .{});
        const l2 = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t2 }}, .{});

        try ledger.complete(l1, .cancelled);
        try std.testing.expectEqual(kv.SeqState.failed, try ledger.seqState(h));
        try std.testing.expectEqual(@as(u32, 0), try ledger.seqLen(h));
        try ledger.complete(l2, .ok);
        try std.testing.expectEqual(@as(u32, 0), try ledger.seqLen(h));
        _ = try ledger.end(h, 0, null);
    }

    // Case 4: `.failed` READ-ONLY lease (`append == 0`) leaves the sequence `.live`.
    {
        const h = try ledger.open();
        const t1 = [_]i32{ 7, 8 };
        const lw = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t1 }}, .{});
        try ledger.complete(lw, .ok);
        const lro = try ledger.bind(1, &.{.{ .seq = h, .append = 0 }}, .{});
        try ledger.complete(lro, .failed);
        try std.testing.expectEqual(kv.SeqState.live, try ledger.seqState(h));
        try std.testing.expectEqual(@as(u32, 2), try ledger.seqLen(h));
        // Sequence remains usable for subsequent writes.
        const t2 = [_]i32{ 9, 10 };
        const lw2 = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t2 }}, .{});
        try ledger.complete(lw2, .ok);
        try std.testing.expectEqual(@as(u32, 4), try ledger.seqLen(h));
        _ = try ledger.end(h, 0, null);
    }
}

test "kv ledger T01: owner-thread check enforced on all mutations and owner-gated handoff" {
    const kv = qs.kv;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
    });
    defer ledger.deinit();

    const h = try ledger.open();
    const t2 = [_]i32{ 1, 2 };
    const lid = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t2 }}, .{});

    // Rogue thread gets WrongThread on EVERY mutating operation AND cannot steal ownership via claim/release.
    const RogueCtx = struct {
        ledger: *kv.Ledger,
        h: kv.SeqHandle,
        lid: kv.LeaseId,
        observed_live: u32 = 0,
        open_err: ?kv.Error = null,
        bind_err: ?kv.Error = null,
        complete_err: ?kv.Error = null,
        end_err: ?kv.Error = null,
        rewind_err: ?kv.Error = null,
        release_err: ?kv.Error = null,
        claim_err: ?kv.Error = null,
        fn run(c: *@This()) void {
            c.observed_live = c.ledger.statsAtomic().live_slots;
            if (c.ledger.open()) |_| {} else |e| c.open_err = e;
            if (c.ledger.bind(1, &.{.{ .seq = c.h }}, .{})) |_| {} else |e| c.bind_err = e;
            if (c.ledger.complete(c.lid, .ok)) {} else |e| c.complete_err = e;
            if (c.ledger.end(c.h, 0, null)) |_| {} else |e| c.end_err = e;
            if (c.ledger.rewind(c.h, 0)) |_| {} else |e| c.rewind_err = e;
            if (c.ledger.releaseOwnerForHandoff()) {} else |e| c.release_err = e;
            if (c.ledger.claimOwnerThread()) {} else |e| c.claim_err = e;
        }
    };
    var rctx: RogueCtx = .{ .ledger = &ledger, .h = h, .lid = lid };
    const thr1 = try std.Thread.spawn(.{}, RogueCtx.run, .{&rctx});
    thr1.join();

    try std.testing.expectEqual(@as(u32, 1), rctx.observed_live);
    try std.testing.expectEqual(kv.Error.WrongThread, rctx.open_err.?);
    try std.testing.expectEqual(kv.Error.WrongThread, rctx.bind_err.?);
    try std.testing.expectEqual(kv.Error.WrongThread, rctx.complete_err.?);
    try std.testing.expectEqual(kv.Error.WrongThread, rctx.end_err.?);
    try std.testing.expectEqual(kv.Error.WrongThread, rctx.rewind_err.?);
    try std.testing.expectEqual(kv.Error.WrongThread, rctx.release_err.?);
    try std.testing.expectEqual(kv.Error.WrongThread, rctx.claim_err.?);

    // Owner cannot hand off while a lease is active.
    try std.testing.expectError(kv.Error.ActiveLease, ledger.releaseOwnerForHandoff());
    try ledger.complete(lid, .ok);
    // Rogue still cannot steal even with 0 active leases!
    const StealCtx = struct {
        ledger: *kv.Ledger,
        err: ?kv.Error = null,
        fn run(c: *@This()) void {
            if (c.ledger.claimOwnerThread()) {} else |e| c.err = e;
        }
    };
    var sctx: StealCtx = .{ .ledger = &ledger };
    const thr2 = try std.Thread.spawn(.{}, StealCtx.run, .{&sctx});
    thr2.join();
    try std.testing.expectEqual(kv.Error.WrongThread, sctx.err.?);

    // Owner explicitly releases for handoff -> worker thread claims -> worker mutates -> original thread is rejected.
    try ledger.releaseOwnerForHandoff();
    try std.testing.expectError(kv.Error.WrongThread, ledger.open());
    const WorkerCtx = struct {
        ledger: *kv.Ledger,
        h: kv.SeqHandle,
        ok: bool = false,
        fn run(c: *@This()) void {
            c.ledger.claimOwnerThread() catch return;
            _ = c.ledger.rewind(c.h, 1) catch return;
            _ = c.ledger.end(c.h, 0, null) catch return;
            c.ledger.releaseOwnerForHandoff() catch return;
            c.ok = true;
        }
    };
    var wctx: WorkerCtx = .{ .ledger = &ledger, .h = h };
    const thr3 = try std.Thread.spawn(.{}, WorkerCtx.run, .{&wctx});
    thr3.join();
    try std.testing.expect(wctx.ok);
    try ledger.claimOwnerThread();
}

test "kv ledger attachPrefix refusals: draining, uncommitted, duplicate, non-empty seq, contiguous >1 page" {
    const kv = qs.kv;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 8,
        .page_size = 4,
    });
    defer ledger.deinit();

    // 1. Page without committed tokens (live uncommitted page) rejected.
    const h_uncomm = try ledger.open();
    const t4 = [_]i32{ 1, 2, 3, 4 };
    const l_uncomm = try ledger.bind(1, &.{.{ .seq = h_uncomm, .append = 4, .tokens = &t4 }}, .{});
    const p_uncomm = (try ledger.seqPages(h_uncomm))[0];
    const h_dst = try ledger.open();
    try std.testing.expectError(kv.Error.InvalidPage, ledger.attachPrefix(h_dst, &.{p_uncomm}, &t4));

    // 2. Draining page rejected.
    _ = try ledger.end(h_uncomm, 0, null);
    try std.testing.expectEqual(kv.PageState.draining, try ledger.pageState(p_uncomm));
    try std.testing.expectError(kv.Error.InvalidPage, ledger.attachPrefix(h_dst, &.{p_uncomm}, &t4));
    try ledger.complete(l_uncomm, .ok);

    // Seed a valid donated page.
    const h_src = try ledger.open();
    const l_src = try ledger.bind(1, &.{.{ .seq = h_src, .append = 4, .tokens = &t4 }}, .{});
    try ledger.complete(l_src, .ok);
    var donated: [1]u32 = undefined;
    _ = try ledger.end(h_src, 4, &donated);
    const p_ok = donated[0];

    // 3. Duplicate physical page in page_ids rejected.
    const t8 = [_]i32{ 1, 2, 3, 4, 1, 2, 3, 4 };
    try std.testing.expectError(kv.Error.InvalidPage, ledger.attachPrefix(h_dst, &.{ p_ok, p_ok }, &t8));

    // 4. Non-empty sequence (`len != 0`) rejected.
    try std.testing.expectEqual(@as(u32, 4), try ledger.attachPrefix(h_dst, &.{p_ok}, &t4));
    try std.testing.expectError(kv.Error.InvalidState, ledger.attachPrefix(h_dst, &.{p_ok}, &t4));
    _ = try ledger.end(h_dst, 0, null);
    try ledger.releaseRadixPage(p_ok);

    // 5. Contiguous mode with >1 candidate page rejected with SequenceTooLong.
    var contig = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 2,
        .num_pages = 2,
        .page_size = 4,
        .contiguous_mode = true,
    });
    defer contig.deinit();
    const hc = try contig.open();
    try std.testing.expectError(kv.Error.SequenceTooLong, contig.attachPrefix(hc, &.{ 0, 1 }, &t8));
    _ = try contig.end(hc, 0, null);
}

test "kv ledger R01/R02, planBind and Phase1 OOM sweeps (multi-item COW bind, end donation, attachPrefix)" {
    const kv = qs.kv;
    var ledger = try kv.Ledger.init(std.testing.allocator, .{
        .max_slots = 4,
        .num_pages = 3,
        .page_size = 4,
    });
    defer ledger.deinit();

    const h1 = try ledger.open();
    const h2 = try ledger.open();
    const t4 = [_]i32{ 1, 2, 3, 4 };
    const t8 = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };

    // planBind reports exact new_pages / cow_count / fits_free_pages read-only (works with empty dry-run tokens too).
    const plan_over = try ledger.planBind(&.{
        .{ .seq = h1, .append = 8 },
        .{ .seq = h2, .append = 8 },
    }, .{}, null);
    try std.testing.expectEqual(@as(u32, 4), plan_over.new_pages);
    try std.testing.expectEqual(@as(u32, 0), plan_over.cow_count);
    try std.testing.expect(!plan_over.fits_free_pages);

    // OutOfPages on item 2 leaves item 1 completely untouched (all-or-nothing Phase 1).
    try std.testing.expectError(kv.Error.OutOfPages, ledger.bind(1, &.{
        .{ .seq = h1, .append = 8, .tokens = &t8 },
        .{ .seq = h2, .append = 8, .tokens = &t8 },
    }, .{}));
    try std.testing.expectEqual(@as(u32, 3), ledger.stats().free_pages);
    try std.testing.expectEqual(@as(u32, 0), try ledger.seqPendingLen(h1));
    try std.testing.expectEqual(@as(u32, 0), ledger.activeLeaseCount());

    // Replay BindOptions: pad_max_pages=4 pads block_tables with -1; max_pages_limit=1 rejects 2-page seq.
    try std.testing.expectError(kv.Error.SequenceTooLong, ledger.bind(1, &.{.{ .seq = h1, .append = 8, .tokens = &t8 }}, .{ .max_pages_limit = 1 }));
    const plan_rep = try ledger.planBind(&.{.{ .seq = h1, .append = 4, .tokens = &t4 }}, .{ .pad_max_pages = 4, .max_pages_limit = 4 }, null);
    try std.testing.expect(plan_rep.fits_free_pages);
    try std.testing.expectEqual(@as(u32, 4), plan_rep.table_max_pages);
    const l_rep = try ledger.bind(1, &.{.{ .seq = h1, .append = 4, .tokens = &t4 }}, .{ .pad_max_pages = 4, .max_pages_limit = 4 });
    const vr = ledger.leaseView(l_rep).?;
    try std.testing.expectEqual(@as(u32, 4), vr.max_pages);
    try std.testing.expectEqual(@as(usize, 4), vr.block_tables.len);
    try std.testing.expect(vr.block_tables[0] >= 0);
    try std.testing.expectEqualSlices(i32, &.{ -1, -1, -1 }, vr.block_tables[1..4]);
    try ledger.complete(l_rep, .ok);
    _ = try ledger.end(h1, 0, null);
    _ = try ledger.end(h2, 0, null);

    // OOM sweep 1: multi-item bind with COW (verifies planBind cow_count==1, zero leaked pages/refs/pins on OOM).
    var fail_idx: usize = 0;
    while (fail_idx < 48) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 10000 });
        var oom_l = try kv.Ledger.init(fa.allocator(), .{ .max_slots = 4, .num_pages = 8, .page_size = 4 });
        defer oom_l.deinit();

        const hs = try oom_l.open();
        const ls = try oom_l.bind(1, &.{.{ .seq = hs, .append = 4, .tokens = &t4 }}, .{});
        try oom_l.complete(ls, .ok);
        var rp: [1]u32 = undefined;
        _ = try oom_l.end(hs, 4, &rp);

        const s1 = try oom_l.open();
        const s2 = try oom_l.open();
        _ = try oom_l.attachPrefix(s1, &rp, &t4);
        _ = try oom_l.rewind(s1, 2);
        var cow_flags: [2]bool = undefined;
        const p_before = try oom_l.planBind(&.{
            .{ .seq = s1, .append = 2 },
            .{ .seq = s2, .append = 4 },
        }, .{}, &cow_flags);
        try std.testing.expectEqual(@as(u32, 1), p_before.cow_count);
        try std.testing.expectEqual(@as(u32, 2), p_before.new_pages);
        try std.testing.expect(cow_flags[0]);
        try std.testing.expect(!cow_flags[1]);

        // Arm failure at offset `fail_idx` from current allocation count.
        fa.fail_index = fa.alloc_index + fail_idx;
        const t2 = [_]i32{ 55, 66 };
        const res = oom_l.bind(1, &.{
            .{ .seq = s1, .append = 2, .tokens = &t2 },
            .{ .seq = s2, .append = 4, .tokens = &t4 },
        }, .{});
        fa.fail_index = std.math.maxInt(usize);
        if (res) |lid| {
            try oom_l.complete(lid, .ok);
            _ = try oom_l.end(s1, 0, null);
            _ = try oom_l.end(s2, 0, null);
            try oom_l.releaseRadixPage(rp[0]);
            break;
        } else |err| {
            try std.testing.expectEqual(kv.Error.OutOfMemory, err);
            try std.testing.expectEqual(@as(u32, 7), oom_l.stats().free_pages);
            try std.testing.expectEqual(@as(u32, 0), oom_l.activeLeaseCount());
            try std.testing.expectEqual(@as(u32, 2), try oom_l.pageRefs(rp[0]));
            try std.testing.expectEqual(@as(u32, 0), try oom_l.pagePins(rp[0]));
            _ = try oom_l.end(s1, 0, null);
            _ = try oom_l.end(s2, 0, null);
            try oom_l.releaseRadixPage(rp[0]);
        }
    }

    // OOM sweep 2: end(keep_len > 0) multi-page donation & attachPrefix OOM rollback.
    fail_idx = 0;
    while (fail_idx < 32) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 10000 });
        var oom_l = try kv.Ledger.init(fa.allocator(), .{ .max_slots = 4, .num_pages = 8, .page_size = 4 });
        defer oom_l.deinit();

        const hs = try oom_l.open();
        const ls = try oom_l.bind(1, &.{.{ .seq = hs, .append = 8, .tokens = &t8 }}, .{});
        try oom_l.complete(ls, .ok);

        var donated: [2]u32 = undefined;
        fa.fail_index = fa.alloc_index + fail_idx;
        const end_res = oom_l.end(hs, 8, &donated);
        fa.fail_index = std.math.maxInt(usize);
        if (end_res) |er| {
            try std.testing.expectEqual(@as(u32, 2), er.donated_pages);
            // Also sweep attachPrefix OOM on the donated 2 pages.
            var afail: usize = 0;
            while (afail < 16) : (afail += 1) {
                const hd = try oom_l.open();
                fa.fail_index = fa.alloc_index + afail;
                const ares = oom_l.attachPrefix(hd, &donated, &t8);
                fa.fail_index = std.math.maxInt(usize);
                if (ares) |n| {
                    try std.testing.expectEqual(@as(u32, 8), n);
                    _ = try oom_l.end(hd, 0, null);
                    break;
                } else |err| {
                    try std.testing.expectEqual(kv.Error.OutOfMemory, err);
                    try std.testing.expectEqual(@as(u32, 0), try oom_l.seqLen(hd));
                    try std.testing.expectEqual(@as(u32, 1), try oom_l.pageRefs(donated[0]));
                    _ = try oom_l.end(hd, 0, null);
                }
            }
            for (donated) |pid| try oom_l.releaseRadixPage(pid);
            break;
        } else |err| {
            try std.testing.expectEqual(kv.Error.OutOfMemory, err);
            // Sequence remains live with zero leaked radix refs!
            try std.testing.expectEqual(kv.SeqState.live, try oom_l.seqState(hs));
            try std.testing.expectEqual(@as(u32, 0), oom_l.stats().radix_pages);
            _ = try oom_l.end(hs, 0, null);
        }
    }
}

test "types: validatePageSize fails closed and APPLE_PAGE_SIZE is kept" {
    try std.testing.expectEqual(@as(usize, 16384), qs.types.APPLE_PAGE_SIZE);
    try std.testing.expectEqual(@as(usize, 4096), qs.types.MIN_PAGE_SIZE);
    try std.testing.expectEqual(@as(usize, 65536), qs.types.MAX_PAGE_SIZE);

    // Valid page sizes pass through unchanged.
    try std.testing.expectEqual(@as(usize, 4096), try qs.types.validatePageSize(4096, 4096));
    try std.testing.expectEqual(@as(usize, 16384), try qs.types.validatePageSize(16384, 4096));
    try std.testing.expectEqual(@as(usize, 16384), try qs.types.validatePageSize(16384, 16384));
    try std.testing.expectEqual(@as(usize, 65536), try qs.types.validatePageSize(65536, 4096));
    try std.testing.expectEqual(@as(usize, 65536), try qs.types.validatePageSize(65536, 65536));

    // min_page_size below MIN_PAGE_SIZE clamps up to MIN_PAGE_SIZE (never lowers the floor).
    try std.testing.expectError(qs.Error.InvalidShape, qs.types.validatePageSize(2048, 0));
    try std.testing.expectEqual(@as(usize, 4096), try qs.types.validatePageSize(4096, 0));

    // Fail closed: zero, below MIN, non-power-of-two, above MAX, or below the host/profile floor.
    for ([_]usize{ 0, 1024, 2048, 3000, 12288, 32768 * 3, 131072, std.math.maxInt(usize) }) |bad| {
        try std.testing.expectError(qs.Error.InvalidShape, qs.types.validatePageSize(bad, 4096));
    }
    try std.testing.expectError(qs.Error.InvalidShape, qs.types.validatePageSize(4096, 16384));
    try std.testing.expectError(qs.Error.InvalidShape, qs.types.validatePageSize(16384, 65536));
    try std.testing.expectError(qs.Error.InvalidShape, qs.types.validatePageSize(65536, 131072));
}

test "buffer: WrapCache page bounds across 4 KiB, 16 KiB, and 64 KiB page sizes" {
    // 4 KiB: 0x10003f00 crosses into 0x10004000; 512 bytes end at 0x10004100 -> 0x10005000.
    const b4 = qs.WrapCache.computePageBoundsFor(0x10003f00, 512, 4096);
    try std.testing.expectEqual(@as(usize, 0x10003000), b4.base);
    try std.testing.expectEqual(@as(usize, 0xf00), b4.off);
    try std.testing.expectEqual(@as(usize, 8192), b4.len);

    // 16 KiB matches the legacy computePageBounds result.
    const b16 = qs.WrapCache.computePageBoundsFor(0x10003f00, 512, 16384);
    const legacy = qs.WrapCache.computePageBounds(0x10003f00, 512);
    try std.testing.expectEqual(legacy.base, b16.base);
    try std.testing.expectEqual(legacy.off, b16.off);
    try std.testing.expectEqual(legacy.len, b16.len);
    try std.testing.expectEqual(@as(usize, 0x10000000), b16.base);
    try std.testing.expectEqual(@as(usize, 0x3f00), b16.off);
    try std.testing.expectEqual(@as(usize, 32768), b16.len);

    // 64 KiB: base aligns down to 0x10000000 and end rounds up to 0x10010000.
    const b64 = qs.WrapCache.computePageBoundsFor(0x10003f00, 512, 65536);
    try std.testing.expectEqual(@as(usize, 0x10000000), b64.base);
    try std.testing.expectEqual(@as(usize, 0x3f00), b64.off);
    try std.testing.expectEqual(@as(usize, 65536), b64.len);

    // Exact page start with zero bytes still wraps one page.
    const bz = qs.WrapCache.computePageBoundsFor(0x20000000, 0, 4096);
    try std.testing.expectEqual(@as(usize, 0x20000000), bz.base);
    try std.testing.expectEqual(@as(usize, 0), bz.off);
    try std.testing.expectEqual(@as(usize, 4096), bz.len);
}

test "buffer: WrapCache instance page_size drives wrapExternal bounds and caching" {
    const alloc = std.testing.allocator;
    const hal = qs.backend;

    const Mock = struct {
        var last_len: usize = 0;
        var last_ptr: usize = 0;
        var wraps: usize = 0;
        var releases: usize = 0;
        fn wrap(_: *anyopaque, aligned_ptr: *anyopaque, aligned_len: usize) qs.Error!*anyopaque {
            last_ptr = @intFromPtr(aligned_ptr);
            last_len = aligned_len;
            wraps += 1;
            return aligned_ptr;
        }
        fn release(_: *anyopaque) void {
            releases += 1;
        }
    };
    Mock.wraps = 0;
    Mock.releases = 0;

    var vt: hal.VTable = undefined;
    vt = hal.metal.vtable;
    vt.bufferWrapHostNoCopy = Mock.wrap;
    vt.bufferRelease = Mock.release;

    var dummy: u8 = 0;
    const dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&dummy),
        .info = .{ .backend = .metal, .has_unified_memory = true },
    };

    // Legacy constructor keeps APPLE_PAGE_SIZE for both page sizes.
    var wraps_legacy = qs.WrapCache.initWithVTable(alloc, &vt);
    defer wraps_legacy.deinit();
    try std.testing.expectEqual(qs.types.APPLE_PAGE_SIZE, wraps_legacy.page_size);
    try std.testing.expectEqual(qs.types.APPLE_PAGE_SIZE, wraps_legacy.host_page_size);

    var wraps4 = try qs.WrapCache.initWithVTableAndPageSize(alloc, &vt, 4096, 4096);
    defer wraps4.deinit();
    try std.testing.expectEqual(@as(usize, 4096), wraps4.page_size);

    const ptr: *const anyopaque = @ptrFromInt(0x10003f00);
    const view = try wraps4.wrapExternal(dev, ptr, 512);
    try std.testing.expectEqual(@as(usize, 0x10003000), Mock.last_ptr);
    try std.testing.expectEqual(@as(usize, 8192), Mock.last_len);
    try std.testing.expectEqual(@as(usize, 0xf00), view.byte_offset);
    try std.testing.expectEqual(@as(usize, 1), Mock.wraps);

    // Second wrap hits the cache under the same page-size key.
    const view2 = try wraps4.wrapExternal(dev, ptr, 512);
    try std.testing.expectEqual(view.mtl_buf, view2.mtl_buf);
    try std.testing.expectEqual(@as(usize, 1), Mock.wraps);
    try std.testing.expect(wraps4.lookupExternal(ptr, 512) != null);

    // 64 KiB wrap on a 16 KiB host: wraps 64 KiB bounds and records the host page for chunk slack.
    var wraps64 = try qs.WrapCache.initWithVTableAndPageSize(alloc, &vt, 65536, 16384);
    defer wraps64.deinit();
    try std.testing.expectEqual(@as(usize, 64 * 1024), wraps64.page_size);
    try std.testing.expectEqual(@as(usize, 16 * 1024), wraps64.host_page_size);
    _ = try wraps64.wrapExternal(dev, ptr, 512);
    try std.testing.expectEqual(@as(usize, 0x10000000), Mock.last_ptr);
    try std.testing.expectEqual(@as(usize, 65536), Mock.last_len);

    // Invalid page sizes fail closed instead of being silently replaced.
    try std.testing.expectError(qs.Error.InvalidShape, qs.WrapCache.initWithVTableAndPageSize(alloc, &vt, 1024, 1024));
    try std.testing.expectError(qs.Error.InvalidShape, qs.WrapCache.initWithVTableAndPageSize(alloc, &vt, 3000, 4096));
    try std.testing.expectError(qs.Error.InvalidShape, qs.WrapCache.initWithVTableAndPageSize(alloc, &vt, 131072, 4096));
    // Wrap page smaller than the host page (or host page itself invalid) is refused.
    try std.testing.expectError(qs.Error.InvalidShape, qs.WrapCache.initWithVTableAndPageSize(alloc, &vt, 4096, 16384));
    try std.testing.expectError(qs.Error.InvalidShape, qs.WrapCache.initWithVTableAndPageSize(alloc, &vt, 16384, 3000));
}

test "buffer: wrapExternalNoCopyWithPageSize uses the explicit page size at 4/16/64 KiB" {
    const hal = qs.backend;
    const Mock = struct {
        var last_len: usize = 0;
        var last_ptr: usize = 0;
        var wraps: usize = 0;
        fn wrap(_: *anyopaque, aligned_ptr: *anyopaque, aligned_len: usize) qs.Error!*anyopaque {
            last_ptr = @intFromPtr(aligned_ptr);
            last_len = aligned_len;
            wraps += 1;
            return aligned_ptr;
        }
    };
    var vt: hal.VTable = undefined;
    vt = hal.metal.vtable;
    vt.bufferWrapHostNoCopy = Mock.wrap;

    var dummy: u8 = 0;
    const dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&dummy),
        .info = .{ .backend = .metal, .has_unified_memory = true },
    };
    const ptr: *const anyopaque = @ptrFromInt(0x10003f00);
    const ptr_addr = @intFromPtr(ptr);

    const cases = [_]struct { ps: usize, base: usize, len: usize }{
        .{ .ps = 4096, .base = 0x10003000, .len = 8192 },
        .{ .ps = 16384, .base = 0x10000000, .len = 32768 },
        .{ .ps = 65536, .base = 0x10000000, .len = 65536 },
    };
    for (cases) |c| {
        Mock.last_ptr = 0;
        Mock.last_len = 0;
        Mock.wraps = 0;
        const view = try qs.Buffer.wrapExternalNoCopyWithPageSize(dev, ptr, 512, c.ps);
        try std.testing.expectEqual(c.base, Mock.last_ptr);
        try std.testing.expectEqual(c.len, Mock.last_len);
        try std.testing.expectEqual(@as(usize, 1), Mock.wraps);
        try std.testing.expectEqual(ptr_addr - c.base, view.byte_offset);
    }

    // Legacy no-arg wrapper keeps APPLE_PAGE_SIZE.
    Mock.last_ptr = 0;
    Mock.last_len = 0;
    const legacy = try qs.Buffer.wrapExternalNoCopy(dev, ptr, 512);
    try std.testing.expectEqual(@as(usize, 0x10000000), Mock.last_ptr);
    try std.testing.expectEqual(@as(usize, 32768), Mock.last_len);
    try std.testing.expectEqual(@as(usize, 0x3f00), legacy.byte_offset);

    // Invalid page sizes fail closed without calling the backend.
    for ([_]usize{ 0, 1024, 2048, 3000, 12288, 131072 }) |bad| {
        Mock.wraps = 0;
        try std.testing.expectError(qs.Error.InvalidShape, qs.Buffer.wrapExternalNoCopyWithPageSize(dev, ptr, 512, bad));
        try std.testing.expectEqual(@as(usize, 0), Mock.wraps);
    }
}

test "arena: initWithPageSize rounds capacity across 4 KiB, 16 KiB, and 64 KiB" {
    const hal = qs.backend;
    const Mock = struct {
        fn bufferAlloc(_: *anyopaque, length: usize, domain: hal.MemoryDomain) qs.Error!hal.RawBuffer {
            const b = std.testing.allocator.create([1]u8) catch return qs.Error.OutOfMemory;
            b.* = .{0};
            return .{ .raw = @ptrCast(b), .host_ptr = b, .len = length, .domain = domain };
        }
        fn bufferRelease(raw: *anyopaque) void {
            const b: *[1]u8 = @ptrCast(@alignCast(raw));
            std.testing.allocator.destroy(b);
        }
    };
    var vt: hal.VTable = undefined;
    vt = hal.metal.vtable;
    vt.bufferAlloc = Mock.bufferAlloc;
    vt.bufferRelease = Mock.bufferRelease;
    var dummy: u8 = 0;
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrCast(&dummy), .info = .{} };

    const cases = [_]struct { ps: usize, min_ps: usize, req: usize, want: usize }{
        .{ .ps = 4096, .min_ps = 4096, .req = 1000, .want = 4096 },
        .{ .ps = 16384, .min_ps = 4096, .req = 1000, .want = 16384 },
        .{ .ps = 65536, .min_ps = 16384, .req = 1000, .want = 65536 },
        .{ .ps = 4096, .min_ps = 4096, .req = 10000, .want = 12288 },
        .{ .ps = 16384, .min_ps = 16384, .req = 40000, .want = 49152 },
        .{ .ps = 65536, .min_ps = 65536, .req = 70000, .want = 131072 },
    };
    for (cases) |c| {
        var arena = try qs.Arena.initWithPageSize(dev, c.req, c.ps, c.min_ps);
        try std.testing.expectEqual(c.want, arena.capacity());
        try std.testing.expectEqual(c.ps, arena.page_size);
        // Allocation stays 256-byte aligned and fails closed past capacity.
        const slice = try arena.allocBytes(100);
        try std.testing.expectEqual(@as(usize, 0), slice.byte_offset);
        try std.testing.expectError(qs.Error.ArenaOutOfMemory, arena.allocBytes(c.want));
        arena.deinit();
    }

    // Legacy init() keeps APPLE_PAGE_SIZE.
    var legacy_arena = try qs.Arena.init(dev, 1);
    try std.testing.expectEqual(qs.types.APPLE_PAGE_SIZE, legacy_arena.capacity());
    try std.testing.expectEqual(qs.types.APPLE_PAGE_SIZE, legacy_arena.page_size);
    legacy_arena.deinit();

    // Invalid page sizes fail closed (no silent fallback).
    try std.testing.expectError(qs.Error.InvalidShape, qs.Arena.initWithPageSize(dev, 1, 1024, 4096));
    try std.testing.expectError(qs.Error.InvalidShape, qs.Arena.initWithPageSize(dev, 1, 3000, 4096));
    try std.testing.expectError(qs.Error.InvalidShape, qs.Arena.initWithPageSize(dev, 1, 131072, 4096));
    try std.testing.expectError(qs.Error.InvalidShape, qs.Arena.initWithPageSize(dev, 1, 4096, 16384));
}

test "weights: shardChunkLimitFor takes wrap and host page sizes as data and applies slack" {
    // Unlimited device memory never chunks.
    try std.testing.expectEqual(std.math.maxInt(usize), try qs.weights.shardChunkLimitFor(0, 4096, 4096));
    try std.testing.expectEqual(std.math.maxInt(usize), try qs.weights.shardChunkLimitFor(0, 16384, 4096));
    try std.testing.expectEqual(std.math.maxInt(usize), try qs.weights.shardChunkLimitFor(0, 65536, 16384));

    for ([_]usize{ 4096, 16384, 65536 }) |ps| {
        // A max smaller than one page still returns one wrap page.
        try std.testing.expectEqual(ps, try qs.weights.shardChunkLimitFor(1, ps, ps));

        // Equal wrap and host page: no slack, exact whole-page multiple.
        try std.testing.expectEqual(8 * ps, try qs.weights.shardChunkLimitFor(8 * ps, ps, ps));
        try std.testing.expectEqual(5 * ps, try qs.weights.shardChunkLimitFor(5 * ps + 123, ps, ps));
    }

    // Slack branch: wrap page larger than host page reserves one wrap page when >= 2 pages.
    try std.testing.expectEqual(7 * 65536, try qs.weights.shardChunkLimitFor(8 * 65536, 65536, 16384));
    try std.testing.expectEqual(7 * 65536, try qs.weights.shardChunkLimitFor(8 * 65536, 65536, 4096));
    try std.testing.expectEqual(4 * 65536, try qs.weights.shardChunkLimitFor(5 * 65536 + 123, 65536, 16384));
    // A single wrap page max cannot afford slack: stays one page.
    try std.testing.expectEqual(65536, try qs.weights.shardChunkLimitFor(65536, 65536, 16384));
    try std.testing.expectEqual(16384, try qs.weights.shardChunkLimitFor(2 * 16384, 16384, 4096));

    // Invalid page sizes fail closed.
    try std.testing.expectError(qs.Error.InvalidShape, qs.weights.shardChunkLimitFor(8 * 4096, 12345, 4096));
    try std.testing.expectError(qs.Error.InvalidShape, qs.weights.shardChunkLimitFor(8 * 4096, 4096, 3000));
    try std.testing.expectError(qs.Error.InvalidShape, qs.weights.shardChunkLimitFor(8 * 4096, 131072, 4096));
}

test "weights: AlignedWeightArena page size drives slab rounding across 4 KiB, 16 KiB, and 64 KiB" {
    const alloc = std.testing.allocator;
    const hal = qs.backend;
    const MockBuf = struct {
        bytes: []align(128) u8,
    };
    const Mock = struct {
        fn bufferAlloc(_: *anyopaque, length: usize, domain: hal.MemoryDomain) qs.Error!hal.RawBuffer {
            const b = alloc.create(MockBuf) catch return qs.Error.OutOfMemory;
            errdefer alloc.destroy(b);
            b.bytes = alloc.alignedAlloc(u8, .fromByteUnits(128), length) catch return qs.Error.OutOfMemory;
            @memset(b.bytes, 0);
            return .{ .raw = @ptrCast(b), .host_ptr = b.bytes.ptr, .len = length, .domain = domain };
        }
        fn bufferRelease(raw: *anyopaque) void {
            const b: *MockBuf = @ptrCast(@alignCast(raw));
            alloc.free(b.bytes);
            alloc.destroy(b);
        }
    };
    var vt: hal.VTable = undefined;
    vt = hal.metal.vtable;
    vt.bufferAlloc = Mock.bufferAlloc;
    vt.bufferRelease = Mock.bufferRelease;
    var dummy: u8 = 0;
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrCast(&dummy), .info = .{ .backend = .metal, .has_unified_memory = true } };

    const payload = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    for ([_]usize{ 4096, 16384, 65536 }) |ps| {
        var arena = try qs.AlignedWeightArena.initWithPageSize(alloc, ps, 4096);
        defer arena.deinit();
        try std.testing.expectEqual(ps, arena.page_size);
        // Force the minimum slab length so the rounded payload size drives the allocation.
        arena.next_slab_bytes = 1;
        arena.max_slab_bytes = 1;
        const t = try arena.copyAligned(dev, &payload, &.{4}, .bfloat16, null, null);
        try std.testing.expectEqual(@as(usize, 0), t.byte_offset);
        try std.testing.expectEqual(@as(usize, 1), arena.slabs.items.len);
        try std.testing.expectEqual(ps, arena.slabs.items[0].buf.len);

        // A payload one byte over the page rolls to a new 2-page slab.
        const big = try alloc.alloc(u8, ps + 1);
        defer alloc.free(big);
        @memset(big, 7);
        const t2 = try arena.copyAligned(dev, big, &.{@intCast(ps + 1)}, .int8, null, null);
        try std.testing.expectEqual(@as(usize, 0), t2.byte_offset);
        try std.testing.expectEqual(@as(usize, 2), arena.slabs.items.len);
        try std.testing.expectEqual(2 * ps, arena.slabs.items[1].buf.len);
        try std.testing.expect(t2.mtl_buf != t.mtl_buf);
    }

    // Legacy init() keeps APPLE_PAGE_SIZE.
    const default_arena = qs.AlignedWeightArena.init(alloc);
    try std.testing.expectEqual(qs.types.APPLE_PAGE_SIZE, default_arena.page_size);

    // Invalid page sizes fail closed.
    try std.testing.expectError(qs.Error.InvalidShape, qs.AlignedWeightArena.initWithPageSize(alloc, 3000, 4096));
    try std.testing.expectError(qs.Error.InvalidShape, qs.AlignedWeightArena.initWithPageSize(alloc, 131072, 4096));
    try std.testing.expectError(qs.Error.InvalidShape, qs.AlignedWeightArena.initWithPageSize(alloc, 4096, 16384));
}

test "weights: checkMemoryBudget tagged MemoryBudget refuses zero budget and formats diagnostics" {
    var diag: qs.weights.MemoryAdmission = .{};

    // explicit_unlimited admits any size and records required bytes.
    try qs.weights.checkMemoryBudget(@as(u64, 1) << 40, .explicit_unlimited, &diag);
    try std.testing.expect(diag.fits());
    try std.testing.expectEqual(@as(u64, 1) << 40, diag.required_bytes);
    try std.testing.expect(diag.explicit_unlimited);
    var fmt_buf: [192]u8 = undefined;
    try std.testing.expect(std.mem.startsWith(u8, diag.formatDiagnostic(&fmt_buf), "memory budget ok:"));

    // Exact fit passes under a limit.
    diag = .{};
    try qs.weights.checkMemoryBudget(1000, .{ .limit_bytes = 1000 }, &diag);
    try std.testing.expect(diag.fits());
    try std.testing.expectEqual(@as(u64, 0), diag.deficitBytes());
    try std.testing.expectEqual(@as(u64, 1000), diag.budget_bytes);
    const ok_text = diag.formatDiagnostic(&fmt_buf);
    try std.testing.expect(std.mem.startsWith(u8, ok_text, "memory budget ok:"));
    try std.testing.expect(std.mem.indexOf(u8, ok_text, "required_bytes=1000") != null);

    // limit_bytes = 0 means an unknown budget: fails closed even for a tiny checkpoint.
    diag = .{};
    try std.testing.expectError(
        qs.Error.MemoryBudgetExceeded,
        qs.weights.checkMemoryBudget(1, .{ .limit_bytes = 0 }, &diag),
    );
    try std.testing.expect(!diag.fits());
    try std.testing.expectEqual(@as(u64, 1), diag.required_bytes);
    try std.testing.expectEqual(@as(u64, 0), diag.budget_bytes);
    try std.testing.expectError(qs.Error.MemoryBudgetExceeded, qs.weights.checkMemoryBudget(0, .{ .limit_bytes = 0 }, null));

    // Over budget fails closed with exact required/budget/deficit bytes.
    diag = .{};
    try std.testing.expectError(
        qs.Error.MemoryBudgetExceeded,
        qs.weights.checkMemoryBudget(1200, .{ .limit_bytes = 1000 }, &diag),
    );
    try std.testing.expect(!diag.fits());
    try std.testing.expectEqual(@as(u64, 1200), diag.required_bytes);
    try std.testing.expectEqual(@as(u64, 1000), diag.budget_bytes);
    try std.testing.expectEqual(@as(u64, 200), diag.deficitBytes());
    const text = diag.formatDiagnostic(&fmt_buf);
    try std.testing.expect(std.mem.startsWith(u8, text, "memory budget exceeded:"));
    try std.testing.expect(std.mem.indexOf(u8, text, "required_bytes=1200") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "budget_bytes=1000") != null);
    try std.testing.expect(std.mem.indexOf(u8, text, "deficit_bytes=200") != null);

    // null out_diag is accepted.
    try std.testing.expectError(
        qs.Error.MemoryBudgetExceeded,
        qs.weights.checkMemoryBudget(5, .{ .limit_bytes = 4 }, null),
    );
}

test "weights: openWithBudget, openDirWithBudget, openSingleFileWithBudget, and device-budget opens" {
    const alloc = std.testing.allocator;
    const hal = qs.backend;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try std.fmt.allocPrint(alloc, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer alloc.free(root);

    const hdr_a =
        \\{"layer0.w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}
    ;
    const pay_a = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const hdr_b =
        \\{"layer1.w":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}}
    ;
    const pay_b = [_]u8{ 9, 10, 11, 12, 13, 14, 15, 16 };

    const buf_a = try buildSafetensorsBytes(alloc, hdr_a, &pay_a);
    defer alloc.free(buf_a);
    const buf_b = try buildSafetensorsBytes(alloc, hdr_b, &pay_b);
    defer alloc.free(buf_b);

    // Device with a working-set budget, and one that reports 0 (unknown budget -> fail closed).
    var vt: hal.VTable = undefined;
    vt = hal.metal.vtable;
    var dummy: u8 = 0;
    const zero_budget_dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&dummy),
        .info = .{ .backend = .metal, .recommended_working_set_bytes = 0 },
    };
    const budget_dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&dummy),
        .info = .{ .backend = .metal, .recommended_working_set_bytes = buf_a.len },
    };

    // -- Single file --
    try tmp.dir.createDirPath(std.testing.io, "single");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "single/model.safetensors", .data = buf_a });
    const single_path = try std.fmt.allocPrint(alloc, "{s}/single/model.safetensors", .{root});
    defer alloc.free(single_path);

    // Exact-fit budget passes and reports exact required bytes.
    var diag: qs.weights.MemoryAdmission = .{};
    var sf = try qs.weights.SafetensorsFile.openWithBudget(alloc, single_path, .{ .limit_bytes = buf_a.len }, &diag);
    defer sf.deinit(null);
    try std.testing.expect(diag.fits());
    try std.testing.expectEqual(@as(u64, buf_a.len), diag.required_bytes);
    try std.testing.expectEqual(@as(u64, buf_a.len), diag.budget_bytes);
    try std.testing.expectEqualSlices(u8, &pay_a, sf.getBytes("layer0.w").?);

    // One byte short fails closed before mmap with exact diagnostic.
    diag = .{};
    try std.testing.expectError(
        qs.Error.MemoryBudgetExceeded,
        qs.weights.SafetensorsFile.openWithBudget(alloc, single_path, .{ .limit_bytes = buf_a.len - 1 }, &diag),
    );
    try std.testing.expect(!diag.fits());
    try std.testing.expectEqual(@as(u64, buf_a.len), diag.required_bytes);
    try std.testing.expectEqual(@as(u64, buf_a.len - 1), diag.budget_bytes);
    try std.testing.expectEqual(@as(u64, 1), diag.deficitBytes());

    // limit_bytes = 0 (unknown budget) refuses; explicit_unlimited and legacy open() still work.
    try std.testing.expectError(
        qs.Error.MemoryBudgetExceeded,
        qs.weights.SafetensorsFile.openWithBudget(alloc, single_path, .{ .limit_bytes = 0 }, null),
    );
    var sf_unlimited = try qs.weights.SafetensorsFile.openWithBudget(alloc, single_path, .explicit_unlimited, null);
    defer sf_unlimited.deinit(null);
    try std.testing.expectEqual(@as(usize, 1), sf_unlimited.tensorCount());
    var sf_legacy = try qs.weights.SafetensorsFile.open(alloc, single_path);
    defer sf_legacy.deinit(null);
    try std.testing.expectEqual(@as(usize, 1), sf_legacy.tensorCount());

    // Device-budget opens: zero recommended working set refuses; sufficient budget opens; over-refuses.
    diag = .{};
    try std.testing.expectError(
        qs.Error.MemoryBudgetExceeded,
        qs.weights.SafetensorsFile.openForDevice(alloc, single_path, zero_budget_dev, &diag),
    );
    try std.testing.expectEqual(@as(u64, buf_a.len), diag.required_bytes);
    try std.testing.expectEqual(@as(u64, 0), diag.budget_bytes);
    var sf_dev = try qs.weights.SafetensorsFile.openForDevice(alloc, single_path, budget_dev, &diag);
    defer sf_dev.deinit(null);
    try std.testing.expect(diag.fits());
    const tight_budget_dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&dummy),
        .info = .{ .backend = .metal, .recommended_working_set_bytes = buf_a.len - 1 },
    };
    try std.testing.expectError(
        qs.Error.MemoryBudgetExceeded,
        qs.weights.SafetensorsFile.openForDevice(alloc, single_path, tight_budget_dev, &diag),
    );
    try std.testing.expectEqual(@as(u64, buf_a.len - 1), diag.budget_bytes);
    try std.testing.expectEqual(@as(u64, buf_a.len), diag.required_bytes);

    // -- Single-file directory (model.safetensors fallback) --
    const single_dir = try std.fmt.allocPrint(alloc, "{s}/single", .{root});
    defer alloc.free(single_dir);
    diag = .{};
    try std.testing.expectError(
        qs.Error.MemoryBudgetExceeded,
        qs.weights.ShardedSafetensors.openDirWithBudget(alloc, single_dir, .{ .limit_bytes = buf_a.len - 1 }, &diag),
    );
    try std.testing.expectEqual(@as(u64, buf_a.len), diag.required_bytes);
    try std.testing.expectEqual(@as(u64, buf_a.len - 1), diag.budget_bytes);
    var m_single = try qs.weights.ShardedSafetensors.openDirWithBudget(alloc, single_dir, .{ .limit_bytes = buf_a.len }, &diag);
    defer m_single.deinit();
    try std.testing.expect(diag.fits());
    try std.testing.expectEqual(@as(u64, buf_a.len), diag.required_bytes);
    try std.testing.expectEqualSlices(u8, &pay_a, m_single.getBytes("layer0.w").?);

    // -- Directory-scan fallback: a single unnamed *.safetensors (no index, no model.safetensors) --
    try tmp.dir.createDirPath(std.testing.io, "scan_only");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "scan_only/weights_only.safetensors", .data = buf_b });
    const scan_dir = try std.fmt.allocPrint(alloc, "{s}/scan_only", .{root});
    defer alloc.free(scan_dir);
    diag = .{};
    try std.testing.expectError(
        qs.Error.MemoryBudgetExceeded,
        qs.weights.ShardedSafetensors.openDirWithBudget(alloc, scan_dir, .{ .limit_bytes = buf_b.len - 1 }, &diag),
    );
    try std.testing.expectEqual(@as(u64, buf_b.len), diag.required_bytes);
    try std.testing.expectEqual(@as(u64, buf_b.len - 1), diag.budget_bytes);
    var m_scan = try qs.weights.ShardedSafetensors.openDirWithBudget(alloc, scan_dir, .{ .limit_bytes = buf_b.len }, &diag);
    defer m_scan.deinit();
    try std.testing.expect(diag.fits());
    try std.testing.expectEqual(@as(u64, buf_b.len), diag.required_bytes);
    try std.testing.expectEqualSlices(u8, &pay_b, m_scan.getBytes("layer1.w").?);

    // -- openSingleFileWithBudget / openSingleFileForDevice --
    const scan_file = try std.fmt.allocPrint(alloc, "{s}/scan_only/weights_only.safetensors", .{root});
    defer alloc.free(scan_file);
    diag = .{};
    try std.testing.expectError(
        qs.Error.MemoryBudgetExceeded,
        qs.weights.ShardedSafetensors.openSingleFileWithBudget(alloc, scan_file, .{ .limit_bytes = buf_b.len - 1 }, &diag),
    );
    try std.testing.expectEqual(@as(u64, buf_b.len), diag.required_bytes);
    try std.testing.expectEqual(@as(u64, buf_b.len - 1), diag.budget_bytes);
    var m_sf = try qs.weights.ShardedSafetensors.openSingleFileWithBudget(alloc, scan_file, .{ .limit_bytes = buf_b.len }, &diag);
    defer m_sf.deinit();
    try std.testing.expect(diag.fits());
    try std.testing.expectEqual(@as(u64, buf_b.len), diag.required_bytes);
    try std.testing.expectError(
        qs.Error.MemoryBudgetExceeded,
        qs.weights.ShardedSafetensors.openSingleFileForDevice(alloc, scan_file, zero_budget_dev, &diag),
    );
    const scan_budget_dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&dummy),
        .info = .{ .backend = .metal, .recommended_working_set_bytes = buf_b.len },
    };
    var m_sf_dev = try qs.weights.ShardedSafetensors.openSingleFileForDevice(alloc, scan_file, scan_budget_dev, &diag);
    defer m_sf_dev.deinit();
    try std.testing.expect(diag.fits());

    // -- Sharded directory (index.json) --
    try tmp.dir.createDirPath(std.testing.io, "sharded");
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "sharded/model-00001-of-00002.safetensors", .data = buf_a });
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "sharded/model-00002-of-00002.safetensors", .data = buf_b });
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "sharded/model.safetensors.index.json",
        .data =
        \\{"weight_map":{"layer0.w":"model-00001-of-00002.safetensors","layer1.w":"model-00002-of-00002.safetensors"}}
        ,
    });
    const sharded_dir = try std.fmt.allocPrint(alloc, "{s}/sharded", .{root});
    defer alloc.free(sharded_dir);
    const total: u64 = @intCast(buf_a.len + buf_b.len);

    // Exact-fit budget passes and sums every shard's fstat size on the open fds.
    diag = .{};
    var m_sharded = try qs.weights.ShardedSafetensors.openDirWithBudget(alloc, sharded_dir, .{ .limit_bytes = total }, &diag);
    defer m_sharded.deinit();
    try std.testing.expect(diag.fits());
    try std.testing.expectEqual(total, diag.required_bytes);
    try std.testing.expectEqual(total, diag.budget_bytes);
    try std.testing.expectEqual(@as(usize, 2), m_sharded.shardCount());
    try std.testing.expectEqualSlices(u8, &pay_b, m_sharded.getBytes("layer1.w").?);

    // One byte short refuses before mapping any shard: exact (required, budget).
    diag = .{};
    try std.testing.expectError(
        qs.Error.MemoryBudgetExceeded,
        qs.weights.ShardedSafetensors.openDirWithBudget(alloc, sharded_dir, .{ .limit_bytes = total - 1 }, &diag),
    );
    try std.testing.expect(!diag.fits());
    try std.testing.expectEqual(total, diag.required_bytes);
    try std.testing.expectEqual(total - 1, diag.budget_bytes);
    try std.testing.expectEqual(@as(u64, 1), diag.deficitBytes());

    // Device-budget open on the sharded dir: 0 budget refuses, sufficient budget opens.
    diag = .{};
    try std.testing.expectError(
        qs.Error.MemoryBudgetExceeded,
        qs.weights.ShardedSafetensors.openDirForDevice(alloc, sharded_dir, zero_budget_dev, &diag),
    );
    try std.testing.expectEqual(total, diag.required_bytes);
    const sharded_dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrCast(&dummy),
        .info = .{ .backend = .metal, .recommended_working_set_bytes = total },
    };
    var m_sharded_dev = try qs.weights.ShardedSafetensors.openDirForDevice(alloc, sharded_dir, sharded_dev, &diag);
    defer m_sharded_dev.deinit();
    try std.testing.expect(diag.fits());
    try std.testing.expectEqual(total, diag.required_bytes);

    // Legacy openDir() (explicit unlimited) is unchanged.
    var m_legacy = try qs.weights.ShardedSafetensors.openDir(alloc, sharded_dir);
    defer m_legacy.deinit();
    try std.testing.expectEqual(@as(usize, 2), m_legacy.count());
}

test "weights: sharded admission seam counts zero mmaps on refusal and fails closed on overflow" {
    const alloc = std.testing.allocator;
    const index_json =
        \\{"weight_map":{"a.w":"s1.safetensors","b.w":"s2.safetensors"}}
    ;
    const hdr =
        \\{"a.w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}
    ;
    const pay = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const shard_bytes = try buildSafetensorsAlignedBytes(alloc, hdr, &pay);
    defer alloc.free(shard_bytes);

    // Counting seam: mimics the disk loader's order (sum -> admit -> map only if admitted) and
    // records how many shards were actually mapped/parsed.
    const Counting = struct {
        open_calls: usize = 0,
        map_calls: usize = 0,
        sizes: [2]u64 = .{ 0, 0 },
        buf: []align(std.heap.page_size_min) const u8 = &.{},

        fn openShards(
            ctx: *anyopaque,
            a: std.mem.Allocator,
            names: []const []const u8,
            budget: qs.weights.MemoryBudget,
            out_diag: ?*qs.weights.MemoryAdmission,
        ) qs.Error![]qs.SafetensorsFile {
            const self_src: *@This() = @ptrCast(@alignCast(ctx));
            self_src.open_calls += 1;
            var total: u64 = 0;
            for (names, 0..) |_, i| {
                total = std.math.add(u64, total, self_src.sizes[i]) catch {
                    const limit: u64 = switch (budget) {
                        .limit_bytes => |l| l,
                        .explicit_unlimited => 0,
                    };
                    if (out_diag) |d| d.* = .{ .required_bytes = std.math.maxInt(u64), .budget_bytes = limit, .overflowed = true };
                    return qs.Error.MemoryBudgetExceeded;
                };
            }
            if (out_diag) |d| d.* = .{};
            qs.weights.checkMemoryBudget(total, budget, out_diag) catch |err| return err;

            const out = a.alloc(qs.SafetensorsFile, names.len) catch return qs.Error.OutOfMemory;
            errdefer a.free(out);
            var n: usize = 0;
            errdefer for (out[0..n]) |*s| s.deinit(null);
            for (names, 0..) |_, i| {
                _ = i;
                self_src.map_calls += 1;
                out[n] = qs.SafetensorsFile.parseBuffer(a, self_src.buf, false) catch |err| return err;
                n += 1;
            }
            return out;
        }
    };
    var counting: Counting = .{ .buf = shard_bytes };

    // 1. Over-budget refusal: required agrees with the seam sum and ZERO shards are mapped.
    counting = .{ .sizes = .{ shard_bytes.len, shard_bytes.len }, .buf = shard_bytes };
    var diag: qs.weights.MemoryAdmission = .{};
    try std.testing.expectError(
        qs.Error.MemoryBudgetExceeded,
        qs.weights.ShardedSafetensors.loadFromIndexJsonWithSource(
            alloc,
            index_json,
            .{ .ctx = @ptrCast(&counting), .openShardsFn = Counting.openShards },
            .{ .limit_bytes = 1 },
            &diag,
        ),
    );
    try std.testing.expectEqual(@as(usize, 1), counting.open_calls);
    try std.testing.expectEqual(@as(usize, 0), counting.map_calls);
    try std.testing.expectEqual(@as(u64, 1), diag.budget_bytes);
    try std.testing.expect(!diag.fits());

    // 2. limit_bytes = 0 (unknown budget) refuses with zero maps.
    counting = .{ .sizes = .{ shard_bytes.len, shard_bytes.len }, .buf = shard_bytes };
    diag = .{};
    try std.testing.expectError(
        qs.Error.MemoryBudgetExceeded,
        qs.weights.ShardedSafetensors.loadFromIndexJsonWithSource(
            alloc,
            index_json,
            .{ .ctx = @ptrCast(&counting), .openShardsFn = Counting.openShards },
            .{ .limit_bytes = 0 },
            &diag,
        ),
    );
    try std.testing.expectEqual(@as(usize, 0), counting.map_calls);
    try std.testing.expectEqual(@as(u64, 0), diag.budget_bytes);

    // 3. Sum overflow fails closed with MemoryBudgetExceeded and required_bytes = maxInt(u64),
    //    with zero maps.
    counting = .{ .sizes = .{ std.math.maxInt(u64), 1 }, .buf = shard_bytes };
    diag = .{};
    try std.testing.expectError(
        qs.Error.MemoryBudgetExceeded,
        qs.weights.ShardedSafetensors.loadFromIndexJsonWithSource(
            alloc,
            index_json,
            .{ .ctx = @ptrCast(&counting), .openShardsFn = Counting.openShards },
            .{ .limit_bytes = std.math.maxInt(u64) },
            &diag,
        ),
    );
    try std.testing.expectEqual(@as(usize, 0), counting.map_calls);
    try std.testing.expectEqual(std.math.maxInt(u64), diag.required_bytes);
    try std.testing.expectEqual(std.math.maxInt(u64), diag.budget_bytes);
    try std.testing.expect(!diag.fits());
}

fn buildSafetensorsBytes(alloc: std.mem.Allocator, header_json: []const u8, payload: []const u8) ![]u8 {
    const total = 8 + header_json.len + payload.len;
    const buf = try alloc.alloc(u8, total);
    std.mem.writeInt(u64, buf[0..8], header_json.len, .little);
    @memcpy(buf[8 .. 8 + header_json.len], header_json);
    @memcpy(buf[8 + header_json.len .. total], payload);
    return buf;
}

fn buildSafetensorsAlignedBytes(alloc: std.mem.Allocator, header_json: []const u8, payload: []const u8) ![]align(std.heap.page_size_min) u8 {
    const total = 8 + header_json.len + payload.len;
    const buf = try alloc.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), total);
    std.mem.writeInt(u64, buf[0..8], header_json.len, .little);
    @memcpy(buf[8 .. 8 + header_json.len], header_json);
    @memcpy(buf[8 + header_json.len .. total], payload);
    return buf;
}
