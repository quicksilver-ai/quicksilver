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

fn kgTestDerivedRes(spills: u32, occ: u8) qs.kernel_groups.ResourceProfile {
    return .{ .registers_per_thread = 32, .spill_bytes = spills, .occupancy_pct = occ, .provenance = .derived };
}

fn kgTestAllowFusion(_: qs.kernel_groups.FusionCheckContext) qs.kernel_groups.FusionCheckResult {
    return .ok;
}

test "kernel_groups: LaunchTable parse, width buckets, and malformed rejections" {
    const kg = qs.kernel_groups;
    const lt = try kg.LaunchTable.parse("128:32,512:64,2048:128,max:256", 32, 256);
    try std.testing.expectEqual(@as(u32, 32), lt.threadsForWidth(1));
    try std.testing.expectEqual(@as(u32, 32), lt.threadsForWidth(128));
    try std.testing.expectEqual(@as(u32, 64), lt.threadsForWidth(129));
    try std.testing.expectEqual(@as(u32, 128), lt.threadsForWidth(2048));
    try std.testing.expectEqual(@as(u32, 256), lt.threadsForWidth(4096));
    try std.testing.expectError(qs.Error.InvalidShape, kg.LaunchTable.parse("128:33,max:256", 32, 256));
    try std.testing.expectError(qs.Error.InvalidShape, kg.LaunchTable.parse("128:32", 32, 256));
    try std.testing.expectError(qs.Error.InvalidShape, kg.LaunchTable.parse("max:32,128:64", 32, 256));
}

test "kernel_groups: subsumption specificity, ? glob not unconstrained, incomparable fallback, and specificity > priority" {
    const kg = qs.kernel_groups;
    const allocator = std.testing.allocator;
    const dummy_fn: *const anyopaque = @ptrFromInt(0x4000);
    const mm: kg.MathModeMask = .{ .fast = true, .precise = true };
    const clean = kgTestDerivedRes(0, 80);
    const host: kg.DeviceTarget = .{ .backend = .metal, .vendor = "apple", .chip = "Apple10-80c", .gpu_family = "apple10", .wave_size = 32 };
    const req = [_]kg.OpRequirement{.{ .op_id = "op.spec", .math_mode = .precise }};

    // `?` is NOT unconstrained like `*`: `{chip="?"}` does NOT get refined by `{}`!
    try std.testing.expect((kg.DeviceMatch{ .chip = "A" }).refines(.{ .chip = "?" }));
    try std.testing.expect(!(kg.DeviceMatch{}).refines(.{ .chip = "?" }));
    try std.testing.expect((kg.DeviceMatch{ .vendor = "apple" }).refines(.{ .chip = "*" }));

    // Device-specific built-in (prio=100) beats generic override (prio=500).
    {
        var reg = kg.KernelRegistry.init(allocator);
        defer reg.deinit();
        try reg.register(.{ .op_id = "op.spec", .backend = .metal, .variant_id = "gen", .source_group = "p", .priority = 500, .is_incumbent = false, .resources = clean, .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn });
        try reg.register(.{ .op_id = "op.spec", .backend = .metal, .variant_id = "a10", .source_group = "b", .device_match = .{ .vendor = "apple", .gpu_family = "apple10" }, .priority = 100, .is_incumbent = false, .resources = clean, .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn });
        var t = try reg.resolve(allocator, host, .{}, &req, null);
        defer t.deinit();
        try std.testing.expectEqualStrings("a10", t.get(0).?.impl.variant_id);
    }

    // Incomparable `chip="A*"` vs `{vendor=apple, gpu_family="apple10"}` ties at equal priority and resolves by priority when unequal.
    {
        var reg = kg.KernelRegistry.init(allocator);
        defer reg.deinit();
        try reg.register(.{ .op_id = "op.spec", .backend = .metal, .variant_id = "chip-a", .source_group = "g1", .device_match = .{ .chip = "A*" }, .priority = 100, .is_incumbent = false, .resources = clean, .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn });
        try reg.register(.{ .op_id = "op.spec", .backend = .metal, .variant_id = "fam-a10", .source_group = "g2", .device_match = .{ .vendor = "apple", .gpu_family = "apple10" }, .priority = 100, .is_incumbent = false, .resources = clean, .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn });
        var diag: kg.ResolveDiagnostic = undefined;
        try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolve(allocator, host, .{}, &req, &diag));
        try std.testing.expectEqual(kg.ResolveFailureKind.ambiguous_tie, diag.kind);
    }
}

test "kernel_groups: reversed registration order invariance and true runner-up" {
    const kg = qs.kernel_groups;
    const allocator = std.testing.allocator;
    const dummy_fn: *const anyopaque = @ptrFromInt(0x4000);
    const mm: kg.MathModeMask = .{ .precise = true };
    const clean = kgTestDerivedRes(0, 80);
    const host: kg.DeviceTarget = .{ .backend = .cuda, .vendor = "nvidia", .gpu_family = "sm86", .wave_size = 32 };
    const req = [_]kg.OpRequirement{.{ .op_id = "op.ver", .math_mode = .precise }};

    const low: kg.ImplDescriptor = .{ .op_id = "op.ver", .backend = .cuda, .variant_id = "low", .source_group = "g0", .priority = 0, .is_incumbent = false, .resources = clean, .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn };
    const mid: kg.ImplDescriptor = .{ .op_id = "op.ver", .backend = .cuda, .variant_id = "mid", .source_group = "g1", .priority = 100, .is_incumbent = false, .resources = clean, .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn };
    const top: kg.ImplDescriptor = .{ .op_id = "op.ver", .backend = .cuda, .variant_id = "top", .source_group = "g2", .priority = 200, .is_incumbent = false, .resources = clean, .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn };

    var reg1 = kg.KernelRegistry.init(allocator);
    defer reg1.deinit();
    try reg1.register(low);
    try reg1.register(top);
    try reg1.register(mid);
    var t1 = try reg1.resolve(allocator, host, .{}, &req, null);
    defer t1.deinit();
    try std.testing.expectEqualStrings("top", t1.get(0).?.impl.variant_id);
    try std.testing.expectEqualStrings("mid", t1.get(0).?.overridden_variant.?);
}

test "kernel_groups: VL-E1 R15 unknown/non-derived resources veto and derived spill/occupancy gates" {
    const kg = qs.kernel_groups;
    const allocator = std.testing.allocator;
    const dummy_fn: *const anyopaque = @ptrFromInt(0x4000);
    const mm: kg.MathModeMask = .{ .precise = true };
    const host: kg.DeviceTarget = .{ .backend = .metal, .gpu_family = "apple10", .wave_size = 32 };
    const req = [_]kg.OpRequirement{.{ .op_id = "op.r", .resource_gate = .{ .max_spill_bytes = 0, .min_occupancy_pct = 50 } }};

    // Default (unknown) resources AND declared-only resources MUST both be vetoed (R15).
    var reg = kg.KernelRegistry.init(allocator);
    defer reg.deinit();
    try reg.register(.{ .op_id = "op.r", .backend = .metal, .variant_id = "omitted-res", .source_group = "g", .priority = 500, .is_incumbent = false, .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn });
    try reg.register(.{ .op_id = "op.r", .backend = .metal, .variant_id = "declared-res", .source_group = "g", .priority = 400, .is_incumbent = false, .resources = .{ .spill_bytes = 0, .occupancy_pct = 100, .provenance = .declared }, .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn });
    try reg.register(.{ .op_id = "op.r", .backend = .metal, .variant_id = "spilling-derived", .source_group = "g", .priority = 300, .is_incumbent = false, .resources = kgTestDerivedRes(16, 80), .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn });

    var diag: kg.ResolveDiagnostic = undefined;
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolve(allocator, host, .{}, &req, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.all_candidates_vetoed_by_resources, diag.kind);
    try std.testing.expectEqual(@as(u32, 3), diag.vetoed_count);

    // Derived non-spilling candidate passes.
    try reg.register(.{ .op_id = "op.r", .backend = .metal, .variant_id = "clean-derived", .source_group = "g", .priority = 0, .is_incumbent = false, .resources = kgTestDerivedRes(0, 80), .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn });
    var t = try reg.resolve(allocator, host, .{}, &req, &diag);
    defer t.deinit();
    try std.testing.expectEqualStrings("clean-derived", t.get(0).?.impl.variant_id);
}

test "kernel_groups: VL-E1 R16 unmatched recipe pin fails loudly" {
    const kg = qs.kernel_groups;
    const allocator = std.testing.allocator;
    const dummy_fn: *const anyopaque = @ptrFromInt(0x4000);
    const mm: kg.MathModeMask = .{ .precise = true };
    const host: kg.DeviceTarget = .{ .backend = .metal, .gpu_family = "apple10", .wave_size = 32 };

    var reg = kg.KernelRegistry.init(allocator);
    defer reg.deinit();
    try reg.register(.{ .op_id = "op.pin", .backend = .metal, .variant_id = "nax-v2", .source_group = "g", .is_incumbent = false, .resources = kgTestDerivedRes(0, 80), .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn });

    var diag: kg.ResolveDiagnostic = undefined;
    // Typo `nax_v2` vs registered `nax-v2` MUST fail loudly with `unmatched_recipe_pin`.
    try std.testing.expectError(qs.Error.InvalidShape, reg.resolve(allocator, host, .{
        .overrides = &.{.{ .op_id = "op.pin", .pinned_variant = "nax_v2" }},
    }, &.{.{ .op_id = "op.pin" }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.unmatched_recipe_pin, diag.kind);
}

test "kernel_groups: VL-E1 R17/R09 preflight validates PTX/HSACO/source bytes and rejects null/empty math modes" {
    const kg = qs.kernel_groups;
    const allocator = std.testing.allocator;
    const dummy_fn: *const anyopaque = @ptrFromInt(0x4000);
    const mm: kg.MathModeMask = .{ .fast = true, .precise = true };
    const clean = kgTestDerivedRes(0, 80);
    const cuda: kg.DeviceTarget = .{ .backend = .cuda, .vendor = "nvidia", .gpu_family = "sm86", .wave_size = 32 };
    const rdna4: kg.DeviceTarget = .{ .backend = .rdna4_hsa, .vendor = "amd", .gpu_family = "gfx1201", .wave_size = 32 };

    var reg = kg.KernelRegistry.init(allocator);
    defer reg.deinit();
    // 1. Null built_math_mode fails closed.
    try reg.register(.{ .op_id = "op.null_mm", .backend = .cuda, .variant_id = "v0", .source_group = "g", .is_incumbent = false, .resources = clean, .built_math_mode = null, .supported_math_modes = mm, .invoke = dummy_fn });
    // 2. Empty supported_math_modes mask fails closed.
    try reg.register(.{ .op_id = "op.empty_mask", .backend = .cuda, .variant_id = "v0", .source_group = "g", .is_incumbent = false, .resources = clean, .built_math_mode = .precise, .supported_math_modes = .{}, .invoke = dummy_fn });
    // 3. Garbage PTX bytes fail preflight at resolve time.
    try reg.register(.{ .op_id = "op.garbage_ptx", .backend = .cuda, .variant_id = "v0", .source_group = "g", .is_incumbent = false, .resources = clean, .built_math_mode = .precise, .supported_math_modes = mm, .bundle = .{ .fn_name_z = "k_ok", .cuda_source = "NOT_VALID_PTX_OR_SOURCE", .math_mode = .precise } });
    // 4. Fast-math PTX (`fma.rn.f32`) tagged `.precise` fails preflight (R09/R17).
    try reg.register(.{ .op_id = "op.fast_ptx", .backend = .cuda, .variant_id = "v0", .source_group = "g", .is_incumbent = false, .resources = clean, .built_math_mode = .precise, .supported_math_modes = mm, .bundle = .{ .fn_name_z = "k_ok", .cuda_source = ".version 8.0\n.target sm_86\n.visible .entry k_ok() { fma.rn.f32 %f0,%f1,%f2,%f3; ret; }\n", .math_mode = .precise } });
    // 5. Garbage HSACO bytes fail preflight.
    try reg.register(.{ .op_id = "op.garbage_hsaco", .backend = .rdna4_hsa, .variant_id = "v0", .source_group = "g", .is_incumbent = false, .resources = clean, .built_math_mode = .precise, .supported_math_modes = mm, .bundle = .{ .fn_name_z = "k_ok", .hsaco_binary = "NOT_AN_ELF", .math_mode = .precise } });

    var diag: kg.ResolveDiagnostic = undefined;
    try std.testing.expectError(qs.Error.PipelineCompileFailed, reg.resolve(allocator, cuda, .{}, &.{.{ .op_id = "op.null_mm", .math_mode = .precise }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.math_mode_mismatch, diag.kind);

    try std.testing.expectError(qs.Error.PipelineCompileFailed, reg.resolve(allocator, cuda, .{}, &.{.{ .op_id = "op.empty_mask", .math_mode = .precise }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.math_mode_mismatch, diag.kind);

    try std.testing.expectError(qs.Error.PipelineCompileFailed, reg.resolve(allocator, cuda, .{}, &.{.{ .op_id = "op.garbage_ptx", .math_mode = .precise }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.preflight_failed, diag.kind);

    try std.testing.expectError(qs.Error.PipelineCompileFailed, reg.resolve(allocator, cuda, .{}, &.{.{ .op_id = "op.fast_ptx", .math_mode = .precise }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.preflight_failed, diag.kind);

    try std.testing.expectError(qs.Error.PipelineCompileFailed, reg.resolve(allocator, rdna4, .{}, &.{.{ .op_id = "op.garbage_hsaco", .math_mode = .precise }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.preflight_failed, diag.kind);
}

test "kernel_groups: VL-E1 R18 fused rounding required, declared refused in precise, legality_fn required, and optional fallback" {
    const kg = qs.kernel_groups;
    const allocator = std.testing.allocator;
    const dummy_fn: *const anyopaque = @ptrFromInt(0x4000);
    const mm: kg.MathModeMask = .{ .fast = true, .precise = true };
    const clean = kgTestDerivedRes(0, 80);
    const host: kg.DeviceTarget = .{ .backend = .metal, .gpu_family = "apple10", .wave_size = 32 };

    var reg = kg.KernelRegistry.init(allocator);
    defer reg.deinit();
    try reg.register(.{ .op_id = "qs.matmul.linear", .backend = .metal, .variant_id = "l1", .source_group = "g", .is_incumbent = false, .resources = clean, .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn });

    // 1. Fused override with NO `fusion_legality_fn` MUST fail closed.
    try reg.register(.{ .op_id = "qs.fused.no_legality", .backend = .metal, .variant_id = "f0", .source_group = "g", .is_incumbent = false, .replaces = .{ .steps = &.{.{ .op_id = "qs.matmul.linear", .contract_major = 1 }}, .intermediate_rounding = .preserved_exact, .rounding_provenance = .derived }, .fusion_legality_fn = null, .resources = clean, .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn });

    // 2. Fused override with undeclared `intermediate_rounding = null` MUST fail closed.
    try reg.register(.{ .op_id = "qs.fused.no_round", .backend = .metal, .variant_id = "f1", .source_group = "g", .is_incumbent = false, .replaces = .{ .steps = &.{.{ .op_id = "qs.matmul.linear", .contract_major = 1 }}, .intermediate_rounding = null }, .fusion_legality_fn = &kgTestAllowFusion, .resources = clean, .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn });

    // 3. Fused override with `declared`-only rounding MUST be refused in `.precise` mode (R18).
    try reg.register(.{ .op_id = "qs.fused.decl_round", .backend = .metal, .variant_id = "f2", .source_group = "g", .is_incumbent = false, .replaces = .{ .steps = &.{.{ .op_id = "qs.matmul.linear", .contract_major = 1 }}, .intermediate_rounding = .preserved_exact, .rounding_provenance = .declared }, .fusion_legality_fn = &kgTestAllowFusion, .resources = clean, .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn });

    // 4. Derived `preserved_exact` + legality_fn passes in `.precise` mode and marks atomic `replaced_by`.
    try reg.register(.{ .op_id = "qs.fused.ok", .backend = .metal, .variant_id = "f3", .source_group = "g", .is_incumbent = false, .replaces = .{ .steps = &.{.{ .op_id = "qs.matmul.linear", .contract_major = 1 }}, .intermediate_rounding = .preserved_exact, .rounding_provenance = .derived }, .fusion_legality_fn = &kgTestAllowFusion, .resources = clean, .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn });

    var diag: kg.ResolveDiagnostic = undefined;
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolve(allocator, host, .{}, &.{.{ .op_id = "qs.fused.no_legality", .math_mode = .precise }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.fusion_declaration_mismatch, diag.kind);

    try std.testing.expectError(qs.Error.PipelineCompileFailed, reg.resolve(allocator, host, .{}, &.{.{ .op_id = "qs.fused.no_round", .math_mode = .precise }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.fused_rounding_incompatible, diag.kind);

    try std.testing.expectError(qs.Error.PipelineCompileFailed, reg.resolve(allocator, host, .{}, &.{.{ .op_id = "qs.fused.decl_round", .math_mode = .precise }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.fused_rounding_incompatible, diag.kind);

    // Optional fused op with declared-only rounding gracefully falls back to null, keeping atomic active.
    {
        var fb = try reg.resolve(allocator, host, .{}, &.{
            .{ .op_id = "qs.matmul.linear", .math_mode = .precise },
            .{ .op_id = "qs.fused.decl_round", .math_mode = .precise, .required = false },
        }, &diag);
        defer fb.deinit();
        try std.testing.expect(fb.get(0) != null);
        try std.testing.expectEqual(@as(?kg.OpHandle, null), fb.get(0).?.replaced_by);
        try std.testing.expect(fb.get(1) == null);
    }

    {
        var ok = try reg.resolve(allocator, host, .{}, &.{
            .{ .op_id = "qs.matmul.linear", .math_mode = .precise },
            .{ .op_id = "qs.fused.ok", .math_mode = .precise },
        }, &diag);
        defer ok.deinit();
        try std.testing.expectEqual(@as(?kg.OpHandle, 1), ok.get(0).?.replaced_by);
    }
}

test "kernel_groups: VL-E1 R14 plugin default flags non-deterministic and determinism printed declared" {
    const kg = qs.kernel_groups;
    const ext = qs.ext;
    const allocator = std.testing.allocator;
    const host: kg.DeviceTarget = .{ .backend = .metal, .vendor = "apple", .gpu_family = "apple10", .wave_size = 32 };
    const fn_cb = struct {
        fn invoke(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    }.invoke;

    var preg = ext.PluginRegistry.init(allocator);
    defer preg.deinit();

    // R14 regression: `QsOpDesc` omitting `.flags` is NOT deterministic (rejected when `require_deterministic = true`).
    preg.require_deterministic = true;
    try std.testing.expectError(qs.Error.UnsupportedOperation, preg.registerOp(.{
        .name = "op.atomics_default",
        .invoke = &fn_cb,
    }));

    // Even when `QS_OP_FLAG_DETERMINISTIC` is self-asserted, legacy `registerOp` NEVER auto-grants `.precise`,
    // and explicit metadata still prints `[determinism=declared]` in the startup log.
    try preg.registerOpWithMeta(.{
        .name = "op.plugin_decl",
        .backends_mask = ext.QS_BACKEND_MASK_METAL,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .invoke = &fn_cb,
    }, .{
        .math_modes_mask = ext.QS_MATH_MODE_FAST,
        .built_math_mode = 1, // fast
        .source_group = "turbonax",
        .variant_id = "v1",
        .resources_derived = 1,
        .spill_bytes = 0,
        .occupancy_pct = 80,
    });

    var diag: kg.ResolveDiagnostic = undefined;
    try std.testing.expectError(qs.Error.PipelineCompileFailed, preg.resolveDispatchTable(allocator, host, .{}, &.{.{ .op_id = "op.plugin_decl", .math_mode = .precise }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.math_mode_mismatch, diag.kind);

    var t = try preg.resolveDispatchTable(allocator, host, .{}, &.{.{ .op_id = "op.plugin_decl", .math_mode = .fast }}, &diag);
    defer t.deinit();
    var log_buf: std.Io.Writer.Allocating = .init(allocator);
    defer log_buf.deinit();
    try t.formatStartupLog(&log_buf.writer);
    try std.testing.expect(std.mem.indexOf(u8, log_buf.written(), "[determinism=declared]") != null);
}

test "kernel_groups: A/B verdicts require explicit incumbent, name beaten incumbent, reject *, and block recipe-pin bypass" {
    const kg = qs.kernel_groups;
    const allocator = std.testing.allocator;
    const dummy_fn: *const anyopaque = @ptrFromInt(0x4000);
    const mm: kg.MathModeMask = .{ .fast = true, .precise = true };
    const clean = kgTestDerivedRes(0, 80);
    const host: kg.DeviceTarget = .{ .backend = .metal, .vendor = "apple", .chip = "Apple10-80c", .gpu_family = "apple10", .wave_size = 32 };
    const req = [_]kg.OpRequirement{.{ .op_id = "qs.fused.hc01", .math_mode = .precise }};

    var reg = kg.KernelRegistry.init(allocator);
    defer reg.deinit();

    // Omitting `is_incumbent` fails closed at register time.
    try std.testing.expectError(qs.Error.InvalidShape, reg.register(.{
        .op_id = "qs.fused.hc01",
        .backend = .metal,
        .variant_id = "omitted-inc",
        .source_group = "g",
        .resources = clean,
        .built_math_mode = .precise,
        .supported_math_modes = mm,
        .invoke = dummy_fn,
    }));

    try reg.register(.{ .op_id = "qs.fused.hc01", .backend = .metal, .variant_id = "turbonax-hand-hc01", .source_group = "turbonax", .device_match = .{ .vendor = "apple", .gpu_family = "apple10" }, .priority = kg.PRIORITY_TUNED, .is_incumbent = true, .resources = clean, .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn });
    try reg.register(.{ .op_id = "qs.fused.hc01", .backend = .metal, .variant_id = "fusion-lbn", .source_group = "quickgroup-fusion", .device_match = .{ .vendor = "apple", .gpu_family = "apple10" }, .priority = kg.PRIORITY_FUSED_OVERRIDE, .is_incumbent = false, .resources = clean, .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn });

    // 1. Even a recipe pin CANNOT displace the incumbent without a recorded verdict.
    {
        var t = try reg.resolve(allocator, host, .{
            .overrides = &.{.{ .op_id = "qs.fused.hc01", .pinned_variant = "fusion-lbn" }},
        }, &req, null);
        defer t.deinit();
        try std.testing.expectEqualStrings("turbonax-hand-hc01", t.get(0).?.impl.variant_id);
    }

    // 2. Wildcard `device_class = "*"` OR wrong `incumbent_variant` MUST NOT displace incumbent.
    const bad_verdicts = [_]kg.AbVerdict{
        .{ .op_id = "qs.fused.hc01", .device_class = "*", .incumbent_group = "turbonax", .incumbent_variant = "turbonax-hand-hc01", .candidate_group = "quickgroup-fusion", .candidate_variant = "fusion-lbn", .status = .at_least_as_fast, .evidence_ref = "run-wild" },
        .{ .op_id = "qs.fused.hc01", .device_class = "apple10*", .incumbent_group = "turbonax", .incumbent_variant = "wrong-incumbent", .candidate_group = "quickgroup-fusion", .candidate_variant = "fusion-lbn", .status = .at_least_as_fast, .evidence_ref = "run-wrong-inc" },
    };
    {
        var t = try reg.resolve(allocator, host, .{ .ab_verdicts = &bad_verdicts }, &req, null);
        defer t.deinit();
        try std.testing.expectEqualStrings("turbonax-hand-hc01", t.get(0).?.impl.variant_id);
    }

    // 3. Exact incumbent named + non-wildcard `apple10*` + `.at_least_as_fast` + evidence -> challenger wins!
    const win_verdict = [_]kg.AbVerdict{.{
        .op_id = "qs.fused.hc01",
        .device_class = "apple10*",
        .incumbent_group = "turbonax",
        .incumbent_variant = "turbonax-hand-hc01",
        .candidate_group = "quickgroup-fusion",
        .candidate_variant = "fusion-lbn",
        .status = .at_least_as_fast,
        .evidence_ref = "qual-ab-hc01-v1",
    }};
    {
        var t = try reg.resolve(allocator, host, .{ .ab_verdicts = &win_verdict }, &req, null);
        defer t.deinit();
        try std.testing.expectEqualStrings("fusion-lbn", t.get(0).?.impl.variant_id);
        try std.testing.expectEqualStrings("qual-ab-hc01-v1", t.get(0).?.ab_evidence_ref.?);
    }
}

test "kernel_groups: contract major/minor diagnostics, unknown wave_size rejection, and QsHostApi v2 register_kernel_op" {
    const kg = qs.kernel_groups;
    const ext = qs.ext;
    const allocator = std.testing.allocator;
    const dummy_fn: *const anyopaque = @ptrFromInt(0x4000);
    const mm: kg.MathModeMask = .{ .precise = true };
    const clean = kgTestDerivedRes(0, 80);

    var reg = kg.KernelRegistry.init(allocator);
    defer reg.deinit();
    try reg.register(.{ .op_id = "op.c", .contract = .{ .major = 2, .minor = 0 }, .backend = .cuda, .variant_id = "v2", .source_group = "g", .is_incumbent = false, .resources = clean, .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn });
    try reg.register(.{ .op_id = "op.w", .backend = .rdna4_hsa, .variant_id = "w32", .source_group = "g", .device_match = .{ .wave_size = 32 }, .is_incumbent = false, .resources = clean, .built_math_mode = .precise, .supported_math_modes = mm, .invoke = dummy_fn });

    const cuda: kg.DeviceTarget = .{ .backend = .cuda, .gpu_family = "sm86", .wave_size = 32 };
    var diag: kg.ResolveDiagnostic = undefined;
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolve(allocator, cuda, .{}, &.{.{ .op_id = "op.c", .contract = .{ .major = 1, .minor = 0 } }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.contract_major_mismatch, diag.kind);

    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolve(allocator, cuda, .{}, &.{.{ .op_id = "op.c", .contract = .{ .major = 2, .minor = 1 } }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.contract_minor_unsatisfied, diag.kind);

    const unknown_wave: kg.DeviceTarget = .{ .backend = .rdna4_hsa, .gpu_family = "gfx942", .wave_size = null };
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolve(allocator, unknown_wave, .{}, &.{.{ .op_id = "op.w" }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.missing_backend_impl, diag.kind);

    // QsHostApi ABI v2 first-class plugin registration.
    const pluginFn = struct {
        fn invoke(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    }.invoke;
    var preg = ext.PluginRegistry.init(allocator);
    defer preg.deinit();
    const host_api = preg.hostApi();
    try std.testing.expectEqual(@as(u32, 2), host_api.abi_version);
    const desc: ext.QsOpDesc = .{ .name = "qs.norm.plugin", .backends_mask = ext.QS_BACKEND_MASK_METAL, .flags = ext.QS_OP_FLAG_DETERMINISTIC, .invoke = &pluginFn };
    const meta: ext.QsKernelMeta = .{ .contract_major = 2, .contract_minor = 3, .math_modes_mask = ext.QS_MATH_MODE_PRECISE, .built_math_mode = 2, .source_group = "turbonax@1.0", .variant_id = "apple10-nax", .vendor = "apple", .gpu_family = "apple10", .wave_size = 32, .resources_derived = 1, .spill_bytes = 0, .occupancy_pct = 80 };
    try std.testing.expectEqual(@as(c_int, 0), host_api.register_kernel_op.?(host_api.registry, &desc, &meta));

    const metal: kg.DeviceTarget = .{ .backend = .metal, .vendor = "apple", .gpu_family = "apple10", .wave_size = 32 };
    var pt = try preg.resolveDispatchTable(allocator, metal, .{}, &.{.{ .op_id = "qs.norm.plugin", .contract = .{ .major = 2, .minor = 1 }, .math_mode = .precise }}, &diag);
    defer pt.deinit();
    try std.testing.expectEqualStrings("turbonax@1.0", pt.get(0).?.impl.source_group);
    try std.testing.expectEqualStrings("apple10-nax", pt.get(0).?.impl.variant_id);
}
