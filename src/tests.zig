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

test "kernel_groups: subsumption specificity, incomparable fallback to priority, and ranking order (specificity > priority)" {
    const kg = qs.kernel_groups;
    const allocator = std.testing.allocator;
    const dummy_fn: *const anyopaque = @ptrFromInt(0x4000);
    const all_mm: kg.MathModeMask = .{ .fast = true, .precise = true };
    const host: kg.DeviceTarget = .{
        .backend = .metal,
        .vendor = "apple",
        .chip = "Apple10-80c",
        .gpu_family = "apple10",
        .wave_size = 32,
        .features = &.{ "f1", "f2", "f3" },
    };
    const req = [_]kg.OpRequirement{.{ .op_id = "op.spec", .math_mode = .precise }};

    // (a) chip="*" loses to {vendor, gpu_family} even with higher priority on chip="*".
    {
        var reg = kg.KernelRegistry.init(allocator);
        defer reg.deinit();
        try reg.register(.{ .op_id = "op.spec", .backend = .metal, .variant_id = "wild-chip", .source_group = "g1", .device_match = .{ .chip = "*" }, .priority = 500, .supported_math_modes = all_mm, .invoke = dummy_fn });
        try reg.register(.{ .op_id = "op.spec", .backend = .metal, .variant_id = "vendor-fam", .source_group = "g2", .device_match = .{ .vendor = "apple", .gpu_family = "apple10*" }, .priority = 100, .supported_math_modes = all_mm, .invoke = dummy_fn });
        var table = try reg.resolve(allocator, host, .{}, &req, null);
        defer table.deinit();
        try std.testing.expectEqualStrings("vendor-fam", table.get(0).?.impl.variant_id);
    }

    // (b) Ranking order: specificity beats priority (device-specific built-in prio=100 beats generic plugin prio=500).
    {
        var reg = kg.KernelRegistry.init(allocator);
        defer reg.deinit();
        try reg.register(.{ .op_id = "op.spec", .backend = .metal, .variant_id = "generic-override", .source_group = "plugin", .device_match = .{}, .priority = kg.PRIORITY_FUSED_OVERRIDE, .supported_math_modes = all_mm, .invoke = dummy_fn });
        try reg.register(.{ .op_id = "op.spec", .backend = .metal, .variant_id = "apple10-tuned", .source_group = "builtin", .device_match = .{ .vendor = "apple", .gpu_family = "apple10" }, .priority = kg.PRIORITY_TUNED, .supported_math_modes = all_mm, .invoke = dummy_fn });
        var table = try reg.resolve(allocator, host, .{}, &req, null);
        defer table.deinit();
        try std.testing.expectEqualStrings("apple10-tuned", table.get(0).?.impl.variant_id);
    }

    // (c) apple10* strictly refines apple1*.
    {
        var reg = kg.KernelRegistry.init(allocator);
        defer reg.deinit();
        try reg.register(.{ .op_id = "op.spec", .backend = .metal, .variant_id = "fam-6", .source_group = "g1", .device_match = .{ .gpu_family = "apple1*" }, .supported_math_modes = all_mm, .invoke = dummy_fn });
        try reg.register(.{ .op_id = "op.spec", .backend = .metal, .variant_id = "fam-7", .source_group = "g2", .device_match = .{ .gpu_family = "apple10*" }, .supported_math_modes = all_mm, .invoke = dummy_fn });
        var table = try reg.resolve(allocator, host, .{}, &req, null);
        defer table.deinit();
        try std.testing.expectEqualStrings("fam-7", table.get(0).?.impl.variant_id);
    }

    // (d) Incomparable matches (`chip="A*"` vs `{vendor=apple, gpu_family="apple10"}`) do NOT
    // break lexicographically: equal priority fails as ambiguous_tie; unequal priority decides cleanly.
    {
        var reg = kg.KernelRegistry.init(allocator);
        defer reg.deinit();
        try reg.register(.{ .op_id = "op.spec", .backend = .metal, .variant_id = "chip-a", .source_group = "g1", .device_match = .{ .chip = "A*" }, .priority = 100, .supported_math_modes = all_mm, .invoke = dummy_fn });
        try reg.register(.{ .op_id = "op.spec", .backend = .metal, .variant_id = "fam-a10", .source_group = "g2", .device_match = .{ .vendor = "apple", .gpu_family = "apple10" }, .priority = 100, .supported_math_modes = all_mm, .invoke = dummy_fn });
        var diag: kg.ResolveDiagnostic = undefined;
        try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolve(allocator, host, .{}, &req, &diag));
        try std.testing.expectEqual(kg.ResolveFailureKind.ambiguous_tie, diag.kind);
    }
    {
        var reg = kg.KernelRegistry.init(allocator);
        defer reg.deinit();
        try reg.register(.{ .op_id = "op.spec", .backend = .metal, .variant_id = "chip-a", .source_group = "g1", .device_match = .{ .chip = "A*" }, .priority = 50, .supported_math_modes = all_mm, .invoke = dummy_fn });
        try reg.register(.{ .op_id = "op.spec", .backend = .metal, .variant_id = "fam-a10", .source_group = "g2", .device_match = .{ .vendor = "apple", .gpu_family = "apple10" }, .priority = 150, .supported_math_modes = all_mm, .invoke = dummy_fn });
        var table = try reg.resolve(allocator, host, .{}, &req, null);
        defer table.deinit();
        try std.testing.expectEqualStrings("fam-a10", table.get(0).?.impl.variant_id);
    }
}

test "kernel_groups: reversed registration order invariance, true runner-up, and minor version tie-break" {
    const kg = qs.kernel_groups;
    const allocator = std.testing.allocator;
    const dummy_fn: *const anyopaque = @ptrFromInt(0x4000);
    const all_mm: kg.MathModeMask = .{ .precise = true };
    const host: kg.DeviceTarget = .{ .backend = .cuda, .vendor = "nvidia", .gpu_family = "sm86", .wave_size = 32 };
    const req = [_]kg.OpRequirement{.{ .op_id = "op.ver", .contract = .{ .major = 1, .minor = 0 }, .math_mode = .precise }};

    const low: kg.ImplDescriptor = .{ .op_id = "op.ver", .contract = .{ .major = 1, .minor = 0 }, .backend = .cuda, .variant_id = "low", .source_group = "g0", .priority = 0, .supported_math_modes = all_mm, .invoke = dummy_fn };
    const mid: kg.ImplDescriptor = .{ .op_id = "op.ver", .contract = .{ .major = 1, .minor = 1 }, .backend = .cuda, .variant_id = "mid", .source_group = "g1", .priority = 100, .supported_math_modes = all_mm, .invoke = dummy_fn };
    const top: kg.ImplDescriptor = .{ .op_id = "op.ver", .contract = .{ .major = 1, .minor = 2 }, .backend = .cuda, .variant_id = "top", .source_group = "g2", .priority = 200, .supported_math_modes = all_mm, .invoke = dummy_fn };

    // Register in `[low, top, mid]` order: runner-up MUST be `mid` (true second), NOT `low` (first loser).
    var reg1 = kg.KernelRegistry.init(allocator);
    defer reg1.deinit();
    try reg1.register(low);
    try reg1.register(top);
    try reg1.register(mid);
    var t1 = try reg1.resolve(allocator, host, .{}, &req, null);
    defer t1.deinit();

    var reg2 = kg.KernelRegistry.init(allocator);
    defer reg2.deinit();
    try reg2.register(mid);
    try reg2.register(top);
    try reg2.register(low);
    var t2 = try reg2.resolve(allocator, host, .{}, &req, null);
    defer t2.deinit();

    try std.testing.expectEqualStrings("top", t1.get(0).?.impl.variant_id);
    try std.testing.expectEqualStrings("mid", t1.get(0).?.overridden_variant.?);
    try std.testing.expectEqualStrings("top", t2.get(0).?.impl.variant_id);
    try std.testing.expectEqualStrings("mid", t2.get(0).?.overridden_variant.?);
}

test "kernel_groups: spill veto, occupancy veto, and all_candidates_vetoed_by_resources" {
    const kg = qs.kernel_groups;
    const allocator = std.testing.allocator;
    const dummy_fn: *const anyopaque = @ptrFromInt(0x4000);
    const all_mm: kg.MathModeMask = .{ .precise = true };
    const host: kg.DeviceTarget = .{ .backend = .metal, .gpu_family = "apple10", .wave_size = 32 };

    {
        var reg = kg.KernelRegistry.init(allocator);
        defer reg.deinit();
        try reg.register(.{ .op_id = "op.r", .backend = .metal, .variant_id = "spills", .source_group = "g", .priority = 500, .resources = .{ .spill_bytes = 16, .occupancy_pct = 80 }, .supported_math_modes = all_mm, .invoke = dummy_fn });
        try reg.register(.{ .op_id = "op.r", .backend = .metal, .variant_id = "clean", .source_group = "g", .priority = 0, .resources = .{ .spill_bytes = 0, .occupancy_pct = 80 }, .supported_math_modes = all_mm, .invoke = dummy_fn });
        const req = [_]kg.OpRequirement{.{ .op_id = "op.r", .resource_gate = .{ .max_spill_bytes = 0, .min_occupancy_pct = 50 } }};
        var t = try reg.resolve(allocator, host, .{}, &req, null);
        defer t.deinit();
        try std.testing.expectEqualStrings("clean", t.get(0).?.impl.variant_id);
    }

    {
        var reg = kg.KernelRegistry.init(allocator);
        defer reg.deinit();
        try reg.register(.{ .op_id = "op.r", .backend = .metal, .variant_id = "low-occ", .source_group = "g", .resources = .{ .spill_bytes = 0, .occupancy_pct = 25 }, .supported_math_modes = all_mm, .invoke = dummy_fn });
        const req = [_]kg.OpRequirement{.{ .op_id = "op.r", .resource_gate = .{ .max_spill_bytes = 0, .min_occupancy_pct = 50 } }};
        var diag: kg.ResolveDiagnostic = undefined;
        try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolve(allocator, host, .{}, &req, &diag));
        try std.testing.expectEqual(kg.ResolveFailureKind.all_candidates_vetoed_by_resources, diag.kind);
        try std.testing.expectEqual(@as(u32, 1), diag.vetoed_count);
    }
}

test "kernel_groups: contract major/minor diagnostics, unknown wave_size rejection, and optional op" {
    const kg = qs.kernel_groups;
    const allocator = std.testing.allocator;
    const dummy_fn: *const anyopaque = @ptrFromInt(0x4000);
    const all_mm: kg.MathModeMask = .{ .precise = true };

    var reg = kg.KernelRegistry.init(allocator);
    defer reg.deinit();
    try reg.register(.{ .op_id = "op.c", .contract = .{ .major = 2, .minor = 0 }, .backend = .cuda, .variant_id = "v2", .source_group = "g", .supported_math_modes = all_mm, .invoke = dummy_fn });
    try reg.register(.{ .op_id = "op.w", .contract = .{ .major = 1, .minor = 0 }, .backend = .rdna4_hsa, .variant_id = "w32", .source_group = "g", .device_match = .{ .wave_size = 32 }, .supported_math_modes = all_mm, .invoke = dummy_fn });

    const cuda: kg.DeviceTarget = .{ .backend = .cuda, .gpu_family = "sm86", .wave_size = 32 };
    var diag: kg.ResolveDiagnostic = undefined;
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolve(allocator, cuda, .{}, &.{.{ .op_id = "op.c", .contract = .{ .major = 1, .minor = 0 } }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.contract_major_mismatch, diag.kind);

    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolve(allocator, cuda, .{}, &.{.{ .op_id = "op.c", .contract = .{ .major = 2, .minor = 1 } }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.contract_minor_unsatisfied, diag.kind);

    const unknown_wave: kg.DeviceTarget = .{ .backend = .rdna4_hsa, .gpu_family = "gfx942", .wave_size = null };
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolve(allocator, unknown_wave, .{}, &.{.{ .op_id = "op.w" }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.missing_backend_impl, diag.kind);

    var opt_table = try reg.resolve(allocator, unknown_wave, .{}, &.{.{ .op_id = "op.w", .required = false }}, &diag);
    defer opt_table.deinit();
    try std.testing.expect(opt_table.get(0) == null);
}

test "kernel_groups: fused replaces validation (device match, step order, elided_fp32, optional fallback, structured legality)" {
    const kg = qs.kernel_groups;
    const allocator = std.testing.allocator;
    const dummy_fn: *const anyopaque = @ptrFromInt(0x4000);
    const all_mm: kg.MathModeMask = .{ .fast = true, .precise = true };
    const host: kg.DeviceTarget = .{ .backend = .metal, .gpu_family = "apple10", .wave_size = 32 };

    // (a) Empty replaces.steps rejected at register time.
    {
        var reg = kg.KernelRegistry.init(allocator);
        defer reg.deinit();
        try std.testing.expectError(qs.Error.InvalidShape, reg.register(.{
            .op_id = "op.fused",
            .backend = .metal,
            .variant_id = "bad",
            .source_group = "g",
            .replaces = .{ .steps = &.{} },
            .supported_math_modes = all_mm,
            .invoke = dummy_fn,
        }));
    }

    // (b) Step atomic registered ONLY for another device (`apple9`) must fail on `apple10`.
    {
        var reg = kg.KernelRegistry.init(allocator);
        defer reg.deinit();
        try reg.register(.{ .op_id = "qs.norm.rms_norm", .backend = .metal, .variant_id = "a9-only", .source_group = "g", .device_match = .{ .gpu_family = "apple9" }, .supported_math_modes = all_mm, .invoke = dummy_fn });
        try reg.register(.{
            .op_id = "qs.fused.bad_dev",
            .backend = .metal,
            .variant_id = "f-a10",
            .source_group = "g",
            .replaces = .{ .steps = &.{.{ .op_id = "qs.norm.rms_norm", .contract_major = 1 }} },
            .supported_math_modes = all_mm,
            .invoke = dummy_fn,
        });
        var diag: kg.ResolveDiagnostic = undefined;
        try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolve(allocator, host, .{}, &.{.{ .op_id = "qs.fused.bad_dev" }}, &diag));
        try std.testing.expectEqual(kg.ResolveFailureKind.fused_replaces_mismatch, diag.kind);
    }

    // (c) Reversed step order (`[linear, rms_norm]` vs `replaces = [rms_norm, linear]`) fails.
    {
        var reg = kg.KernelRegistry.init(allocator);
        defer reg.deinit();
        try reg.register(.{ .op_id = "qs.norm.rms_norm", .backend = .metal, .variant_id = "n1", .source_group = "g", .supported_math_modes = all_mm, .invoke = dummy_fn });
        try reg.register(.{ .op_id = "qs.matmul.linear", .backend = .metal, .variant_id = "l1", .source_group = "g", .supported_math_modes = all_mm, .invoke = dummy_fn });
        try reg.register(.{
            .op_id = "qs.fused.rms_linear",
            .backend = .metal,
            .variant_id = "f1",
            .source_group = "g",
            .replaces = .{ .steps = &.{
                .{ .op_id = "qs.norm.rms_norm", .contract_major = 1 },
                .{ .op_id = "qs.matmul.linear", .contract_major = 1 },
            } },
            .supported_math_modes = all_mm,
            .invoke = dummy_fn,
        });
        var diag: kg.ResolveDiagnostic = undefined;
        // Reversed order fails loudly when required.
        try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolve(allocator, host, .{}, &.{
            .{ .op_id = "qs.matmul.linear" },
            .{ .op_id = "qs.norm.rms_norm" },
            .{ .op_id = "qs.fused.rms_linear" },
        }, &diag));
        try std.testing.expectEqual(kg.ResolveFailureKind.fused_replaces_mismatch, diag.kind);

        // Correct order succeeds and marks both atomics `replaced_by = 2`.
        var ok_t = try reg.resolve(allocator, host, .{}, &.{
            .{ .op_id = "qs.norm.rms_norm" },
            .{ .op_id = "qs.matmul.linear" },
            .{ .op_id = "qs.fused.rms_linear" },
        }, &diag);
        defer ok_t.deinit();
        try std.testing.expectEqual(@as(?kg.OpHandle, 2), ok_t.get(0).?.replaced_by);
        try std.testing.expectEqual(@as(?kg.OpHandle, 2), ok_t.get(1).?.replaced_by);
    }

    // (d) Optional fused op whose winner fails (`elided_fp32` in `.precise`, or rejected `FusionLegalityFn`)
    // gracefully falls back to unfused atomics instead of aborting `resolve()`.
    {
        const rejectUnaligned = struct {
            fn check(ctx: kg.FusionCheckContext) kg.FusionCheckResult {
                return if (ctx.aligned_to_block) .ok else .{ .rejected = "hook requires block alignment" };
            }
        }.check;
        var reg = kg.KernelRegistry.init(allocator);
        defer reg.deinit();
        try reg.register(.{ .op_id = "qs.matmul.linear", .backend = .metal, .variant_id = "l1", .source_group = "g", .supported_math_modes = all_mm, .invoke = dummy_fn });
        try reg.register(.{
            .op_id = "qs.fused.fast",
            .backend = .metal,
            .variant_id = "f-fast",
            .source_group = "turbonax",
            .replaces = .{ .steps = &.{.{ .op_id = "qs.matmul.linear", .contract_major = 1 }}, .intermediate_rounding = .elided_fp32 },
            .fusion_legality_fn = &rejectUnaligned,
            .supported_math_modes = all_mm,
            .invoke = dummy_fn,
        });
        var diag: kg.ResolveDiagnostic = undefined;
        // Required fused fails with `fusion_declaration_mismatch` when unaligned.
        try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolve(allocator, host, .{}, &.{
            .{ .op_id = "qs.matmul.linear", .math_mode = .fast },
            .{ .op_id = "qs.fused.fast", .math_mode = .fast, .aligned_to_block = false, .required = true },
        }, &diag));
        try std.testing.expectEqual(kg.ResolveFailureKind.fusion_declaration_mismatch, diag.kind);

        // Optional fused (`required = false`) falls back cleanly in `.precise` mode; atomic stays active!
        var fb_table = try reg.resolve(allocator, host, .{}, &.{
            .{ .op_id = "qs.matmul.linear", .math_mode = .precise },
            .{ .op_id = "qs.fused.fast", .math_mode = .precise, .aligned_to_block = true, .required = false },
        }, &diag);
        defer fb_table.deinit();
        try std.testing.expect(fb_table.get(0) != null);
        try std.testing.expectEqual(@as(?kg.OpHandle, null), fb_table.get(0).?.replaced_by);
        try std.testing.expect(fb_table.get(1) == null);
    }
}

test "kernel_groups: math_mode mismatch fails preflight loudly (no silent fallback) & built_math_mode check" {
    const kg = qs.kernel_groups;
    const allocator = std.testing.allocator;
    const dummy_fn: *const anyopaque = @ptrFromInt(0x4000);
    const host: kg.DeviceTarget = .{ .backend = .metal, .vendor = "apple", .gpu_family = "apple10", .wave_size = 32 };

    // Winning device-specific candidate built for `.fast` MUST fail preflight for required `.precise`,
    // NEVER silently falling back to a lower generic `.precise` candidate.
    var reg = kg.KernelRegistry.init(allocator);
    defer reg.deinit();
    try reg.register(.{
        .op_id = "op.mm",
        .backend = .metal,
        .variant_id = "generic-precise",
        .source_group = "g",
        .device_match = .{},
        .built_math_mode = .precise,
        .supported_math_modes = .{ .precise = true },
        .invoke = dummy_fn,
    });
    try reg.register(.{
        .op_id = "op.mm",
        .backend = .metal,
        .variant_id = "apple10-fast-prebuilt",
        .source_group = "g",
        .device_match = .{ .vendor = "apple", .gpu_family = "apple10" },
        .built_math_mode = .fast,
        .supported_math_modes = .{ .fast = true, .precise = true },
        .invoke = dummy_fn,
    });

    var diag: kg.ResolveDiagnostic = undefined;
    try std.testing.expectError(qs.Error.PipelineCompileFailed, reg.resolve(allocator, host, .{}, &.{.{ .op_id = "op.mm", .math_mode = .precise }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.math_mode_mismatch, diag.kind);
    try std.testing.expectEqualStrings("apple10-fast-prebuilt", diag.first_variant);

    // Same registry succeeds when `.fast` is requested; freeing the table unseals `reg`.
    {
        var fast_t = try reg.resolve(allocator, host, .{}, &.{.{ .op_id = "op.mm", .math_mode = .fast }}, &diag);
        defer fast_t.deinit();
        try std.testing.expectEqualStrings("apple10-fast-prebuilt", fast_t.get(0).?.impl.variant_id);
    }

    // Undeclared invoke-only math modes fail closed; empty bundle fails preflight; stack strings are deep-copied.
    var stack_op: [12]u8 = undefined;
    @memcpy(stack_op[0..9], "op.undecl");
    try reg.register(.{ .op_id = stack_op[0..9], .backend = .metal, .variant_id = "v0", .source_group = "g", .invoke = dummy_fn });
    @memset(&stack_op, 'X');
    try reg.register(.{ .op_id = "op.empty", .backend = .metal, .variant_id = "v1", .source_group = "g", .bundle = .{ .fn_name_z = "k", .msl_source = "", .math_mode = .precise } });
    try std.testing.expectError(qs.Error.PipelineCompileFailed, reg.resolve(allocator, host, .{}, &.{.{ .op_id = "op.undecl", .math_mode = .precise }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.math_mode_mismatch, diag.kind);
    try std.testing.expectError(qs.Error.PipelineCompileFailed, reg.resolve(allocator, host, .{}, &.{.{ .op_id = "op.empty", .math_mode = .precise }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.preflight_failed, diag.kind);
}

test "kernel_groups: replace-only-after-A/B recorded verdicts in device recipes (#223)" {
    const kg = qs.kernel_groups;
    const allocator = std.testing.allocator;
    const dummy_fn: *const anyopaque = @ptrFromInt(0x4000);
    const all_mm: kg.MathModeMask = .{ .fast = true, .precise = true };
    const host: kg.DeviceTarget = .{ .backend = .metal, .vendor = "apple", .chip = "Apple10-80c", .gpu_family = "apple10", .wave_size = 32 };
    const req = [_]kg.OpRequirement{.{ .op_id = "qs.fused.hc01", .math_mode = .precise }};

    var reg = kg.KernelRegistry.init(allocator);
    defer reg.deinit();
    try reg.register(.{
        .op_id = "qs.fused.hc01",
        .backend = .metal,
        .variant_id = "turbonax-hand-hc01",
        .source_group = "turbonax",
        .device_match = .{ .vendor = "apple", .gpu_family = "apple10" },
        .priority = kg.PRIORITY_TUNED,
        .is_incumbent = true,
        .supported_math_modes = all_mm,
        .invoke = dummy_fn,
    });
    try reg.register(.{
        .op_id = "qs.fused.hc01",
        .backend = .metal,
        .variant_id = "fusion-load-before-norm",
        .source_group = "quickgroup-fusion",
        .device_match = .{ .vendor = "apple", .gpu_family = "apple10" },
        .priority = kg.PRIORITY_FUSED_OVERRIDE,
        .is_incumbent = false,
        .supported_math_modes = all_mm,
        .invoke = dummy_fn,
    });

    // 1. No verdict -> incumbent keeps winning despite challenger's higher priority.
    {
        var t = try reg.resolve(allocator, host, .{}, &req, null);
        defer t.deinit();
        try std.testing.expectEqualStrings("turbonax-hand-hc01", t.get(0).?.impl.variant_id);
    }

    // 2. `.slower`, empty `evidence_ref`, or wrong `device_class` -> incumbent STILL wins.
    const bad_verdicts = [_]kg.AbVerdict{
        .{ .op_id = "qs.fused.hc01", .device_class = "apple10*", .candidate_group = "quickgroup-fusion", .candidate_variant = "fusion-load-before-norm", .status = .slower, .evidence_ref = "run-1" },
        .{ .op_id = "qs.fused.hc01", .device_class = "apple10*", .candidate_group = "quickgroup-fusion", .candidate_variant = "fusion-load-before-norm", .status = .at_least_as_fast, .evidence_ref = "" },
        .{ .op_id = "qs.fused.hc01", .device_class = "sm86*", .candidate_group = "quickgroup-fusion", .candidate_variant = "fusion-load-before-norm", .status = .at_least_as_fast, .evidence_ref = "run-cuda" },
    };
    {
        var t = try reg.resolve(allocator, host, .{ .ab_verdicts = &bad_verdicts }, &req, null);
        defer t.deinit();
        try std.testing.expectEqualStrings("turbonax-hand-hc01", t.get(0).?.impl.variant_id);
    }

    // 3. Recorded `.at_least_as_fast` verdict with evidence on matching device class -> challenger wins!
    const win_verdict = [_]kg.AbVerdict{.{
        .op_id = "qs.fused.hc01",
        .device_class = "apple10*",
        .candidate_group = "quickgroup-fusion",
        .candidate_variant = "fusion-load-before-norm",
        .status = .at_least_as_fast,
        .evidence_ref = "qual-ab-2026-12-16-hc01",
    }};
    {
        var t = try reg.resolve(allocator, host, .{ .ab_verdicts = &win_verdict }, &req, null);
        defer t.deinit();
        try std.testing.expectEqualStrings("fusion-load-before-norm", t.get(0).?.impl.variant_id);
        try std.testing.expectEqualStrings("qual-ab-2026-12-16-hc01", t.get(0).?.ab_evidence_ref.?);

        var log_buf: std.Io.Writer.Allocating = .init(allocator);
        defer log_buf.deinit();
        try t.formatStartupLog(&log_buf.writer);
        try std.testing.expect(std.mem.indexOf(u8, log_buf.written(), "[ab-verified: qual-ab-2026-12-16-hc01]") != null);
    }
}

test "kernel_groups: PluginRegistry unity (first-class QsKernelMeta, replaced freed userdata purge, unload purge, unseal & double-deinit)" {
    const kg = qs.kernel_groups;
    const ext = qs.ext;
    const allocator = std.testing.allocator;
    const dummy_fn: *const anyopaque = @ptrFromInt(0x4000);
    const metal_host: kg.DeviceTarget = .{ .backend = .metal, .vendor = "apple", .gpu_family = "apple10", .wave_size = 32 };
    const cuda_host: kg.DeviceTarget = .{ .backend = .cuda, .vendor = "nvidia", .gpu_family = "sm86", .wave_size = 32 };

    // (a) Replaced plugin entry is purged across ALL backends (no stale freed userdata on CUDA).
    {
        const State = struct { freed: bool = false };
        var a_state: State = .{};
        var b_state: State = .{};
        const fns = struct {
            fn invokeA(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
                return 1;
            }
            fn deinitA(ud: ?*anyopaque) callconv(.c) void {
                const s: *State = @ptrCast(@alignCast(ud.?));
                s.freed = true;
            }
            fn invokeB(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
                return 2;
            }
        };

        var preg = ext.PluginRegistry.init(allocator);
        defer preg.deinit();
        try preg.registerOp(.{
            .name = "op.replace",
            .backends_mask = ext.QS_BACKEND_MASK_METAL | ext.QS_BACKEND_MASK_CUDA,
            .flags = ext.QS_OP_FLAG_DETERMINISTIC,
            .userdata = &a_state,
            .invoke = &fns.invokeA,
            .deinit = &fns.deinitA,
        });
        try preg.registerOp(.{
            .name = "op.replace",
            .backends_mask = ext.QS_BACKEND_MASK_METAL,
            .flags = ext.QS_OP_FLAG_DETERMINISTIC | ext.QS_OP_FLAG_ALLOW_OVERRIDE,
            .userdata = &b_state,
            .invoke = &fns.invokeB,
        });
        try std.testing.expect(a_state.freed);

        // CUDA MUST NOT select A's freed userdata!
        var diag: kg.ResolveDiagnostic = undefined;
        try std.testing.expectError(qs.Error.UnsupportedOperation, preg.resolveDispatchTable(allocator, cuda_host, .{}, &.{.{ .op_id = "op.replace" }}, &diag));
        try std.testing.expectEqual(kg.ResolveFailureKind.missing_backend_impl, diag.kind);

        // Metal selects B's live userdata.
        var t = try preg.resolveDispatchTable(allocator, metal_host, .{}, &.{.{ .op_id = "op.replace" }}, &diag);
        defer t.deinit();
        try std.testing.expectEqual(@as(?*anyopaque, @ptrCast(&b_state)), t.get(0).?.impl.userdata);
    }

    // (b) First-class QsHostApi.register_kernel_op, lifecycle seal/unseal, idempotent double-deinit, and unload purge.
    {
        const pluginFn = struct {
            fn invoke(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
                return 0;
            }
        }.invoke;

        var preg = ext.PluginRegistry.init(allocator);
        defer preg.deinit();
        try preg.registerKernel(.{
            .op_id = "qs.norm.rms_norm",
            .backend = .metal,
            .variant_id = "builtin-norm",
            .source_group = "quickgroup-norms",
            .supported_math_modes = .{ .precise = true },
            .invoke = dummy_fn,
        });

        const host_api = preg.hostApi();
        const steps = [_]ext.QsFusedStepDesc{.{ .op_id = "qs.norm.rms_norm", .contract_major = 1 }};
        const desc: ext.QsOpDesc = .{
            .name = "qs.fused.plugin_norm",
            .backends_mask = ext.QS_BACKEND_MASK_METAL,
            .flags = ext.QS_OP_FLAG_DETERMINISTIC,
            .invoke = &pluginFn,
        };
        const meta: ext.QsKernelMeta = .{
            .contract_major = 2,
            .contract_minor = 3,
            .priority = kg.PRIORITY_TUNED,
            .math_modes_mask = ext.QS_MATH_MODE_PRECISE,
            .source_group = "turbonax@1.0",
            .variant_id = "apple10-nax",
            .vendor = "apple",
            .gpu_family = "apple10",
            .wave_size = 32,
            .replaces_steps = &steps,
            .num_replaces_steps = steps.len,
        };
        try std.testing.expectEqual(@as(c_int, 0), host_api.register_kernel_op.?(host_api.registry, &desc, &meta));

        const reqs = [_]kg.OpRequirement{
            .{ .op_id = "qs.norm.rms_norm", .contract = .{ .major = 1, .minor = 0 }, .math_mode = .precise },
            .{ .op_id = "qs.fused.plugin_norm", .contract = .{ .major = 2, .minor = 1 }, .math_mode = .precise },
        };
        var t1 = try preg.resolveDispatchTable(allocator, metal_host, .{}, &reqs, null);
        var t2 = try preg.resolveDispatchTable(allocator, metal_host, .{}, &reqs, null);

        try std.testing.expectEqualStrings("turbonax@1.0", t1.get(1).?.impl.source_group);
        try std.testing.expectEqualStrings("apple10-nax", t1.get(1).?.impl.variant_id);
        try std.testing.expectEqual(@as(u16, 3), t1.get(1).?.impl.contract.minor);
        try std.testing.expectEqual(@as(?kg.OpHandle, 1), t1.get(0).?.replaced_by);

        // Sealed & unload refused while tables are live (both tryUnloadAll and unloadAll).
        try std.testing.expectError(qs.Error.UnsupportedOperation, preg.tryUnloadAll());
        preg.unloadAll();
        try std.testing.expect(preg.hasOp("qs.fused.plugin_norm"));

        // Free first table -> still sealed because t2 is live.
        t1.deinit();
        try std.testing.expect(preg.kernels.isSealed());
        try std.testing.expectError(qs.Error.UnsupportedOperation, preg.tryUnloadAll());

        // Free second table (and double-deinit idempotence check!) -> unseals cleanly.
        t2.deinit();
        t2.deinit();
        try std.testing.expect(!preg.kernels.isSealed());
        try std.testing.expect(!preg.kernels.hasLiveTables());

        // Unload succeeds AND purges plugin entries from KernelRegistry (no dangling invoke!).
        try preg.tryUnloadAll();
        var diag: kg.ResolveDiagnostic = undefined;
        try std.testing.expectError(qs.Error.UnsupportedOperation, preg.resolveDispatchTable(allocator, metal_host, .{}, &.{.{ .op_id = "qs.fused.plugin_norm", .contract = .{ .major = 2 } }}, &diag));
        try std.testing.expectEqual(kg.ResolveFailureKind.missing_backend_impl, diag.kind);

        // Built-in kernel remains intact after plugin unload and registry accepts new registrations.
        var t3 = try preg.resolveDispatchTable(allocator, metal_host, .{}, &.{.{ .op_id = "qs.norm.rms_norm" }}, &diag);
        defer t3.deinit();
        try std.testing.expectEqualStrings("quickgroup-norms", t3.get(0).?.impl.source_group);
    }
}

test "kernel_groups: ambiguous tie rejection, recipe pin tie-break, and missing backend bundle artifact preflight" {
    const kg = qs.kernel_groups;
    const allocator = std.testing.allocator;
    const dummy_fn: *const anyopaque = @ptrFromInt(0x4000);
    const all_mm: kg.MathModeMask = .{ .precise = true };
    const cuda: kg.DeviceTarget = .{ .backend = .cuda, .vendor = "nvidia", .gpu_family = "sm86", .wave_size = 32 };

    var reg = kg.KernelRegistry.init(allocator);
    defer reg.deinit();
    try reg.register(.{ .op_id = "op.tie", .backend = .cuda, .variant_id = "a", .source_group = "ga", .supported_math_modes = all_mm, .invoke = dummy_fn });
    try reg.register(.{ .op_id = "op.tie", .backend = .cuda, .variant_id = "b", .source_group = "gb", .supported_math_modes = all_mm, .invoke = dummy_fn });
    try reg.register(.{ .op_id = "op.missing_art", .backend = .cuda, .variant_id = "bad", .source_group = "g", .bundle = .{ .fn_name_z = "k", .msl_source = "kernel void k(){}", .math_mode = .precise } });

    var diag: kg.ResolveDiagnostic = undefined;
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolve(allocator, cuda, .{}, &.{.{ .op_id = "op.tie" }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.ambiguous_tie, diag.kind);

    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolve(allocator, cuda, .{}, &.{.{ .op_id = "op.missing_art" }}, &diag));
    try std.testing.expectEqual(kg.ResolveFailureKind.preflight_failed, diag.kind);

    var pinned = try reg.resolve(allocator, cuda, .{ .overrides = &.{.{ .op_id = "op.tie", .pinned_group = "gb" }} }, &.{.{ .op_id = "op.tie" }}, &diag);
    defer pinned.deinit();
    try std.testing.expectEqualStrings("gb", pinned.get(0).?.impl.source_group);
    try std.testing.expect(pinned.get(0).?.recipe_pinned);
}
