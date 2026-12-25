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
    const dummy_buf: usize = 0x1000;
    const t = try qs.Tensor.initContiguous(@ptrFromInt(dummy_buf), 256, null, &.{ 4, 8, 2048 }, .bfloat16);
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
    try std.testing.expectEqual(@as(usize, 256), r.byteOffset());

    const s = try t.sliceDim0(2, 2);
    try std.testing.expectEqual(@as(i32, 2), s.shape[0]);
    try std.testing.expectEqual(@as(usize, 256 + 2 * 8 * 2048 * 2), s.byteOffset());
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

test "buffer: computePageBoundsWithPage 4 KiB / 16 KiB / 64 KiB page boundary math" {
    const b1 = qs.buffer.computePageBoundsWithPage(0x10004000, 32768, 16384).?;
    try std.testing.expectEqual(@as(usize, 0x10004000), b1.base);
    try std.testing.expectEqual(@as(usize, 0), b1.off);
    try std.testing.expectEqual(@as(usize, 32768), b1.len);

    // Unaligned pointer crossing 16 KiB page boundary
    const b2 = qs.buffer.computePageBoundsWithPage(0x10003f00, 512, 16384).?;
    try std.testing.expectEqual(@as(usize, 0x10000000), b2.base);
    try std.testing.expectEqual(@as(usize, 0x3f00), b2.off);
    try std.testing.expectEqual(@as(usize, 32768), b2.len);

    // 4 KiB and 64 KiB page sizes
    const b4 = qs.buffer.computePageBoundsWithPage(0x10001f00, 512, 4096).?;
    try std.testing.expectEqual(@as(usize, 0x10001000), b4.base);
    try std.testing.expectEqual(@as(usize, 0xf00), b4.off);
    try std.testing.expectEqual(@as(usize, 8192), b4.len);

    const b64 = qs.buffer.computePageBoundsWithPage(0x1000ff00, 512, 65536).?;
    try std.testing.expectEqual(@as(usize, 0x10000000), b64.base);
    try std.testing.expectEqual(@as(usize, 0xff00), b64.off);
    try std.testing.expectEqual(@as(usize, 131072), b64.len);
}

test "types: alignUpChecked rounds up, rejects invalid alignments and overflow" {
    const max = std.math.maxInt(usize);
    try std.testing.expectEqual(@as(?usize, 0), qs.types.alignUpChecked(0, 256));
    try std.testing.expectEqual(@as(?usize, 256), qs.types.alignUpChecked(1, 256));
    try std.testing.expectEqual(@as(?usize, 256), qs.types.alignUpChecked(256, 256));
    try std.testing.expectEqual(@as(?usize, 512), qs.types.alignUpChecked(257, 256));
    try std.testing.expectEqual(@as(?usize, 42), qs.types.alignUpChecked(42, 1));
    try std.testing.expectEqual(@as(?usize, qs.types.APPLE_PAGE_SIZE), qs.types.alignUpChecked(qs.types.APPLE_PAGE_SIZE, qs.types.APPLE_PAGE_SIZE));
    // Largest value that still fits after adding alignment - 1.
    try std.testing.expectEqual(@as(?usize, max - 255), qs.types.alignUpChecked(max - 255, 256));
    // One past the boundary and maxInt overflow both return null.
    try std.testing.expectEqual(@as(?usize, null), qs.types.alignUpChecked(max - 254, 256));
    try std.testing.expectEqual(@as(?usize, null), qs.types.alignUpChecked(max, 256));
    try std.testing.expectEqual(@as(?usize, null), qs.types.alignUpChecked(std.math.maxInt(usize), 256));
    try std.testing.expectEqual(@as(?usize, null), qs.types.alignUpChecked(std.math.maxInt(usize) - 16382, qs.types.APPLE_PAGE_SIZE));
    // Zero and non-power-of-two alignments are refused.
    try std.testing.expectEqual(@as(?usize, null), qs.types.alignUpChecked(1, 0));
    try std.testing.expectEqual(@as(?usize, null), qs.types.alignUpChecked(1, 3));
    try std.testing.expectEqual(@as(?usize, null), qs.types.alignUpChecked(1, 12));
}

test "types: ceilDiv and alignUp match boundary and non-wrapping semantics" {
    const max32 = std.math.maxInt(u32);
    const ceil_cases = [_]struct { a: u32, b: u32, expected: u32 }{
        .{ .a = 0, .b = 1, .expected = 0 },
        .{ .a = 0, .b = 0, .expected = 0 },
        .{ .a = 1, .b = 1, .expected = 1 },
        .{ .a = 7, .b = 8, .expected = 1 },
        .{ .a = 8, .b = 8, .expected = 1 },
        .{ .a = 9, .b = 8, .expected = 2 },
        .{ .a = 0xFFFF_FFF8, .b = 8, .expected = 0x1FFF_FFFF },
        .{ .a = 0xFFFF_FFF9, .b = 8, .expected = 0x2000_0000 },
        .{ .a = max32, .b = 1, .expected = max32 },
        .{ .a = max32, .b = 2, .expected = 0x8000_0000 },
        .{ .a = max32, .b = max32, .expected = 1 },
    };
    for (ceil_cases) |c| {
        try std.testing.expectEqual(c.expected, qs.types.ceilDiv(c.a, c.b));
    }

    try std.testing.expectEqual(@as(usize, 0), qs.types.alignUp(0, 256));
    try std.testing.expectEqual(@as(usize, 256), qs.types.alignUp(1, 256));
    try std.testing.expectEqual(@as(usize, 256), qs.types.alignUp(256, 256));
    try std.testing.expectEqual(@as(usize, 512), qs.types.alignUp(257, 256));
    try std.testing.expectEqual(@as(usize, 42), qs.types.alignUp(42, 1));
    try std.testing.expectEqual(qs.types.APPLE_PAGE_SIZE, qs.types.alignUp(qs.types.APPLE_PAGE_SIZE, qs.types.APPLE_PAGE_SIZE));
}

test "types: Arena.init and allocBytes refuse align-up overflow without panicking" {
    const Mock = struct {
        var alloc_calls: usize = 0;
        var last_len: usize = 0;

        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            alloc_calls += 1;
            last_len = len;
            return .{ .raw = @ptrFromInt(0x2000), .host_ptr = null, .len = len, .domain = domain };
        }
    };
    var vt = qs.backend.hip.vtable;
    vt.bufferAlloc = Mock.bufAlloc;
    var prof: qs.quickdevice.DeviceProfile = .{};
    defer prof.deinit(std.testing.allocator);
    try prof.setField(std.testing.allocator, .page_size, 16384, .host);
    try prof.setField(std.testing.allocator, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(std.testing.allocator, .recommended_working_set_bytes, 128 * 1024 * 1024, .host);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot(), .facts = facts };

    const max = std.math.maxInt(usize);
    const fb_hc = qs.lifecycle.hold.fallbackContext();
    try std.testing.expectError(qs.Error.InvalidShape, qs.Arena.initWithHoldContext(dev, max, fb_hc));
    try std.testing.expectError(qs.Error.InvalidShape, qs.Arena.initWithHoldContext(dev, max - 16382, fb_hc));
    try std.testing.expectEqual(@as(usize, 0), Mock.alloc_calls);

    // Largest capacity that does not overflow is aligned and passed through.
    var ok = try qs.Arena.initWithHoldContext(dev, max - 16383, fb_hc);
    defer ok.deinit();
    try std.testing.expectEqual(max - 16383, Mock.last_len);

    // allocBytes fails closed when aligning the bump offset would overflow.
    var edge: qs.Arena = .{
        .buf = .{
            .vt = &vt,
            .raw = @ptrFromInt(0x2000),
            .ptr = null,
            .len = max - 16,
            .domain = .unified_shared,
        },
        .offset = max - 16,
    };
    try std.testing.expectError(qs.Error.ArenaOutOfMemory, edge.allocBytes(16));
    try std.testing.expectEqual(max - 16, edge.offset);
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

    const stub_vt = qs.backend.stubVTable(.metal);
    const dummy_pso: qs.Pipeline = .{
        .vt = &stub_vt,
        .raw = @ptrFromInt(0x1234),
        .max_tg_threads = 1024,
        .simd_width = 32,
        .static_tg_memory_bytes = null,
        .math_mode = .fast,
    };
    var b = g.beginCmd();
    const buf_t = try qs.Tensor.initContiguous(@ptrFromInt(0x2000), 512, null, &.{16}, .float32);
    try b.bindTensor(0, buf_t);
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
    try std.testing.expectEqual(@as(u8, 4), @backingInt(qs.MatrixAccel.amd_rdna4_wmma));

    // Keep the headless suite driver-free. Real device creation is covered by cuda_driver_test.
    try std.testing.expectEqual(qs.BackendKind.cuda, qs.backend.cuda.vtable.kind);
    if (comptime @import("builtin").os.tag != .linux) {
        try std.testing.expectError(qs.Error.UnsupportedOperation, qs.Device.initBackend(.cuda));
    }
    try std.testing.expectError(qs.Error.UnsupportedOperation, qs.Device.initBackend(.hip));
    try std.testing.expectError(qs.Error.UnsupportedOperation, qs.Device.initBackend(.rdna4_hsa));

    // Verify NVRTC and HIPRTC strict precise-mode flags disable FMA contraction, denormal flush,
    // and enforce QS_REQUIRE_PRECISE (preventing silent QS_FAST_MATH in precise compiles).
    const cuda_precise = try qs.backend.cuda.nvrtcCompileFlags(.precise);
    try std.testing.expectEqual(@as(usize, 5), cuda_precise.len);
    try std.testing.expectEqualStrings("--fmad=false", std.mem.span(cuda_precise[0]));
    try std.testing.expectEqualStrings("--prec-div=true", std.mem.span(cuda_precise[1]));
    try std.testing.expectEqualStrings("--prec-sqrt=true", std.mem.span(cuda_precise[2]));
    try std.testing.expectEqualStrings("--ftz=false", std.mem.span(cuda_precise[3]));
    try std.testing.expectEqualStrings("-DQS_REQUIRE_PRECISE=1", std.mem.span(cuda_precise[4]));

    const cuda_fast = try qs.backend.cuda.nvrtcCompileFlags(.fast);
    try std.testing.expectEqual(@as(usize, 2), cuda_fast.len);
    try std.testing.expectEqualStrings("-DQS_FAST_MATH=1", std.mem.span(cuda_fast[1]));

    // `.mlx_safe` (= 3) and `.mlx_stock` (= 4) — never reusing deleted `relaxed` = 2 — are
    // Metal-only and fail closed on non-Metal backends and prebuilt binaries.
    try std.testing.expectEqual(@as(?qs.types.MathMode, null), qs.types.MathMode.fromInt(2));
    try std.testing.expectEqual(@as(c_int, 3), @backingInt(qs.types.MathMode.mlx_safe));
    try std.testing.expectEqual(@as(c_int, 4), @backingInt(qs.types.MathMode.mlx_stock));
    for ([_]qs.types.MathMode{ .mlx_safe, .mlx_stock }) |metal_only| {
        try std.testing.expectError(qs.Error.UnsupportedOperation, qs.backend.cuda.nvrtcCompileFlags(metal_only));
        try std.testing.expectError(qs.Error.UnsupportedOperation, qs.backend.cuda.vtable.kernelCompile(@ptrFromInt(0x1000), .cuda_c, "x", "k", metal_only));
        try std.testing.expectError(qs.Error.UnsupportedOperation, qs.backend.cuda.vtable.kernelCompile(@ptrFromInt(0x1000), .ptx, "x", "k", metal_only));
        try std.testing.expectError(qs.Error.PipelineCompileFailed, qs.backend.metal.vtable.kernelCompile(@ptrFromInt(0x1000), .metallib, "MTLB", "k", metal_only));
        const cuda_b: qs.KernelBundle = .{ .fn_name_z = "k", .cuda_source = "extern \"C\" __global__ void k() {}", .math_mode = metal_only };
        try std.testing.expectError(qs.Error.UnsupportedOperation, cuda_b.preflight(.cuda));
        const hip_b: qs.KernelBundle = .{ .fn_name_z = "k", .hip_source = "extern \"C\" __global__ void k() {}", .math_mode = metal_only };
        try std.testing.expectError(qs.Error.UnsupportedOperation, hip_b.preflight(.hip));
        const rdna4_b: qs.KernelBundle = .{ .fn_name_z = "k", .hsaco_binary = "ELF", .math_mode = metal_only };
        try std.testing.expectError(qs.Error.UnsupportedOperation, rdna4_b.preflight(.rdna4_hsa));
        const prebuilt_b: qs.KernelBundle = .{ .fn_name_z = "k", .metallib_binary = "MTLB", .math_mode = metal_only };
        try std.testing.expectError(qs.Error.PipelineCompileFailed, prebuilt_b.preflight(.metal));
    }

    // PipelineCache keys stay distinct across `.fast`, `.precise`, `.mlx_safe`, and `.mlx_stock`.
    const k_fast = qs.PipelineCache.hashKey(.metal, .msl, "src", "fn", .fast);
    const k_prec = qs.PipelineCache.hashKey(.metal, .msl, "src", "fn", .precise);
    const k_safe = qs.PipelineCache.hashKey(.metal, .msl, "src", "fn", .mlx_safe);
    const k_stock = qs.PipelineCache.hashKey(.metal, .msl, "src", "fn", .mlx_stock);
    try std.testing.expect(k_safe != k_fast and k_safe != k_prec and k_prec != k_fast);
    try std.testing.expect(k_stock != k_fast and k_stock != k_prec and k_stock != k_safe);
    const ks_fast = qs.PipelineCache.hashStaticKey(.metal, .msl, "src", "fn", .fast);
    const ks_prec = qs.PipelineCache.hashStaticKey(.metal, .msl, "src", "fn", .precise);
    const ks_safe = qs.PipelineCache.hashStaticKey(.metal, .msl, "src", "fn", .mlx_safe);
    const ks_stock = qs.PipelineCache.hashStaticKey(.metal, .msl, "src", "fn", .mlx_stock);
    try std.testing.expect(ks_safe != ks_fast and ks_safe != ks_prec and ks_prec != ks_fast);
    try std.testing.expect(ks_stock != ks_fast and ks_stock != ks_prec and ks_stock != ks_safe);

    // `ext.llm` bundles derive their Metal math mode directly from `backends.tsv` via `quickgroup_llm`,
    // and fall back to `.precise` on non-Metal backends where `.mlx_safe` is refused.
    const core_metal = qs.ext.llm.groupLlmCoreBundle(.metal, "qs_llm_combine_bf16");
    try std.testing.expectEqual(qs.types.MathMode.precise, core_metal.math_mode);
    try core_metal.preflight(.metal);
    const trans_metal = qs.ext.llm.groupLlmTranscendentalBundle(.metal, "qs_llm_fused_gate_up_bf16");
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, trans_metal.math_mode);
    try trans_metal.preflight(.metal);
    const trans_cuda = qs.ext.llm.groupLlmTranscendentalBundle(.cuda, "qs_llm_fused_gate_up_bf16");
    try std.testing.expectEqual(qs.types.MathMode.precise, trans_cuda.math_mode);
    try trans_cuda.preflight(.cuda);

    // HIP runtime source compilation is unsupported and refused at preflight (AOT HSACO only).
    try std.testing.expectError(qs.Error.UnsupportedOperation, qs.backend.hip.preflightCompile(.hip_c));
    try std.testing.expectError(qs.Error.UnsupportedOperation, qs.backend.hip.vtable.kernelCompile(@ptrFromInt(0x1), .hip_c, "", "k", .precise));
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

test "ext.plugin_registry: register, freeze, invoke, re-entrant compose, arity/backend/determinism guards, shutdown+deinit" {
    const ext = qs.ext;
    const reg = try ext.Registry.create(std.testing.allocator);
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
        fn invoke(ctx: *ext.QsOpContext, ud: ?*anyopaque) callconv(.c) c_int {
            const target: *ext.Registry = @ptrCast(@alignCast(ud orelse return -1));
            var sub_in: [1]ext.QsTensorView = .{.{}};
            var sub_out: [1]ext.QsTensorView = .{.{}};
            var sub_ctx = ctx.*;
            sub_ctx.inputs = &sub_in;
            sub_ctx.num_inputs = 1;
            sub_ctx.outputs = &sub_out;
            sub_ctx.num_outputs = 1;
            target.invokeOp("acme.add_one", &sub_ctx) catch return -1;
            return 0;
        }
    };

    try reg.registerOp(.{
        .name = ext.QsOpDesc.encodeName("acme.add_one"),
        .backends_mask = ext.QS_BACKEND_MASK_METAL | ext.QS_BACKEND_MASK_CUDA,
        .min_inputs = 1,
        .max_inputs = 2,
        .num_outputs = 1,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC | ext.QS_OP_FLAG_REPLAYABLE,
        .userdata = @ptrCast(&st),
        .invoke = &addOp.invoke,
        .deinit = &addOp.deinit,
    });
    try std.testing.expect(try reg.hasOp("acme.add_one"));
    try std.testing.expectEqual(@as(usize, 1), try reg.opCount());

    // Duplicate registration is refused while building.
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.registerOp(.{
        .name = ext.QsOpDesc.encodeName("acme.add_one"),
        .invoke = &addOp.invoke,
    }));

    // The reserved override bit (1 << 3) is refused while building.
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.registerOp(.{
        .name = ext.QsOpDesc.encodeName("acme.add_one"),
        .flags = ext.QS_OP_FLAG_DETERMINISTIC | (@as(u32, 1) << 3),
        .invoke = &addOp.invoke,
    }));

    // A second op written before freeze can re-entrantly invoke the first while frozen.
    try reg.registerOp(.{
        .name = ext.QsOpDesc.encodeName("acme.composite"),
        .backends_mask = ext.QS_BACKEND_MASK_ALL,
        .min_inputs = 0,
        .max_inputs = 4,
        .num_outputs = 1,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .userdata = @ptrCast(reg),
        .invoke = &compositeOp.invoke,
    });
    const noopOp = struct {
        fn run(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    };
    try reg.registerOp(.{
        .name = ext.QsOpDesc.encodeName("acme.tensor_noop"),
        .min_inputs = 1,
        .max_inputs = 1,
        .num_outputs = 1,
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .invoke = &noopOp.run,
    });
    try std.testing.expectEqual(@as(usize, 3), try reg.opCount());

    // While building, code readers return NotFrozen.
    const delta: u32 = 4;
    var in_tvs: [1]ext.QsTensorView = .{.{}};
    var out_tvs: [1]ext.QsTensorView = .{.{}};
    var ctx: ext.QsOpContext = .{
        .backend_kind = @backingInt(ext.BackendKind.metal),
        .inputs = &in_tvs,
        .num_inputs = 1,
        .outputs = &out_tvs,
        .num_outputs = 1,
        .params_ptr = @ptrCast(&delta),
        .params_len = @sizeOf(u32),
    };
    try std.testing.expectError(qs.Error.NotFrozen, reg.invokeOp("acme.add_one", &ctx));

    // Freeze commits the registry to code readers.
    try reg.freeze();

    // After freeze, registration is refused.
    try std.testing.expectError(qs.Error.Frozen, reg.registerOp(.{
        .name = ext.QsOpDesc.encodeName("acme.late"),
        .invoke = &addOp.invoke,
    }));

    // Invoke with matching arity + backend + params.
    try reg.invokeOp("acme.add_one", &ctx);
    try std.testing.expectEqual(@as(usize, 5), st.calls);

    // Arity mismatch and unsupported backend are rejected before calling invoke.
    var bad_arity = ctx;
    bad_arity.num_inputs = 0;
    try std.testing.expectError(qs.Error.InvalidShape, reg.invokeOp("acme.add_one", &bad_arity));
    var bad_be = ctx;
    bad_be.backend_kind = @backingInt(ext.BackendKind.rdna4_hsa);
    try std.testing.expectError(qs.Error.BackendUnavailable, reg.invokeOp("acme.add_one", &bad_be));

    // Re-entrant composite op invoking another registered op must not deadlock.
    var comp_ctx: ext.QsOpContext = .{
        .backend_kind = @backingInt(ext.BackendKind.metal),
        .num_inputs = 0,
        .outputs = &out_tvs,
        .num_outputs = 1,
    };
    try reg.invokeOp("acme.composite", &comp_ctx);
    try std.testing.expectEqual(@as(usize, 6), st.calls);

    // List op names: the buffer copy returns total bytes required, writes the count, and leaves
    // the caller's buffer self-contained (no pointers into registry-owned storage).
    const expected_bytes: usize = "acme.add_one".len + 1 + "acme.composite".len + 1 + "acme.tensor_noop".len + 1;
    var list_buf: [5]u8 = @splat(0xAA);
    var listed: usize = 99;
    const required = try reg.listOpNames(&list_buf, &listed);
    try std.testing.expectEqual(@as(usize, 0), listed);
    try std.testing.expectEqualSlices(u8, &.{ 0xAA, 0xAA, 0xAA, 0xAA, 0xAA }, &list_buf);
    try std.testing.expect(required >= expected_bytes);
    var full_buf: [64]u8 = undefined;
    var full_count: usize = 0;
    const total = try reg.listOpNames(&full_buf, &full_count);
    try std.testing.expectEqual(required, total);
    try std.testing.expectEqual(@as(usize, 3), full_count);
    // The copied buffer holds three NUL-terminated names naming the registered ops.
    var seen: [3]bool = .{ false, false, false };
    var names_it = std.mem.tokenizeScalar(u8, full_buf[0..total], 0);
    var name_total: usize = 0;
    while (names_it.next()) |op_name| {
        name_total += 1;
        if (std.mem.eql(u8, op_name, "acme.add_one")) seen[0] = true;
        if (std.mem.eql(u8, op_name, "acme.composite")) seen[1] = true;
        if (std.mem.eql(u8, op_name, "acme.tensor_noop")) seen[2] = true;
    }
    try std.testing.expectEqual(@as(usize, 3), name_total);
    try std.testing.expectEqual([_]bool{ true, true, true }, seen);

    // Zero-length buffer queries the total count without writing names.
    var probe_count: usize = 0;
    const probe_total = try reg.listOpNames(&.{}, &probe_count);
    try std.testing.expectEqual(@as(usize, 3), probe_count);
    try std.testing.expectEqual(required, probe_total);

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

    // Unregistered op is rejected while frozen.
    const out_t = try (try sample_t.withPatch(3)).advanceBytes(128);
    var outs = [_]qs.Tensor{out_t};
    try std.testing.expectError(qs.Error.FunctionNotFound, reg.invokeTensors("acme.missing", null, null, null, null, &.{sample_t}, &outs, null));

    // A registered op invoked via invokeTensors preserves the caller's output patch fields.
    try reg.invokeTensors("acme.tensor_noop", null, null, null, null, &.{sample_t}, &outs, null);
    try std.testing.expectEqual(@as(?u16, 3), outs[0].patchId());
    try std.testing.expectEqual(@as(usize, 128), outs[0].patchRelOffset());

    // Shutdown runs each distinct (deinit fn, userdata) once.
    try reg.shutdown();
    try std.testing.expectEqual(@as(usize, 1), st.deinit_calls);
}

test "VL-E1 R14 (#249): QsOpDesc.flags defaults to 0 and requires explicit opt-in for DETERMINISTIC and REPLAYABLE" {
    const ext = qs.ext;
    const default_desc: ext.QsOpDesc = .{};
    try std.testing.expectEqual(@as(u32, 0), default_desc.flags);
    try std.testing.expectEqual(@as(u32, 0), default_desc.flags & ext.QS_OP_FLAG_DETERMINISTIC);
    try std.testing.expectEqual(@as(u32, 0), default_desc.flags & ext.QS_OP_FLAG_REPLAYABLE);

    const reg = try ext.Registry.create(std.testing.allocator);
    defer {
        _ = reg.shutdown() catch {};
        reg.deinit();
    }
    reg.require_deterministic = true;

    const Dummy = struct {
        fn invoke(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    };

    // Omitting `.flags` must NOT default to DETERMINISTIC and must be refused by the determinism gate.
    try std.testing.expectError(
        qs.Error.UnsupportedOperation,
        reg.registerOp(.{ .name = ext.QsOpDesc.encodeName("r14.atomic_reduce_unflagged"), .invoke = &Dummy.invoke }),
    );
    try std.testing.expect(std.mem.indexOf(u8, ext.lastRegistryError(), "missing deterministic flag") != null);
    try std.testing.expect(!try reg.hasOp("r14.atomic_reduce_unflagged"));

    // Explicit opt-in to DETERMINISTIC passes the determinism gate without implicitly granting REPLAYABLE.
    try reg.registerOp(.{
        .name = ext.QsOpDesc.encodeName("r14.explicit_deterministic"),
        .flags = ext.QS_OP_FLAG_DETERMINISTIC,
        .invoke = &Dummy.invoke,
    });
    try reg.freeze();
    try std.testing.expect(try reg.hasOp("r14.explicit_deterministic"));
    const stored = reg.ops.get("r14.explicit_deterministic").?;
    try std.testing.expectEqual(ext.QS_OP_FLAG_DETERMINISTIC, stored.flags);
    try std.testing.expectEqual(@as(u32, 0), stored.flags & ext.QS_OP_FLAG_REPLAYABLE);
}

test "ext.Registry: op arity caps (31 inputs, 16 outputs) enforced at registerOp and invokeOp (#785)" {
    const ext = qs.ext;
    try std.testing.expectEqual(@as(u32, 31), ext.MAX_OP_INPUTS);
    try std.testing.expectEqual(@as(u32, 16), ext.MAX_OP_OUTPUTS);
    try std.testing.expectEqual(ext.MAX_OP_INPUTS, (ext.QsOpDesc{}).max_inputs);

    const reg = try ext.Registry.create(std.testing.allocator);
    defer {
        _ = reg.shutdown() catch {};
        reg.deinit();
    }

    const noopOp = struct {
        fn run(_: *ext.QsOpContext, _: ?*anyopaque) callconv(.c) c_int {
            return 0;
        }
    };

    // 1. Over-cap max_inputs (32 > MAX_OP_INPUTS) and num_outputs (17 > MAX_OP_OUTPUTS) are refused at registerOp.
    try std.testing.expectError(qs.Error.InvalidShape, reg.registerOp(.{
        .name = ext.QsOpDesc.encodeName("acme.too_many_inputs"),
        .min_inputs = 0,
        .max_inputs = ext.MAX_OP_INPUTS + 1,
        .num_outputs = 1,
        .invoke = &noopOp.run,
    }));
    try std.testing.expect(std.mem.indexOf(u8, ext.lastRegistryError(), "MAX_OP_INPUTS") != null);
    try std.testing.expect(!try reg.hasOp("acme.too_many_inputs"));

    try std.testing.expectError(qs.Error.InvalidShape, reg.registerOp(.{
        .name = ext.QsOpDesc.encodeName("acme.too_many_outputs"),
        .min_inputs = 0,
        .max_inputs = 1,
        .num_outputs = ext.MAX_OP_OUTPUTS + 1,
        .invoke = &noopOp.run,
    }));
    try std.testing.expect(std.mem.indexOf(u8, ext.lastRegistryError(), "MAX_OP_OUTPUTS") != null);
    try std.testing.expect(!try reg.hasOp("acme.too_many_outputs"));

    // 2. Exact boundary caps (31 inputs, 16 outputs) and variadic outputs (num_outputs = 0) succeed.
    try reg.registerOp(.{
        .name = ext.QsOpDesc.encodeName("acme.at_cap"),
        .min_inputs = ext.MAX_OP_INPUTS,
        .max_inputs = ext.MAX_OP_INPUTS,
        .num_outputs = ext.MAX_OP_OUTPUTS,
        .invoke = &noopOp.run,
    });
    try reg.registerOp(.{
        .name = ext.QsOpDesc.encodeName("acme.var_out"),
        .min_inputs = 0,
        .max_inputs = ext.MAX_OP_INPUTS,
        .num_outputs = 0,
        .invoke = &noopOp.run,
    });
    try reg.freeze();

    // 3. Exact boundary (31 inputs, 16 outputs) succeeds on BOTH invokeOp and invokeTensors.
    var in_views: [ext.MAX_OP_INPUTS + 1]ext.QsTensorView = @splat(.{});
    var out_views: [ext.MAX_OP_OUTPUTS + 1]ext.QsTensorView = @splat(.{});
    var cap_ctx: ext.QsOpContext = .{
        .backend_kind = @backingInt(ext.BackendKind.metal),
        .inputs = &in_views,
        .num_inputs = ext.MAX_OP_INPUTS,
        .outputs = &out_views,
        .num_outputs = ext.MAX_OP_OUTPUTS,
    };
    try reg.invokeOp("acme.at_cap", &cap_ctx);

    const sample_t = try qs.Tensor.initContiguous(@ptrFromInt(0x4000), 64, null, &.{ 2, 8 }, .bfloat16);
    const in_ts: [ext.MAX_OP_INPUTS]qs.Tensor = @splat(sample_t);
    var out_ts: [ext.MAX_OP_OUTPUTS]qs.Tensor = @splat(sample_t);
    try reg.invokeTensors("acme.at_cap", null, null, null, null, &in_ts, &out_ts, null);

    // 4. Variadic-output op (num_outputs = 0): 16 outputs succeeds on both paths; 17 outputs is
    //    refused on BOTH invokeOp and invokeTensors so the two paths never disagree.
    var var_ok_ctx: ext.QsOpContext = .{
        .backend_kind = @backingInt(ext.BackendKind.metal),
        .outputs = &out_views,
        .num_outputs = ext.MAX_OP_OUTPUTS,
    };
    try reg.invokeOp("acme.var_out", &var_ok_ctx);

    var var_over_ctx: ext.QsOpContext = .{
        .backend_kind = @backingInt(ext.BackendKind.metal),
        .outputs = &out_views,
        .num_outputs = ext.MAX_OP_OUTPUTS + 1,
    };
    try std.testing.expectError(qs.Error.InvalidShape, reg.invokeOp("acme.var_out", &var_over_ctx));
    try std.testing.expect(std.mem.indexOf(u8, ext.lastRegistryError(), "MAX_OP_OUTPUTS") != null);

    var out_ts_over: [ext.MAX_OP_OUTPUTS + 1]qs.Tensor = @splat(sample_t);
    try std.testing.expectError(qs.Error.InvalidShape, reg.invokeTensors("acme.var_out", null, null, null, null, &.{}, &out_ts_over, null));

    try reg.shutdown();
}

test "mlx_compat: exact mlx-c enum values and optional struct ABI layout" {
    try std.testing.expectEqual(@as(c_int, 11), @backingInt(qs.mlx.mlx_dtype.float64));
    try std.testing.expectEqual(@as(c_int, 12), @backingInt(qs.mlx.mlx_dtype.bfloat16));
    try std.testing.expectEqual(@as(c_int, 13), @backingInt(qs.mlx.mlx_dtype.complex64));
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
    defer sf.deinit();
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
    defer sf.deinit();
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
    const metal_c = reg.exportZigVTable(&qs.backend.metal.vtable, "0.1.0");
    const cuda_c = reg.exportZigVTable(&qs.backend.cuda.vtable, "0.1.0");
    const rdna4_c = reg.exportZigVTable(&qs.backend.rdna4_hsa.vtable, "0.1.0");
    const hip_c = reg.exportZigVTable(&qs.backend.hip.vtable, "0.1.0");

    try std.testing.expectEqual(@as(u32, @sizeOf(reg.QsBackendVTable)), metal_c.struct_size);
    try std.testing.expectEqual(@as(u8, @backingInt(qs.BackendKind.metal)), metal_c.kind);
    try std.testing.expectEqual(@as(u8, @backingInt(qs.BackendKind.cuda)), cuda_c.kind);
    try std.testing.expectEqual(@as(u8, @backingInt(qs.BackendKind.rdna4_hsa)), rdna4_c.kind);
    try std.testing.expectEqual(@as(u8, @backingInt(qs.BackendKind.hip)), hip_c.kind);
    try std.testing.expectEqualStrings("quickrdna4", std.mem.sliceTo(&rdna4_c.name, 0));

    // Backend filename discovery accepts quickrdna4 and rejects generic quickrdna.
    try std.testing.expect(reg.isBackendLibFilename("libquickrdna4.dylib", ".dylib"));
    try std.testing.expect(reg.isBackendLibFilename("libquickrdna4.so", ".so"));
    try std.testing.expect(reg.isBackendLibFilename("quickrdna4.dylib", ".dylib"));
    try std.testing.expect(reg.isBackendLibFilename("quickrdna4.so", ".so"));
    try std.testing.expect(reg.isBackendLibFilename("libquickmetal.dylib", ".dylib"));
    try std.testing.expect(!reg.isBackendLibFilename("libquickrdna.dylib", ".dylib"));
    try std.testing.expect(!reg.isBackendLibFilename("libquickrdna.so", ".so"));
    try std.testing.expect(!reg.isBackendLibFilename("libquickstream.dylib", ".dylib"));

    // PG-V1 / F14: in-process Zig VTable override API is deleted.
    comptime {
        if (@hasDecl(qs, "registerBackendVTable")) @compileError("registerBackendVTable must remain deleted (PG-V1 / F14)");
        if (@hasDecl(reg, "registerVTable")) @compileError("BackendRegistry.registerVTable must remain deleted (PG-V1 / F14)");
    }
    try std.testing.expectEqual(qs.BackendKind.rdna4_hsa, (try qs.backend.getVTable(.rdna4_hsa)).kind);
}

test "VL-E1 R11: C ABI trampoline rejects unknown math mode and memory domain" {
    const reg = qs.BackendRegistry;
    const Mock = struct {
        var last_math_mode: qs.MathMode = .fast;
        var last_domain: qs.MemoryDomain = .unified_shared;
        fn deviceInitDefault(_: qs.backend.BackendConfig, _: *qs.DeviceInfo) qs.Error!*anyopaque {
            return @ptrFromInt(0x100);
        }
        fn deviceRelease(_: *anyopaque) void {}
        fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x200);
        }
        fn streamRelease(_: *anyopaque) void {}
        fn bufferAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            last_domain = domain;
            return .{ .raw = @ptrFromInt(0x300), .host_ptr = null, .len = len, .domain = domain };
        }
        fn bufferWrapHostNoCopy(_: *anyopaque, _: *anyopaque, _: usize) qs.Error!*anyopaque {
            return @ptrFromInt(0x310);
        }
        fn bufferRetain(buf: *anyopaque) ?*anyopaque {
            return buf;
        }
        fn bufferRelease(_: *anyopaque) void {}
        fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) qs.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) qs.Error!void {}
        fn kernelCompile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, mm: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            last_math_mode = mm;
            return .{ .raw = @ptrFromInt(0x400), .max_threads_per_block = 1024, .warp_size = 32, .static_tg_memory_bytes = null };
        }
        fn kernelRelease(_: *anyopaque) void {}
        fn eventCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x500);
        }
        fn eventRelease(_: *anyopaque) void {}
        fn eventValue(_: *anyopaque) u64 {
            return 0;
        }
        fn eventSignalCpu(_: *anyopaque, _: u64) void {}
        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            return @ptrFromInt(0x600);
        }
        fn cmdWaitEvent(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {}
        fn cmdSignalEvent(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {}
        fn cmdBeginCompute(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x610);
        }
        fn encSetKernel(_: *anyopaque, _: *anyopaque) void {}
        fn encSetBuffer(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
        fn encSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
        fn encSetSharedMem(_: *anyopaque, _: usize, _: u32) void {}
        fn encBarrier(_: *anyopaque) void {}
        fn encLaunchBlocks(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn encLaunchThreads(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn encEnd(_: *anyopaque) void {}
        fn cmdAddCompletedHandler(_: *anyopaque, _: qs.backend.CmdCompletedFn, _: ?*anyopaque) qs.Error!void {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdCommitAsync(_: *anyopaque) qs.Error!void {}
        fn cmdWait(_: *anyopaque, _: u64) qs.Error!qs.backend.Timing {
            return .{};
        }
        fn cmdCommitAndWait(_: *anyopaque, _: u64) qs.Error!qs.backend.Timing {
            return .{};
        }
        fn cmdRelease(_: *anyopaque) void {}
        fn lastError() []const u8 {
            return "";
        }
        const vtable: qs.backend.VTable = .{
            .kind = .cuda,
            .deviceInitDefault = deviceInitDefault,
            .deviceRelease = deviceRelease,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = streamCreate,
            .streamRelease = streamRelease,
            .residencyAdd = null,
            .residencyRemove = null,
            .residencyCommit = null,
            .bufferAlloc = bufferAlloc,
            .bufferWrapHostNoCopy = bufferWrapHostNoCopy,
            .bufferRetain = bufferRetain,
            .bufferRelease = bufferRelease,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .kernelCompile = kernelCompile,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = kernelRelease,
            .eventCreate = eventCreate,
            .eventRelease = eventRelease,
            .eventValue = eventValue,
            .eventSignalCpu = eventSignalCpu,
            .cmdBegin = cmdBegin,
            .cmdWaitEvent = cmdWaitEvent,
            .cmdSignalEvent = cmdSignalEvent,
            .cmdBeginCompute = cmdBeginCompute,
            .cmdBeginComputeConcurrent = null,
            .encSetKernel = encSetKernel,
            .encSetBuffer = encSetBuffer,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = encSetBytes,
            .encSetSharedMem = encSetSharedMem,
            .encBarrier = encBarrier,
            .encLaunchBlocks = encLaunchBlocks,
            .encLaunchThreads = encLaunchThreads,
            .encEnd = encEnd,
            .cmdAddCompletedHandler = cmdAddCompletedHandler,
            .cmdCommitAsync = cmdCommitAsync,
            .cmdWait = cmdWait,
            .cmdCommitAndWait = cmdCommitAndWait,
            .cmdRelease = cmdRelease,
            .lastError = lastError,
        };
    };
    const mock_c = reg.exportZigVTable(&Mock.vtable, "0.1.0");
    const dev: *anyopaque = @ptrFromInt(0x100);
    var ck: reg.QsBackendCompiledKernel = .{};
    // Unknown math mode value (99) must be rejected, not silently decoded as `.fast`.
    try std.testing.expectEqual(@as(c_int, -1), mock_c.kernel_compile.?(dev, @backingInt(qs.KernelLanguage.cuda_c), "x".ptr, 1, "fn", 99, &ck));
    // Known math mode decodes normally.
    try std.testing.expectEqual(@as(c_int, 0), mock_c.kernel_compile.?(dev, @backingInt(qs.KernelLanguage.cuda_c), "x".ptr, 1, "fn", @backingInt(qs.MathMode.precise), &ck));
    try std.testing.expectEqual(qs.MathMode.precise, Mock.last_math_mode);
    // Unknown memory domain value (77) must be rejected, not silently decoded as `.unified_shared`.
    var rb: reg.QsBackendRawBuffer = .{};
    try std.testing.expectEqual(@as(c_int, -1), mock_c.buffer_alloc.?(dev, 64, 77, &rb));
    try std.testing.expectEqual(@as(c_int, 0), mock_c.buffer_alloc.?(dev, 64, @backingInt(qs.MemoryDomain.device_local), &rb));
    try std.testing.expectEqual(qs.MemoryDomain.device_local, Mock.last_domain);
}

test "VL-E1 R13: dynamic backend deviceInit preserves unknown warp_size 0" {
    const reg = qs.BackendRegistry;
    const Mock = struct {
        fn deviceInitDefault(_: qs.backend.BackendConfig, out_info: *qs.DeviceInfo) qs.Error!*anyopaque {
            // A backend that leaves warp size unset (e.g. a HIP plugin on a wave64 GPU).
            // Do not assign `warp_size`: the default must be unknown (0), never 32.
            out_info.* = .{
                .backend = .hip,
            };
            return @ptrFromInt(0x700);
        }
        fn deviceRelease(_: *anyopaque) void {}
        fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn streamRelease(_: *anyopaque) void {}
        fn bufferAlloc(_: *anyopaque, _: usize, _: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            return qs.Error.UnsupportedOperation;
        }
        fn bufferWrapHostNoCopy(_: *anyopaque, _: *anyopaque, _: usize) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn bufferRetain(_: *anyopaque) ?*anyopaque {
            return null;
        }
        fn bufferRelease(_: *anyopaque) void {}
        fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) qs.Error!void {
            return qs.Error.UnsupportedOperation;
        }
        fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) qs.Error!void {
            return qs.Error.UnsupportedOperation;
        }
        fn kernelCompile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            return qs.Error.UnsupportedOperation;
        }
        fn kernelRelease(_: *anyopaque) void {}
        fn eventCreate(_: *anyopaque) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn eventRelease(_: *anyopaque) void {}
        fn eventValue(_: *anyopaque) u64 {
            return 0;
        }
        fn eventSignalCpu(_: *anyopaque, _: u64) void {}
        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdWaitEvent(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdSignalEvent(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdBeginCompute(_: *anyopaque) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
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
            return qs.Error.UnsupportedOperation;
        }
        fn cmdAddCompletedHandler(_: *anyopaque, _: qs.backend.CmdCompletedFn, _: ?*anyopaque) qs.Error!void {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdWait(_: *anyopaque, _: u64) qs.Error!qs.backend.Timing {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdCommitAndWait(_: *anyopaque, _: u64) qs.Error!qs.backend.Timing {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdRelease(_: *anyopaque) void {}
        fn lastError() []const u8 {
            return "";
        }
        const vtable: qs.backend.VTable = .{
            .kind = .hip,
            .deviceInitDefault = deviceInitDefault,
            .deviceRelease = deviceRelease,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = streamCreate,
            .streamRelease = streamRelease,
            .residencyAdd = null,
            .residencyRemove = null,
            .residencyCommit = null,
            .bufferAlloc = bufferAlloc,
            .bufferWrapHostNoCopy = bufferWrapHostNoCopy,
            .bufferRetain = bufferRetain,
            .bufferRelease = bufferRelease,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .kernelCompile = kernelCompile,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = kernelRelease,
            .eventCreate = eventCreate,
            .eventRelease = eventRelease,
            .eventValue = eventValue,
            .eventSignalCpu = eventSignalCpu,
            .cmdBegin = cmdBegin,
            .cmdWaitEvent = cmdWaitEvent,
            .cmdSignalEvent = cmdSignalEvent,
            .cmdBeginCompute = cmdBeginCompute,
            .cmdBeginComputeConcurrent = null,
            .encSetKernel = encSetKernel,
            .encSetBuffer = encSetBuffer,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = encSetBytes,
            .encSetSharedMem = encSetSharedMem,
            .encBarrier = encBarrier,
            .encLaunchBlocks = encLaunchBlocks,
            .encLaunchThreads = encLaunchThreads,
            .encEnd = encEnd,
            .cmdAddCompletedHandler = cmdAddCompletedHandler,
            .cmdCommitAsync = cmdCommitAsync,
            .cmdWait = cmdWait,
            .cmdCommitAndWait = cmdCommitAndWait,
            .cmdRelease = cmdRelease,
            .lastError = lastError,
        };
    };
    const make_c = reg.exportZigVTable(&Mock.vtable, "0.1.0");
    reg.registerCBridgeForTest(.hip, &make_c);
    defer reg.registerCBridgeForTest(.hip, null);
    var info: qs.DeviceInfo = .{};
    const raw = try (try qs.backend.getVTable(.hip)).deviceInitDefault(.{}, &info);
    try std.testing.expectEqual(@as(usize, 0x700), @intFromPtr(raw));
    try std.testing.expectEqual(@as(u32, 0), info.warp_size);

    // A C plugin that leaves both device-info warp_size and compiled-kernel warp_size
    // untouched must yield unknown (0), never the former 32 default.
    const UnsetC = struct {
        fn deviceInit(_: ?*const reg.QsBackendConfig, out_c_opt: ?*reg.QsBackendDeviceInfo, out_dev_opt: ?*?*anyopaque) callconv(.c) c_int {
            const out_c = out_c_opt orelse return -1;
            const out_dev = out_dev_opt orelse return -1;
            out_c.backend = @backingInt(qs.BackendKind.hip);
            out_dev.* = @ptrFromInt(0x700);
            return 0;
        }
        fn kernelCompile(_: ?*anyopaque, _: u8, _: ?[*]const u8, _: usize, _: ?[*:0]const u8, _: i32, out_k_opt: ?*reg.QsBackendCompiledKernel) callconv(.c) c_int {
            const out_k = out_k_opt orelse return -1;
            out_k.raw = @ptrFromInt(0x710);
            out_k.max_threads_per_block = 1024;
            return 0;
        }
    };
    var c_mock = make_c;
    c_mock.device_init_default = UnsetC.deviceInit;
    c_mock.kernel_compile = UnsetC.kernelCompile;
    reg.registerCBridgeForTest(.hip, &c_mock);
    var c_info: qs.DeviceInfo = .{};
    const c_raw = try (try qs.backend.getVTable(.hip)).deviceInitDefault(.{}, &c_info);
    try std.testing.expectEqual(@as(usize, 0x700), @intFromPtr(c_raw));
    try std.testing.expectEqual(@as(u32, 0), c_info.warp_size);
    const ck = try (try qs.backend.getVTable(.hip)).kernelCompile(c_raw, .msl, "x", "fn", .fast);
    try std.testing.expectEqual(@as(usize, 0x710), @intFromPtr(ck.raw));
    try std.testing.expectEqual(@as(u32, 0), ck.warp_size);
    try std.testing.expectEqual(@as(?u32, null), ck.static_tg_memory_bytes);
    try std.testing.expectEqual(@as(?u32, null), ck.written_slots);
}

test "backend ABI v4 (#1082): written_slots and has_written_slots roundtrip through both kernel_compile and kernel_compile_fc adapters" {
    const reg = qs.BackendRegistry;
    const hal = qs.backend;
    defer reg.registerCBridgeForTest(.hip, null);

    const Harness = struct {
        var next_ws: ?u32 = null;
        var released: usize = 0;

        fn compile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!hal.CompiledKernel {
            return .{
                .raw = @ptrFromInt(0x810),
                .max_threads_per_block = 512,
                .warp_size = 32,
                .static_tg_memory_bytes = null,
                .written_slots = next_ws,
            };
        }
        fn compileFc(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode, _: *const hal.FnConstants) qs.Error!hal.CompiledKernel {
            return .{
                .raw = @ptrFromInt(0x820),
                .max_threads_per_block = 512,
                .warp_size = 32,
                .static_tg_memory_bytes = null,
                .written_slots = next_ws,
            };
        }
        fn kernelRelease(_: *anyopaque) void {
            released += 1;
        }
        fn badFlagCompile(_: ?*anyopaque, _: u8, _: ?[*]const u8, _: usize, _: ?[*:0]const u8, _: i32, out_k_opt: ?*reg.QsBackendCompiledKernel) callconv(.c) c_int {
            const out_k = out_k_opt orelse return -1;
            out_k.* = .{ .raw = @ptrFromInt(0x830), .max_threads_per_block = 256, .warp_size = 32, .written_slots = 0b1, .has_written_slots = 2 };
            return 0;
        }
        fn badFlagCompileFc(_: ?*anyopaque, _: u8, _: ?[*]const u8, _: usize, _: ?[*:0]const u8, _: i32, _: ?[*]const reg.QsBackendFnConstant, _: u32, out_k_opt: ?*reg.QsBackendCompiledKernel) callconv(.c) c_int {
            const out_k = out_k_opt orelse return -1;
            out_k.* = .{ .raw = @ptrFromInt(0x840), .max_threads_per_block = 256, .warp_size = 32, .written_slots = 0b1, .has_written_slots = 9 };
            return 0;
        }

        const base_vt: hal.VTable = blk: {
            var v = hal.stubVTable(.hip);
            v.kernelCompile = compile;
            v.kernelCompileFc = compileFc;
            v.kernelRelease = kernelRelease;
            break :blk v;
        };
    };

    const exported = reg.exportZigVTable(&Harness.base_vt, "4.0.0");
    reg.registerCBridgeForTest(.hip, &exported);
    const dyn_vt = try hal.getVTable(.hip);
    var fc: hal.FnConstants = .{};
    try fc.putBool(0, true);

    // 1. null -> has_written_slots=0 -> null across both compile and compileFc.
    Harness.next_ws = null;
    {
        const ck1 = try dyn_vt.kernelCompile(@ptrFromInt(0x1), .msl, "s", "k", .fast);
        try std.testing.expectEqual(@as(?u32, null), ck1.written_slots);
        const ck2 = try dyn_vt.kernelCompileFc.?(@ptrFromInt(0x1), .msl, "s", "k", .fast, &fc);
        try std.testing.expectEqual(@as(?u32, null), ck2.written_slots);
    }

    // 2. 0 -> has_written_slots=1, written_slots=0 (distinct from null!) across both adapters.
    Harness.next_ws = 0;
    {
        const ck1 = try dyn_vt.kernelCompile(@ptrFromInt(0x1), .msl, "s", "k", .fast);
        try std.testing.expectEqual(@as(?u32, 0), ck1.written_slots);
        const ck2 = try dyn_vt.kernelCompileFc.?(@ptrFromInt(0x1), .msl, "s", "k", .fast, &fc);
        try std.testing.expectEqual(@as(?u32, 0), ck2.written_slots);
    }

    // 3. Non-zero bitmask (0b1010) roundtrips intact across both adapters.
    Harness.next_ws = 0b1010;
    {
        const ck1 = try dyn_vt.kernelCompile(@ptrFromInt(0x1), .msl, "s", "k", .fast);
        try std.testing.expectEqual(@as(?u32, 0b1010), ck1.written_slots);
        const ck2 = try dyn_vt.kernelCompileFc.?(@ptrFromInt(0x1), .msl, "s", "k", .fast, &fc);
        try std.testing.expectEqual(@as(?u32, 0b1010), ck2.written_slots);
    }

    // 4. Invalid has_written_slots (> 1) fails closed with PluginAbiMismatch and releases kernel handle.
    Harness.released = 0;
    var bad_c = exported;
    bad_c.kernel_compile = Harness.badFlagCompile;
    bad_c.kernel_compile_fc = Harness.badFlagCompileFc;
    reg.registerCBridgeForTest(.hip, &bad_c);
    try std.testing.expectError(qs.Error.PluginAbiMismatch, dyn_vt.kernelCompile(@ptrFromInt(0x1), .msl, "s", "k", .fast));
    try std.testing.expectEqual(@as(usize, 1), Harness.released);
    try std.testing.expectError(qs.Error.PluginAbiMismatch, dyn_vt.kernelCompileFc.?(@ptrFromInt(0x1), .msl, "s", "k", .fast, &fc));
    try std.testing.expectEqual(@as(usize, 2), Harness.released);
}

test "VL-E1 R12: backend discovery records failed plugin loads and refuses silent fallback" {
    const reg = qs.BackendRegistry;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const bogus = "not a shared library";
    const lib_name = if (@import("builtin").os.tag == .macos) "libquickmetal.dylib" else "libquickmetal.so";
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = lib_name, .data = bogus });
    const dir_path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer std.testing.allocator.free(dir_path);

    reg.clearDiscoveryFailuresForTest();
    defer reg.clearDiscoveryFailuresForTest();
    const loaded = reg.scanBackendDirForTest(dir_path);
    try std.testing.expectEqual(@as(usize, 0), loaded);
    try std.testing.expectEqual(@as(usize, 1), reg.discoveryFailureCount());
    try std.testing.expect(reg.lastDiscoveryError().len > 0);
    try std.testing.expect(std.mem.indexOf(u8, reg.lastDiscoveryError(), "libquickmetal") != null);
    try std.testing.expect(reg.hasLoadFailure(.metal));
    try std.testing.expectEqual(@as(?qs.Error, qs.Error.PluginLoadFailed), reg.loadFailureError(.metal));
    // A failed Metal plugin load must fail loudly on both `getVTable` and `getVTableChecked` (never silent fallback).
    try std.testing.expectError(error.PluginLoadFailed, reg.resolveVTable(.metal));
    try std.testing.expectError(error.PluginLoadFailed, qs.backend.getVTable(.metal));
    try std.testing.expectError(error.PluginLoadFailed, qs.backend.getVTableChecked(.metal));
    if (@import("builtin").os.tag == .macos) {
        try std.testing.expectError(error.PluginLoadFailed, qs.backend.defaultVTable());
        try std.testing.expectError(error.PluginLoadFailed, qs.Event.fromExternal(0x1234));
    }
    reg.clearDiscoveryFailuresForTest();
    try std.testing.expect(!reg.hasLoadFailure(.metal));

    // cBackendLoad infers the backend kind from the library basename so a failed explicit
    // load also blocks silent built-in fallback for that kind.
    const hip_lib = if (@import("builtin").os.tag == .macos) "libquickhip.dylib" else "libquickhip.so";
    const hip_path_raw = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}/{s}", .{ &tmp.sub_path, hip_lib });
    defer std.testing.allocator.free(hip_path_raw);
    const hip_path = try std.testing.allocator.allocSentinel(u8, hip_path_raw.len, 0);
    defer std.testing.allocator.free(hip_path);
    @memcpy(hip_path, hip_path_raw);
    try std.testing.expectEqual(@as(c_int, -1), reg.cBackendLoad(hip_path.ptr));
    try std.testing.expect(reg.hasLoadFailure(.hip));
    try std.testing.expectEqual(@as(?qs.Error, qs.Error.PluginLoadFailed), reg.loadFailureError(.hip));
    try std.testing.expectError(error.PluginLoadFailed, reg.resolveVTable(.hip));
    reg.clearDiscoveryFailuresForTest();
    try std.testing.expect(!reg.hasLoadFailure(.hip));
}

test "backend.registry (#427): successful load supersedes earlier per-kind failure record" {
    const reg = qs.BackendRegistry;
    reg.clearDiscoveryFailuresForTest();
    defer {
        reg.registerCBridgeForTest(.metal, null);
        reg.clearDiscoveryFailuresForTest();
    }

    const metal_bad: [:0]const u8 = if (@import("builtin").os.tag == .macos)
        "/nonexistent/path/libquickmetal.dylib"
    else
        "/nonexistent/path/libquickmetal.so";
    const hip_bad: [:0]const u8 = if (@import("builtin").os.tag == .macos)
        "/nonexistent/path/libquickhip.dylib"
    else
        "/nonexistent/path/libquickhip.so";

    // Step 1: fail .metal and .hip explicitly.
    try std.testing.expectEqual(@as(c_int, -1), reg.cBackendLoad(metal_bad.ptr));
    try std.testing.expect(reg.hasLoadFailure(.metal));
    try std.testing.expectError(error.PluginLoadFailed, qs.backend.getVTable(.metal));
    try std.testing.expectError(error.PluginLoadFailed, reg.resolveVTable(.metal));
    try std.testing.expectEqual(@as(c_int, -1), reg.cBackendLoad(hip_bad.ptr));
    try std.testing.expect(reg.hasLoadFailure(.hip));
    try std.testing.expectEqual(@as(usize, 2), reg.discoveryFailureCount());

    // Step 2: load a valid .metal backend -> supersedes only .metal's failure record.
    const c_vt = reg.exportZigVTable(&qs.backend.metal.vtable, "0.1.0");
    reg.registerCBridgeForTest(.metal, &c_vt);

    try std.testing.expect(!reg.hasLoadFailure(.metal));
    try std.testing.expectEqual(@as(?qs.Error, null), reg.loadFailureError(.metal));
    try std.testing.expect(reg.isDynamicallyLoaded(.metal));
    const resolved = try reg.resolveVTable(.metal);
    try std.testing.expectEqual((try reg.lookupRegistered(.metal)).?, resolved);
    try std.testing.expectEqual(resolved, try qs.backend.getVTable(.metal));
    try std.testing.expectEqual(resolved, try qs.backend.getVTableChecked(.metal));
    // Unrelated .hip failure stays recorded.
    try std.testing.expect(reg.hasLoadFailure(.hip));
    try std.testing.expectEqual(@as(usize, 1), reg.discoveryFailureCount());
    try std.testing.expectError(error.PluginLoadFailed, reg.resolveVTable(.hip));
    try std.testing.expect(std.mem.indexOf(u8, reg.lastDiscoveryError(), "libquickhip") != null);

    // Step 3: a subsequent failed load for an already-loaded kind returns -1 without re-poisoning it.
    try std.testing.expectEqual(@as(c_int, -1), reg.cBackendLoad(metal_bad.ptr));
    try std.testing.expect(!reg.hasLoadFailure(.metal));
    try std.testing.expectEqual(resolved, try reg.resolveVTable(.metal));

    // Step 4: solo failure cleared completely -> discoveryFailureCount == 0 and lastDiscoveryError empty.
    reg.registerCBridgeForTest(.metal, null);
    reg.clearDiscoveryFailuresForTest();
    try std.testing.expectEqual(@as(c_int, -1), reg.cBackendLoad(metal_bad.ptr));
    try std.testing.expectEqual(@as(usize, 1), reg.discoveryFailureCount());
    reg.registerCBridgeForTest(.metal, &c_vt);
    try std.testing.expectEqual(@as(usize, 0), reg.discoveryFailureCount());
    try std.testing.expectEqualStrings("", reg.lastDiscoveryError());
}

test "PG-V1 T1/T3/T4 (#531): recording C vtable forwards all 8 new slots, config flags, and optionality parity" {
    const reg = qs.BackendRegistry;
    const hal = qs.backend;

    // T1: Bijection table covers every hal.VTable slot (derived, no hardcoded count) and zero
    // deleted `graph_*` fields remain.
    comptime {
        if (@hasField(hal.VTable, "graphInstantiate") or
            @hasField(hal.VTable, "graphLaunch") or
            @hasField(hal.VTable, "graphRelease"))
        {
            @compileError("graph_* slots must remain deleted from hal.VTable (PG-V1 / F9d)");
        }
        if (@hasField(reg.QsBackendVTable, "graph_instantiate") or
            @hasField(reg.QsBackendVTable, "graph_launch") or
            @hasField(reg.QsBackendVTable, "graph_release"))
        {
            @compileError("graph_* slots must remain deleted from QsBackendVTable (PG-V1 / F9d)");
        }
        const hal_slots = @typeInfo(hal.VTable).@"struct".field_names.len - 1;
        if (reg.SLOT_MAP.len != hal_slots) @compileError("SLOT_MAP must match hal.VTable slot count");
    }

    // Single config-bits validator accepts flags == 0 and rejects every unknown/reserved bit.
    try hal.validateBackendConfig(.{ .flags = 0 });
    try std.testing.expectError(qs.Error.InvalidEnvValue, hal.validateBackendConfig(.{ .flags = 1 << 0 }));
    try std.testing.expectError(qs.Error.InvalidEnvValue, hal.validateBackendConfig(.{ .flags = 1 << 1 }));
    try std.testing.expectError(qs.Error.InvalidEnvValue, hal.validateBackendConfig(.{ .flags = 1 << 31 }));

    // T3 + T4: Recording C vtable observes every new slot and config flag through `makeDynamicVTable`,
    // and round-trips faithfully through `exportZigVTable`.
    const Rec = struct {
        var dev_init_flags: u32 = 0xffff_ffff;
        var dev_init_calls: usize = 0;
        var arch_calls: usize = 0;
        var res_add_calls: usize = 0;
        var res_add_stream: usize = 0;
        var res_add_buf: usize = 0;
        var res_rem_calls: usize = 0;
        var res_rem_stream: usize = 0;
        var res_rem_buf: usize = 0;
        var res_commit_calls: usize = 0;
        var res_commit_stream: usize = 0;
        var conc_calls: usize = 0;
        var set_bufs_calls: usize = 0;
        var set_bufs_start: u32 = 0;
        var set_bufs_count: u32 = 0;
        var set_bufs_rc: c_int = reg.QS_BACKEND_RC_OK;
        var replay_calls: usize = 0;
        var replay_n_cmds: u32 = 0;
        var replay_n_binds: u32 = 0;
        var replay_barrier: u8 = 0;
        var replay_rc: c_int = reg.QS_BACKEND_RC_OK;
        var completed_calls: usize = 0;
        var completed_ctx: ?*anyopaque = null;
        var completed_rc: c_int = 0;

        fn reset() void {
            dev_init_flags = 0xffff_ffff;
            dev_init_calls = 0;
            arch_calls = 0;
            res_add_calls = 0;
            res_add_stream = 0;
            res_add_buf = 0;
            res_rem_calls = 0;
            res_rem_stream = 0;
            res_rem_buf = 0;
            res_commit_calls = 0;
            res_commit_stream = 0;
            conc_calls = 0;
            set_bufs_calls = 0;
            set_bufs_start = 0;
            set_bufs_count = 0;
            set_bufs_rc = reg.QS_BACKEND_RC_OK;
            replay_calls = 0;
            replay_n_cmds = 0;
            replay_n_binds = 0;
            replay_barrier = 0;
            replay_rc = reg.QS_BACKEND_RC_OK;
            completed_calls = 0;
            completed_ctx = null;
            completed_rc = 0;
        }

        fn devInit(cfg_opt: ?*const reg.QsBackendConfig, out_info_opt: ?*reg.QsBackendDeviceInfo, out_dev_opt: ?*?*anyopaque) callconv(.c) c_int {
            dev_init_calls += 1;
            const cfg = cfg_opt orelse return reg.QS_BACKEND_INIT_ERR_CONFIG;
            const out_info = out_info_opt orelse return reg.QS_BACKEND_INIT_ERR_CONFIG;
            const out_dev = out_dev_opt orelse return reg.QS_BACKEND_INIT_ERR_CONFIG;
            dev_init_flags = cfg.flags;
            if (cfg.flags != 0) return reg.QS_BACKEND_INIT_ERR_CONFIG;
            out_info.backend = @backingInt(qs.BackendKind.metal);
            if (cfg.metal_language_version >= ((4 << 16) | 1)) {
                out_info.os_at_least_macos_27 = 1;
                out_info.os_at_least_macos_26 = 1;
                out_info.os_at_least_macos_15 = 1;
            } else if (cfg.metal_language_version >= (4 << 16)) {
                out_info.os_at_least_macos_26 = 1;
                out_info.os_at_least_macos_15 = 1;
            } else if (cfg.metal_language_version >= ((3 << 16) | 2)) {
                out_info.os_at_least_macos_15 = 1;
            }
            out_dev.* = @ptrFromInt(0x1010);
            return reg.QS_BACKEND_INIT_OK;
        }
        fn devRel(_: ?*anyopaque) callconv(.c) void {}
        fn archName(_: ?*anyopaque, out_buf_opt: ?[*]u8, cap: usize) callconv(.c) c_int {
            const out_buf = out_buf_opt orelse return -1;
            arch_calls += 1;
            const s = "applegpu_g17g";
            if (cap <= s.len) return -1;
            @memcpy(out_buf[0..s.len], s);
            out_buf[s.len] = 0;
            return @intCast(s.len);
        }
        fn resAdd(s: ?*anyopaque, b: ?*anyopaque) callconv(.c) void {
            res_add_calls += 1;
            res_add_stream = @intFromPtr(s);
            res_add_buf = @intFromPtr(b);
        }
        fn resRem(s: ?*anyopaque, b: ?*anyopaque) callconv(.c) void {
            res_rem_calls += 1;
            res_rem_stream = @intFromPtr(s);
            res_rem_buf = @intFromPtr(b);
        }
        fn resCommit(s: ?*anyopaque) callconv(.c) void {
            res_commit_calls += 1;
            res_commit_stream = @intFromPtr(s);
        }
        fn beginConc(_: ?*anyopaque, out_enc_opt: ?*?*anyopaque) callconv(.c) c_int {
            const out_enc = out_enc_opt orelse return -1;
            conc_calls += 1;
            out_enc.* = @ptrFromInt(0x6060);
            return 0;
        }
        fn setBufs(_: ?*anyopaque, _: ?[*]const ?*anyopaque, _: ?[*]const usize, start_slot: u32, count: u32) callconv(.c) c_int {
            set_bufs_calls += 1;
            set_bufs_start = start_slot;
            set_bufs_count = count;
            return set_bufs_rc;
        }
        fn replayBatch(
            _: ?*anyopaque,
            _: ?[*]const hal.ReplayCmd,
            n_cmds: u32,
            _: ?[*]const hal.ReplayBind,
            n_binds: u32,
            _: ?[*]const u8,
            _: usize,
            _: ?[*]const hal.ReplayPatchTensor,
            _: u32,
            barrier_mode: u8,
        ) callconv(.c) c_int {
            replay_calls += 1;
            replay_n_cmds = n_cmds;
            replay_n_binds = n_binds;
            replay_barrier = barrier_mode;
            return replay_rc;
        }
        fn addCompleted(_: ?*anyopaque, fn_opt: ?hal.CmdCompletedFn, ctx: ?*anyopaque) callconv(.c) c_int {
            const fn_ptr = fn_opt orelse return -1;
            completed_calls += 1;
            completed_ctx = ctx;
            if (completed_rc == 0) fn_ptr(ctx, 0);
            return completed_rc;
        }
    };
    Rec.reset();

    var rec_c = reg.exportZigVTable(&hal.metal.vtable, "0.2.0");
    rec_c.device_init_default = Rec.devInit;
    rec_c.device_release = Rec.devRel;
    rec_c.device_arch_name = Rec.archName;
    rec_c.residency_add = Rec.resAdd;
    rec_c.residency_remove = Rec.resRem;
    rec_c.residency_commit = Rec.resCommit;
    rec_c.cmd_begin_compute_concurrent = Rec.beginConc;
    rec_c.enc_set_buffers = Rec.setBufs;
    rec_c.enc_replay_batch = Rec.replayBatch;
    rec_c.cmd_add_completed_handler = Rec.addCompleted;

    // Complete Metal table passes `validatePluginVTable`; empty or unterminated inline header strings are refused naming field.
    try std.testing.expectEqual(qs.BackendKind.metal, try reg.validatePluginVTable(&rec_c, .metal, null));
    {
        var empty_name = rec_c;
        empty_name.name = @splat(0);
        var diag_buf: [reg.MAX_DISCOVERY_DIAG_BYTES]u8 = @splat(0);
        try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.validatePluginVTable(&empty_name, .metal, &diag_buf));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&diag_buf, 0), "'name'") != null);

        var unterm_name = rec_c;
        unterm_name.name = @splat('x');
        diag_buf = @splat(0);
        try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.validatePluginVTable(&unterm_name, .metal, &diag_buf));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&diag_buf, 0), "'name'") != null);

        var empty_ver = rec_c;
        empty_ver.version = @splat(0);
        diag_buf = @splat(0);
        try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.validatePluginVTable(&empty_ver, .metal, &diag_buf));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&diag_buf, 0), "'version'") != null);

        var unterm_ver = rec_c;
        unterm_ver.version = @splat('v');
        diag_buf = @splat(0);
        try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.validatePluginVTable(&unterm_ver, .metal, &diag_buf));
        try std.testing.expect(std.mem.indexOf(u8, std.mem.sliceTo(&diag_buf, 0), "'version'") != null);
    }

    // Exported C wrappers guard NULL buffer/replay pointers and cap == 0 cleanly.
    if (comptime @import("builtin").os.tag == .macos) {
        const exp_metal = reg.exportZigVTable(&hal.metal.vtable, "0.2.0");
        const dummy_h: *anyopaque = @ptrFromInt(0x1010);
        var small_buf: [4]u8 = undefined;
        try std.testing.expectEqual(@as(c_int, -1), exp_metal.device_arch_name.?(dummy_h, null, 16));
        try std.testing.expectEqual(@as(c_int, -1), exp_metal.device_arch_name.?(dummy_h, &small_buf, 0));
        try std.testing.expectEqual(reg.QS_BACKEND_RC_OK, exp_metal.enc_replay_batch.?(dummy_h, null, 0, null, 0, null, 0, null, 0, reg.QS_BACKEND_BARRIER_SCHEDULED));
        try std.testing.expectEqual(reg.QS_BACKEND_RC_BAD_SHAPE, exp_metal.enc_replay_batch.?(dummy_h, null, 0, null, 0, null, 0, null, 0, 99));
        try std.testing.expectEqual(reg.QS_BACKEND_RC_BAD_ARG, exp_metal.enc_replay_batch.?(dummy_h, null, 1, null, 0, null, 0, null, 0, reg.QS_BACKEND_BARRIER_SCHEDULED));
    }

    reg.registerCBridgeForTest(.metal, &rec_c);
    defer reg.registerCBridgeForTest(.metal, null);

    const vt = try hal.getVTable(.metal);

    // 1. Config flags + unknown bit refusal through C trampoline.
    var info: qs.DeviceInfo = .{};
    const dev_raw = try vt.deviceInitDefault(.{ .flags = 0 }, &info);
    try std.testing.expectEqual(@as(usize, 0x1010), @intFromPtr(dev_raw));
    try std.testing.expectEqual(@as(usize, 1), Rec.dev_init_calls);
    try std.testing.expectEqual(@as(u32, 0), Rec.dev_init_flags);
    try std.testing.expectError(qs.Error.InvalidEnvValue, vt.deviceInitDefault(.{ .flags = 1 << 5 }, &info));

    // 2. All 8 new/forwarded slots observed through `makeDynamicVTable`.
    var arch_buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("applegpu_g17g", vt.deviceArchName.?(dev_raw, &arch_buf));
    try std.testing.expectEqual(@as(usize, 1), Rec.arch_calls);

    const stream_raw: *anyopaque = @ptrFromInt(0x2020);
    const buf_raw: *anyopaque = @ptrFromInt(0x3030);
    vt.residencyAdd.?(stream_raw, buf_raw);
    try std.testing.expectEqual(@as(usize, 1), Rec.res_add_calls);
    try std.testing.expectEqual(@as(usize, 0x2020), Rec.res_add_stream);
    try std.testing.expectEqual(@as(usize, 0x3030), Rec.res_add_buf);

    vt.residencyRemove.?(stream_raw, buf_raw);
    try std.testing.expectEqual(@as(usize, 1), Rec.res_rem_calls);
    try std.testing.expectEqual(@as(usize, 0x2020), Rec.res_rem_stream);
    try std.testing.expectEqual(@as(usize, 0x3030), Rec.res_rem_buf);

    vt.residencyCommit.?(stream_raw);
    try std.testing.expectEqual(@as(usize, 1), Rec.res_commit_calls);
    try std.testing.expectEqual(@as(usize, 0x2020), Rec.res_commit_stream);

    const enc_raw = try vt.cmdBeginComputeConcurrent.?(@ptrFromInt(0x5050));
    try std.testing.expectEqual(@as(usize, 0x6060), @intFromPtr(enc_raw));
    try std.testing.expectEqual(@as(usize, 1), Rec.conc_calls);

    var bufs = [_]*anyopaque{buf_raw};
    var offs = [_]usize{64};
    try vt.encSetBuffers.?(enc_raw, &bufs, &offs, 3, 1);
    try std.testing.expectEqual(@as(usize, 1), Rec.set_bufs_calls);
    try std.testing.expectEqual(@as(u32, 3), Rec.set_bufs_start);
    try std.testing.expectEqual(@as(u32, 1), Rec.set_bufs_count);
    Rec.set_bufs_rc = reg.QS_BACKEND_RC_SLOT_OVERFLOW;
    try std.testing.expectError(qs.Error.BufferSlotOverflow, vt.encSetBuffers.?(enc_raw, &bufs, &offs, 31, 1));
    Rec.set_bufs_rc = reg.QS_BACKEND_RC_OK;

    const dummy_cmd = [_]hal.ReplayCmd{.{
        .pso = @ptrFromInt(0x4040),
        .binding_start = 0,
        .binding_count = 0,
        .barrier_before = 0,
        .use_threadgroups = 1,
        .grid = .{ 1, 1, 1 },
        .tg = .{ 32, 1, 1 },
        .tgmem_len = 0,
        .tgmem_idx = 0,
    }};
    const dummy_bind = [_]hal.ReplayBind{.{
        .mtl_buf = buf_raw,
        .offset_or_len = 0,
        .bytes_pool_off = 0,
        .patch_id = 0,
        .slot = 0,
        .kind = 0,
    }};
    try vt.encReplayBatch.?(enc_raw, &dummy_cmd, 1, &dummy_bind, 1, null, 0, null, 0, reg.QS_BACKEND_BARRIER_SCHEDULED);
    try std.testing.expectEqual(@as(usize, 1), Rec.replay_calls);
    try std.testing.expectEqual(@as(u32, 1), Rec.replay_n_cmds);
    try std.testing.expectEqual(@as(u32, 1), Rec.replay_n_binds);
    Rec.replay_rc = reg.QS_BACKEND_RC_BAD_SHAPE;
    try std.testing.expectError(qs.Error.InvalidShape, vt.encReplayBatch.?(enc_raw, &dummy_cmd, 1, &dummy_bind, 1, null, 0, null, 0, 99));
    Rec.replay_rc = reg.QS_BACKEND_RC_OK;

    const CbProbe = struct {
        var fired: usize = 0;
        fn onDone(_: ?*anyopaque, status: c_int) callconv(.c) void {
            if (status == 0) fired += 1;
        }
    };
    CbProbe.fired = 0;
    const cb_ctx: *anyopaque = @ptrFromInt(0x7070);
    try vt.cmdAddCompletedHandler(@ptrFromInt(0x5050), CbProbe.onDone, cb_ctx);
    try std.testing.expectEqual(@as(usize, 1), Rec.completed_calls);
    try std.testing.expectEqual(@as(?*anyopaque, cb_ctx), Rec.completed_ctx);
    try std.testing.expectEqual(@as(usize, 1), CbProbe.fired);
    Rec.completed_rc = -1;
    try std.testing.expectError(qs.Error.CommandBufferCommitFailed, vt.cmdAddCompletedHandler(@ptrFromInt(0x5050), CbProbe.onDone, cb_ctx));
    Rec.completed_rc = 0;

    // 3. Round-trip through `exportZigVTable` preserves null vs non-null optional slots and
    //    rejects NULL `QsBackendConfig*` with `QS_BACKEND_INIT_ERR_CONFIG`.
    const cuda_c = reg.exportZigVTable(&hal.cuda.vtable, "0.1.0");
    try std.testing.expectEqual(qs.BackendKind.cuda, try reg.validatePluginVTable(&cuda_c, .cuda, null));
    try std.testing.expectEqual(@as(?*const anyopaque, null), @as(?*const anyopaque, @ptrCast(cuda_c.residency_add)));
    try std.testing.expectEqual(@as(?*const anyopaque, null), @as(?*const anyopaque, @ptrCast(cuda_c.cmd_begin_compute_concurrent)));
    var ci: reg.QsBackendDeviceInfo = .{};
    var out_d: ?*anyopaque = null;
    try std.testing.expectEqual(reg.QS_BACKEND_INIT_ERR_CONFIG, cuda_c.device_init_default.?(null, &ci, &out_d));
    const bad_cfg: reg.QsBackendConfig = .{ .flags = 1 << 9 };
    try std.testing.expectEqual(reg.QS_BACKEND_INIT_ERR_CONFIG, cuda_c.device_init_default.?(&bad_cfg, &ci, &out_d));

    // When a CUDA plugin leaves optional slots NULL, `getVTable(.cuda)` exposes them as `null`.
    reg.registerCBridgeForTest(.cuda, &cuda_c);
    defer reg.registerCBridgeForTest(.cuda, null);
    const cuda_dyn = try hal.getVTable(.cuda);
    try std.testing.expect(cuda_dyn.residencyAdd == null);
    try std.testing.expect(cuda_dyn.cmdBeginComputeConcurrent == null);
    try std.testing.expect(cuda_dyn.encSetBuffers == null);
    try std.testing.expect(cuda_dyn.encReplayBatch == null);

    // All 4 built-in backends refuse unknown `BackendConfig.flags` bits with `InvalidEnvValue`.
    var di: qs.DeviceInfo = .{};
    try std.testing.expectError(qs.Error.InvalidEnvValue, hal.metal.vtable.deviceInitDefault(.{ .flags = 1 << 3 }, &di));
    try std.testing.expectError(qs.Error.InvalidEnvValue, hal.cuda.vtable.deviceInitDefault(.{ .flags = 1 << 3 }, &di));
    try std.testing.expectError(qs.Error.InvalidEnvValue, hal.hip.vtable.deviceInitDefault(.{ .flags = 1 << 3 }, &di));
    try std.testing.expectError(qs.Error.InvalidEnvValue, hal.rdna4_hsa.vtable.deviceInitDefault(.{ .flags = 1 << 3 }, &di));
}

test "PG-V2a T5 (#531): headless recording vtable observes every MemPool and Context residency, release, and arch op" {
    const hal = qs.backend;

    const DEV_RAW: *anyopaque = @ptrFromInt(0x1000);
    const STREAM_RAW: *anyopaque = @ptrFromInt(0x2000);

    const Rec = struct {
        var next_buf_id: usize = 0x3000;
        var res_add_calls: usize = 0;
        var res_rem_calls: usize = 0;
        var res_commit_calls: usize = 0;
        var arch_calls: usize = 0;
        var commit_before_release_ok: bool = true;
        var handles_ok: bool = true;
        var evict_dirty: bool = false;
        var alloc_calls: usize = 0;
        var release_calls: usize = 0;
        var event_val: u64 = 10;
        var last_res_add_buf: ?*anyopaque = null;
        var last_res_rem_buf: ?*anyopaque = null;
        var last_release_buf: ?*anyopaque = null;

        fn reset() void {
            next_buf_id = 0x3000;
            res_add_calls = 0;
            res_rem_calls = 0;
            res_commit_calls = 0;
            arch_calls = 0;
            commit_before_release_ok = true;
            handles_ok = true;
            evict_dirty = false;
            alloc_calls = 0;
            release_calls = 0;
            event_val = 10;
            last_res_add_buf = null;
            last_res_rem_buf = null;
            last_release_buf = null;
        }

        fn devInit(_: hal.BackendConfig, out_info: *qs.DeviceInfo) qs.Error!*anyopaque {
            out_info.* = .{ .backend = .cuda, .has_unified_memory = true };
            return DEV_RAW;
        }
        fn noop1(_: *anyopaque) void {}
        fn archName(dev_ptr: *anyopaque, out: []u8) []const u8 {
            if (dev_ptr != DEV_RAW) handles_ok = false;
            arch_calls += 1;
            const s = "rec_vtable_arch";
            const n = @min(s.len, out.len);
            @memcpy(out[0..n], s[0..n]);
            return out[0..n];
        }
        fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
            return STREAM_RAW;
        }
        fn resAdd(stream_ptr: *anyopaque, buf_ptr: *anyopaque) void {
            if (stream_ptr != STREAM_RAW or buf_ptr == STREAM_RAW or buf_ptr == DEV_RAW) handles_ok = false;
            last_res_add_buf = buf_ptr;
            res_add_calls += 1;
        }
        fn resRem(stream_ptr: *anyopaque, buf_ptr: *anyopaque) void {
            if (stream_ptr != STREAM_RAW or buf_ptr == STREAM_RAW or buf_ptr == DEV_RAW) handles_ok = false;
            last_res_rem_buf = buf_ptr;
            res_rem_calls += 1;
            evict_dirty = true;
        }
        fn resCommit(stream_ptr: *anyopaque) void {
            if (stream_ptr != STREAM_RAW) handles_ok = false;
            res_commit_calls += 1;
            evict_dirty = false;
        }
        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!hal.RawBuffer {
            alloc_calls += 1;
            next_buf_id += 0x100;
            return .{ .raw = @ptrFromInt(next_buf_id), .host_ptr = null, .len = len, .domain = domain };
        }
        fn bufWrap(_: *anyopaque, _: *anyopaque, _: usize) qs.Error!*anyopaque {
            next_buf_id += 0x100;
            return @ptrFromInt(next_buf_id);
        }
        fn bufRetain(b: *anyopaque) ?*anyopaque {
            return b;
        }
        fn bufRelease(buf_ptr: *anyopaque) void {
            if (buf_ptr == DEV_RAW or buf_ptr == STREAM_RAW) handles_ok = false;
            if (evict_dirty) commit_before_release_ok = false;
            last_release_buf = buf_ptr;
            release_calls += 1;
        }
        fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) qs.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) qs.Error!void {}
        fn kCompile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!hal.CompiledKernel {
            return qs.Error.UnsupportedOperation;
        }
        fn evCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x4000);
        }
        fn evVal(_: *anyopaque) u64 {
            return event_val;
        }
        fn evSig(_: *anyopaque, v: u64) void {
            event_val = v;
        }
        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdEv(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {}
        fn cmdBeginComp(_: *anyopaque) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn encSetK(_: *anyopaque, _: *anyopaque) void {}
        fn encSetB(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
        fn encSetBy(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
        fn encSetSm(_: *anyopaque, _: usize, _: u32) void {}
        fn encLaunch(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn cmdAddCompletedHandler(_: *anyopaque, _: hal.CmdCompletedFn, _: ?*anyopaque) qs.Error!void {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdCommit(_: *anyopaque) qs.Error!void {}
        fn cmdWait(_: *anyopaque, _: u64) qs.Error!hal.Timing {
            return .{};
        }
        fn lastErr() []const u8 {
            return "";
        }

        const vt: hal.VTable = .{
            .kind = .cuda,
            .deviceInitDefault = devInit,
            .deviceRelease = noop1,
            .deviceArchName = archName,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = streamCreate,
            .streamRelease = noop1,
            .residencyAdd = resAdd,
            .residencyRemove = resRem,
            .residencyCommit = resCommit,
            .bufferAlloc = bufAlloc,
            .bufferWrapHostNoCopy = bufWrap,
            .bufferRetain = bufRetain,
            .bufferRelease = bufRelease,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .kernelCompile = kCompile,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = noop1,
            .eventCreate = evCreate,
            .eventRelease = noop1,
            .eventValue = evVal,
            .eventSignalCpu = evSig,
            .cmdBegin = cmdBegin,
            .cmdWaitEvent = cmdEv,
            .cmdSignalEvent = cmdEv,
            .cmdBeginCompute = cmdBeginComp,
            .cmdBeginComputeConcurrent = null,
            .encSetKernel = encSetK,
            .encSetBuffer = encSetB,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = encSetBy,
            .encSetSharedMem = encSetSm,
            .encBarrier = noop1,
            .encLaunchBlocks = encLaunch,
            .encLaunchThreads = encLaunch,
            .encEnd = noop1,
            .cmdAddCompletedHandler = cmdAddCompletedHandler,
            .cmdCommitAsync = cmdCommit,
            .cmdWait = cmdWait,
            .cmdCommitAndWait = cmdWait,
            .cmdRelease = noop1,
            .lastError = lastErr,
        };

        // Null-slot vtable with `.metal` kind: proves capability checks follow vtable slots,
        // never `info.backend == .metal`.
        const null_vt: hal.VTable = blk: {
            var v = vt;
            v.kind = .metal;
            v.deviceArchName = null;
            v.residencyAdd = null;
            v.residencyRemove = null;
            v.residencyCommit = null;
            break :blk v;
        };

        // Partial residency vtable (`residencyCommit = null`): `supportsResidency()` must be false.
        const partial_res_vt: hal.VTable = blk: {
            var v = vt;
            v.residencyCommit = null;
            break :blk v;
        };
    };
    Rec.reset();

    // Note: backend kind is `.cuda` (NOT `.metal`), proving every gate checks vtable slots
    // rather than `info.backend == .metal`.
    var prof_t5: qs.quickdevice.DeviceProfile = .{};
    defer prof_t5.deinit(std.testing.allocator);
    try prof_t5.setField(std.testing.allocator, .page_size, 16384, .host);
    try prof_t5.setField(std.testing.allocator, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof_t5.setField(std.testing.allocator, .recommended_working_set_bytes, 128 * 1024 * 1024, .host);
    const facts_t5 = try qs.device_facts.initForTest(&prof_t5);
    defer qs.device_facts.deinitForTest(facts_t5);
    const dev: qs.Device = .{
        .vt = &Rec.vt,
        .raw = DEV_RAW,
        .info = .{ .backend = .cuda, .has_unified_memory = true },
        .env = try qs.config.snapshot(),
        .facts = facts_t5,
    };
    const queue: qs.Stream = .{ .vt = &Rec.vt, .raw = STREAM_RAW };
    try std.testing.expect(queue.supportsResidency());

    const ctx_hc = try qs.HoldContext.createForQueue(queue.raw, queue.vt.residencyAdd, queue.vt.residencyRemove, queue.vt.residencyCommit, try dev.ledger());
    var ctx: qs.Context = .{
        .allocator = std.testing.allocator,
        .dev = dev,
        .queue = queue,
        .pipelines = qs.PipelineCache.init(std.testing.allocator),
        .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &Rec.vt, ctx_hc),
        .hold_ctx = ctx_hc,
    };
    defer ctx.deinit();

    // 1. Context residency, archName (including empty-slice short-circuit), and wrap invalidation.
    var empty_arch: [0]u8 = .{};
    try std.testing.expectEqualStrings("", ctx.deviceArchName(&empty_arch));
    try std.testing.expectEqual(@as(usize, 0), Rec.arch_calls);

    var arch_buf: [32]u8 = undefined;
    try std.testing.expectEqualStrings("rec_vtable_arch", ctx.deviceArchName(&arch_buf));
    try std.testing.expectEqual(@as(usize, 1), Rec.arch_calls);

    const ext_buf: *anyopaque = @ptrFromInt(0x7000);
    var ext_slot: qs.lifecycle.hold.ResidencySlot = .{};
    try std.testing.expect(ctx.holdContext().wireSlot(&ext_slot, ext_buf, 4096, .{}));
    try std.testing.expectEqual(ext_buf, Rec.last_res_add_buf.?);
    try std.testing.expect(ctx.holdContext().evictSlotDetailed(&ext_slot).safe_to_purge);
    try std.testing.expectEqual(ext_buf, Rec.last_res_rem_buf.?);
    try std.testing.expectEqual(@as(usize, 1), Rec.res_add_calls);
    try std.testing.expectEqual(@as(usize, 1), Rec.res_rem_calls);
    try std.testing.expectEqual(@as(usize, 1), Rec.res_commit_calls);

    const backing = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(qs.types.APPLE_PAGE_SIZE), qs.types.APPLE_PAGE_SIZE);
    defer std.testing.allocator.free(backing);
    const wrapped = try ctx.wraps.wrapAndWire(dev, backing.ptr, backing.len, null);
    try std.testing.expect(wrapped.wired);
    ctx.invalidateExternalRange(backing.ptr, backing.len);
    try std.testing.expectEqual(wrapped.view.mtl_buf, Rec.last_res_rem_buf.?);
    try std.testing.expectEqual(@as(usize, 2), Rec.res_rem_calls);
    try std.testing.expectEqual(@as(usize, 2), Rec.res_commit_calls);

    // 2. `MemPool` warmSpecs, acquire, evictToLimitLocked, clearCache, immediate
    //    release when cache_limit == 0, and deinit (owner-teardown eviction + release).
    var pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, dev, queue, ctx.holdContext());
    const warm_specs = [_]qs.WarmSpec{.{ .bytes = 4096, .count = 2 }};
    const warmed = pool.warmSpecs(&warm_specs, 64 * 1024);
    try std.testing.expectEqual(@as(usize, 2 * 4096), warmed);
    try std.testing.expectEqual(@as(usize, 4), Rec.res_add_calls);
    try std.testing.expectEqual(@as(usize, 3), Rec.res_commit_calls);

    // 2a. evictToLimitLocked: shrink cache limit from 8 KiB live down to 4 KiB -> evicts 1 slab.
    const rem_before_evict = Rec.res_rem_calls;
    const commit_before_evict = Rec.res_commit_calls;
    const rel_before_evict = Rec.release_calls;
    _ = pool.setCacheLimit(4096);
    try std.testing.expectEqual(rem_before_evict + 1, Rec.res_rem_calls);
    try std.testing.expectEqual(commit_before_evict + 1, Rec.res_commit_calls);
    try std.testing.expectEqual(rel_before_evict + 1, Rec.release_calls);

    // 2b. clearCache: drains the remaining warmed 4 KiB slab.
    pool.clearCache();
    try std.testing.expectEqual(rem_before_evict + 2, Rec.res_rem_calls);
    try std.testing.expectEqual(commit_before_evict + 2, Rec.res_commit_calls);
    try std.testing.expectEqual(rel_before_evict + 2, Rec.release_calls);

    // 2c. freeImmediateLocked: with cache_limit == 0, releasing a GPU-idle buffer frees immediately.
    _ = pool.setCacheLimit(0);
    const pb_imm = try pool.acquire(4096);
    const rem_before_imm = Rec.res_rem_calls;
    const commit_before_imm = Rec.res_commit_calls;
    const rel_before_imm = Rec.release_calls;
    pool.release(pb_imm);
    try std.testing.expectEqual(pb_imm.buf.raw, Rec.last_res_rem_buf.?);
    try std.testing.expectEqual(pb_imm.buf.raw, Rec.last_release_buf.?);
    try std.testing.expectEqual(rem_before_imm + 1, Rec.res_rem_calls);
    try std.testing.expectEqual(commit_before_imm + 1, Rec.res_commit_calls);
    try std.testing.expectEqual(rel_before_imm + 1, Rec.release_calls);

    // 2d. deinit: populate a cached bucket entry and call deinit() without clearCache().
    //     Every pooled slab is already GPU-idle (handler-gated), so deinit() evicts, commits, and releases it.
    _ = pool.setCacheLimit(4096);
    const pb_deinit_cached = try pool.acquire(4096);
    pool.release(pb_deinit_cached); // cached in buckets (4096 bytes)
    try std.testing.expectEqual(@as(usize, 4096), pool.pooledBytes());
    const rem_before_deinit = Rec.res_rem_calls;
    const commit_before_deinit = Rec.res_commit_calls;
    const rel_before_deinit = Rec.release_calls;
    pool.deinit();
    try std.testing.expectEqual(rem_before_deinit + 1, Rec.res_rem_calls);
    try std.testing.expectEqual(commit_before_deinit + 1, Rec.res_commit_calls);
    try std.testing.expectEqual(rel_before_deinit + 1, Rec.release_calls);
    try std.testing.expect(Rec.commit_before_release_ok);
    try std.testing.expect(Rec.handles_ok);

    // 3. Null-slot vtable (with `.metal` kind): all optional capabilities report false/empty and
    //    Context + MemPool run cleanly with zero residency/arch callbacks.
    Rec.reset();
    const null_dev: qs.Device = .{
        .vt = &Rec.null_vt,
        .raw = DEV_RAW,
        .info = .{ .backend = .metal, .has_unified_memory = true },
        .env = try qs.config.snapshot(),
        .facts = facts_t5,
    };
    const null_queue: qs.Stream = .{ .vt = &Rec.null_vt, .raw = STREAM_RAW };
    try std.testing.expect(!null_queue.supportsResidency());
    try std.testing.expectEqualStrings("", null_dev.archName(&arch_buf));

    const null_hc = try qs.HoldContext.createForQueue(null_queue.raw, null_queue.vt.residencyAdd, null_queue.vt.residencyRemove, null_queue.vt.residencyCommit, try null_dev.ledger());
    var null_ctx: qs.Context = .{
        .allocator = std.testing.allocator,
        .dev = null_dev,
        .queue = null_queue,
        .pipelines = qs.PipelineCache.init(std.testing.allocator),
        .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &Rec.null_vt, null_hc),
        .hold_ctx = null_hc,
    };
    defer null_ctx.deinit();
    _ = try null_ctx.wraps.wrapExternal(null_dev, backing.ptr, backing.len);
    null_ctx.invalidateExternalRange(backing.ptr, backing.len);
    try std.testing.expectEqual(@as(usize, 0), null_ctx.wraps.count());

    var null_pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, null_dev, null_queue, null_ctx.holdContext());
    const null_pb = try null_pool.acquire(4096);
    null_pool.release(null_pb);
    null_pool.clearCache();
    null_pool.deinit();
    try std.testing.expectEqual(@as(usize, 0), Rec.arch_calls);
    try std.testing.expectEqual(@as(usize, 0), Rec.res_add_calls);
    try std.testing.expectEqual(@as(usize, 0), Rec.res_rem_calls);
    try std.testing.expectEqual(@as(usize, 0), Rec.res_commit_calls);

    // 4. Every partial residency vtable (missing add, missing remove, or missing commit) must
    //    report `supportsResidency() == false` and execute ZERO residency callbacks across
    //    Stream/Context wrappers, `Context.invalidateExternalRange`, and `MemPool`.
    const partial_vts = [_]hal.VTable{
        blk: {
            var v = Rec.vt;
            v.residencyAdd = null;
            break :blk v;
        },
        blk: {
            var v = Rec.vt;
            v.residencyRemove = null;
            break :blk v;
        },
        Rec.partial_res_vt,
    };
    for (&partial_vts) |*pvt| {
        Rec.reset();
        const p_dev: qs.Device = .{
            .vt = pvt,
            .raw = DEV_RAW,
            .info = .{ .backend = .cuda, .has_unified_memory = true },
            .env = try qs.config.snapshot(),
            .facts = facts_t5,
        };
        const p_queue: qs.Stream = .{ .vt = pvt, .raw = STREAM_RAW };
        try std.testing.expect(!p_queue.supportsResidency());

        const p_hc = try qs.HoldContext.createForQueue(p_queue.raw, p_queue.vt.residencyAdd, p_queue.vt.residencyRemove, p_queue.vt.residencyCommit, try p_dev.ledger());
        var p_ctx: qs.Context = .{
            .allocator = std.testing.allocator,
            .dev = p_dev,
            .queue = p_queue,
            .pipelines = qs.PipelineCache.init(std.testing.allocator),
            .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, pvt, p_hc),
            .hold_ctx = p_hc,
        };
        defer p_ctx.deinit();
        var p_slot: qs.lifecycle.hold.ResidencySlot = .{};
        try std.testing.expect(!p_ctx.holdContext().wireSlot(&p_slot, ext_buf, 4096, .{}));
        try std.testing.expect(p_ctx.holdContext().evictSlotDetailed(&p_slot).safe_to_purge);
        p_ctx.commitResidency();
        _ = try p_ctx.wraps.wrapExternal(p_dev, backing.ptr, backing.len);
        p_ctx.invalidateExternalRange(backing.ptr, backing.len);
        try std.testing.expectEqual(@as(usize, 0), p_ctx.wraps.count());

        var p_pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, p_dev, p_queue, p_ctx.holdContext());
        const p_pb = try p_pool.acquire(4096);
        p_pool.release(p_pb);
        p_pool.clearCache();
        p_pool.deinit();

        try std.testing.expectEqual(@as(usize, 0), Rec.res_add_calls);
        try std.testing.expectEqual(@as(usize, 0), Rec.res_rem_calls);
        try std.testing.expectEqual(@as(usize, 0), Rec.res_commit_calls);
    }
}

test "PG-V2b (#531): ConstRing routes residency add/remove/commit through ctx.queue vtable" {
    const hal = qs.backend;
    const DEV_RAW: *anyopaque = @ptrFromInt(0x1100);
    const STREAM_RAW: *anyopaque = @ptrFromInt(0x2200);
    const BUF_RAW: *anyopaque = @ptrFromInt(0x3300);

    const Rec = struct {
        const Event = enum { add, remove, commit };
        var backing: [2048]u8 align(16) = @splat(0);
        var add_calls: usize = 0;
        var rem_calls: usize = 0;
        var commit_calls: usize = 0;
        var events: [4096]Event = undefined;
        var event_len: usize = 0;
        var last_stream: ?*anyopaque = null;
        var last_add_buf: ?*anyopaque = null;
        var last_rem_buf: ?*anyopaque = null;

        fn reset() void {
            add_calls = 0;
            rem_calls = 0;
            commit_calls = 0;
            event_len = 0;
            last_stream = null;
            last_add_buf = null;
            last_rem_buf = null;
        }
        fn pushEvent(ev: Event) void {
            if (event_len >= events.len) @panic("PG-V2b Rec event buffer overflow");
            events[event_len] = ev;
            event_len += 1;
        }
        fn devInit(_: hal.BackendConfig, _: *qs.DeviceInfo) qs.Error!*anyopaque {
            return DEV_RAW;
        }
        fn noop1(_: *anyopaque) void {}
        fn create1(_: *anyopaque) qs.Error!*anyopaque {
            return STREAM_RAW;
        }
        fn resAdd(s: *anyopaque, b: *anyopaque) void {
            add_calls += 1;
            pushEvent(.add);
            last_stream = s;
            last_add_buf = b;
        }
        fn resRem(s: *anyopaque, b: *anyopaque) void {
            rem_calls += 1;
            pushEvent(.remove);
            last_stream = s;
            last_rem_buf = b;
        }
        fn resCommit(s: *anyopaque) void {
            commit_calls += 1;
            pushEvent(.commit);
            last_stream = s;
        }
        fn bufAlloc(_: *anyopaque, bytes: usize, domain: qs.MemoryDomain) qs.Error!hal.RawBuffer {
            if (bytes > backing.len) return qs.Error.OutOfMemory;
            return .{ .raw = BUF_RAW, .host_ptr = @ptrCast(&backing[0]), .len = bytes, .domain = domain };
        }
        fn bufWrap(_: *anyopaque, _: *anyopaque, _: usize) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn bufRetain(b: *anyopaque) *anyopaque {
            return b;
        }
        fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) qs.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) qs.Error!void {}
        fn kCompile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!hal.CompiledKernel {
            return qs.Error.UnsupportedOperation;
        }
        fn evVal(_: *anyopaque) u64 {
            return 0;
        }
        fn evSig(_: *anyopaque, _: u64) void {}
        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdEv(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {}
        fn cmdBeginComp(_: *anyopaque) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn encSetK(_: *anyopaque, _: *anyopaque) void {}
        fn encSetB(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
        fn encSetBy(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
        fn encSetSm(_: *anyopaque, _: usize, _: u32) void {}
        fn encLaunch(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn cmdAddCompleted(_: *anyopaque, _: hal.CmdCompletedFn, _: ?*anyopaque) qs.Error!void {}
        fn cmdCommit(_: *anyopaque) qs.Error!void {}
        fn cmdWait(_: *anyopaque, _: u64) qs.Error!hal.Timing {
            return .{};
        }
        fn lastErr() []const u8 {
            return "";
        }

        const cuda_res_vt: hal.VTable = .{
            .kind = .cuda,
            .deviceInitDefault = devInit,
            .deviceRelease = noop1,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = create1,
            .streamRelease = noop1,
            .residencyAdd = resAdd,
            .residencyRemove = resRem,
            .residencyCommit = resCommit,
            .bufferAlloc = bufAlloc,
            .bufferWrapHostNoCopy = bufWrap,
            .bufferRetain = bufRetain,
            .bufferRelease = noop1,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .kernelCompile = kCompile,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = noop1,
            .eventCreate = create1,
            .eventRelease = noop1,
            .eventValue = evVal,
            .eventSignalCpu = evSig,
            .cmdBegin = cmdBegin,
            .cmdWaitEvent = cmdEv,
            .cmdSignalEvent = cmdEv,
            .cmdBeginCompute = cmdBeginComp,
            .cmdBeginComputeConcurrent = null,
            .encSetKernel = encSetK,
            .encSetBuffer = encSetB,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = encSetBy,
            .encSetSharedMem = encSetSm,
            .encBarrier = noop1,
            .encLaunchBlocks = encLaunch,
            .encLaunchThreads = encLaunch,
            .encEnd = noop1,
            .cmdAddCompletedHandler = cmdAddCompleted,
            .cmdCommitAsync = cmdCommit,
            .cmdWait = cmdWait,
            .cmdCommitAndWait = cmdWait,
            .cmdRelease = noop1,
            .lastError = lastErr,
        };

        const metal_res_vt: hal.VTable = blk: {
            var v = cuda_res_vt;
            v.kind = .metal;
            break :blk v;
        };

        const metal_null_vt: hal.VTable = blk: {
            var v = metal_res_vt;
            v.residencyAdd = null;
            v.residencyRemove = null;
            v.residencyCommit = null;
            break :blk v;
        };

        const partial_vt: hal.VTable = blk: {
            var v = cuda_res_vt;
            v.residencyRemove = null;
            break :blk v;
        };
    };

    // 1. `.cuda` backend with all 3 residency slots populated: proves gate follows vtable slots,
    //    NOT `info.backend == .metal`, via the budgeted HoldContext path (`#1056`).
    Rec.reset();
    {
        var led1 = qs.MemoryLedger.init(128 * 1024 * 1024);
        defer led1.deinit();
        const dev: qs.Device = .{
            .vt = &Rec.cuda_res_vt,
            .raw = DEV_RAW,
            .info = .{ .backend = .cuda, .has_unified_memory = true },
            .env = try qs.config.snapshot(),
        };
        const queue: qs.Stream = .{ .vt = &Rec.cuda_res_vt, .raw = STREAM_RAW };
        const hc1 = try qs.HoldContext.createForQueue(queue.raw, queue.vt.residencyAdd, queue.vt.residencyRemove, queue.vt.residencyCommit, &led1);
        var ctx: qs.Context = .{
            .allocator = std.testing.allocator,
            .dev = dev,
            .queue = queue,
            .pipelines = qs.PipelineCache.init(std.testing.allocator),
            .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &Rec.cuda_res_vt, hc1),
            .hold_ctx = hc1,
        };
        defer ctx.deinit();
        try std.testing.expect(qs.mlx.slice_a_test.exerciseConstRingForTest(&ctx));
        try std.testing.expectEqual(@as(usize, 1), Rec.add_calls);
        try std.testing.expectEqual(@as(usize, 1), Rec.rem_calls);
        try std.testing.expectEqual(@as(usize, 2), Rec.commit_calls);
        try std.testing.expectEqualSlices(Rec.Event, &.{ .add, .commit, .remove, .commit }, Rec.events[0..Rec.event_len]);
        try std.testing.expectEqual(STREAM_RAW, Rec.last_stream.?);
        try std.testing.expectEqual(BUF_RAW, Rec.last_add_buf.?);
        try std.testing.expectEqual(BUF_RAW, Rec.last_rem_buf.?);
        try std.testing.expectEqual(@as(u64, 0), led1.wiredBytes());
    }

    // 1b. `#1056` D5: Context without a queue-bound HoldContext (`hold_ctx == null`) NEVER takes
    //     an unbudgeted fallback residency path.
    Rec.reset();
    {
        const dev: qs.Device = .{
            .vt = &Rec.cuda_res_vt,
            .raw = DEV_RAW,
            .info = .{ .backend = .cuda, .has_unified_memory = true },
            .env = try qs.config.snapshot(),
        };
        var led_nores = qs.MemoryLedger.init(128 * 1024 * 1024);
        defer led_nores.deinit();
        const queue: qs.Stream = .{ .vt = &Rec.cuda_res_vt, .raw = STREAM_RAW };
        const hc_nores = try qs.HoldContext.createForQueue(STREAM_RAW, null, null, null, &led_nores);
        var ctx: qs.Context = .{
            .allocator = std.testing.allocator,
            .dev = dev,
            .queue = queue,
            .pipelines = qs.PipelineCache.init(std.testing.allocator),
            .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &Rec.cuda_res_vt, hc_nores),
            .hold_ctx = hc_nores,
        };
        defer ctx.deinit();
        try std.testing.expect(qs.mlx.slice_a_test.exerciseConstRingForTest(&ctx));
        try std.testing.expectEqual(@as(usize, 0), Rec.add_calls);
        try std.testing.expectEqual(@as(usize, 0), Rec.rem_calls);
        try std.testing.expectEqual(@as(usize, 0), Rec.commit_calls);
    }

    // 2. `.metal` backend with recording vtable and synthetic handles: proves `ConstRing` calls
    //    the vtable rather than host `metal.*` C functions (which would crash on synthetic handles).
    Rec.reset();
    {
        var led2 = qs.MemoryLedger.init(128 * 1024 * 1024);
        defer led2.deinit();
        const dev: qs.Device = .{
            .vt = &Rec.metal_res_vt,
            .raw = DEV_RAW,
            .info = .{ .backend = .metal, .has_unified_memory = true },
            .env = try qs.config.snapshot(),
        };
        const queue: qs.Stream = .{ .vt = &Rec.metal_res_vt, .raw = STREAM_RAW };
        const hc2 = try qs.HoldContext.createForQueue(queue.raw, queue.vt.residencyAdd, queue.vt.residencyRemove, queue.vt.residencyCommit, &led2);
        var ctx: qs.Context = .{
            .allocator = std.testing.allocator,
            .dev = dev,
            .queue = queue,
            .pipelines = qs.PipelineCache.init(std.testing.allocator),
            .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &Rec.metal_res_vt, hc2),
            .hold_ctx = hc2,
        };
        defer ctx.deinit();
        try std.testing.expect(qs.mlx.slice_a_test.exerciseConstRingForTest(&ctx));
        try std.testing.expectEqual(@as(usize, 1), Rec.add_calls);
        try std.testing.expectEqual(@as(usize, 1), Rec.rem_calls);
        try std.testing.expectEqual(@as(usize, 2), Rec.commit_calls);
        try std.testing.expectEqualSlices(Rec.Event, &.{ .add, .commit, .remove, .commit }, Rec.events[0..Rec.event_len]);
        try std.testing.expectEqual(@as(u64, 0), led2.wiredBytes());
    }

    // 3. `.metal` null-residency and partial-residency vtables: zero residency calls, zero crash.
    for ([_]*const hal.VTable{ &Rec.metal_null_vt, &Rec.partial_vt }) |vt| {
        Rec.reset();
        var led3 = qs.MemoryLedger.init(128 * 1024 * 1024);
        defer led3.deinit();
        const dev: qs.Device = .{
            .vt = vt,
            .raw = DEV_RAW,
            .info = .{ .backend = vt.kind, .has_unified_memory = true },
            .env = try qs.config.snapshot(),
        };
        const queue: qs.Stream = .{ .vt = vt, .raw = STREAM_RAW };
        const hc3 = try qs.HoldContext.createForQueue(queue.raw, queue.vt.residencyAdd, queue.vt.residencyRemove, queue.vt.residencyCommit, &led3);
        var ctx: qs.Context = .{
            .allocator = std.testing.allocator,
            .dev = dev,
            .queue = queue,
            .pipelines = qs.PipelineCache.init(std.testing.allocator),
            .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, vt, hc3),
            .hold_ctx = hc3,
        };
        defer ctx.deinit();
        try std.testing.expect(qs.mlx.slice_a_test.exerciseConstRingForTest(&ctx));
        try std.testing.expectEqual(@as(usize, 0), Rec.add_calls);
        try std.testing.expectEqual(@as(usize, 0), Rec.rem_calls);
        try std.testing.expectEqual(@as(usize, 0), Rec.commit_calls);
    }

    // 4. `Runtime.initInPlace` wires `self.ctx.queue` as `streams[0].residency_stream` for any
    //    backend kind (kills null-residency-stream and `.metal`-kind-gate mutants at mlx.zig:2032-2036).
    for ([_]*const hal.VTable{ &Rec.cuda_res_vt, &Rec.metal_res_vt }) |vt| {
        Rec.reset();
        const dev: qs.Device = .{
            .vt = vt,
            .raw = DEV_RAW,
            .info = .{ .backend = vt.kind, .has_unified_memory = true },
            .env = try qs.config.snapshot(),
        };
        const queue: qs.Stream = .{ .vt = vt, .raw = STREAM_RAW };
        var rt_led = qs.MemoryLedger.init(128 * 1024 * 1024);
        defer rt_led.deinit();
        const hc_rt = try qs.HoldContext.createForQueue(queue.raw, vt.residencyAdd, vt.residencyRemove, vt.residencyCommit, &rt_led);
        const ctx: qs.Context = .{
            .allocator = std.testing.allocator,
            .dev = dev,
            .queue = queue,
            .pipelines = qs.PipelineCache.init(std.testing.allocator),
            .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, vt, hc_rt),
            .hold_ctx = hc_rt,
        };
        const wired_opt = try qs.mlx.slice_a_test.exerciseRuntimeInitResidencyForTest(ctx);
        const wired = wired_opt orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(vt, wired.vt);
        try std.testing.expectEqual(STREAM_RAW, wired.raw);
    }
}

test "PG-V2a (#531): validatePluginVTable refuses every mandatory SLOT_MAP slot when NULL per kind" {
    const reg = qs.BackendRegistry;
    const hal = qs.backend;

    // Build a complete 42-slot Zig VTable (portable across macOS and Linux) so every
    // mandatory slot for `.metal` and `.cuda` is verified headlessly.
    const Full = struct {
        fn devInit(_: hal.BackendConfig, _: *qs.DeviceInfo) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn noop1(_: *anyopaque) void {}
        fn noop2(_: *anyopaque, _: *anyopaque) void {}
        fn archName(_: *anyopaque, _: []u8) []const u8 {
            return "";
        }
        fn create1(_: *anyopaque) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn bufAlloc(_: *anyopaque, _: usize, _: qs.MemoryDomain) qs.Error!hal.RawBuffer {
            return qs.Error.UnsupportedOperation;
        }
        fn bufWrap(_: *anyopaque, _: *anyopaque, _: usize) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn bufRet(_: *anyopaque) ?*anyopaque {
            return null;
        }
        fn cpH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) qs.Error!void {}
        fn cpD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) qs.Error!void {}
        fn kComp(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!hal.CompiledKernel {
            return qs.Error.UnsupportedOperation;
        }
        fn kCompFc(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode, _: *const hal.FnConstants) qs.Error!hal.CompiledKernel {
            return qs.Error.UnsupportedOperation;
        }
        fn kRegPre(_: *anyopaque, _: []const u8, _: []const hal.PrecompiledEntry) qs.Error!void {}
        fn kRtEntry(_: *anyopaque, _: u64, out_total: *u64, _: []u8) []const u8 {
            out_total.* = 0;
            return "";
        }
        fn evVal(_: *anyopaque) u64 {
            return 0;
        }
        fn evSig(_: *anyopaque, _: u64) void {}
        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdEv(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {}
        fn encSetBuf(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
        fn encSetBufs(_: *anyopaque, _: [*]const *anyopaque, _: [*]const usize, _: u32, _: u32) qs.Error!void {}
        fn encReplay(_: *anyopaque, _: [*]const hal.ReplayCmd, _: u32, _: [*]const hal.ReplayBind, _: u32, _: ?[*]const u8, _: usize, _: ?[*]const hal.ReplayPatchTensor, _: u32, _: u8) qs.Error!void {}
        fn encSetBy(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
        fn encSetSm(_: *anyopaque, _: usize, _: u32) void {}
        fn encLaunch(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn cmdAddDone(_: *anyopaque, _: hal.CmdCompletedFn, _: ?*anyopaque) qs.Error!void {}
        fn cmdCommit(_: *anyopaque) qs.Error!void {}
        fn cmdWait(_: *anyopaque, _: u64) qs.Error!hal.Timing {
            return .{};
        }
        fn lastErr() []const u8 {
            return "";
        }
        fn capStart(_: *anyopaque, _: [:0]const u8) qs.Error!void {}

        const metal_vt: hal.VTable = .{
            .kind = .metal,
            .deviceInitDefault = devInit,
            .deviceRelease = noop1,
            .deviceArchName = archName,
            .captureStart = capStart,
            .captureStop = noop1,
            .streamCreate = create1,
            .streamRelease = noop1,
            .residencyAdd = noop2,
            .residencyRemove = noop2,
            .residencyCommit = noop1,
            .bufferAlloc = bufAlloc,
            .bufferWrapHostNoCopy = bufWrap,
            .bufferRetain = bufRet,
            .bufferRelease = noop1,
            .copyH2D = cpH2D,
            .copyD2H = cpD2H,
            .kernelCompile = kComp,
            .kernelCompileFc = kCompFc,
            .kernelRegisterPrecompiled = kRegPre,
            .kernelRuntimeCompileEntry = kRtEntry,
            .kernelRelease = noop1,
            .eventCreate = create1,
            .eventRelease = noop1,
            .eventValue = evVal,
            .eventSignalCpu = evSig,
            .cmdBegin = cmdBegin,
            .cmdWaitEvent = cmdEv,
            .cmdSignalEvent = cmdEv,
            .cmdBeginCompute = create1,
            .cmdBeginComputeConcurrent = create1,
            .encSetKernel = noop2,
            .encSetBuffer = encSetBuf,
            .encSetBuffers = encSetBufs,
            .encReplayBatch = encReplay,
            .encSetBytes = encSetBy,
            .encSetSharedMem = encSetSm,
            .encBarrier = noop1,
            .encLaunchBlocks = encLaunch,
            .encLaunchThreads = encLaunch,
            .encEnd = noop1,
            .cmdAddCompletedHandler = cmdAddDone,
            .cmdCommitAsync = cmdCommit,
            .cmdWait = cmdWait,
            .cmdCommitAndWait = cmdWait,
            .cmdRelease = noop1,
            .lastError = lastErr,
        };
    };

    // 1. Metal: every slot in SLOT_MAP is mandatory; nulling any one must fail naming that slot.
    const full_metal = reg.exportZigVTable(&Full.metal_vt, "0.2.0");
    try std.testing.expectEqual(qs.BackendKind.metal, try reg.validatePluginVTable(&full_metal, .metal, null));
    inline for (reg.SLOT_MAP) |row| {
        var bad = full_metal;
        @field(bad, row.c_name) = null;
        var diag_buf: [reg.MAX_DISCOVERY_DIAG_BYTES]u8 = @splat(0);
        try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.validatePluginVTable(&bad, .metal, &diag_buf));
        const diag = std.mem.sliceTo(&diag_buf, 0);
        try std.testing.expect(std.mem.indexOf(u8, diag, row.c_name) != null);
    }

    // 2. Non-Metal (CUDA): every non-optional hal.VTable slot is mandatory (must fail naming
    //    that slot), while every optional slot may be NULL without failing validation.
    const full_cuda = reg.exportZigVTable(&hal.cuda.vtable, "0.2.0");
    try std.testing.expectEqual(qs.BackendKind.cuda, try reg.validatePluginVTable(&full_cuda, .cuda, null));
    inline for (reg.SLOT_MAP) |row| {
        var mod = full_cuda;
        @field(mod, row.c_name) = null;
        if (comptime !reg.isOptionalHalSlot(row)) {
            var diag_buf: [reg.MAX_DISCOVERY_DIAG_BYTES]u8 = @splat(0);
            try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.validatePluginVTable(&mod, .cuda, &diag_buf));
            const diag = std.mem.sliceTo(&diag_buf, 0);
            try std.testing.expect(std.mem.indexOf(u8, diag, row.c_name) != null);
        } else {
            try std.testing.expectEqual(qs.BackendKind.cuda, try reg.validatePluginVTable(&mod, .cuda, null));
        }
    }

    // 3. All-or-none residency rule for non-Metal plugins: all 3 present passes, all 3 NULL
    //    passes (covered above), and every one of the 6 partial residency subsets is refused
    //    with `PluginAbiMismatch` naming the exact missing residency slot.
    var cuda_all_res = full_cuda;
    cuda_all_res.residency_add = full_metal.residency_add;
    cuda_all_res.residency_remove = full_metal.residency_remove;
    cuda_all_res.residency_commit = full_metal.residency_commit;
    try std.testing.expectEqual(qs.BackendKind.cuda, try reg.validatePluginVTable(&cuda_all_res, .cuda, null));

    const PartialCase = struct {
        add: bool,
        rem: bool,
        commit: bool,
        want_missing: []const u8,
    };
    const partial_cases = [_]PartialCase{
        .{ .add = true, .rem = false, .commit = false, .want_missing = "residency_remove" },
        .{ .add = false, .rem = true, .commit = false, .want_missing = "residency_add" },
        .{ .add = false, .rem = false, .commit = true, .want_missing = "residency_add" },
        .{ .add = true, .rem = true, .commit = false, .want_missing = "residency_commit" },
        .{ .add = true, .rem = false, .commit = true, .want_missing = "residency_remove" },
        .{ .add = false, .rem = true, .commit = true, .want_missing = "residency_add" },
    };
    for (partial_cases) |pc| {
        var mod = full_cuda;
        if (pc.add) mod.residency_add = full_metal.residency_add;
        if (pc.rem) mod.residency_remove = full_metal.residency_remove;
        if (pc.commit) mod.residency_commit = full_metal.residency_commit;
        var diag_buf: [reg.MAX_DISCOVERY_DIAG_BYTES]u8 = @splat(0);
        try std.testing.expectError(qs.Error.PluginAbiMismatch, reg.validatePluginVTable(&mod, .cuda, &diag_buf));
        const diag = std.mem.sliceTo(&diag_buf, 0);
        try std.testing.expect(std.mem.indexOf(u8, diag, pc.want_missing) != null);
    }
}

test "backend.registry (#428): long plugin path produces non-empty truncated diagnostic preserving filename" {
    const reg = qs.BackendRegistry;
    reg.clearDiscoveryFailuresForTest();
    defer reg.clearDiscoveryFailuresForTest();

    const a = std.testing.allocator;
    const lib_name = if (@import("builtin").os.tag == .macos) "libquickmetal.dylib" else "libquickmetal.so";

    // Build a ~1000-byte path (reproduces the >975-byte bufPrint overflow on main) and a 4096-byte path.
    for ([_]usize{ 6, 25 }) |segs| {
        var list: std.ArrayListUnmanaged(u8) = .empty;
        defer list.deinit(a);
        for (0..segs) |_| {
            try list.append(a, '/');
            try list.appendNTimes(a, 'n', 160);
        }
        try list.append(a, '/');
        try list.appendSlice(a, lib_name);
        const path_z = try a.allocSentinel(u8, list.items.len, 0);
        defer a.free(path_z);
        @memcpy(path_z, list.items);

        reg.clearDiscoveryFailuresForTest();
        try std.testing.expectEqual(@as(c_int, -1), reg.cBackendLoad(path_z.ptr));
        try std.testing.expect(reg.hasLoadFailure(.metal));
        const diag = reg.lastDiscoveryError();
        try std.testing.expect(diag.len > 0);
        try std.testing.expect(diag.len < reg.MAX_DISCOVERY_DIAG_BYTES);
        try std.testing.expect(std.mem.indexOf(u8, diag, "PluginLoadFailed") != null);
        try std.testing.expect(std.mem.indexOf(u8, diag, "...") != null);
        try std.testing.expect(std.mem.endsWith(u8, diag, lib_name));
    }

    // Direct formatter check: short path fits intact; embedded NUL is scrubbed; NUL-terminated.
    var buf: [reg.MAX_DISCOVERY_DIAG_BYTES]u8 = undefined;
    const short_d = reg.formatLoadFailureDiag(&buf, error.PluginAbiMismatch, "/opt/libquickmetal.dylib");
    try std.testing.expectEqualStrings("backend plugin load failed (PluginAbiMismatch): /opt/libquickmetal.dylib", short_d);
    try std.testing.expectEqual(@as(u8, 0), buf[short_d.len]);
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
    try std.testing.expect(llm.firstUnsupported(.metal, .fast_lossless, &.{ .{ .op = .linear }, .{ .op = .gated }, .{ .op = .rope, .dtype = .float32 } }) == null);
    const cuda_ops = [_]llm.Requirement{ .{ .op = .rms_norm }, .{ .op = .gated } };
    try std.testing.expect(llm.firstUnsupported(.cuda, .fast_lossless, &cuda_ops) == null);
    try std.testing.expectEqual(0, llm.firstUnsupported(.cuda, .fast_lossless, &.{.{ .op = .gated, .dtype = .float32 }}).?);
    try std.testing.expectEqual(1, llm.firstUnsupported(.cuda, .fast_lossless, &.{ .{ .op = .rms_norm, .dtype = .float32 }, .{ .op = .linear } }).?);
}

test "Tensor.tryReshapeView zero-copy strided views and copy fallbacks" {
    // 1. Full-Attn q_proj slice [1, 17724, 8192] from joined_qkvi [1, 17724, 9856] -> [1, 17724, 16, 512]
    const dummy_buf: *anyopaque = @ptrFromInt(0x1000);
    const q_proj_base: qs.Tensor = .{
        .dtype = .bfloat16,
        .ndim = 3,
        .shape = .{ 1, 17724, 8192, 0, 0, 0, 0, 0 },
        .strides = .{ 17724 * 9856, 9856, 1, 0, 0, 0, 0, 0 },
    };
    const q_proj = try (try (try q_proj_base.rebindBuffer(dummy_buf, null, 768, null)).withPatch(7)).advanceBytes(256);
    const qg = q_proj.tryReshapeView(&.{ 1, 17724, 16, 512 }) orelse return error.ExpectedZeroCopyView;
    try std.testing.expectEqual(@as(u8, 4), qg.ndim);
    try std.testing.expectEqualSlices(i32, &.{ 1, 17724, 16, 512 }, qg.shapeSlice());
    try std.testing.expectEqualSlices(i64, &.{ 17724 * 9856, 9856, 512, 1 }, qg.stridesSlice());
    try std.testing.expectEqual(@as(usize, 1024), qg.byteOffset());
    try std.testing.expectEqual(@as(?u16, 7), qg.patchId());
    try std.testing.expectEqual(@as(usize, 256), qg.patchRelOffset());

    const dummy_inline: [512]u8 = @splat(0);
    const q_inline = try (try (try q_proj_base.withInline(&dummy_inline)).withPatch(7)).advanceBytes(256);
    const qg_inline = q_inline.tryReshapeView(&.{ 1, 17724, 16, 512 }) orelse return error.ExpectedZeroCopyView;
    try std.testing.expectEqual(@as(?*const anyopaque, @ptrCast(&dummy_inline[256])), qg_inline.inlinePtr());
    try std.testing.expectEqual(@as(?u16, 7), qg_inline.patchId());
    try std.testing.expectEqual(@as(usize, 256), qg_inline.patchRelOffset());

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
    const scalar = try qs.Tensor.initContiguous(dummy_buf, 64, null, &.{}, .float32);
    const s1 = scalar.tryReshapeView(&.{1}) orelse return error.ExpectedZeroCopyView;
    try std.testing.expectEqualSlices(i32, &.{1}, s1.shapeSlice());
    const s0 = s1.tryReshapeView(&.{}) orelse return error.ExpectedZeroCopyView;
    try std.testing.expectEqual(@as(u8, 0), s0.ndim);
    try std.testing.expectEqual(@as(usize, 64), s0.byteOffset());

    const empty_strided: qs.Tensor = .{
        .dtype = .bfloat16,
        .ndim = 2,
        .shape = .{ 0, 4, 0, 0, 0, 0, 0, 0 },
        .strides = .{ 16, 1, 0, 0, 0, 0, 0, 0 },
    };
    const e2 = empty_strided.tryReshapeView(&.{ 0, 2, 2 }) orelse return error.ExpectedZeroCopyView;
    try std.testing.expectEqualSlices(i32, &.{ 0, 2, 2 }, e2.shapeSlice());
}

test "ENV-O V1-V5 + docs/ENVIRONMENT.md drift: single-owner Memo lookup count, strict grammar, chip-independent CUDA formula, sticky error" {
    try std.testing.expectEqual(@as(usize, 64 * 1024 * 1024), @as(usize, @intCast(qs.qsenv.defaultValue(.warm_pool_mb))) * 1024 * 1024);
    try std.testing.expectEqual(@as(usize, 16 * 1024), qs.pool.WARM_PAGE_STRIDE);
    try std.testing.expectEqual(qs.pool.WarmSpec, qs.MemPool.WarmSpec);
    try std.testing.expectEqual(qs.pool.WarmSpec, qs.WarmSpec);

    const CountingEnv = struct {
        counts: [qs.qsenv.TABLE.len]usize = @splat(0),
        values: [qs.qsenv.TABLE.len]?[]const u8 = @splat(null),

        fn set(self: *@This(), comptime id: qs.qsenv.VarId, v: ?[]const u8) void {
            self.values[@backingInt(id)] = v;
        }

        fn lookup(self: *@This(), name: [:0]const u8) ?[]const u8 {
            inline for (qs.qsenv.TABLE, 0..) |row, i| {
                if (std.mem.eql(u8, name, row.name)) {
                    self.counts[i] += 1;
                    return self.values[i];
                }
            }
            return null;
        }
    };

    // V4: counting lookup over library Memo called twice — each libquicksilver row looked up
    // exactly once on the first call, zero lookups on the second call, non-library rows untouched.
    {
        // B1: unloaded memo fails closed on loaded() / loadedRmsFormula() without reading env or falling back.
        var memo: qs.config.Memo = .{};
        try std.testing.expectError(qs.Error.InvalidEnvValue, memo.loaded());
        try std.testing.expectError(qs.Error.InvalidEnvValue, memo.loadedRmsFormula());
        var env: CountingEnv = .{};
        env.set(.math_order, "mlx");
        env.set(.warm_pool_mb, "128");
        env.set(.trace_cuda, "1");
        env.set(.cuda_rms_threads, "128:64,max:256");

        const cfg1 = try memo.loadFromLookup(&env, CountingEnv.lookup);
        try std.testing.expectEqual(qs.qsenv.MathOrder.mlx, cfg1.get(.math_order));
        try std.testing.expectEqual(@as(u64, 128), cfg1.get(.warm_pool_mb));
        try std.testing.expectEqual(true, cfg1.get(.trace_cuda));
        try std.testing.expectEqual(@as(u32, 64), memo.rms_formula.select(100));
        try std.testing.expectEqual(@as(u32, 256), memo.rms_formula.select(256));

        const cfg2 = try memo.loadFromLookup(&env, CountingEnv.lookup);
        try std.testing.expectEqual(cfg1.get(.math_order), cfg2.get(.math_order));
        try std.testing.expectEqual(cfg1.get(.warm_pool_mb), cfg2.get(.warm_pool_mb));

        inline for (qs.qsenv.TABLE, 0..) |row, i| {
            const expected: usize = if (row.images.libquicksilver) 1 else 0;
            try std.testing.expectEqual(expected, env.counts[i]);
        }
    }

    // V1 + V5: QUICKSILVER_MATH_ORDER=precise fails closed naming the variable, and stays sticky without retry.
    {
        // B1: unloaded memo fails closed on loaded() / loadedRmsFormula() without reading env or falling back.
        var memo: qs.config.Memo = .{};
        try std.testing.expectError(qs.Error.InvalidEnvValue, memo.loaded());
        try std.testing.expectError(qs.Error.InvalidEnvValue, memo.loadedRmsFormula());
        var env: CountingEnv = .{};
        env.set(.math_order, "precise");

        try std.testing.expectError(qs.Error.InvalidEnvValue, memo.loadFromLookup(&env, CountingEnv.lookup));
        try std.testing.expect(std.mem.indexOf(u8, memo.lastError(), qs.config.envName(.math_order)) != null);
        const total_after_first = env.counts[@backingInt(qs.qsenv.VarId.math_order)];
        try std.testing.expectEqual(@as(usize, 1), total_after_first);

        // V5: second entry point gets the same sticky error and performs zero retries;
        // loaded() / loadedRmsFormula() fail closed without falling back to defaults.
        env.set(.math_order, "mlx");
        try std.testing.expectError(qs.Error.InvalidEnvValue, memo.loadFromLookup(&env, CountingEnv.lookup));
        try std.testing.expectError(qs.Error.InvalidEnvValue, memo.loaded());
        try std.testing.expectError(qs.Error.InvalidEnvValue, memo.loadedRmsFormula());
        try std.testing.expectEqual(total_after_first, env.counts[@backingInt(qs.qsenv.VarId.math_order)]);
    }

    // V1 + D3 bounds: bad QPK_SETTING_CUDA_RMS_THREADS (including out-of-bounds 16 and 512,
    // and non-multiple-of-32) fails at Memo load on every chip and reports the TABLE bounds
    // matching docs/ENVIRONMENT.md.
    for ([_][]const u8{ "max:33", "max:16", "max:512" }) |bad_formula| {
        // B1: unloaded memo fails closed on loaded() / loadedRmsFormula() without reading env or falling back.
        var memo: qs.config.Memo = .{};
        try std.testing.expectError(qs.Error.InvalidEnvValue, memo.loaded());
        try std.testing.expectError(qs.Error.InvalidEnvValue, memo.loadedRmsFormula());
        var env: CountingEnv = .{};
        env.set(.cuda_rms_threads, bad_formula);

        try std.testing.expectError(qs.Error.InvalidEnvValue, memo.loadFromLookup(&env, CountingEnv.lookup));
        try std.testing.expect(std.mem.indexOf(u8, memo.lastError(), qs.config.envName(.cuda_rms_threads)) != null);
        try std.testing.expect(std.mem.indexOf(u8, memo.lastError(), "32..=256") != null);
        try std.testing.expect(std.mem.indexOf(u8, memo.lastError(), "multiple of 32") != null);
        try std.testing.expectError(qs.Error.InvalidEnvValue, memo.loadFromLookup(&env, CountingEnv.lookup));
    }

    // V2: strict QUICKSILVER_WARM_POOL_MB rejects whitespace, suffixes, negative, and overflow (no clamp/fallback).
    for ([_][]const u8{ " 64", "250ms", "-1", "12.5", "4294967296", "99999999999999999999" }) |bad| {
        // B1: unloaded memo fails closed on loaded() / loadedRmsFormula() without reading env or falling back.
        var memo: qs.config.Memo = .{};
        try std.testing.expectError(qs.Error.InvalidEnvValue, memo.loaded());
        try std.testing.expectError(qs.Error.InvalidEnvValue, memo.loadedRmsFormula());
        var env: CountingEnv = .{};
        env.set(.warm_pool_mb, bad);
        try std.testing.expectError(qs.Error.InvalidEnvValue, memo.loadFromLookup(&env, CountingEnv.lookup));
        try std.testing.expect(std.mem.indexOf(u8, memo.lastError(), qs.config.envName(.warm_pool_mb)) != null);
    }

    // §5.3 + D3: committed docs/ENVIRONMENT.md must match qsenv.formatDocs() byte for byte
    // and include the comptime-generated QPK_SETTING_CUDA_RMS_THREADS bounds.
    const generated_docs = try qs.qsenv.formatDocs(std.testing.allocator);
    defer std.testing.allocator.free(generated_docs);
    try std.testing.expectEqualStrings(generated_docs, @embedFile("env_docs.md"));
    try std.testing.expect(std.mem.indexOf(u8, generated_docs, "`32`..=`256`, multiple of `32`") != null);
}

test "ENV-O (#740): registry reads QUICKSILVER_BACKEND_PATH directly from config.zig" {
    const reg = qs.BackendRegistry;
    reg.resetDiscoveryForTest();
    reg.clearDiscoveryFailuresForTest();
    defer {
        qs.config.resetForTest();
        reg.resetDiscoveryForTest();
        reg.clearDiscoveryFailuresForTest();
    }

    // 1. Clean config with no backend search path: discovery succeeds with zero failures.
    try qs.config.setForTest(.{});
    _ = try reg.discoverBackendsChecked();
    try std.testing.expectEqual(@as(usize, 0), reg.discoveryFailureCount());

    // 2. Configured search path via config.setForTest: Device.initBackend(.cuda) reads the path
    //    directly from config.backendSearchPath() and surfaces the plugin load failure.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const lib_name = if (@import("builtin").os.tag == .macos) "libquickcuda.dylib" else "libquickcuda.so";
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = lib_name, .data = "not a real shared library" });
    const dir_path = try std.fmt.allocPrint(std.testing.allocator, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer std.testing.allocator.free(dir_path);

    reg.resetDiscoveryForTest();
    reg.clearDiscoveryFailuresForTest();
    try qs.config.setForTest((qs.EnvConfig{}).withOverride(.backend_path, dir_path));
    try std.testing.expectError(qs.Error.PluginLoadFailed, qs.Device.initBackend(.cuda));
    try std.testing.expect(std.mem.indexOf(u8, reg.lastDiscoveryError(), dir_path) != null);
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
        "qb",   "nkb",  "nvb",  "blkb", "metab",
        "tk0",  "tk1",  "tk2",  "tk3",  "tk4",
        "tk5",  "tk6",  "tk7",  "tk8",  "tk9",
        "tk10", "tk11", "tv0",  "tv1",  "tv2",
        "tv3",  "tv4",  "tv5",  "tv6",  "tv7",
        "tv8",  "tv9",  "tv10", "tv11",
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

test "ext.scheduler: single-recording, abort, overlap, poison/reset, overflow, and trace fixtures" {
    const Mock = struct {
        var fail_commit: bool = false;
        var fail_wait: bool = false;
        var event_counter: usize = 0;
        var buf_counter: usize = 0;

        fn deviceInitDefault(_: qs.backend.BackendConfig, _: *qs.DeviceInfo) qs.Error!*anyopaque {
            return @ptrFromInt(0x3000);
        }
        fn deviceRelease(_: *anyopaque) void {}
        fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x3100);
        }
        fn streamRelease(_: *anyopaque) void {}
        fn bufferAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            buf_counter += 1;
            return .{ .raw = @ptrFromInt(0x10000 + buf_counter * 0x10000), .host_ptr = null, .len = len, .domain = domain };
        }
        fn bufferWrapHostNoCopy(_: *anyopaque, _: *anyopaque, _: usize) qs.Error!*anyopaque {
            return @ptrFromInt(0x1100);
        }
        fn bufferRetain(buf: *anyopaque) ?*anyopaque {
            return buf;
        }
        fn bufferRelease(_: *anyopaque) void {}
        fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) qs.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) qs.Error!void {}
        fn kernelCompile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            return .{ .raw = @ptrFromInt(0x1200), .max_threads_per_block = 1024, .warp_size = 32, .static_tg_memory_bytes = null };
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
        var pending_fn: ?qs.backend.CmdCompletedFn = null;
        var pending_ctx: ?*anyopaque = null;
        fn cmdAddCompletedHandler(_: *anyopaque, f: qs.backend.CmdCompletedFn, ctx: ?*anyopaque) qs.Error!void {
            pending_fn = f;
            pending_ctx = ctx;
        }
        fn cmdCommitAsync(_: *anyopaque) qs.Error!void {
            if (fail_commit) {
                pending_fn = null;
                return qs.Error.CommandBufferCommitFailed;
            }
            if (pending_fn) |f| {
                const c = pending_ctx;
                pending_fn = null;
                f(c, 0);
            }
        }
        fn cmdWait(_: *anyopaque, _: u64) qs.Error!qs.backend.Timing {
            if (fail_wait) return qs.Error.CommandBufferExecutionFailed;
            return .{};
        }
        fn cmdCommitAndWait(_: *anyopaque, _: u64) qs.Error!qs.backend.Timing {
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
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = streamCreate,
            .streamRelease = streamRelease,
            .residencyAdd = null,
            .residencyRemove = null,
            .residencyCommit = null,
            .bufferAlloc = bufferAlloc,
            .bufferWrapHostNoCopy = bufferWrapHostNoCopy,
            .bufferRetain = bufferRetain,
            .bufferRelease = bufferRelease,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .kernelCompile = kernelCompile,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = kernelRelease,
            .eventCreate = eventCreate,
            .eventRelease = eventRelease,
            .eventValue = eventValue,
            .eventSignalCpu = eventSignalCpu,
            .cmdBegin = cmdBegin,
            .cmdWaitEvent = cmdWaitEvent,
            .cmdSignalEvent = cmdSignalEvent,
            .cmdBeginCompute = cmdBeginCompute,
            .cmdBeginComputeConcurrent = null,
            .encSetKernel = encSetKernel,
            .encSetBuffer = encSetBuffer,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = encSetBytes,
            .encSetSharedMem = encSetSharedMem,
            .encBarrier = encBarrier,
            .encLaunchBlocks = encLaunchBlocks,
            .encLaunchThreads = encLaunchThreads,
            .encEnd = encEnd,
            .cmdAddCompletedHandler = cmdAddCompletedHandler,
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

    var prof_sched: qs.quickdevice.DeviceProfile = .{};
    defer prof_sched.deinit(std.testing.allocator);
    try prof_sched.setField(std.testing.allocator, .os, .macos, .host);
    try prof_sched.setField(std.testing.allocator, .unified_memory, true, .host);
    try prof_sched.setField(std.testing.allocator, .page_size, 16384, .host);
    try prof_sched.setField(std.testing.allocator, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof_sched.setField(std.testing.allocator, .total_memory_bytes, 64 * 1024 * 1024, .host);
    try prof_sched.setField(std.testing.allocator, .recommended_working_set_bytes, 128 * 1024 * 1024, .host);
    const facts_sched = try qs.device_facts.initForTest(&prof_sched);
    defer qs.device_facts.deinitForTest(facts_sched);
    const alloc = std.testing.allocator;
    var ctx = try qs.Context.initForTest(alloc, &Mock.vtable, facts_sched);
    defer ctx.deinit();

    // 1. Corrected L3 vertical slice: acquire -> double-acquire rejected -> abort -> acquire ->
    //    commit -> overlapped acquire -> commit -> wait/retire both slots.
    {
        var rec: Recorder = .{ .alloc = alloc };
        defer rec.buf.deinit(alloc);
        var sched = try qs.ext.DoubleBufferedScheduler.initWithContext(&ctx, 16384);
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
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.resetTimeline(ctx.dev));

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
        var step_stale = try qs.llm.Step.begin(&ctx, t1.arena);
        defer step_stale.deinit();
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.submitAsync(t0, &step_stale));
        try std.testing.expectEqual(@as(?qs.encoder.Phase, .encoding), step_stale.phase());
        try step_stale.finish();

        // Commit slot 1 -> committed_timeline advances to 1.
        var step1 = try qs.llm.Step.begin(&ctx, t1.arena);
        defer step1.deinit();
        try sched.submitAsync(t1, &step1);
        try std.testing.expectEqual(@as(?qs.encoder.Phase, null), step1.phase());
        // R2-5 test 2a: defer deinit() on moved-from Step is a no-op; scheduler's in-flight Step stays committed.
        step1.deinit();
        try std.testing.expectEqual(qs.encoder.Phase.committed, sched.inflight[1].?.phase().?);
        try std.testing.expectEqual(@as(u64, 1), sched.committed_timeline);

        // Double commit of t1 MUST be rejected.
        var step_dup = try qs.llm.Step.begin(&ctx, t1.arena);
        defer step_dup.deinit();
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.submitAsync(t1, &step_dup));
        try step_dup.finish();

        // Overlapped acquisition on slot 0 while slot 1 is still in flight.
        const t2 = try sched.beginRound();
        try std.testing.expectEqual(@as(u1, 0), t2.slot);
        try std.testing.expectEqual(@as(u64, 2), t2.gen);
        try std.testing.expectEqual(@as(u64, 1), t2.wait_value);
        try std.testing.expectEqual(@as(u64, 2), t2.signal_value);

        // Forged repeated signal_value=1 MUST be rejected.
        var forged = t2;
        forged.signal_value = 1;
        var step_forged = try qs.llm.Step.begin(&ctx, t2.arena);
        defer step_forged.deinit();
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.submitAsync(forged, &step_forged));
        try step_forged.finish();

        // Commit slot 0 -> committed_timeline advances to 2.
        var step2 = try qs.llm.Step.beginWithWait(&ctx, t2.arena, t2.event, t2.wait_value);
        defer step2.deinit();
        try sched.submitAsync(t2, &step2);
        try std.testing.expectEqual(@as(u64, 2), sched.committed_timeline);

        // Reset while in-flight MUST be rejected.
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.resetTimeline(ctx.dev));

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
        try expectMatchesFixture(alloc, "src/fixtures/scheduler-traces/corrected.tsv", rec.buf.items);
    }

    // 2. GPU failure poisons timeline until drained + resetTimeline installs a fresh event.
    {
        var rec: Recorder = .{ .alloc = alloc };
        defer rec.buf.deinit(alloc);
        var sched = try qs.ext.DoubleBufferedScheduler.initWithContext(&ctx, 16384);
        defer sched.deinit();
        const sink: qs.ext.DoubleBufferedScheduler.TraceSink = .{ .ctx = @ptrCast(&rec), .recordFn = Recorder.record };
        sched.trace_sink = &sink;
        defer sched.trace_sink = null;

        const old_ev_raw = sched.event.raw;
        const t0 = try sched.beginRound();
        var step0 = try qs.llm.Step.begin(&ctx, t0.arena);
        defer step0.deinit();
        Mock.fail_wait = true;
        defer Mock.fail_wait = false;
        try sched.submitAsync(t0, &step0);

        try std.testing.expectError(qs.Error.CommandBufferExecutionFailed, sched.waitSlot(0));
        try std.testing.expect(sched.poisoned);
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.beginRound());

        Mock.fail_wait = false;
        try sched.resetTimeline(ctx.dev);
        try std.testing.expect(!sched.poisoned);
        try std.testing.expectEqual(@as(u64, 0), sched.committed_timeline);
        try std.testing.expect(sched.event.raw != old_ev_raw);

        const t1 = try sched.beginRound();
        var step1 = try qs.llm.Step.begin(&ctx, t1.arena);
        defer step1.deinit();
        try sched.submitAsync(t1, &step1);

        const expected_recovery =
            "acquire\t0\t1\t0\t1\tnone\n" ++
            "commit\t0\t1\t0\t1\tnone\n" ++
            "complete\t0\t1\t0\t1\tfailed\n" ++
            "retire\t0\t1\t0\t1\tfailed\n" ++
            "reset\t0\t0\t0\t0\tnone\n" ++
            "acquire\t1\t1\t0\t1\tnone\n" ++
            "commit\t1\t1\t0\t1\tnone\n";
        try std.testing.expectEqualStrings(expected_recovery, rec.buf.items);
        try expectMatchesFixture(alloc, "src/fixtures/scheduler-traces/reset-recovery.tsv", rec.buf.items);
    }

    // 3. u64 timeline overflow MUST reject acquisition without wrapping.
    {
        var sched = try qs.ext.DoubleBufferedScheduler.initWithContext(&ctx, 16384);
        defer sched.deinit();
        sched.committed_timeline = std.math.maxInt(u64);
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.beginRound());
    }

    // 4. K20 (#409): submitAsync MUST refuse a Step bound to or holding the other slot's scratch arena
    //    or a forged ticket.arena pointer without mutating scheduler state; the ticket's own arena succeeds.
    {
        var sched = try qs.ext.DoubleBufferedScheduler.initWithContext(&ctx, 16384);
        defer sched.deinit();

        const t0 = try sched.beginRound();
        try std.testing.expectEqual(@as(u1, 0), t0.slot);
        try std.testing.expectEqual(&sched.arenas[0], t0.arena);

        // Step bound to the OTHER slot's scratch arena (`arenas[1]`) MUST be refused at submitAsync.
        var step_wrong = try qs.llm.Step.begin(&ctx, &sched.arenas[1]);
        defer step_wrong.deinit();
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.submitAsync(t0, &step_wrong));
        try std.testing.expectEqual(@as(?qs.encoder.Phase, .encoding), step_wrong.phase());
        try std.testing.expectEqual(@as(?u1, 0), sched.recording_slot);
        try std.testing.expectEqual(@as(u64, 0), sched.committed_timeline);
        try std.testing.expect(sched.inflight[0] == null);
        try step_wrong.finish();

        // K20 cross-slot hold: Step begun on `t0.arena` (`arenas[0]`) that reads a tensor allocated
        // in `arenas[1]` passes `step.scratch == t0.arena` and MUST be refused by `step.hasHold(other_hold)`.
        const x_other = try sched.arenas[1].allocTensor(&.{ 1, 8 }, .bfloat16);
        var step_cross = try qs.llm.Step.begin(&ctx, t0.arena);
        defer step_cross.deinit();
        _ = try step_cross.rmsNorm(x_other, null, 1e-6);
        try std.testing.expect(step_cross.hasHold(sched.arenas[1].ownerHold().?));
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.submitAsync(t0, &step_cross));
        try std.testing.expectEqual(@as(?qs.encoder.Phase, .encoding), step_cross.phase());
        try std.testing.expectEqual(@as(?u1, 0), sched.recording_slot);
        try std.testing.expectEqual(@as(u64, 0), sched.committed_timeline);
        try std.testing.expect(sched.inflight[0] == null);
        try step_cross.finish();
        try t0.arena.reset();
        try sched.arenas[1].reset();

        // Forged ticket.arena pointing to the other slot's arena MUST be refused by both abortRound and submitAsync.
        var t0_forged = t0;
        t0_forged.arena = &sched.arenas[1];
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.abortRound(t0_forged));

        var step_ok = try qs.llm.Step.begin(&ctx, t0.arena);
        defer step_ok.deinit();
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.submitAsync(t0_forged, &step_ok));
        try std.testing.expectEqual(@as(?qs.encoder.Phase, .encoding), step_ok.phase());

        // Submitting step_ok with the valid ticket (holding only t0.arena) succeeds cleanly.
        try sched.submitAsync(t0, &step_ok);
        try std.testing.expectEqual(@as(?qs.encoder.Phase, null), step_ok.phase());
        try std.testing.expectEqual(@as(u64, 1), sched.committed_timeline);
        _ = try sched.waitSlot(0);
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

    // attention: SK > 256 keys must not overflow the fixed 256-entry score buffer.
    {
        const q1 = [_]u16{ bf(1.0), bf(0.0) };
        var k300: [300 * 2]u16 = undefined;
        var v300: [300 * 2]u16 = undefined;
        for (0..300) |i| {
            k300[i * 2] = bf(1.0);
            k300[i * 2 + 1] = bf(0.0);
            v300[i * 2] = bf(@floatFromInt(i + 1));
            v300[i * 2 + 1] = bf(0.0);
        }
        var out300: [2]u16 = undefined;
        try ref.attention(&q1, &k300, &v300, &out300, 1, 1, 1, 1, 300, 2, .{ .scale = 0.5, .causal = false });
        // Equal scores -> uniform softmax over 300 keys -> mean value (1 + 300) / 2 = 150.5.
        try std.testing.expectEqual(bf(150.5), out300[0]);
    }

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

test "native llm_ref: groupedLinear q4_g64_affine rejects short scales and biases (#364)" {
    const ref = qs.llm_ref;
    const bf = qs.f32ToBf16;

    // 2 experts, n = 1, k = 64 -> words = 8/expert (16 total), groups = 1/expert (2 total).
    var x: [64]u16 = @splat(bf(1.0));
    var codes: [16]u32 = undefined;
    @memset(codes[0..8], 0x1111_1111); // expert 0: all nibbles = 1
    @memset(codes[8..16], 0x2222_2222); // expert 1: all nibbles = 2
    const full_scales = [_]u16{ bf(0.5), bf(0.25) };
    const full_biases = [_]u16{ bf(0.0), bf(1.0) };
    var out: [1]u16 = undefined;

    // Short scales (only 1 group for 2 experts) must return InvalidShape rather than panicking,
    // whether ids selects expert 1 (OOB slice) or expert 0 (in-bounds slice with truncated bank).
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(&x, .{ .format = .q4_g64_affine, .codes = &codes, .scales = full_scales[0..1], .biases = &full_biases }, &[_]i32{1}, &out, 1, 1, 64, 1, null),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(&x, .{ .format = .q4_g64_affine, .codes = &codes, .scales = full_scales[0..1], .biases = &full_biases }, &[_]i32{0}, &out, 1, 1, 64, 1, null),
    );

    // Short biases (only 1 group for 2 experts) must return InvalidShape as well.
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(&x, .{ .format = .q4_g64_affine, .codes = &codes, .scales = &full_scales, .biases = full_biases[0..1] }, &[_]i32{1}, &out, 1, 1, 64, 1, null),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(&x, .{ .format = .q4_g64_affine, .codes = &codes, .scales = &full_scales, .biases = full_biases[0..1] }, &[_]i32{0}, &out, 1, 1, 64, 1, null),
    );

    // Empty scales/biases must return InvalidShape.
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(&x, .{ .format = .q4_g64_affine, .codes = &codes, .scales = &.{}, .biases = &full_biases }, &[_]i32{0}, &out, 1, 1, 64, 1, null),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(&x, .{ .format = .q4_g64_affine, .codes = &codes, .scales = &full_scales, .biases = &.{} }, &[_]i32{0}, &out, 1, 1, 64, 1, null),
    );

    // Control: full 2-expert scales & biases succeed and decode both experts accurately.
    // Expert 0: 64 * 1.0 * (1 * 0.5 + 0.0) = 32.0; expert 1: 64 * 1.0 * (2 * 0.25 + 1.0) = 96.0.
    var out2: [2]u16 = undefined;
    try ref.groupedLinear(&x, .{ .format = .q4_g64_affine, .codes = &codes, .scales = &full_scales, .biases = &full_biases }, &[_]i32{ 1, 0 }, &out2, 1, 2, 64, 1, null);
    try std.testing.expectEqualSlices(u16, &.{ bf(96.0), bf(32.0) }, &out2);
}

test "native llm_ref: every public op rejects usize-overflowing shape products (#1140)" {
    const ref = qs.llm_ref;
    const bf = qs.f32ToBf16;
    const big62: usize = @as(usize, 1) << (@bitSizeOf(usize) - 2);
    const big63: usize = @as(usize, 1) << (@bitSizeOf(usize) - 1);
    const big58: usize = @as(usize, 1) << (@bitSizeOf(usize) - 6);

    var u16_buf: [64]u16 = @splat(bf(1.0));
    var f32_buf: [64]f32 = @splat(1.0);
    var u32_buf: [64]u32 = @splat(0x1111_1111);
    var i32_buf: [4]i32 = .{ 0, 0, 0, 0 };

    // 1. groupedLinear (exact #1140 repros: tokens*routes, tokens*routes*n, x_rows*k both xr==0 and xr==routes)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(u16_buf[0..0], .{ .format = .bf16_nt, .weight = &u16_buf }, i32_buf[0..1], u16_buf[0..1], big62, 4, 64, 1, null),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(u16_buf[0..0], .{ .format = .bf16_nt, .weight = &u16_buf }, i32_buf[0..2], u16_buf[0..2], 2, 1, 64, big63, null),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(u16_buf[0..0], .{ .format = .bf16_nt, .weight = &u16_buf }, i32_buf[0..2], u16_buf[0..2], 2, 1, big63, 1, null),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.groupedLinear(u16_buf[0..0], .{ .format = .bf16_nt, .weight = &u16_buf }, i32_buf[0..2], u16_buf[0..2], 1, 2, big63, 1, 2),
    );
    // 2. rmsNorm
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.rmsNorm(u16, u16_buf[0..0], null, u16_buf[0..0], big62, 4, 1e-6),
    );
    // 3. rmsNormResidual
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.rmsNormResidual(u16_buf[0..0], u16_buf[0..0], null, u16_buf[0..0], u16_buf[0..0], big62, 4, 1e-6),
    );
    // 4. gated (both rows*2*i and rows*i overflow)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.gated(u16_buf[0..0], u16_buf[0..0], big62, 2, .silu),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.gated(u16_buf[0..0], u16_buf[0..0], big63, 1, .geglu),
    );
    // 5. gather (table v*h)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.gather(u16, u16_buf[0..0], i32_buf[0..0], u16_buf[0..0], big62, 4),
    );
    // 6. linearBf16Nt (m*k, n*k)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.linearBf16Nt(u16_buf[0..0], u16_buf[0..4], u16_buf[0..0], big62, 1, 4),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.linearBf16Nt(u16_buf[0..0], u16_buf[0..0], u16_buf[0..0], 0, big62, 4),
    );
    // 7. linearBf16Nn (m*k, k*n)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.linearBf16Nn(u16_buf[0..0], u16_buf[0..4], u16_buf[0..0], big62, 1, 4),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.linearBf16Nn(u16_buf[0..0], u16_buf[0..0], u16_buf[0..0], 0, big62, 4),
    );
    // 8. linearQ4G64 (m*k, n*words)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.linearQ4G64(u16_buf[0..0], u32_buf[0..8], u16_buf[0..1], u16_buf[0..1], u16_buf[0..0], big58, 1, 64),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.linearQ4G64(u16_buf[0..0], u32_buf[0..0], u16_buf[0..0], u16_buf[0..0], u16_buf[0..0], 0, big62, 64),
    );
    // 9. quantLinear (all 3 weight formats)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.quantLinear(u16_buf[0..0], .{ .format = .bf16_nt, .weight = u16_buf[0..0] }, u16_buf[0..0], 0, big62, 4),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.quantLinear(u16_buf[0..0], .{ .format = .bf16_nn, .weight = u16_buf[0..0] }, u16_buf[0..0], 0, big62, 4),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.quantLinear(u16_buf[0..0], .{ .format = .q4_g64_affine, .codes = u32_buf[0..0], .scales = u16_buf[0..0], .biases = u16_buf[0..0] }, u16_buf[0..0], 0, big62, 64),
    );
    // 10. rope (b*h*s and b*h*s*d)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.rope(u16, u16_buf[0..0], u16_buf[0..0], big62, 4, 1, 2, .{ .dims = 2 }),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.rope(u16, u16_buf[0..0], u16_buf[0..0], big62, 1, 1, 4, .{ .dims = 2 }),
    );
    // 11. appendKV (b*hkv, bh*s_new*d, bh*cap*d)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.appendKV(u16_buf[0..0], u16_buf[0..0], big62, 4, 1, 1, 1, 0),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.appendKV(u16_buf[0..0], u16_buf[0..0], 1, big62, 1, 4, 1, 0),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.appendKV(u16_buf[0..0], u16_buf[0..0], 1, 1, 0, 4, big62, 0),
    );
    // 12. attention (q and k/v products)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.attention(u16_buf[0..0], u16_buf[0..1], u16_buf[0..1], u16_buf[0..0], big62, 4, 1, 1, 1, 1, .{ .scale = 1.0 }),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.attention(u16_buf[0..4], u16_buf[0..0], u16_buf[0..0], u16_buf[0..4], 1, 1, 1, 1, big62, 4, .{ .scale = 1.0 }),
    );
    // 13. pagedGqaAttention (q, k_cache/v_cache, block_tables)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.pagedGqaAttention(u16_buf[0..0], u16_buf[0..1], u16_buf[0..1], i32_buf[0..1], i32_buf[0..1], u16_buf[0..0], big62, 4, 1, 1, 1, 1, 1, .{ .page_size = 1, .scale = 1.0 }),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.pagedGqaAttention(u16_buf[0..0], u16_buf[0..0], u16_buf[0..0], i32_buf[0..0], i32_buf[0..0], u16_buf[0..0], 0, 1, 1, 1, 1, big62, 1, .{ .page_size = 4, .scale = 1.0 }),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.pagedGqaAttention(u16_buf[0..0], u16_buf[0..1], u16_buf[0..1], i32_buf[0..0], i32_buf[0..1], u16_buf[0..0], big62, 0, 1, 1, 1, 1, 4, .{ .page_size = 1, .scale = 1.0 }),
    );
    // 14. ropePagedKvAppend (total_slots*hkv*d)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.ropePagedKvAppend(u16_buf[0..0], null, null, i32_buf[0..0], i32_buf[0..0], u16_buf[0..0], u16_buf[0..0], u16_buf[0..0], 0, big62, .{ .hq = 1, .hkv = 4, .head_dim = 2, .rope_dims = 2 }),
    );
    // 15. greedyArgmax (b*v)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.greedyArgmax(u16, u16_buf[0..0], i32_buf[0..1], f32_buf[0..1], big62, 4),
    );
    // 16. moeRouteTopK (m*e)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.moeRouteTopK(u16_buf[0..0], null, i32_buf[0..1], f32_buf[0..1], big62, 4, .{ .top_k = 1 }),
    );
    // 17. moeRouteTopKBf16Weights (m*e)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.moeRouteTopKBf16Weights(u16_buf[0..0], null, i32_buf[0..1], u16_buf[0..1], big62, 4, .{ .top_k = 1 }),
    );
    // 18. combine (m*routes, m*routes*n)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.combine(u16_buf[0..0], f32_buf[0..0], u16_buf[0..0], big62, 4, 1),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.combine(u16_buf[0..0], f32_buf[0..1], u16_buf[0..1], 1, big62, 4),
    );
    // 19. gdnStep (b*h, b*h*dk, b*h*dv)
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.gdnStep(u16_buf[0..0], u16_buf[0..0], u16_buf[0..0], f32_buf[0..0], f32_buf[0..0], f32_buf[0..0], u16_buf[0..0], big62, 4, 1, 1),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.gdnStep(u16_buf[0..0], u16_buf[0..0], u16_buf[0..1], f32_buf[0..1], f32_buf[0..1], f32_buf[0..0], u16_buf[0..1], 1, big62, 4, 1),
    );
    try std.testing.expectError(
        qs.Error.InvalidShape,
        ref.gdnStep(u16_buf[0..2], u16_buf[0..2], u16_buf[0..0], f32_buf[0..2], f32_buf[0..2], f32_buf[0..0], u16_buf[0..0], 2, 1, 1, big63),
    );
}

test "native llm: view, slice and structured preflight errors" {
    const llm = qs.llm;
    var base = try qs.Tensor.initContiguous(@ptrFromInt(0x1000), 0, null, &.{ 2, 4, 8 }, .bfloat16);
    const v = try llm.view(base, &.{ 8, 8 });
    try std.testing.expectEqual(@as(u8, 2), v.ndim);
    try std.testing.expectEqualSlices(i32, &.{ 8, 8 }, v.shapeSlice());
    try std.testing.expectEqual(@as(usize, 0), v.byteOffset());
    try std.testing.expectError(error.InvalidShape, llm.view(base, &.{ 3, 21 }));
    try std.testing.expectError(error.InvalidShape, llm.view(base, &.{}));
    const sl = try llm.slice(base, 1, 1);
    try std.testing.expectEqual(@as(i32, 1), sl.shape[0]);
    try std.testing.expectEqual(@as(usize, 32 * 2), sl.byteOffset());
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
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    const h = try ledger.open();
    const toks = [_]i32{ 10, 11, 12, 13 };
    const lid = try ledger.bind(1, &.{.{ .seq = h, .append = 4, .tokens = &toks }}, .{});
    try std.testing.expectEqual(@as(u32, 1), ledger.activeLeaseCount());
    // P08: close refuses while any lease is open.
    try std.testing.expectError(kv.Error.ActiveLease, ledger.close());

    // Invalid/unknown lease tokens rejected, and lease-id exhaustion (`maxInt(u64)`) refuses bind without mutating state.
    try std.testing.expect(lid.isValid());
    try std.testing.expectError(kv.Error.InvalidLease, ledger.complete(kv.LeaseToken.invalid, .ok));
    try std.testing.expectError(kv.Error.InvalidLease, ledger.complete(.{ .id = lid.id + 1 }, .ok));
    {
        var exh = try kv.Ledger.init(std.testing.allocator, .{ .max_slots = 1, .num_pages = 2, .page_size = 4, .bytes_per_page = 4096, .state_kinds = .attention_only });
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
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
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
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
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
    const v1 = ledger.leaseView(l1.id).?;
    try std.testing.expectEqualSlices(i32, &.{4}, v1.seq_lens);
    try std.testing.expectEqual(@as(usize, 4), v1.slot_mapping.len);

    // Second lease on the SAME sequence before l1 completes reads len (0) + earlier pending writes (4) = 4 (read-only)
    // and appends at start_pos=4 (effective_len=6).
    const l1_ro = try ledger.bind(0xAAA1, &.{.{ .seq = h1, .append = 0 }}, .{});
    const v1_ro = ledger.leaseView(l1_ro.id).?;
    try std.testing.expectEqualSlices(i32, &.{4}, v1_ro.seq_lens);
    try std.testing.expectEqual(@as(u32, 4), v1_ro.entries[0].start_pos);

    // Area 6 ruling (Rev 2.8 §4.2): writing bind (append > 0) is refused with `ActiveLease` while
    // any tail lease on `h1` is non-terminal (`l1` or `l1_ro`), then succeeds once terminal.
    const t1_more = [_]i32{ 5, 6 };
    try std.testing.expectError(kv.Error.ActiveLease, ledger.bind(0xAAA1, &.{.{ .seq = h1, .append = 2, .tokens = &t1_more }}, .{}));

    try ledger.complete(l1, .ok);
    try std.testing.expectEqual(@as(u32, 4), try ledger.seqLen(h1));
    // Still refused while read-only tail lease `l1_ro` is non-terminal.
    try std.testing.expectError(kv.Error.ActiveLease, ledger.bind(0xAAA1, &.{.{ .seq = h1, .append = 2, .tokens = &t1_more }}, .{}));
    try ledger.complete(l1_ro, .ok);

    const l1_next = try ledger.bind(0xAAA1, &.{.{ .seq = h1, .append = 2, .tokens = &t1_more }}, .{});
    const v1_next = ledger.leaseView(l1_next.id).?;
    try std.testing.expectEqualSlices(i32, &.{6}, v1_next.seq_lens);
    try std.testing.expectEqual(@as(u32, 4), v1_next.entries[0].start_pos);
    try ledger.complete(l1_next, .ok);
    try std.testing.expectEqual(@as(u32, 6), try ledger.seqLen(h1));
    try std.testing.expectEqualSlices(i32, &.{ 1, 2, 3, 4, 5, 6 }, try ledger.seqTokens(h1));

    // S04/C02: freeing h1's pages and opening h2 starts h2 at ledger len=0 (cannot read h1's tokens).
    const p0 = (try ledger.seqPages(h1))[0];
    _ = try ledger.end(h1, 0, null);
    const h2 = try ledger.open();
    try std.testing.expectEqual(@as(u32, 0), try ledger.seqLen(h2));
    const l2 = try ledger.bind(0xAAA1, &.{.{ .seq = h2, .append = 0 }}, .{});
    const v2 = ledger.leaseView(l2.id).?;
    try std.testing.expectEqualSlices(i32, &.{0}, v2.seq_lens);
    try std.testing.expectEqual(@as(usize, 0), v2.block_tables.len);
    try ledger.complete(l2, .ok);

    // Next append on h2 reuses physical memory cleanly and only exposes h2's 1 newly written token.
    const t2 = [_]i32{99};
    const l3 = try ledger.bind(0xAAA1, &.{.{ .seq = h2, .append = 1, .tokens = &t2 }}, .{});
    const v3 = ledger.leaseView(l3.id).?;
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
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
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
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    const ha = try ledger.open();
    const hb = try ledger.open();
    const ta = [_]i32{ 1, 2, 3, 4, 5 };
    const tb = [_]i32{ 10, 20 };

    const la = try ledger.bind(1, &.{.{ .seq = ha, .append = 5, .tokens = &ta }}, .{});
    const lb = try ledger.bind(1, &.{.{ .seq = hb, .append = 2, .tokens = &tb }}, .{});

    const va = ledger.leaseView(la.id).?;
    const vb = ledger.leaseView(lb.id).?;
    try std.testing.expect(va.block_tables.ptr != vb.block_tables.ptr);
    try std.testing.expect(va.slot_mapping.ptr != vb.slot_mapping.ptr);
    try std.testing.expect(va.seq_lens.ptr != vb.seq_lens.ptr);
    try std.testing.expectEqual(@as(u32, 2), va.max_pages);
    try std.testing.expectEqual(@as(u32, 1), vb.max_pages);

    // Completing la early leaves lb's tables untouched and valid.
    try ledger.complete(la, .ok);
    const vb_after = ledger.leaseView(lb.id).?;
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
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
        .contiguous_mode = true,
    });
    defer ledger.deinit();

    const h = try ledger.open();
    const t5 = [_]i32{ 1, 2, 3, 4, 5 };
    const l1 = try ledger.bind(1, &.{.{ .seq = h, .append = 5, .tokens = &t5 }}, .{});
    const pid = (try ledger.seqPages(h))[0];
    try std.testing.expectEqual(@as(u32, 1), try ledger.pagePins(pid));

    // Area 6 Rule 1: a second writing bind while `l1` is non-terminal is refused with ActiveLease.
    const t4 = [_]i32{ 6, 7, 8, 9 };
    try std.testing.expectError(kv.Error.ActiveLease, ledger.bind(1, &.{.{ .seq = h, .append = 4, .tokens = &t4 }}, .{}));

    try ledger.complete(l1, .ok);
    try std.testing.expectEqual(@as(u32, 0), try ledger.pagePins(pid));

    // Appending 4 more exceeds contiguous capacity 8 -> refused without mutating state.
    try std.testing.expectError(kv.Error.SequenceTooLong, ledger.bind(1, &.{.{ .seq = h, .append = 4, .tokens = &t4 }}, .{}));

    // Appending 3 more fits capacity 8 in the same single page.
    const t3 = [_]i32{ 6, 7, 8 };
    const l2 = try ledger.bind(1, &.{.{ .seq = h, .append = 3, .tokens = &t3 }}, .{});
    try std.testing.expectEqual(@as(usize, 1), (try ledger.seqPages(h)).len);
    try std.testing.expectEqual(@as(u32, 1), try ledger.pagePins(pid));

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
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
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
    const vc = ledger.leaseView(lb_cancel.id).?;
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
    const vok = ledger.leaseView(lb_ok.id).?;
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
        const vc2 = ledger.leaseView(l_cancel.id).?;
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
        const dst = ledger.leaseView(lb2.id).?.cow_copies[0].dst_page;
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
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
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
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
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
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    // Case 1: Area 6 Rule 1 refuses overlapping writer (`Error.ActiveLease`); read-only `l2`
    // completing OK before writer `l1` fails keeps len at 0 and poisons sequence to `.failed`.
    {
        const h = try ledger.open();
        const t1 = [_]i32{ 1, 2 };
        const t2 = [_]i32{ 3, 4 };
        const l1 = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t1 }}, .{});
        try std.testing.expectError(kv.Error.ActiveLease, ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t2 }}, .{}));
        const l2 = try ledger.bind(1, &.{.{ .seq = h, .append = 0 }}, .{});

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

    // Case 2: trailing reader `l2` completes OK before writer `l1` completes OK -> len advances
    // only once `l1` completes, then next writer `l3` is admitted and advances len cleanly.
    {
        const h = try ledger.open();
        const t1 = [_]i32{ 10, 20 };
        const t2 = [_]i32{ 30, 40 };
        const l1 = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t1 }}, .{});
        const l2 = try ledger.bind(1, &.{.{ .seq = h, .append = 0 }}, .{});

        try ledger.complete(l2, .ok);
        try std.testing.expectEqual(@as(u32, 0), try ledger.seqLen(h));
        try ledger.complete(l1, .ok);
        try std.testing.expectEqual(@as(u32, 2), try ledger.seqLen(h));
        const l3 = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t2 }}, .{});
        try ledger.complete(l3, .ok);
        try std.testing.expectEqual(@as(u32, 4), try ledger.seqLen(h));
        try std.testing.expectEqualSlices(i32, &.{ 10, 20, 30, 40 }, try ledger.seqTokens(h));
        _ = try ledger.end(h, 0, null);
    }

    // Case 3: `.cancelled` on a NON-TAIL writing lease poisons the sequence to `.failed` so later lease adds nothing.
    {
        const h = try ledger.open();
        const t1 = [_]i32{ 1, 2 };
        const l1 = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t1 }}, .{});
        const l2 = try ledger.bind(1, &.{.{ .seq = h, .append = 0 }}, .{});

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
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
    });
    defer ledger.deinit();

    const h = try ledger.open();
    const t2 = [_]i32{ 1, 2 };
    const lid = try ledger.bind(1, &.{.{ .seq = h, .append = 2, .tokens = &t2 }}, .{});

    // Rogue thread gets WrongThread on EVERY mutating operation AND cannot steal ownership via claim/release.
    const RogueCtx = struct {
        ledger: *kv.Ledger,
        h: kv.SeqHandle,
        lid: kv.LeaseToken,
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
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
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
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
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
        .bytes_per_page = 4096,
        .state_kinds = .attention_only,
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
    const vr = ledger.leaseView(l_rep.id).?;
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
        var oom_l = try kv.Ledger.init(fa.allocator(), .{ .max_slots = 4, .num_pages = 8, .page_size = 4, .bytes_per_page = 4096, .state_kinds = .attention_only });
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
        var oom_l = try kv.Ledger.init(fa.allocator(), .{ .max_slots = 4, .num_pages = 8, .page_size = 4, .bytes_per_page = 4096, .state_kinds = .attention_only });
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

test "kv ledger #225 P2: LeaseToken capability and abandonFaulted quarantine" {
    const kv = qs.kv;

    // 1. Active leases across live writing (with COW), live read-only, ending (draining), and idle seq.
    {
        var ledger = try kv.Ledger.init(std.testing.allocator, .{
            .max_slots = 6,
            .num_pages = 10,
            .page_size = 4,
            .bytes_per_page = 4096,
            .state_kinds = .attention_only,
        });
        defer ledger.deinit();

        try std.testing.expect(!ledger.isFaulted());

        // Seed a committed radix page `radix_pid` shared via prefix attach.
        const h_seed = try ledger.open();
        const t_seed = [_]i32{ 1, 2, 3, 4 };
        const tok_seed = try ledger.bind(1, &.{.{ .seq = h_seed, .append = 4, .tokens = &t_seed }}, .{});
        try std.testing.expect(tok_seed.isValid());
        try std.testing.expect(tok_seed.eql(tok_seed));
        try ledger.complete(tok_seed, .ok);
        var donated: [1]u32 = undefined;
        const end_seed = try ledger.end(h_seed, 4, &donated);
        try std.testing.expectEqual(@as(u32, 1), end_seed.donated_pages);
        const radix_pid = donated[0];

        // h_live_write attaches radix_pid, rewinds mid-page to trigger COW + tail allocation.
        const h_live_write = try ledger.open();
        try std.testing.expectEqual(@as(u32, 4), try ledger.attachPrefix(h_live_write, &donated, &t_seed));
        _ = try ledger.rewind(h_live_write, 2);

        // h_ending opens with 1 page, then enters `.ending` while tok1 pins it.
        const h_ending = try ledger.open();
        const t_end_init = [_]i32{ 10, 11, 12, 13 };
        const tok_end_init = try ledger.bind(1, &.{.{ .seq = h_ending, .append = 4, .tokens = &t_end_init }}, .{});
        try ledger.complete(tok_end_init, .ok);
        const ending_pid = (try ledger.seqPages(h_ending))[0];

        // h_live_ro has 1 committed page, bound read-only by tok2.
        const h_live_ro = try ledger.open();
        const t_ro_init = [_]i32{ 20, 21, 22, 23 };
        const tok_ro_init = try ledger.bind(1, &.{.{ .seq = h_live_ro, .append = 4, .tokens = &t_ro_init }}, .{});
        try ledger.complete(tok_ro_init, .ok);
        const ro_pid = (try ledger.seqPages(h_live_ro))[0];

        // h_idle has 1 committed page and NO active lease.
        const h_idle = try ledger.open();
        const t_idle = [_]i32{ 30, 31, 32, 33 };
        const tok_idle = try ledger.bind(1, &.{.{ .seq = h_idle, .append = 4, .tokens = &t_idle }}, .{});
        try ledger.complete(tok_idle, .ok);
        const idle_pid = (try ledger.seqPages(h_idle))[0];

        // h_empty has len == 0 and NO active lease, so post-fault attachPrefix proves the
        // `self.faulted` check (rather than `seq.len != 0`).
        const h_empty = try ledger.open();

        // Active lease 1: writing on h_live_write (COW off radix_pid + 1 tail page) and reading h_ending.
        const t_w = [_]i32{ 40, 41, 42, 43 };
        const tok1 = try ledger.bind(1, &.{
            .{ .seq = h_live_write, .append = 4, .tokens = &t_w },
            .{ .seq = h_ending, .append = 0 },
        }, .{});
        const v1 = ledger.leaseView(tok1.id).?;
        try std.testing.expectEqual(@as(usize, 1), v1.cow_copies.len);
        const cow_dst_pid = v1.cow_copies[0].dst_page;
        const tail_pid = (try ledger.seqPages(h_live_write))[1];

        // Transition h_ending to `.ending` mid-step (ending_pid becomes `.draining`, pinned by tok1).
        const er_end = try ledger.end(h_ending, 0, null);
        try std.testing.expect(!er_end.finalized);
        try std.testing.expectEqual(kv.SeqState.ending, try ledger.seqState(h_ending));
        try std.testing.expectEqual(kv.PageState.draining, try ledger.pageState(ending_pid));

        // Active lease 2: read-only on h_live_ro.
        const tok2 = try ledger.bind(1, &.{.{ .seq = h_live_ro, .append = 0 }}, .{});
        try std.testing.expectEqual(@as(u32, 2), ledger.activeLeaseCount());

        // Rogue thread cannot fault the ledger (owner-thread enforced, zero mutation).
        const RogueFault = struct {
            l: *kv.Ledger,
            err: ?kv.Error = null,
            fn run(c: *@This()) void {
                if (c.l.abandonFaulted()) {} else |e| c.err = e;
            }
        };
        var rf: RogueFault = .{ .l = &ledger };
        const th = try std.Thread.spawn(.{}, RogueFault.run, .{&rf});
        th.join();
        try std.testing.expectEqual(kv.Error.WrongThread, rf.err.?);
        try std.testing.expect(!ledger.isFaulted());
        try std.testing.expectEqual(@as(u32, 2), ledger.activeLeaseCount());

        const free_before_fault = ledger.stats().free_pages;
        const pinned_before_fault = ledger.stats().pinned_pages;
        try std.testing.expectEqual(@as(u32, 5), pinned_before_fault); // radix_pid, cow_dst_pid, tail_pid, ending_pid, ro_pid

        // Owner thread abandons the faulted ledger.
        try ledger.abandonFaulted();
        try std.testing.expect(ledger.isFaulted());
        try std.testing.expectEqual(@as(u32, 0), ledger.activeLeaseCount());
        try std.testing.expect(ledger.leaseView(tok1.id) == null);
        try std.testing.expect(ledger.leaseView(tok2.id) == null);

        // Active-leased live sequences become `.failed`; `.ending` sequence finalized cleanly; idle seq untouched.
        try std.testing.expectEqual(kv.SeqState.failed, try ledger.seqState(h_live_write));
        try std.testing.expectEqual(@as(u32, 0), try ledger.seqOpenLeaseCount(h_live_write));
        try std.testing.expectEqual(try ledger.seqLen(h_live_write), try ledger.seqPendingLen(h_live_write));
        try std.testing.expectEqual(kv.SeqState.failed, try ledger.seqState(h_live_ro));
        try std.testing.expectEqual(@as(u32, 0), try ledger.seqOpenLeaseCount(h_live_ro));
        try std.testing.expectError(kv.Error.StaleHandle, ledger.seqState(h_ending));
        try std.testing.expectEqual(@as(u32, 0), ledger.stats().ending_slots);
        try std.testing.expectEqual(kv.SeqState.live, try ledger.seqState(h_idle));

        // Quarantined pages retain their pins and are NEVER returned to free_pages.
        try std.testing.expectEqual(free_before_fault, ledger.stats().free_pages);
        try std.testing.expectEqual(pinned_before_fault, ledger.stats().pinned_pages);
        try std.testing.expectEqual(ledger.stats().pinned_pages, ledger.statsAtomic().pinned_pages);
        try std.testing.expectEqual(@as(u32, 0), ledger.statsAtomic().active_leases);
        for ([_]u32{ radix_pid, cow_dst_pid, tail_pid, ending_pid, ro_pid }) |pid| {
            try std.testing.expect((try ledger.pagePins(pid)) > 0);
        }

        // Idempotent second abandonFaulted() is a no-op.
        try ledger.abandonFaulted();

        // Faulted ledger refuses all new work / donations with InvalidState.
        try std.testing.expectError(kv.Error.InvalidState, ledger.open());
        try std.testing.expectError(kv.Error.InvalidState, ledger.bindQueue(1));
        try std.testing.expectError(kv.Error.InvalidState, ledger.planBind(&.{.{ .seq = h_idle }}, .{}, null));
        try std.testing.expectError(kv.Error.InvalidState, ledger.bind(1, &.{.{ .seq = h_idle }}, .{}));
        try std.testing.expectError(kv.Error.InvalidState, ledger.rewind(h_idle, 0));
        try std.testing.expectError(kv.Error.InvalidState, ledger.attachPrefix(h_empty, &donated, &t_seed));
        var tmp_donated: [1]u32 = undefined;
        try std.testing.expectError(kv.Error.InvalidState, ledger.retainCommittedPages(h_idle, 4, &tmp_donated));
        try std.testing.expectError(kv.Error.InvalidState, ledger.retainRadixPage(radix_pid));
        try std.testing.expectError(kv.Error.InvalidState, ledger.end(h_idle, 4, &tmp_donated));

        // Late Step completions on previously issued tokens are idempotent no-ops (without unpinning),
        // while bogus/unissued tokens still fail with InvalidLease and rogue threads still fail with WrongThread.
        try ledger.complete(tok1, .ok);
        try ledger.complete(tok2, .failed);
        try ledger.complete(tok1, .cancelled);
        try std.testing.expectError(kv.Error.InvalidLease, ledger.complete(kv.LeaseToken.invalid, .ok));
        try std.testing.expectError(kv.Error.InvalidLease, ledger.complete(.{ .id = tok2.id + 1 }, .ok));
        const RogueComplete = struct {
            l: *kv.Ledger,
            tok: kv.LeaseToken,
            err: ?kv.Error = null,
            fn run(c: *@This()) void {
                if (c.l.complete(c.tok, .ok)) {} else |e| c.err = e;
            }
        };
        var rc: RogueComplete = .{ .l = &ledger, .tok = tok1 };
        const th2 = try std.Thread.spawn(.{}, RogueComplete.run, .{&rc});
        th2.join();
        try std.testing.expectEqual(kv.Error.WrongThread, rc.err.?);
        try std.testing.expectEqual(free_before_fault, ledger.stats().free_pages);
        try std.testing.expectEqual(pinned_before_fault, ledger.stats().pinned_pages);

        // Clean teardown after fault: pinned pages move to `.draining` (quarantined, NOT recycled),
        // idle unpinned page recycles, radix release quarantines radix_pid, close() & deinit() succeed leak-free.
        _ = try ledger.end(h_live_write, 0, null);
        _ = try ledger.end(h_live_ro, 0, null);
        try ledger.releaseRadixPage(radix_pid);
        try std.testing.expectEqual(free_before_fault, ledger.stats().free_pages);
        for ([_]u32{ radix_pid, cow_dst_pid, tail_pid, ending_pid, ro_pid }) |pid| {
            try std.testing.expectEqual(kv.PageState.draining, try ledger.pageState(pid));
            try std.testing.expect((try ledger.pagePins(pid)) > 0);
        }

        _ = try ledger.end(h_idle, 0, null);
        _ = try ledger.end(h_empty, 0, null);
        try std.testing.expectEqual(kv.PageState.free, try ledger.pageState(idle_pid));
        try std.testing.expectEqual(free_before_fault + 1, ledger.stats().free_pages);

        try ledger.close();
    }

    // 2. abandonFaulted() with zero active leases still faults the ledger cleanly.
    {
        var empty = try kv.Ledger.init(std.testing.allocator, .{
            .max_slots = 2,
            .num_pages = 2,
            .page_size = 4,
            .bytes_per_page = 4096,
            .state_kinds = .attention_only,
        });
        defer empty.deinit();

        try empty.abandonFaulted();
        try std.testing.expect(empty.isFaulted());
        try std.testing.expectError(kv.Error.InvalidState, empty.open());
        try empty.close();
    }
}

test "hal.KernelBundle: sourceFor precedence, preflight fail-loudly, prebuilt precise refusal, and compileBundle dispatch" {
    const empty_bundle: qs.KernelBundle = .{ .fn_name_z = "k_empty" };
    try std.testing.expect(empty_bundle.sourceFor(.metal) == null);
    try std.testing.expect(empty_bundle.sourceFor(.cuda) == null);
    try std.testing.expect(empty_bundle.sourceFor(.hip) == null);
    try std.testing.expect(empty_bundle.sourceFor(.rdna4_hsa) == null);
    try std.testing.expectError(qs.Error.UnsupportedOperation, empty_bundle.preflight(.metal));
    try std.testing.expectError(qs.Error.UnsupportedOperation, empty_bundle.preflight(.cuda));
    try std.testing.expectError(qs.Error.UnsupportedOperation, empty_bundle.preflight(.hip));
    try std.testing.expectError(qs.Error.UnsupportedOperation, empty_bundle.preflight(.rdna4_hsa));

    const zero_len_bundle: qs.KernelBundle = .{
        .fn_name_z = "k_zero",
        .metallib_binary = "",
        .ptx_source = "",
        .hip_source = "",
        .hsaco_binary = "",
    };
    try std.testing.expectError(qs.Error.PipelineCompileFailed, zero_len_bundle.preflight(.metal));
    try std.testing.expectError(qs.Error.PipelineCompileFailed, zero_len_bundle.preflight(.cuda));
    try std.testing.expectError(qs.Error.PipelineCompileFailed, zero_len_bundle.preflight(.hip));
    try std.testing.expectError(qs.Error.PipelineCompileFailed, zero_len_bundle.preflight(.rdna4_hsa));

    // Prebuilt binaries take precedence over source when both are provided.
    const dual_bundle: qs.KernelBundle = .{
        .fn_name_z = "k_dual",
        .msl_source = "kernel void k_dual() {}",
        .metallib_binary = "MTLB_FAKE",
        .cuda_source = "extern \"C\" __global__ void k_dual() {}",
        .ptx_source = ".version 8.0\n",
        .hip_source = "extern \"C\" __global__ void k_dual() {}",
        .hsaco_binary = "\x7fELF",
    };
    try dual_bundle.preflight(.metal);
    try dual_bundle.preflight(.cuda);
    try dual_bundle.preflight(.hip);
    try dual_bundle.preflight(.rdna4_hsa);

    const m_sel = dual_bundle.sourceFor(.metal).?;
    try std.testing.expectEqual(qs.KernelLanguage.metallib, m_sel.lang);
    try std.testing.expectEqualStrings("MTLB_FAKE", m_sel.src);

    const c_sel = dual_bundle.sourceFor(.cuda).?;
    try std.testing.expectEqual(qs.KernelLanguage.ptx, c_sel.lang);
    try std.testing.expectEqualStrings(".version 8.0\n", c_sel.src);

    const h_sel = dual_bundle.sourceFor(.hip).?;
    try std.testing.expectEqual(qs.KernelLanguage.hip_c, h_sel.lang);

    const r_sel = dual_bundle.sourceFor(.rdna4_hsa).?;
    try std.testing.expectEqual(qs.KernelLanguage.hsaco, r_sel.lang);
    try std.testing.expectEqualStrings("\x7fELF", r_sel.src);

    // Source fallback works when prebuilt binaries are absent.
    const src_only: qs.KernelBundle = .{
        .fn_name_z = "k_src",
        .msl_source = "kernel void k_src() {}",
        .cuda_source = "extern \"C\" __global__ void k_src() {}",
        .hip_source = "extern \"C\" __global__ void k_src() {}",
    };
    try std.testing.expectEqual(qs.KernelLanguage.msl, src_only.sourceFor(.metal).?.lang);
    try std.testing.expectEqual(qs.KernelLanguage.cuda_c, src_only.sourceFor(.cuda).?.lang);
    try std.testing.expectEqual(qs.KernelLanguage.hip_c, src_only.sourceFor(.rdna4_hsa).?.lang);

    // Device.compileBundle enforces preflight before calling the backend vtable.
    const Mock = struct {
        var compile_calls: usize = 0;
        var last_lang: ?qs.KernelLanguage = null;

        fn devInit(_: qs.backend.BackendConfig, _: *qs.DeviceInfo) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn noopRel(_: *anyopaque) void {}
        fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn bufAlloc(_: *anyopaque, _: usize, _: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            return qs.Error.UnsupportedOperation;
        }
        fn bufWrap(_: *anyopaque, _: *anyopaque, _: usize) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn bufRetain(_: *anyopaque) ?*anyopaque {
            return null;
        }
        fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) qs.Error!void {
            return qs.Error.UnsupportedOperation;
        }
        fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) qs.Error!void {
            return qs.Error.UnsupportedOperation;
        }
        fn kCompile(_: *anyopaque, lang: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            compile_calls += 1;
            last_lang = lang;
            return .{ .raw = @ptrFromInt(0x1234), .max_threads_per_block = 256, .warp_size = 32, .static_tg_memory_bytes = null };
        }
        fn evCreate(_: *anyopaque) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn evVal(_: *anyopaque) u64 {
            return 0;
        }
        fn evSig(_: *anyopaque, _: u64) void {}
        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdEv(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {
            return qs.Error.UnsupportedOperation;
        }
        fn encBegin(_: *anyopaque) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn encSetK(_: *anyopaque, _: *anyopaque) void {}
        fn encSetB(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
        fn encSetBy(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
        fn encSetS(_: *anyopaque, _: usize, _: u32) void {}
        fn encLaunch(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn cmdAddCompletedHandler(_: *anyopaque, _: qs.backend.CmdCompletedFn, _: ?*anyopaque) qs.Error!void {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdCommit(_: *anyopaque) qs.Error!void {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdWait(_: *anyopaque, _: u64) qs.Error!qs.backend.Timing {
            return .{};
        }
        fn lastErr() []const u8 {
            return "";
        }

        fn makeVTable(kind: qs.BackendKind) qs.backend.VTable {
            return .{
                .kind = kind,
                .deviceInitDefault = devInit,
                .deviceRelease = noopRel,
                .deviceArchName = null,
                .captureStart = null,
                .captureStop = null,
                .streamCreate = streamCreate,
                .streamRelease = noopRel,
                .residencyAdd = null,
                .residencyRemove = null,
                .residencyCommit = null,
                .bufferAlloc = bufAlloc,
                .bufferWrapHostNoCopy = bufWrap,
                .bufferRetain = bufRetain,
                .bufferRelease = noopRel,
                .copyH2D = copyH2D,
                .copyD2H = copyD2H,
                .kernelCompile = kCompile,
                .kernelCompileFc = null,
                .kernelRegisterPrecompiled = null,
                .kernelRuntimeCompileEntry = null,
                .kernelRelease = noopRel,
                .eventCreate = evCreate,
                .eventRelease = noopRel,
                .eventValue = evVal,
                .eventSignalCpu = evSig,
                .cmdBegin = cmdBegin,
                .cmdWaitEvent = cmdEv,
                .cmdSignalEvent = cmdEv,
                .cmdBeginCompute = encBegin,
                .cmdBeginComputeConcurrent = null,
                .encSetKernel = encSetK,
                .encSetBuffer = encSetB,
                .encSetBuffers = null,
                .encReplayBatch = null,
                .encSetBytes = encSetBy,
                .encSetSharedMem = encSetS,
                .encBarrier = noopRel,
                .encLaunchBlocks = encLaunch,
                .encLaunchThreads = encLaunch,
                .encEnd = noopRel,
                .cmdAddCompletedHandler = cmdAddCompletedHandler,
                .cmdCommitAsync = cmdCommit,
                .cmdWait = cmdWait,
                .cmdCommitAndWait = cmdWait,
                .cmdRelease = noopRel,
                .lastError = lastErr,
            };
        }
    };

    const cuda_vt = Mock.makeVTable(.cuda);
    const cuda_dev: qs.Device = .{
        .vt = &cuda_vt,
        .raw = @ptrFromInt(0x1000),
        .info = .{},
        .env = try qs.config.snapshot(),
    };

    Mock.compile_calls = 0;
    Mock.last_lang = null;
    try std.testing.expectError(qs.Error.UnsupportedOperation, cuda_dev.compileBundle(empty_bundle));
    try std.testing.expectError(qs.Error.PipelineCompileFailed, cuda_dev.compileBundle(zero_len_bundle));
    try std.testing.expectEqual(@as(usize, 0), Mock.compile_calls);

    var pso = try cuda_dev.compileBundle(dual_bundle);
    defer pso.deinit();
    try std.testing.expectEqual(@as(usize, 1), Mock.compile_calls);
    try std.testing.expectEqual(qs.KernelLanguage.ptx, Mock.last_lang.?);

    // Prebuilt binaries carry no caller math_mode (math mode is unknown): `.precise` is refused!
    var precise_dual = dual_bundle;
    precise_dual.math_mode = .precise;
    try std.testing.expectError(qs.Error.PipelineCompileFailed, precise_dual.preflight(.metal));
    try std.testing.expectError(qs.Error.PipelineCompileFailed, precise_dual.preflight(.cuda));
    try std.testing.expectError(qs.Error.PipelineCompileFailed, precise_dual.preflight(.rdna4_hsa));
    try std.testing.expectError(qs.Error.PipelineCompileFailed, cuda_dev.compileBundle(precise_dual));
    try std.testing.expectEqual(@as(usize, 1), Mock.compile_calls);

    const fake_dev: *anyopaque = @ptrFromInt(0x1000);
    try std.testing.expectError(
        qs.Error.PipelineCompileFailed,
        qs.backend.cuda.vtable.kernelCompile(fake_dev, .ptx, ".version 8.0\n", "k_ptx", .precise),
    );
    try std.testing.expectError(
        qs.Error.PipelineCompileFailed,
        qs.backend.metal.vtable.kernelCompile(fake_dev, .metallib, "MTLB_UNKNOWN", "k_mtl", .precise),
    );
}

test "D09 (#302 / #858): single-owner capability.naxEligible matches MLX rule (macOS 26.2+ and arch gen >= 17)" {
    const mk = struct {
        fn obs(os_major: u32, os_minor: u32, arch_name: []const u8) qs.qd_observe.QdObservation {
            var o: qs.qd_observe.QdObservation = .{
                .os_major = os_major,
                .os_minor = os_minor,
                .os_patch = 0,
                .has_unified_memory = 1,
                .supports_apple10 = 1,
                .os_at_least_macos_15 = if (os_major >= 15) 1 else 0,
                .os_at_least_macos_26 = if (os_major >= 26) 1 else 0,
                .os_at_least_macos_26_2 = if (os_major > 26 or (os_major == 26 and os_minor >= 2)) 1 else 0,
                .os_at_least_macos_27 = if (os_major >= 27) 1 else 0,
            };
            o.setName("Apple M5");
            o.setArchName(arch_name);
            return o;
        }
    }.obs;

    // Apple9 (M3/M4: g15/g16) MUST NOT enable NAX even on macOS 26.2+ (fixes #296 D09).
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 2, "applegpu_g15g")));
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 2, "applegpu_g15s")));
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 2, "applegpu_g15d")));
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 2, "applegpu_g16g")));
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 2, "applegpu_g16s")));
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 2, "applegpu_g16d")));

    // Apple7 (M1) and Apple8 (M2) MUST NOT enable NAX.
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 2, "applegpu_g13g")));
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 2, "applegpu_g14g")));

    // Apple10 (M5: g17) requires macOS 26.2+ (macOS 26.0/26.1 MUST NOT enable NAX).
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 0, "applegpu_g17g")));
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 1, "applegpu_g17g")));
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 1, "applegpu_g17s")));
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 1, "applegpu_g17d")));

    // Apple10+ (M5 base/Pro/Max/Ultra and future gen 18) on macOS 26.2+ enable NAX.
    try std.testing.expect(qs.capability.naxEligible(mk(26, 2, "applegpu_g17g")));
    try std.testing.expect(qs.capability.naxEligible(mk(26, 2, "applegpu_g17s")));
    try std.testing.expect(qs.capability.naxEligible(mk(26, 2, "applegpu_g17d")));
    try std.testing.expect(qs.capability.naxEligible(mk(27, 0, "applegpu_g17d")));
    try std.testing.expect(qs.capability.naxEligible(mk(26, 2, "applegpu_g18g")));

    // Phone suffix 'p' requires gen >= 18 (matches MLX device.cpp).
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 2, "applegpu_g17p")));
    try std.testing.expect(qs.capability.naxEligible(mk(26, 2, "applegpu_g18p")));
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 1, "applegpu_g18p")));

    // Missing or malformed architecture names fail closed.
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 2, "")));
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 2, "ab")));
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 2, "applegpu_unknown")));
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 2, "paravirtual")));
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 2, "999")));
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 2, "applegpu_g2?s")));
    try std.testing.expect(!qs.capability.naxEligible(mk(26, 2, "applegpu_g17")));
}

test "#858 single observer: metal.zig derives DeviceInfo from qd_observe.QdObservation via capability.zig" {
    const Row = struct {
        os_major: u32,
        os_minor: u32,
        name: []const u8,
        arch_name: []const u8,
        apple10: u8,
        apple9: u8,
        expected_nax: bool,
        expected_api: u32,
    };
    const rows = [_]Row{
        // M5 on macOS 26.1: Metal 4.0, NO NAX (kills legacy Metal 4 && Apple10 split).
        .{
            .os_major = 26,
            .os_minor = 1,
            .name = "Apple M5 Max",
            .arch_name = "applegpu_g17s",
            .apple10 = 1,
            .apple9 = 1,
            .expected_nax = false,
            .expected_api = 4 << 16,
        },
        // M5 on macOS 26.2: Metal 4.0, NAX enabled.
        .{
            .os_major = 26,
            .os_minor = 2,
            .name = "Apple M5 Max",
            .arch_name = "applegpu_g17s",
            .apple10 = 1,
            .apple9 = 1,
            .expected_nax = true,
            .expected_api = 4 << 16,
        },
        // M4 on macOS 26.2: Metal 4.0, NO NAX.
        .{
            .os_major = 26,
            .os_minor = 2,
            .name = "Apple M4 Max",
            .arch_name = "applegpu_g16s",
            .apple10 = 0,
            .apple9 = 1,
            .expected_nax = false,
            .expected_api = 4 << 16,
        },
    };

    for (rows) |row| {
        var obs: qs.qd_observe.QdObservation = .{
            .max_buffer_length = 64 * 1024 * 1024 * 1024,
            .recommended_working_set_size = 96 * 1024 * 1024 * 1024,
            .max_threadgroup_memory_length = 32 * 1024,
            .max_threads_per_threadgroup = 1024,
            .os_major = row.os_major,
            .os_minor = row.os_minor,
            .os_patch = 0,
            .has_unified_memory = 1,
            .supports_apple7 = 1,
            .supports_apple8 = 1,
            .supports_apple9 = row.apple9,
            .supports_apple10 = row.apple10,
            .supports_metal3 = 1,
            .os_at_least_macos_15 = if (row.os_major >= 15) 1 else 0,
            .os_at_least_macos_26 = if (row.os_major >= 26) 1 else 0,
            .os_at_least_macos_26_2 = if (row.os_major > 26 or (row.os_major == 26 and row.os_minor >= 2)) 1 else 0,
            .os_at_least_macos_27 = if (row.os_major >= 27) 1 else 0,
        };
        obs.setName(row.name);
        obs.setArchName(row.arch_name);

        const rt_info = qs.backend.metal.deviceInfoFromObservation(obs);
        try std.testing.expectEqual(row.expected_nax, rt_info.supportsNax());
        try std.testing.expectEqual(qs.capability.naxEligible(obs), rt_info.supportsNax());
        try std.testing.expectEqual(row.expected_api, rt_info.api_version);
        try std.testing.expectEqual(qs.capability.metalLanguageVersion(obs), rt_info.api_version);
        try std.testing.expectEqualStrings(row.name, rt_info.name());

        // #826 S1c F5: engine NAX eligibility and quickdevice NAX recipe selection share one owner.
        const os_ver_str = try std.fmt.allocPrint(std.testing.allocator, "{d}.{d}", .{ row.os_major, row.os_minor });
        defer std.testing.allocator.free(os_ver_str);
        var host_probe = try qs.quickdevice.probe.buildMacOsHostProbe(
            std.testing.allocator,
            row.name,
            16,
            96 * 1024 * 1024 * 1024,
            os_ver_str,
            .arm64,
            &.{obs},
        );
        defer host_probe.deinit(std.testing.allocator);
        try std.testing.expectEqual(rt_info.supportsNax(), host_probe.host_profile.hasProbedFeature("nax_int8"));
        try std.testing.expectEqual(rt_info.supportsNax(), host_probe.host_profile.hasProbedFeature("nax_bf16"));

        const nax_recipe_doc =
            \\recipe:
            \\  schema: 2
            \\target:
            \\  vendor: apple
            \\  endpoint: metal
            \\  gpu_family: apple10
            \\  required_features: [metal4, nax_int8, nax_bf16]
            \\
        ;
        var rset = try qs.quickdevice.recipes.loadRecipesFromBuffers(std.testing.allocator, &.{nax_recipe_doc}, null);
        defer rset.deinit(std.testing.allocator);
        var rsel = try qs.quickdevice.selectChain(std.testing.allocator, &rset, &host_probe.host_profile, "metal", null, null, null);
        defer rsel.deinit(std.testing.allocator);
        try std.testing.expectEqual(rt_info.supportsNax(), rsel.rule == .matched);
    }
}

test "Area 4 Slice B (#392 K01-K07): CommandBuffer full state-event table, zero backend calls on refusal" {
    const Counting = struct {
        var next_cmd_id: usize = 0x10000;
        var next_enc_id: usize = 0x20000;
        var calls: usize = 0;
        var wait_event_calls: usize = 0;
        var signal_event_calls: usize = 0;
        var begin_compute_calls: usize = 0;
        var begin_concurrent_calls: usize = 0;
        var set_kernel_calls: usize = 0;
        var set_buffer_calls: usize = 0;
        var set_bytes_calls: usize = 0;
        var set_shared_calls: usize = 0;
        var barrier_calls: usize = 0;
        var launch_blocks_calls: usize = 0;
        var launch_threads_calls: usize = 0;
        var enc_end_calls: usize = 0;
        var commit_async_calls: usize = 0;
        var wait_calls: usize = 0;
        var commit_wait_calls: usize = 0;
        var cmd_release_calls: usize = 0;
        var fail_begin_compute: bool = false;
        var fail_commit_async: bool = false;
        var fail_wait: bool = false;
        var fail_commit_wait: bool = false;
        var reuse_same_enc_ptr: bool = false;

        fn reset() void {
            calls = 0;
            wait_event_calls = 0;
            signal_event_calls = 0;
            begin_compute_calls = 0;
            begin_concurrent_calls = 0;
            set_kernel_calls = 0;
            set_buffer_calls = 0;
            set_bytes_calls = 0;
            set_shared_calls = 0;
            barrier_calls = 0;
            launch_blocks_calls = 0;
            launch_threads_calls = 0;
            enc_end_calls = 0;
            commit_async_calls = 0;
            wait_calls = 0;
            commit_wait_calls = 0;
            cmd_release_calls = 0;
            fail_begin_compute = false;
            fail_commit_async = false;
            fail_wait = false;
            fail_commit_wait = false;
            reuse_same_enc_ptr = false;
        }

        fn devInit(_: qs.backend.BackendConfig, _: *qs.DeviceInfo) qs.Error!*anyopaque {
            return @ptrFromInt(0x100);
        }
        fn noop1(_: *anyopaque) void {}
        fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x200);
        }
        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            return .{ .raw = @ptrFromInt(0x300), .host_ptr = null, .len = len, .domain = domain };
        }
        fn bufRetain(raw: *anyopaque) ?*anyopaque {
            return raw;
        }
        fn bufWrap(_: *anyopaque, _: *anyopaque, _: usize) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) qs.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) qs.Error!void {}
        fn kernCompile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: []const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            return .{ .raw = @ptrFromInt(0x400), .max_threads_per_block = 1024, .warp_size = 32, .static_tg_memory_bytes = null };
        }
        fn evCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x500);
        }
        fn evVal(_: *anyopaque) u64 {
            return 0;
        }
        fn evSig(_: *anyopaque, _: u64) void {}
        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            next_cmd_id += 0x10;
            return @ptrFromInt(next_cmd_id);
        }
        fn cmdWaitEv(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {
            calls += 1;
            wait_event_calls += 1;
        }
        fn cmdSigEv(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {
            calls += 1;
            signal_event_calls += 1;
        }
        fn cmdBeginCompute(_: *anyopaque) qs.Error!*anyopaque {
            calls += 1;
            begin_compute_calls += 1;
            if (fail_begin_compute) return qs.Error.EncoderBeginFailed;
            if (reuse_same_enc_ptr) return @ptrFromInt(0x20000);
            next_enc_id += 0x10;
            return @ptrFromInt(next_enc_id);
        }
        fn cmdBeginConcurrent(_: *anyopaque) qs.Error!*anyopaque {
            calls += 1;
            begin_concurrent_calls += 1;
            if (fail_begin_compute) return qs.Error.EncoderBeginFailed;
            if (reuse_same_enc_ptr) return @ptrFromInt(0x20000);
            next_enc_id += 0x10;
            return @ptrFromInt(next_enc_id);
        }
        fn encSetKernel(_: *anyopaque, _: *anyopaque) void {
            calls += 1;
            set_kernel_calls += 1;
        }
        fn encSetBuffer(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {
            calls += 1;
            set_buffer_calls += 1;
        }
        fn encSetBuffers(_: *anyopaque, _: [*]const *anyopaque, _: [*]const usize, _: u32, _: u32) qs.Error!void {
            calls += 1;
            set_buffer_calls += 1;
        }
        fn encReplayBatch(
            _: *anyopaque,
            _: [*]const qs.backend.ReplayCmd,
            _: u32,
            _: [*]const qs.backend.ReplayBind,
            _: u32,
            _: ?[*]const u8,
            _: usize,
            _: ?[*]const qs.backend.ReplayPatchTensor,
            _: u32,
            _: u8,
        ) qs.Error!void {
            calls += 1;
        }
        fn encSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {
            calls += 1;
            set_bytes_calls += 1;
        }
        fn encSetShared(_: *anyopaque, _: usize, _: u32) void {
            calls += 1;
            set_shared_calls += 1;
        }
        fn encBarrier(_: *anyopaque) void {
            calls += 1;
            barrier_calls += 1;
        }
        fn encLaunchBlocks(_: *anyopaque, _: [3]u32, _: [3]u32) void {
            calls += 1;
            launch_blocks_calls += 1;
        }
        fn encLaunchThreads(_: *anyopaque, _: [3]u32, _: [3]u32) void {
            calls += 1;
            launch_threads_calls += 1;
        }
        fn encEnd(_: *anyopaque) void {
            calls += 1;
            enc_end_calls += 1;
        }
        var pending_fn: ?qs.backend.CmdCompletedFn = null;
        var pending_ctx: ?*anyopaque = null;
        fn cmdAddCompletedHandler(_: *anyopaque, f: qs.backend.CmdCompletedFn, ctx: ?*anyopaque) qs.Error!void {
            pending_fn = f;
            pending_ctx = ctx;
        }
        fn cmdCommitAsync(_: *anyopaque) qs.Error!void {
            calls += 1;
            commit_async_calls += 1;
            if (fail_commit_async) {
                pending_fn = null;
                return qs.Error.CommandBufferCommitFailed;
            }
            if (pending_fn) |f| {
                const c = pending_ctx;
                pending_fn = null;
                f(c, 0);
            }
        }
        fn cmdWait(_: *anyopaque, _: u64) qs.Error!qs.GpuTiming {
            calls += 1;
            wait_calls += 1;
            if (fail_wait) return qs.Error.CommandBufferExecutionFailed;
            return .{};
        }
        fn cmdCommitAndWait(_: *anyopaque, _: u64) qs.Error!qs.GpuTiming {
            calls += 1;
            commit_wait_calls += 1;
            if (fail_commit_wait) return qs.Error.CommandBufferExecutionFailed;
            return .{};
        }
        fn cmdRelease(_: *anyopaque) void {
            calls += 1;
            cmd_release_calls += 1;
        }
        fn lastErr() []const u8 {
            return "";
        }

        const vt: qs.backend.VTable = .{
            .kind = .metal,
            .deviceInitDefault = devInit,
            .deviceRelease = noop1,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = streamCreate,
            .streamRelease = noop1,
            .residencyAdd = null,
            .residencyRemove = null,
            .residencyCommit = null,
            .bufferAlloc = bufAlloc,
            .bufferWrapHostNoCopy = bufWrap,
            .bufferRetain = bufRetain,
            .bufferRelease = noop1,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .kernelCompile = kernCompile,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = noop1,
            .eventCreate = evCreate,
            .eventRelease = noop1,
            .eventValue = evVal,
            .eventSignalCpu = evSig,
            .cmdBegin = cmdBegin,
            .cmdWaitEvent = cmdWaitEv,
            .cmdSignalEvent = cmdSigEv,
            .cmdBeginCompute = cmdBeginCompute,
            .cmdBeginComputeConcurrent = cmdBeginConcurrent,
            .encSetKernel = encSetKernel,
            .encSetBuffer = encSetBuffer,
            .encSetBuffers = encSetBuffers,
            .encReplayBatch = encReplayBatch,
            .encSetBytes = encSetBytes,
            .encSetSharedMem = encSetShared,
            .encBarrier = encBarrier,
            .encLaunchBlocks = encLaunchBlocks,
            .encLaunchThreads = encLaunchThreads,
            .encEnd = encEnd,
            .cmdAddCompletedHandler = cmdAddCompletedHandler,
            .cmdCommitAsync = cmdCommitAsync,
            .cmdWait = cmdWait,
            .cmdCommitAndWait = cmdCommitAndWait,
            .cmdRelease = cmdRelease,
            .lastError = lastErr,
        };
    };

    const stream: qs.Stream = .{ .vt = &Counting.vt, .raw = @ptrFromInt(0x200) };
    const ev: qs.Event = .{ .vt = &Counting.vt, .raw = @ptrFromInt(0x500), .owned = false };
    const pso: qs.Pipeline = .{ .vt = &Counting.vt, .raw = @ptrFromInt(0x400), .max_tg_threads = 1024, .simd_width = 32, .static_tg_memory_bytes = null, .math_mode = .fast };
    const dummy_buf: *anyopaque = @ptrFromInt(0x300);
    var scalar: u32 = 7;
    const dummy_tensor = try qs.Tensor.initContiguous(dummy_buf, 0, null, &.{4}, .float32);

    // 1. RECORDING state: wait refused (K01), events allowed, release works cleanly.
    {
        Counting.reset();
        var cb = try qs.CommandBuffer.begin(stream, false);
        try std.testing.expectEqual(qs.encoder.Phase.recording, cb.phase().?);
        try std.testing.expectError(qs.Error.CommandBufferExecutionFailed, cb.wait());
        try std.testing.expectEqual(@as(usize, 0), Counting.calls);

        try cb.waitSharedEvent(ev, 1);
        try cb.signalSharedEvent(ev, 2);
        try std.testing.expectEqual(@as(usize, 1), Counting.wait_event_calls);
        try std.testing.expectEqual(@as(usize, 1), Counting.signal_event_calls);

        // Recording -> release transitions to done with 1 cmdRelease and 0 encEnd.
        cb.release();
        try std.testing.expectEqual(@as(usize, 1), Counting.cmd_release_calls);
        try std.testing.expectEqual(@as(usize, 0), Counting.enc_end_calls);
        try std.testing.expect(cb.phase() == null);
        // Second release on done is a no-op.
        cb.release();
        try std.testing.expectEqual(@as(usize, 1), Counting.cmd_release_calls);
    }

    // 2. ENCODING state: K03 (second encoder), K04 (commit while encoding), K05 (dispatch w/o pipeline),
    //    events refused, wait refused, and release while encoding ends encoder BEFORE cmdRelease.
    {
        Counting.reset();
        var cb = try qs.CommandBuffer.begin(stream, false);
        var enc = try cb.beginCompute();
        try std.testing.expectEqual(qs.encoder.Phase.encoding, cb.phase().?);
        const before = Counting.calls;

        // Refused events / transitions MUST make 0 backend calls.
        try std.testing.expectError(qs.Error.EncoderBeginFailed, cb.waitSharedEvent(ev, 1));
        try std.testing.expectError(qs.Error.EncoderBeginFailed, cb.signalSharedEvent(ev, 1));
        try std.testing.expectError(qs.Error.EncoderBeginFailed, cb.beginCompute());
        try std.testing.expectError(qs.Error.EncoderBeginFailed, cb.beginComputeConcurrent());
        try std.testing.expectError(qs.Error.CommandBufferCommitFailed, cb.commitAsync());
        try std.testing.expectError(qs.Error.CommandBufferCommitFailed, cb.commitAndWait());
        try std.testing.expectError(qs.Error.CommandBufferExecutionFailed, cb.wait());
        // K05: dispatch before setPipeline -> FunctionNotFound with 0 backend calls.
        const tt = qs.op_contract.mintTestTicket();
        try std.testing.expectError(qs.Error.FunctionNotFound, enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
        try std.testing.expectError(qs.Error.FunctionNotFound, enc.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
        try std.testing.expectEqual(before, Counting.calls);

        // Valid encoder ops succeed.
        try enc.bindPipeline(tt, pso);
        try enc.setBuffer(dummy_buf, 0, 0);
        try enc.setBytes(@ptrCast(&scalar), @sizeOf(u32), 1);
        try enc.setTensor(dummy_tensor, 2);
        try enc.setTensorReadOnly(dummy_tensor, 3);
        try enc.setThreadgroupMemory(256, 0);
        enc.memoryBarrierBuffers();
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        try enc.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        try std.testing.expectEqual(@as(usize, 1), Counting.launch_blocks_calls);
        try std.testing.expectEqual(@as(usize, 1), Counting.launch_threads_calls);

        // Release while encoding ends the encoder first, then releases the command buffer.
        cb.release();
        try std.testing.expectEqual(@as(usize, 1), Counting.enc_end_calls);
        try std.testing.expectEqual(@as(usize, 1), Counting.cmd_release_calls);

        // Stale encoder handle after cb.release() is refused with UnsupportedOperation (0 backend calls).
        const after_rel = Counting.calls;
        try std.testing.expectError(qs.Error.UnsupportedOperation, enc.setBuffer(dummy_buf, 0, 0));
        try std.testing.expectError(qs.Error.UnsupportedOperation, enc.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
        try enc.bindPipeline(tt, pso);
        try std.testing.expectError(qs.Error.UnsupportedOperation, enc.setThreadgroupMemory(64, 0));
        enc.memoryBarrierBuffers();
        enc.end();
        try std.testing.expectEqual(after_rel, Counting.calls);
    }

    // 3. COMMITTED state: K02 (second commit), events/encoder/commitAndWait refused; wait -> done.
    {
        Counting.reset();
        const tt = qs.op_contract.mintTestTicket();
        var cb = try qs.CommandBuffer.begin(stream, false);
        var enc = try cb.beginComputeConcurrent();
        var enc_copy = enc; // kept before enc.end()
        enc.end();
        try std.testing.expectEqual(qs.encoder.Phase.recording, cb.phase().?);

        // Encoder copy used after end() in recording state -> EncoderBeginFailed (0 backend calls).
        const before_rec = Counting.calls;
        try std.testing.expectError(qs.Error.EncoderBeginFailed, enc_copy.setBuffer(dummy_buf, 0, 0));
        try std.testing.expectError(qs.Error.EncoderBeginFailed, enc_copy.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
        try enc_copy.bindPipeline(tt, pso);
        enc_copy.end();
        try std.testing.expectEqual(before_rec, Counting.calls);

        try cb.commitAsync();
        try std.testing.expectEqual(qs.encoder.Phase.committed, cb.phase().?);
        const before_comm = Counting.calls;
        try std.testing.expectError(qs.Error.CommandBufferCommitFailed, cb.waitSharedEvent(ev, 1));
        try std.testing.expectError(qs.Error.CommandBufferCommitFailed, cb.signalSharedEvent(ev, 1));
        try std.testing.expectError(qs.Error.EncoderBeginFailed, cb.beginCompute());
        try std.testing.expectError(qs.Error.EncoderBeginFailed, cb.beginComputeConcurrent());
        try std.testing.expectError(qs.Error.CommandBufferCommitFailed, cb.commitAsync());
        try std.testing.expectError(qs.Error.CommandBufferCommitFailed, cb.commitAndWait());
        try std.testing.expectEqual(before_comm, Counting.calls);

        // Wait transitions committed -> done.
        _ = try cb.wait();
        try std.testing.expectEqual(@as(usize, 1), Counting.wait_calls);
        try std.testing.expect(cb.raw == null);
        try std.testing.expect(cb.phase() == null);

        // Calls on done (raw == null) refused with 0 backend calls.
        const after_done = Counting.calls;
        try std.testing.expectError(qs.Error.CommandBufferBeginFailed, cb.waitSharedEvent(ev, 1));
        try std.testing.expectError(qs.Error.CommandBufferBeginFailed, cb.beginCompute());
        try std.testing.expectError(qs.Error.CommandBufferCommitFailed, cb.commitAsync());
        try std.testing.expectError(qs.Error.CommandBufferCommitFailed, cb.commitAndWait());
        try std.testing.expectError(qs.Error.CommandBufferExecutionFailed, cb.wait());
        cb.release();
        try std.testing.expectEqual(after_done, Counting.calls);
    }

    // 4. Stale copy across CmdState slot reuse (Change 7) AND stale encoder across same-CB enc_raw reuse.
    {
        Counting.reset();
        Counting.reuse_same_enc_ptr = true;

        // Same-CB encoder Handle check (mirrors CUDA where enc_raw == cmd_raw) + pipe_keep killer:
        // setPipeline on enc1 -> end() MUST clear pipeline_set so enc2 without setPipeline returns FunctionNotFound.
        const tt = qs.op_contract.mintTestTicket();
        var cb_seq = try qs.CommandBuffer.begin(stream, false);
        var enc1 = try cb_seq.beginCompute();
        var stale_enc1 = enc1;
        try enc1.bindPipeline(tt, pso);
        try enc1.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        enc1.end();
        var enc2 = try cb_seq.beginCompute();
        try std.testing.expect(!stale_enc1.enc_handle.eql(enc2.enc_handle));
        const before_seq = Counting.calls;
        try std.testing.expectError(qs.Error.EncoderBeginFailed, stale_enc1.setBuffer(dummy_buf, 0, 0));
        try std.testing.expectError(qs.Error.EncoderBeginFailed, stale_enc1.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
        try stale_enc1.bindPipeline(tt, pso);
        stale_enc1.end();
        // Kills mutant `pipe_keep`: end() cleared pipeline_set, so enc2 without setPipeline MUST fail K05 with 0 calls.
        try std.testing.expectError(qs.Error.FunctionNotFound, enc2.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
        try std.testing.expectError(qs.Error.FunctionNotFound, enc2.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
        try std.testing.expectEqual(before_seq, Counting.calls);
        enc2.end();
        cb_seq.release();

        // Cross-CB slot reuse: stale cb_old and enc_old MUST be refused after cb_new reuses the slot.
        Counting.reset();
        var cb_old = try qs.CommandBuffer.begin(stream, false);
        const cb_old_copy = cb_old;
        var enc_old = try cb_old.beginCompute();
        const enc_old_copy = enc_old;
        enc_old.end();
        _ = try cb_old.commitAndWait();

        var cb_new = try qs.CommandBuffer.begin(stream, false);
        defer cb_new.release();
        try std.testing.expectEqual(cb_old_copy.handle.slot, cb_new.handle.slot);
        try std.testing.expect(cb_old_copy.handle.generation != cb_new.handle.generation);
        var enc_new = try cb_new.beginCompute();
        defer enc_new.end();

        const before_stale = Counting.calls;
        var cb_old_mut = cb_old_copy;
        var enc_old_mut = enc_old_copy;
        try std.testing.expectError(qs.Error.UnsupportedOperation, cb_old_mut.commitAsync());
        try std.testing.expectError(qs.Error.UnsupportedOperation, cb_old_mut.wait());
        try std.testing.expectError(qs.Error.UnsupportedOperation, cb_old_mut.beginCompute());
        try std.testing.expectError(qs.Error.UnsupportedOperation, enc_old_mut.setBuffer(dummy_buf, 0, 0));
        try std.testing.expectError(qs.Error.UnsupportedOperation, enc_old_mut.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
        try enc_old_mut.bindPipeline(tt, pso);
        enc_old_mut.end();
        cb_old_mut.release();
        try std.testing.expectEqual(before_stale, Counting.calls);
        // cb_new is completely unaffected (still encoding, pipeline_set still false).
        try std.testing.expectEqual(qs.encoder.Phase.encoding, cb_new.phase().?);
        try std.testing.expectError(qs.Error.FunctionNotFound, enc_new.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
    }

    // 5. Moved-from copy (R2-5): take() and legacy raw=null move both make errdefer release() a no-op.
    {
        Counting.reset();
        var cb_a = try qs.CommandBuffer.begin(stream, false);
        try cb_a.commitAsync();
        var cb_moved = cb_a.take();
        try std.testing.expect(cb_a.raw == null);
        try std.testing.expect(!cb_a.handle.isValid());
        const before_rel = Counting.calls;
        cb_a.release(); // moved-from errdefer -> no-op
        try std.testing.expectEqual(before_rel, Counting.calls);
        try std.testing.expectEqual(qs.encoder.Phase.committed, cb_moved.phase().?);
        _ = try cb_moved.wait();

        // Legacy partial move (only raw = null, like mlx.zig:1204) also keeps moved handle alive.
        Counting.reset();
        var cb_b = try qs.CommandBuffer.begin(stream, false);
        try cb_b.commitAsync();
        var cb_b_moved = cb_b;
        cb_b.raw = null; // intentionally leave cb_b.handle intact
        const before_leg = Counting.calls;
        cb_b.release();
        try std.testing.expectEqual(before_leg, Counting.calls);
        try std.testing.expectEqual(qs.encoder.Phase.committed, cb_b_moved.phase().?);
        _ = try cb_b_moved.wait();
    }

    // 6. Failed backend calls (R2-5):
    //    - beginCompute failure stays recording;
    //    - commitAsync post-promotion failure retires CmdState & releases once (never stays committed);
    //    - commitAndWait / wait failure moves to done (stale copy refused).
    {
        Counting.reset();
        Counting.fail_begin_compute = true;
        var cb = try qs.CommandBuffer.begin(stream, false);
        try std.testing.expectError(qs.Error.EncoderBeginFailed, cb.beginCompute());
        try std.testing.expectEqual(qs.encoder.Phase.recording, cb.phase().?);
        Counting.fail_begin_compute = false;

        Counting.fail_commit_async = true;
        try std.testing.expectError(qs.Error.CommandBufferCommitFailed, cb.commitAsync());
        try std.testing.expectEqual(@as(?qs.encoder.Phase, null), cb.phase());
        try std.testing.expectEqual(@as(usize, 1), Counting.cmd_release_calls);
        const before_dup = Counting.calls;
        try std.testing.expectError(qs.Error.UnsupportedOperation, cb.commitAsync());
        try std.testing.expectError(qs.Error.UnsupportedOperation, cb.wait());
        try std.testing.expectEqual(before_dup, Counting.calls);
        cb.release();
        try std.testing.expectEqual(@as(usize, 1), Counting.cmd_release_calls);

        Counting.reset();
        Counting.fail_wait = true;
        var cb_w = try qs.CommandBuffer.begin(stream, false);
        const cb_w_copy = cb_w;
        try cb_w.commitAsync();
        try std.testing.expectError(qs.Error.CommandBufferExecutionFailed, cb_w.wait());
        try std.testing.expect(cb_w.raw == null);
        try std.testing.expectError(qs.Error.UnsupportedOperation, cb_w_copy.commitAsync());

        Counting.reset();
        Counting.fail_wait = true;
        var cb_cw = try qs.CommandBuffer.begin(stream, false);
        const cb_cw_copy = cb_cw;
        try std.testing.expectError(qs.Error.CommandBufferExecutionFailed, cb_cw.commitAndWait());
        try std.testing.expect(cb_cw.raw == null);
        try std.testing.expectError(qs.Error.UnsupportedOperation, cb_cw_copy.commitAsync());
    }

    // 7. Recorder-only Encoder (`raw == null`, `recorder != null`) keeps recording behavior with 0 backend calls,
    //    and ReplayGraph.replayWithMode refuses ended/stale live Encoders before any backend call (Blocking 1).
    {
        Counting.reset();
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        const tt = qs.op_contract.mintTestTicket();
        var rec_enc: qs.Encoder = .{ .vt = &Counting.vt, .raw = null };
        try rec_enc.attachRecorder(&graph);
        try rec_enc.bindPipeline(tt, pso);
        const rec_t = try qs.Tensor.initContiguous(dummy_buf, 0, null, &.{4}, .float32);
        try rec_enc.setTensor(rec_t, 0);
        try rec_enc.launchThreadgroups(tt, .{ 2, 1, 1 }, .{ 32, 1, 1 });
        rec_enc.end();
        try std.testing.expectEqual(@as(usize, 0), Counting.calls);
        try std.testing.expectEqual(@as(usize, 1), graph.cmds.items.len);

        // Replay into ended Encoder copy (unbaked AND baked) -> EncoderBeginFailed, 0 backend calls.
        var cb_rep = try qs.CommandBuffer.begin(stream, false);
        var enc_rep = try cb_rep.beginCompute();
        var enc_ended_copy = enc_rep;
        enc_rep.end();

        const before_unbaked = Counting.calls;
        try std.testing.expectError(qs.Error.EncoderBeginFailed, graph.replay(&enc_ended_copy, &.{}));
        try std.testing.expectEqual(before_unbaked, Counting.calls);

        try graph.bakeReplayBatch();
        try std.testing.expect(graph.baked_valid);
        try std.testing.expectError(qs.Error.EncoderBeginFailed, graph.replay(&enc_ended_copy, &.{}));
        try std.testing.expectEqual(before_unbaked, Counting.calls);

        // Release CB -> stale Encoder copy returns UnsupportedOperation with 0 backend calls.
        cb_rep.release();
        const before_stale_rep = Counting.calls;
        try std.testing.expectError(qs.Error.UnsupportedOperation, graph.replay(&enc_ended_copy, &.{}));
        try std.testing.expectEqual(before_stale_rep, Counting.calls);
    }

    // 8. K06 / D4: llm.Step has no `phase` field and delegates lifecycle to CommandBuffer;
    //    double deinit restores scratch ArenaMark only once.
    {
        comptime {
            if (@hasField(qs.llm.Step, "phase")) {
                @compileError("llm.Step.phase must be deleted (Area 4 Slice B D4/K06)");
            }
        }
        Counting.reset();
        var prof_k: qs.quickdevice.DeviceProfile = .{};
        defer prof_k.deinit(std.testing.allocator);
        try prof_k.setField(std.testing.allocator, .page_size, 16384, .host);
        try prof_k.setField(std.testing.allocator, .max_buffer_bytes, 64 * 1024 * 1024, .host);
        try prof_k.setField(std.testing.allocator, .recommended_working_set_bytes, 128 * 1024 * 1024, .host);
        const facts_k = try qs.device_facts.initForTest(&prof_k);
        defer qs.device_facts.deinitForTest(facts_k);
        const step_hc = try qs.HoldContext.createForQueue(stream.raw, stream.vt.residencyAdd, stream.vt.residencyRemove, stream.vt.residencyCommit, &facts_k.ledger);
        defer step_hc.destroy();
        var ctx = qs.Context{
            .allocator = std.testing.allocator,
            .dev = .{ .vt = &Counting.vt, .raw = @ptrFromInt(0x100), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = facts_k },
            .queue = stream,
            .pipelines = qs.device.PipelineCache.init(std.testing.allocator),
            .wraps = qs.buffer.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &Counting.vt, step_hc),
            .hold_ctx = step_hc,
        };
        defer ctx.pipelines.deinit();
        defer ctx.wraps.deinit();

        var scratch = try ctx.createArena(4096);
        defer scratch.deinit();
        _ = try scratch.allocTensor(&.{4}, .float32);
        const used_before = scratch.used();

        var step = try qs.llm.Step.begin(&ctx, &scratch);
        try std.testing.expectEqual(qs.encoder.Phase.encoding, step.phase().?);
        try std.testing.expectError(qs.Error.CommandBufferExecutionFailed, step.wait());
        _ = try scratch.allocTensor(&.{8}, .float32);
        try std.testing.expect(scratch.used() > used_before);

        try step.submit();
        try std.testing.expectEqual(qs.encoder.Phase.committed, step.phase().?);
        try std.testing.expectError(qs.Error.CommandBufferCommitFailed, step.submit());
        try std.testing.expectError(qs.Error.EncoderBeginFailed, step.view(dummy_tensor, &.{4}));
        _ = try step.wait();
        try std.testing.expectError(qs.Error.CommandBufferExecutionFailed, step.wait());

        step.deinit();
        try std.testing.expectEqual(used_before, scratch.used());
        // Allocate again after first deinit; second deinit MUST be a no-op and not rewind it!
        _ = try scratch.allocTensor(&.{16}, .float32);
        const used_after_new = scratch.used();
        step.deinit();
        try std.testing.expectEqual(used_after_new, scratch.used());
    }
}

test "K01-K06 (#392): old-API lifecycle regression tests (compile and fail on main)" {
    // Uses ONLY pre-Slice-B public APIs so this exact test compiles and fails on `origin/main`.
    const OldApiMock = struct {
        var backend_calls: usize = 0;

        fn devInit(_: qs.backend.BackendConfig, _: *qs.DeviceInfo) qs.Error!*anyopaque {
            return @ptrFromInt(0x100);
        }
        fn noop1(_: *anyopaque) void {}
        fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x200);
        }
        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            return .{ .raw = @ptrFromInt(0x300), .host_ptr = null, .len = len, .domain = domain };
        }
        fn bufWrap(_: *anyopaque, _: *anyopaque, _: usize) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn bufRetain(raw: *anyopaque) ?*anyopaque {
            return raw;
        }
        fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) qs.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) qs.Error!void {}
        fn kernCompile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: []const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            return .{ .raw = @ptrFromInt(0x400), .max_threads_per_block = 1024, .warp_size = 32, .static_tg_memory_bytes = null };
        }
        fn evCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x500);
        }
        fn evVal(_: *anyopaque) u64 {
            return 0;
        }
        fn evSig(_: *anyopaque, _: u64) void {}
        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            return @ptrFromInt(0x600);
        }
        fn cmdEv(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {
            backend_calls += 1;
        }
        fn cmdBeginCompute(_: *anyopaque) qs.Error!*anyopaque {
            backend_calls += 1;
            return @ptrFromInt(0x610);
        }
        fn encSetK(_: *anyopaque, _: *anyopaque) void {
            backend_calls += 1;
        }
        fn encSetB(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {
            backend_calls += 1;
        }
        fn encSetBy(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {
            backend_calls += 1;
        }
        fn encSetS(_: *anyopaque, _: usize, _: u32) void {
            backend_calls += 1;
        }
        fn encBar(_: *anyopaque) void {
            backend_calls += 1;
        }
        fn encLaunch(_: *anyopaque, _: [3]u32, _: [3]u32) void {
            backend_calls += 1;
        }
        fn encEnd(_: *anyopaque) void {
            backend_calls += 1;
        }
        var pending_fn: ?qs.backend.CmdCompletedFn = null;
        var pending_ctx: ?*anyopaque = null;
        fn cmdAddCompletedHandler(_: *anyopaque, f: qs.backend.CmdCompletedFn, ctx: ?*anyopaque) qs.Error!void {
            pending_fn = f;
            pending_ctx = ctx;
        }
        fn cmdCommitAsync(_: *anyopaque) qs.Error!void {
            backend_calls += 1;
            if (pending_fn) |f| {
                const c = pending_ctx;
                pending_fn = null;
                f(c, 0);
            }
        }
        fn cmdWait(_: *anyopaque, _: u64) qs.Error!qs.GpuTiming {
            backend_calls += 1;
            return .{};
        }
        fn cmdRelease(_: *anyopaque) void {
            backend_calls += 1;
        }
        fn lastErr() []const u8 {
            return "";
        }

        const vt: qs.backend.VTable = .{
            .kind = .metal,
            .deviceInitDefault = devInit,
            .deviceRelease = noop1,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = streamCreate,
            .streamRelease = noop1,
            .residencyAdd = null,
            .residencyRemove = null,
            .residencyCommit = null,
            .bufferAlloc = bufAlloc,
            .bufferWrapHostNoCopy = bufWrap,
            .bufferRetain = bufRetain,
            .bufferRelease = noop1,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .kernelCompile = kernCompile,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = noop1,
            .eventCreate = evCreate,
            .eventRelease = noop1,
            .eventValue = evVal,
            .eventSignalCpu = evSig,
            .cmdBegin = cmdBegin,
            .cmdWaitEvent = cmdEv,
            .cmdSignalEvent = cmdEv,
            .cmdBeginCompute = cmdBeginCompute,
            .cmdBeginComputeConcurrent = cmdBeginCompute,
            .encSetKernel = encSetK,
            .encSetBuffer = encSetB,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = encSetBy,
            .encSetSharedMem = encSetS,
            .encBarrier = encBar,
            .encLaunchBlocks = encLaunch,
            .encLaunchThreads = encLaunch,
            .encEnd = encEnd,
            .cmdAddCompletedHandler = cmdAddCompletedHandler,
            .cmdCommitAsync = cmdCommitAsync,
            .cmdWait = cmdWait,
            .cmdCommitAndWait = cmdWait,
            .cmdRelease = cmdRelease,
            .lastError = lastErr,
        };
    };

    const stream: qs.Stream = .{ .vt = &OldApiMock.vt, .raw = @ptrFromInt(0x200) };

    // K01: wait before commit returns CommandBufferExecutionFailed with 0 backend calls.
    {
        OldApiMock.backend_calls = 0;
        var cb = try qs.CommandBuffer.begin(stream, false);
        defer cb.release();
        try std.testing.expectError(qs.Error.CommandBufferExecutionFailed, cb.wait());
        try std.testing.expectEqual(@as(usize, 0), OldApiMock.backend_calls);
    }
    // K02: second commit returns CommandBufferCommitFailed with 0 backend calls.
    {
        OldApiMock.backend_calls = 0;
        var cb = try qs.CommandBuffer.begin(stream, false);
        defer cb.release();
        try cb.commitAsync();
        const after_first = OldApiMock.backend_calls;
        try std.testing.expectError(qs.Error.CommandBufferCommitFailed, cb.commitAsync());
        try std.testing.expectEqual(after_first, OldApiMock.backend_calls);
        _ = try cb.wait();
    }
    // K03: second encoder while one is open returns EncoderBeginFailed with 0 backend calls.
    {
        OldApiMock.backend_calls = 0;
        var cb = try qs.CommandBuffer.begin(stream, false);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        const after_first = OldApiMock.backend_calls;
        try std.testing.expectError(qs.Error.EncoderBeginFailed, cb.beginCompute());
        try std.testing.expectError(qs.Error.EncoderBeginFailed, cb.beginComputeConcurrent());
        try std.testing.expectEqual(after_first, OldApiMock.backend_calls);
    }
    // K04: commit with open encoder returns CommandBufferCommitFailed with 0 backend calls.
    {
        OldApiMock.backend_calls = 0;
        var cb = try qs.CommandBuffer.begin(stream, false);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        const after_enc = OldApiMock.backend_calls;
        try std.testing.expectError(qs.Error.CommandBufferCommitFailed, cb.commitAsync());
        try std.testing.expectError(qs.Error.CommandBufferCommitFailed, cb.commitAndWait());
        try std.testing.expectEqual(after_enc, OldApiMock.backend_calls);
    }
    // K05: dispatch without setPipeline returns FunctionNotFound with 0 backend calls.
    {
        OldApiMock.backend_calls = 0;
        var cb = try qs.CommandBuffer.begin(stream, false);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();
        const after_enc = OldApiMock.backend_calls;
        const tt = qs.op_contract.mintTestTicket();
        try std.testing.expectError(qs.Error.FunctionNotFound, enc.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
        try std.testing.expectError(qs.Error.FunctionNotFound, enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
        try std.testing.expectEqual(after_enc, OldApiMock.backend_calls);
    }
    // K06: llm.Step.phase is deleted (runtime expectation so this compiles and fails on main).
    try std.testing.expect(!@hasField(qs.llm.Step, "phase"));
}

test "K07 (#392): C backend and ext headers document command-buffer consumption and borrowed encoder_raw" {
    const backend_h = @embedFile("quicksilver_backend.h");
    const ext_h = @embedFile("quicksilver_ext.h");
    try std.testing.expect(std.mem.indexOf(u8, backend_h, "consume `cmd`") != null);
    try std.testing.expect(std.mem.indexOf(u8, backend_h, "cmd_wait") != null);
    try std.testing.expect(std.mem.indexOf(u8, backend_h, "cmd_commit_and_wait") != null);
    try std.testing.expect(std.mem.indexOf(u8, backend_h, "cmd_release") != null);
    try std.testing.expect(std.mem.indexOf(u8, ext_h, "Borrowed") != null);
    try std.testing.expect(std.mem.indexOf(u8, ext_h, "encoder_raw") != null);
}

test "Area 4 Slice C (#392 F01-F04, F11): translated qs_metal.h facts & qs_encoder_set_buffers errors" {
    // F01/F11/F03: constants and ReplayGraph.BarrierMode derive from translated src/c/qs_metal.h.
    try std.testing.expectEqual(@as(u32, 31), qs.types.MAX_METAL_BUFFERS);
    try std.testing.expectEqual(@as(usize, 16), qs.types.MIN_METAL_BUFFER_LEN);
    try std.testing.expectEqual(@as(usize, 4096), qs.types.MAX_INLINE_BYTES);
    try std.testing.expectEqual(qs.types.MAX_METAL_BUFFERS, qs.ext.plugin_registry.MAX_OP_INPUTS);
    try std.testing.expectEqual(@as(u8, 0), @backingInt(qs.ReplayGraph.BarrierMode.scheduled));
    try std.testing.expectEqual(@as(u8, 1), @backingInt(qs.ReplayGraph.BarrierMode.none));
    try std.testing.expectEqual(@as(u8, 2), @backingInt(qs.ReplayGraph.BarrierMode.every_cmd));

    // F01: qs_encoder_set_buffers rejects ranges exceeding QS_METAL_MAX_BUFFERS instead of
    // silently dropping bindings, and rejects null pointers on non-empty valid ranges.
    if (@import("builtin").os.tag == .macos) {
        const set_bufs = qs.backend.metal.vtable.encSetBuffers.?;
        const dummy_enc: *anyopaque = @ptrFromInt(0x1000);
        var bufs: [32]*anyopaque = @splat(@ptrFromInt(0x2000));
        var offs: [32]usize = @splat(0);

        // count == 0 succeeds without touching encoder.
        try set_bufs(dummy_enc, &bufs, &offs, 0, 0);
        // start_slot == MAX_METAL_BUFFERS (31) -> BufferSlotOverflow.
        try std.testing.expectError(qs.Error.BufferSlotOverflow, set_bufs(dummy_enc, &bufs, &offs, qs.types.MAX_METAL_BUFFERS, 1));
        // start_slot + count > MAX_METAL_BUFFERS (30 + 2 = 32) -> BufferSlotOverflow.
        try std.testing.expectError(qs.Error.BufferSlotOverflow, set_bufs(dummy_enc, &bufs, &offs, qs.types.MAX_METAL_BUFFERS - 1, 2));
        // count > MAX_METAL_BUFFERS (0 + 32) -> BufferSlotOverflow.
        try std.testing.expectError(qs.Error.BufferSlotOverflow, set_bufs(dummy_enc, &bufs, &offs, 0, qs.types.MAX_METAL_BUFFERS + 1));
        // Direct C call with null encoder/bufs/offsets on valid non-empty range -> QS_METAL_RC_BAD_ARG (-1).
        try std.testing.expectEqual(@as(c_int, -1), qs.backend.metal.c.C.hot(.qs_encoder_set_buffers, .{ null, &bufs, &offs, 0, 1 }));
        try std.testing.expectEqual(@as(c_int, -1), qs.backend.metal.c.C.hot(.qs_encoder_set_buffers, .{ dummy_enc, null, &offs, 0, 1 }));
        try std.testing.expectEqual(@as(c_int, -1), qs.backend.metal.c.C.hot(.qs_encoder_set_buffers, .{ dummy_enc, &bufs, null, 0, 1 }));
        try std.testing.expectEqual(@as(c_int, -2), qs.backend.metal.c.C.hot(.qs_encoder_set_buffers, .{ null, &bufs, &offs, qs.types.MAX_METAL_BUFFERS, 1 }));
        // F02/F03: qs_encoder_replay_batch rejects out-of-range barrier_mode (> QS_METAL_BARRIER_ALL) with QS_METAL_RC_BAD_SHAPE -> InvalidShape.
        const replay_batch = qs.backend.metal.vtable.encReplayBatch.?;
        try std.testing.expectError(qs.Error.InvalidShape, replay_batch(dummy_enc, &.{}, 0, &.{}, 0, null, 0, null, 0, 3));
    }

    // F01: ReplayGraph.replayWithMode propagates encSetBuffers errors instead of swallowing them.
    {
        const OverflowHooks = struct {
            var set_bufs_calls: usize = 0;
            var fake_cb_val: u8 = 0;
            var fake_enc_val: u8 = 0;
            fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
                return @ptrCast(&fake_cb_val);
            }
            fn cmdBeginCompute(_: *anyopaque) qs.Error!*anyopaque {
                return @ptrCast(&fake_enc_val);
            }
            fn cmdRelease(_: *anyopaque) void {}
            fn encSetPso(_: *anyopaque, _: *anyopaque) void {}
            fn encSetBuffer(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
            fn encSetBuffers(_: *anyopaque, _: [*]const *anyopaque, _: [*]const usize, _: u32, _: u32) qs.Error!void {
                set_bufs_calls += 1;
                return qs.Error.BufferSlotOverflow;
            }
            fn encSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
            fn encSetSharedMem(_: *anyopaque, _: usize, _: u32) void {}
            fn encBarrier(_: *anyopaque) void {}
            fn encDispatchTG(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
            fn encDispatchT(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
            fn encEnd(_: *anyopaque) void {}
        };

        var vt = qs.backend.metal.vtable;
        vt.cmdBegin = OverflowHooks.cmdBegin;
        vt.cmdBeginCompute = OverflowHooks.cmdBeginCompute;
        vt.cmdRelease = OverflowHooks.cmdRelease;
        vt.encSetKernel = OverflowHooks.encSetPso;
        vt.encSetBuffer = OverflowHooks.encSetBuffer;
        vt.encSetBuffers = OverflowHooks.encSetBuffers;
        vt.encSetBytes = OverflowHooks.encSetBytes;
        vt.encSetSharedMem = OverflowHooks.encSetSharedMem;
        vt.encBarrier = OverflowHooks.encBarrier;
        vt.encLaunchBlocks = OverflowHooks.encDispatchTG;
        vt.encLaunchThreads = OverflowHooks.encDispatchT;
        vt.encEnd = OverflowHooks.encEnd;
        vt.encReplayBatch = null;

        OverflowHooks.set_bufs_calls = 0;
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var fake_pso_val: u8 = 0;
        var fake_buf_val: u8 = 0;
        var fake_stream_val: u8 = 0;
        const pso: qs.Pipeline = .{ .vt = &vt, .raw = @ptrCast(&fake_pso_val), .max_tg_threads = 256, .simd_width = 32, .static_tg_memory_bytes = null, .math_mode = .fast };
        var cmd_b = graph.beginCmd();
        const fake_t = try qs.Tensor.initContiguous(@ptrCast(&fake_buf_val), 0, null, &.{4}, .float32);
        try cmd_b.bindTensor(0, fake_t);
        try cmd_b.finish(pso, .{ 1, 1, 1 }, .{ 1, 1, 1 }, false, false);

        const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrCast(&fake_stream_val) };
        var cb = try qs.CommandBuffer.begin(stream, false);
        defer cb.release();
        var live_enc = try cb.beginCompute();
        defer live_enc.end();
        try std.testing.expectError(qs.Error.BufferSlotOverflow, graph.replayWithMode(&live_enc, &.{}, .scheduled));
        try std.testing.expectEqual(@as(usize, 1), OverflowHooks.set_bufs_calls);
    }
}

test "#505: mlx.checkBinaryOpDType refuses bitwise and shift ops on float dtypes with InvalidDType" {
    const float_dts = [_]qs.DType{ .float32, .float16, .bfloat16 };
    const int_dts = [_]qs.DType{ .int32, .uint32, .int64, .uint64 };

    for (float_dts) |dt| {
        for (0..10) |op_usize| {
            try qs.mlx.checkBinaryOpDType(@intCast(op_usize), dt);
        }
        for (10..15) |op_usize| {
            try std.testing.expectError(qs.Error.InvalidDType, qs.mlx.checkBinaryOpDType(@intCast(op_usize), dt));
        }
    }
    for (int_dts) |dt| {
        for (0..15) |op_usize| {
            try qs.mlx.checkBinaryOpDType(@intCast(op_usize), dt);
        }
    }
}

test "P0a (#481): Encoder PSO dedup, lock-free live checks, and sticky tgmem reset are always-on" {
    const Hooks = struct {
        var fake_cb: u8 = 0;
        var fake_enc: u8 = 0;
        var pso_calls: usize = 0;
        var tgmem_calls: usize = 0;
        var last_tgmem_len: usize = 9999;
        var last_tgmem_idx: u32 = 99;
        var tgmem_zeros: usize = 0;

        fn reset() void {
            pso_calls = 0;
            tgmem_calls = 0;
            last_tgmem_len = 9999;
            last_tgmem_idx = 99;
            tgmem_zeros = 0;
        }
        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            return @ptrCast(&fake_cb);
        }
        fn cmdBeginCompute(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrCast(&fake_enc);
        }
        fn cmdRelease(_: *anyopaque) void {}
        fn encSetPso(_: *anyopaque, _: *anyopaque) void {
            pso_calls += 1;
        }
        fn encSetBuffer(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
        fn encSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
        fn encSetSharedMem(_: *anyopaque, len: usize, idx: u32) void {
            tgmem_calls += 1;
            last_tgmem_len = len;
            last_tgmem_idx = idx;
            if (len == 0) tgmem_zeros += 1;
        }
        fn encBarrier(_: *anyopaque) void {}
        fn encDispatchTG(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn encDispatchT(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn encEnd(_: *anyopaque) void {}
    };

    var vt = qs.backend.metal.vtable;
    vt.cmdBegin = Hooks.cmdBegin;
    vt.cmdBeginCompute = Hooks.cmdBeginCompute;
    vt.cmdRelease = Hooks.cmdRelease;
    vt.encSetKernel = Hooks.encSetPso;
    vt.encSetBuffer = Hooks.encSetBuffer;
    vt.encSetBytes = Hooks.encSetBytes;
    vt.encSetSharedMem = Hooks.encSetSharedMem;
    vt.encBarrier = Hooks.encBarrier;
    vt.encLaunchBlocks = Hooks.encDispatchTG;
    vt.encLaunchThreads = Hooks.encDispatchT;
    vt.encEnd = Hooks.encEnd;

    const DevMock = struct {
        var fake_dev: u8 = 0;
        fn devInit(_: qs.backend.BackendConfig, _: *qs.DeviceInfo) qs.Error!*anyopaque {
            return @ptrCast(&fake_dev);
        }
        fn devRel(_: *anyopaque) void {}
    };
    vt.deviceInitDefault = DevMock.devInit;
    vt.deviceRelease = DevMock.devRel;
    var prof_p0a: qs.quickdevice.DeviceProfile = .{};
    defer prof_p0a.deinit(std.testing.allocator);
    try prof_p0a.setField(std.testing.allocator, .page_size, 16384, .host);
    try prof_p0a.setField(std.testing.allocator, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof_p0a.setField(std.testing.allocator, .recommended_working_set_bytes, 128 * 1024 * 1024, .host);
    const facts_p0a = try qs.device_facts.initForTest(&prof_p0a);
    defer qs.device_facts.deinitForTest(facts_p0a);
    var init_dev = try qs.Device.initForTest(&vt, facts_p0a);
    defer init_dev.deinit();
    var pso_a_raw: u8 = 0;
    var pso_b_raw: u8 = 0;
    var stream_raw: u8 = 0;
    const pso_a: qs.Pipeline = .{ .vt = &vt, .raw = @ptrCast(&pso_a_raw), .max_tg_threads = 256, .simd_width = 32, .static_tg_memory_bytes = null, .math_mode = .fast };
    const pso_b: qs.Pipeline = .{ .vt = &vt, .raw = @ptrCast(&pso_b_raw), .max_tg_threads = 256, .simd_width = 32, .static_tg_memory_bytes = null, .math_mode = .fast };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrCast(&stream_raw) };

    Hooks.reset();
    var cb = try qs.CommandBuffer.begin(stream, false);
    defer cb.release();
    const tt = qs.op_contract.mintTestTicket();
    {
        var enc = try cb.beginCompute();
        defer enc.end();
        try std.testing.expectError(qs.Error.FunctionNotFound, enc.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
        try std.testing.expectError(qs.Error.BufferSlotOverflow, enc.setThreadgroupMemory(256, qs.types.MAX_METAL_BUFFERS));

        try enc.bindPipeline(tt, pso_a);
        try enc.bindPipeline(tt, pso_a); // consecutive identical PSO bind is deduplicated
        try std.testing.expectEqual(@as(usize, 1), Hooks.pso_calls);

        // Dispatch 1 binds 16 KiB dynamic tgmem at index 0.
        try enc.setThreadgroupMemory(16384, 0);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        try std.testing.expectEqual(@as(usize, 0), Hooks.tgmem_zeros);

        // Dispatch 2 (same PSO, NO setThreadgroupMemory) preserves slot 0 for same-PSO loops.
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        try std.testing.expectEqual(@as(usize, 0), Hooks.tgmem_zeros);

        // Switching to pso_b always resets stale slot 0 back to 0.
        try enc.bindPipeline(tt, pso_b);
        try std.testing.expectEqual(@as(usize, 2), Hooks.pso_calls);
        try std.testing.expectEqual(@as(usize, 1), Hooks.tgmem_zeros);
        try std.testing.expectEqual(@as(usize, 0), Hooks.last_tgmem_len);
        try std.testing.expectEqual(@as(u32, 0), Hooks.last_tgmem_idx);

        // Dispatch 3 binds 8 KiB at index 1 on pso_b, then binds 4 KiB at index 2 BEFORE
        // switching back to pso_a: only stale index 1 resets to 0; freshly-set index 2 stays.
        try enc.setThreadgroupMemory(8192, 1);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        try enc.setThreadgroupMemory(4096, 2);
        try enc.bindPipeline(tt, pso_a);
        try std.testing.expectEqual(@as(usize, 3), Hooks.pso_calls);
        try std.testing.expectEqual(@as(usize, 2), Hooks.tgmem_zeros);
        try std.testing.expectEqual(@as(u32, 1), Hooks.last_tgmem_idx);
    }

    // Encoder 2 on same CB starts with fresh last_pso cache.
    {
        var enc2 = try cb.beginCompute();
        defer enc2.end();
        try enc2.bindPipeline(tt, pso_a);
        try std.testing.expectEqual(@as(usize, 4), Hooks.pso_calls);
        try enc2.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
    }
}

test "P0a: config.Memo reads once and caches sticky InvalidEnvValue naming QS_TRACE_CUDA" {
    const CountingLookup = struct {
        val: ?[]const u8,
        calls: usize = 0,

        fn lookup(self: *@This(), name: [:0]const u8) ?[]const u8 {
            if (std.mem.eql(u8, name, qs.config.envName(.trace_cuda))) {
                self.calls += 1;
                return self.val;
            }
            return null;
        }
    };

    // 1. Valid config read once (memoized; second call performs 0 lookups).
    var ok_lookup: CountingLookup = .{ .val = "1" };
    var ok_memo: qs.config.Memo = .{};
    const cfg1 = try ok_memo.loadFromLookup(&ok_lookup, CountingLookup.lookup);
    const cfg2 = try ok_memo.loadFromLookup(&ok_lookup, CountingLookup.lookup);
    try std.testing.expectEqual(true, cfg1.get(.trace_cuda));
    try std.testing.expectEqual(true, cfg2.get(.trace_cuda));
    try std.testing.expectEqual(@as(usize, 1), ok_lookup.calls);
    try std.testing.expectEqualStrings("", ok_memo.lastError());

    // 2. Malformed value fails closed with InvalidEnvValue, caches sticky error with 0 retries,
    //    and names both QS_TRACE_CUDA and accepted values ("0", "1").
    var bad_lookup: CountingLookup = .{ .val = "ture" };
    var bad_memo: qs.config.Memo = .{};
    try std.testing.expectError(qs.Error.InvalidEnvValue, bad_memo.loadFromLookup(&bad_lookup, CountingLookup.lookup));
    try std.testing.expectError(qs.Error.InvalidEnvValue, bad_memo.loadFromLookup(&bad_lookup, CountingLookup.lookup));
    try std.testing.expectEqual(@as(usize, 1), bad_lookup.calls);
    const diag = bad_memo.lastError();
    try std.testing.expect(std.mem.indexOf(u8, diag, qs.config.envName(.trace_cuda)) != null);
    try std.testing.expect(std.mem.indexOf(u8, diag, "ture") != null);
    try std.testing.expect(std.mem.indexOf(u8, diag, "\"0\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, diag, "\"1\"") != null);
}

// ── Kernel Groups Core Registry & DispatchTable Tests ────────────────────────

fn testM5Profile() qs.kernel_groups.devmatch.MatchProfile {
    return .{
        .vendor = .apple,
        .chip = "Apple M5 Max",
        .gpu_family = "apple10",
        .os = .macos,
        .arch = .arm64,
        .endpoint = "metal",
        .memory_gb = 128,
        .gpu_cores = 40,
        .unified_memory = true,
        .features = &.{ "metal4", "nax" },
    };
}

fn testMslBundle(fn_name_z: [:0]const u8, src: []const u8) qs.KernelBundle {
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = src,
        .math_mode = .fast,
    };
}

fn testAnyCapabilities() qs.kernel_groups.KernelCapabilities {
    return .{
        .dtypes = qs.op_contract.DTypeSet.any,
        .math_orders_mask = 0xFF,
        .weight_formats_mask = 0,
        .state_modes_mask = 0xFF,
    };
}

test "kernel_groups: Registry phase guards (NotFrozen, Frozen, Closed)" {
    const alloc = std.testing.allocator;
    const kg = qs.kernel_groups;
    const reg = try qs.ext.Registry.create(alloc);
    defer reg.deinit();

    const prof = testM5Profile();
    const reqs = [_]kg.OpRequirement{
        .{ .op_id = "qwen4.rmsnorm", .min_contract = .{ .major = 1, .minor = 0 }, .backend = .metal },
    };

    try reg.registerKernel(.{
        .op_id = "qwen4.rmsnorm",
        .contract_version = .{ .major = 1, .minor = 0 },
        .backend = .metal,
        .group_name = "qwen4",
        .entry = .{
            .name = "apple-metal-base",
            .target = .{ .vendor = .apple, .endpoint = "metal" },
        },
        .kind = .dispatchable,
        .bundle = testMslBundle("rmsnorm_base", "kernel void rmsnorm_base() {}"),
        .capabilities = testAnyCapabilities(),
    });
    try std.testing.expectEqual(@as(usize, 1), try reg.kernelCount());

    // Resolve before freeze() must fail with NotFrozen and not leak a reader lease.
    try std.testing.expectError(qs.Error.NotFrozen, reg.resolveDispatchTable(alloc, .{
        .device = &prof,
        .explicit_endpoint = null,
        .requirements = &reqs,
        .kernel_pins = &.{},
    }));
    try std.testing.expectEqual(@as(u64, 0), reg.activeReaderCount());

    // Freeze transitions to .frozen; idempotent on repeat.
    try reg.freeze();
    try reg.freeze();

    // Post-freeze registerKernel must fail with Frozen.
    try std.testing.expectError(qs.Error.Frozen, reg.registerKernel(.{
        .op_id = "qwen4.rmsnorm",
        .contract_version = .{ .major = 1, .minor = 0 },
        .backend = .metal,
        .group_name = "qwen4",
        .entry = .{
            .name = "apple-m5-late",
            .fallback = "apple-metal-base",
            .target = .{ .vendor = .apple, .endpoint = "metal", .gpu_family = "apple10" },
        },
        .kind = .dispatchable,
        .bundle = testMslBundle("rmsnorm_late", "kernel void rmsnorm_late() {}"),
        .capabilities = testAnyCapabilities(),
    }));

    // After shutdown(), both registerKernel and resolveDispatchTable return Closed.
    try reg.shutdown();
    try std.testing.expectError(qs.Error.Closed, reg.registerKernel(.{
        .op_id = "qwen4.rmsnorm",
        .contract_version = .{ .major = 1, .minor = 0 },
        .backend = .metal,
        .group_name = "qwen4",
        .entry = .{
            .name = "apple-closed",
            .target = .{ .vendor = .apple, .endpoint = "metal" },
        },
        .kind = .dispatchable,
        .bundle = testMslBundle("rmsnorm_closed", "kernel void rmsnorm_closed() {}"),
        .capabilities = testAnyCapabilities(),
    }));
    try std.testing.expectError(qs.Error.Closed, reg.resolveDispatchTable(alloc, .{
        .device = &prof,
        .explicit_endpoint = null,
        .requirements = &reqs,
        .kernel_pins = &.{},
    }));
}

test "kernel_groups: DispatchTable reader lease (Busy, AlreadyReleased, zero leaks)" {
    const alloc = std.testing.allocator;
    const kg = qs.kernel_groups;
    const reg = try qs.ext.Registry.create(alloc);
    defer reg.deinit();

    try reg.registerKernel(.{
        .op_id = "qwen4.silu_mul",
        .contract_version = .{ .major = 1, .minor = 2 },
        .backend = .metal,
        .group_name = "qwen4",
        .entry = .{
            .name = "apple-metal-base",
            .target = .{ .vendor = .apple, .endpoint = "metal" },
        },
        .kind = .dispatchable,
        .bundle = testMslBundle("silu_mul_k", "kernel void silu_mul_k() {}"),
        .capabilities = testAnyCapabilities(),
    });
    try reg.freeze();

    const prof = testM5Profile();
    const reqs = [_]kg.OpRequirement{
        .{ .op_id = "qwen4.silu_mul", .min_contract = .{ .major = 1, .minor = 0 }, .backend = .metal },
    };

    const table = try reg.resolveDispatchTable(alloc, .{
        .device = &prof,
        .explicit_endpoint = null,
        .requirements = &reqs,
        .kernel_pins = &.{},
    });
    defer table.deinit();

    // Live table pins an active reader lease -> shutdown() returns Busy.
    try std.testing.expectEqual(@as(u64, 1), reg.activeReaderCount());
    try std.testing.expectError(qs.Error.Busy, reg.shutdown());
    try std.testing.expect(!table.isReleased());

    // Release drops the lease and marks table released.
    try table.release();
    try std.testing.expect(table.isReleased());
    try std.testing.expectEqual(@as(u64, 0), reg.activeReaderCount());

    // Second release and post-release access return AlreadyReleased without UAF.
    try std.testing.expectError(qs.Error.AlreadyReleased, table.release());
    try std.testing.expectError(qs.Error.AlreadyReleased, table.get(0));
    try std.testing.expectError(qs.Error.AlreadyReleased, table.len());
    try std.testing.expectError(qs.Error.AlreadyReleased, table.formatStartupLog(alloc));

    // Now shutdown() succeeds cleanly.
    try reg.shutdown();
}

test "kernel_groups: deep copies isolate Registry and DispatchTable from caller stack buffers" {
    const alloc = std.testing.allocator;
    const kg = qs.kernel_groups;
    const reg = try qs.ext.Registry.create(alloc);
    defer reg.deinit();

    var op_buf: [32]u8 = undefined;
    var grp_buf: [32]u8 = undefined;
    var ent_buf: [32]u8 = undefined;
    var fam_buf: [32]u8 = undefined;
    var fn_buf: [32:0]u8 = @splat(0);
    var src_buf: [64]u8 = undefined;

    @memcpy(op_buf[0..10], "qwen4.rope");
    @memcpy(grp_buf[0..8], "fusion_a");
    @memcpy(ent_buf[0..10], "m5-apple10");
    @memcpy(fam_buf[0..7], "apple10");
    @memcpy(fn_buf[0..11], "rope_kernel");
    fn_buf[11] = 0;
    @memcpy(src_buf[0..28], "kernel void rope_kernel() {}");

    try reg.registerKernel(.{
        .op_id = op_buf[0..10],
        .contract_version = .{ .major = 1, .minor = 0 },
        .backend = .metal,
        .group_name = grp_buf[0..8],
        .entry = .{
            .name = ent_buf[0..10],
            .target = .{
                .vendor = .apple,
                .endpoint = "metal",
                .gpu_family = fam_buf[0..7],
            },
        },
        .kind = .dispatchable,
        .bundle = testMslBundle(fn_buf[0..11 :0], src_buf[0..28]),
        .capabilities = testAnyCapabilities(),
    });

    // Clobber every caller stack buffer immediately after registerKernel.
    @memset(&op_buf, 'X');
    @memset(&grp_buf, 'Y');
    @memset(&ent_buf, 'Z');
    @memset(&fam_buf, 'W');
    @memset(fn_buf[0..11], 'Q');
    @memset(&src_buf, 'M');

    try reg.freeze();

    var req_op_buf: [32]u8 = undefined;
    @memcpy(req_op_buf[0..10], "qwen4.rope");
    const prof = testM5Profile();
    const reqs = [_]kg.OpRequirement{
        .{ .op_id = req_op_buf[0..10], .min_contract = .{ .major = 1, .minor = 0 }, .backend = .metal },
    };
    const table = try reg.resolveDispatchTable(alloc, .{
        .device = &prof,
        .explicit_endpoint = null,
        .requirements = &reqs,
        .kernel_pins = &.{},
    });
    defer table.deinit();

    // Clobber requirement string after resolveDispatchTable too.
    @memset(&req_op_buf, 'R');

    const k = try table.get(0);
    try std.testing.expectEqualStrings("qwen4.rope", k.op_id);
    try std.testing.expectEqualStrings("fusion_a", k.group_name);
    try std.testing.expectEqualStrings("m5-apple10", k.entry_name);
    try std.testing.expectEqualStrings("rope_kernel", k.bundle.fn_name_z);
    try std.testing.expectEqualStrings("kernel void rope_kernel() {}", k.bundle.msl_source.?);

    try table.release();
    try reg.shutdown();
}

test "kernel_groups: devmatch.seal failures at freeze() keep registry .building" {
    const alloc = std.testing.allocator;
    const Case = struct {
        label: []const u8,
        entries: []const qs.kernel_groups.devmatch.Entry,
    };
    const cases = [_]Case{
        .{
            .label = "duplicate_entry_name",
            .entries = &.{
                .{
                    .name = "apple-dup",
                    .target = .{ .vendor = .apple, .endpoint = "metal" },
                },
                .{
                    .name = "apple-dup",
                    .target = .{ .vendor = .apple, .endpoint = "metal" },
                },
            },
        },
        .{
            .label = "missing_fallback",
            .entries = &.{
                .{
                    .name = "m5-child",
                    .fallback = "nonexistent-parent",
                    .target = .{ .vendor = .apple, .gpu_family = "apple10" },
                },
            },
        },
        .{
            .label = "fallback_cycle",
            .entries = &.{
                .{
                    .name = "cyc-a",
                    .fallback = "cyc-b",
                    .target = .{ .vendor = .apple },
                },
                .{
                    .name = "cyc-b",
                    .fallback = "cyc-a",
                    .target = .{ .vendor = .apple },
                },
            },
        },
        .{
            .label = "child_violates_parent",
            .entries = &.{
                .{
                    .name = "parent-apple",
                    .target = .{ .vendor = .apple, .endpoint = "metal" },
                },
                .{
                    .name = "child-drops-endpoint",
                    .fallback = "parent-apple",
                    .target = .{ .vendor = .apple, .gpu_family = "apple10" },
                },
            },
        },
        .{
            .label = "ambiguous_off_chain",
            .entries = &.{
                .{
                    .name = "branch-a",
                    .target = .{ .vendor = .apple },
                },
                .{
                    .name = "branch-b",
                    .target = .{ .vendor = .apple, .gpu_family = "apple10" },
                },
            },
        },
    };

    for (cases) |tc| {
        const reg = try qs.ext.Registry.create(alloc);
        defer reg.deinit();

        for (tc.entries) |ent| {
            try reg.registerKernel(.{
                .op_id = "qwen4.gemv",
                .contract_version = .{ .major = 1, .minor = 0 },
                .backend = .metal,
                .group_name = "qwen4",
                .entry = ent,
                .kind = .dispatchable,
                .bundle = testMslBundle("gemv_k", "kernel void gemv_k() {}"),
                .capabilities = testAnyCapabilities(),
            });
        }

        // freeze() must fail closed via devmatch.seal and leave registry .building.
        try std.testing.expectError(qs.Error.InvalidShape, reg.freeze());
        try std.testing.expectEqual(qs.ext.RegistryPhase.building, reg.phase());
        const err_msg = qs.ext.lastRegistryError();
        try std.testing.expect(err_msg.len > 0);
        if (std.mem.eql(u8, tc.label, "missing_fallback")) {
            try std.testing.expect(std.mem.indexOf(u8, err_msg, "'m5-child' requires fallback 'nonexistent-parent', which is missing from the recipe set") != null);
            try std.testing.expect(std.mem.indexOf(u8, err_msg, "between") == null);
        }
        try reg.shutdown();
    }
}

test "kernel_groups: devmatch.selectFiltered deepest match, 6/6 permutation invariance, fallback veto, and recipe pins" {
    const alloc = std.testing.allocator;
    const kg = qs.kernel_groups;
    const prof = testM5Profile();

    const base_desc: kg.KernelDescriptor = .{
        .op_id = "qwen4.moe_gate",
        .contract_version = .{ .major = 1, .minor = 1 },
        .backend = .metal,
        .group_name = "qwen4-base",
        .entry = .{
            .name = "apple-metal",
            .target = .{ .vendor = .apple, .endpoint = "metal" },
        },
        .kind = .dispatchable,
        .bundle = testMslBundle("moe_base", "kernel void moe_base() {}"),
        .capabilities = testAnyCapabilities(),
    };
    const m5_desc: kg.KernelDescriptor = .{
        .op_id = "qwen4.moe_gate",
        .contract_version = .{ .major = 1, .minor = 1 },
        .backend = .metal,
        .group_name = "qwen4-m5",
        .entry = .{
            .name = "apple-m5-nax",
            .fallback = "apple-metal",
            .target = .{
                .vendor = .apple,
                .endpoint = "metal",
                .gpu_family = "apple10",
                .features = &.{"nax"},
            },
        },
        .kind = .dispatchable,
        .bundle = testMslBundle("moe_m5_nax", "kernel void moe_m5_nax() {}"),
        .capabilities = testAnyCapabilities(),
    };
    const cuda_desc: kg.KernelDescriptor = .{
        .op_id = "qwen4.moe_gate",
        .contract_version = .{ .major = 1, .minor = 1 },
        .backend = .metal,
        .group_name = "other-vendor",
        .entry = .{
            .name = "nvidia-only",
            .target = .{ .vendor = .nvidia, .endpoint = "metal" },
        },
        .kind = .dispatchable,
        .bundle = testMslBundle("moe_nv", "kernel void moe_nv() {}"),
        .capabilities = testAnyCapabilities(),
    };

    // Registration-order invariance across all 6/6 permutations of 3 descriptors.
    const perms = [_][3]kg.KernelDescriptor{
        .{ base_desc, m5_desc, cuda_desc },
        .{ base_desc, cuda_desc, m5_desc },
        .{ m5_desc, base_desc, cuda_desc },
        .{ m5_desc, cuda_desc, base_desc },
        .{ cuda_desc, base_desc, m5_desc },
        .{ cuda_desc, m5_desc, base_desc },
    };
    const reqs = [_]kg.OpRequirement{
        .{ .op_id = "qwen4.moe_gate", .min_contract = .{ .major = 1, .minor = 1 }, .backend = .metal },
    };

    for (perms) |order| {
        const reg = try qs.ext.Registry.create(alloc);
        defer reg.deinit();
        for (order) |d| try reg.registerKernel(d);
        try reg.freeze();

        const table = try reg.resolveDispatchTable(alloc, .{
            .device = &prof,
            .explicit_endpoint = null,
            .requirements = &reqs,
            .kernel_pins = &.{},
        });
        defer table.deinit();

        const k = try table.get(0);
        try std.testing.expectEqualStrings("apple-m5-nax", k.entry_name);
        try std.testing.expectEqualStrings("moe_m5_nax", k.bundle.fn_name_z);
        try std.testing.expect(!k.pinned);

        try table.release();
        try reg.shutdown();
    }

    // Fallback walk on veto + explicit recipe pin + unknown/non-matching pin refusal.
    const reg = try qs.ext.Registry.create(alloc);
    defer reg.deinit();

    // Child has older minor contract (1.0) so min_contract 1.2 vetoes child and walks up to base (1.2).
    var base_v12 = base_desc;
    base_v12.contract_version = .{ .major = 1, .minor = 2 };
    var child_v10 = m5_desc;
    child_v10.contract_version = .{ .major = 1, .minor = 0 };
    try reg.registerKernel(base_v12);
    try reg.registerKernel(child_v10);
    try reg.registerKernel(cuda_desc);
    try reg.freeze();

    const req_v12 = [_]kg.OpRequirement{
        .{ .op_id = "qwen4.moe_gate", .min_contract = .{ .major = 1, .minor = 2 }, .backend = .metal },
    };
    const fb_table = try reg.resolveDispatchTable(alloc, .{
        .device = &prof,
        .explicit_endpoint = null,
        .requirements = &req_v12,
        .kernel_pins = &.{},
    });
    defer fb_table.deinit();
    try std.testing.expectEqualStrings("apple-metal", (try fb_table.get(0)).entry_name);
    try fb_table.release();

    // Explicit valid pin to ancestor works and marks pinned=true.
    const req_v10 = [_]kg.OpRequirement{
        .{ .op_id = "qwen4.moe_gate", .min_contract = .{ .major = 1, .minor = 0 }, .backend = .metal },
    };
    const pin_ok = try reg.resolveDispatchTable(alloc, .{
        .device = &prof,
        .explicit_endpoint = null,
        .requirements = &req_v10,
        .kernel_pins = &.{.{ .op_id = "qwen4.moe_gate", .entry_name = "apple-metal" }},
    });
    defer pin_ok.deinit();
    const pinned_k = try pin_ok.get(0);
    try std.testing.expectEqualStrings("apple-metal", pinned_k.entry_name);
    try std.testing.expect(pinned_k.pinned);
    try pin_ok.release();

    // Unknown recipe pin fails closed (FunctionNotFound) and leaks zero reader leases.
    try std.testing.expectError(qs.Error.FunctionNotFound, reg.resolveDispatchTable(alloc, .{
        .device = &prof,
        .explicit_endpoint = null,
        .requirements = &req_v10,
        .kernel_pins = &.{.{ .op_id = "qwen4.moe_gate", .entry_name = "does-not-exist" }},
    }));
    // Non-matching device recipe pin fails closed (UnsupportedOperation).
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolveDispatchTable(alloc, .{
        .device = &prof,
        .explicit_endpoint = null,
        .requirements = &req_v10,
        .kernel_pins = &.{.{ .op_id = "qwen4.moe_gate", .entry_name = "nvidia-only" }},
    }));
    // Pin with incompatible contract (child is v1.0, req asks v1.2) fails closed (UnsupportedOperation).
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolveDispatchTable(alloc, .{
        .device = &prof,
        .explicit_endpoint = null,
        .requirements = &req_v12,
        .kernel_pins = &.{.{ .op_id = "qwen4.moe_gate", .entry_name = "apple-m5-nax" }},
    }));
    // Pin targeting unrequested op fails closed (FunctionNotFound).
    try std.testing.expectError(qs.Error.FunctionNotFound, reg.resolveDispatchTable(alloc, .{
        .device = &prof,
        .explicit_endpoint = null,
        .requirements = &req_v10,
        .kernel_pins = &.{.{ .op_id = "qwen4.other", .entry_name = "apple-metal" }},
    }));
    // Duplicate recipe pin fails closed (InvalidShape).
    try std.testing.expectError(qs.Error.InvalidShape, reg.resolveDispatchTable(alloc, .{
        .device = &prof,
        .explicit_endpoint = null,
        .requirements = &req_v10,
        .kernel_pins = &.{
            .{ .op_id = "qwen4.moe_gate", .entry_name = "apple-metal" },
            .{ .op_id = "qwen4.moe_gate", .entry_name = "apple-m5-nax" },
        },
    }));
    // Invalid recipe pin entry name fails closed (InvalidShape).
    try std.testing.expectError(qs.Error.InvalidShape, reg.resolveDispatchTable(alloc, .{
        .device = &prof,
        .explicit_endpoint = null,
        .requirements = &req_v10,
        .kernel_pins = &.{.{ .op_id = "qwen4.moe_gate", .entry_name = "bad pin name!" }},
    }));
    // Duplicate requirement op_id fails closed (InvalidShape).
    const dup_reqs = [_]kg.OpRequirement{
        .{ .op_id = "qwen4.moe_gate", .min_contract = .{ .major = 1, .minor = 0 }, .backend = .metal },
        .{ .op_id = "qwen4.moe_gate", .min_contract = .{ .major = 1, .minor = 0 }, .backend = .metal },
    };
    try std.testing.expectError(qs.Error.InvalidShape, reg.resolveDispatchTable(alloc, .{
        .device = &prof,
        .explicit_endpoint = null,
        .requirements = &dup_reqs,
        .kernel_pins = &.{},
    }));
    // Contract mismatch with no candidate left (v1.9 > max v1.2) fails closed (UnsupportedOperation).
    const req_v19 = [_]kg.OpRequirement{
        .{ .op_id = "qwen4.moe_gate", .min_contract = .{ .major = 1, .minor = 9 }, .backend = .metal },
    };
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolveDispatchTable(alloc, .{
        .device = &prof,
        .explicit_endpoint = null,
        .requirements = &req_v19,
        .kernel_pins = &.{},
    }));
    // No group registered for op/major/backend fails closed (FunctionNotFound).
    const req_missing = [_]kg.OpRequirement{
        .{ .op_id = "qwen4.never_registered", .min_contract = .{ .major = 1, .minor = 0 }, .backend = .metal },
    };
    try std.testing.expectError(qs.Error.FunctionNotFound, reg.resolveDispatchTable(alloc, .{
        .device = &prof,
        .explicit_endpoint = null,
        .requirements = &req_missing,
        .kernel_pins = &.{},
    }));
    // No device match (AMD profile against Apple + NVIDIA entries) fails closed (FunctionNotFound).
    const amd_prof: kg.devmatch.MatchProfile = .{
        .vendor = .amd,
        .endpoint = "metal",
    };
    try std.testing.expectError(qs.Error.FunctionNotFound, reg.resolveDispatchTable(alloc, .{
        .device = &amd_prof,
        .explicit_endpoint = null,
        .requirements = &req_v10,
        .kernel_pins = &.{},
    }));

    try std.testing.expectEqual(@as(u64, 0), reg.activeReaderCount());
    try reg.shutdown();
}

test "kernel_groups: KernelBundle.preflight vetoes empty/missing/invalid-prebuilt artifacts and pinned preflight refusal" {
    const alloc = std.testing.allocator;
    const kg = qs.kernel_groups;
    const prof = testM5Profile();

    // 1. Only candidate has empty msl_source -> fails closed with PipelineCompileFailed.
    {
        const reg = try qs.ext.Registry.create(alloc);
        defer reg.deinit();
        try reg.registerKernel(.{
            .op_id = "qwen4.empty_src",
            .contract_version = .{ .major = 1, .minor = 0 },
            .backend = .metal,
            .group_name = "qwen4",
            .entry = .{ .name = "apple-empty", .target = .{ .vendor = .apple, .endpoint = "metal" } },
            .kind = .dispatchable,
            .bundle = testMslBundle("empty_k", ""),
            .capabilities = testAnyCapabilities(),
        });
        try reg.freeze();
        const reqs = [_]kg.OpRequirement{
            .{ .op_id = "qwen4.empty_src", .min_contract = .{ .major = 1, .minor = 0 }, .backend = .metal },
        };
        try std.testing.expectError(qs.Error.PipelineCompileFailed, reg.resolveDispatchTable(alloc, .{
            .device = &prof,
            .explicit_endpoint = null,
            .requirements = &reqs,
            .kernel_pins = &.{},
        }));
        try std.testing.expectEqual(@as(u64, 0), reg.activeReaderCount());
        try reg.shutdown();
    }

    // 2. Only candidate has no source for target backend -> fails closed with UnsupportedOperation.
    {
        const reg = try qs.ext.Registry.create(alloc);
        defer reg.deinit();
        try reg.registerKernel(.{
            .op_id = "qwen4.missing_msl",
            .contract_version = .{ .major = 1, .minor = 0 },
            .backend = .metal,
            .group_name = "qwen4",
            .entry = .{ .name = "apple-no-msl", .target = .{ .vendor = .apple, .endpoint = "metal" } },
            .kind = .dispatchable,
            .bundle = .{ .fn_name_z = "cuda_only_k", .cuda_source = "__global__ void cuda_only_k() {}" },
            .capabilities = testAnyCapabilities(),
        });
        try reg.freeze();
        const reqs = [_]kg.OpRequirement{
            .{ .op_id = "qwen4.missing_msl", .min_contract = .{ .major = 1, .minor = 0 }, .backend = .metal },
        };
        try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolveDispatchTable(alloc, .{
            .device = &prof,
            .explicit_endpoint = null,
            .requirements = &reqs,
            .kernel_pins = &.{},
        }));
        // Explicit pin to preflight-failing candidate also fails closed with the preflight error.
        try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolveDispatchTable(alloc, .{
            .device = &prof,
            .explicit_endpoint = null,
            .requirements = &reqs,
            .kernel_pins = &.{.{ .op_id = "qwen4.missing_msl", .entry_name = "apple-no-msl" }},
        }));
        try std.testing.expectEqual(@as(u64, 0), reg.activeReaderCount());
        try reg.shutdown();
    }

    // 3. Deeper child fails preflight (prebuilt metallib + .precise) -> selectFiltered falls back to valid parent
    //    and records `preflight_vetoes=1` in both ResolvedKernel and formatStartupLog.
    {
        const reg = try qs.ext.Registry.create(alloc);
        defer reg.deinit();
        try reg.registerKernel(.{
            .op_id = "qwen4.norm",
            .contract_version = .{ .major = 1, .minor = 0 },
            .backend = .metal,
            .group_name = "qwen4",
            .entry = .{ .name = "apple-base", .target = .{ .vendor = .apple, .endpoint = "metal" } },
            .kind = .dispatchable,
            .bundle = testMslBundle("norm_base", "kernel void norm_base() {}"),
            .capabilities = testAnyCapabilities(),
        });
        try reg.registerKernel(.{
            .op_id = "qwen4.norm",
            .contract_version = .{ .major = 1, .minor = 0 },
            .backend = .metal,
            .group_name = "qwen4",
            .entry = .{
                .name = "apple-m5-bad-prebuilt",
                .fallback = "apple-base",
                .target = .{ .vendor = .apple, .endpoint = "metal", .gpu_family = "apple10" },
            },
            .kind = .dispatchable,
            .bundle = .{
                .fn_name_z = "norm_m5",
                .metallib_binary = "MTLB-fake",
                .math_mode = .precise,
            },
            .capabilities = testAnyCapabilities(),
        });
        try reg.freeze();
        const reqs = [_]kg.OpRequirement{
            .{ .op_id = "qwen4.norm", .min_contract = .{ .major = 1, .minor = 0 }, .backend = .metal },
        };
        const table = try reg.resolveDispatchTable(alloc, .{
            .device = &prof,
            .explicit_endpoint = null,
            .requirements = &reqs,
            .kernel_pins = &.{},
        });
        defer table.deinit();
        const k = try table.get(0);
        try std.testing.expectEqualStrings("apple-base", k.entry_name);
        try std.testing.expectEqual(@as(u32, 1), k.preflight_vetoes);

        const log = try table.formatStartupLog(alloc);
        defer alloc.free(log);
        try std.testing.expect(std.mem.indexOf(u8, log, "preflight_vetoes=1") != null);

        try table.release();
        try reg.shutdown();
    }
}

test "kernel_groups: resolveDispatchTable OOM partway leaks zero memory and zero reader leases" {
    const alloc = std.testing.allocator;
    const kg = qs.kernel_groups;
    const reg = try qs.ext.Registry.create(alloc);
    defer reg.deinit();

    try reg.registerKernel(.{
        .op_id = "qwen4.oom0",
        .contract_version = .{ .major = 1, .minor = 0 },
        .backend = .metal,
        .group_name = "qwen4",
        .entry = .{ .name = "apple-metal", .target = .{ .vendor = .apple, .endpoint = "metal" } },
        .kind = .dispatchable,
        .bundle = testMslBundle("oom0_k", "kernel void oom0_k() {}"),
        .capabilities = testAnyCapabilities(),
    });
    try reg.registerKernel(.{
        .op_id = "qwen4.oom1",
        .contract_version = .{ .major = 1, .minor = 0 },
        .backend = .metal,
        .group_name = "qwen4",
        .entry = .{ .name = "apple-metal", .target = .{ .vendor = .apple, .endpoint = "metal" } },
        .kind = .dispatchable,
        .bundle = testMslBundle("oom1_k", "kernel void oom1_k() {}"),
        .capabilities = testAnyCapabilities(),
    });
    try reg.freeze();

    const prof = testM5Profile();
    const reqs = [_]kg.OpRequirement{
        .{ .op_id = "qwen4.oom0", .min_contract = .{ .major = 1, .minor = 0 }, .backend = .metal },
        .{ .op_id = "qwen4.oom1", .min_contract = .{ .major = 1, .minor = 0 }, .backend = .metal },
    };

    var fail_idx: usize = 0;
    while (fail_idx < 16) : (fail_idx += 1) {
        var fa = std.testing.FailingAllocator.init(alloc, .{ .fail_index = fail_idx });
        const res = reg.resolveDispatchTable(fa.allocator(), .{
            .device = &prof,
            .explicit_endpoint = null,
            .requirements = &reqs,
            .kernel_pins = &.{},
        });
        if (res) |table| {
            table.deinit();
            break;
        } else |err| {
            try std.testing.expectEqual(qs.Error.OutOfMemory, err);
            try std.testing.expectEqual(@as(u64, 0), reg.activeReaderCount());
        }
    }
    try std.testing.expect(fail_idx > 0);
    try reg.shutdown();
}

test "kernel_groups: O(1) DispatchTable.get, out-of-bounds refusal, and 1-stage formatStartupLog" {
    const alloc = std.testing.allocator;
    const kg = qs.kernel_groups;
    const reg = try qs.ext.Registry.create(alloc);
    defer reg.deinit();

    try reg.registerKernel(.{
        .op_id = "qwen4.op0",
        .contract_version = .{ .major = 1, .minor = 0 },
        .backend = .metal,
        .group_name = "qwen4",
        .entry = .{ .name = "apple-m5", .target = .{ .vendor = .apple, .endpoint = "metal" } },
        .kind = .dispatchable,
        .bundle = testMslBundle("fn_op0", "kernel void fn_op0() {}"),
        .capabilities = testAnyCapabilities(),
    });
    try reg.registerKernel(.{
        .op_id = "qwen4.op1",
        .contract_version = .{ .major = 2, .minor = 3 },
        .backend = .metal,
        .group_name = "qwen4-fus",
        .entry = .{ .name = "apple-m5", .target = .{ .vendor = .apple, .endpoint = "metal" } },
        .kind = .dispatchable,
        .bundle = testMslBundle("fn_op1", "kernel void fn_op1() {}"),
        .capabilities = testAnyCapabilities(),
    });
    try reg.freeze();

    const prof = testM5Profile();
    const reqs = [_]kg.OpRequirement{
        .{ .op_id = "qwen4.op0", .min_contract = .{ .major = 1, .minor = 0 }, .backend = .metal },
        .{ .op_id = "qwen4.op1", .min_contract = .{ .major = 2, .minor = 1 }, .backend = .metal },
    };
    const table = try reg.resolveDispatchTable(alloc, .{
        .device = &prof,
        .explicit_endpoint = null,
        .requirements = &reqs,
        .kernel_pins = &.{},
    });
    defer table.deinit();

    try std.testing.expectEqual(@as(usize, 2), try table.len());
    try std.testing.expectEqualStrings("fn_op0", (try table.get(0)).bundle.fn_name_z);
    try std.testing.expectEqualStrings("fn_op1", (try table.get(1)).bundle.fn_name_z);
    try std.testing.expectError(qs.Error.InvalidShape, table.get(2));
    try std.testing.expectError(qs.Error.InvalidShape, table.get(999));

    const log = try table.formatStartupLog(alloc);
    defer alloc.free(log);
    try std.testing.expect(std.mem.indexOf(u8, log, "[kernel-groups] ops=2") != null);
    try std.testing.expect(std.mem.indexOf(u8, log, "[0] op=qwen4.op0 group=qwen4 entry=apple-m5 contract=1.0 backend=metal fn=fn_op0 lang=msl pinned=false") != null);
    try std.testing.expect(std.mem.indexOf(u8, log, "[1] op=qwen4.op1 group=qwen4-fus entry=apple-m5 contract=2.3 backend=metal fn=fn_op1 lang=msl pinned=false") != null);

    try table.release();
    try reg.shutdown();
}

test "llm_fusion: headless Step recording, deferral, flush order, OOM safety, and negative cases" {
    defer qs.types.setMathOrder(null);
    qs.types.setMathOrder(.fast_lossless);

    const Mock = struct {
        var next_buf_id: usize = 0x1000;
        var next_cmd_id: usize = 0x10000;
        var next_enc_id: usize = 0x20000;
        var compiled_names: [64][]const u8 = undefined;
        var compiled_len: usize = 0;
        var current_kernel: []const u8 = "";
        var dispatched: [64][]const u8 = undefined;
        var dispatched_len: usize = 0;
        var fail_next_compile: bool = false;

        fn reset() void {
            current_kernel = "";
            dispatched_len = 0;
            fail_next_compile = false;
        }

        fn devInit(_: qs.backend.BackendConfig, _: *qs.DeviceInfo) qs.Error!*anyopaque {
            return @ptrFromInt(0x100);
        }
        fn noop1(_: *anyopaque) void {}
        fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x200);
        }
        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            next_buf_id += 0x100;
            return .{ .raw = @ptrFromInt(next_buf_id), .host_ptr = null, .len = len, .domain = domain };
        }
        fn bufRetain(raw: *anyopaque) ?*anyopaque {
            return raw;
        }
        fn bufWrap(_: *anyopaque, _: *anyopaque, _: usize) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) qs.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) qs.Error!void {}
        fn kernCompile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, fn_name_z: [:0]const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            if (fail_next_compile) {
                fail_next_compile = false;
                return qs.Error.PipelineCompileFailed;
            }
            const name = fn_name_z[0..fn_name_z.len];
            for (compiled_names[0..compiled_len], 0..) |existing, i| {
                if (std.mem.eql(u8, existing, name)) {
                    return .{ .raw = @ptrFromInt(0x400 + i * 0x10), .max_threads_per_block = 1024, .warp_size = 32, .static_tg_memory_bytes = null };
                }
            }
            const idx = compiled_len;
            compiled_names[idx] = name;
            compiled_len += 1;
            return .{ .raw = @ptrFromInt(0x400 + idx * 0x10), .max_threads_per_block = 1024, .warp_size = 32, .static_tg_memory_bytes = null };
        }
        fn evCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x500);
        }
        fn evVal(_: *anyopaque) u64 {
            return 0;
        }
        fn evSig(_: *anyopaque, _: u64) void {}
        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            next_cmd_id += 0x10;
            return @ptrFromInt(next_cmd_id);
        }
        fn cmdWaitEv(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {}
        fn cmdSigEv(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {}
        fn cmdBeginCompute(_: *anyopaque) qs.Error!*anyopaque {
            next_enc_id += 0x10;
            return @ptrFromInt(next_enc_id);
        }
        fn encSetKernel(_: *anyopaque, kern: *anyopaque) void {
            const idx = (@intFromPtr(kern) - 0x400) / 0x10;
            current_kernel = if (idx < compiled_len) compiled_names[idx] else "unknown";
        }
        fn encSetBuffer(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
        fn encSetBuffers(_: *anyopaque, _: [*]const *anyopaque, _: [*]const usize, _: u32, _: u32) qs.Error!void {}
        fn encReplayBatch(_: *anyopaque, _: [*]const qs.backend.ReplayCmd, _: u32, _: [*]const qs.backend.ReplayBind, _: u32, _: ?[*]const u8, _: usize, _: ?[*]const qs.backend.ReplayPatchTensor, _: u32, _: u8) qs.Error!void {}
        fn encSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
        fn encSetShared(_: *anyopaque, _: usize, _: u32) void {}
        fn encBarrier(_: *anyopaque) void {}
        fn encLaunchBlocks(_: *anyopaque, _: [3]u32, _: [3]u32) void {
            dispatched[dispatched_len] = current_kernel;
            dispatched_len += 1;
        }
        fn encLaunchThreads(_: *anyopaque, _: [3]u32, _: [3]u32) void {
            dispatched[dispatched_len] = current_kernel;
            dispatched_len += 1;
        }
        var pending_fn: ?qs.backend.CmdCompletedFn = null;
        var pending_ctx: ?*anyopaque = null;
        fn cmdAddCompletedHandler(_: *anyopaque, f: qs.backend.CmdCompletedFn, ctx: ?*anyopaque) qs.Error!void {
            pending_fn = f;
            pending_ctx = ctx;
        }
        fn cmdCommitAsync(_: *anyopaque) qs.Error!void {
            if (pending_fn) |f| {
                const c = pending_ctx;
                pending_fn = null;
                f(c, 0);
            }
        }
        fn cmdWait(_: *anyopaque, _: u64) qs.Error!qs.GpuTiming {
            return .{};
        }
        fn cmdCommitAndWait(_: *anyopaque, _: u64) qs.Error!qs.GpuTiming {
            return .{};
        }
        fn lastErr() []const u8 {
            return "";
        }

        const vt_metal: qs.backend.VTable = .{
            .kind = .metal,
            .deviceInitDefault = devInit,
            .deviceRelease = noop1,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = streamCreate,
            .streamRelease = noop1,
            .residencyAdd = null,
            .residencyRemove = null,
            .residencyCommit = null,
            .bufferAlloc = bufAlloc,
            .bufferWrapHostNoCopy = bufWrap,
            .bufferRetain = bufRetain,
            .bufferRelease = noop1,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .kernelCompile = kernCompile,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = noop1,
            .eventCreate = evCreate,
            .eventRelease = noop1,
            .eventValue = evVal,
            .eventSignalCpu = evSig,
            .cmdBegin = cmdBegin,
            .cmdWaitEvent = cmdWaitEv,
            .cmdSignalEvent = cmdSigEv,
            .cmdBeginCompute = cmdBeginCompute,
            .cmdBeginComputeConcurrent = cmdBeginCompute,
            .encSetKernel = encSetKernel,
            .encSetBuffer = encSetBuffer,
            .encSetBuffers = encSetBuffers,
            .encReplayBatch = encReplayBatch,
            .encSetBytes = encSetBytes,
            .encSetSharedMem = encSetShared,
            .encBarrier = encBarrier,
            .encLaunchBlocks = encLaunchBlocks,
            .encLaunchThreads = encLaunchThreads,
            .encEnd = noop1,
            .cmdAddCompletedHandler = cmdAddCompletedHandler,
            .cmdCommitAsync = cmdCommitAsync,
            .cmdWait = cmdWait,
            .cmdCommitAndWait = cmdCommitAndWait,
            .cmdRelease = noop1,
            .lastError = lastErr,
        };
    };

    const fus_queue: qs.Stream = .{ .vt = &Mock.vt_metal, .raw = @ptrFromInt(0x200) };
    var prof_fus: qs.quickdevice.DeviceProfile = .{};
    defer prof_fus.deinit(std.testing.allocator);
    try prof_fus.setField(std.testing.allocator, .page_size, 16384, .host);
    try prof_fus.setField(std.testing.allocator, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof_fus.setField(std.testing.allocator, .recommended_working_set_bytes, 128 * 1024 * 1024, .host);
    const facts_fus = try qs.device_facts.initForTest(&prof_fus);
    defer qs.device_facts.deinitForTest(facts_fus);
    const fus_hc = try qs.HoldContext.createForQueue(fus_queue.raw, fus_queue.vt.residencyAdd, fus_queue.vt.residencyRemove, fus_queue.vt.residencyCommit, &facts_fus.ledger);
    defer fus_hc.destroy();
    var ctx = qs.Context{
        .allocator = std.testing.allocator,
        .dev = .{ .vt = &Mock.vt_metal, .raw = @ptrFromInt(0x100), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = facts_fus },
        .queue = fus_queue,
        .pipelines = qs.device.PipelineCache.init(std.testing.allocator),
        .wraps = qs.buffer.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &Mock.vt_metal, fus_hc),
        .hold_ctx = fus_hc,
    };
    defer ctx.pipelines.deinit();
    defer ctx.wraps.deinit();

    var inputs = try ctx.createArena(1024 * 1024);
    defer inputs.deinit();
    const x = try inputs.allocTensor(&.{ 8, 256 }, .bfloat16);
    const r = try inputs.allocTensor(&.{ 8, 256 }, .bfloat16);
    const w = try inputs.allocTensor(&.{256}, .bfloat16);
    const x_3d = try inputs.allocTensor(&.{ 2, 4, 256 }, .bfloat16);
    const r_3d = try inputs.allocTensor(&.{ 2, 4, 256 }, .bfloat16);
    const x_t = try inputs.allocTensor(&.{ 256, 8 }, .bfloat16);
    const x_f32 = try inputs.allocTensor(&.{ 8, 256 }, .float32);

    var scratch = try ctx.createArena(1024 * 1024);
    defer scratch.deinit();

    // 1. beginFused fuses `add -> rmsNorm` (weighted AND unweighted) into 1 launch of qs_llm_rmsnorm_residual_bf16.
    inline for (.{ w, null }) |maybe_w| {
        Mock.reset();
        var step = try qs.llm.Step.beginFused(&ctx, &scratch);
        defer step.deinit();
        const s = try step.add(x, r);
        try std.testing.expectEqual(@as(usize, 0), Mock.dispatched_len);
        _ = try step.rmsNorm(s, maybe_w, 1e-6);
        try step.submit();
        _ = try step.wait();
        try std.testing.expectEqual(@as(usize, 1), Mock.dispatched_len);
        try std.testing.expectEqualStrings("qs_llm_rmsnorm_residual_bf16", Mock.dispatched[0]);
        const st = step.fusionStats();
        try std.testing.expectEqual(@as(u32, 1), st.fusions_applied);
        try std.testing.expectEqual(@as(u32, 2), st.launches_before);
        try std.testing.expectEqual(@as(u32, 1), st.launches_after);
    }

    // 2. 3D [2, 4, 256] also fuses through the single op_contract owner.
    {
        Mock.reset();
        var step = try qs.llm.Step.beginFused(&ctx, &scratch);
        defer step.deinit();
        const s = try step.add(x_3d, r_3d);
        _ = try step.rmsNorm(s, w, 1e-6);
        try step.submit();
        _ = try step.wait();
        try std.testing.expectEqual(@as(usize, 1), Mock.dispatched_len);
        try std.testing.expectEqualStrings("qs_llm_rmsnorm_residual_bf16", Mock.dispatched[0]);
    }

    // 3. Unfused `Step.begin` records 2 separate dispatches (`add`, then `rmsNorm`).
    {
        Mock.reset();
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        const s = try step.add(x, r);
        _ = try step.rmsNorm(s, w, 1e-6);
        try step.submit();
        _ = try step.wait();
        try std.testing.expectEqual(@as(usize, 2), Mock.dispatched_len);
        try std.testing.expectEqualStrings("qs_elemwise_bf16_v8", Mock.dispatched[0]);
        try std.testing.expectEqualStrings("qs_rms_norm_bf16", Mock.dispatched[1]);
        try std.testing.expectEqual(@as(u32, 0), step.fusionStats().fusions_applied);
    }

    // 4. Negative: intervening op between `add` and `rmsNorm` flushes in exact program order (no fusion).
    {
        Mock.reset();
        var step = try qs.llm.Step.beginFused(&ctx, &scratch);
        defer step.deinit();
        const s = try step.add(x, r);
        _ = try step.cast(x, .float32);
        _ = try step.rmsNorm(s, w, 1e-6);
        try step.submit();
        _ = try step.wait();
        try std.testing.expectEqual(@as(usize, 3), Mock.dispatched_len);
        try std.testing.expectEqualStrings("qs_elemwise_bf16_v8", Mock.dispatched[0]);
        try std.testing.expectEqualStrings("qs_rms_norm_bf16", Mock.dispatched[2]);
        try std.testing.expectEqual(@as(u32, 0), step.fusionStats().fusions_applied);
    }

    // 5. Negative: `view` or `slice` of pending `add` output flushes first and does NOT fuse.
    {
        Mock.reset();
        var step = try qs.llm.Step.beginFused(&ctx, &scratch);
        defer step.deinit();
        const s = try step.add(x, r);
        const sv = try step.view(s, &.{ 1, 8, 256 });
        _ = try step.rmsNorm(sv, w, 1e-6);
        try step.submit();
        _ = try step.wait();
        try std.testing.expectEqual(@as(usize, 2), Mock.dispatched_len);
        try std.testing.expectEqual(@as(u32, 0), step.fusionStats().fusions_applied);
    }
    {
        Mock.reset();
        var step = try qs.llm.Step.beginFused(&ctx, &scratch);
        defer step.deinit();
        const s = try step.add(x, r);
        const sl = try step.slice(s, 0, 4);
        _ = try step.rmsNorm(sl, w, 1e-6);
        try step.submit();
        _ = try step.wait();
        try std.testing.expectEqual(@as(usize, 2), Mock.dispatched_len);
        try std.testing.expectEqual(@as(u32, 0), step.fusionStats().fusions_applied);
    }

    // 6. Negative: `weight` aliasing pending `add` output is refused by op_contract and runs unfused.
    {
        Mock.reset();
        var step = try qs.llm.Step.beginFused(&ctx, &scratch);
        defer step.deinit();
        const s = try step.add(x, r);
        var w_alias = try qs.Tensor.initContiguous(s.mtlBuf(), s.byteOffset(), null, &.{256}, .bfloat16);
        w_alias.strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 };
        _ = try step.rmsNorm(s, w_alias, 1e-6);
        try step.submit();
        _ = try step.wait();
        try std.testing.expectEqual(@as(usize, 2), Mock.dispatched_len);
        try std.testing.expectEqual(@as(u32, 0), step.fusionStats().fusions_applied);
        try std.testing.expectEqual(qs.llm.FusionRefusalReason.aliasing_tensors, step.fusionStats().last_refusal.?.reason);
    }

    // 7. Negative: MathOrder.mlx never defers or fuses; rmsNormResidual fails closed with unsupported_math_order.
    {
        defer qs.types.setMathOrder(.fast_lossless);
        qs.types.setMathOrder(.mlx);
        Mock.reset();
        var step = try qs.llm.Step.beginFused(&ctx, &scratch);
        defer step.deinit();
        const s = try step.add(x, r);
        try std.testing.expectEqual(@as(usize, 1), Mock.dispatched_len);
        _ = try step.rmsNorm(s, w, 1e-6);
        try std.testing.expectError(qs.Error.UnsupportedOperation, step.rmsNormResidual(x, r, w, 1e-6));
        try std.testing.expectEqual(qs.llm.FusionRefusalReason.unsupported_math_order, step.fusionStats().last_refusal.?.reason);
        try step.submit();
        _ = try step.wait();
        try std.testing.expectEqual(@as(usize, 2), Mock.dispatched_len);
        try std.testing.expectEqual(@as(u32, 0), step.fusionStats().fusions_applied);
    }

    // 8. R4 OOM safety: arena runs out at `rmsNorm` after deferred `add`; pending `add` MUST NOT be dropped.
    {
        const row_bytes = x.nbytes();
        var tiny = try ctx.createArena(row_bytes * 4);
        defer tiny.deinit();
        // Fill arena so exactly one `row_bytes` allocation remains (enough for `add`, OOM on `rmsNorm`).
        while (tiny.capacity() - tiny.used() >= row_bytes * 2) {
            _ = try tiny.allocTensor(&.{ 8, 256 }, .bfloat16);
        }
        Mock.reset();
        var step = try qs.llm.Step.beginFused(&ctx, &tiny);
        defer step.deinit();
        const s = try step.add(x, r);
        try std.testing.expectEqual(@as(usize, 0), Mock.dispatched_len);
        try std.testing.expectError(qs.Error.ArenaOutOfMemory, step.rmsNorm(s, w, 1e-6));
        // Pending add was NOT dropped: submit() flushes it cleanly.
        try step.submit();
        _ = try step.wait();
        try std.testing.expectEqual(@as(usize, 1), Mock.dispatched_len);
        try std.testing.expectEqualStrings("qs_elemwise_bf16_v8", Mock.dispatched[0]);
    }

    // 9. Flush-on-error: compile failure during `flushPending` aborts recording cleanly.
    {
        const fresh_q: qs.Stream = .{ .vt = &Mock.vt_metal, .raw = @ptrFromInt(0x200) };
        const fresh_hc = try qs.HoldContext.createForQueue(fresh_q.raw, fresh_q.vt.residencyAdd, fresh_q.vt.residencyRemove, fresh_q.vt.residencyCommit, &facts_fus.ledger);
        defer fresh_hc.destroy();
        var fresh_ctx = qs.Context{
            .allocator = std.testing.allocator,
            .dev = .{ .vt = &Mock.vt_metal, .raw = @ptrFromInt(0x100), .info = .{ .backend = .metal }, .env = try qs.config.snapshot() },
            .queue = fresh_q,
            .pipelines = qs.device.PipelineCache.init(std.testing.allocator),
            .wraps = qs.buffer.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &Mock.vt_metal, fresh_hc),
            .hold_ctx = fresh_hc,
        };
        defer fresh_ctx.pipelines.deinit();
        defer fresh_ctx.wraps.deinit();
        Mock.reset();
        var step = try qs.llm.Step.beginFused(&fresh_ctx, &scratch);
        defer step.deinit();
        _ = try step.add(x, r);
        Mock.fail_next_compile = true;
        try std.testing.expectError(qs.Error.PipelineCompileFailed, step.flushPending());
        try std.testing.expect(step.phase() == null);
    }

    // 10. Layer 1 `Step.map`: single-owner fail-closed semantics + R6 shape validation on `.mul`/`.silu_mul`.
    {
        Mock.reset();
        var step = try qs.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        try std.testing.expectError(qs.Error.InvalidShape, step.map(x, &.{}));
        try std.testing.expectEqual(qs.llm.FusionRefusalReason.empty_chain, step.fusionStats().last_refusal.?.reason);
        // Unmatched 3-op chain fails closed with zero dispatches (never mixed refuse+fuse).
        try std.testing.expectError(qs.Error.UnsupportedOperation, step.map(x, &.{
            .{ .add = r },
            .{ .rms_norm = .{ .weight = w, .eps = 1e-6 } },
            .{ .mul = r },
        }));
        try std.testing.expectEqual(@as(usize, 0), Mock.dispatched_len);
        try std.testing.expectEqual(qs.llm.FusionRefusalReason.no_prebuilt_kernel, step.fusionStats().last_refusal.?.reason);
        // R6: [8, 256] * [256, 8] MUST fail with InvalidShape (same elemCount, different shape).
        try std.testing.expectError(qs.Error.InvalidShape, step.map(x, &.{.{ .mul = x_t }}));
        try std.testing.expectError(qs.Error.InvalidShape, step.map(x, &.{.{ .silu_mul = x_t }}));
        try std.testing.expectError(qs.Error.InvalidDType, step.map(x, &.{.{ .mul = x_f32 }}));
        try std.testing.expectEqual(@as(usize, 0), Mock.dispatched_len);
        // Valid 2-op chain fuses cleanly into 1 launch.
        _ = try step.map(x, &.{ .{ .add = r }, .{ .rms_norm = .{ .weight = w, .eps = 1e-6 } } });
        try step.submit();
        _ = try step.wait();
        try std.testing.expectEqual(@as(usize, 1), Mock.dispatched_len);
        try std.testing.expectEqualStrings("qs_llm_rmsnorm_residual_bf16", Mock.dispatched[0]);
    }
}

test "llm preflight: frozen KernelRegistry and DeviceProfile drive Metal, CUDA, and RDNA4" {
    const alloc = std.testing.allocator;
    const llm = qs.llm;
    const kg = qs.kernel_groups;
    const devmatch = kg.devmatch;

    const metal_endpoints = [_][]const u8{"metal"};
    const metal_features = [_][]const u8{"nax"};
    const metal_profile: devmatch.DeviceProfile = .{
        .vendor = .apple,
        .arch = .arm64,
        .os = .macos,
        .chip = "Apple M5 Max",
        .gpu_family = "apple10",
        .endpoints = &metal_endpoints,
        .features = &metal_features,
        .vram_gb = 128,
        .unified_memory = true,
    };

    const cuda_endpoints = [_][]const u8{"cuda"};
    const cuda_profile: devmatch.DeviceProfile = .{
        .vendor = .nvidia,
        .arch = .arm64,
        .os = .linux,
        .chip = "NVIDIA GB10",
        .gpu_family = "sm_121",
        .endpoints = &cuda_endpoints,
        .vram_gb = 128,
        .unified_memory = true,
    };

    const rdna_endpoints = [_][]const u8{"rdna4"};
    const rdna_gfx1201: devmatch.DeviceProfile = .{
        .vendor = .amd,
        .arch = .x86_64,
        .os = .linux,
        .chip = "AMD Radeon RX 9070 XT",
        .gpu_family = "gfx1201",
        .endpoints = &rdna_endpoints,
        .vram_gb = 16,
    };
    const rdna_gfx1200: devmatch.DeviceProfile = .{
        .vendor = .amd,
        .arch = .x86_64,
        .os = .linux,
        .chip = "AMD Radeon RX 9070",
        .gpu_family = "gfx1200",
        .endpoints = &rdna_endpoints,
        .vram_gb = 16,
    };

    // 1. Built-in registry lifecycle: NotFrozen before freeze, Closed after shutdown.
    const reg = try qs.ext.Registry.create(alloc);
    defer reg.deinit();
    try llm.registerBuiltinKernels(reg);
    try std.testing.expectError(
        qs.Error.NotFrozen,
        llm.preflightWithDeviceProfile(reg, &metal_profile, .metal, .fast_lossless, &.{}),
    );
    try reg.freeze();

    // 2. Metal fake profile: all built-in ops + capabilities match.
    const ok_shape = try llm.Shape.from(&.{ 4, 64 });
    try std.testing.expectEqual(
        @as(?llm.PreflightError, null),
        try llm.preflightWithDeviceProfile(reg, &metal_profile, .metal, .mlx, &.{
            .{ .layer = 0, .op = .gather, .dtype = .float32 },
            .{ .layer = 0, .op = .rms_norm, .dtype = .bfloat16 },
            .{ .layer = 1, .op = .linear, .weight_format = .q4_g64_affine, .max_shape = ok_shape },
            .{ .layer = 1, .op = .attention, .state_mode = .contiguous_kv },
            .{ .layer = 2, .op = .recurrent, .state_mode = .recurrent },
            .{ .layer = 2, .op = .grouped_linear, .weight_format = .bf16_nt },
        }),
    );
    // #225 Lane A: Ledger-backed KvPool + Step paged KV is live on Metal,
    // so Metal preflight accepts .paged_kv on .attention and .append_kv.
    for ([_]qs.MathOrder{ .mlx, .fast_lossless }) |ord| {
        for ([_]llm.Op{ .attention, .append_kv }) |kv_op| {
            try std.testing.expectEqual(
                @as(?llm.PreflightError, null),
                try llm.preflightWithDeviceProfile(reg, &metal_profile, .metal, ord, &.{
                    .{ .layer = 1, .op = kv_op, .state_mode = .paged_kv },
                }),
            );
            try std.testing.expectEqual(
                @as(?llm.PreflightError, null),
                llm.preflight(.metal, ord, &.{
                    .{ .layer = 1, .op = kv_op, .state_mode = .paged_kv },
                }),
            );
        }
    }
    const metal_dt = (try llm.preflightWithDeviceProfile(reg, &metal_profile, .metal, .fast_lossless, &.{
        .{ .layer = 4, .op = .linear, .dtype = .float16 },
    })).?;
    try std.testing.expectEqual(@as(u32, 4), metal_dt.layer);
    try std.testing.expectEqual(llm.PreflightReason.unsupported_dtype, metal_dt.reason);

    const metal_wf = (try llm.preflightWithDeviceProfile(reg, &metal_profile, .metal, .fast_lossless, &.{
        .{ .layer = 5, .op = .add, .weight_format = .q4_g64_affine },
    })).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_weight_format, metal_wf.reason);

    const metal_sm = (try llm.preflightWithDeviceProfile(reg, &metal_profile, .metal, .fast_lossless, &.{
        .{ .layer = 6, .op = .linear, .state_mode = .recurrent },
    })).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_state_mode, metal_sm.reason);

    const too_big = try llm.Shape.from(&.{ 65536, 65536 });
    const metal_sh = (try llm.preflightWithDeviceProfile(reg, &metal_profile, .metal, .fast_lossless, &.{
        .{ .layer = 7, .op = .linear, .max_shape = too_big },
    })).?;
    try std.testing.expectEqual(llm.PreflightReason.shape_exceeds_limit, metal_sh.reason);

    // 3. CUDA fake profile: rms_norm + gated pass on fast_lossless; missing ops/orders/dtypes fail accurately.
    try std.testing.expectEqual(
        @as(?llm.PreflightError, null),
        try llm.preflightWithDeviceProfile(reg, &cuda_profile, .cuda, .fast_lossless, &.{
            .{ .layer = 0, .op = .rms_norm, .dtype = .float32 },
            .{ .layer = 0, .op = .gated, .dtype = .bfloat16 },
        }),
    );
    const cuda_op = (try llm.preflightWithDeviceProfile(reg, &cuda_profile, .cuda, .fast_lossless, &.{
        .{ .layer = 3, .op = .linear, .weight_format = .bf16_nt },
    })).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_op, cuda_op.reason);
    try std.testing.expectEqual(qs.BackendKind.cuda, cuda_op.backend);

    const cuda_mo = (try llm.preflightWithDeviceProfile(reg, &cuda_profile, .cuda, .mlx, &.{
        .{ .layer = 0, .op = .rms_norm },
    })).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_math_order, cuda_mo.reason);

    const cuda_dt = (try llm.preflightWithDeviceProfile(reg, &cuda_profile, .cuda, .fast_lossless, &.{
        .{ .layer = 1, .op = .gated, .dtype = .float32 },
    })).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_dtype, cuda_dt.reason);

    const cuda_wf = (try llm.preflightWithDeviceProfile(reg, &cuda_profile, .cuda, .fast_lossless, &.{
        .{ .layer = 1, .op = .rms_norm, .weight_format = .bf16_nt },
    })).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_weight_format, cuda_wf.reason);

    const cuda_sm = (try llm.preflightWithDeviceProfile(reg, &cuda_profile, .cuda, .fast_lossless, &.{
        .{ .layer = 1, .op = .rms_norm, .state_mode = .recurrent },
    })).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_state_mode, cuda_sm.reason);

    // 4. RDNA4 fake profile against built-in registry: no RDNA4 kernels registered -> unsupported_backend.
    const rdna_none = (try llm.preflightWithDeviceProfile(reg, &rdna_gfx1201, .rdna4_hsa, .fast_lossless, &.{
        .{ .layer = 0, .op = .rms_norm },
    })).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_backend, rdna_none.reason);
    try std.testing.expectEqual(qs.BackendKind.rdna4_hsa, rdna_none.backend);

    // Cross-profile mismatch: CUDA profile queried for Metal returns unsupported_backend via devmatch.
    const wrong_ep = (try llm.preflightWithDeviceProfile(reg, &cuda_profile, .metal, .fast_lossless, &.{
        .{ .layer = 0, .op = .rms_norm },
    })).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_backend, wrong_ep.reason);

    try reg.shutdown();
    try std.testing.expectError(
        qs.Error.Closed,
        llm.preflightWithDeviceProfile(reg, &metal_profile, .metal, .fast_lossless, &.{}),
    );

    // 5. Dynamic registry proof: registering an RDNA4 gfx1201 kernel unlocks preflight with zero hardcoded switches.
    const custom_reg = try qs.ext.Registry.create(alloc);
    defer custom_reg.deinit();
    try llm.registerBuiltinKernels(custom_reg);
    try custom_reg.registerKernel(.{
        .op_id = llm.opId(.rms_norm),
        .contract_version = llm.LLM_CONTRACT_VERSION,
        .backend = .rdna4_hsa,
        .group_name = "rdna4-experimental",
        .entry = .{
            .name = "rdna4-gfx1201-rmsnorm",
            .target = .{
                .vendor = .amd,
                .gpu_family = "gfx1201",
                .endpoint = "rdna4",
            },
        },
        .kind = .dispatchable,
        .bundle = .{
            .fn_name_z = "qs_rdna4_rms_norm",
            .hsaco_binary = "HSACO_STUB",
            .math_mode = .fast,
        },
        .capabilities = .{
            .dtypes = qs.op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32 }),
            .math_orders_mask = llm.mathOrderBit(.fast_lossless),
            .weight_formats_mask = 0,
            .state_modes_mask = llm.stateModeBit(.none),
        },
    });
    // Also add a device-specialized Metal linear variant requiring chip + feature ("nax") with fallback.
    const nax_feats = [_][]const u8{"nax"};
    try custom_reg.registerKernel(.{
        .op_id = llm.opId(.linear),
        .contract_version = llm.LLM_CONTRACT_VERSION,
        .backend = .metal,
        .group_name = "metal-nax",
        .entry = .{
            .name = "metal.llm.linear.m5nax",
            .fallback = "metal.llm.linear",
            .target = .{
                .vendor = .apple,
                .chip = "Apple M5 Max",
                .endpoint = "metal",
                .features = &nax_feats,
            },
        },
        .kind = .dispatchable,
        .bundle = .{
            .fn_name_z = "qs_metal_nax_linear",
            .msl_source = "kernel void qs_metal_nax_linear() {}",
            .math_mode = .fast,
        },
        .capabilities = .{
            .dtypes = qs.op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float16 }),
            .math_orders_mask = llm.mathOrderBit(.fast_lossless) | llm.mathOrderBit(.mlx),
            .weight_formats_mask = llm.weightFormatBit(.q4_g64_affine),
            .state_modes_mask = llm.stateModeBit(.none),
        },
    });
    try custom_reg.freeze();

    // gfx1201 matches the registered RDNA4 kernel -> rms_norm passes, linear reports unsupported_op (not unsupported_backend!).
    try std.testing.expectEqual(
        @as(?llm.PreflightError, null),
        try llm.preflightWithDeviceProfile(custom_reg, &rdna_gfx1201, .rdna4_hsa, .fast_lossless, &.{
            .{ .layer = 0, .op = .rms_norm, .dtype = .bfloat16 },
            .{ .layer = 1, .op = .rms_norm, .dtype = .float32 },
        }),
    );
    const rdna_unimpl = (try llm.preflightWithDeviceProfile(custom_reg, &rdna_gfx1201, .rdna4_hsa, .fast_lossless, &.{
        .{ .layer = 2, .op = .linear },
    })).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_op, rdna_unimpl.reason);

    const rdna_mo = (try llm.preflightWithDeviceProfile(custom_reg, &rdna_gfx1201, .rdna4_hsa, .mlx, &.{
        .{ .layer = 0, .op = .rms_norm },
    })).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_math_order, rdna_mo.reason);

    const rdna_dt = (try llm.preflightWithDeviceProfile(custom_reg, &rdna_gfx1201, .rdna4_hsa, .fast_lossless, &.{
        .{ .layer = 0, .op = .rms_norm, .dtype = .float16 },
    })).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_dtype, rdna_dt.reason);

    // Non-matching gfx1200 profile does NOT match the gfx1201-only entry -> unsupported_backend.
    const rdna_mismatch = (try llm.preflightWithDeviceProfile(custom_reg, &rdna_gfx1200, .rdna4_hsa, .fast_lossless, &.{
        .{ .layer = 0, .op = .rms_norm },
    })).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_backend, rdna_mismatch.reason);

    // Specialized Metal M5 Max NAX variant unlocks float16 on M5 Max profile, while generic M4 profile falls back to bf16-only.
    try std.testing.expectEqual(
        @as(?llm.PreflightError, null),
        try llm.preflightWithDeviceProfile(custom_reg, &metal_profile, .metal, .fast_lossless, &.{
            .{ .layer = 0, .op = .linear, .dtype = .float16, .weight_format = .q4_g64_affine },
        }),
    );
    const m4_profile: devmatch.DeviceProfile = .{
        .vendor = .apple,
        .arch = .arm64,
        .os = .macos,
        .chip = "Apple M4 Max",
        .gpu_family = "apple9",
        .endpoints = &metal_endpoints,
    };
    const m4_dt = (try llm.preflightWithDeviceProfile(custom_reg, &m4_profile, .metal, .fast_lossless, &.{
        .{ .layer = 0, .op = .linear, .dtype = .float16, .weight_format = .q4_g64_affine },
    })).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_dtype, m4_dt.reason);

    try custom_reg.shutdown();
}

test "llm preflight: capability_only built-ins never resolve as dispatchable kernels, fail-closed zero caps, and lastRegistryError preservation" {
    const alloc = std.testing.allocator;
    const llm = qs.llm;
    const kg = qs.kernel_groups;
    const devmatch = kg.devmatch;

    const metal_prof: devmatch.MatchProfile = .{ .endpoint = "metal" };

    // 1. Registry with ONLY built-ins: resolveDispatchTable refuses (FunctionNotFound) and pinning refuses (UnsupportedOperation).
    const reg_builtins = try qs.ext.Registry.create(alloc);
    defer reg_builtins.deinit();
    try llm.registerBuiltinKernels(reg_builtins);
    // capability_only with fake source must fail closed at registration.
    try std.testing.expectError(qs.Error.InvalidShape, reg_builtins.registerKernel(.{
        .op_id = "llm.rms_norm",
        .contract_version = llm.LLM_CONTRACT_VERSION,
        .backend = .metal,
        .group_name = "bad-cap-only",
        .entry = .{ .name = "bad.cap.only", .target = .{ .endpoint = "metal" } },
        .kind = .capability_only,
        .bundle = .{ .fn_name_z = "bad_cap_only", .msl_source = "fake", .math_mode = .fast },
        .capabilities = testAnyCapabilities(),
    }));
    try reg_builtins.freeze();

    const reqs = [_]kg.OpRequirement{
        .{ .op_id = llm.opId(.rms_norm), .min_contract = llm.LLM_CONTRACT_VERSION, .backend = .metal },
    };
    try std.testing.expectError(qs.Error.FunctionNotFound, reg_builtins.resolveDispatchTable(alloc, .{
        .device = &metal_prof,
        .explicit_endpoint = null,
        .requirements = &reqs,
        .kernel_pins = &.{},
    }));
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg_builtins.resolveDispatchTable(alloc, .{
        .device = &metal_prof,
        .explicit_endpoint = null,
        .requirements = &reqs,
        .kernel_pins = &.{.{ .op_id = llm.opId(.rms_norm), .entry_name = "metal.llm.rms_norm" }},
    }));
    // lastRegistryError was populated by the failed resolve; read-only preflight queries must preserve it.
    const saved_err_len = qs.ext.lastRegistryError().len;
    try std.testing.expect(saved_err_len > 0);
    try std.testing.expect(try reg_builtins.hasMatchingBackend(&metal_prof, null, .metal));
    try std.testing.expect((try reg_builtins.probeKernel(&metal_prof, null, reqs[0])) != null);
    try std.testing.expectEqual(saved_err_len, qs.ext.lastRegistryError().len);
    try reg_builtins.shutdown();

    // 2. Real .dispatchable plugin registered alongside built-in .capability_only is selected by resolveDispatchTable.
    const reg_mixed = try qs.ext.Registry.create(alloc);
    defer reg_mixed.deinit();
    try llm.registerBuiltinKernels(reg_mixed);
    try reg_mixed.registerKernel(.{
        .op_id = llm.opId(.rms_norm),
        .contract_version = llm.LLM_CONTRACT_VERSION,
        .backend = .metal,
        .group_name = "plugin.metal",
        .entry = .{
            .name = "plugin.metal.rms_norm",
            .fallback = "metal.llm.rms_norm",
            .target = .{ .vendor = .apple, .endpoint = "metal" },
        },
        .kind = .dispatchable,
        .bundle = testMslBundle("qs_plugin_rms_norm", "kernel void qs_plugin_rms_norm() {}"),
        .capabilities = .{
            .dtypes = qs.op_contract.DTypeSet.only(.bfloat16),
            .math_orders_mask = llm.mathOrderBit(.fast_lossless),
            .weight_formats_mask = 0,
            .state_modes_mask = llm.stateModeBit(.none),
        },
    });
    try reg_mixed.freeze();

    const apple_prof: devmatch.MatchProfile = .{ .vendor = .apple, .endpoint = "metal" };
    const table = try reg_mixed.resolveDispatchTable(alloc, .{
        .device = &apple_prof,
        .explicit_endpoint = null,
        .requirements = &reqs,
        .kernel_pins = &.{},
    });
    defer table.deinit();
    try std.testing.expectEqualStrings("plugin.metal.rms_norm", (try table.get(0)).entry_name);
    try table.release();
    try reg_mixed.shutdown();

    // 3. Fail-closed zero capabilities: empty math_orders, empty DTypeSet, and empty state_modes_mask each refuse on their own.
    const reg_zero = try qs.ext.Registry.create(alloc);
    defer reg_zero.deinit();
    try reg_zero.registerKernel(.{
        .op_id = llm.opId(.add),
        .contract_version = llm.LLM_CONTRACT_VERSION,
        .backend = .metal,
        .group_name = "zero-caps",
        .entry = .{ .name = "zero.caps.add", .target = .{ .endpoint = "metal" } },
        .kind = .capability_only,
        .bundle = .{ .fn_name_z = "zero.caps.add", .math_mode = .fast },
        .capabilities = .{
            .dtypes = .{ .mask = 0 },
            .math_orders_mask = 0,
            .weight_formats_mask = 0,
            .state_modes_mask = 0,
        },
    });
    try reg_zero.registerKernel(.{
        .op_id = llm.opId(.cast),
        .contract_version = llm.LLM_CONTRACT_VERSION,
        .backend = .metal,
        .group_name = "zero-caps",
        .entry = .{ .name = "zero.caps.cast.empty_dtypes", .target = .{ .endpoint = "metal" } },
        .kind = .capability_only,
        .bundle = .{ .fn_name_z = "zero.caps.cast.empty_dtypes", .math_mode = .fast },
        .capabilities = .{
            .dtypes = .{ .mask = 0 },
            .math_orders_mask = llm.mathOrderBit(.fast_lossless),
            .weight_formats_mask = llm.weightFormatBit(.bf16_nt),
            .state_modes_mask = llm.stateModeBit(.none),
        },
    });
    try reg_zero.registerKernel(.{
        .op_id = llm.opId(.combine),
        .contract_version = llm.LLM_CONTRACT_VERSION,
        .backend = .metal,
        .group_name = "zero-caps",
        .entry = .{ .name = "zero.caps.combine.empty_state", .target = .{ .endpoint = "metal" } },
        .kind = .capability_only,
        .bundle = .{ .fn_name_z = "zero.caps.combine.empty_state", .math_mode = .fast },
        .capabilities = .{
            .dtypes = qs.op_contract.DTypeSet.only(.bfloat16),
            .math_orders_mask = llm.mathOrderBit(.fast_lossless),
            .weight_formats_mask = llm.weightFormatBit(.bf16_nt),
            .state_modes_mask = 0,
        },
    });
    try reg_zero.freeze();
    const zero_mo_err = (try llm.preflightWithRegistry(reg_zero, &metal_prof, .metal, .fast_lossless, &.{
        .{ .layer = 0, .op = .add, .dtype = .bfloat16 },
    })).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_math_order, zero_mo_err.reason);
    const zero_dt_err = (try llm.preflightWithRegistry(reg_zero, &metal_prof, .metal, .fast_lossless, &.{
        .{ .layer = 0, .op = .cast, .dtype = .bfloat16, .weight_format = .bf16_nt, .state_mode = .none },
    })).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_dtype, zero_dt_err.reason);
    const zero_sm_err = (try llm.preflightWithRegistry(reg_zero, &metal_prof, .metal, .fast_lossless, &.{
        .{ .layer = 0, .op = .combine, .dtype = .bfloat16, .weight_format = .bf16_nt, .state_mode = .none },
    })).?;
    try std.testing.expectEqual(llm.PreflightReason.unsupported_state_mode, zero_sm_err.reason);
    try reg_zero.shutdown();
}

test "llm preflight: exhaustive 19,968-tuple comparison against legacy preflightOne locks exact diff set" {
    const llm = qs.llm;

    // Frozen migration oracle mirroring the pre-registry backend switch; keep frozen as a regression baseline.
    const LegacyRef = struct {
        fn check(backend: qs.BackendKind, order: qs.MathOrder, r: llm.Requirement) ?llm.PreflightReason {
            switch (backend) {
                .hip, .rdna4_hsa => return .unsupported_backend,
                .cuda => {
                    if (order != .fast_lossless) return .unsupported_math_order;
                    if (r.op != .rms_norm and r.op != .gated) return .unsupported_op;
                    if (r.op == .rms_norm and r.dtype != .float32 and r.dtype != .bfloat16) return .unsupported_dtype;
                    if (r.op == .gated and r.dtype != .bfloat16) return .unsupported_dtype;
                    if (r.weight_format != null) return .unsupported_weight_format;
                    if (r.state_mode == .recurrent) return .unsupported_state_mode;
                },
                .metal => {
                    const dtype_ok = switch (r.op) {
                        .gather, .rms_norm, .cast, .rope => r.dtype == .bfloat16 or r.dtype == .float32,
                        else => r.dtype == .bfloat16,
                    };
                    if (!dtype_ok) return .unsupported_dtype;
                    if (r.weight_format) |wf| {
                        if (r.op != .linear and r.op != .grouped_linear) return .unsupported_weight_format;
                        if (wf != .bf16_nt and wf != .bf16_nn and wf != .q4_g64_affine) return .unsupported_weight_format;
                    }
                    const state_ok = switch (r.op) {
                        .attention, .append_kv => r.state_mode == .none or r.state_mode == .contiguous_kv or r.state_mode == .paged_kv,
                        .recurrent => r.state_mode == .none or r.state_mode == .recurrent,
                        else => r.state_mode == .none,
                    };
                    if (!state_ok) return .unsupported_state_mode;
                },
            }
            return null;
        }
    };

    const backends = std.enums.values(qs.BackendKind);
    const orders = std.enums.values(qs.MathOrder);
    const ops = std.enums.values(llm.Op);
    const dtypes = std.enums.values(qs.DType);
    const wfs = [_]?qs.ext.llm.QuantFormat{ null, .bf16_nt, .bf16_nn, .q4_g64_affine };
    const sms = std.enums.values(llm.StateMode);

    var total: usize = 0;
    var diff_a_count: usize = 0;
    var diff_b_count: usize = 0;
    var newly_accepted: usize = 0;
    var unexpected_diff: usize = 0;

    for (backends) |be| {
        for (orders) |ord| {
            for (ops) |op| {
                for (dtypes) |dt| {
                    for (wfs) |wf| {
                        for (sms) |sm| {
                            total += 1;
                            const req: llm.Requirement = .{
                                .layer = 0,
                                .op = op,
                                .dtype = dt,
                                .weight_format = wf,
                                .state_mode = sm,
                            };
                            const old_r = LegacyRef.check(be, ord, req);
                            const new_err = llm.preflight(be, ord, &.{req});
                            const new_r: ?llm.PreflightReason = if (new_err) |e| e.reason else null;

                            if (old_r == new_r) continue;

                            if (old_r != null and new_r == null) {
                                newly_accepted += 1;
                                continue;
                            }

                            // Diff (a): CUDA rms_norm/gated with KV state_mode was over-accepted on main;
                            // registry refuses with .unsupported_state_mode (SM_NONE).
                            const is_diff_a = be == .cuda and
                                ord == .fast_lossless and
                                ((op == .rms_norm and (dt == .bfloat16 or dt == .float32)) or (op == .gated and dt == .bfloat16)) and
                                wf == null and
                                (sm == .contiguous_kv or sm == .paged_kv) and
                                old_r == null and
                                new_r == .unsupported_state_mode;
                            if (is_diff_a) {
                                diff_a_count += 1;
                                continue;
                            }

                            // Diff (b): CUDA with .mlx and an op CUDA lacks: main checked order before op
                            // (.unsupported_math_order); registry probes op before order (.unsupported_op).
                            const is_diff_b = be == .cuda and
                                ord == .mlx and
                                op != .rms_norm and op != .gated and
                                old_r == .unsupported_math_order and
                                new_r == .unsupported_op;
                            if (is_diff_b) {
                                diff_b_count += 1;
                                continue;
                            }

                            unexpected_diff += 1;
                        }
                    }
                }
            }
        }
    }

    try std.testing.expectEqual(@as(usize, 19968), total);
    try std.testing.expectEqual(@as(usize, 0), newly_accepted);
    try std.testing.expectEqual(@as(usize, 0), unexpected_diff);
    // Diff (a): (rms_norm: 2 dtypes + gated: 1 dtype) * 2 KV state modes = 6 tuples.
    try std.testing.expectEqual(@as(usize, 6), diff_a_count);
    // Diff (b): 11 unimplemented CUDA ops * 12 dtypes * 4 weight_formats * 4 state_modes = 2112 tuples.
    try std.testing.expectEqual(@as(usize, 2112), diff_b_count);
}

test "llm preflight: every capability_only built-in is a subset of its launcher OpContract (or named unmigrated ops.* exception)" {
    const llm = qs.llm;
    const ext_llm = qs.ext.llm;
    const ops_mod = qs.ops;
    const DTypeSet = qs.op_contract.DTypeSet;

    const Check = struct {
        fn expectSubset(actual: DTypeSet, contract_allowed: DTypeSet) !void {
            if ((actual.mask & ~contract_allowed.mask) != 0) return error.CapabilitiesExceedOpContract;
        }

        fn verifySpec(spec: @TypeOf(llm.preflight_mod.BUILTIN_LLM_KERNELS[0])) !void {
            const caps = spec.capabilities;
            switch (spec.backend) {
                .metal => switch (spec.op) {
                    .gather => {
                        // Migrated launcher: Step.gather -> `ops.embedTake` (`embed_take_tile_contract`).
                        try std.testing.expect(ops_mod.embed_take_tile_contract.kernels.get(.vec16_bf16).len > 0);
                        try std.testing.expect(ops_mod.embed_take_tile_contract.kernels.get(.scalar_bf16).len > 0);
                        try std.testing.expect(ops_mod.embed_take_tile_contract.kernels.get(.scalar_f32).len > 0);
                        try expectSubset(caps.dtypes, ops_mod.embed_take_tile_contract.args.get(.table).dtypes);
                        try std.testing.expectEqual(llm.stateModeBit(.none), caps.state_modes_mask);
                    },
                    .rms_norm => {
                        // Two migrated launchers on Metal:
                        // 1. `ext.llm.rmsNormResidual` (`rms_norm_residual_contract`: bfloat16).
                        // 2. `ops.rmsNorm` (`rms_norm_contract`: bfloat16 + float32).
                        const fused_dt = ext_llm.rms_norm_residual_contract.args.get(.x).dtypes;
                        try expectSubset(fused_dt, caps.dtypes);
                        try std.testing.expect(ext_llm.rms_norm_residual_contract.kernels.get(.metal).len > 0);
                        try std.testing.expect(ops_mod.rms_norm_contract.kernels.get(.metal_fast).len > 0);
                        try std.testing.expect(ops_mod.rms_norm_contract.kernels.get(.metal_mlx).len > 0);
                        const ops_rms_dt = ops_mod.rms_norm_contract.args.get(.x).dtypes;
                        try expectSubset(caps.dtypes, .{ .mask = fused_dt.mask | ops_rms_dt.mask });
                        try std.testing.expectEqual(llm.stateModeBit(.none), caps.state_modes_mask);
                    },
                    .linear => {
                        // Migrated launchers: Step.linear -> `ext.llm.quantLinear` (`quant_linear_contract`)
                        // forwarding to `ops.bf16GemmNt` / `ops.bf16GemmNn` / `ops.q4G64Gemm`.
                        try std.testing.expect(ext_llm.quant_linear_contract.kernels.get(.bf16_nt).len > 0);
                        try std.testing.expect(ext_llm.quant_linear_contract.kernels.get(.bf16_nn).len > 0);
                        try std.testing.expect(ext_llm.quant_linear_contract.kernels.get(.q4_g64_affine).len > 0);
                        try expectSubset(caps.dtypes, ext_llm.quant_linear_contract.args.get(.x).dtypes);
                        try expectSubset(caps.dtypes, qs.ops.bf16_gemm_nt_contract.args.get(.x).dtypes);
                        try expectSubset(caps.dtypes, qs.ops.bf16_gemm_nn_contract.args.get(.x).dtypes);
                        try expectSubset(caps.dtypes, qs.ops.q4_g64_gemm_contract.args.get(.x).dtypes);
                        try std.testing.expectEqual(llm.stateModeBit(.none), caps.state_modes_mask);
                    },
                    .gated => {
                        // Migrated launcher: Step.gated -> `ext.llm.fusedGateUp` (`fused_gate_up_contract`, Metal route).
                        try std.testing.expect(ext_llm.fused_gate_up_contract.kernels.get(.metal).len > 0);
                        try expectSubset(caps.dtypes, ext_llm.fused_gate_up_contract.args.get(.gate_up).dtypes);
                        try std.testing.expectEqual(llm.stateModeBit(.none), caps.state_modes_mask);
                    },
                    .add => {
                        // Migrated launcher: Step.add / Step.elemwiseBinary -> `ops.elemwiseBf16` (`elemwise_bf16_contract`).
                        try std.testing.expect(ops_mod.elemwise_bf16_contract.kernels.get(.metal_v8).len > 0);
                        try std.testing.expect(ops_mod.elemwise_bf16_contract.kernels.get(.metal_scalar).len > 0);
                        try expectSubset(caps.dtypes, ops_mod.elemwise_bf16_contract.args.get(.a).dtypes);
                        try std.testing.expectEqual(llm.stateModeBit(.none), caps.state_modes_mask);
                    },
                    .rope => {
                        // Two migrated launchers on Metal:
                        // 1. `ext.llm.ropePositions` (`rope_positions_contract`: bfloat16 + float32).
                        // 2. `ops.rope` (`rope_contract`: bfloat16 + float32).
                        try std.testing.expect(ext_llm.rope_positions_contract.kernels.get(.metal_bf16).len > 0);
                        try std.testing.expect(ext_llm.rope_positions_contract.kernels.get(.metal_f32).len > 0);
                        try std.testing.expect(ops_mod.rope_contract.kernels.get(.metal_fast_bf16).len > 0);
                        try std.testing.expect(ops_mod.rope_contract.kernels.get(.metal_mlx_bf16).len > 0);
                        try std.testing.expect(ops_mod.rope_contract.kernels.get(.metal_f32).len > 0);
                        try std.testing.expect(ops_mod.rope_contract.kernels.get(.metal_mlx_f32).len > 0);
                        try expectSubset(caps.dtypes, ext_llm.rope_positions_contract.args.get(.x).dtypes);
                        try expectSubset(caps.dtypes, ops_mod.rope_contract.args.get(.x).dtypes);
                        try std.testing.expectEqual(llm.stateModeBit(.none), caps.state_modes_mask);
                    },
                    .attention => {
                        // Public Metal attention paths (#225 Lane A):
                        // 1. Dense GQA launcher `ext.llm.denseGqaAttention` (`dense_gqa_attn_contract`).
                        // 2. Named unmigrated launcher exception: `ops.sdpa` (bfloat16).
                        // 3. Ledger-backed paged GQA attention via `qs.kv.KvPool` + `Step.pagedAttention` (`src/kv/kernels.zig`).
                        try std.testing.expect(ext_llm.dense_gqa_attn_contract.kernels.get(.metal).len > 0);
                        try expectSubset(caps.dtypes, ext_llm.dense_gqa_attn_contract.args.get(.q).dtypes);
                        // State modes: dense, contiguous KV, and Ledger-backed paged KV; recurrent is forbidden.
                        const allowed_sm = llm.stateModeBit(.none) | llm.stateModeBit(.contiguous_kv) | llm.stateModeBit(.paged_kv);
                        try std.testing.expectEqual(@as(u8, 0), caps.state_modes_mask & ~allowed_sm);
                    },
                    .append_kv => {
                        // Public Metal KV append paths (#225 Lane A):
                        // 1. Contiguous KV launcher `ops.kvAppendPairBf16` (`kv_append_pair_contract`).
                        // 2. Ledger-backed paged KV append via `qs.kv.KvPool` + `Step.{pagedAppend,ropePagedAppend}` (`src/kv/kernels.zig`).
                        try std.testing.expect(ops_mod.kv_append_pair_contract.kernels.get(.fused).len > 0);
                        try std.testing.expect(ops_mod.kv_append_pair_contract.kernels.get(.split).len > 0);
                        try expectSubset(caps.dtypes, ops_mod.kv_append_pair_contract.args.get(.k_src).dtypes);
                        const allowed_sm = llm.stateModeBit(.none) | llm.stateModeBit(.contiguous_kv) | llm.stateModeBit(.paged_kv);
                        try std.testing.expectEqual(@as(u8, 0), caps.state_modes_mask & ~allowed_sm);
                    },
                    .top_k => {
                        // Migrated launcher: Step.topK -> `ext.llm.moeRouteTopK` (`moe_route_topk_contract`).
                        try std.testing.expect(ext_llm.moe_route_topk_contract.kernels.get(.metal_f32).len > 0);
                        try expectSubset(caps.dtypes, ext_llm.moe_route_topk_contract.args.get(.logits).dtypes);
                        try std.testing.expectEqual(llm.stateModeBit(.none), caps.state_modes_mask);
                    },
                    .grouped_linear => {
                        // Migrated launcher: Step.groupedLinear -> `ext.llm.dispatchGrouped` (`grouped_contract`).
                        try std.testing.expect(ext_llm.grouped_contract.kernels.get(.metal_bf16).len > 0);
                        try std.testing.expect(ext_llm.grouped_contract.kernels.get(.metal_q4).len > 0);
                        try expectSubset(caps.dtypes, ext_llm.grouped_contract.args.get(.x).dtypes);
                        const w_dtypes = ext_llm.grouped_contract.args.get(.weight).dtypes;
                        if ((caps.weight_formats_mask & (llm.weightFormatBit(.bf16_nt) | llm.weightFormatBit(.bf16_nn))) != 0) {
                            try std.testing.expect(w_dtypes.contains(.bfloat16));
                        }
                        if ((caps.weight_formats_mask & llm.weightFormatBit(.q4_g64_affine)) != 0) {
                            try std.testing.expect(w_dtypes.contains(.uint32));
                        }
                        try std.testing.expectEqual(llm.stateModeBit(.none), caps.state_modes_mask);
                    },
                    .combine => {
                        // Migrated launcher: Step.combine -> `ext.llm.dispatchCombine` (`combine_contract`).
                        try std.testing.expect(ext_llm.combine_contract.kernels.get(.metal).len > 0);
                        try expectSubset(caps.dtypes, ext_llm.combine_contract.args.get(.x).dtypes);
                        try std.testing.expectEqual(llm.stateModeBit(.none), caps.state_modes_mask);
                    },
                    .recurrent => {
                        // Migrated launcher: Step.recurrent -> `ext.llm.gdnStep` (`gdn_step_contract`).
                        try std.testing.expect(ext_llm.gdn_step_contract.kernels.get(.metal).len > 0);
                        try expectSubset(caps.dtypes, ext_llm.gdn_step_contract.args.get(.q).dtypes);
                        const allowed_sm = llm.stateModeBit(.none) | llm.stateModeBit(.recurrent);
                        try std.testing.expectEqual(@as(u8, 0), caps.state_modes_mask & ~allowed_sm);
                    },
                    .cast => {
                        // Migrated launcher: Step.cast -> `ops.cast` (`cast_contract`).
                        try std.testing.expect(ops_mod.cast_contract.kernels.get(.bf16_to_f32).len > 0);
                        try std.testing.expect(ops_mod.cast_contract.kernels.get(.f32_to_bf16).len > 0);
                        try expectSubset(caps.dtypes, ops_mod.cast_contract.args.get(.src).dtypes);
                        try std.testing.expectEqual(llm.stateModeBit(.none), caps.state_modes_mask);
                    },
                },
                .cuda => switch (spec.op) {
                    .rms_norm => {
                        // Migrated launcher: Step.rmsNorm -> `ops.rmsNorm` (`rms_norm_contract`, CUDA route).
                        try std.testing.expect(ops_mod.rms_norm_contract.kernels.get(.cuda).len > 0);
                        try expectSubset(caps.dtypes, ops_mod.rms_norm_contract.args.get(.x).dtypes);
                        try std.testing.expectEqual(llm.stateModeBit(.none), caps.state_modes_mask);
                    },
                    .gated => {
                        // Migrated launcher: Step.gated -> `ext.llm.fusedGateUp` (`fused_gate_up_contract`, CUDA route).
                        try std.testing.expect(ext_llm.fused_gate_up_contract.kernels.get(.cuda).len > 0);
                        try expectSubset(caps.dtypes, ext_llm.fused_gate_up_contract.args.get(.gate_up).dtypes);
                        try std.testing.expectEqual(llm.stateModeBit(.none), caps.state_modes_mask);
                    },
                    else => return error.UnexpectedCudaBuiltinSpec,
                },
                .hip, .rdna4_hsa => return error.UnexpectedBuiltinBackendSpec,
            }
        }
    };

    var checked: usize = 0;
    for (llm.preflight_mod.BUILTIN_LLM_KERNELS) |spec| {
        try Check.verifySpec(spec);
        checked += 1;
    }
    try std.testing.expectEqual(llm.preflight_mod.BUILTIN_LLM_KERNELS.len, checked);

    // Mutant check: widening a capability_only built-in's dtypes beyond its launcher OpContract must fail.
    var widened = llm.preflight_mod.BUILTIN_LLM_KERNELS[0];
    for (llm.preflight_mod.BUILTIN_LLM_KERNELS) |spec| {
        if (spec.backend == .metal and spec.op == .gated) {
            widened = spec;
            break;
        }
    }
    try std.testing.expectEqual(llm.Op.gated, widened.op);
    widened.capabilities.dtypes.mask |= DTypeSet.only(.float16).mask;
    try std.testing.expectError(error.CapabilitiesExceedOpContract, Check.verifySpec(widened));
}

test "probeKernel selects dispatchable entries ahead of capability_only entries and falls back cleanly" {
    const allocator = std.testing.allocator;
    const kg_reg = qs.kernel_groups;

    const metal_profile = testM5Profile();

    const disp_caps: kg_reg.KernelCapabilities = .{
        .dtypes = .{ .mask = (@as(u32, 1) << @backingInt(qs.DType.bfloat16)) | (@as(u32, 1) << @backingInt(qs.DType.float16)) },
        .weight_formats_mask = 0x1,
        .state_modes_mask = 0x1,
        .math_orders_mask = 0x1,
    };
    const cap_only_caps: kg_reg.KernelCapabilities = .{
        .dtypes = .{ .mask = (@as(u32, 1) << @backingInt(qs.DType.bfloat16)) },
        .weight_formats_mask = 0x1,
        .state_modes_mask = 0x1,
        .math_orders_mask = 0x1,
    };

    const reg = try qs.ext.Registry.create(allocator);
    defer {
        reg.shutdown() catch {};
        reg.deinit();
    }

    // Register a higher-priority, higher-tier capability_only entry (gpu_family=apple10, priority 500, v1.2)
    // alongside a lower-priority, broader dispatchable entry (vendor=apple, priority 10, v1.0).
    try reg.registerKernel(.{
        .group_name = "plugin-llm-disp",
        .op_id = "llm.rms_norm",
        .contract_version = .{ .major = 1, .minor = 0 },
        .backend = .metal,
        .entry = .{
            .name = "dispatchable_low_prio",
            .target = .{
                .vendor = .apple,
                .endpoint = "metal",
            },
        },
        .kind = .dispatchable,
        .bundle = testMslBundle("qs_rms_norm_plugin", "kernel void qs_rms_norm_plugin() {}"),
        .capabilities = disp_caps,
    });
    try reg.registerKernel(.{
        .group_name = "builtin-llm-cap",
        .op_id = "llm.rms_norm",
        .contract_version = .{ .major = 1, .minor = 2 },
        .backend = .metal,
        .entry = .{
            .name = "cap_only_high_prio",
            .fallback = "dispatchable_low_prio",
            .target = .{
                .vendor = .apple,
                .endpoint = "metal",
                .gpu_family = "apple10",
            },
        },
        .kind = .capability_only,
        .bundle = .{
            .fn_name_z = "qs_rms_norm_bf16",
            .math_mode = .precise,
        },
        .capabilities = cap_only_caps,
    });

    // Also register an op where the only dispatchable entry fails preflight (no Metal source/metallib)
    // alongside an admissible capability_only entry.
    try reg.registerKernel(.{
        .group_name = "builtin-cast-cap",
        .op_id = "llm.cast",
        .contract_version = .{ .major = 1, .minor = 0 },
        .backend = .metal,
        .entry = .{
            .name = "cast_cap_only",
            .target = .{
                .vendor = .apple,
                .endpoint = "metal",
            },
        },
        .kind = .capability_only,
        .bundle = .{
            .fn_name_z = "qs_cast_bf16",
            .math_mode = .precise,
        },
        .capabilities = cap_only_caps,
    });
    try reg.registerKernel(.{
        .group_name = "plugin-cast-bad-disp",
        .op_id = "llm.cast",
        .contract_version = .{ .major = 1, .minor = 0 },
        .backend = .metal,
        .entry = .{
            .name = "cast_bad_disp",
            .fallback = "cast_cap_only",
            .target = .{
                .vendor = .apple,
                .endpoint = "metal",
                .gpu_family = "apple10",
            },
        },
        .kind = .dispatchable,
        .bundle = .{
            .fn_name_z = "qs_cast_cuda_only",
            .cuda_source = "extern \"C\" __global__ void qs_cast_cuda_only() {}",
            .math_mode = .precise,
        },
        .capabilities = disp_caps,
    });
    // Also register an op with ONLY a capability_only entry (no dispatchable entries at all).
    try reg.registerKernel(.{
        .group_name = "builtin-add-cap",
        .op_id = "llm.add",
        .contract_version = .{ .major = 1, .minor = 0 },
        .backend = .metal,
        .entry = .{
            .name = "add_cap_only",
            .target = .{
                .vendor = .apple,
                .endpoint = "metal",
            },
        },
        .kind = .capability_only,
        .bundle = .{
            .fn_name_z = "qs_add_bf16",
            .math_mode = .precise,
        },
        .capabilities = cap_only_caps,
    });
    const req_rms_v10: kg_reg.OpRequirement = .{
        .op_id = "llm.rms_norm",
        .min_contract = .{ .major = 1, .minor = 0 },
        .backend = .metal,
    };

    // Probing before freeze() must fail closed with NotFrozen and leave zero active readers.
    try std.testing.expectError(qs.Error.NotFrozen, reg.probeKernel(&metal_profile, null, req_rms_v10));
    try std.testing.expectEqual(@as(u64, 0), reg.activeReaderCount());

    try reg.freeze();

    // 1. When min_contract v1.0 admits both, probeKernel MUST pick the dispatchable entry
    //    and report the exact same contract_version + capabilities as resolveDispatchTable.
    const res_disp = (try reg.probeKernel(&metal_profile, null, req_rms_v10)) orelse
        return error.ExpectedDispatchableProbeHit;
    try std.testing.expectEqual(@as(u64, 0), reg.activeReaderCount());
    {
        const tbl_rms = try reg.resolveDispatchTable(allocator, .{
            .device = &metal_profile,
            .explicit_endpoint = null,
            .requirements = &.{req_rms_v10},
            .kernel_pins = &.{},
        });
        defer tbl_rms.deinit();
        const resolved_rms = try tbl_rms.get(0);
        try std.testing.expectEqualStrings("llm.rms_norm", resolved_rms.op_id);
        try std.testing.expectEqual(resolved_rms.contract_version, res_disp.contract_version);
        try std.testing.expectEqual(resolved_rms.capabilities, res_disp.capabilities);
    }
    try std.testing.expectEqual(@as(u64, 0), reg.activeReaderCount());
    try std.testing.expectEqual(@as(u16, 0), res_disp.contract_version.minor);
    try std.testing.expectEqual(disp_caps.dtypes.mask, res_disp.capabilities.dtypes.mask);

    // 2. When min_contract v1.2 excludes the dispatchable entry (v1.0 < v1.2),
    //    resolveDispatchTable rejects (no admissible dispatchable kernel) and probeKernel
    //    falls back to the admissible capability_only entry.
    const req_rms_v12: kg_reg.OpRequirement = .{
        .op_id = "llm.rms_norm",
        .min_contract = .{ .major = 1, .minor = 2 },
        .backend = .metal,
    };
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolveDispatchTable(allocator, .{
        .device = &metal_profile,
        .explicit_endpoint = null,
        .requirements = &.{req_rms_v12},
        .kernel_pins = &.{},
    }));
    const res_cap = (try reg.probeKernel(&metal_profile, null, req_rms_v12)) orelse
        return error.ExpectedCapabilityFallbackHit;
    try std.testing.expectEqual(@as(u16, 2), res_cap.contract_version.minor);
    try std.testing.expectEqual(cap_only_caps.dtypes.mask, res_cap.capabilities.dtypes.mask);

    // 3. When the dispatchable entry fails preflight for Metal, resolveDispatchTable rejects
    //    with the preflight error and probeKernel falls back to the admissible capability_only entry.
    const req_cast: kg_reg.OpRequirement = .{
        .op_id = "llm.cast",
        .min_contract = .{ .major = 1, .minor = 0 },
        .backend = .metal,
    };
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolveDispatchTable(allocator, .{
        .device = &metal_profile,
        .explicit_endpoint = null,
        .requirements = &.{req_cast},
        .kernel_pins = &.{},
    }));
    const res_preflight_fb = (try reg.probeKernel(&metal_profile, null, req_cast)) orelse
        return error.ExpectedPreflightFallbackHit;
    try std.testing.expectEqual(cap_only_caps.dtypes.mask, res_preflight_fb.capabilities.dtypes.mask);

    // 4. When only capability_only exists, resolveDispatchTable returns FunctionNotFound
    //    and probeKernel returns the capability_only entry.
    const req_add: kg_reg.OpRequirement = .{
        .op_id = "llm.add",
        .min_contract = .{ .major = 1, .minor = 0 },
        .backend = .metal,
    };
    try std.testing.expectError(qs.Error.FunctionNotFound, reg.resolveDispatchTable(allocator, .{
        .device = &metal_profile,
        .explicit_endpoint = null,
        .requirements = &.{req_add},
        .kernel_pins = &.{},
    }));
    const res_add = (try reg.probeKernel(&metal_profile, null, req_add)) orelse
        return error.ExpectedCapOnlyProbeHit;
    try std.testing.expectEqual(cap_only_caps, res_add.capabilities);
    try std.testing.expectEqual(@as(u64, 0), reg.activeReaderCount());

    // 5. When min_contract v1.3 exceeds the only capability_only entry (v1.2), both
    //    resolveDispatchTable (error) and probeKernel (null) reject it.
    const req_rms_v13: kg_reg.OpRequirement = .{
        .op_id = "llm.rms_norm",
        .min_contract = .{ .major = 1, .minor = 3 },
        .backend = .metal,
    };
    try std.testing.expectError(qs.Error.UnsupportedOperation, reg.resolveDispatchTable(allocator, .{
        .device = &metal_profile,
        .explicit_endpoint = null,
        .requirements = &.{req_rms_v13},
        .kernel_pins = &.{},
    }));
    try std.testing.expect((try reg.probeKernel(&metal_profile, null, req_rms_v13)) == null);
    try std.testing.expectEqual(@as(u64, 0), reg.activeReaderCount());

    // 6. After shutdown(), probeKernel fails closed with Closed and leaves zero active readers.
    try reg.shutdown();
    try std.testing.expectError(qs.Error.Closed, reg.probeKernel(&metal_profile, null, req_rms_v10));
    try std.testing.expectEqual(@as(u64, 0), reg.activeReaderCount());
}

test "metal_units: single-owner table invariants, compileOptions JIT macro parity (B-T8), and embedded metallibs" {
    const mu = qs.metal_units;

    // Every unit must have a unique non-empty name, non-empty bytes, and non-empty modes.
    try std.testing.expect(mu.units.len >= 14);
    for (mu.units, 0..) |u, i| {
        try std.testing.expect(u.name.len > 0);
        try std.testing.expect(u.source.len > 0);
        try std.testing.expect(u.modes.len > 0);
        for (mu.units[i + 1 ..]) |other| {
            try std.testing.expect(!std.mem.eql(u8, u.name, other.name));
        }
    }

    // B-T8: compileOptions is the single owner of AOT/JIT math flags and macros across all 3 modes (no relaxed).
    const opt_prec = mu.compileOptions(.precise, .metal3_2);
    try std.testing.expectEqualStrings("-std=metal3.2", opt_prec.std_flag);
    try std.testing.expectEqualStrings("-fmetal-math-mode=safe", opt_prec.metal_math_mode_flag);
    try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=precise", opt_prec.metal_fp32_functions_flag);
    try std.testing.expectEqual(mu.MetalApiMathMode.safe, opt_prec.metal_api_math_mode);
    try std.testing.expectEqual(mu.MetalFpFunctions.precise, opt_prec.metal_fp_functions);
    try std.testing.expectEqual(mu.MACRO_REQUIRE_PRECISE, opt_prec.macro_mask);
    try std.testing.expectEqual(@as(u32, 0x00030002), opt_prec.lang_ver);
    try std.testing.expectEqual(@as(usize, 1), opt_prec.macros.len);
    try std.testing.expectEqualStrings("-DQS_REQUIRE_PRECISE=1", opt_prec.macros[0]);

    const opt_mlx = mu.compileOptions(.mlx_safe, .metal3_2);
    try std.testing.expectEqualStrings("-fmetal-math-mode=safe", opt_mlx.metal_math_mode_flag);
    try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=fast", opt_mlx.metal_fp32_functions_flag);
    try std.testing.expectEqual(mu.MetalApiMathMode.safe, opt_mlx.metal_api_math_mode);
    try std.testing.expectEqual(mu.MetalFpFunctions.fast, opt_mlx.metal_fp_functions);
    try std.testing.expectEqual(mu.MACRO_REQUIRE_PRECISE | mu.MACRO_FP_CONTRACT_ON, opt_mlx.macro_mask);
    try std.testing.expectEqual(@as(u32, 0x00030002), opt_mlx.lang_ver);
    try std.testing.expectEqual(@as(usize, 2), opt_mlx.macros.len);
    try std.testing.expectEqualStrings("-DQS_REQUIRE_PRECISE=1", opt_mlx.macros[0]);
    try std.testing.expectEqualStrings("-DQS_FP_CONTRACT_ON=1", opt_mlx.macros[1]);

    const opt_stock = mu.compileOptions(.mlx_stock, .metal3_2);
    try std.testing.expectEqualStrings("-fmetal-math-mode=safe", opt_stock.metal_math_mode_flag);
    try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=precise", opt_stock.metal_fp32_functions_flag);
    try std.testing.expectEqual(mu.MetalApiMathMode.safe, opt_stock.metal_api_math_mode);
    try std.testing.expectEqual(mu.MetalFpFunctions.precise, opt_stock.metal_fp_functions);
    try std.testing.expectEqual(mu.MACRO_REQUIRE_PRECISE | mu.MACRO_FP_CONTRACT_ON, opt_stock.macro_mask);
    try std.testing.expectEqual(@as(u32, 0x00030002), opt_stock.lang_ver);
    try std.testing.expectEqual(@as(usize, 2), opt_stock.macros.len);
    try std.testing.expectEqualStrings("-DQS_REQUIRE_PRECISE=1", opt_stock.macros[0]);
    try std.testing.expectEqualStrings("-DQS_FP_CONTRACT_ON=1", opt_stock.macros[1]);

    const opt_fast = mu.compileOptions(.fast, .metal4_0);
    try std.testing.expectEqualStrings("-std=metal4.0", opt_fast.std_flag);
    try std.testing.expectEqualStrings("-fmetal-math-mode=fast", opt_fast.metal_math_mode_flag);
    try std.testing.expectEqualStrings("-fmetal-math-fp32-functions=fast", opt_fast.metal_fp32_functions_flag);
    try std.testing.expectEqual(mu.MetalApiMathMode.fast, opt_fast.metal_api_math_mode);
    try std.testing.expectEqual(mu.MetalFpFunctions.fast, opt_fast.metal_fp_functions);
    try std.testing.expectEqual(mu.MACRO_FAST_MATH, opt_fast.macro_mask);
    try std.testing.expectEqual(@as(u32, 0x00040000), opt_fast.lang_ver);
    try std.testing.expectEqual(@as(usize, 1), opt_fast.macros.len);
    try std.testing.expectEqualStrings("-DQS_FAST_MATH=1", opt_fast.macros[0]);

    // #520 MM-3: committed `packages/groups/common/math-mode-args.tsv` matches `math_mode.spec` byte-for-byte.
    {
        const a = std.testing.allocator;
        const io = std.testing.io;
        const on_disk = try std.Io.Dir.cwd().readFileAlloc(io, "packages/groups/common/math-mode-args.tsv", a, .limited(64 * 1024));
        defer a.free(on_disk);

        var expected: std.ArrayListUnmanaged(u8) = .empty;
        defer expected.deinit(a);
        try expected.appendSlice(
            a,
            "# Single-owner compiler flags derived from src/backend/math_mode.zig (#520 MM-3).\n" ++
                "# Verified byte-for-byte against math_mode.spec(mode, target).cli_flags by qs-test.\n",
        );
        const rows = [_]struct { target: qs.math_mode.Target, mode: qs.MathMode }{
            .{ .target = .metal_cli, .mode = .fast },
            .{ .target = .metal_cli, .mode = .precise },
            .{ .target = .metal_cli, .mode = .mlx_safe },
            .{ .target = .metal_cli, .mode = .mlx_stock },
            .{ .target = .nvrtc, .mode = .fast },
            .{ .target = .nvrtc, .mode = .precise },
            .{ .target = .zig_nvptx, .mode = .fast },
            .{ .target = .zig_nvptx, .mode = .precise },
        };
        for (rows) |r| {
            const sp = try qs.math_mode.spec(r.mode, r.target);
            try expected.appendSlice(a, @tagName(r.target));
            try expected.append(a, '\t');
            try expected.appendSlice(a, r.mode.name());
            try expected.append(a, '\t');
            for (sp.cli_flags, 0..) |fl, i| {
                if (i > 0) try expected.append(a, ' ');
                try expected.appendSlice(a, fl);
            }
            try expected.append(a, '\n');
        }
        try std.testing.expectEqualStrings(expected.items, on_disk);
    }

    // Runtime kernel-group bundle bytes match the table byte-for-byte (G01, G02, argmax_partials, fusion standalone).
    const llm_core_b = qs.ext.llm.groupLlmCoreBundle(.metal, "qs_llm_greedy_argmax_bf16");
    try std.testing.expectEqualStrings(mu.get(.kg_llm_core).source, llm_core_b.msl_source.?);
    const llm_ap_b = qs.ext.llm.groupLlmArgmaxPartialsBundle(.metal, "qs_llm_argmax_partials_f32");
    try std.testing.expectEqualStrings(mu.get(.kg_llm_argmax_partials).source, llm_ap_b.msl_source.?);
    const llm_tr_b = qs.ext.llm.groupLlmTranscendentalBundle(.metal, "qs_llm_fused_gate_up_bf16");
    try std.testing.expectEqualStrings(mu.get(.kg_llm_transcendental).source, llm_tr_b.msl_source.?);
    const kg_fusion_standalone = @import("quickgroup_fusion_standalone_msl");
    try std.testing.expectEqualStrings(mu.get(.kg_fusion_moe_group_dedup).source, kg_fusion_standalone.MOE_GROUP_DEDUP_MSL);
    try std.testing.expectEqualStrings(mu.get(.kg_fusion_head_pick).source, kg_fusion_standalone.HEAD_PICK_MSL);
    try std.testing.expectEqualStrings(mu.get(.kg_fusion_rdna_decode_ops).source, kg_fusion_standalone.RDNA_DECODE_OPS_MSL);

    // MathMode is the single owner type from `src/backend/math_mode.zig` (zero copies).
    comptime {
        if (mu.MathMode != qs.types.MathMode) @compileError("metal_units.MathMode must be identical to types.MathMode");
        if (mu.MathMode != qs.math_mode.MathMode) @compileError("metal_units.MathMode must be identical to math_mode.MathMode");
    }

    // Single-owner table entry counts hold regardless of -Dprecompile-metal (#723 + #851).
    // Derive the expected static precompiled count from `mu.units` and `mu.UnitId` rather than
    // a hand-counted literal that goes stale whenever a new unit lands in `metal_units.zig`.
    const kg_fusion_msl = @import("quickgroup_fusion_msl");
    const precompiled_metallibs = @import("precompiled_metallibs");
    try std.testing.expectEqual(std.enums.values(mu.UnitId).len, mu.static_units.len);
    for (std.enums.values(mu.UnitId)) |id| {
        try std.testing.expectEqual(id, mu.get(id).id.?);
    }
    var observed_static_precompiled: usize = 0;
    for (mu.units) |u| {
        if (!u.is_generated and u.aot == .precompiled) {
            try std.testing.expect(u.modes.len > 0);
            for (u.modes) |m| try std.testing.expect(mu.expectsPrecompiled(u.source, m));
            observed_static_precompiled += u.modes.len;
        }
    }
    try std.testing.expect(observed_static_precompiled > 0);
    try std.testing.expectEqual(observed_static_precompiled, mu.expectedStaticPrecompiledEntryCount());
    try std.testing.expect(mu.generated_fusion_unit_count > 0);
    try std.testing.expectEqual(kg_fusion_msl.units.len, mu.generated_fusion_unit_count);
    try std.testing.expectEqual(
        mu.expectedStaticPrecompiledEntryCount() + mu.expectedGeneratedPrecompiledEntryCount(),
        mu.expectedPrecompiledEntryCount(),
    );

    // Every generated fusion unit emitted by qs-fusion-gen must be in the single `metal_units.units`
    // table with matching source bytes and declared math modes (#851).
    for (kg_fusion_msl.units) |fu| {
        var found = false;
        for (mu.units) |u| {
            if (u.is_generated and std.mem.eql(u8, u.name, fu.name)) {
                found = true;
                try std.testing.expectEqualStrings(fu.source, u.source);
                for (fu.modes) |fm| {
                    try std.testing.expect(mu.expectsPrecompiled(fu.source, mu.fusionMathMode(fm)));
                }
                break;
            }
        }
        if (!found) {
            std.debug.print("generated fusion unit '{s}' missing from metal_units.units\n", .{fu.name});
            return error.MissingGeneratedMetalUnit;
        }
    }

    // When precompilation is active (macOS default build), every static AND generated fusion
    // `(unit, mode)` entry must exist in `precompiled_metallibs` with valid MTLB bytes.
    if (precompiled_metallibs.precompile_enabled) {
        try std.testing.expectEqual(mu.expectedPrecompiledEntryCount(), precompiled_metallibs.entries.len);
        for (mu.units) |u| {
            if (u.aot != .precompiled) continue;
            const expected_sha = mu.sourceSha256(u.source);
            const expected_lv = u.metal_std.langVer();
            for (u.modes) |mode| {
                var matched_entry: ?precompiled_metallibs.Entry = null;
                for (precompiled_metallibs.entries) |e| {
                    if (e.math_mode == @backingInt(mode) and
                        e.lang_ver == expected_lv and
                        std.mem.eql(u8, &e.source_sha256, &expected_sha))
                    {
                        matched_entry = e;
                        break;
                    }
                }
                const entry = matched_entry orelse {
                    std.debug.print("missing precompiled metallib for unit '{s}' mode={s}\n", .{ u.name, mode.name() });
                    return error.MissingPrecompiledMetallib;
                };
                try std.testing.expect(std.mem.startsWith(u8, entry.metallib, "MTLB"));
            }
        }
    }

    // expectsPrecompiled recognizes static .rodata slices for declared modes and rejects undeclared modes / inline MSL.
    try std.testing.expect(mu.expectsPrecompiled(mu.get(.kg_elem_index_sort_quant).source, .mlx_safe));
    try std.testing.expect(!mu.expectsPrecompiled(mu.get(.kg_elem_index_sort_quant).source, .precise));
    try std.testing.expect(!mu.expectsPrecompiled(mu.get(.kg_elem_index_sort_quant).source, .fast));
    try std.testing.expect(mu.expectsPrecompiled(mu.get(.kg_ops_copy).source, .precise));
    try std.testing.expect(mu.expectsPrecompiled(mu.get(.kg_ops_layout).source, .precise));
    try std.testing.expect(mu.expectsPrecompiled(mu.get(.kg_ops_matmul_mlx).source, .mlx_safe));
    try std.testing.expect(mu.expectsPrecompiled(mu.get(.kg_ops_sdpa).source, .mlx_safe));
    try std.testing.expect(mu.expectsPrecompiled(mu.get(.qs_nax_ops).source, .mlx_safe));
    try std.testing.expect(!mu.expectsPrecompiled(mu.get(.qs_nax_ops).source, .fast));
    try std.testing.expect(mu.expectsPrecompiled(mu.get(.kg_attn_merge).source, .mlx_safe));

    // Single-owner math_mode.MathMode is shared directly by metal_units and runtime (no bridge needed).
    comptime std.debug.assert(mu.MathMode == qs.MathMode);
    for (std.enums.values(mu.UnitId)) |id| {
        try std.testing.expectEqual(mu.get(id).modes[0], mu.primaryMode(id));
    }
    try std.testing.expect(mu.elemUnitFor("qs_nonexistent_elem_kernel") == null);
    try std.testing.expect(mu.expectsPrecompiled(mu.get(.kg_attn_dense_nax_bf16).source, .precise));
    try std.testing.expect(mu.expectsPrecompiled(mu.get(.kg_attn_lane_bf16).source, .mlx_safe));
    try std.testing.expect(mu.expectsPrecompiled(mu.get(.kg_attn_qkv_packed_bf16).source, .mlx_safe));
    try std.testing.expect(mu.expectsPrecompiled(mu.get(.kg_llm_transcendental).source, .mlx_safe));

    // PR 0b (#922): every migrated Metal unit inlines qs_kernel.h with no unexpanded include marker,
    // and elemUnitFor resolves every quickgroup-elem entry to its single-owner Unit.
    for ([_]mu.UnitId{
        .kg_elem_index_sort_quant,
        .kg_ops_copy,
        .kg_ops_layout,
        .kg_ops_matmul,
        .kg_ops_matmul_mlx,
        .kg_ops_sdpa,
        .kg_attn_merge,
        .kg_attn_dense_nax_bf16,
        .kg_attn_lane_bf16,
        .kg_attn_qkv_packed_bf16,
        .qs_nax_ops,
        .qs_mlx_nax_splitk_accum,
    }) |uid| {
        const src = mu.get(uid).source;
        try std.testing.expect(std.mem.indexOf(u8, src, "QS_KERNEL_H") != null);
        try std.testing.expect(std.mem.indexOf(u8, src, "#include \"qs_kernel.h\"") == null);
    }
    try std.testing.expectEqual(mu.MathMode.mlx_safe, mu.elemUnitFor("qs_gather_mm_bf16").?.modes[0]);
    try std.testing.expectEqual(mu.MathMode.mlx_safe, mu.elemUnitFor("qs_gather_qmm_affine_bf16").?.modes[0]);
    try std.testing.expect(mu.elemUnitFor("qs_nonexistent_elem_entry") == null);

    // Getter mode enforcement (#922 PR 1a / #1210 / #919 / #520 MM-2a): ops SDPA forwards its
    // unit's declared primary mode, and mlx getElemPso routes through `abi_caller` (`.mlx_stock`).
    try std.testing.expectEqual(
        mu.primaryMode(.kg_ops_sdpa),
        qs.ops.groupOpsSdpaBundleForTest("qs_sdpa_prefill_bf16_d64").math_mode,
    );
    try std.testing.expectEqual(
        qs.MathMode.mlx_safe,
        qs.ops.groupOpsSdpaBundleForTest("qs_sdpa_prefill_bf16_d64").math_mode,
    );
    try std.testing.expectEqual(
        qs.MathMode.mlx_stock,
        (try qs.mlx.elemBundleForTest("qs_gather_mm_bf16")).math_mode,
    );
    try std.testing.expectEqual(
        qs.MathMode.mlx_stock,
        (try qs.mlx.elemBundleForTest("qs_gather_qmm_affine_bf16")).math_mode,
    );
    try std.testing.expectError(error.FunctionNotFound, qs.mlx.elemBundleForTest("qs_nonexistent_elem_entry"));
    try std.testing.expect(!mu.expectsPrecompiled(mu.get(.kg_llm_transcendental).source, .precise));
    // #520 MM-2b: Sites 1, 2, 4, 5, 6 dropped `.fast` AOT variants (compile primaryMode + `.mlx_stock` only).
    inline for (.{
        .kg_ops_matmul,
        .qs_nax_ops,
        .qs_mlx_nax_qmm,
        .qs_mlx_nax_gemm_thin,
        .qs_mlx_nax_gemm_splitk,
        .qs_mlx_nax_gemm_fused,
        .qs_mlx_nax_splitk_accum,
    }) |uid| {
        try std.testing.expect(mu.expectsPrecompiled(mu.get(uid).source, mu.primaryMode(uid)));
        try std.testing.expect(!mu.expectsPrecompiled(mu.get(uid).source, .fast));
        try std.testing.expect(mu.expectsPrecompiled(mu.get(uid).source, .mlx_stock));
    }
    // Sites 3 (`qs_mxfp`) and 7 (`qs_mlx_nax_sdpa`) retain `.fast` AOT variants per #520 D5 exceptions.
    inline for (.{ .qs_mxfp, .qs_mlx_nax_sdpa }) |uid| {
        try std.testing.expect(mu.expectsPrecompiled(mu.get(uid).source, .fast));
        try std.testing.expect(mu.expectsPrecompiled(mu.get(uid).source, .mlx_stock));
    }
    try std.testing.expect(!mu.expectsPrecompiled(mu.get(.kg_llm_core).source, .mlx_stock));
    try std.testing.expect(!mu.expectsPrecompiled("kernel void inline_only() {}", .precise));

    // T5 (exact lang_ver matching, no 0/<= wildcard), positive loud-miss telemetry, and B-T7 dynamic registry growth.
    // (C/Zig parity for QS_MTL_MATH_MODE_*, QS_MTL_FP_FUNCTIONS_*, and QS_MACRO_* is pinned at comptime in src/backend/metal.zig.)
    if (comptime @import("builtin").os.tag == .macos) {
        const mc = qs.backend.metal.c;

        // Exact lang_ver matching: 0 wildcard is deleted and entry < runtime does NOT match.
        try std.testing.expectEqual(@as(c_int, 0), mc.C.call(.qs_precompiled_lang_ver_matches, .{ 0, 0x00030002 }));
        try std.testing.expectEqual(@as(c_int, 0), mc.C.call(.qs_precompiled_lang_ver_matches, .{ 0, 0x00040000 }));
        try std.testing.expectEqual(@as(c_int, 0), mc.C.call(.qs_precompiled_lang_ver_matches, .{ 0, 0 }));
        try std.testing.expectEqual(@as(c_int, 0), mc.C.call(.qs_precompiled_lang_ver_matches, .{ 0x00030002, 0x00040000 }));
        try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_precompiled_lang_ver_matches, .{ 0x00030002, 0x00030002 }));
        try std.testing.expectEqual(@as(c_int, 0), mc.C.call(.qs_precompiled_lang_ver_matches, .{ 0x00040000, 0x00030002 }));
        try std.testing.expectEqual(@as(c_int, 1), mc.C.call(.qs_precompiled_lang_ver_matches, .{ 0x00040000, 0x00040000 }));
        try std.testing.expectEqual(@as(c_int, 0), mc.C.call(.qs_precompiled_lang_ver_matches, .{ 0x00040000, 0x00040001 }));
        try std.testing.expectEqual(@as(c_int, 0), mc.C.call(.qs_precompiled_lang_ver_matches, .{ 0x00040001, 0x00040000 }));

        // Registering lang_ver == 0 fails closed.
        const zero_lv_lib = "MTLBzero";
        const zero_sha: [32]u8 = @splat(0xCC);
        try std.testing.expectEqual(@as(c_int, -1), mc.C.call(.qs_library_register_precompiled, .{ &zero_sha, 0, 1, zero_lv_lib.ptr, zero_lv_lib.len }));

        // Positive loud-miss test: a cataloged precompiled (source, mode) with hit=false increments
        // miss_count by exactly 1; hit=true, uncataloged source, or undeclared mode must not fire.
        const before_misses = mc.C.call(.qs_library_precompiled_miss_count, .{});
        try std.testing.expect(!mc.checkPrecompiledHitOrMissForTest(true, mu.get(.kg_ops_copy).source, .precise, true, "qs_hit", false));
        try std.testing.expect(!mc.checkPrecompiledHitOrMissForTest(true, "kernel void inline_only() {}", .precise, false, "qs_inline", false));
        try std.testing.expect(!mc.checkPrecompiledHitOrMissForTest(true, mu.get(.kg_ops_copy).source, .fast, false, "qs_undeclared_mode", false));
        try std.testing.expectEqual(before_misses, mc.C.call(.qs_library_precompiled_miss_count, .{}));
        try std.testing.expect(mc.checkPrecompiledHitOrMissForTest(true, mu.get(.kg_ops_copy).source, .precise, false, "qs_miss_positive", false));
        try std.testing.expectEqual(before_misses + 1, mc.C.call(.qs_library_precompiled_miss_count, .{}));

        // B-T7 (X05): dynamic registry grows cleanly beyond the old 128-entry cap.
        // Note: dummy entries remain in the process-wide registry (no subsequent test in this binary counts entries).
        const dummy_lib = "MTLBdummy";
        var i: u32 = 0;
        while (i < 140) : (i += 1) {
            var sha: [32]u8 = @splat(0xEE);
            std.mem.writeInt(u32, sha[0..4], i, .little);
            const rc = mc.C.call(.qs_library_register_precompiled, .{ &sha, 0x00030002, 1, dummy_lib.ptr, dummy_lib.len });
            try std.testing.expectEqual(@as(c_int, 0), rc);
        }
        try std.testing.expect(mc.C.call(.qs_library_precompiled_count, .{}) >= 140);
    }
}

// Completeness invariant (#919 / #520 MM-2b): every `mlx_*`-reachable Metal PSO lookup site lives in
// one of six files (`src/ops.zig`, `src/mlx_mxfp.zig`, `src/mlx_nax_gemm.zig`, `src/mlx_nax_qmm.zig`,
// `src/mlx_nax_sdpa.zig`, `src/mlx_compat/mlx.zig`), and each `get*Pso` helper delegates to an
// exported `*Bundle` function that calls the single owner in `src/backend/math_mode.zig`
// (`resolveMode` / `resolvePrimaryMode` / `resolveOrderMode` / `resolveFromOrder`).
// When adding a new `mlx_*`-reachable unit or `get*Pso` helper, add its `.mlx_stock` mode in
// `src/metal_units.zig`, route its `mlx_*` callers through `.mlx_abi`, and add a row to `sites`
// below so both native modes (in `.fast_lossless` and `.mlx`) and `.mlx_abi => .mlx_stock`
// stay pinned by `zig build qs-test`.
test "mlx_* binding sites: every mlx_* AOT binding site resolves via math_mode owner (#919, #520 MM-2b)" {
    const T = qs.types;
    const mu = qs.metal_units;
    const Site = struct {
        name: []const u8,
        // [0] = (.native, .fast_lossless), [1] = (.native, .mlx),
        // [2] = (.mlx_abi, .fast_lossless), [3] = (.mlx_abi, .mlx)
        bundles: [4]qs.KernelBundle,
        native_fast: T.MathMode,
        native_mlx: T.MathMode,
    };
    var sites: [13]Site = undefined;
    var n: usize = 0;
    // Order-independent ops bundles (same native mode in .fast_lossless and .mlx).
    inline for (.{
        .{ "ops.getGroupOpsCopyPso", qs.ops.groupOpsCopyBundle, mu.primaryMode(.kg_ops_copy) },
        .{ "ops.getGroupOpsLayoutPso", qs.ops.groupOpsLayoutBundle, mu.primaryMode(.kg_ops_layout) },
        .{ "ops.getGroupOpsNormReducePso", qs.ops.groupOpsNormReduceBundle, mu.primaryMode(.kg_ops_norm_reduce) },
        .{ "ops.getGroupOpsMatmulMlxPso", qs.ops.groupOpsMatmulMlxBundle, mu.primaryMode(.kg_ops_matmul_mlx) },
        .{ "ops.getGroupOpsSdpaPso", qs.ops.groupOpsSdpaBundle, mu.primaryMode(.kg_ops_sdpa) },
    }) |s| {
        sites[n] = .{
            .name = s[0],
            .bundles = .{
                s[1]("k", .native),
                s[1]("k", .native),
                s[1]("k", .mlx_abi),
                s[1]("k", .mlx_abi),
            },
            .native_fast = s[2],
            .native_mlx = s[2],
        };
        n += 1;
    }
    // MM-2b Sites 1, 2, 5, 6 compile declared primaryMode under both native orders;
    // Sites 3 (`qs_mxfp`) and 7 (`qs_mlx_nax_sdpa`) stay `.fast` under native `.fast_lossless` (#520 D5 exceptions).
    inline for (.{
        .{ "ops.getGroupOpsMatmulFastPso", qs.ops.groupOpsMatmulFastBundle, mu.primaryMode(.kg_ops_matmul), mu.primaryMode(.kg_ops_matmul) },
        .{ "ops.getNaxOpPso", qs.ops.naxOpBundle, mu.primaryMode(.qs_nax_ops), mu.primaryMode(.qs_nax_ops) },
        .{ "mlx_mxfp.getPso", qs.mlx_mxfp.bundle, T.MathMode.fast, mu.primaryMode(.qs_mxfp) },
        .{ "mlx_nax_qmm.getPso", qs.mlx_nax_qmm.bundle, mu.primaryMode(.qs_mlx_nax_qmm), mu.primaryMode(.qs_mlx_nax_qmm) },
        .{ "mlx_nax_qmm.getNaxOpsPso", qs.mlx_nax_qmm.naxOpsBundle, mu.primaryMode(.qs_nax_ops), mu.primaryMode(.qs_nax_ops) },
        .{ "mlx_nax_sdpa.getPso", qs.mlx_nax_sdpa.bundle, T.MathMode.fast, mu.primaryMode(.qs_mlx_nax_sdpa) },
    }) |s| {
        sites[n] = .{
            .name = s[0],
            .bundles = .{
                s[1]("k", .fast_lossless, .native),
                s[1]("k", .mlx, .native),
                s[1]("k", .fast_lossless, .mlx_abi),
                s[1]("k", .mlx, .mlx_abi),
            },
            .native_fast = s[2],
            .native_mlx = s[3],
        };
        n += 1;
    }
    // MM-2b Site 4 (`mlx_nax_gemm`): primaryMode (`.precise`) under both native orders.
    sites[n] = .{
        .name = "mlx_nax_gemm.getPsoFrom",
        .bundles = .{
            qs.mlx_nax_gemm.bundle(qs.mlx_nax_gemm.THIN_SOURCE, "k", .fast_lossless, .native),
            qs.mlx_nax_gemm.bundle(qs.mlx_nax_gemm.THIN_SOURCE, "k", .mlx, .native),
            qs.mlx_nax_gemm.bundle(qs.mlx_nax_gemm.THIN_SOURCE, "k", .fast_lossless, .mlx_abi),
            qs.mlx_nax_gemm.bundle(qs.mlx_nax_gemm.THIN_SOURCE, "k", .mlx, .mlx_abi),
        },
        .native_fast = mu.primaryMode(.qs_mlx_nax_gemm_thin),
        .native_mlx = mu.primaryMode(.qs_mlx_nax_gemm_thin),
    };
    n += 1;
    // Cover live quickgroup-elem unit (.mlx_safe).
    sites[n] = .{
        .name = "mlx.getElemPso (mlx_safe unit)",
        .bundles = .{
            try qs.mlx.elemBundle("qs_gather_mm_bf16", .fast_lossless, .native),
            try qs.mlx.elemBundle("qs_gather_mm_bf16", .mlx, .native),
            try qs.mlx.elemBundle("qs_gather_mm_bf16", .fast_lossless, .mlx_abi),
            try qs.mlx.elemBundle("qs_gather_mm_bf16", .mlx, .mlx_abi),
        },
        .native_fast = .mlx_safe,
        .native_mlx = .mlx_safe,
    };
    n += 1;
    try std.testing.expectEqual(sites.len, n);

    var bad: usize = 0;
    for (sites) |s| {
        const expected = [4]T.MathMode{ s.native_fast, s.native_mlx, .mlx_stock, .mlx_stock };
        var ok = true;
        for (0..4) |i| {
            if (s.bundles[i].math_mode != expected[i]) ok = false;
            if (!mu.expectsPrecompiled(s.bundles[i].msl_source.?, s.bundles[i].math_mode)) ok = false;
        }
        if (ok) continue;
        bad += 1;
        std.debug.print(
            "binding site {s}: bound ({s}, {s}, {s}, {s}) expected ({s}, {s}, mlx_stock, mlx_stock)\n",
            .{
                s.name,
                @tagName(s.bundles[0].math_mode),
                @tagName(s.bundles[1].math_mode),
                @tagName(s.bundles[2].math_mode),
                @tagName(s.bundles[3].math_mode),
                @tagName(s.native_fast),
                @tagName(s.native_mlx),
            },
        );
    }
    try std.testing.expectEqual(@as(usize, 0), bad);
    try std.testing.expectError(error.FunctionNotFound, qs.mlx.elemBundle("qs_no_such_kernel", .mlx, .mlx_abi));
    try std.testing.expectEqual(T.MathCaller.mlx_abi, qs.mlx.abi_caller);
    try std.testing.expectEqual(T.MathOrder.mlx, qs.mlx.abi_order);
}

test "native ops keep main math mode when setMathOrder(.mlx) is active; mlx_abi compiles .mlx_stock (#919)" {
    const Rec = struct {
        const Entry = struct {
            name: []const u8,
            mode: qs.MathMode,
        };
        var entries: [64]Entry = undefined;
        var count: usize = 0;
        var next_buf_id: usize = 0x1000;

        fn reset() void {
            count = 0;
            next_buf_id = 0x1000;
        }
        fn noop1(_: *anyopaque) void {}
        fn devInit(_: qs.backend.BackendConfig, _: *qs.backend.DeviceInfo) qs.Error!*anyopaque {
            return @ptrFromInt(0x100);
        }
        fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x200);
        }
        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            next_buf_id += 0x100;
            return .{ .raw = @ptrFromInt(next_buf_id), .host_ptr = null, .len = len, .domain = domain };
        }
        fn bufRetain(raw: *anyopaque) ?*anyopaque {
            return raw;
        }
        fn bufWrap(_: *anyopaque, _: *anyopaque, _: usize) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) qs.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) qs.Error!void {}
        fn kernCompile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, fn_name_z: [:0]const u8, mode: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            const idx = count;
            entries[idx] = .{ .name = fn_name_z[0..fn_name_z.len], .mode = mode };
            count += 1;
            return .{ .raw = @ptrFromInt(0x400 + idx * 0x10), .max_threads_per_block = 1024, .warp_size = 32, .static_tg_memory_bytes = null };
        }
        fn kernCompileFc(raw: *anyopaque, lang: qs.KernelLanguage, src: []const u8, fn_name_z: [:0]const u8, mode: qs.MathMode, _: *const qs.backend.FnConstants) qs.Error!qs.backend.CompiledKernel {
            return kernCompile(raw, lang, src, fn_name_z, mode);
        }
        fn evCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x500);
        }
        fn evVal(_: *anyopaque) u64 {
            return 0;
        }
        fn evSig(_: *anyopaque, _: u64) void {}
        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            return @ptrFromInt(0x600);
        }
        fn cmdWaitEv(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {}
        fn cmdSigEv(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {}
        fn cmdBeginCompute(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x700);
        }
        fn encSetKernel(_: *anyopaque, _: *anyopaque) void {}
        fn encSetBuffer(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
        fn encSetBuffers(_: *anyopaque, _: [*]const *anyopaque, _: [*]const usize, _: u32, _: u32) qs.Error!void {}
        fn encReplayBatch(_: *anyopaque, _: [*]const qs.backend.ReplayCmd, _: u32, _: [*]const qs.backend.ReplayBind, _: u32, _: ?[*]const u8, _: usize, _: ?[*]const qs.backend.ReplayPatchTensor, _: u32, _: u8) qs.Error!void {}
        fn encSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
        fn encSetShared(_: *anyopaque, _: usize, _: u32) void {}
        fn encBarrier(_: *anyopaque) void {}
        fn encLaunchBlocks(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn encLaunchThreads(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn cmdAddCompletedHandler(_: *anyopaque, f: qs.backend.CmdCompletedFn, c: ?*anyopaque) qs.Error!void {
            f(c, 0);
        }
        fn cmdCommitAsync(_: *anyopaque) qs.Error!void {}
        fn cmdWait(_: *anyopaque, _: u64) qs.Error!qs.GpuTiming {
            return .{};
        }
        fn cmdCommitAndWait(_: *anyopaque, _: u64) qs.Error!qs.GpuTiming {
            return .{};
        }
        fn lastErr() []const u8 {
            return "";
        }

        const vt_metal: qs.backend.VTable = .{
            .kind = .metal,
            .deviceInitDefault = devInit,
            .deviceRelease = noop1,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = streamCreate,
            .streamRelease = noop1,
            .residencyAdd = null,
            .residencyRemove = null,
            .residencyCommit = null,
            .bufferAlloc = bufAlloc,
            .bufferWrapHostNoCopy = bufWrap,
            .bufferRetain = bufRetain,
            .bufferRelease = noop1,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .kernelCompile = kernCompile,
            .kernelCompileFc = kernCompileFc,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = noop1,
            .eventCreate = evCreate,
            .eventRelease = noop1,
            .eventValue = evVal,
            .eventSignalCpu = evSig,
            .cmdBegin = cmdBegin,
            .cmdWaitEvent = cmdWaitEv,
            .cmdSignalEvent = cmdSigEv,
            .cmdBeginCompute = cmdBeginCompute,
            .cmdBeginComputeConcurrent = cmdBeginCompute,
            .encSetKernel = encSetKernel,
            .encSetBuffer = encSetBuffer,
            .encSetBuffers = encSetBuffers,
            .encReplayBatch = encReplayBatch,
            .encSetBytes = encSetBytes,
            .encSetSharedMem = encSetShared,
            .encBarrier = encBarrier,
            .encLaunchBlocks = encLaunchBlocks,
            .encLaunchThreads = encLaunchThreads,
            .encEnd = noop1,
            .cmdAddCompletedHandler = cmdAddCompletedHandler,
            .cmdCommitAsync = cmdCommitAsync,
            .cmdWait = cmdWait,
            .cmdCommitAndWait = cmdCommitAndWait,
            .cmdRelease = noop1,
            .lastError = lastErr,
        };
    };

    Rec.reset();
    const queue: qs.Stream = .{ .vt = &Rec.vt_metal, .raw = @ptrFromInt(0x200) };
    var prof: qs.quickdevice.DeviceProfile = .{};
    defer prof.deinit(std.testing.allocator);
    try prof.setField(std.testing.allocator, .page_size, 16384, .host);
    try prof.setField(std.testing.allocator, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(std.testing.allocator, .recommended_working_set_bytes, 128 * 1024 * 1024, .host);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);
    const hc = try qs.HoldContext.createForQueue(queue.raw, queue.vt.residencyAdd, queue.vt.residencyRemove, queue.vt.residencyCommit, &facts.ledger);
    defer hc.destroy();
    var ctx = qs.Context{
        .allocator = std.testing.allocator,
        .dev = .{ .vt = &Rec.vt_metal, .raw = @ptrFromInt(0x100), .info = .{ .backend = .metal }, .env = try qs.config.snapshot(), .facts = facts },
        .queue = queue,
        .pipelines = qs.device.PipelineCache.init(std.testing.allocator),
        .wraps = qs.buffer.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &Rec.vt_metal, hc),
        .hold_ctx = hc,
    };
    defer ctx.pipelines.deinit();
    defer ctx.wraps.deinit();

    var arena = try ctx.createArena(4 * 1024 * 1024);
    defer arena.deinit();
    const x = try arena.allocTensor(&.{ 4, 64 }, .bfloat16);
    const ids_i32 = try arena.allocTensor(&.{4}, .int32);
    const w = try arena.allocTensor(&.{64}, .bfloat16);
    const y = try arena.allocTensor(&.{ 4, 64 }, .bfloat16);
    const y_f32 = try arena.allocTensor(&.{ 4, 64 }, .float32);
    const vec_a = try arena.allocTensor(&.{64}, .bfloat16);
    const vec_b = try arena.allocTensor(&.{64}, .bfloat16);
    const dot_out = try arena.allocTensor(&.{1}, .bfloat16);
    const mm_a = try arena.allocTensor(&.{ 4, 64 }, .bfloat16);
    const mm_b = try arena.allocTensor(&.{ 8, 64 }, .bfloat16);
    const mm_c = try arena.allocTensor(&.{ 4, 8 }, .bfloat16);
    const q_dec = try arena.allocTensor(&.{ 1, 4, 1, 64 }, .bfloat16);
    const k_dec = try arena.allocTensor(&.{ 1, 4, 4, 64 }, .bfloat16);
    const v_dec = try arena.allocTensor(&.{ 1, 4, 4, 64 }, .bfloat16);
    const o_dec = try arena.allocTensor(&.{ 1, 4, 1, 64 }, .bfloat16);
    const q_pre = try arena.allocTensor(&.{ 1, 4, 16, 64 }, .bfloat16);
    const k_pre = try arena.allocTensor(&.{ 1, 4, 16, 64 }, .bfloat16);
    const v_pre = try arena.allocTensor(&.{ 1, 4, 16, 64 }, .bfloat16);
    const o_pre = try arena.allocTensor(&.{ 1, 4, 16, 64 }, .bfloat16);
    const mxfp_q = try arena.allocTensor(&.{ 4, 64 }, .uint8);
    const mxfp_s = try arena.allocTensor(&.{ 4, 2 }, .uint8);
    const mxfp_y = try arena.allocTensor(&.{ 4, 4 }, .bfloat16);

    var nax_dev = ctx.dev;
    nax_dev.info.matrix_accel = .apple_nax;

    // 1. Activate process-wide `MathOrder.mlx`: native `qs.ops` and `mlx_*` helper calls must
    //    keep exact `main` modes (.mlx_safe / .precise), NEVER switching to `.mlx_stock`.
    //    Meanwhile, every one of the 14 `mlx_abi` / `getElemPso` binding sites must compile
    //    `.mlx_stock` through its real getter -> `kernelCompile`.
    qs.setMathOrder(.mlx);
    defer qs.setMathOrder(null);
    const active_order = try qs.defaultOrder();
    try std.testing.expectEqual(qs.MathOrder.mlx, active_order);

    var cmd = try ctx.beginCommandBuffer(false);
    defer cmd.release();
    var enc = try cmd.beginCompute();

    // Site 1: ops.getGroupOpsCopyPso
    try qs.ops.cast(ctx.dev, &ctx.pipelines, &enc, x, y_f32);
    try qs.ops.mlx_abi.embedTake(ctx.dev, &ctx.pipelines, &enc, x, ids_i32, y);
    // Site 2: ops.getGroupOpsLayoutPso
    try qs.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, x, x, y, .add);
    try qs.ops.mlx_abi.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, x, x, y, .add);
    // Site 3: ops.getGroupOpsNormReducePso
    try qs.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x, w, y, 1e-6, active_order);
    try qs.ops.mlx_abi.softmaxAxisPrecise(ctx.dev, &ctx.pipelines, &enc, x, y, 1, false, qs.mlx.abi_order);
    // Site 4: ops.getGroupOpsMatmulMlxPso
    try qs.ops.bf16DotProductMlx(ctx.dev, &ctx.pipelines, &enc, vec_a, vec_b, dot_out, 64);
    try qs.ops.mlx_abi.bf16DotProductMlx(ctx.dev, &ctx.pipelines, &enc, vec_a, vec_b, dot_out, 64);
    // Site 5 (MM-2b Site 1): ops.getGroupOpsMatmulFastPso (both native orders share .precise; mlx_abi -> .mlx_stock)
    const p_mm_fast = try qs.ops.getGroupOpsMatmulFastPsoForTest(ctx.dev, &ctx.pipelines, "qs_bf16_gemm_nt", .fast_lossless);
    const p_mm_mlx = try qs.ops.getGroupOpsMatmulFastPsoForTest(ctx.dev, &ctx.pipelines, "qs_bf16_gemm_nt", active_order);
    try std.testing.expectEqual(qs.MathMode.precise, p_mm_fast.math_mode);
    try std.testing.expectEqual(p_mm_fast.raw, p_mm_mlx.raw);
    try qs.ops.mlx_abi.matmul(ctx.dev, &ctx.pipelines, &enc, mm_a, mm_b, mm_c, true, .fast_lossless);
    // Site 6: ops.getGroupOpsSdpaPso (native) + mlx_sdpa_stock (Stock MLX ABI)
    try qs.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q_dec, k_dec, v_dec, o_dec, 0.125, false, 0, active_order);
    try qs.mlx_sdpa_stock.dispatchFused(ctx.dev, &ctx.pipelines, &enc, .{ .vector_1pass = .{ .csl = false } }, q_dec, k_dec, v_dec, o_dec, 0.125, .{});
    // Site 7 (MM-2b Site 2): ops.getNaxOpPso (both native orders share .mlx_safe; mlx_abi -> .mlx_stock)
    const p_nax_fast = try qs.ops.getNaxOpPsoForTest(ctx.dev, &ctx.pipelines, "qs_bf16_gemm_nt_nax", .fast_lossless);
    const p_nax_mlx = try qs.ops.getNaxOpPsoForTest(ctx.dev, &ctx.pipelines, "qs_bf16_gemm_nt_nax", active_order);
    try std.testing.expectEqual(qs.MathMode.mlx_safe, p_nax_fast.math_mode);
    try std.testing.expectEqual(p_nax_fast.raw, p_nax_mlx.raw);
    _ = try qs.ops.mlx_abi.getNaxOpPsoForTest(ctx.dev, &ctx.pipelines, "qs_bf16_gemm_nt_nax", qs.mlx.abi_order);
    // Site 8 (MM-2b Site 3): mlx_mxfp.getPso (stays .fast/.mlx_safe pending M5 Ultra check)
    try qs.mlx_mxfp.qmv(nax_dev, &ctx.pipelines, &enc, .mxfp8, x, mxfp_q, mxfp_s, null, mxfp_y, 1, 4, 4, 64, .fast_lossless);
    try qs.mlx_mxfp.qmv(nax_dev, &ctx.pipelines, &enc, .mxfp8, x, mxfp_q, mxfp_s, null, mxfp_y, 1, 4, 4, 64, active_order);
    try qs.mlx_mxfp.mlx_abi.qmv(nax_dev, &ctx.pipelines, &enc, .mxfp8, x, mxfp_q, mxfp_s, null, mxfp_y, 1, 4, 4, 64, qs.mlx.abi_order);
    // Site 9 (MM-2b Site 4): mlx_nax_gemm.getPsoFrom (both native orders share .precise; mlx_abi -> .mlx_stock)
    const p_gemm_fast = try qs.mlx_nax_gemm.getThinPsoForTest(nax_dev, &ctx.pipelines, "qs_mlx_nax_bf16_gemm_nt_thin", .fast_lossless);
    const p_gemm_mlx = try qs.mlx_nax_gemm.getThinPsoForTest(nax_dev, &ctx.pipelines, "qs_mlx_nax_bf16_gemm_nt_thin", active_order);
    try std.testing.expectEqual(qs.MathMode.precise, p_gemm_fast.math_mode);
    try std.testing.expectEqual(p_gemm_fast.raw, p_gemm_mlx.raw);
    try qs.mlx_nax_gemm.mlx_abi.bf16GemmMlxNax(nax_dev, &ctx.pipelines, &enc, mm_a, mm_b, mm_c, null, true, qs.mlx.abi_order);
    // Site 10 (MM-2b Site 5): mlx_nax_qmm.getPso (both native orders share .precise; mlx_abi -> .mlx_stock)
    const p_qmm_fast = try qs.mlx_nax_qmm.getPsoForTest(nax_dev, &ctx.pipelines, "qs_q4_g64_mlx_qmv_general_bf16", .fast_lossless);
    const p_qmm_mlx = try qs.mlx_nax_qmm.getPsoForTest(nax_dev, &ctx.pipelines, "qs_q4_g64_mlx_qmv_general_bf16", active_order);
    try std.testing.expectEqual(qs.MathMode.precise, p_qmm_fast.math_mode);
    try std.testing.expectEqual(p_qmm_fast.raw, p_qmm_mlx.raw);
    _ = try qs.mlx_nax_qmm.getPsoWithCallerForTest(nax_dev, &ctx.pipelines, "qs_q4_g64_mlx_qmv_general_bf16", qs.mlx.abi_order, .mlx_abi);
    // Site 11 (MM-2b Site 6): mlx_nax_qmm.getNaxOpsPso (both native orders share .mlx_safe; mlx_abi -> .mlx_stock)
    const p_qmm_ops_fast = try qs.mlx_nax_qmm.getNaxOpsPsoForTest(nax_dev, &ctx.pipelines, "qs_q4_g64_mlx_qmv_nax_bf16", .fast_lossless);
    const p_qmm_ops_mlx = try qs.mlx_nax_qmm.getNaxOpsPsoForTest(nax_dev, &ctx.pipelines, "qs_q4_g64_mlx_qmv_nax_bf16", active_order);
    try std.testing.expectEqual(qs.MathMode.mlx_safe, p_qmm_ops_fast.math_mode);
    try std.testing.expectEqual(p_qmm_ops_fast.raw, p_qmm_ops_mlx.raw);
    _ = try qs.mlx_nax_qmm.getNaxOpsPsoWithCallerForTest(nax_dev, &ctx.pipelines, "qs_q4_g64_mlx_qmv_nax_bf16", qs.mlx.abi_order, .mlx_abi);
    // Site 12 (MM-2b Site 7): mlx_nax_sdpa.getPso (stays .fast/.precise per D5 exception)
    _ = try qs.mlx_nax_sdpa.getPsoForTest(nax_dev, &ctx.pipelines, "qs_mlx_nax_sdpa_d64_bf16", .fast_lossless);
    _ = try qs.mlx_nax_sdpa.getPsoForTest(nax_dev, &ctx.pipelines, "qs_mlx_nax_sdpa_d64_bf16", active_order);
    try qs.mlx_nax_sdpa.mlx_abi.fullSdpaMlxNax(nax_dev, &ctx.pipelines, &enc, q_pre, k_pre, v_pre, o_pre, 0.125, false, qs.mlx.abi_order);
    // Site 13: mlx.getElemPso (live quickgroup-elem unit), also checked under .fast_lossless
    qs.setMathOrder(.fast_lossless);
    try std.testing.expectEqual(qs.MathOrder.fast_lossless, try qs.defaultOrder());
    _ = try qs.mlx.getElemPsoForTest(ctx.dev, &ctx.pipelines, "qs_gather_mm_bf16");
    enc.end();

    const expected_modes = [_]qs.MathMode{
        // Site 1: copy (native, mlx_abi)
        .precise,   .mlx_stock,
        // Site 2: layout (native .mlx, mlx_abi)
        .precise,   .mlx_stock,
        // Site 3: norm_reduce (native .mlx, mlx_abi)
        .mlx_safe,  .mlx_stock,
        // Site 4: matmul_mlx (native, mlx_abi)
        .mlx_safe,  .mlx_stock,
        // Site 5 (MM-2b Site 1): matmul_fast (native .precise shared across orders, mlx_abi)
        .precise,   .mlx_stock,
        // Site 6: sdpa (native .mlx, mlx_abi)
        .mlx_safe,  .mlx_stock,
        // Site 7 (MM-2b Site 2): nax_ops (native .mlx_safe shared across orders, mlx_abi)
        .mlx_safe,  .mlx_stock,
        // Site 8 (MM-2b Site 3): mlx_mxfp (native .fast_lossless, native .mlx, mlx_abi)
        .fast,      .mlx_safe,
        .mlx_stock,
        // Site 9 (MM-2b Site 4): mlx_nax_gemm (native .precise shared across orders, mlx_abi)
        .precise,
        .mlx_stock,
        // Site 10 (MM-2b Site 5): mlx_nax_qmm.getPso (native .precise shared across orders, mlx_abi)
        .precise,
        .mlx_stock,
        // Site 11 (MM-2b Site 6): mlx_nax_qmm.getNaxOpsPso (native .mlx_safe shared across orders, mlx_abi)
        .mlx_safe,
        .mlx_stock,
        // Site 12 (MM-2b Site 7): mlx_nax_sdpa (native .fast_lossless, native .mlx, mlx_abi)
        .fast,
        .precise,   .mlx_stock,
        // Site 13: mlx.getElemPso (live quickgroup-elem unit) under process .fast_lossless
        .mlx_stock,
    };
    try std.testing.expectEqual(expected_modes.len, Rec.count);
    for (expected_modes, 0..) |want, i| {
        try std.testing.expectEqual(want, Rec.entries[i].mode);
    }
    // Site 6 isolation (#1345 / #1302): native ops.sdpa keeps qs_dense_sdpa_mlx_bf16; mlx_sdpa_stock compiles vendored sdpa_vector.
    try std.testing.expectEqualStrings("qs_dense_sdpa_mlx_bf16", Rec.entries[10].name);
    try std.testing.expectEqualStrings("sdpa_vector_bfloat16_t_64_64", Rec.entries[11].name);
}

test "flush_policy: defaults, validate boundaries, withDecodeOverride, limitFor, and shouldFlush" {
    const FP = qs.FlushPolicy;
    const d = FP.defaults;
    try d.validate();
    try std.testing.expectEqual(@as(u32, 48), d.decode_dispatches);
    try std.testing.expectEqual(@as(u32, 2048), d.graph_dispatches);
    try std.testing.expectEqual(@as(u32, 64), d.prefill_early_kick_dispatches);
    try std.testing.expectEqual(@as(u32, 4096), d.prefill_dispatches);
    try std.testing.expectEqual(@as(u32, 64), d.direct_early_kick_dispatches);
    try std.testing.expectEqual(@as(usize, 4 * 1024 * 1024), qs.flush_policy.HEAVY_OP_ELEM_THRESHOLD);
    try std.testing.expect(!qs.flush_policy.isHeavyOp(4 * 1024 * 1024 - 1));
    try std.testing.expect(qs.flush_policy.isHeavyOp(4 * 1024 * 1024));

    // Validation boundary refusals.
    var bad = d;
    bad.decode_dispatches = 0;
    try std.testing.expectError(qs.Error.InvalidShape, bad.validate());
    bad = d;
    bad.decode_dispatches = FP.MAX_DECODE_DISPATCHES + 1;
    try std.testing.expectError(qs.Error.InvalidShape, bad.validate());
    bad = d;
    bad.graph_dispatches = 0;
    try std.testing.expectError(qs.Error.InvalidShape, bad.validate());
    bad = d;
    bad.prefill_dispatches = 0;
    try std.testing.expectError(qs.Error.InvalidShape, bad.validate());
    bad = d;
    bad.prefill_early_kick_dispatches = d.prefill_dispatches + 1;
    try std.testing.expectError(qs.Error.InvalidShape, bad.validate());
    bad = d;
    bad.direct_early_kick_dispatches = FP.MAX_DIRECT_EARLY_KICK + 1;
    try std.testing.expectError(qs.Error.InvalidShape, bad.validate());

    // withDecodeOverride clamps non-zero into [1, 8192], restores 48 on 0, preserves all other fields.
    const ov1 = try d.withDecodeOverride(8);
    try std.testing.expectEqual(@as(u32, 8), ov1.decode_dispatches);
    try std.testing.expectEqual(d.graph_dispatches, ov1.graph_dispatches);
    const ov_hi = try ov1.withDecodeOverride(99_999);
    try std.testing.expectEqual(FP.MAX_DECODE_DISPATCHES, ov_hi.decode_dispatches);
    const ov_reset = try ov_hi.withDecodeOverride(0);
    try std.testing.expectEqual(@as(u32, 48), ov_reset.decode_dispatches);

    // limitFor + shouldFlush dispatch decisions.
    try std.testing.expectEqual(@as(u32, 48), d.limitFor(false, false, false));
    try std.testing.expectEqual(@as(u32, 2048), d.limitFor(false, false, true));
    try std.testing.expectEqual(@as(u32, 64), d.limitFor(true, false, false));
    try std.testing.expectEqual(@as(u32, 4096), d.limitFor(true, true, false));
    try std.testing.expect(!d.shouldFlush(47, std.math.maxInt(u64), false, false, false));
    try std.testing.expect(d.shouldFlush(48, std.math.maxInt(u64), false, false, false));
    try std.testing.expect(!d.shouldFlush(63, std.math.maxInt(u64), true, false, false));
    try std.testing.expect(d.shouldFlush(64, std.math.maxInt(u64), true, false, false));
    try std.testing.expect(!d.shouldFlush(2047, std.math.maxInt(u64), false, false, true));
    try std.testing.expect(d.shouldFlush(2048, std.math.maxInt(u64), false, false, true));
    try std.testing.expect(!d.shouldFlush(4095, std.math.maxInt(u64), true, true, false));
    try std.testing.expect(d.shouldFlush(4096, std.math.maxInt(u64), true, true, false));
}

test "flush_policy: the MLX rule commits past stock's limits and leaves graph replays alone" {
    const FP = qs.FlushPolicy;
    const mi: u64 = 1 << 20;
    // metal/device.cpp:745-767
    for ([_]struct { big: bool, limit: u32 }{ .{ .big = true, .limit = 50 }, .{ .big = false, .limit = 40 } }) |c| {
        const p = FP.forChip(c.big);
        try p.validate();
        for ([_]bool{ false, true }) |heavy| for ([_]bool{ false, true }) |kicked| {
            // Both limits are exclusive, and the element count is truncated to Mi first.
            try std.testing.expect(!p.shouldFlush(c.limit, (c.limit + 1) * mi - 1, heavy, kicked, false));
            try std.testing.expect(p.shouldFlush(c.limit + 1, 0, heavy, kicked, false));
            try std.testing.expect(p.shouldFlush(1, (c.limit + 1) * mi, heavy, kicked, false));
        };
        try std.testing.expect(!p.shouldFlush(2047, (c.limit + 1) * mi, false, false, true));
        try std.testing.expect(p.shouldFlush(2048, 0, false, false, true));
    }
    const p = FP.forChip(true);
    // An explicit threshold replaces the MLX rule; restoring the value it returned brings the rule back.
    const ov = try p.withDecodeOverride(8);
    try std.testing.expect(ov.shouldFlush(8, 0, false, false, false));
    try std.testing.expect(!ov.shouldFlush(7, std.math.maxInt(u64), false, false, false));
    for ([_]u32{ 0, p.decode_dispatches }) |v| try std.testing.expect(std.meta.eql(p, try ov.withDecodeOverride(v)));
}

test "mlx_compat: qs_mlx_set_stream_cb_dispatches pre-init returns default 48 without persisting" {
    // Headless unit test binary has not initialized `g_rt`.
    const prev1 = qs.mlx.setStreamCbDispatches(128);
    const prev2 = qs.mlx.setStreamCbDispatches(256);
    try std.testing.expectEqual(@as(u32, 48), prev1);
    try std.testing.expectEqual(@as(u32, 48), prev2);
    try std.testing.expectError(qs.Error.BackendUnavailable, qs.mlx.qs_mlx_set_stream_cb_dispatches(128));
}

test "WaveEngine: independent ops overlap with zero barriers; RAW/WAR/WAW emit barriers" {
    var w: qs.wave_engine.WaveEngine = .{ .enabled = true };

    // Op 1: read A, write B -> no barrier.
    try std.testing.expect(!w.prepareOp(&.{
        .{ .buf_raw = 0x1000, .is_write = false },
        .{ .buf_raw = 0x2000, .is_write = true },
    }));
    try std.testing.expectEqual(@as(u32, 0), w.barrierCount());

    // Op 2: independent (read A, write C) -> zero barrier (RAR is safe).
    try std.testing.expect(!w.prepareOp(&.{
        .{ .buf_raw = 0x1000, .is_write = false },
        .{ .buf_raw = 0x3000, .is_write = true },
    }));
    try std.testing.expectEqual(@as(u32, 0), w.barrierCount());

    // Op 3: RAW on B (read B, write D) -> barrier!
    try std.testing.expect(w.prepareOp(&.{
        .{ .buf_raw = 0x2000, .is_write = false },
        .{ .buf_raw = 0x4000, .is_write = true },
    }));
    try std.testing.expectEqual(@as(u32, 1), w.barrierCount());

    // Op 4: WAR on B (write B) -> barrier!
    try std.testing.expect(w.prepareOp(&.{
        .{ .buf_raw = 0x2000, .is_write = true },
    }));
    try std.testing.expectEqual(@as(u32, 2), w.barrierCount());

    // Op 5: WAW on B (write B again) -> barrier!
    try std.testing.expect(w.prepareOp(&.{
        .{ .buf_raw = 0x2000, .is_write = true },
    }));
    try std.testing.expectEqual(@as(u32, 3), w.barrierCount());
}

test "WaveEngine: inline-bytes skipped; non-inline buf_raw==0 forces conservative barrier" {
    var w: qs.wave_engine.WaveEngine = .{ .enabled = true };

    try std.testing.expect(!w.prepareOp(&.{
        .{ .buf_raw = 0x1000, .is_write = true },
    }));

    // Inline setBytes tensor (buf_raw == 0, is_inline == true) does NOT trigger a barrier.
    try std.testing.expect(!w.prepareOp(&.{
        .{ .buf_raw = 0, .is_inline = true, .is_write = false },
        .{ .buf_raw = 0x2000, .is_write = true },
    }));
    try std.testing.expectEqual(@as(u32, 0), w.barrierCount());

    // Unexpected non-inline null buffer (buf_raw == 0, is_inline == false) forces conservative barrier.
    try std.testing.expect(w.prepareOp(&.{
        .{ .buf_raw = 0, .is_inline = false, .is_write = false },
        .{ .buf_raw = 0x3000, .is_write = true },
    }));
    try std.testing.expectEqual(@as(u32, 1), w.barrierCount());
}

test "WaveEngine: immutable managed weight reads do not consume recent_reads slots or overflow" {
    var w: qs.wave_engine.WaveEngine = .{ .enabled = true };

    // Read > 300 distinct immutable `.managed_payload` weights with zero barriers and zero overflow!
    for (0..320) |i| {
        const weight_ptr: usize = 0x10000 + i * 64;
        try std.testing.expect(!w.prepareOp(&.{
            .{ .buf_raw = weight_ptr, .is_managed = true, .is_write = false },
        }));
    }
    try std.testing.expectEqual(@as(u32, 0), w.barrierCount());
    try std.testing.expectEqual(@as(u16, 0), w.reads_len);
    try std.testing.expect(w.read_any_managed);

    // Writing to a managed buffer after any managed read triggers a WAR barrier.
    try std.testing.expect(w.prepareOp(&.{
        .{ .buf_raw = 0x10000, .is_managed = true, .is_write = true },
    }));
    try std.testing.expectEqual(@as(u32, 1), w.barrierCount());

    // Subsequent managed read of the written managed buffer triggers a RAW barrier.
    try std.testing.expect(w.prepareOp(&.{
        .{ .buf_raw = 0x10000, .is_managed = true, .is_write = false },
    }));
    try std.testing.expectEqual(@as(u32, 2), w.barrierCount());
}

test "WaveEngine: graph replay entry/exit and back-to-back exec_arena barrier" {
    var w: qs.wave_engine.WaveEngine = .{ .enabled = true };
    const arena_ptr: usize = 0x90000;

    // Eager op writes X.
    try std.testing.expect(!w.prepareOp(&.{
        .{ .buf_raw = 0x5000, .is_write = true },
    }));

    // Graph replay reading X requires an entry barrier.
    try std.testing.expect(w.prepareGraphReplay(&.{
        .{ .buf_raw = 0x5000, .is_write = false },
    }, &.{}, &.{}, arena_ptr, false, false));
    try std.testing.expectEqual(@as(u32, 1), w.barrierCount());

    // Finish graph replay with 2 internal barriers -> adds to barrierCount and tracks exec_arena.
    try std.testing.expect(!w.finishGraphReplay(2, &.{
        .{ .buf_raw = 0x6000, .is_write = true },
    }, &.{}, &.{}, arena_ptr, false, false));
    try std.testing.expectEqual(@as(u32, 3), w.barrierCount());

    // Second back-to-back replay of the same graph hits exec_arena -> entry barrier!
    try std.testing.expect(w.prepareGraphReplay(&.{
        .{ .buf_raw = 0x7000, .is_write = false },
    }, &.{}, &.{}, arena_ptr, false, false));
    try std.testing.expectEqual(@as(u32, 4), w.barrierCount());
}

/// Backend stand-in for the order window tests: logs what reaches the encoder.
const WindowLog = struct {
    const wave = qs.wave_engine;
    const Window = qs.mlx.order_window.Window;
    const Event = union(enum) { barrier, kernel: usize, bytes: u8, tgmem: usize, launch, end };
    var log: std.ArrayListUnmanaged(Event) = .empty;
    var raw: u8 = 0;

    fn put(e: Event) void {
        log.append(std.testing.allocator, e) catch unreachable;
    }
    fn setKernel(_: *anyopaque, k: *anyopaque) void {
        put(.{ .kernel = @intFromPtr(k) });
    }
    fn setBuffer(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
    fn setBytes(_: *anyopaque, p: *const anyopaque, _: usize, _: u32) void {
        put(.{ .bytes = @as(*const u8, @ptrCast(p)).* });
    }
    fn setSharedMem(_: *anyopaque, len: usize, _: u32) void {
        put(.{ .tgmem = len });
    }
    fn barrier(_: *anyopaque) void {
        put(.barrier);
    }
    fn launch(_: *anyopaque, _: [3]u32, _: [3]u32) void {
        put(.launch);
    }
    fn end(_: *anyopaque) void {
        put(.end);
    }

    vt: qs.backend.VTable = undefined,
    engine: wave.WaveEngine = .{ .enabled = true },
    window: Window = undefined,
    enc: qs.Encoder = undefined,

    fn start(self: *WindowLog, cap: usize) void {
        log = .empty;
        self.vt.encSetKernel = setKernel;
        self.vt.encSetBuffer = setBuffer;
        self.vt.encSetBytes = setBytes;
        self.vt.encSetSharedMem = setSharedMem;
        self.vt.encBarrier = barrier;
        self.vt.encLaunchBlocks = launch;
        self.vt.encLaunchThreads = launch;
        self.vt.encEnd = end;
        self.window.init(&self.vt, &self.engine, cap);
        self.enc.raw = &raw;
        self.enc.vt = &self.vt;
        self.window.open(&self.enc);
    }
    fn stop(self: *WindowLog) void {
        self.window.deinit();
        log.deinit(std.testing.allocator);
    }
    /// Encodes operation `id` through the encoder's own table, as every `mlx_*` operation does.
    fn op(self: *WindowLog, id: u8, declared: []const wave.BufferRef, bound: []const usize) void {
        self.window.beginOp(&self.enc, declared);
        self.commands(id, bound);
    }
    fn commands(self: *WindowLog, id: usize, bound: []const usize) void {
        self.enc.vt.encSetKernel(&raw, @ptrFromInt(id));
        for (bound, 0..) |b, slot| self.enc.vt.encSetBuffer(&raw, @ptrFromInt(b), 0, @intCast(slot));
        const v: u8 = @truncate(id); // gone after this call: the window must have copied it
        self.enc.vt.encSetBytes(&raw, &v, 1, 9);
        self.enc.vt.encLaunchThreads(&raw, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    }
    fn close(self: *WindowLog) void {
        self.enc.vt.encEnd(&raw);
    }
    fn r(b: usize) wave.BufferRef {
        return .{ .buf_raw = b };
    }
    fn w(b: usize) wave.BufferRef {
        return .{ .buf_raw = b, .is_write = true };
    }
    /// The operations in the order they reached the backend, with 0 for a barrier.
    fn order(buf: []u8) []const u8 {
        var n: usize = 0;
        for (log.items) |e| switch (e) {
            .barrier => {
                buf[n] = 0;
                n += 1;
            },
            .kernel => |k| {
                buf[n] = @intCast(k);
                n += 1;
            },
            else => {},
        };
        return buf[0..n];
    }
};

test "order window: independent chains share waves, a single chain keeps its order and its barriers" {
    const L = WindowLog;
    var buf: [32]u8 = undefined;
    {
        // Two chains, one after the other: 1 -> 2 -> 3 and 4 -> 5 -> 6. Program order needs 4 barriers.
        var t: L = .{};
        t.start(8);
        defer t.stop();
        t.op(1, &.{ L.r(16), L.w(32) }, &.{});
        t.op(2, &.{ L.r(32), L.w(48) }, &.{});
        t.op(3, &.{ L.r(48), L.w(64) }, &.{});
        t.op(4, &.{ L.r(16), L.w(80) }, &.{});
        t.op(5, &.{ L.r(80), L.w(96) }, &.{});
        t.op(6, &.{ L.r(96), L.w(112) }, &.{});
        try std.testing.expectEqual(@as(usize, 0), L.log.items.len); // held until the encoder ends
        t.close();
        try std.testing.expectEqualSlices(u8, &.{ 1, 4, 0, 2, 5, 0, 3, 6 }, L.order(&buf));
        try std.testing.expect(L.log.items[L.log.items.len - 1] == .end);
    }
    {
        var t: L = .{};
        t.start(8);
        defer t.stop();
        t.op(1, &.{ L.r(16), L.w(32) }, &.{});
        t.op(2, &.{ L.r(32), L.w(48) }, &.{});
        t.op(3, &.{ L.r(48), L.w(32) }, &.{}); // writes what 2 reads and 1 wrote
        t.close();
        try std.testing.expectEqualSlices(u8, &.{ 1, 0, 2, 0, 3 }, L.order(&buf));
    }
}

test "order window: a buffer that is bound but not declared counts as written" {
    const L = WindowLog;
    var buf: [32]u8 = undefined;
    var t: L = .{};
    t.start(8);
    defer t.stop();
    t.op(1, &.{ L.r(16), L.w(32) }, &.{ 16, 32 });
    t.op(2, &.{ L.r(32), L.w(48) }, &.{ 32, 48, 64 }); // 64 is not declared
    t.op(3, &.{ L.r(64), L.w(80) }, &.{ 64, 80 }); // without the rule it would run beside 1
    t.close();
    try std.testing.expectEqualSlices(u8, &.{ 1, 0, 2, 0, 3 }, L.order(&buf));
    try std.testing.expectEqual(@as(u64, 1), t.window.n_undeclared);
}

test "order window: random programs keep every conflicting pair in order with a barrier between" {
    const L = WindowLog;
    const n_ops = 40;
    var prng = std.Random.DefaultPrng.init(579);
    const rnd = prng.random();
    var moved: u64 = 0;
    var spilled: u64 = 0;
    for (0..300) |_| {
        var refs: [n_ops][3]L.wave.BufferRef = undefined;
        var t: L = .{};
        t.start(1 + rnd.uintLessThan(usize, 16));
        defer t.stop();
        for (&refs, 0..) |*rs, i| {
            for (rs) |*x| x.* = .{ .buf_raw = 16 * (1 + rnd.uintLessThan(usize, 24)), .is_write = false };
            rs[2].is_write = true;
            t.op(@intCast(i + 1), rs, &.{});
            if (rnd.uintLessThan(u8, 12) == 0) for (0..150) |_| t.enc.vt.encLaunchThreads(&L.raw, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        }
        t.close();
        spilled += t.window.n_spilled;
        var pos: [n_ops]usize = @splat(0);
        var wave_of: [n_ops]usize = @splat(0);
        var seen: usize = 0;
        var waves: usize = 0;
        for (L.log.items, 0..) |e, at| switch (e) {
            .barrier => waves += 1,
            .kernel => |k| {
                seen += 1;
                pos[k - 1] = at;
                wave_of[k - 1] = waves;
                try std.testing.expectEqual(@as(u8, @intCast(k)), L.log.items[at + 1].bytes);
            },
            else => {},
        };
        try std.testing.expectEqual(@as(usize, n_ops), seen);
        for (0..n_ops) |j| for (0..j) |i| {
            var clash = false;
            for (refs[i]) |a| for (refs[j]) |b| {
                if (a.buf_raw == b.buf_raw and (a.is_write or b.is_write)) clash = true;
            };
            if (clash) try std.testing.expect(pos[i] < pos[j] and wave_of[i] < wave_of[j]);
        };
        moved += t.window.n_moved;
    }
    try std.testing.expect(moved > 1000 and spilled > 100); // the check above is empty if nothing moves
}

/// Random programs over arrays that are freed, kept, overwritten in place and reused, run by a simulated GPU that executes
/// what the window sends. Every array that is still alive must hold the value that program order gives it.
const FusionSim = struct {
    const L = WindowLog;
    const ow = qs.mlx.order_window;
    const BUFS = 14;
    /// Buffers 1 and 2 hold weights; the program never writes to them.
    const FIRST = 3;
    const Kind = enum { other, matmul, act, alt, gelu, mul, gelu_mul };
    const Meta = struct { kind: Kind, in: [3]usize = @splat(0), out: usize };
    const Value = struct { buf: usize, hash: u64, tag: u32 = 0 };

    t: L = .{},
    rnd: std.Random,
    metas: std.ArrayListUnmanaged(Meta) = .empty,
    mem: [BUFS + 1]u64 = undefined,
    ran: usize = 0,
    live: std.ArrayListUnmanaged(Value) = .empty,
    acts: u64 = 0,

    fn hash(tag: u64, a: u64, b: u64) u64 {
        return std.hash.Wyhash.hash(tag, std.mem.asBytes(&[2]u64{ a, b }));
    }

    fn encode(self: *FusionSim, m: Meta) void {
        self.metas.append(std.testing.allocator, m) catch unreachable;
        var bound: [4]usize = undefined;
        var n: usize = 0;
        for ([_]usize{ m.in[0], m.in[1], m.in[2], m.out }) |b| if (b != 0) {
            bound[n] = 16 * b;
            n += 1;
        };
        self.t.commands(self.metas.items.len, bound[0..n]);
    }

    /// `reads` are the arrays the operation reads.
    fn op(self: *FusionSim, kind: Kind, in: [3]usize, out: usize, reads: []const *Value) void {
        // As `noteAccesses` in `mlx.zig`: only while something is tagged.
        const watched = self.t.window.n_tagged > 0;
        for (reads) |v| if (watched and v.tag != 0) self.t.window.noteRead(v.tag);
        var refs: [4]L.wave.BufferRef = undefined;
        var n: usize = 0;
        for (in) |b| if (b != 0) {
            refs[n] = L.r(16 * b);
            n += 1;
        };
        refs[n] = L.w(16 * out);
        self.t.window.beginOp(&self.t.enc, refs[0 .. n + 1]);
        self.encode(.{ .kind = kind, .in = in, .out = out });
    }

    fn alloc(self: *FusionSim) ?usize {
        const start = self.rnd.uintLessThan(usize, 3);
        next: for (0..BUFS - FIRST + 1) |i| {
            const b = FIRST + (i + start) % (BUFS - FIRST + 1);
            for (self.live.items) |v| if (v.buf == b) continue :next;
            return b;
        }
        return null;
    }

    fn add(self: *FusionSim, v: Value) void {
        self.live.appendAssumeCapacity(v);
    }

    fn pick(self: *FusionSim) *Value {
        return &self.live.items[self.rnd.uintLessThan(usize, self.live.items.len)];
    }

    fn free(self: *FusionSim, buf: usize) void {
        for (self.live.items, 0..) |v, i| if (v.buf == buf) {
            if (v.tag != 0) ow.noteFreed(v.tag);
            _ = self.live.orderedRemove(i);
            return;
        };
    }

    fn chance(self: *FusionSim, percent: u8) bool {
        return self.rnd.uintLessThan(u8, 100) < percent;
    }

    fn other(self: *FusionSim) void {
        const a = self.pick();
        if (self.chance(25)) { // in place: a new value in the same array
            self.op(.other, .{ a.buf, 0, 0 }, a.buf, &.{a});
            a.tag = 0;
            a.hash = hash(7, a.hash, 0);
            return;
        }
        const b = self.pick();
        const out = self.alloc() orelse return;
        self.op(.other, .{ a.buf, b.buf, 0 }, out, &.{ a, b });
        self.add(.{ .buf = out, .hash = hash(7, a.hash, b.hash) });
    }

    fn matmul(self: *FusionSim, x: *Value, w: usize) ?usize {
        const out = self.alloc() orelse return null;
        self.op(.matmul, .{ x.buf, w, 0 }, out, &.{x});
        const tag = self.t.window.tagValue();
        self.add(.{ .buf = out, .hash = hash(1, x.hash, w), .tag = tag });
        return out;
    }

    fn find(self: *FusionSim, buf: usize) ?*Value {
        for (self.live.items) |*v| if (v.buf == buf) return v;
        return null;
    }

    fn mlp(self: *FusionSim) void {
        if (self.live.items.len > BUFS - FIRST - 5) return;
        const x = self.pick().buf;
        const first = self.matmul(self.find(x).?, 1) orelse return;
        while (self.chance(25)) self.other();
        const second = self.matmul(self.find(x).?, 2) orelse return;
        const gate_first = self.chance(50);
        const g = if (gate_first) first else second;
        const u = if (gate_first) second else first;
        while (self.chance(25)) self.other();
        if (self.chance(20)) self.free(x);
        const gv = self.find(g).?;
        const uv = self.find(u).?;
        const out = self.alloc() orelse return;
        const tags = [2]u32{ gv.tag, uv.tag };
        self.op(.act, .{ g, u, 0 }, out, &.{ gv, uv }); // out can be the buffer of an x that is gone
        self.acts += 1;
        // As in `fusion_match.noteSwiglu`, x is known by its buffer. An operation in between can have written to it.
        if (tags[0] != 0 and tags[1] != 0 and self.t.window.beginAlt(&self.t.enc, &tags)) {
            self.encode(.{ .kind = .alt, .in = if (gate_first) .{ x, 1, 2 } else .{ x, 2, 1 }, .out = out });
            self.t.window.endAlt(&self.t.enc, true);
        }
        self.add(.{ .buf = out, .hash = hash(2, gv.hash, uv.hash) });
        if (self.chance(10)) self.other();
        if (self.chance(85)) self.free(g);
        if (self.chance(10)) self.other();
        if (self.chance(85)) self.free(u);
    }

    /// `gelu(a) * b`, with the calls in the order of Gemma's MLP: b can be made after the gelu.
    fn geluMul(self: *FusionSim) void {
        if (self.live.items.len > BUFS - FIRST - 5) return;
        const a = self.pick();
        const a_buf = a.buf;
        const gelu = self.alloc() orelse return;
        self.op(.gelu, .{ a_buf, 0, 0 }, gelu, &.{a});
        self.add(.{ .buf = gelu, .hash = hash(3, a.hash, 0), .tag = self.t.window.tagValue() });
        if (self.chance(50)) self.free(a_buf);
        while (self.chance(35)) self.other();
        const gv = self.find(gelu).?;
        const b = self.pick();
        const b_buf = b.buf;
        const tag = gv.tag;
        const out = if (self.chance(15)) b_buf else self.alloc() orelse return; // sometimes in place
        self.op(.mul, .{ gelu, b_buf, 0 }, out, &.{ gv, b });
        self.acts += 1;
        if (tag != 0 and b_buf != gelu and self.t.window.beginAlt(&self.t.enc, &.{tag})) {
            self.encode(.{ .kind = .gelu_mul, .in = .{ a_buf, b_buf, 0 }, .out = out });
            self.t.window.endAlt(&self.t.enc, true);
        }
        const value: Value = .{ .buf = out, .hash = hash(4, gv.hash, b.hash) };
        if (out == b_buf) b.* = value else self.add(value);
        if (self.chance(85) and out != gelu) self.free(gelu);
    }

    /// Runs what was sent since the last call, and compares the arrays that are alive. Two operations between barriers
    /// must not touch the same buffer if one of them writes it.
    fn runAndCompare(self: *FusionSim) !void {
        self.t.window.flush();
        var wrote: [BUFS + 1]bool = @splat(false);
        var read: [BUFS + 1]bool = @splat(false);
        for (L.log.items[self.ran..]) |e| switch (e) {
            .barrier => {
                wrote = @splat(false);
                read = @splat(false);
            },
            .kernel => |k| {
                const m = self.metas.items[k - 1];
                for (m.in) |b| if (b != 0) {
                    if (wrote[b]) return error.MissingBarrier;
                };
                if (wrote[m.out] or read[m.out]) return error.MissingBarrier;
                // A fused matmul writes its output while it still reads its inputs.
                if (m.kind == .alt) for (m.in) |b| if (b == m.out) return error.OverwritesInput;
                for (m.in) |b| read[b] = read[b] or b != 0;
                wrote[m.out] = true;
                const a = self.mem[m.in[0]];
                const b = self.mem[m.in[1]];
                self.mem[m.out] = switch (m.kind) {
                    .other => hash(7, a, if (m.in[1] == 0) 0 else b),
                    .matmul => hash(1, a, b),
                    .act => hash(2, a, b),
                    .alt => hash(2, hash(1, a, b), hash(1, a, self.mem[m.in[2]])),
                    .gelu => hash(3, a, 0),
                    .mul => hash(4, a, b),
                    .gelu_mul => hash(4, hash(3, a, 0), b),
                };
            },
            else => {},
        };
        self.ran = L.log.items.len;
        for (self.live.items) |v| if (self.mem[v.buf] != v.hash) return error.WrongValue;
        self.t.window.fenceForTest();
    }

    fn program(seed: u64) !struct { acts: u64, fused: u64 } {
        var prng = std.Random.DefaultPrng.init(seed);
        const a = std.testing.allocator;
        var self: FusionSim = .{ .rnd = prng.random() };
        for (&self.mem, 0..) |*m, i| m.* = i;
        try self.live.ensureTotalCapacity(a, BUFS);
        defer self.live.deinit(a);
        defer self.metas.deinit(a);
        self.t.start(16);
        defer self.t.stop();
        for (0..2) |_| self.add(.{ .buf = self.alloc().?, .hash = 0 });
        for (self.live.items) |*v| v.hash = v.buf;
        for (0..60) |_| {
            switch (self.rnd.uintLessThan(u8, 10)) {
                0...2 => self.mlp(),
                3...5 => self.geluMul(),
                6...8 => self.other(),
                else => {},
            }
            while (self.live.items.len > 6 or (self.live.items.len > 1 and self.chance(15))) self.free(self.pick().buf);
            if (self.chance(4)) try self.runAndCompare();
        }
        try self.runAndCompare();
        return .{ .acts = self.acts, .fused = self.t.window.n_fused };
    }
};

test "order window: fusion never changes a value that can still be read, in random programs" {
    var acts: u64 = 0;
    var fused: u64 = 0;
    for (0..20_000) |seed| {
        const r = FusionSim.program(seed) catch |e| {
            std.debug.print("seed {d}\n", .{seed});
            return e;
        };
        acts += r.acts;
        fused += r.fused;
    }
    // Both ways must be common, or the comparison above says nothing about one of them.
    try std.testing.expect(fused * 5 > acts and fused * 10 < acts * 9);
}

test "order window: the usual program order of an MLP fuses" {
    const L = WindowLog;
    const ow = qs.mlx.order_window;
    var t: L = .{};
    t.start(16);
    defer t.stop();
    t.op(1, &.{ L.r(16), L.w(32) }, &.{}); // norm
    t.op(2, &.{ L.r(32), L.w(48) }, &.{}); // gate
    const g = t.window.tagValue();
    t.op(3, &.{ L.r(32), L.w(64) }, &.{}); // up
    const u = t.window.tagValue();
    t.window.noteRead(g);
    t.window.noteRead(u);
    t.op(4, &.{ L.r(48), L.r(64), L.w(80) }, &.{}); // act
    try std.testing.expect(t.window.beginAlt(&t.enc, &.{ g, u }));
    t.enc.vt.encSetKernel(&L.raw, @ptrFromInt(9));
    t.window.endAlt(&t.enc, true);
    ow.noteFreed(g);
    ow.noteFreed(u);
    t.op(5, &.{ L.r(80), L.w(48) }, &.{}); // down, into the buffer that gate had
    t.close();
    var buf: [16]u8 = undefined;
    try std.testing.expectEqualSlices(u8, &.{ 1, 0, 9, 0, 5 }, L.order(&buf));
}

test "order window: size 0 leaves the encoder alone, size 1 is program order" {
    const L = WindowLog;
    var off: L = .{};
    off.start(0);
    try std.testing.expect(off.enc.vt == &off.vt);
    try std.testing.expect(qs.mlx.order_window.forEncoder(&off.enc) == null);
    off.stop();

    var one: L = .{};
    one.start(1);
    defer one.stop();
    one.op(1, &.{L.w(32)}, &.{});
    one.op(2, &.{ L.r(32), L.w(48) }, &.{});
    one.op(3, &.{L.w(64)}, &.{});
    one.close();
    var buf: [8]u8 = undefined;
    try std.testing.expectEqualSlices(u8, &.{ 1, 0, 2, 3 }, L.order(&buf));
}

test "order window: an operation that is too large for its record is sent whole, between barriers" {
    const L = WindowLog;
    const big: [4000]u8 = @splat(7);
    // Too many commands, too many bytes, too many declared buffers, too many undeclared ones.
    for (0..4) |case| {
        var t: L = .{};
        t.start(8);
        defer t.stop();
        t.op(1, &.{ L.r(16), L.w(32) }, &.{});
        var many: [80]L.wave.BufferRef = undefined;
        for (&many, 0..) |*x, i| x.* = L.r(16 * (i + 100));
        t.op(2, if (case == 2) &many else &.{L.w(48)}, &.{});
        const extra: usize = switch (case) {
            0 => 200,
            1 => 3,
            2 => 0,
            else => 90,
        };
        for (0..extra) |i| switch (case) {
            0 => t.enc.vt.encLaunchThreads(&L.raw, .{ 1, 1, 1 }, .{ 1, 1, 1 }),
            1 => t.enc.vt.encSetBytes(&L.raw, &big, big.len, 1),
            else => t.enc.vt.encSetBuffer(&L.raw, @ptrFromInt(16 * (i + 500)), 0, 1),
        };
        t.op(3, &.{ L.r(16), L.w(64) }, &.{}); // independent, but it stays behind the large one
        t.close();
        var buf: [8]u8 = undefined;
        try std.testing.expectEqualSlices(u8, &.{ 1, 0, 2, 0, 3 }, L.order(&buf));
        try std.testing.expectEqual(@as(u64, 1), t.window.n_spilled);
        var launches: usize = 0;
        var sevens: usize = 0;
        for (L.log.items) |e| switch (e) {
            .launch => launches += 1,
            .bytes => |b| sevens += @intFromBool(b == 7),
            else => {},
        };
        try std.testing.expectEqual(@as(usize, if (case == 0) 203 else 3), launches);
        try std.testing.expectEqual(@as(usize, if (case == 1) 3 else 0), sevens);
    }
}

test "order window: threadgroup memory of one operation does not reach its new neighbour; direct encoding flushes first" {
    const L = WindowLog;
    var t: L = .{};
    t.start(8);
    defer t.stop();
    t.op(1, &.{L.w(16)}, &.{});
    t.enc.vt.encSetSharedMem(&L.raw, 128, 3);
    t.op(2, &.{L.w(32)}, &.{});
    t.window.beginDirect(&t.enc);
    try std.testing.expect(t.enc.vt == &t.vt);
    const want = [_]L.Event{ .{ .kernel = 1 }, .{ .bytes = 1 }, .launch, .{ .tgmem = 128 }, .{ .tgmem = 0 }, .{ .kernel = 2 }, .{ .bytes = 2 }, .launch };
    try std.testing.expectEqualDeep(@as([]const L.Event, &want), L.log.items);
    t.enc.bound_tgmem_mask = 0;
    t.window.endDirect(&t.enc);
    try std.testing.expect(qs.mlx.order_window.forEncoder(&t.enc) == &t.window);
    t.close();
}

test "encoder: live XOR recording refuses attachRecorder on live encoder and verifyLive dual state" {
    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();

    const Dummy = struct {
        var fake_raw: u8 = 0;
        const vt: qs.backend.VTable = .{
            .kind = .metal,
            .deviceInitDefault = undefined,
            .deviceRelease = undefined,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = undefined,
            .streamRelease = undefined,
            .residencyAdd = null,
            .residencyRemove = null,
            .residencyCommit = null,
            .bufferAlloc = undefined,
            .bufferWrapHostNoCopy = undefined,
            .bufferRetain = undefined,
            .bufferRelease = undefined,
            .copyH2D = undefined,
            .copyD2H = undefined,
            .kernelCompile = undefined,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = undefined,
            .eventCreate = undefined,
            .eventRelease = undefined,
            .eventValue = undefined,
            .eventSignalCpu = undefined,
            .cmdBegin = undefined,
            .cmdWaitEvent = undefined,
            .cmdSignalEvent = undefined,
            .cmdBeginCompute = undefined,
            .cmdBeginComputeConcurrent = null,
            .encSetKernel = undefined,
            .encSetBuffer = undefined,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = undefined,
            .encSetSharedMem = undefined,
            .encBarrier = undefined,
            .encLaunchBlocks = undefined,
            .encLaunchThreads = undefined,
            .encEnd = undefined,
            .cmdAddCompletedHandler = undefined,
            .cmdCommitAsync = undefined,
            .cmdWait = undefined,
            .cmdCommitAndWait = undefined,
            .cmdRelease = undefined,
            .lastError = undefined,
        };
    };

    var live_enc: qs.Encoder = .{
        .vt = &Dummy.vt,
        .raw = @ptrCast(&Dummy.fake_raw),
    };
    try std.testing.expectError(qs.Error.UnsupportedOperation, live_enc.attachRecorder(&graph));
    try std.testing.expect(live_enc.recorder == null);

    // Detaching null on a live encoder is a harmless no-op.
    try live_enc.attachRecorder(null);

    // Even if mutated directly into dual state, checkLive/verifyLive fails closed.
    live_enc.recorder = &graph;
    try std.testing.expectError(qs.Error.UnsupportedOperation, live_enc.checkLive());
}

test "op_contract: isWriteInputSlot and single-owner MAX_METAL_BUFFERS invariants (#875)" {
    const oc = qs.op_contract;
    try std.testing.expectEqual(oc.MAX_METAL_BUFFERS, @as(usize, qs.types.MAX_METAL_BUFFERS));

    for (0..40) |slot| {
        try std.testing.expect(!oc.isWriteInputSlot(0, slot));
        // No 0xFFFF_FFFF sentinel: slots >= MAX_METAL_BUFFERS (31) are never written.
        try std.testing.expectEqual(slot < oc.MAX_METAL_BUFFERS, oc.isWriteInputSlot(0xFFFF_FFFF, slot));
    }
    const mask: u32 = (1 << 0) | (1 << 3) | (1 << 30);
    try std.testing.expect(oc.isWriteInputSlot(mask, 0));
    try std.testing.expect(!oc.isWriteInputSlot(mask, 1));
    try std.testing.expect(!oc.isWriteInputSlot(mask, 2));
    try std.testing.expect(oc.isWriteInputSlot(mask, 3));
    try std.testing.expect(oc.isWriteInputSlot(mask, 30));
    try std.testing.expect(!oc.isWriteInputSlot(mask, 31));
    try std.testing.expect(!oc.isWriteInputSlot(mask, 35));
}

test "custom_kernel: CbC reflection encoder invariants (written_slots OR, null refusal, inline refusal) (#875)" {
    const ck = qs.custom_kernel;
    const oc = qs.op_contract;
    var dummy_a: u8 = 0;
    var dummy_b: u8 = 0;
    var dummy_out: u8 = 0;
    var inline_val: u32 = 42;
    const t_a = try qs.Tensor.initContiguous(@ptrCast(&dummy_a), 0, null, &.{4}, .float32);
    const t_b = try qs.Tensor.initContiguous(@ptrCast(&dummy_b), 0, null, &.{4}, .float32);
    const t_inline = try qs.Tensor.initInline(@ptrCast(&inline_val), &.{1}, .uint32);
    const t_out = try qs.Tensor.initContiguous(@ptrCast(&dummy_out), 0, null, &.{4}, .float32);

    // checkDeclaredWriteInputs refuses out-of-range bits and bit 31.
    try ck.checkDeclaredWriteInputs(0, 3);
    try ck.checkDeclaredWriteInputs((1 << 0) | (1 << 2), 3);
    try std.testing.expectError(qs.Error.InvalidShape, ck.checkDeclaredWriteInputs(1 << 3, 3));
    try std.testing.expectError(qs.Error.InvalidShape, ck.checkDeclaredWriteInputs(0x8000_0000, 3));
    try std.testing.expectError(qs.Error.InvalidShape, ck.checkDeclaredWriteInputs(0xFFFF_FFFF, 3));
    try std.testing.expectError(qs.Error.InvalidShape, ck.checkDeclaredWriteInputs(1, 0));

    const vt = qs.backend.stubVTable(.metal);
    const ck_kid = oc.kernelId(oc.CUSTOM_KERNEL_FAMILY_NAME);

    // 1. Custom-kernel pipeline without reflection (`written_slots == null`) is refused on record.
    {
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var rec: qs.Encoder = .{ .vt = &vt, .raw = null };
        try rec.attachRecorder(&graph);
        const pso_no_refl: qs.Pipeline = .{
            .vt = &vt,
            .raw = @ptrFromInt(0x101),
            .max_tg_threads = 256,
            .simd_width = 32,
            .static_tg_memory_bytes = 0,
            .written_slots = null,
            .math_mode = .fast,
            .kernel_id = ck_kid,
        };
        try rec.bindPipeline(qs.op_contract.mintTestTicket(), pso_no_refl);
        try rec.setTensorReadOnly(t_a, 0);
        try rec.setTensor(t_out, 1);
        try std.testing.expectError(qs.Error.UnsupportedOperation, rec.launchThreads(qs.op_contract.mintTestTicket(), .{ 4, 1, 1 }, .{ 4, 1, 1 }));
        try std.testing.expectEqual(@as(usize, 0), graph.cmds.items.len);
    }

    // 2. Inline bind (`setBytes` or `inline_ptr`) of a reflected written slot is refused at bind time.
    {
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var rec: qs.Encoder = .{ .vt = &vt, .raw = null };
        try rec.attachRecorder(&graph);
        const pso_w0: qs.Pipeline = .{
            .vt = &vt,
            .raw = @ptrFromInt(0x102),
            .max_tg_threads = 256,
            .simd_width = 32,
            .static_tg_memory_bytes = 0,
            .written_slots = (1 << 0) | (1 << 2),
            .math_mode = .fast,
            .kernel_id = ck_kid,
        };
        try rec.bindPipeline(qs.op_contract.mintTestTicket(), pso_w0);
        try std.testing.expectError(qs.Error.UnsupportedOperation, rec.setBytes(&inline_val, @sizeOf(u32), 0));
        try std.testing.expectError(qs.Error.UnsupportedOperation, rec.setTensorReadOnly(t_inline, 0));
        // Slot 1 is NOT in `written_slots`, so inline bind at slot 1 succeeds.
        try rec.setBytes(&inline_val, @sizeOf(u32), 1);
    }

    // 3. Recorded `is_write = caller_flag OR written_slots bit`: a caller that binds slot 0
    //    read-only still gets `is_write = true` when reflection reports slot 0 writable, and a
    //    caller that binds slot 1 writable keeps `is_write = true` (OR never lowers).
    {
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var rec: qs.Encoder = .{ .vt = &vt, .raw = null };
        try rec.attachRecorder(&graph);
        const pso_refl: qs.Pipeline = .{
            .vt = &vt,
            .raw = @ptrFromInt(0x103),
            .max_tg_threads = 256,
            .simd_width = 32,
            .static_tg_memory_bytes = 0,
            .written_slots = (1 << 0) | (1 << 3),
            .math_mode = .fast,
            .kernel_id = ck_kid,
        };
        try rec.bindPipeline(qs.op_contract.mintTestTicket(), pso_refl);
        try rec.setTensorReadOnly(t_a, 0); // reflected writable -> upgraded to true
        try rec.setTensor(t_b, 1); // caller writable, reflected ro -> stays true
        try rec.setTensorReadOnly(t_b, 2); // both ro -> false
        try rec.setTensor(t_out, 3); // both writable -> true
        try rec.launchThreads(qs.op_contract.mintTestTicket(), .{ 4, 1, 1 }, .{ 4, 1, 1 });
        try std.testing.expectEqual(@as(usize, 4), graph.bindings.items.len);
        try std.testing.expect(graph.bindings.items[0].is_write);
        try std.testing.expect(graph.bindings.items[1].is_write);
        try std.testing.expect(!graph.bindings.items[2].is_write);
        try std.testing.expect(graph.bindings.items[3].is_write);
    }

    // 4. Dispatch-time guard isolation (`checkCustomKernelDispatchAllowed`): binding inline bytes
    //    at slot 0 BEFORE switching to a `qs_ck_*` pipeline whose reflected `written_slots`
    //    includes slot 0 passes the bind-time check and MUST be refused at dispatch time.
    {
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var rec: qs.Encoder = .{ .vt = &vt, .raw = null };
        try rec.attachRecorder(&graph);
        try rec.setBytes(&inline_val, @sizeOf(u32), 0);
        const pso_w0: qs.Pipeline = .{
            .vt = &vt,
            .raw = @ptrFromInt(0x104),
            .max_tg_threads = 256,
            .simd_width = 32,
            .static_tg_memory_bytes = 0,
            .written_slots = (1 << 0),
            .math_mode = .fast,
            .kernel_id = ck_kid,
        };
        try rec.bindPipeline(qs.op_contract.mintTestTicket(), pso_w0);
        try std.testing.expectError(qs.Error.UnsupportedOperation, rec.launchThreads(qs.op_contract.mintTestTicket(), .{ 4, 1, 1 }, .{ 4, 1, 1 }));
        try std.testing.expectError(qs.Error.UnsupportedOperation, rec.launchThreadgroups(qs.op_contract.mintTestTicket(), .{ 1, 1, 1 }, .{ 4, 1, 1 }));
    }
}

test "readback: discrete VRAM guard, unbound refusal, stream_epoch fault propagation, and late deinit (Rev 2.8 §3.3)" {
    const FakeRb = struct {
        var backing: [256]u8 align(16) = @splat(0);
        var buf_released: usize = 0;

        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            return .{
                .raw = @ptrCast(&backing[0]),
                .host_ptr = if (domain == .unified_shared) @ptrCast(&backing[0]) else null,
                .len = len,
                .domain = domain,
            };
        }
        fn bufRelease(_: *anyopaque) void {
            buf_released += 1;
        }
        const vt: qs.backend.VTable = .{
            .kind = .metal,
            .deviceInitDefault = undefined,
            .deviceRelease = undefined,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = undefined,
            .streamRelease = undefined,
            .residencyAdd = null,
            .residencyRemove = null,
            .residencyCommit = null,
            .bufferAlloc = bufAlloc,
            .bufferWrapHostNoCopy = undefined,
            .bufferRetain = undefined,
            .bufferRelease = bufRelease,
            .copyH2D = undefined,
            .copyD2H = undefined,
            .kernelCompile = undefined,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = undefined,
            .eventCreate = undefined,
            .eventRelease = undefined,
            .eventValue = undefined,
            .eventSignalCpu = undefined,
            .cmdBegin = undefined,
            .cmdWaitEvent = undefined,
            .cmdSignalEvent = undefined,
            .cmdBeginCompute = undefined,
            .cmdBeginComputeConcurrent = null,
            .encSetKernel = undefined,
            .encSetBuffer = undefined,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = undefined,
            .encSetSharedMem = undefined,
            .encBarrier = undefined,
            .encLaunchBlocks = undefined,
            .encLaunchThreads = undefined,
            .encEnd = undefined,
            .cmdAddCompletedHandler = undefined,
            .cmdCommitAsync = undefined,
            .cmdWait = undefined,
            .cmdCommitAndWait = undefined,
            .cmdRelease = undefined,
            .lastError = undefined,
        };
    };

    const hc = try qs.HoldContext.create();
    defer hc.destroy();
    var fake_dev_raw: u8 = 0;

    // 1. Discrete VRAM device (`has_unified_memory = false`) fails closed.
    const discrete_dev: qs.Device = .{
        .vt = &FakeRb.vt,
        .raw = @ptrCast(&fake_dev_raw),
        .info = .{
            .backend = .cuda,
            .has_unified_memory = false,
            .matrix_accel = .none,
        },
        .env = try qs.config.snapshot(),
    };
    try std.testing.expectError(qs.Error.UnsupportedOperation, qs.Readback(f32).initWithHoldContext(discrete_dev, hc, 4));

    // 2. UMA device succeeds, refuses unbound read(), honors stream_epoch fault & success.
    const uma_dev: qs.Device = .{
        .vt = &FakeRb.vt,
        .raw = @ptrCast(&fake_dev_raw),
        .info = .{
            .backend = .metal,
            .has_unified_memory = true,
            .matrix_accel = .none,
        },
        .env = try qs.config.snapshot(),
    };
    FakeRb.buf_released = 0;
    var rb = try qs.Readback(u32).initWithHoldContext(uma_dev, hc, 4);
    try std.testing.expectError(qs.Error.UnsupportedOperation, rb.read());

    const words: [*]u32 = @ptrCast(@alignCast(&FakeRb.backing[0]));
    words[0] = 11;
    words[1] = 22;
    words[2] = 33;
    words[3] = 44;

    const EpochChecker = struct {
        var fail: bool = false;
        fn check(_: *anyopaque, _: u64) qs.Error!void {
            if (fail) return qs.Error.CommandBufferExecutionFailed;
        }
    };
    var dummy_ctx: u8 = 0;
    rb.attachProducer(.{ .stream_epoch = .{
        .ctx = @ptrCast(&dummy_ctx),
        .epoch = 7,
        .check_fn = EpochChecker.check,
    } });

    // Producer fault propagates; never returns stale bytes.
    EpochChecker.fail = true;
    try std.testing.expectError(qs.Error.CommandBufferExecutionFailed, rb.read());

    // Healthy producer returns exact slice.
    EpochChecker.fail = false;
    const out = try rb.read();
    try std.testing.expectEqualSlices(u32, &.{ 11, 22, 33, 44 }, out);

    // 3. Dropping Readback while a GPU hold is in flight defers buffer release until hold drop.
    const h = rb.buf.ownerHold().?;
    h.acquireOpen();
    h.promoteOpenToGpu();
    rb.deinit();
    try std.testing.expectEqual(@as(usize, 0), FakeRb.buf_released);
    _ = h.releaseGpu();
    try std.testing.expectEqual(@as(usize, 1), FakeRb.buf_released);
}

test "backend.metal: probe-enabled macOS test build exposes Metal test probes" {
    if (comptime @import("builtin").os.tag != .macos) return;
    comptime {
        if (std.meta.tags(qs.backend.metal.c.CP.Name).len == 0) {
            @compileError("probe-enabled macOS test build must expose Metal test probes");
        }
    }
    try std.testing.expect(qs.backend.metal.eagerImpHitsForTest() != null);
}

test "lifecycle.hold: non-test process exit emits zero stderr diagnostic noise" {
    const probe_path = @import("mem_diag_probe_opts").probe_exe_path;
    const res = try std.process.run(std.testing.allocator, std.testing.io, .{
        .argv = &.{probe_path},
        .stdout_limit = .limited(4096),
        .stderr_limit = .limited(4096),
    });
    defer std.testing.allocator.free(res.stdout);
    defer std.testing.allocator.free(res.stderr);
    try std.testing.expect(res.term == .exited and res.term.exited == 0);
    try std.testing.expectEqualStrings("", res.stderr);
}

fn applyInPlaceRecurrentStepForTest(state: []u8, tok: u32) void {
    var carry: u32 = tok *% 0x9E37_79B1 +% 0x85EB_CA6B;
    for (state, 0..) |*b, idx| {
        const cur: u32 = b.*;
        const mixed = ((cur *% 33) ^ carry ^ @as(u32, @intCast(idx * 17))) +% (tok & 0xFF);
        b.* = @truncate(mixed ^ (mixed >> 8));
        carry = (carry *% 1664525) +% 1013904223 ^ @as(u32, b.*);
    }
}

test "RecurrentStateSlot: enforces non-aliasing, backing storage, and matching sizes" {
    const a = std.testing.allocator;
    const RecurrentStateSlot = qs.kv.RecurrentStateSlot;
    const StateBuffer = qs.kv.StateBuffer;
    var b0: [32]u8 = @splat(0x11);
    var b1: [32]u8 = @splat(0x22);
    var b_small: [16]u8 = @splat(0x33);

    try std.testing.expectError(qs.kv.Error.InvalidConfig, RecurrentStateSlot.init(a, &.{}));

    try std.testing.expectError(
        qs.kv.Error.InvalidArgument,
        RecurrentStateSlot.init(a, &.{.{
            StateBuffer.fromHostSlice(&b0, 1),
            StateBuffer.fromHostSlice(&b_small, 2),
        }}),
    );

    try std.testing.expectError(
        qs.kv.Error.InvalidArgument,
        RecurrentStateSlot.init(a, &.{.{ .{ .nbytes = 0 }, .{ .nbytes = 0 } }}),
    );

    try std.testing.expectError(
        qs.kv.Error.InvalidArgument,
        RecurrentStateSlot.init(a, &.{.{
            StateBuffer.fromHostSlice(&b0, 1),
            StateBuffer.fromHostSlice(&b0, 2),
        }}),
    );
    try std.testing.expectError(
        qs.kv.Error.InvalidArgument,
        RecurrentStateSlot.init(a, &.{.{
            StateBuffer.fromHostSlice(&b0, 7),
            StateBuffer.fromHostSlice(&b1, 7),
        }}),
    );

    var b2: [32]u8 = @splat(0x44);
    try std.testing.expectError(
        qs.kv.Error.InvalidArgument,
        RecurrentStateSlot.init(a, &.{
            .{ StateBuffer.fromHostSlice(&b0, 1), StateBuffer.fromHostSlice(&b1, 2) },
            .{ StateBuffer.fromHostSlice(&b2, 3), StateBuffer.fromHostSlice(&b1, 4) },
        }),
    );

    var slot = try RecurrentStateSlot.init(a, &.{
        .{ StateBuffer.fromHostSlice(&b0, 1), StateBuffer.fromHostSlice(&b1, 2) },
    });
    defer slot.deinit();
    try std.testing.expectEqual(@as(usize, 1), slot.laneCount());
}

test "RecurrentStateSlot: reject restores committed state bit-for-bit" {
    const a = std.testing.allocator;
    const RecurrentStateSlot = qs.kv.RecurrentStateSlot;
    const StateBuffer = qs.kv.StateBuffer;
    var b0: [64]u8 = undefined;
    var b1: [64]u8 = @splat(0xEE);
    for (&b0, 0..) |*byte, i| byte.* = @truncate(i * 7 + 3);
    const initial_snapshot = b0;

    var slot = try RecurrentStateSlot.init(a, &.{
        .{ StateBuffer.fromHostSlice(&b0, 10), StateBuffer.fromHostSlice(&b1, 11) },
    });
    defer slot.deinit();

    try slot.beginRound(0, 1);
    const prov = try slot.prepareProvisional(0, null);
    try std.testing.expectEqualSlices(u8, &initial_snapshot, prov.host_bytes.?);

    applyInPlaceRecurrentStepForTest(prov.host_bytes.?, 999);
    try std.testing.expect(!std.mem.eql(u8, &initial_snapshot, prov.host_bytes.?));

    try slot.applyVerdict(0, 1, false);
    try std.testing.expectEqual(@as(u1, 0), try slot.committedIndex(0));
    try std.testing.expectEqual(@as(?u64, null), try slot.pendingRound(0));
    try std.testing.expect(!(try slot.isProvisionalSeeded(0)));
    try std.testing.expectEqualSlices(u8, &initial_snapshot, (try slot.committedBuffer(0)).host_bytes.?);
}

test "RecurrentStateSlot: partial accept recomputes j accepted tokens from committed into provisional and matches plain decode bit-for-bit" {
    const a = std.testing.allocator;
    const RecurrentStateSlot = qs.kv.RecurrentStateSlot;
    const StateBuffer = qs.kv.StateBuffer;
    var ref_state: [64]u8 = undefined;
    for (&ref_state, 0..) |*byte, i| byte.* = @truncate((i * 19 + 11) ^ 0x5A);

    var buf_a: [64]u8 = ref_state;
    var buf_b: [64]u8 = @splat(0xCC);

    var slot = try RecurrentStateSlot.init(a, &.{
        .{ StateBuffer.fromHostSlice(&buf_a, 200), StateBuffer.fromHostSlice(&buf_b, 201) },
    });
    defer slot.deinit();

    const drafted = [_]u32{ 101, 202, 303, 404 };
    const accepted_count: usize = 2;

    // Plain reference advances ONLY through the 2 accepted tokens.
    for (drafted[0..accepted_count]) |tok| {
        applyInPlaceRecurrentStepForTest(&ref_state, tok);
    }

    // Speculative draft advances provisional through ALL 4 drafted tokens (diverging on tokens 3 & 4).
    try slot.beginRound(0, 7);
    const prov = try slot.prepareProvisional(0, null);
    for (drafted) |tok| {
        applyInPlaceRecurrentStepForTest(prov.host_bytes.?, tok);
    }
    try std.testing.expect(!std.mem.eql(u8, &ref_state, prov.host_bytes.?));

    const RecomputeCtx = struct {
        tokens: []const u32,
        fail: bool = false,
        fn run(ctx: *anyopaque, _: usize, dst: StateBuffer, n_acc: usize) qs.kv.Error!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (self.fail) return qs.kv.Error.InvalidState;
            for (self.tokens[0..n_acc]) |tok| {
                applyInPlaceRecurrentStepForTest(dst.host_bytes.?, tok);
            }
        }
    };

    // Failure during recompute leaves committed intact, round pending, and provisional_seeded cleared.
    var fail_ctx: RecomputeCtx = .{ .tokens = &drafted, .fail = true };
    try std.testing.expectError(
        qs.kv.Error.InvalidState,
        slot.recomputePartialAccept(0, 7, accepted_count, null, .{
            .ctx = @ptrCast(&fail_ctx),
            .recomputeFn = RecomputeCtx.run,
        }),
    );
    try std.testing.expectEqual(@as(u1, 0), try slot.committedIndex(0));
    try std.testing.expectEqual(@as(?u64, 7), try slot.pendingRound(0));
    try std.testing.expect(!(try slot.isProvisionalSeeded(0)));
    // Unseeded full-accept is now refused after failed recompute.
    try std.testing.expectError(qs.kv.Error.InvalidState, slot.applyVerdict(0, 7, true));

    // Succeeding partial-accept recomputes 2 accepted tokens from committed into provisional and flips.
    var ok_ctx: RecomputeCtx = .{ .tokens = &drafted, .fail = false };
    try slot.recomputePartialAccept(0, 7, accepted_count, null, .{
        .ctx = @ptrCast(&ok_ctx),
        .recomputeFn = RecomputeCtx.run,
    });
    try std.testing.expectEqual(@as(u1, 1), try slot.committedIndex(0));
    try std.testing.expectEqual(@as(?u64, null), try slot.pendingRound(0));
    try std.testing.expectEqualSlices(u8, &ref_state, (try slot.committedBuffer(0)).host_bytes.?);
}

test "RecurrentStateSlot: reject then accept across four rounds matches plain decode bit-for-bit" {
    const a = std.testing.allocator;
    const RecurrentStateSlot = qs.kv.RecurrentStateSlot;
    const StateBuffer = qs.kv.StateBuffer;
    var ref_state: [64]u8 = undefined;
    for (&ref_state, 0..) |*byte, i| byte.* = @truncate((i * 13 + 5) ^ 0xA5);

    var buf_a: [64]u8 = ref_state;
    var buf_b: [64]u8 = @splat(0xDE);

    var slot = try RecurrentStateSlot.init(a, &.{
        .{ StateBuffer.fromHostSlice(&buf_a, 100), StateBuffer.fromHostSlice(&buf_b, 101) },
    });
    defer slot.deinit();

    try slot.beginRound(0, 1);
    const prov1_a = try slot.prepareProvisional(0, null);
    applyInPlaceRecurrentStepForTest(prov1_a.host_bytes.?, 42);
    const prov1_b = try slot.prepareProvisional(0, null);
    try std.testing.expectEqual(prov1_a.buffer_id, prov1_b.buffer_id);
    applyInPlaceRecurrentStepForTest(prov1_b.host_bytes.?, 77);
    try slot.applyVerdict(0, 1, false);
    try std.testing.expectEqual(@as(u1, 0), try slot.committedIndex(0));
    try std.testing.expectEqualSlices(u8, &ref_state, (try slot.committedBuffer(0)).host_bytes.?);

    applyInPlaceRecurrentStepForTest(&ref_state, 314);
    try slot.beginRound(0, 2);
    const prov2 = try slot.prepareProvisional(0, null);
    applyInPlaceRecurrentStepForTest(prov2.host_bytes.?, 314);
    try slot.applyVerdict(0, 2, true);
    try std.testing.expectEqual(@as(u1, 1), try slot.committedIndex(0));
    try std.testing.expectEqualSlices(u8, &ref_state, (try slot.committedBuffer(0)).host_bytes.?);

    try slot.beginRound(0, 3);
    const prov3 = try slot.prepareProvisional(0, null);
    applyInPlaceRecurrentStepForTest(prov3.host_bytes.?, 8888);
    try slot.applyVerdict(0, 3, false);
    try std.testing.expectEqual(@as(u1, 1), try slot.committedIndex(0));
    try std.testing.expectEqualSlices(u8, &ref_state, (try slot.committedBuffer(0)).host_bytes.?);

    applyInPlaceRecurrentStepForTest(&ref_state, 271);
    try slot.beginRound(0, 4);
    const prov4 = try slot.prepareProvisional(0, null);
    applyInPlaceRecurrentStepForTest(prov4.host_bytes.?, 271);
    try slot.applyVerdict(0, 4, true);
    try std.testing.expectEqual(@as(u1, 0), try slot.committedIndex(0));
    try std.testing.expectEqualSlices(u8, &ref_state, (try slot.committedBuffer(0)).host_bytes.?);
}

test "RecurrentStateSlot: per-lane independence in batch of 2 and depth=1 ActiveLease guard" {
    const a = std.testing.allocator;
    const RecurrentStateSlot = qs.kv.RecurrentStateSlot;
    const StateBuffer = qs.kv.StateBuffer;
    var l0_a: [32]u8 = @splat(0x10);
    var l0_b: [32]u8 = @splat(0xAA);
    var l1_a: [32]u8 = @splat(0x20);
    var l1_b: [32]u8 = @splat(0xBB);

    var expected_l0: [32]u8 = l0_a;
    applyInPlaceRecurrentStepForTest(&expected_l0, 55);
    const expected_l1: [32]u8 = l1_a;

    var slot = try RecurrentStateSlot.init(a, &.{
        .{ StateBuffer.fromHostSlice(&l0_a, 1), StateBuffer.fromHostSlice(&l0_b, 2) },
        .{ StateBuffer.fromHostSlice(&l1_a, 3), StateBuffer.fromHostSlice(&l1_b, 4) },
    });
    defer slot.deinit();

    try slot.beginRound(0, 10);
    try std.testing.expectError(qs.kv.Error.ActiveLease, slot.beginRound(0, 11));
    try slot.beginRound(1, 10);
    const p0 = try slot.prepareProvisional(0, null);
    const p1 = try slot.prepareProvisional(1, null);
    applyInPlaceRecurrentStepForTest(p0.host_bytes.?, 55);
    applyInPlaceRecurrentStepForTest(p1.host_bytes.?, 66);

    try std.testing.expectError(qs.kv.Error.InvalidArgument, slot.applyBatchVerdicts(10, &.{
        .{ .lane = 0, .accepted = true },
        .{ .lane = 0, .accepted = false },
    }));
    try slot.applyBatchVerdicts(10, &.{
        .{ .lane = 0, .accepted = true },
        .{ .lane = 1, .accepted = false },
    });

    try std.testing.expectEqual(@as(u1, 1), try slot.committedIndex(0));
    try std.testing.expectEqual(@as(u1, 0), try slot.committedIndex(1));
    try std.testing.expectEqualSlices(u8, &expected_l0, (try slot.committedBuffer(0)).host_bytes.?);
    try std.testing.expectEqualSlices(u8, &expected_l1, (try slot.committedBuffer(1)).host_bytes.?);
}

test "RecurrentStateSlot: single copy callback idempotency, unbacked/offset guards, and unseeded accept refusal" {
    const a = std.testing.allocator;
    const RecurrentStateSlot = qs.kv.RecurrentStateSlot;
    const StateBuffer = qs.kv.StateBuffer;
    const unbacked: StateBuffer = .{ .nbytes = 64 };
    try std.testing.expectError(qs.kv.Error.InvalidArgument, unbacked.validate());

    var slab: [128]u8 = @splat(0x7A);
    const raw_buf: *anyopaque = @ptrFromInt(0x9000);
    const t_c = try qs.types.Tensor.initContiguous(raw_buf, 0, slab[0..64].ptr, &.{16}, .float32);
    const t_p_ok = try qs.types.Tensor.initContiguous(raw_buf, 64, slab[64..128].ptr, &.{16}, .float32);
    const t_p_bad = try qs.types.Tensor.initContiguous(raw_buf, 32, slab[32..96].ptr, &.{16}, .float32);

    const sb_c = try StateBuffer.fromTensor(t_c, .{ .slot = 1, .generation = 1 }, 500);
    const sb_p_ok = try StateBuffer.fromTensor(t_p_ok, .{ .slot = 1, .generation = 1 }, 500);
    const sb_p_bad = try StateBuffer.fromTensor(t_p_bad, .{ .slot = 1, .generation = 1 }, 500);
    try std.testing.expect(!StateBuffer.aliases(sb_c, sb_p_ok));
    try std.testing.expect(StateBuffer.aliases(sb_c, sb_p_bad));
    try std.testing.expectError(qs.kv.Error.InvalidArgument, RecurrentStateSlot.init(a, &.{.{ sb_c, sb_p_bad }}));

    var slot = try RecurrentStateSlot.init(a, &.{.{ sb_c, sb_p_ok }});
    defer slot.deinit();
    try slot.beginRound(0, 1);
    try std.testing.expectError(qs.kv.Error.InvalidState, slot.applyVerdict(0, 1, true));
    try slot.abortRound(0, 1);
    try std.testing.expect(!slot.hasAnyPendingRound());
}

test "pool: setSlcBudget stores static chip SLC budget without quickdevice import (Rev 2.8 §4.4)" {
    const FakeSlc = struct {
        var queue_raw: u8 = 0;
        var dev_raw: u8 = 0;
        const vt: qs.backend.VTable = .{
            .kind = .metal,
            .deviceInitDefault = undefined,
            .deviceRelease = undefined,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = undefined,
            .streamRelease = undefined,
            .residencyAdd = null,
            .residencyRemove = null,
            .residencyCommit = null,
            .bufferAlloc = undefined,
            .bufferWrapHostNoCopy = undefined,
            .bufferRetain = undefined,
            .bufferRelease = undefined,
            .copyH2D = undefined,
            .copyD2H = undefined,
            .kernelCompile = undefined,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = undefined,
            .eventCreate = undefined,
            .eventRelease = undefined,
            .eventValue = undefined,
            .eventSignalCpu = undefined,
            .cmdBegin = undefined,
            .cmdWaitEvent = undefined,
            .cmdSignalEvent = undefined,
            .cmdBeginCompute = undefined,
            .cmdBeginComputeConcurrent = null,
            .encSetKernel = undefined,
            .encSetBuffer = undefined,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = undefined,
            .encSetSharedMem = undefined,
            .encBarrier = undefined,
            .encLaunchBlocks = undefined,
            .encLaunchThreads = undefined,
            .encEnd = undefined,
            .cmdAddCompletedHandler = undefined,
            .cmdCommitAsync = undefined,
            .cmdWait = undefined,
            .cmdCommitAndWait = undefined,
            .cmdRelease = undefined,
            .lastError = undefined,
        };
    };

    const dev: qs.Device = .{
        .vt = &FakeSlc.vt,
        .raw = @ptrCast(&FakeSlc.dev_raw),
        .info = .{
            .backend = .metal,
            .has_unified_memory = true,
            .matrix_accel = .none,
        },
        .env = try qs.config.snapshot(),
    };
    const queue: qs.Stream = .{ .vt = &FakeSlc.vt, .raw = @ptrCast(&FakeSlc.queue_raw) };
    var slc_led = qs.MemoryLedger.init(std.math.maxInt(u64));
    defer slc_led.deinit();
    const hc = try qs.HoldContext.createForQueue(queue.raw, null, null, null, &slc_led);
    defer hc.destroy();

    var pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, dev, queue, hc);
    defer pool.deinit();

    try std.testing.expectEqual(@as(usize, 0), pool.slcBudget());
    pool.setSlcBudget(96 * 1024 * 1024);
    try std.testing.expectEqual(@as(usize, 96 * 1024 * 1024), pool.slcBudget());
    pool.setSlcBudget(0);
    try std.testing.expectEqual(@as(usize, 0), pool.slcBudget());
}

test "pool option 0 (§4.5.4 Tests 1 & 2): non-blocking parallel CPU scatter under headroom + backpressure under tight limit" {
    const FakeOpt0 = struct {
        var dev_raw: u8 = 0;
        var queue_raw: u8 = 0;
        var alloc_count: std.atomic.Value(usize) = .init(0);
        var flush_calls: std.atomic.Value(usize) = .init(0);

        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            _ = alloc_count.fetchAdd(1, .monotonic);
            const slice = std.heap.c_allocator.alloc(u8, len) catch return qs.Error.OutOfMemory;
            @memset(slice, 0);
            return .{
                .raw = @ptrCast(slice.ptr),
                .host_ptr = slice.ptr,
                .len = len,
                .domain = domain,
            };
        }
        fn bufRelease(raw: *anyopaque) void {
            // Length is not passed to bufferRelease; leak-free tests track backing via BackingMap.
            _ = raw;
        }
        const vt: qs.backend.VTable = .{
            .kind = .metal,
            .deviceInitDefault = undefined,
            .deviceRelease = undefined,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = undefined,
            .streamRelease = undefined,
            .residencyAdd = null,
            .residencyRemove = null,
            .residencyCommit = null,
            .bufferAlloc = bufAlloc,
            .bufferWrapHostNoCopy = undefined,
            .bufferRetain = undefined,
            .bufferRelease = bufRelease,
            .copyH2D = undefined,
            .copyD2H = undefined,
            .kernelCompile = undefined,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = undefined,
            .eventCreate = undefined,
            .eventRelease = undefined,
            .eventValue = undefined,
            .eventSignalCpu = undefined,
            .cmdBegin = undefined,
            .cmdWaitEvent = undefined,
            .cmdSignalEvent = undefined,
            .cmdBeginCompute = undefined,
            .cmdBeginComputeConcurrent = null,
            .encSetKernel = undefined,
            .encSetBuffer = undefined,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = undefined,
            .encSetSharedMem = undefined,
            .encBarrier = undefined,
            .encLaunchBlocks = undefined,
            .encLaunchThreads = undefined,
            .encEnd = undefined,
            .cmdAddCompletedHandler = undefined,
            .cmdCommitAsync = undefined,
            .cmdWait = undefined,
            .cmdCommitAndWait = undefined,
            .cmdRelease = undefined,
            .lastError = undefined,
        };
    };

    const dev: qs.Device = .{
        .vt = &FakeOpt0.vt,
        .raw = @ptrCast(&FakeOpt0.dev_raw),
        .info = .{
            .backend = .metal,
            .has_unified_memory = true,
            .matrix_accel = .none,
        },
        .env = try qs.config.snapshot(),
    };
    const queue: qs.Stream = .{ .vt = &FakeOpt0.vt, .raw = @ptrCast(&FakeOpt0.queue_raw) };
    var opt0_led = qs.MemoryLedger.init(std.math.maxInt(u64));
    defer opt0_led.deinit();
    const hc = try qs.HoldContext.createForQueue(queue.raw, null, null, null, &opt0_led);
    defer hc.destroy();

    var pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, dev, queue, hc);
    defer pool.deinit();

    var active_bytes = std.atomic.Value(usize).init(0);
    var memory_limit = std.atomic.Value(usize).init(1024 * 1024 * 1024); // ample headroom (1 GiB)

    const FlushHook = struct {
        fn flush(_: *anyopaque) void {
            _ = FakeOpt0.flush_calls.fetchAdd(1, .monotonic);
        }
    };
    var dummy_ctx: u8 = 0;
    pool.setBackpressure(&active_bytes, &memory_limit, @ptrCast(&dummy_ctx), FlushHook.flush);

    // ── Test 1 (under headroom): in-flight slab held by GPU op 1 never blocks parallel CPU scatter ──
    const SLAB_BYTES: usize = 64 * 1024;
    const pb1 = try pool.acquireForGpu(SLAB_BYTES);
    defer std.heap.c_allocator.free(pb1.buf.ptr.?[0..pb1.buf.len]);
    const h1 = pb1.buf.ownerHold().?;
    // Fill op 1's slab with deterministic pattern 0xA5 and hold it in flight on GPU.
    @memset(pb1.buf.ptr.?[0..SLAB_BYTES], 0xA5);
    h1.acquireOpen();
    h1.promoteOpenToGpu();
    pool.release(pb1); // Returned to bucket while still GPU-held!

    // While op 1 is still in flight (`gpu_holds == 1`), `.idle` acquire MUST NOT reuse pb1 or wait.
    const pb2 = try pool.acquireForGpu(SLAB_BYTES);
    defer std.heap.c_allocator.free(pb2.buf.ptr.?[0..pb2.buf.len]);
    try std.testing.expect(pb2.buf.raw != pb1.buf.raw);
    try std.testing.expectEqual(@as(u64, 0), pool.backpressureWaitCount());
    try std.testing.expect(pb2.buf.ownerHold().?.isIdle());
    try pb2.buf.ownerHold().?.waitForReuse(); // Instant no-op on fresh idle slab.

    // Parallel CPU scatter across 4 disjoint worker threads into pb2 while op 1 stays gated in flight.
    const ScatterArgs = struct { dst: [*]u8, start: usize, end: usize, val: u8 };
    const ScatterWorker = struct {
        fn run(a: ScatterArgs) void {
            @memset(a.dst[a.start..a.end], a.val);
        }
    };
    var threads: [4]std.Thread = undefined;
    const chunk = SLAB_BYTES / 4;
    for (0..4) |ti| {
        threads[ti] = try std.Thread.spawn(.{}, ScatterWorker.run, .{ScatterArgs{
            .dst = pb2.buf.ptr.?,
            .start = ti * chunk,
            .end = (ti + 1) * chunk,
            .val = @intCast(0x10 + ti),
        }});
    }
    for (&threads) |t| t.join();

    // Release op 1's GPU hold and verify ZERO WAR corruption in op 1 AND exact scatter in pb2.
    _ = h1.releaseGpu();
    for (pb1.buf.ptr.?[0..SLAB_BYTES]) |b| try std.testing.expectEqual(@as(u8, 0xA5), b);
    for (0..4) |ti| {
        const expected: u8 = @intCast(0x10 + ti);
        for (pb2.buf.ptr.?[ti * chunk .. (ti + 1) * chunk]) |b| try std.testing.expectEqual(expected, b);
    }
    pool.release(pb2);

    // ── Test 2 (under tight memory limit): >= 16 MiB miss enters backpressure wait & wakes cleanly ──
    pool.clearCache();
    const BIG_BYTES: usize = 16 * 1024 * 1024;
    active_bytes.store(BIG_BYTES, .release);
    memory_limit.store(BIG_BYTES, .release); // active + BIG_BYTES > limit -> over pressure!
    _ = hc.beginHandler() orelse return error.TestUnexpectedResult;
    const refs_before_wait = hc.refCountForTest();

    const Releaser = struct {
        fn run(ctx_hc: *qs.HoldContext, act: *std.atomic.Value(usize), wait_refs: u32) void {
            // Deterministically wait until `MemPool.acquireImpl` has snapshotted `dropEpoch()`
            // and retained `ctx_hc` (`refs == wait_refs + 1`) before calling `waitForDropAfter`.
            while (ctx_hc.refCountForTest() <= wait_refs) {
                std.Thread.yield() catch std.atomic.spinLoopHint();
            }
            act.store(0, .release);
            ctx_hc.endHandler();
        }
    };
    const rel_t = try std.Thread.spawn(.{}, Releaser.run, .{ hc, &active_bytes, refs_before_wait });
    defer rel_t.join();

    const pb_big = try pool.acquireForGpu(BIG_BYTES);
    defer std.heap.c_allocator.free(pb_big.buf.ptr.?[0..pb_big.buf.len]);
    try std.testing.expect(pool.backpressureWaitCount() >= 1);
    pool.release(pb_big);
}

test "config + Hold: QUICKSILVER_STRICT_COW single-owner routing and Hold.cpuRefCount (#813)" {
    defer qs.config.resetForTest();
    defer qs.types.setStrictCowForCustomWrites(null);

    try qs.config.setForTest(.{});
    try std.testing.expectEqual(false, try qs.config.strictCowCustomWrites());
    try std.testing.expectEqual(false, try qs.types.isStrictCowForCustomWrites());

    try qs.config.setForTest((qs.EnvConfig{}).withOverride(.strict_cow, true));
    try std.testing.expectEqual(true, try qs.config.strictCowCustomWrites());
    try std.testing.expectEqual(true, try qs.types.isStrictCowForCustomWrites());

    // Runtime override supersedes snapshotted env default and resets cleanly with `null`.
    qs.types.setStrictCowForCustomWrites(false);
    try std.testing.expectEqual(false, qs.types.resolveStrictCowForCustomWrites(true));
    try std.testing.expectEqual(false, try qs.types.isStrictCowForCustomWrites());
    qs.types.setStrictCowForCustomWrites(null);
    try std.testing.expectEqual(true, try qs.types.isStrictCowForCustomWrites());

    // Tear-free `Hold.cpuRefCount()` subtracts open and GPU holds cleanly.
    const NoopDrop = struct {
        fn drop(_: *qs.Hold) void {}
    };
    var h = qs.Hold.initFallback(NoopDrop.drop);
    try std.testing.expectEqual(@as(u32, 1), h.cpuRefCount());
    h.retain();
    try std.testing.expectEqual(@as(u32, 2), h.cpuRefCount());
    h.acquireOpen();
    try std.testing.expectEqual(@as(u32, 2), h.cpuRefCount());
    h.promoteOpenToGpu();
    try std.testing.expectEqual(@as(u32, 2), h.cpuRefCount());
    _ = h.releaseGpu();
    try std.testing.expectEqual(@as(u32, 2), h.cpuRefCount());
    _ = h.release();
    try std.testing.expectEqual(@as(u32, 1), h.cpuRefCount());
    _ = h.release();
}

test "pool: timeline acquireForGpuTimeline prefers open_holds == 0; without one, small classes allocate and large ones reuse FIFO (#483, #579)" {
    const FakeTimeline = struct {
        var dev_raw: u8 = 0;
        var queue_raw: u8 = 0;
        var alloc_count: std.atomic.Value(usize) = .init(0);

        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            _ = alloc_count.fetchAdd(1, .monotonic);
            const slice = std.heap.c_allocator.alloc(u8, len) catch return qs.Error.OutOfMemory;
            @memset(slice, 0);
            return .{
                .raw = @ptrCast(slice.ptr),
                .host_ptr = slice.ptr,
                .len = len,
                .domain = domain,
            };
        }
        fn bufRelease(_: *anyopaque) void {}
        const vt: qs.backend.VTable = .{
            .kind = .metal,
            .deviceInitDefault = undefined,
            .deviceRelease = undefined,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = undefined,
            .streamRelease = undefined,
            .residencyAdd = null,
            .residencyRemove = null,
            .residencyCommit = null,
            .bufferAlloc = bufAlloc,
            .bufferWrapHostNoCopy = undefined,
            .bufferRetain = undefined,
            .bufferRelease = bufRelease,
            .copyH2D = undefined,
            .copyD2H = undefined,
            .kernelCompile = undefined,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = undefined,
            .eventCreate = undefined,
            .eventRelease = undefined,
            .eventValue = undefined,
            .eventSignalCpu = undefined,
            .cmdBegin = undefined,
            .cmdWaitEvent = undefined,
            .cmdSignalEvent = undefined,
            .cmdBeginCompute = undefined,
            .cmdBeginComputeConcurrent = null,
            .encSetKernel = undefined,
            .encSetBuffer = undefined,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = undefined,
            .encSetSharedMem = undefined,
            .encBarrier = undefined,
            .encLaunchBlocks = undefined,
            .encLaunchThreads = undefined,
            .encEnd = undefined,
            .cmdAddCompletedHandler = undefined,
            .cmdCommitAsync = undefined,
            .cmdWait = undefined,
            .cmdCommitAndWait = undefined,
            .cmdRelease = undefined,
            .lastError = undefined,
        };
    };
    FakeTimeline.alloc_count.store(0, .release);

    const dev: qs.Device = .{
        .vt = &FakeTimeline.vt,
        .raw = @ptrCast(&FakeTimeline.dev_raw),
        .info = .{ .backend = .metal, .has_unified_memory = true, .matrix_accel = .none },
        .env = try qs.config.snapshot(),
    };
    const queue: qs.Stream = .{ .vt = &FakeTimeline.vt, .raw = @ptrCast(&FakeTimeline.queue_raw) };
    var tl_led = qs.MemoryLedger.init(std.math.maxInt(u64));
    defer tl_led.deinit();
    const hc = try qs.HoldContext.createForQueue(queue.raw, null, null, null, &tl_led);
    defer hc.destroy();

    for ([_]usize{ qs.pool.TIMELINE_FRESH_MAX_BYTES, 96 * 1024 }) |SLAB| {
        var pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, dev, queue, hc);
        defer pool.deinit();

        const small = SLAB <= qs.pool.TIMELINE_FRESH_MAX_BYTES;
        const allocs_before = FakeTimeline.alloc_count.load(.acquire);
        const pb1 = try pool.acquireForGpu(SLAB);
        defer std.heap.c_allocator.free(pb1.buf.ptr.?[0..pb1.buf.len]);
        const pb2 = try pool.acquireForGpu(SLAB);
        defer std.heap.c_allocator.free(pb2.buf.ptr.?[0..pb2.buf.len]);
        const raw1 = pb1.buf.raw;
        const raw2 = pb2.buf.raw;
        try std.testing.expectEqual(@as(usize, 2), FakeTimeline.alloc_count.load(.acquire) - allocs_before);

        // Mark pb1 as bound in an open timeline CB (`open_holds == 1, foreign_holds == 0`).
        const h1 = pb1.buf.ownerHold().?;
        var tl_holds: qs.lifecycle.hold.HoldList = .{ .is_timeline = true };
        try tl_holds.appendOpen(h1);
        defer tl_holds.releaseAllOpen();

        // Release pb1 first (oldest in FIFO bucket), then pb2 (`open_holds == 0`).
        pool.release(pb1);
        pool.release(pb2);

        // 1. Timeline acquire MUST prefer pb2 (`open_holds == 0`) over older pb1 (`open_holds == 1`)
        //    to avoid a false concurrent barrier without any avoid_a/avoid_b snapshot.
        const got1 = try pool.acquireForGpuTimeline(SLAB);
        try std.testing.expect(got1.from_pool);
        try std.testing.expectEqual(raw2, got1.buf.raw);

        // 2. Only pb1 is left, and the open command buffer uses it: a small class takes a new slab, a larger one reuses pb1.
        const got2 = try pool.acquireForGpuTimeline(SLAB);
        defer if (small) std.heap.c_allocator.free(got2.buf.ptr.?[0..got2.buf.len]);
        try std.testing.expectEqual(!small, got2.from_pool);
        try std.testing.expectEqual(small, got2.buf.raw != raw1);
        try std.testing.expectEqual(@as(usize, if (small) 3 else 2), FakeTimeline.alloc_count.load(.acquire) - allocs_before);

        pool.release(got1);
        pool.release(got2);
    }
}

test "pool + backend: quickdevice slc_exclusive_bytes wiring and evictToLimitLocked SLC protection (#483 §4.4)" {
    const qd = qs.backend.quickdevice;
    const allocator = std.testing.allocator;

    // 1. Single reader in `backend.zig:resolveDefaultKindUncached` propagates
    //    `DeviceProfile.slc_exclusive_bytes` into `defaultResolvedSlcExclusiveBytes()`.
    {
        var host: qd.HostProbe = .{};
        defer host.deinit(allocator);
        var prof: qd.profile.DeviceProfile = .{
            .slc_exclusive_bytes = 96 * 1024 * 1024,
        };
        prof.provenance.slc_exclusive_bytes = .declared;
        const eps = try allocator.alloc([]const u8, 1);
        eps[0] = try allocator.dupe(u8, "metal");
        const gpus = try allocator.alloc(qd.probe.ProbedGpu, 1);
        gpus[0] = .{
            .id = try allocator.dupe(u8, "apple-m5-test"),
            .profile = prof,
            .endpoints = eps,
        };
        host.gpus = gpus;

        qs.backend.resetDefaultResolutionCacheForTest();
        defer qs.backend.resetDefaultResolutionCacheForTest();

        _ = qs.backend.resolveDefaultCachedWithProbeForTest(&host, null, &.{"metal"}) catch {};
        try std.testing.expectEqual(@as(u64, 96 * 1024 * 1024), qs.backend.defaultResolvedSlcExclusiveBytes());
    }

    // 2. `MemPool` initializes `slc_exclusive_bytes` from `DeviceInfo` (zero quickdevice import
    //    in `src/pool.zig`) and `evictToLimitLocked` evicts `>= slc_exclusive_bytes` slabs BEFORE
    //    older `< slc_exclusive_bytes` hot slabs.
    const FakeSlcEvict = struct {
        var dev_raw: u8 = 0;
        var queue_raw: u8 = 0;
        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            const slice = std.heap.c_allocator.alloc(u8, len) catch return qs.Error.OutOfMemory;
            return .{ .raw = @ptrCast(slice.ptr), .host_ptr = slice.ptr, .len = len, .domain = domain };
        }
        fn bufRelease(_: *anyopaque) void {}
        const vt: qs.backend.VTable = .{
            .kind = .metal,
            .deviceInitDefault = undefined,
            .deviceRelease = undefined,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = undefined,
            .streamRelease = undefined,
            .residencyAdd = null,
            .residencyRemove = null,
            .residencyCommit = null,
            .bufferAlloc = bufAlloc,
            .bufferWrapHostNoCopy = undefined,
            .bufferRetain = undefined,
            .bufferRelease = bufRelease,
            .copyH2D = undefined,
            .copyD2H = undefined,
            .kernelCompile = undefined,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = undefined,
            .eventCreate = undefined,
            .eventRelease = undefined,
            .eventValue = undefined,
            .eventSignalCpu = undefined,
            .cmdBegin = undefined,
            .cmdWaitEvent = undefined,
            .cmdSignalEvent = undefined,
            .cmdBeginCompute = undefined,
            .cmdBeginComputeConcurrent = null,
            .encSetKernel = undefined,
            .encSetBuffer = undefined,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = undefined,
            .encSetSharedMem = undefined,
            .encBarrier = undefined,
            .encLaunchBlocks = undefined,
            .encLaunchThreads = undefined,
            .encEnd = undefined,
            .cmdAddCompletedHandler = undefined,
            .cmdCommitAsync = undefined,
            .cmdWait = undefined,
            .cmdCommitAndWait = undefined,
            .cmdRelease = undefined,
            .lastError = undefined,
        };
    };

    const SLC_BUDGET: usize = 256 * 1024;
    const dev: qs.Device = .{
        .vt = &FakeSlcEvict.vt,
        .raw = @ptrCast(&FakeSlcEvict.dev_raw),
        .info = .{
            .backend = .metal,
            .has_unified_memory = true,
            .matrix_accel = .none,
            .slc_exclusive_bytes = SLC_BUDGET,
        },
        .env = try qs.config.snapshot(),
    };
    const queue: qs.Stream = .{ .vt = &FakeSlcEvict.vt, .raw = @ptrCast(&FakeSlcEvict.queue_raw) };
    var slc_evict_led = qs.MemoryLedger.init(std.math.maxInt(u64));
    defer slc_evict_led.deinit();
    const hc = try qs.HoldContext.createForQueue(queue.raw, null, null, null, &slc_evict_led);
    defer hc.destroy();

    var pool = try qs.MemPool.initWithHoldContext(allocator, dev, queue, hc);
    defer pool.deinit();
    try std.testing.expectEqual(SLC_BUDGET, pool.slcBudget());

    // Pool an OLDER hot slab (64 KiB < 256 KiB SLC budget) and a NEWER large slab (256 KiB >= budget).
    const pb_hot = try pool.acquireForGpu(64 * 1024);
    defer std.heap.c_allocator.free(pb_hot.buf.ptr.?[0..pb_hot.buf.len]);
    const pb_big = try pool.acquireForGpu(SLC_BUDGET);
    defer std.heap.c_allocator.free(pb_big.buf.ptr.?[0..pb_big.buf.len]);
    pool.release(pb_hot); // lru_seq = 1 (older)
    pool.release(pb_big); // lru_seq = 2 (newer)
    try std.testing.expectEqual(@as(usize, 64 * 1024 + SLC_BUDGET), pool.pooledBytes());

    // Trim pool to 64 KiB: MUST evict the newer 256 KiB slab (>= slc_exclusive_bytes) and KEEP
    // the older 64 KiB SLC-fitting slab! (A mutant ignoring `slc_exclusive_bytes` keeps the 64 MiB
    // default threshold and evicts the older 64 KiB slab first.)
    _ = pool.setCacheLimit(64 * 1024);
    try std.testing.expectEqual(@as(usize, 64 * 1024), pool.pooledBytes());

    const re_hot = try pool.acquireForGpu(64 * 1024);
    try std.testing.expect(re_hot.from_pool);
    try std.testing.expectEqual(pb_hot.buf.raw, re_hot.buf.raw);
    pool.release(re_hot);
}

test "residency #554: HoldContext residency budget, MemPool idle unwiring, memory_limit trim, and teardown zero" {
    const FakeRes = struct {
        var dev_raw: u8 = 0;
        var queue_raw: u8 = 0;
        var adds: std.atomic.Value(usize) = .init(0);
        var removes: std.atomic.Value(usize) = .init(0);
        var commits: std.atomic.Value(usize) = .init(0);

        fn resAdd(_: *anyopaque, _: *anyopaque) void {
            _ = adds.fetchAdd(1, .monotonic);
        }
        fn resRemove(_: *anyopaque, _: *anyopaque) void {
            _ = removes.fetchAdd(1, .monotonic);
        }
        fn resCommit(_: *anyopaque) void {
            _ = commits.fetchAdd(1, .monotonic);
        }
        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            const slice = std.heap.c_allocator.alloc(u8, len) catch return qs.Error.OutOfMemory;
            return .{ .raw = @ptrCast(slice.ptr), .host_ptr = slice.ptr, .len = len, .domain = domain };
        }
        fn bufRelease(_: *anyopaque) void {}
        const vt: qs.backend.VTable = .{
            .kind = .metal,
            .deviceInitDefault = undefined,
            .deviceRelease = undefined,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = undefined,
            .streamRelease = undefined,
            .residencyAdd = resAdd,
            .residencyRemove = resRemove,
            .residencyCommit = resCommit,
            .bufferAlloc = bufAlloc,
            .bufferWrapHostNoCopy = undefined,
            .bufferRetain = undefined,
            .bufferRelease = bufRelease,
            .copyH2D = undefined,
            .copyD2H = undefined,
            .kernelCompile = undefined,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = undefined,
            .eventCreate = undefined,
            .eventRelease = undefined,
            .eventValue = undefined,
            .eventSignalCpu = undefined,
            .cmdBegin = undefined,
            .cmdWaitEvent = undefined,
            .cmdSignalEvent = undefined,
            .cmdBeginCompute = undefined,
            .cmdBeginComputeConcurrent = null,
            .encSetKernel = undefined,
            .encSetBuffer = undefined,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = undefined,
            .encSetSharedMem = undefined,
            .encBarrier = undefined,
            .encLaunchBlocks = undefined,
            .encLaunchThreads = undefined,
            .encEnd = undefined,
            .cmdAddCompletedHandler = undefined,
            .cmdCommitAsync = undefined,
            .cmdWait = undefined,
            .cmdCommitAndWait = undefined,
            .cmdRelease = undefined,
            .lastError = undefined,
        };
    };
    FakeRes.adds.store(0, .release);
    FakeRes.removes.store(0, .release);
    FakeRes.commits.store(0, .release);

    const dev: qs.Device = .{
        .vt = &FakeRes.vt,
        .raw = @ptrCast(&FakeRes.dev_raw),
        .info = .{ .backend = .metal, .has_unified_memory = true, .matrix_accel = .none },
        .env = try qs.config.snapshot(),
    };
    const queue: qs.Stream = .{ .vt = &FakeRes.vt, .raw = @ptrCast(&FakeRes.queue_raw) };
    const SLAB: usize = 64 * 1024;
    var res_led = qs.MemoryLedger.init(16 * SLAB);
    defer res_led.deinit();
    const hc = try qs.HoldContext.createForQueue(queue.raw, FakeRes.resAdd, FakeRes.resRemove, FakeRes.resCommit, &res_led);
    defer hc.destroy();

    _ = try res_led.setWiredLimit(2 * SLAB); // 128 KiB wired limit
    hc.syncWiredToLedger();

    var pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, dev, queue, hc);
    var active_bytes = std.atomic.Value(usize).init(0);
    var memory_limit = std.atomic.Value(usize).init(16 * 1024 * 1024);
    pool.setBackpressure(&active_bytes, &memory_limit, null, null);

    // 1. First two 64 KiB slabs fit within 128 KiB residency budget.
    const pb1 = try pool.acquireForGpu(SLAB);
    defer std.heap.c_allocator.free(pb1.buf.ptr.?[0..pb1.buf.len]);
    const pb2 = try pool.acquireForGpu(SLAB);
    defer std.heap.c_allocator.free(pb2.buf.ptr.?[0..pb2.buf.len]);
    try std.testing.expect(pb1.buf.isWired());
    try std.testing.expect(pb2.buf.isWired());
    try std.testing.expectEqual(@as(u64, 2 * SLAB), hc.wiredBytes());

    // 2. While both are checked out (no idle cached slabs to unwire), a 3rd 64 KiB slab allocates
    //    cleanly but stays non-resident so total resident bytes NEVER exceed budget.
    const pb3 = try pool.acquireForGpu(SLAB);
    defer std.heap.c_allocator.free(pb3.buf.ptr.?[0..pb3.buf.len]);
    try std.testing.expect(!pb3.buf.isWired());
    try std.testing.expectEqual(@as(u64, 2 * SLAB), hc.wiredBytes());

    // 3. Return pb1 to the pool (now idle). Acquiring a new exact 64 KiB slab MUST automatically
    //    unwire idle pb1 and admit pb4 within the 128 KiB budget.
    pool.release(pb1);
    const pb4 = try pool.acquireExactIdle(SLAB);
    defer std.heap.c_allocator.free(pb4.buf.ptr.?[0..pb4.buf.len]);
    try std.testing.expect(pb4.buf.isWired());
    try std.testing.expectEqual(@as(u64, 2 * SLAB), hc.wiredBytes());
    try std.testing.expect(FakeRes.removes.load(.acquire) >= 1);

    // 4. Oversized allocation (> wired_limit) MUST NOT thrash/unwire existing resident slabs.
    const removes_before_over = FakeRes.removes.load(.acquire);
    const pb_over = try pool.acquireExactIdle(4 * SLAB);
    defer std.heap.c_allocator.free(pb_over.buf.ptr.?[0..pb_over.buf.len]);
    try std.testing.expect(!pb_over.buf.isWired());
    try std.testing.expectEqual(@as(u64, 2 * SLAB), hc.wiredBytes());
    try std.testing.expectEqual(removes_before_over, FakeRes.removes.load(.acquire));

    // 5. Return pb2 & pb3 to pool, trim idle pool residency down to 0 first, then lower
    //    `res_led.setWiredLimit(0)` + `hc.syncWiredToLedger()` (`#554`, `#1056` resize semantics):
    //    - `trimResidencyToLimit(0)` unwires idle pb2 first (checked-out pb4 stays resident).
    //    - `setWiredLimit(0)` + `syncWiredToLedger()` then unwires live checked-out pb4 down to 0.
    //    - Raising `setWiredLimit(SLAB)` + `syncWiredToLedger()` automatically re-wires live pb4.
    pool.release(pb2);
    pool.release(pb3);
    pool.trimResidencyToLimit(0);
    try std.testing.expectEqual(@as(u64, SLAB), hc.wiredBytes());
    try std.testing.expect(pb4.buf.isWired());
    _ = try res_led.setWiredLimit(0);
    hc.syncWiredToLedger();
    try std.testing.expectEqual(@as(u64, 0), hc.wiredBytes());
    try std.testing.expect(!pb4.buf.isWired());
    _ = try res_led.setWiredLimit(SLAB);
    hc.syncWiredToLedger();
    try std.testing.expectEqual(@as(u64, SLAB), hc.wiredBytes());
    try std.testing.expect(pb4.buf.isWired());

    // 6. `trimForMemoryLimit`: `0` means no limit (no-op); non-zero evicts cached pooled slabs
    //    down to limit without changing cacheLimit().
    const prev_cache_limit = pool.cacheLimit();
    try std.testing.expectEqual(@as(usize, 3 * SLAB), pool.pooledBytes());
    pool.trimForMemoryLimit(0);
    try std.testing.expectEqual(@as(usize, 3 * SLAB), pool.pooledBytes());
    pool.trimForMemoryLimit(SLAB);
    try std.testing.expectEqual(@as(usize, SLAB), pool.pooledBytes());
    try std.testing.expectEqual(prev_cache_limit, pool.cacheLimit());

    // 7. `computeMissEvictTargetLocked` honors `memory_limit` on cache misses even when
    //    `max_pool_bytes` has abundant headroom (`#554` miss-trim enforcement).
    var active_mem: std.atomic.Value(usize) = .init(0);
    var mem_limit: std.atomic.Value(usize) = .init(2 * SLAB);
    pool.setBackpressure(&active_mem, &mem_limit, null, null);
    defer pool.setBackpressure(null, null, null, null);
    try std.testing.expectEqual(@as(usize, SLAB), pool.pooledBytes());
    // Miss on a larger size class (2 * SLAB = 128 KiB): `active (0) + miss (2*SLAB) == mem_limit`
    // so `mem_target == 0`, forcing the cached 64 KiB slab to be evicted on miss even though
    // `max_pool_bytes` is 16 GiB.
    const pb_miss = try pool.acquireForGpu(2 * SLAB);
    defer std.heap.c_allocator.free(pb_miss.buf.ptr.?[0..pb_miss.buf.len]);
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());

    // 8. `trimIdleResidencyToTargetLocked` sole-idle guard: a pooled slab with an active open
    //    hold MUST NOT be unwired by idle residency trimming, while a sole-idle slab IS unwired.
    _ = try res_led.setWiredLimit(4 * SLAB);
    hc.syncWiredToLedger();
    const pb_busy = try pool.acquireExactIdle(SLAB);
    defer std.heap.c_allocator.free(pb_busy.buf.ptr.?[0..pb_busy.buf.len]);
    try std.testing.expect(pb_busy.buf.isWired());
    const busy_hold = pb_busy.buf.ownerHold().?;
    var busy_hl: qs.lifecycle.hold.HoldList = .{ .is_timeline = true };
    errdefer busy_hl.releaseAllOpen();
    try busy_hl.appendOpen(busy_hold);
    pool.release(pb_busy); // back in bucket, but still has open_holds == 1 (not sole-idle)
    const pb_idle_victim = try pool.acquireExactIdle(SLAB);
    defer std.heap.c_allocator.free(pb_idle_victim.buf.ptr.?[0..pb_idle_victim.buf.len]);
    try std.testing.expect(pb_idle_victim.buf.isWired());
    pool.release(pb_idle_victim); // sole-idle in bucket

    pool.trimResidencyToLimit(0);
    // Only the sole-idle slab unwired; busy pooled slab (`SLAB`) and checked-out `pb4` (`SLAB`) remain resident.
    try std.testing.expect(pb_busy.buf.isWired());
    try std.testing.expect(!pb_idle_victim.buf.isWired());
    busy_hl.releaseAllOpen();

    // 9. Release remaining buffers + teardown drains `hc.wiredBytes()` cleanly to 0.
    pool.release(pb_miss);
    pool.release(pb4);
    pool.release(pb_over);
    pool.deinit();
    try std.testing.expectEqual(@as(u64, 0), hc.wiredBytes());
}

test "FnConstants: sorted canonical bytes, validation, and PipelineCache static key parity" {
    var a: qs.FnConstants = .{};
    try a.putBool(202, true);
    try a.putBool(10, false);
    try a.putBool(200, true);
    var b: qs.FnConstants = .{};
    try b.putBool(10, false);
    try b.putBool(200, true);
    try b.putBool(202, true);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(a.slice()), std.mem.sliceAsBytes(b.slice()));
    try std.testing.expectEqual(@as(u16, 10), a.slice()[0].index);
    try std.testing.expectEqual(@as(u16, 202), a.slice()[2].index);

    try std.testing.expectError(qs.Error.PipelineCompileFailed, a.putBool(200, false));
    try std.testing.expectError(qs.Error.PipelineCompileFailed, a.put(.{ .index = 7, .kind = .bool, .value = 2 }));
    var full: qs.FnConstants = .{};
    for (0..qs.FnConstants.capacity) |i| try full.putUint32(@intCast(i), 1);
    try std.testing.expectError(qs.Error.PipelineCompileFailed, full.putUint32(99, 1));

    const src: []const u8 = "kernel source";
    var h = std.hash.Wyhash.init(0x5153_5053_4f53_0001);
    const meta: [3]u8 = .{ @backingInt(qs.BackendKind.metal), @backingInt(qs.KernelLanguage.msl), @intCast(@backingInt(qs.MathMode.precise)) };
    h.update(&meta);
    const src_id: [2]u64 = .{ @intFromPtr(src.ptr), src.len };
    h.update(std.mem.asBytes(&src_id));
    const fn_len: u64 = 2;
    h.update(std.mem.asBytes(&fn_len));
    h.update("fn");
    const today = h.final();

    const PC = qs.PipelineCache;
    try std.testing.expectEqual(today, PC.hashStaticKey(.metal, .msl, src, "fn", .precise));
    try std.testing.expectEqual(today, PC.hashStaticKeyFc(.metal, .msl, src, "fn", .precise, &.none));

    const ka = PC.hashStaticKeyFc(.metal, .msl, src, "fn", .precise, &a);
    try std.testing.expectEqual(ka, PC.hashStaticKeyFc(.metal, .msl, src, "fn", .precise, &b));
    try std.testing.expect(ka != today);
    var c: qs.FnConstants = .{};
    try c.putBool(10, false);
    try c.putBool(200, true);
    try c.putBool(202, false);
    try std.testing.expect(PC.hashStaticKeyFc(.metal, .msl, src, "fn", .precise, &c) != ka);
    var d: qs.FnConstants = .{};
    try d.putBool(10, false);
    try d.putBool(201, true);
    try d.putBool(202, true);
    try std.testing.expect(PC.hashStaticKeyFc(.metal, .msl, src, "fn", .precise, &d) != ka);
}

test "FnConstants: Device and C exporter route validated *const FnConstants through kernelCompileFc" {
    const reg = qs.BackendRegistry;
    const Rec = struct {
        var plain: u32 = 0;
        var with_fc: u32 = 0;
        var seen: qs.FnConstants = .{};
        fn compile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            plain += 1;
            return .{ .raw = @ptrFromInt(0x400), .max_threads_per_block = 1024, .warp_size = 32, .static_tg_memory_bytes = null };
        }
        fn compileFc(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode, fc: *const qs.FnConstants) qs.Error!qs.backend.CompiledKernel {
            with_fc += 1;
            seen = fc.*;
            return .{ .raw = @ptrFromInt(0x410), .max_threads_per_block = 1024, .warp_size = 32, .static_tg_memory_bytes = null };
        }
        fn vtable(comptime fc_slot: bool) qs.backend.VTable {
            var v = qs.backend.cuda.vtable;
            v.kernelCompile = compile;
            v.kernelCompileFc = if (fc_slot) compileFc else null;
            return v;
        }
        const without_fc = vtable(false);
        const with_fc_vt = vtable(true);
    };
    const env_snap = try qs.config.snapshot();
    const dev: qs.Device = .{ .vt = &Rec.without_fc, .raw = @ptrFromInt(0x100), .info = .{}, .env = env_snap };
    const dev_fc: qs.Device = .{ .vt = &Rec.with_fc_vt, .raw = @ptrFromInt(0x100), .info = .{}, .env = env_snap };
    var fc: qs.FnConstants = .{};
    try fc.putBool(10, true);
    try fc.putUint32(201, 64);

    // Without the slot a non-empty set is refused and never compiled unspecialized.
    try std.testing.expectError(qs.Error.UnsupportedOperation, dev.compileKernelFc(.msl, "s", "k", .precise, &fc));
    try std.testing.expectEqual(@as(u32, 0), Rec.plain);
    try std.testing.expect(reg.exportZigVTable(&Rec.without_fc, "0.1.0").kernel_compile_fc == null);
    _ = try dev.compileKernelFc(.msl, "s", "k", .precise, &.none);
    try std.testing.expectEqual(@as(u32, 1), Rec.plain);

    const p = try dev_fc.compileKernelFc(.msl, "s", "k", .precise, &fc);
    try std.testing.expectEqual(@as(usize, 0x410), @intFromPtr(p.raw));
    try std.testing.expectEqual(@as(u32, 1), Rec.plain);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(fc.slice()), std.mem.sliceAsBytes(Rec.seen.slice()));

    // The C exporter validates raw entries through FnConstants.put and hands the HAL a sorted *const FnConstants.
    const c_vt = reg.exportZigVTable(&Rec.with_fc_vt, "0.1.0");
    const compile_fc = c_vt.kernel_compile_fc.?;
    const lang: u8 = @backingInt(qs.KernelLanguage.msl);
    const mm: i32 = @backingInt(qs.MathMode.precise);
    var ck: reg.QsBackendCompiledKernel = .{};
    const unsorted = [_]reg.QsBackendFnConstant{
        .{ .index = 201, .kind = @backingInt(qs.backend.FnConstantKind.uint32), .value = 64 },
        .{ .index = 10, .kind = @backingInt(qs.backend.FnConstantKind.bool), .value = 1 },
    };
    try std.testing.expectEqual(@as(c_int, 0), compile_fc(dev.raw, lang, "s".ptr, 1, "k", mm, &unsorted, 2, &ck));
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(fc.slice()), std.mem.sliceAsBytes(Rec.seen.slice()));
    const calls = Rec.with_fc;
    const bad_kind = [_]reg.QsBackendFnConstant{.{ .index = 1, .kind = 9, .value = 0 }};
    const bad_bool = [_]reg.QsBackendFnConstant{.{ .index = 1, .kind = @backingInt(qs.backend.FnConstantKind.bool), .value = 2 }};
    const repeated = [_]reg.QsBackendFnConstant{ .{ .index = 3, .kind = 1, .value = 0 }, .{ .index = 3, .kind = 1, .value = 1 } };
    try std.testing.expectEqual(@as(c_int, -1), compile_fc(dev.raw, lang, "s".ptr, 1, "k", mm, &bad_kind, 1, &ck));
    try std.testing.expectEqual(@as(c_int, -1), compile_fc(dev.raw, lang, "s".ptr, 1, "k", mm, &bad_bool, 1, &ck));
    try std.testing.expectEqual(@as(c_int, -1), compile_fc(dev.raw, lang, "s".ptr, 1, "k", mm, &repeated, 2, &ck));
    try std.testing.expectEqual(@as(c_int, -1), compile_fc(dev.raw, lang, "s".ptr, 1, "k", mm, &unsorted, 0, &ck));
    try std.testing.expectEqual(@as(c_int, -1), compile_fc(dev.raw, lang, "s".ptr, 1, "k", mm, null, 1, &ck));
    try std.testing.expectEqual(calls, Rec.with_fc);
}

test "plugin_boundary: acceptStruct, acceptStr, acceptLen, selfImage, and acceptCode" {
    const pb = qs.plugin_boundary;
    const Dummy = extern struct { a: u32, b: u32 };
    try pb.acceptStruct(Dummy, @sizeOf(Dummy), 3, 3);
    try std.testing.expectError(qs.Error.PluginAbiMismatch, pb.acceptStruct(Dummy, @sizeOf(Dummy) - 1, 3, 3));
    try std.testing.expectError(qs.Error.PluginAbiMismatch, pb.acceptStruct(Dummy, @sizeOf(Dummy), 2, 3));

    const ok_str = [8]u8{ 'q', 's', 0, 0, 0, 0, 0, 0 };
    try std.testing.expectEqualStrings("qs", try pb.acceptStr(&ok_str));
    const bad_str: [8]u8 = @splat('x');
    try std.testing.expectError(qs.Error.PluginAbiMismatch, pb.acceptStr(&bad_str));

    try pb.acceptLen(256, 256);
    try std.testing.expectError(qs.Error.PluginAbiMismatch, pb.acceptLen(256, 128));

    const S = struct {
        fn selfProbeFn() callconv(.c) void {}
    };
    const self_imgs = pb.selfImage();
    const probed = try pb.imageOf(@intFromPtr(&S.selfProbeFn));
    try std.testing.expect(probed.base == self_imgs.self_base or probed.base == self_imgs.main_base);
    try std.testing.expect(pb.acceptCode(probed, @intFromPtr(&S.selfProbeFn)));
    var stack_var: u64 = 0x1234;
    try std.testing.expect(!pb.acceptCode(probed, @intFromPtr(&stack_var)));
    try std.testing.expect(!pb.acceptCode(probed, 0));
}

test "metal copyH2D/copyD2H uses host_ptr directly without dereferencing raw Metal buffer" {
    if (comptime @import("builtin").os.tag != .macos) return;
    const vt = qs.backend.metal.vtable;
    // Unmapped sentinel handles: if copyH2D/copyD2H called qs_buffer_contents/qs_buffer_length,
    // it would fault immediately on `0xdead0000`.
    const sentinel_stream: *anyopaque = @ptrFromInt(0xdead1000);
    const sentinel_buf: *anyopaque = @ptrFromInt(0xdead2000);
    var backing: [32]u8 = @splat(0);
    const payload = "host-ptr-h2d-d2h";
    try vt.copyH2D(sentinel_stream, sentinel_buf, &backing, backing.len, 4, payload);
    try std.testing.expectEqualStrings(payload, backing[4 .. 4 + payload.len]);

    var readback: [payload.len]u8 = @splat(0);
    try vt.copyD2H(sentinel_stream, &readback, sentinel_buf, &backing, backing.len, 4);
    try std.testing.expectEqualStrings(payload, &readback);

    // Null host_ptr returns BufferAllocFailed; out-of-bounds offset/length returns InvalidShape.
    try std.testing.expectError(qs.Error.BufferAllocFailed, vt.copyH2D(sentinel_stream, sentinel_buf, null, backing.len, 0, payload));
    try std.testing.expectError(qs.Error.InvalidShape, vt.copyH2D(sentinel_stream, sentinel_buf, &backing, 8, 4, payload));
    try std.testing.expectError(qs.Error.BufferAllocFailed, vt.copyD2H(sentinel_stream, &readback, sentinel_buf, null, backing.len, 0));
    try std.testing.expectError(qs.Error.InvalidShape, vt.copyD2H(sentinel_stream, &readback, sentinel_buf, &backing, 8, 4));
}

test "plugin-vtable B1: legacy qs_backend_plugin_init is only presence-checked via lookupSymbol and never called" {
    const src = @embedFile("backend/registry.zig");
    // Ensure the legacy unversioned string literal appears at most once (its constant decl)
    // and is only passed to `plugin_boundary.lookupSymbol(...) != null`.
    const needle = "\"qs_backend_plugin_init\"";
    const first = std.mem.indexOf(u8, src, needle) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(?usize, null), std.mem.indexOfPos(u8, src, first + needle.len, needle));
    try std.testing.expect(std.mem.indexOf(u8, src, "plugin_boundary.lookupSymbol(image, LEGACY_INIT_SYMBOL_V2) != null") != null);
    try std.testing.expectEqual(@as(?usize, null), std.mem.indexOf(u8, src, "LEGACY_INIT_SYMBOL_V2) orelse"));
}

test "ReplayGraph: K3 host-address-range overlap orders distinct handles on non-Metal and refuses dual-handle mutable aliasing on Metal" {
    const FakeVt = struct {
        fn makeVt(comptime kind: qs.backend.BackendKind) qs.backend.VTable {
            return .{
                .kind = kind,
                .deviceInitDefault = undefined,
                .deviceRelease = undefined,
                .deviceArchName = null,
                .captureStart = null,
                .captureStop = null,
                .streamCreate = undefined,
                .streamRelease = undefined,
                .residencyAdd = null,
                .residencyRemove = null,
                .residencyCommit = null,
                .bufferAlloc = undefined,
                .bufferWrapHostNoCopy = undefined,
                .bufferRetain = undefined,
                .bufferRelease = undefined,
                .copyH2D = undefined,
                .copyD2H = undefined,
                .kernelCompile = undefined,
                .kernelCompileFc = null,
                .kernelRegisterPrecompiled = null,
                .kernelRuntimeCompileEntry = null,
                .kernelRelease = undefined,
                .eventCreate = undefined,
                .eventRelease = undefined,
                .eventValue = undefined,
                .eventSignalCpu = undefined,
                .cmdBegin = undefined,
                .cmdWaitEvent = undefined,
                .cmdSignalEvent = undefined,
                .cmdBeginCompute = undefined,
                .cmdBeginComputeConcurrent = null,
                .encSetKernel = undefined,
                .encSetBuffer = undefined,
                .encSetBuffers = null,
                .encReplayBatch = null,
                .encSetBytes = undefined,
                .encSetSharedMem = undefined,
                .encBarrier = undefined,
                .encLaunchBlocks = undefined,
                .encLaunchThreads = undefined,
                .encEnd = undefined,
                .cmdAddCompletedHandler = undefined,
                .cmdCommitAsync = undefined,
                .cmdWait = undefined,
                .cmdCommitAndWait = undefined,
                .cmdRelease = undefined,
                .lastError = undefined,
            };
        }
        const cuda_vt = makeVt(.cuda);
        const metal_vt = makeVt(.metal);
    };

    var cap_sentinel: u64 = 1;
    var h_whole_sentinel: u64 = 2;
    var h_slice_sentinel: u64 = 3;
    var h_disjoint_sentinel: u64 = 4;
    var h_weight_sentinel: u64 = 5;
    const cap_raw: *anyopaque = @ptrCast(&cap_sentinel);
    const h_whole: *anyopaque = @ptrCast(&h_whole_sentinel);
    const h_slice: *anyopaque = @ptrCast(&h_slice_sentinel);
    const h_disjoint: *anyopaque = @ptrCast(&h_disjoint_sentinel);
    const h_weight: *anyopaque = @ptrCast(&h_weight_sentinel);

    // One contiguous host allocation (8192 bytes):
    // - whole KV span: [0, 4096) with distinct GPU handle `h_whole`
    // - inner slice:   [1024, 2048) with distinct GPU handle `h_slice`
    // - adjacent span: [4096, 5120) with distinct GPU handle `h_disjoint` (half-open boundary, non-overlapping)
    var backing: [8192]u8 align(16) = @splat(0);
    var weight_backing: [1024]u8 align(16) = @splat(0);

    const t_whole = try qs.Tensor.initContiguous(h_whole, 0, backing[0..4096].ptr, &.{1024}, .float32);
    const t_slice = try qs.Tensor.initContiguous(h_slice, 0, backing[1024..2048].ptr, &.{256}, .float32);
    const t_disjoint = try qs.Tensor.initContiguous(h_disjoint, 0, backing[4096..5120].ptr, &.{256}, .float32);
    const t_weight = try qs.Tensor.initContiguous(h_weight, 0, weight_backing[0..1024].ptr, &.{256}, .float32);

    const pso: qs.Pipeline = .{
        .vt = &FakeVt.cuda_vt,
        .raw = cap_raw,
        .max_tg_threads = 256,
        .simd_width = 32,
        .static_tg_memory_bytes = null,
        .math_mode = .fast,
        .kernel_id = 0,
    };
    const metal_pso: qs.Pipeline = .{
        .vt = &FakeVt.metal_vt,
        .raw = cap_raw,
        .max_tg_threads = 256,
        .simd_width = 32,
        .static_tg_memory_bytes = null,
        .math_mode = .fast,
        .kernel_id = 0,
    };

    const allocs = [_]qs.ext.replay.ArenaAlloc{
        .{ .old_off = 0, .size = 256 },
        .{ .old_off = 256, .size = 256 },
        .{ .old_off = 512, .size = 256 },
        .{ .old_off = 768, .size = 256 },
    };

    const ticket = qs.op_contract.mintReplayTicket();

    // Direction A (non-Metal): writer on whole cache (`h_whole`, [0, 4096)) -> reader on sub-slice (`h_slice`, [1024, 2048)),
    // plus independent reader on adjacent non-overlapping span (`h_disjoint`, [4096, 5120)) and RO weight.
    {
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = &FakeVt.cuda_vt, .raw = null };
        try enc.attachRecorder(&graph);

        const out0 = try qs.Tensor.initContiguous(cap_raw, 0, null, &.{64}, .float32);
        const out1 = try qs.Tensor.initContiguous(cap_raw, 256, null, &.{64}, .float32);
        const out2 = try qs.Tensor.initContiguous(cap_raw, 512, null, &.{64}, .float32);
        const out3 = try qs.Tensor.initContiguous(cap_raw, 768, null, &.{64}, .float32);

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensor(t_whole, 0);
        try enc.setTensor(out0, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(t_slice, 0);
        try enc.setTensor(out1, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(t_disjoint, 0);
        try enc.setTensor(out2, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(t_weight, 0);
        try enc.setTensor(out3, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        var sched = try graph.scheduleConcurrentGraph(&allocs, cap_raw, 0, true);
        defer sched.deinit(std.testing.allocator);

        try std.testing.expectEqual(@as(u32, 2), sched.n_waves);
        try std.testing.expectEqualSlices(u32, &.{ 0, 0, 0, 1 }, sched.cmd_waves);
        try std.testing.expect(!graph.cmds.items[0].barrier_before);
        try std.testing.expect(!graph.cmds.items[1].barrier_before);
        try std.testing.expect(!graph.cmds.items[2].barrier_before);
        try std.testing.expect(graph.cmds.items[3].barrier_before);
    }

    // Direction B (reverse, non-Metal): write slice -> read whole -> write slice (RAW + WAR + WAW).
    {
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = &FakeVt.cuda_vt, .raw = null };
        try enc.attachRecorder(&graph);

        const out0 = try qs.Tensor.initContiguous(cap_raw, 0, null, &.{64}, .float32);
        const out1 = try qs.Tensor.initContiguous(cap_raw, 256, null, &.{64}, .float32);
        const out2 = try qs.Tensor.initContiguous(cap_raw, 512, null, &.{64}, .float32);

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensor(t_slice, 0);
        try enc.setTensor(out0, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(t_whole, 0);
        try enc.setTensor(out1, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensor(t_slice, 0);
        try enc.setTensor(out2, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        var sched = try graph.scheduleConcurrentGraph(&allocs, cap_raw, 0, true);
        defer sched.deinit(std.testing.allocator);

        try std.testing.expectEqual(@as(u32, 3), sched.n_waves);
        try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, sched.cmd_waves);
        try std.testing.expect(!graph.cmds.items[0].barrier_before);
        try std.testing.expect(graph.cmds.items[1].barrier_before);
        try std.testing.expect(graph.cmds.items[2].barrier_before);
    }

    // Direction C (WAW across distinct overlapping handles, non-Metal): write whole -> write slice -> write whole.
    {
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = &FakeVt.cuda_vt, .raw = null };
        try enc.attachRecorder(&graph);

        const out0 = try qs.Tensor.initContiguous(cap_raw, 0, null, &.{64}, .float32);
        const out1 = try qs.Tensor.initContiguous(cap_raw, 256, null, &.{64}, .float32);
        const out2 = try qs.Tensor.initContiguous(cap_raw, 512, null, &.{64}, .float32);

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensor(t_whole, 0);
        try enc.setTensor(out0, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensor(t_slice, 0);
        try enc.setTensor(out1, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensor(t_whole, 0);
        try enc.setTensor(out2, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        var sched = try graph.scheduleConcurrentGraph(&allocs, cap_raw, 0, true);
        defer sched.deinit(std.testing.allocator);

        try std.testing.expectEqual(@as(u32, 3), sched.n_waves);
        try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, sched.cmd_waves);
        try std.testing.expect(!graph.cmds.items[0].barrier_before);
        try std.testing.expect(graph.cmds.items[1].barrier_before);
        try std.testing.expect(graph.cmds.items[2].barrier_before);
    }

    // Direction D (live patch alias guard + B2/B4 replayWithMode refusal):
    // Capture 3 patch inputs (`in_count = 3`: slot 0 written, slot 1 read, slot 2 unused trailing).
    // Replaying with a short `patch_tensors` slice (`len = 2 < n_in = 3`) MUST still catch live
    // patch aliasing in BOTH `checkLive`/`checkLiveQuiet` and `replayWithMode`:
    // - `.scheduled` refuses any unmodeled alias (same handle or overlapping host range), killing
    //   the `replay.zig` `.scheduled` gate mutant.
    // - On `.metal`, `.every_cmd` STILL refuses two distinct handles over overlapping host ranges
    //   with a write (even with short `patch_tensors`), killing the `.metal` gate mutant + B2.
    {
        // Also directly pin `HostByteRange.overlaps` half-open boundary (`<` vs `<=` mutant).
        const r_a: qs.types.HostByteRange = .{ .lo = 0, .hi = 4096 };
        const r_touch: qs.types.HostByteRange = .{ .lo = 4096, .hi = 5120 };
        const r_ov: qs.types.HostByteRange = .{ .lo = 4095, .hi = 5120 };
        try std.testing.expect(!r_a.overlaps(r_touch));
        try std.testing.expect(!r_touch.overlaps(r_a));
        try std.testing.expect(r_a.overlaps(r_ov));
        try std.testing.expect(r_ov.overlaps(r_a));

        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = &FakeVt.cuda_vt, .raw = null };
        try enc.attachRecorder(&graph);

        const p0_cap = try t_whole.withPatch(0);
        const p1_cap = try t_disjoint.withPatch(1);
        const out0 = try qs.Tensor.initContiguous(cap_raw, 0, null, &.{64}, .float32);
        const out1 = try qs.Tensor.initContiguous(cap_raw, 256, null, &.{64}, .float32);

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensor(p0_cap, 0);
        try enc.setTensor(out0, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso);
        try enc.setTensorReadOnly(p1_cap, 0);
        try enc.setTensor(out1, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        // `in_count = 3` (trailing slot 2 unused) to test short `patch_tensors.len < n_in`.
        const empty_t: qs.Tensor = .{};
        const cap_patches = [_]qs.Tensor{ t_whole, t_disjoint, empty_t };
        var sched = try graph.scheduleConcurrentGraphWithPatches(&allocs, cap_raw, &cap_patches, true);
        defer sched.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(u32, 1), sched.n_waves);

        var sink_cuda = qs.ReplayGraph.init(std.testing.allocator);
        defer sink_cuda.deinit();
        var live_cuda: qs.Encoder = .{ .vt = &FakeVt.cuda_vt, .raw = null };
        try live_cuda.attachRecorder(&sink_cuda);
        // Disjoint live inputs (short slice len=2 < n_in=3) -> allowed and replays cleanly.
        try graph.checkLiveQuiet(&.{ t_whole, t_disjoint }, .scheduled, .cuda);
        try graph.replayWithMode(&live_cuda, &.{ t_whole, t_disjoint }, .scheduled);
        try std.testing.expectEqual(@as(usize, 2), sink_cuda.cmdCount());

        // Live alias via overlapping host spans (short slice len=2 < n_in=3) -> refused in `.scheduled`.
        sink_cuda.clear();
        try std.testing.expectError(
            qs.Error.UnsupportedOperation,
            graph.checkLiveQuiet(&.{ t_whole, t_slice }, .scheduled, .cuda),
        );
        try std.testing.expectError(
            qs.Error.UnsupportedOperation,
            graph.replayWithMode(&live_cuda, &.{ t_whole, t_slice }, .scheduled),
        );
        try std.testing.expectEqual(@as(usize, 0), sink_cuda.cmdCount());
        // Same-handle live alias (same `h_whole` passed to both slots) -> refused in `.scheduled`,
        // allowed in `.every_cmd` fallback.
        try std.testing.expectError(
            qs.Error.UnsupportedOperation,
            graph.replayWithMode(&live_cuda, &.{ t_whole, t_whole }, .scheduled),
        );
        try std.testing.expectEqual(@as(usize, 0), sink_cuda.cmdCount());
        try graph.replayWithMode(&live_cuda, &.{ t_whole, t_whole }, .every_cmd);
        try std.testing.expectEqual(@as(usize, 2), sink_cuda.cmdCount());
    }
    {
        // Metal `.every_cmd` live dual-handle patch alias with short `patch_tensors` (slot 2 omitted)
        // MUST return `Error.UnsupportedOperation` (kills B2 + `:472` Metal gate mutant).
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = &FakeVt.metal_vt, .raw = null };
        try enc.attachRecorder(&graph);

        const p0_cap = try t_whole.withPatch(0);
        const p1_cap = try t_disjoint.withPatch(1);
        const out0 = try qs.Tensor.initContiguous(cap_raw, 0, null, &.{64}, .float32);
        const out1 = try qs.Tensor.initContiguous(cap_raw, 256, null, &.{64}, .float32);

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), metal_pso);
        try enc.setTensor(p0_cap, 0);
        try enc.setTensor(out0, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), metal_pso);
        try enc.setTensorReadOnly(p1_cap, 0);
        try enc.setTensor(out1, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        const empty_t: qs.Tensor = .{};
        const cap_patches = [_]qs.Tensor{ t_whole, t_disjoint, empty_t };
        var sched = try graph.scheduleConcurrentGraphWithPatches(&allocs, cap_raw, &cap_patches, true);
        defer sched.deinit(std.testing.allocator);

        var sink_metal = qs.ReplayGraph.init(std.testing.allocator);
        defer sink_metal.deinit();
        var live_metal: qs.Encoder = .{ .vt = &FakeVt.metal_vt, .raw = null };
        try live_metal.attachRecorder(&sink_metal);
        // Control: disjoint live inputs on Metal replay cleanly.
        try graph.replayWithMode(&live_metal, &.{ t_whole, t_disjoint }, .scheduled);
        try std.testing.expectEqual(@as(usize, 2), sink_metal.cmdCount());
        // Same-handle live alias on Metal: `.scheduled` refuses, `.every_cmd` succeeds (1 handle).
        sink_metal.clear();
        try std.testing.expectError(
            qs.Error.UnsupportedOperation,
            graph.replayWithMode(&live_metal, &.{ t_whole, t_whole }, .scheduled),
        );
        try std.testing.expectEqual(@as(usize, 0), sink_metal.cmdCount());
        try graph.replayWithMode(&live_metal, &.{ t_whole, t_whole }, .every_cmd);
        try std.testing.expectEqual(@as(usize, 2), sink_metal.cmdCount());
        // Dual-handle mutable host-range alias on Metal with short slice (`len=2 < n_in=3`):
        // MUST refuse even in `.every_cmd` mode!
        sink_metal.clear();
        try std.testing.expectError(
            qs.Error.UnsupportedOperation,
            graph.replayWithMode(&live_metal, &.{ t_whole, t_slice }, .every_cmd),
        );
        try std.testing.expectEqual(@as(usize, 0), sink_metal.cmdCount());
    }
    {
        // B5 (written patch slot vs read-only external `.buffer` binding): capture 1 written patch
        // input (`t_disjoint`) alongside 1 static read-only external binding (`t_slice`). Because
        // all external bindings are retained in `sched_ext_ranged`/`sched_ext_by_buf`, replaying
        // with a live patch that overlaps `t_slice` MUST return `UnsupportedOperation` in
        // `.scheduled` (same or distinct handle) AND on Metal in `.every_cmd` when the live handle
        // differs (`h_whole != h_slice`).
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = &FakeVt.metal_vt, .raw = null };
        try enc.attachRecorder(&graph);

        const p0_cap = try t_disjoint.withPatch(0);
        const out0 = try qs.Tensor.initContiguous(cap_raw, 0, null, &.{64}, .float32);
        const out1 = try qs.Tensor.initContiguous(cap_raw, 256, null, &.{64}, .float32);

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), metal_pso);
        try enc.setTensor(p0_cap, 0);
        try enc.setTensor(out0, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), metal_pso);
        try enc.setTensorReadOnly(t_slice, 0);
        try enc.setTensor(out1, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        const cap_patches = [_]qs.Tensor{t_disjoint};
        var sched = try graph.scheduleConcurrentGraphWithPatches(&allocs, cap_raw, &cap_patches, true);
        defer sched.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(u32, 1), sched.n_waves);

        var sink_metal = qs.ReplayGraph.init(std.testing.allocator);
        defer sink_metal.deinit();
        var live_metal: qs.Encoder = .{ .vt = &FakeVt.metal_vt, .raw = null };
        try live_metal.attachRecorder(&sink_metal);

        // Control: disjoint live patch replays cleanly.
        try graph.checkLiveQuiet(&.{t_disjoint}, .scheduled, .metal);
        try graph.replayWithMode(&live_metal, &.{t_disjoint}, .scheduled);
        try std.testing.expectEqual(@as(usize, 2), sink_metal.cmdCount());

        // Same-handle overlap against RO external (`t_slice`): `.scheduled` refuses, `.every_cmd` succeeds.
        sink_metal.clear();
        try std.testing.expectError(
            qs.Error.UnsupportedOperation,
            graph.checkLiveQuiet(&.{t_slice}, .scheduled, .metal),
        );
        try std.testing.expectError(
            qs.Error.UnsupportedOperation,
            graph.replayWithMode(&live_metal, &.{t_slice}, .scheduled),
        );
        try std.testing.expectEqual(@as(usize, 0), sink_metal.cmdCount());
        try graph.replayWithMode(&live_metal, &.{t_slice}, .every_cmd);
        try std.testing.expectEqual(@as(usize, 2), sink_metal.cmdCount());

        // Distinct-handle overlapping span (`t_whole`, `h_whole != h_slice`) against RO external (`t_slice`):
        // MUST refuse in BOTH `.scheduled` AND `.every_cmd` on Metal!
        sink_metal.clear();
        try std.testing.expectError(
            qs.Error.UnsupportedOperation,
            graph.checkLiveQuiet(&.{t_whole}, .scheduled, .metal),
        );
        try std.testing.expectError(
            qs.Error.UnsupportedOperation,
            graph.replayWithMode(&live_metal, &.{t_whole}, .scheduled),
        );
        try std.testing.expectEqual(@as(usize, 0), sink_metal.cmdCount());
        try std.testing.expectError(
            qs.Error.UnsupportedOperation,
            graph.replayWithMode(&live_metal, &.{t_whole}, .every_cmd),
        );
        try std.testing.expectEqual(@as(usize, 0), sink_metal.cmdCount());
    }

    // Direction E (Option X Metal refusal): on `.metal`, two distinct `mtl_buf` handles over
    // overlapping host ranges with a write MUST fail closed (`Error.UnsupportedOperation`) in BOTH
    // concurrent AND serial modes, populating `last_alias_conflict` naming both bindings; read-only
    // overlapping handles remain allowed (wave 0, zero barriers).
    {
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = &FakeVt.metal_vt, .raw = null };
        try enc.attachRecorder(&graph);

        const out0 = try qs.Tensor.initContiguous(cap_raw, 0, null, &.{64}, .float32);
        const out1 = try qs.Tensor.initContiguous(cap_raw, 256, null, &.{64}, .float32);

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), metal_pso);
        try enc.setTensor(t_whole, 0);
        try enc.setTensor(out0, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), metal_pso);
        try enc.setTensorReadOnly(t_slice, 0);
        try enc.setTensor(out1, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        try std.testing.expectError(qs.Error.UnsupportedOperation, graph.scheduleConcurrentGraph(&allocs, cap_raw, 0, true));
        const c1 = graph.last_alias_conflict orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(@as(u32, 0), c1.a.cmd_index);
        try std.testing.expectEqual(@as(u8, 0), c1.a.slot);
        try std.testing.expectEqual(@as(?*anyopaque, h_whole), c1.a.mtl_buf);
        try std.testing.expect(c1.a.is_write);
        try std.testing.expectEqual(@as(u32, 1), c1.b.cmd_index);
        try std.testing.expectEqual(@as(u8, 0), c1.b.slot);
        try std.testing.expectEqual(@as(?*anyopaque, h_slice), c1.b.mtl_buf);
        try std.testing.expect(!c1.b.is_write);

        // Even serial scheduling (`enable_concurrent = false`) must refuse on `.metal` (probe B).
        try std.testing.expectError(qs.Error.UnsupportedOperation, graph.scheduleConcurrentGraph(&allocs, cap_raw, 0, false));
        try std.testing.expect(graph.last_alias_conflict != null);
    }
    {
        // Pure read-only overlapping handles on `.metal` stay allowed and barrier-free.
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = &FakeVt.metal_vt, .raw = null };
        try enc.attachRecorder(&graph);

        const out0 = try qs.Tensor.initContiguous(cap_raw, 0, null, &.{64}, .float32);
        const out1 = try qs.Tensor.initContiguous(cap_raw, 256, null, &.{64}, .float32);

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), metal_pso);
        try enc.setTensorReadOnly(t_whole, 0);
        try enc.setTensor(out0, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), metal_pso);
        try enc.setTensorReadOnly(t_slice, 0);
        try enc.setTensor(out1, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        var sched = try graph.scheduleConcurrentGraph(&allocs, cap_raw, 0, true);
        defer sched.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(u32, 1), sched.n_waves);
        try std.testing.expect(graph.last_alias_conflict == null);
    }
}

test "buffer: #1022 WrapCache enclosing-span reuse and reverse-order convergence" {
    const FakeWrap = struct {
        var next_id: usize = 0x10000;
        var wrap_calls: usize = 0;
        var release_calls: usize = 0;

        fn reset() void {
            next_id = 0x10000;
            wrap_calls = 0;
            release_calls = 0;
        }
        fn wrapNoCopy(_: *anyopaque, _: *anyopaque, _: usize) qs.Error!*anyopaque {
            wrap_calls += 1;
            const id = next_id;
            next_id += 0x100;
            return @ptrFromInt(id);
        }
        fn releaseBuf(_: *anyopaque) void {
            release_calls += 1;
        }
        const vt: qs.backend.VTable = .{
            .kind = .metal,
            .deviceInitDefault = undefined,
            .deviceRelease = undefined,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = undefined,
            .streamRelease = undefined,
            .residencyAdd = null,
            .residencyRemove = null,
            .residencyCommit = null,
            .bufferAlloc = undefined,
            .bufferWrapHostNoCopy = wrapNoCopy,
            .bufferRetain = undefined,
            .bufferRelease = releaseBuf,
            .copyH2D = undefined,
            .copyD2H = undefined,
            .kernelCompile = undefined,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = undefined,
            .eventCreate = undefined,
            .eventRelease = undefined,
            .eventValue = undefined,
            .eventSignalCpu = undefined,
            .cmdBegin = undefined,
            .cmdWaitEvent = undefined,
            .cmdSignalEvent = undefined,
            .cmdBeginCompute = undefined,
            .cmdBeginComputeConcurrent = null,
            .encSetKernel = undefined,
            .encSetBuffer = undefined,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = undefined,
            .encSetSharedMem = undefined,
            .encBarrier = undefined,
            .encLaunchBlocks = undefined,
            .encLaunchThreads = undefined,
            .encEnd = undefined,
            .cmdAddCompletedHandler = undefined,
            .cmdCommitAsync = undefined,
            .cmdWait = undefined,
            .cmdCommitAndWait = undefined,
            .cmdRelease = undefined,
            .lastError = undefined,
        };
    };

    FakeWrap.reset();
    var wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, &FakeWrap.vt, qs.lifecycle.hold.fallbackContext());
    defer wraps.deinit();
    var prof_1022: qs.quickdevice.DeviceProfile = .{};
    defer prof_1022.deinit(std.testing.allocator);
    try prof_1022.setField(std.testing.allocator, .page_size, 16384, .host);
    try prof_1022.setField(std.testing.allocator, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof_1022.setField(std.testing.allocator, .recommended_working_set_bytes, 128 * 1024 * 1024, .host);
    const facts_1022 = try qs.device_facts.initForTest(&prof_1022);
    defer qs.device_facts.deinitForTest(facts_1022);
    var dev_sentinel: u64 = 1;
    const dev: qs.Device = .{
        .vt = &FakeWrap.vt,
        .raw = @ptrCast(&dev_sentinel),
        .info = .{ .backend = .metal },
        .env = try qs.config.snapshot(),
        .facts = facts_1022,
    };

    const PG: usize = qs.types.APPLE_PAGE_SIZE;
    const TOTAL: usize = 4 * PG;
    const SLICE_OFF: usize = PG;
    const SLICE_LEN: usize = PG;
    const buf_a = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(16384), TOTAL);
    defer std.testing.allocator.free(buf_a);
    const buf_b = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(16384), TOTAL);
    defer std.testing.allocator.free(buf_b);
    const buf_c = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(16384), TOTAL);
    defer std.testing.allocator.free(buf_c);

    // 1. Whole wrapped first -> inner slice AND tail slice hitting exact `page_end` (`>=` vs `>`
    //    mutant) reuse exact same handle with `byte_offset`.
    const v_whole = try wraps.wrapExternal(dev, buf_a.ptr, TOTAL);
    const v_slice = try wraps.wrapExternal(dev, buf_a.ptr + SLICE_OFF, SLICE_LEN);
    const v_tail = try wraps.wrapExternal(dev, buf_a.ptr + 3 * PG, PG);
    try std.testing.expectEqual(@as(usize, 1), FakeWrap.wrap_calls);
    try std.testing.expectEqual(v_whole.mtl_buf, v_slice.mtl_buf);
    try std.testing.expectEqual(SLICE_OFF, v_slice.byte_offset);
    try std.testing.expectEqual(v_whole.mtl_buf, v_tail.mtl_buf);
    try std.testing.expectEqual(3 * PG, v_tail.byte_offset);
    try std.testing.expectEqual(@as(usize, 1), wraps.count());

    const hit_slice = wraps.lookupExternal(buf_a.ptr + SLICE_OFF + 128, 1024) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(v_whole.mtl_buf, hit_slice.mtl_buf);
    try std.testing.expectEqual(SLICE_OFF + 128, hit_slice.byte_offset);
    const hit_tail = wraps.lookupExternal(buf_a.ptr + 3 * PG, PG) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(v_whole.mtl_buf, hit_tail.mtl_buf);
    try std.testing.expectEqual(3 * PG, hit_tail.byte_offset);

    // 2. Reverse order: slice wrapped BEFORE whole -> whole retires old slice from active lookup
    //    WITHOUT releasing it (so existing non-owning Tensors/views never UAF even with zero
    //    in-flight CB holds!), and subsequent wraps/lookups converge onto `whole.mtl_buf`.
    const v_slice_old = try wraps.wrapExternal(dev, buf_b.ptr + SLICE_OFF, SLICE_LEN);
    try std.testing.expectEqual(@as(usize, 2), FakeWrap.wrap_calls);
    try std.testing.expectEqual(@as(usize, 2), wraps.count());

    const v_whole_b = try wraps.wrapExternal(dev, buf_b.ptr, TOTAL);
    try std.testing.expectEqual(@as(usize, 3), FakeWrap.wrap_calls);
    try std.testing.expect(v_whole_b.mtl_buf != v_slice_old.mtl_buf);
    // Active map count stays 2 (`buf_a` whole + `buf_b` whole), and ZERO buffers were released!
    try std.testing.expectEqual(@as(usize, 2), wraps.count());
    try std.testing.expectEqual(@as(usize, 0), FakeWrap.release_calls);

    const v_slice_new = try wraps.wrapExternal(dev, buf_b.ptr + SLICE_OFF, SLICE_LEN);
    try std.testing.expectEqual(@as(usize, 3), FakeWrap.wrap_calls);
    try std.testing.expectEqual(v_whole_b.mtl_buf, v_slice_new.mtl_buf);
    try std.testing.expectEqual(SLICE_OFF, v_slice_new.byte_offset);

    // 3. Partial overlap (B1 regression test — matches `SafetensorsFile.makeResident` chunk +
    //    straddle tensor): NEITHER chunk0 nor straddle is released, and both remain directly
    //    lookup-able in `WrapCache`!
    const chunk0 = try wraps.wrapExternal(dev, buf_c.ptr, 2 * PG); // pages [0, 2)
    const straddle = try wraps.wrapExternal(dev, buf_c.ptr + PG + 100, PG); // pages [1, 3)
    try std.testing.expectEqual(@as(usize, 0), FakeWrap.release_calls);
    const hit_chunk0 = wraps.lookupExternal(buf_c.ptr, 2 * PG) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(chunk0.mtl_buf, hit_chunk0.mtl_buf);
    const hit_straddle = wraps.lookupExternal(buf_c.ptr + PG + 100, PG) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(straddle.mtl_buf, hit_straddle.mtl_buf);
    // Sub-slice inside chunk0 (page 0) still reuses chunk0!
    const hit_p0 = wraps.lookupExternal(buf_c.ptr + 64, 512) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(chunk0.mtl_buf, hit_p0.mtl_buf);
    try std.testing.expectEqual(@as(usize, 64), hit_p0.byte_offset);

    // 4. `invalidateRange` on `buf_b` releases BOTH `v_whole_b` AND the retired `v_slice_old`,
    //    leaving `buf_a` and `buf_c` intact.
    wraps.invalidateRange(buf_b.ptr, TOTAL);
    try std.testing.expectEqual(@as(usize, 2), FakeWrap.release_calls);
    try std.testing.expect(wraps.lookupExternal(buf_b.ptr + SLICE_OFF, SLICE_LEN) == null);
    try std.testing.expect(wraps.lookupExternal(buf_a.ptr, SLICE_LEN) != null);
    try std.testing.expect(wraps.lookupExternal(buf_c.ptr, 2 * PG) != null);
}

test "#858 PR 3: DeviceInfo.skuTier unifies mlx_nax_gemm, mlx_nax_qmm, mlx_nax_sdpa, and mlx SDPA 2-pass" {
    const Case = struct {
        name: []const u8,
        want_sku: qs.capability.SkuTier,
        want_gemm: qs.mlx_nax_gemm.DeviceClass,
        want_qmm: qs.mlx_nax_qmm.DeviceClass,
        want_sdpa_tgs: u32,
        want_2pass_1024: bool,
        want_2pass_blocks_16k: u32,
    };
    const cases = [_]Case{
        .{ .name = "Apple M5 Ultra", .want_sku = .ultra, .want_gemm = .ultra, .want_qmm = .ultra, .want_sdpa_tgs = 320, .want_2pass_1024 = true, .want_2pass_blocks_16k = 512 },
        .{ .name = "Apple M5 Max", .want_sku = .max, .want_gemm = .max_or_pro, .want_qmm = .max, .want_sdpa_tgs = 320, .want_2pass_1024 = true, .want_2pass_blocks_16k = 256 },
        .{ .name = "Apple M4 Pro", .want_sku = .pro, .want_gemm = .max_or_pro, .want_qmm = .pro, .want_sdpa_tgs = 320, .want_2pass_1024 = false, .want_2pass_blocks_16k = 64 },
        .{ .name = "Apple M4", .want_sku = .base, .want_gemm = .base, .want_qmm = .base, .want_sdpa_tgs = 160, .want_2pass_1024 = false, .want_2pass_blocks_16k = 64 },
    };

    for (cases) |tc| {
        // 1. Observation-backed DeviceInfo (real Metal & plugin path).
        var obs: qs.qd_observe.QdObservation = .{};
        obs.setName(tc.name);
        const info_obs = qs.DeviceInfo.fromMetalObservation(obs);
        try std.testing.expectEqual(tc.want_sku, info_obs.skuTier());
        try std.testing.expectEqual(tc.want_gemm, qs.mlx_nax_gemm.detectDeviceClassFromInfo(info_obs));
        try std.testing.expectEqual(tc.want_qmm, qs.mlx_nax_qmm.detectDeviceClassFromInfo(info_obs));
        try std.testing.expectEqual(tc.want_sdpa_tgs, qs.mlx_sdpa_stock.targetTgsForInfo(info_obs));
        try std.testing.expectEqual(tc.want_2pass_1024, qs.mlx_sdpa_stock.stockShouldUseSdpa2Pass(qs.mlx_sdpa_stock.stockArchChar(info_obs), 8, 8, 1, 1024, -1, false));
        try std.testing.expectEqual(tc.want_2pass_blocks_16k, qs.mlx_sdpa_stock.stockSdpa2PassBlocks(qs.mlx_sdpa_stock.stockArchChar(info_obs), 8, 1, 16384, -1, false));

        // 2. Name-only DeviceInfo fallback (headless mock path) agrees identically.
        var info_nm: qs.DeviceInfo = .{ .backend = .metal };
        @memcpy(info_nm.name_buf[0..tc.name.len], tc.name);
        info_nm.name_len = tc.name.len;
        try std.testing.expectEqual(tc.want_sku, info_nm.skuTier());
        try std.testing.expectEqual(tc.want_gemm, qs.mlx_nax_gemm.detectDeviceClassFromInfo(info_nm));
        try std.testing.expectEqual(tc.want_qmm, qs.mlx_nax_qmm.detectDeviceClassFromInfo(info_nm));
        try std.testing.expectEqual(tc.want_sdpa_tgs, qs.mlx_sdpa_stock.targetTgsForInfo(info_nm));
        try std.testing.expectEqual(tc.want_2pass_1024, qs.mlx_sdpa_stock.stockShouldUseSdpa2Pass(qs.mlx_sdpa_stock.stockArchChar(info_nm), 8, 8, 1, 1024, -1, false));
        try std.testing.expectEqual(tc.want_2pass_blocks_16k, qs.mlx_sdpa_stock.stockSdpa2PassBlocks(qs.mlx_sdpa_stock.stockArchChar(info_nm), 8, 1, 16384, -1, false));
    }
}

test "replay: binding-metadata C-R4 post-schedule output patch slot live alias refusal" {
    const StubVt = struct {
        const metal_vt = qs.backend.stubVTable(.metal);
        const cuda_vt = qs.backend.stubVTable(.cuda);
    };
    const ticket = qs.op_contract.mintTestTicket();
    var host_mem: [4096]u8 align(16) = @splat(0);
    var host_other: [4096]u8 align(16) = @splat(0);
    const cap_raw: *anyopaque = @ptrFromInt(0x7100_0000);
    const h_out: *anyopaque = @ptrFromInt(0x7200_0000);
    const h_other: *anyopaque = @ptrFromInt(0x7300_0000);
    const h_ext: *anyopaque = @ptrFromInt(0x7400_0000);
    const pso_metal: qs.Pipeline = .{
        .vt = &StubVt.metal_vt,
        .raw = @ptrFromInt(0xA100),
        .max_tg_threads = 1024,
        .simd_width = 32,
        .static_tg_memory_bytes = null,
        .math_mode = .fast,
    };
    const pso_cuda: qs.Pipeline = .{
        .vt = &StubVt.cuda_vt,
        .raw = @ptrFromInt(0xA200),
        .max_tg_threads = 1024,
        .simd_width = 32,
        .static_tg_memory_bytes = null,
        .math_mode = .fast,
    };
    const allocs = [_]qs.replay.ArenaAlloc{
        .{ .old_off = 0, .size = 256 },
    };

    // Case 1 (C-R4): scheduled with in_count=1, then arena output becomes post-schedule patch 1.
    // Live patch 0 is an offset view into live patch 1 -> replayWithMode(.scheduled) MUST refuse.
    {
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = &StubVt.cuda_vt, .raw = null };
        try enc.attachRecorder(&graph);

        const p0_cap = try (try qs.Tensor.initContiguous(h_other, 0, &host_other, &.{64}, .float32)).withPatch(0);
        const cap_out = try qs.Tensor.initContiguous(cap_raw, 0, null, &.{64}, .float32);

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_cuda);
        try enc.setTensorReadOnly(p0_cap, 0);
        try enc.setTensor(cap_out, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        const cap_patches = [_]qs.Tensor{p0_cap};
        var sched = try graph.scheduleConcurrentGraphWithPatches(&allocs, cap_raw, &cap_patches, true);
        defer sched.deinit(std.testing.allocator);

        // Convert cap_raw output binding into post-schedule patch slot 1 via core `toPatch`.
        const cap_base: qs.replay.SlotBinding.Base = .{ .raw = cap_raw, .host_ptr = null, .off = 0 };
        for (graph.bindings.items) |*b| {
            if (b.kind == .buffer and b.bind_buf == cap_raw) {
                b.toPatch(1, cap_base);
            }
        }

        const t_out = try qs.Tensor.initContiguous(h_out, 0, &host_mem, &.{128}, .float32);
        const t_view_of_out = try qs.Tensor.initContiguous(h_out, 64, host_mem[64..].ptr, &.{64}, .float32);
        var sink = qs.ReplayGraph.init(std.testing.allocator);
        defer sink.deinit();
        var live_enc: qs.Encoder = .{ .vt = &StubVt.cuda_vt, .raw = null };
        try live_enc.attachRecorder(&sink);
        try std.testing.expectError(
            qs.Error.UnsupportedOperation,
            graph.checkLiveQuiet(&.{ t_view_of_out, t_out }, .scheduled, .cuda),
        );
        try std.testing.expectError(
            qs.Error.UnsupportedOperation,
            graph.replayWithMode(&live_enc, &.{ t_view_of_out, t_out }, .scheduled),
        );
    }

    // Case 2 (DirectSession in_count=0): scheduled with in_count=0 reading static external RO
    // binding; post-schedule output patch slot 0 aliases that external binding -> MUST refuse.
    {
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = &StubVt.metal_vt, .raw = null };
        try enc.attachRecorder(&graph);

        const t_ext = try qs.Tensor.initContiguous(h_ext, 0, &host_mem, &.{64}, .float32);
        const cap_out = try qs.Tensor.initContiguous(cap_raw, 0, null, &.{64}, .float32);

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_metal);
        try enc.setTensorReadOnly(t_ext, 0);
        try enc.setTensor(cap_out, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        var sched = try graph.scheduleConcurrentGraph(&allocs, cap_raw, 0, true);
        defer sched.deinit(std.testing.allocator);

        const cap_base: qs.replay.SlotBinding.Base = .{ .raw = cap_raw, .host_ptr = null, .off = 0 };
        for (graph.bindings.items) |*b| {
            if (b.kind == .buffer and b.bind_buf == cap_raw) {
                b.toPatch(0, cap_base);
            }
        }

        const t_out_dual = try qs.Tensor.initContiguous(h_out, 0, &host_mem, &.{64}, .float32);
        const t_out_safe = try qs.Tensor.initContiguous(h_other, 0, &host_other, &.{64}, .float32);
        var sink = qs.ReplayGraph.init(std.testing.allocator);
        defer sink.deinit();
        var live_enc: qs.Encoder = .{ .vt = &StubVt.metal_vt, .raw = null };
        try live_enc.attachRecorder(&sink);
        // Safe disjoint output -> passes checkLiveQuiet and replays cleanly.
        try graph.checkLiveQuiet(&.{t_out_safe}, .scheduled, .metal);
        try graph.replayWithMode(&live_enc, &.{t_out_safe}, .scheduled);
        try std.testing.expectEqual(@as(usize, 1), sink.cmdCount());
        // Same-handle overlap against RO external binding -> refused in .scheduled.
        try std.testing.expectError(
            qs.Error.UnsupportedOperation,
            graph.replayWithMode(&live_enc, &.{t_ext}, .scheduled),
        );
        // Distinct-handle overlapping host range on Metal -> refused even in .every_cmd.
        try std.testing.expectError(
            qs.Error.UnsupportedOperation,
            graph.replayWithMode(&live_enc, &.{t_out_dual}, .every_cmd),
        );
    }
}

test "replay: binding-metadata P-W1a/P-W1b resolvePatch, Moves exact span parity, and D6 recorder refusal" {
    const StubVt = struct {
        const metal_vt = qs.backend.stubVTable(.metal);
    };
    const ticket = qs.op_contract.mintTestTicket();
    var host_a: [4096]u8 align(16) = @splat(0);
    var host_b: [4096]u8 align(16) = @splat(0);
    var host_c: [4096]u8 align(16) = @splat(0);
    const cap_raw: *anyopaque = @ptrFromInt(0x8100_0000);
    const tmpl_raw: *anyopaque = @ptrFromInt(0x8100_1000);
    const h1: *anyopaque = @ptrFromInt(0x8200_0000);
    const h2: *anyopaque = @ptrFromInt(0x8300_0000);
    const h3: *anyopaque = @ptrFromInt(0x8400_0000);
    const pso_metal: qs.Pipeline = .{
        .vt = &StubVt.metal_vt,
        .raw = @ptrFromInt(0xB100),
        .max_tg_threads = 1024,
        .simd_width = 32,
        .static_tg_memory_bytes = null,
        .math_mode = .fast,
    };
    const allocs = [_]qs.replay.ArenaAlloc{
        .{ .old_off = 0, .size = 256 },
        .{ .old_off = 256, .size = 256 },
    };

    // P-W1a: record patch binding from capture tensor at host A, resolvePatch onto written live
    // tensor at host B through handle H1, add a read binding through handle H2 over B, schedule
    // with in_count=0 -> MUST refuse with UnsupportedOperation (Metal dual-handle over B).
    {
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = &StubVt.metal_vt, .raw = null };
        try enc.attachRecorder(&graph);

        const p0_cap = try (try qs.Tensor.initContiguous(h1, 0, &host_a, &.{64}, .float32)).withPatch(0);
        const cap_out0 = try qs.Tensor.initContiguous(cap_raw, 0, null, &.{64}, .float32);
        const t_read_b_h2 = try qs.Tensor.initContiguous(h2, 0, &host_b, &.{64}, .float32);
        const cap_out1 = try qs.Tensor.initContiguous(cap_raw, 256, null, &.{64}, .float32);

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_metal);
        try enc.setTensor(p0_cap, 0);
        try enc.setTensor(cap_out0, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_metal);
        try enc.setTensorReadOnly(t_read_b_h2, 0);
        try enc.setTensor(cap_out1, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        // Verify patch binding stores zero absolute host range before resolvePatch.
        try std.testing.expectEqual(qs.replay.BindingKind.patch_tensor, graph.bindings.items[0].kind);
        try std.testing.expectEqual(@as(usize, 0), graph.bindings.items[0].host_lo);
        try std.testing.expectEqual(@as(usize, 0), graph.bindings.items[0].host_hi);
        try std.testing.expectEqual(@as(usize, 256), graph.bindings.items[0].span_len);

        const t_live_b_h1 = try qs.Tensor.initContiguous(h1, 64, host_b[64..].ptr, &.{64}, .float32);
        try graph.bindings.items[0].resolvePatch(t_live_b_h1);

        try std.testing.expectError(
            qs.Error.UnsupportedOperation,
            graph.scheduleConcurrentGraph(&allocs, cap_raw, 0, true),
        );
        try std.testing.expect(graph.last_alias_conflict != null);
    }

    // P-W1b: capture patch at host A, resolvePatch to disjoint live host B (H1), plus a written
    // binding through handle H3 over host A -> MUST pass (old capture address A is NOT retained).
    {
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = &StubVt.metal_vt, .raw = null };
        try enc.attachRecorder(&graph);

        const p0_cap = try (try qs.Tensor.initContiguous(h1, 0, &host_a, &.{64}, .float32)).withPatch(0);
        const cap_out0 = try qs.Tensor.initContiguous(cap_raw, 0, null, &.{64}, .float32);
        const t_write_a_h3 = try qs.Tensor.initContiguous(h3, 0, &host_a, &.{64}, .float32);
        const cap_out1 = try qs.Tensor.initContiguous(cap_raw, 256, null, &.{64}, .float32);

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_metal);
        try enc.setTensor(p0_cap, 0);
        try enc.setTensor(cap_out0, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_metal);
        try enc.setTensor(t_write_a_h3, 0);
        try enc.setTensor(cap_out1, 1);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        const t_live_b_h1 = try qs.Tensor.initContiguous(h1, 0, &host_b, &.{64}, .float32);
        try graph.bindings.items[0].resolvePatch(t_live_b_h1);

        var sched = try graph.scheduleConcurrentGraph(&allocs, cap_raw, 0, true);
        defer sched.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(u32, 1), sched.n_waves);
        try std.testing.expect(graph.last_alias_conflict == null);
    }

    // Moves: verify `fromTensor`, `relocate` (including through a null-host template), `toPatch`,
    // and `resolvePatch` produce the EXACT `Tensor.hostByteSpan()` at every destination for
    // contiguous, positive-strided, and negative-strided views!
    {
        // 1. Positive-strided 2D view: shape [4, 8], strides [32, 1], f32 -> span_back=0, span_len=(3*32+8)*4=416.
        var t_strided = try qs.Tensor.initContiguous(h1, 128, host_a[128..].ptr, &.{ 4, 8 }, .float32);
        t_strided.strides[0] = 32;
        t_strided.strides[1] = 1;
        var b = try qs.replay.SlotBinding.fromTensor(0, true, t_strided);
        const want_a = t_strided.hostByteSpan().?;
        try std.testing.expectEqual(want_a.lo, b.host_lo);
        try std.testing.expectEqual(want_a.hi, b.host_hi);
        try std.testing.expectEqual(@as(usize, 0), b.span_back);
        try std.testing.expectEqual(@as(usize, 416), b.span_len);

        // Relocate -> template (host_ptr == null) -> host_b at offset 256.
        b.relocate(
            .{ .raw = h1, .host_ptr = host_a[64..].ptr, .off = 64 },
            .{ .raw = tmpl_raw, .host_ptr = null, .off = 0 },
        );
        try std.testing.expectEqual(@as(?*anyopaque, tmpl_raw), b.bind_buf);
        try std.testing.expectEqual(@as(usize, 64), b.offset_or_len);
        try std.testing.expectEqual(@as(usize, 0), b.host_lo);
        try std.testing.expectEqual(@as(usize, 0), b.host_hi);

        b.relocate(
            .{ .raw = tmpl_raw, .host_ptr = null, .off = 0 },
            .{ .raw = h2, .host_ptr = host_b[256..].ptr, .off = 256 },
        );
        var want_b_t = try qs.Tensor.initContiguous(h2, 320, host_b[320..].ptr, &.{ 4, 8 }, .float32);
        want_b_t.strides[0] = 32;
        want_b_t.strides[1] = 1;
        const want_b = want_b_t.hostByteSpan().?;
        try std.testing.expectEqual(@as(?*anyopaque, h2), b.bind_buf);
        try std.testing.expectEqual(@as(usize, 320), b.offset_or_len);
        try std.testing.expectEqual(want_b.lo, b.host_lo);
        try std.testing.expectEqual(want_b.hi, b.host_hi);

        // 2. Negative-stride view: toPatch -> resolvePatch onto host_c.
        var t_neg = try qs.Tensor.initContiguous(h2, 512, host_b[512..].ptr, &.{4}, .float32);
        t_neg.strides[0] = -4; // elements at 0, -4, -8, -12 -> neg_bytes=48, pos_bytes=4, span_len=52.
        var bn = try qs.replay.SlotBinding.fromTensor(1, false, t_neg);
        try std.testing.expectEqual(@as(usize, 48), bn.span_back);
        try std.testing.expectEqual(@as(usize, 52), bn.span_len);
        bn.toPatch(2, .{ .raw = h2, .host_ptr = host_b[448..].ptr, .off = 448 });
        try std.testing.expectEqual(qs.replay.BindingKind.patch_tensor, bn.kind);
        try std.testing.expectEqual(@as(u16, 2), bn.patch_id);
        try std.testing.expectEqual(@as(usize, 64), bn.offset_or_len);
        try std.testing.expectEqual(@as(usize, 0), bn.host_lo);
        try std.testing.expectEqual(@as(usize, 0), bn.host_hi);

        const live_c = try qs.Tensor.initContiguous(h3, 256, host_c[256..].ptr, &.{128}, .float32);
        try bn.resolvePatch(live_c);
        var want_c_t = try qs.Tensor.initContiguous(h3, 320, host_c[320..].ptr, &.{4}, .float32);
        want_c_t.strides[0] = -4;
        const want_c = want_c_t.hostByteSpan().?;
        try std.testing.expectEqual(@as(?*anyopaque, h3), bn.bind_buf);
        try std.testing.expectEqual(@as(usize, 320), bn.offset_or_len);
        try std.testing.expectEqual(want_c.lo, bn.host_lo);
        try std.testing.expectEqual(want_c.hi, bn.host_hi);
    }

    // D6: setBuffer / setBufferHeld / setBufferFromReplay MUST refuse with UnsupportedOperation
    // whenever a recorder is attached.
    {
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var rec_enc: qs.Encoder = .{ .vt = &StubVt.metal_vt, .raw = null };
        try rec_enc.attachRecorder(&graph);
        var hc: qs.HoldContext = .{};
        const DummyDrop = struct {
            fn drop(_: *qs.Hold) void {}
        };
        var dummy_hold = qs.Hold.init(DummyDrop.drop, &hc);
        try std.testing.expectError(qs.Error.UnsupportedOperation, rec_enc.setBuffer(h1, 0, 0));
        try std.testing.expectError(qs.Error.UnsupportedOperation, rec_enc.setBufferHeld(h1, &dummy_hold, 0, 0));
        try std.testing.expectError(qs.Error.UnsupportedOperation, rec_enc.setBufferFromReplay(h1, 0, 0));
    }

    // Binary-search sorted external table: many disjoint RO weights + nested enclosing slice
    // (exercises `upperBoundExtHostLo` + `prefix_max_hi` backward walk + `findScheduledExtBuf`).
    {
        var big_arena: [4096]u8 align(16) = @splat(0);
        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();
        var enc: qs.Encoder = .{ .vt = &StubVt.metal_vt, .raw = null };
        try enc.attachRecorder(&graph);

        // Bind an enclosing weight slice at [0..2048), a short slice at [128..192) on another
        // handle (sorts after `t_enclosing` with `host_hi < 1024`, so `prefix_max_hi[1] == 2048`
        // is strictly required for the backward walk on query `[1024..1088)` to reach index 0),
        // AND many disjoint 64B weight slices at [2048..3584).
        const h_big: *anyopaque = @ptrFromInt(0x8500_0000);
        const t_enclosing = try qs.Tensor.initContiguous(h_big, 0, &big_arena, &.{512}, .float32);
        const h_short: *anyopaque = @ptrFromInt(0x8580_0000);
        const t_short = try qs.Tensor.initContiguous(h_short, 0, big_arena[128..].ptr, &.{16}, .float32);
        const cap_out = try qs.Tensor.initContiguous(cap_raw, 0, null, &.{16}, .float32);
        try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_metal);
        try enc.setTensorReadOnly(t_enclosing, 0);
        try enc.setTensorReadOnly(t_short, 1);
        try enc.setTensor(cap_out, 2);
        try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        for (0..12) |wi| {
            const off = 2048 + wi * 128;
            const wh: *anyopaque = @ptrFromInt(0x8600_0000 + wi * 0x100);
            const wt = try qs.Tensor.initContiguous(wh, 0, big_arena[off..].ptr, &.{16}, .float32);
            try enc.bindPipeline(qs.op_contract.mintTestTicket(), pso_metal);
            try enc.setTensorReadOnly(wt, 0);
            try enc.setTensor(cap_out, 1);
            try enc.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });
        }

        var sched = try graph.scheduleConcurrentGraph(&allocs, cap_raw, 0, true);
        defer sched.deinit(std.testing.allocator);

        // Post-schedule output overlapping interior of `t_enclosing` [1024..1088) -> MUST refuse.
        const t_hit_enc = try qs.Tensor.initContiguous(h1, 0, big_arena[1024..].ptr, &.{16}, .float32);
        try std.testing.expectError(
            qs.Error.UnsupportedOperation,
            graph.checkLiveQuiet(&.{t_hit_enc}, .scheduled, .metal),
        );
        // Post-schedule output in gap [2048+64..2048+128) (between weight 0 and weight 1) -> MUST pass.
        const t_gap = try qs.Tensor.initContiguous(h1, 0, big_arena[2048 + 64 ..].ptr, &.{16}, .float32);
        try graph.checkLiveQuiet(&.{t_gap}, .scheduled, .metal);
        // Post-schedule output hitting weight 7 at [2048+7*128..+64) -> MUST refuse.
        const t_hit_w7 = try qs.Tensor.initContiguous(h1, 0, big_arena[2048 + 7 * 128 ..].ptr, &.{16}, .float32);
        try std.testing.expectError(
            qs.Error.UnsupportedOperation,
            graph.checkLiveQuiet(&.{t_hit_w7}, .scheduled, .metal),
        );
        // Non-ranged same-handle overlap against `h_big` -> MUST refuse via `findScheduledExtBuf`.
        const t_handle_only = try qs.Tensor.initContiguous(h_big, 0, null, &.{16}, .float32);
        try std.testing.expectError(
            qs.Error.UnsupportedOperation,
            graph.checkLiveQuiet(&.{t_handle_only}, .scheduled, .metal),
        );
    }
}

test "llm_ref.f64ToBf16: single-rounded RNE avoids double-rounding at bf16 midpoints" {
    // 0x3e918000 is the exact midpoint between bf16 0x3e91 (16017) and 0x3e92 (16018).
    // A value slightly below the midpoint (e.g. -0.03 f32 ULP, like L1.4 Step.rope index 1308)
    // would double-round to 16018 via f64 -> f32 -> bf16, whereas single rounding yields 16017.
    const mid: f64 = @as(f64, @as(f32, @bitCast(@as(u32, 0x3e91_8000))));
    const eps_f64: f64 = 1.0e-10;
    try std.testing.expectEqual(@as(u16, 0x3e91), qs.llm_ref.f64ToBf16(mid - eps_f64));
    try std.testing.expectEqual(@as(u16, 0x3e92), qs.llm_ref.f64ToBf16(mid)); // exact tie -> even (0x3e92)
    try std.testing.expectEqual(@as(u16, 0x3e92), qs.llm_ref.f64ToBf16(mid + eps_f64));

    // Exact tie with even lower bit (0x3e908000 -> rounds to even 0x3e90).
    const mid_even: f64 = @as(f64, @as(f32, @bitCast(@as(u32, 0x3e90_8000))));
    try std.testing.expectEqual(@as(u16, 0x3e90), qs.llm_ref.f64ToBf16(mid_even - eps_f64));
    try std.testing.expectEqual(@as(u16, 0x3e90), qs.llm_ref.f64ToBf16(mid_even));
    try std.testing.expectEqual(@as(u16, 0x3e91), qs.llm_ref.f64ToBf16(mid_even + eps_f64));

    // Negative exact ties & near-ties preserve sign and round-to-even.
    try std.testing.expectEqual(@as(u16, 0xbe91), qs.llm_ref.f64ToBf16(-(mid - eps_f64)));
    try std.testing.expectEqual(@as(u16, 0xbe92), qs.llm_ref.f64ToBf16(-mid));
    try std.testing.expectEqual(@as(u16, 0xbe92), qs.llm_ref.f64ToBf16(-(mid + eps_f64)));

    // Special values: +/-0, +/-Inf, overflow to Inf, NaN, smallest subnormal midpoint.
    try std.testing.expectEqual(@as(u16, 0x0000), qs.llm_ref.f64ToBf16(0.0));
    try std.testing.expectEqual(@as(u16, 0x8000), qs.llm_ref.f64ToBf16(-0.0));
    try std.testing.expectEqual(@as(u16, 0x7f80), qs.llm_ref.f64ToBf16(std.math.inf(f64)));
    try std.testing.expectEqual(@as(u16, 0xff80), qs.llm_ref.f64ToBf16(-std.math.inf(f64)));
    try std.testing.expectEqual(@as(u16, 0x7f80), qs.llm_ref.f64ToBf16(1.0e40));
    try std.testing.expectEqual(@as(u16, 0xff80), qs.llm_ref.f64ToBf16(-1.0e40));
    try std.testing.expect((qs.llm_ref.f64ToBf16(std.math.nan(f64)) & 0x7fff) > 0x7f80);
    // Smallest bf16 subnormal is 2^-133; half is 2^-134 (exact tie rounds to even 0x0000).
    const half_sub: f64 = std.math.ldexp(@as(f64, 1.0), -134);
    try std.testing.expectEqual(@as(u16, 0x0000), qs.llm_ref.f64ToBf16(half_sub));
    try std.testing.expectEqual(@as(u16, 0x0001), qs.llm_ref.f64ToBf16(half_sub * 1.0001));
    try std.testing.expectEqual(@as(u16, 0x0000), qs.llm_ref.f64ToBf16(half_sub * 0.9999));
}

test "#409 step 1: K02 (llm.KV/appendKV) and K03 (ext.KvPool) deleted; K04 raw paged kernels removed from public API" {
    try std.testing.expect(!@hasDecl(qs.llm, "KV"));
    try std.testing.expect(!@hasDecl(qs.llm.Step, "appendKV"));
    try std.testing.expect(!@hasDecl(qs.ext, "kv_pool"));
    try std.testing.expect(!@hasDecl(qs.ext, "KvPool"));
    try std.testing.expect(!@hasDecl(qs.ext, "KvPoolConfig"));
    try std.testing.expect(!@hasDecl(qs.ext.llm, "ropePagedKvAppend"));
    try std.testing.expect(!@hasDecl(qs.ext.llm, "pagedGqaAttention"));
}

test "#1155 TensorLoc owner: nested replay buffer+inline patch, bounds/N3, sliceDim0(.none), withPatch(.host), resolvePatchView, C-ABI reconcile" {
    const StubVt = struct {
        const vt = qs.backend.stubVTable(.metal);
    };
    const ticket = qs.op_contract.mintTestTicket();
    const custom_kid = qs.op_contract.kernelId(qs.op_contract.CUSTOM_KERNEL_FAMILY_NAME);

    var backing: [256]u8 align(16) = undefined;
    for (&backing, 0..) |*b, i| b.* = @truncate(i);
    const buf_raw: *anyopaque = @ptrFromInt(0x7100_0000);
    const other_buf: *anyopaque = @ptrFromInt(0x7200_0000);

    // 1. sliceDim0 on .none: start == 0 succeeds, start > 0 returns Error.InvalidShape.
    {
        const none_t = try qs.Tensor.initContiguous(null, 0, null, &.{ 4, 8 }, .float32);
        const s0 = try none_t.sliceDim0(0, 2);
        try std.testing.expectEqual(@as(i32, 2), s0.shape[0]);
        try std.testing.expectError(qs.Error.InvalidShape, none_t.sliceDim0(1, 2));
        try std.testing.expectError(qs.Error.InvalidShape, qs.llm.slice(none_t, 1, 2));
    }

    // 2. withPatch refuses .host with Error.UnsupportedOperation.
    {
        const host_t = (try qs.Tensor.initContiguous(null, 0, null, &.{8}, .float32)).withHost(&backing);
        try std.testing.expect(host_t.isHostOnly());
        try std.testing.expectError(qs.Error.UnsupportedOperation, host_t.withPatch(0));

        // GPU Encoder.setTensor also refuses .host with Error.InvalidShape.
        var g = qs.ReplayGraph.init(std.testing.allocator);
        defer g.deinit();
        var enc: qs.Encoder = .{ .vt = &StubVt.vt, .raw = null };
        try enc.attachRecorder(&g);
        try std.testing.expectError(qs.Error.InvalidShape, enc.setTensor(host_t, 0));
    }

    // 3. Direct setTensor refuses inline view whose nbytes() > inlineBytes().len (closes N3).
    {
        const small_t = try qs.Tensor.initInline(&backing, &.{4}, .float32); // 16 bytes
        var shifted = try small_t.advanceBytes(8); // inlineBytes.len == 8, but shape still [4] -> nbytes == 16
        var g = qs.ReplayGraph.init(std.testing.allocator);
        defer g.deinit();
        var enc: qs.Encoder = .{ .vt = &StubVt.vt, .raw = null };
        try enc.attachRecorder(&g);
        try std.testing.expectError(qs.Error.InvalidShape, enc.setTensorReadOnly(shifted, 0));
        // Narrowing shape to match 8 bytes succeeds.
        shifted.shape[0] = 2;
        try enc.setTensorReadOnly(shifted, 0);
    }

    // 4. advanceForReplay inline bounds + bindPatchSlotOffset (span_len == 0) refusal on inline.
    {
        const pso: qs.Pipeline = .{
            .vt = &StubVt.vt,
            .raw = @ptrFromInt(0xA100),
            .max_tg_threads = 1024,
            .simd_width = 32,
            .static_tg_memory_bytes = null,
            .math_mode = .fast,
        };
        var inner = qs.ReplayGraph.init(std.testing.allocator);
        defer inner.deinit();
        var cb = inner.beginCmd();
        try cb.bindPatchSlotOffset(0, 0, 8); // span_len == 0!
        try cb.finish(pso, .{ 1, 1, 1 }, .{ 1, 1, 1 }, true, false);

        var sink = qs.ReplayGraph.init(std.testing.allocator);
        defer sink.deinit();
        var enc: qs.Encoder = .{ .vt = &StubVt.vt, .raw = null };
        try enc.attachRecorder(&sink);
        const inl = try qs.Tensor.initInline(&backing, &.{8}, .float32); // 32 bytes
        try std.testing.expectError(qs.Error.InvalidShape, inner.replay(&enc, &.{inl}));
    }

    // 5. Nested replay: buffer outer patch AND inline outer patch (combined offset_or_len,
    //    preserved inner span_back/span_len, checkInlineSlotAllowed & bound_inline_mask).
    {
        const pso_plain: qs.Pipeline = .{
            .vt = &StubVt.vt,
            .raw = @ptrFromInt(0xA200),
            .max_tg_threads = 1024,
            .simd_width = 32,
            .static_tg_memory_bytes = null,
            .math_mode = .fast,
        };
        const pso_write_slot0: qs.Pipeline = .{
            .vt = &StubVt.vt,
            .raw = @ptrFromInt(0xA201),
            .max_tg_threads = 1024,
            .simd_width = 32,
            .static_tg_memory_bytes = null,
            .math_mode = .fast,
            .kernel_id = custom_kid,
            .written_slots = 0b01,
        };

        // Record inner graph with negative-stride view on patch slot 0 (non-zero rel_offset=16, span_back=12, span_len=16).
        var inner = qs.ReplayGraph.init(std.testing.allocator);
        defer inner.deinit();
        var rec_in: qs.Encoder = .{ .vt = &StubVt.vt, .raw = null };
        try rec_in.attachRecorder(&inner);
        var neg_t = try (try qs.Tensor.initContiguous(buf_raw, 0, &backing, &.{4}, .float32)).withPatch(0);
        neg_t.strides[0] = -1;
        neg_t = try neg_t.advanceBytes(16); // patch_rel_offset == 16; rel_span = (back=12, fwd=4, len=16)
        try rec_in.bindPipeline(qs.op_contract.mintTestTicket(), pso_plain);
        try rec_in.setTensorReadOnly(neg_t, 0);
        try rec_in.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        try std.testing.expectEqual(@as(usize, 16), inner.bindings.items[0].offset_or_len);
        try std.testing.expectEqual(@as(usize, 12), inner.bindings.items[0].span_back);
        try std.testing.expectEqual(@as(usize, 16), inner.bindings.items[0].span_len);

        // 5a. Outer buffer patch at rel_offset=32 (patch_id=4): combined offset_or_len == 48, span preserved!
        var outer_buf_graph = qs.ReplayGraph.init(std.testing.allocator);
        defer outer_buf_graph.deinit();
        var rec_out_buf: qs.Encoder = .{ .vt = &StubVt.vt, .raw = null };
        try rec_out_buf.attachRecorder(&outer_buf_graph);
        const outer_buf_pt = try (try (try qs.Tensor.initContiguous(buf_raw, 0, &backing, &.{32}, .float32)).withPatch(4)).advanceBytes(32);
        try inner.replay(&rec_out_buf, &.{outer_buf_pt});
        try std.testing.expectEqual(@as(usize, 1), outer_buf_graph.bindings.items.len);
        const ob = outer_buf_graph.bindings.items[0];
        try std.testing.expectEqual(qs.replay.BindingKind.patch_tensor, ob.kind);
        try std.testing.expectEqual(@as(u16, 4), ob.patch_id);
        try std.testing.expectEqual(@as(usize, 48), ob.offset_or_len);
        try std.testing.expectEqual(@as(usize, 12), ob.span_back);
        try std.testing.expectEqual(@as(usize, 16), ob.span_len);

        // 5b. Outer inline patch at rel_offset=8 (patch_id=5): combined offset_or_len == 24, span preserved,
        //     and bound_inline_mask / checkInlineSlotAllowed enforced against written_slots!
        var outer_inl_graph = qs.ReplayGraph.init(std.testing.allocator);
        defer outer_inl_graph.deinit();
        var rec_out_inl: qs.Encoder = .{ .vt = &StubVt.vt, .raw = null };
        try rec_out_inl.attachRecorder(&outer_inl_graph);
        const outer_inl_pt = try (try (try qs.Tensor.initInline(&backing, &.{16}, .float32)).withPatch(5)).advanceBytes(8); // 56 B remaining
        try inner.replay(&rec_out_inl, &.{outer_inl_pt});
        const oi = outer_inl_graph.bindings.items[0];
        try std.testing.expectEqual(qs.replay.BindingKind.patch_tensor, oi.kind);
        try std.testing.expectEqual(@as(u16, 5), oi.patch_id);
        try std.testing.expectEqual(@as(usize, 24), oi.offset_or_len);
        try std.testing.expectEqual(@as(usize, 12), oi.span_back);
        try std.testing.expectEqual(@as(usize, 16), oi.span_len);

        // Writing to slot 0 with an inline outer patch MUST be refused by checkInlineSlotAllowed!
        var inner_w = qs.ReplayGraph.init(std.testing.allocator);
        defer inner_w.deinit();
        var rec_in_w: qs.Encoder = .{ .vt = &StubVt.vt, .raw = null };
        try rec_in_w.attachRecorder(&inner_w);
        const custom_ticket = qs.op_contract.mintReplayTicket();
        try rec_in_w.bindPipeline(custom_ticket, pso_write_slot0);
        try rec_in_w.setTensor(neg_t, 0);
        try rec_in_w.launchThreadgroups(custom_ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });

        var sink_w = qs.ReplayGraph.init(std.testing.allocator);
        defer sink_w.deinit();
        var rec_w: qs.Encoder = .{ .vt = &StubVt.vt, .raw = null };
        try rec_w.attachRecorder(&sink_w);
        try std.testing.expectError(qs.Error.UnsupportedOperation, inner_w.replay(&rec_w, &.{outer_inl_pt}));
    }

    // 6. resolvePatchView: clears patch tag, shifts inline bytes, preserves target geometry.
    {
        const base_inl = try (try qs.Tensor.initInline(&backing, &.{16}, .float32)).withPatch(9);
        const spec = try (try (try qs.Tensor.initContiguous(null, 0, null, &.{4}, .uint32)).withPatch(2)).advanceBytes(12);
        const resolved = try spec.resolvePatchView(base_inl);
        try std.testing.expectEqual(@as(?u16, null), resolved.patchId());
        try std.testing.expectEqual(@as(usize, 0), resolved.patchRelOffset());
        try std.testing.expectEqual(qs.DType.uint32, resolved.dtype);
        try std.testing.expectEqual(@as(i32, 4), resolved.shape[0]);
        try std.testing.expectEqual(@intFromPtr(&backing[12]), @intFromPtr(resolved.inlinePtr().?));
        try std.testing.expectEqual(@as(usize, 64 - 12), resolved.inlineBytes().?.len);
    }

    // 7. patchHostRange: returns null on .none / .patch_only / discrete buffer, propagates overflow.
    {
        const sb: qs.replay.SlotBinding = .{ .slot = 0, .kind = .patch_tensor, .offset_or_len = 16, .span_len = 8 };
        const none_t = try qs.Tensor.initContiguous(null, 0, null, &.{4}, .float32);
        const patch_only_t = try none_t.withPatch(0);
        const disc_t = try qs.Tensor.initContiguous(buf_raw, 0, null, &.{4}, .float32);
        try std.testing.expectEqual(@as(?qs.types.HostByteRange, null), try sb.patchHostRange(none_t));
        try std.testing.expectEqual(@as(?qs.types.HostByteRange, null), try sb.patchHostRange(patch_only_t));
        try std.testing.expectEqual(@as(?qs.types.HostByteRange, null), try sb.patchHostRange(disc_t));
        const sb_ovf: qs.replay.SlotBinding = .{ .slot = 0, .kind = .patch_tensor, .offset_or_len = std.math.maxInt(usize), .span_len = 8 };
        const host_buf_t = try qs.Tensor.initContiguous(buf_raw, 16, backing[16..].ptr, &.{4}, .float32);
        try std.testing.expectError(qs.Error.InvalidShape, sb_ovf.patchHostRange(host_buf_t));
    }

    // 8. C-ABI fromExternalView (.host round-trip) + reconcileExternalOp (geometry, owner, delta mismatch).
    {
        const host_t = try (try qs.Tensor.initContiguous(null, 0, null, &.{4}, .float32)).withHost(&backing).advanceBytes(12);
        const tv = qs.ext.QsTensorView.fromTensor(host_t);
        const rt = try tv.toTensor();
        try std.testing.expect(rt.isHostOnly());
        try std.testing.expectEqual(@as(usize, 12), rt.byteOffset());
        try std.testing.expectEqual(@intFromPtr(&backing[12]), @intFromPtr(rt.hostPtr().?));

        var dummy_hold = qs.Hold.initFallback(struct {
            fn drop(_: *qs.Hold) void {}
        }.drop);
        const prev_buf = try (try qs.Tensor.initContiguous(null, 0, null, &.{ 2, 4 }, .float32)).rebindBuffer(buf_raw, &backing, 16, &dummy_hold);
        const prev_patched = try prev_buf.withPatch(3);
        const next_same = try (try qs.Tensor.initContiguous(null, 0, null, &.{4}, .uint32)).rebindBuffer(buf_raw, &backing, 32, null);
        const rec_ok = try qs.Tensor.reconcileExternalOp(prev_patched, next_same);
        try std.testing.expectEqual(qs.DType.uint32, rec_ok.dtype);
        try std.testing.expectEqual(@as(u8, 1), rec_ok.ndim);
        try std.testing.expectEqual(@as(?*qs.Hold, &dummy_hold), rec_ok.owner);
        try std.testing.expectEqual(@as(?u16, 3), rec_ok.patchId());
        try std.testing.expectEqual(@as(usize, 16), rec_ok.patchRelOffset());

        // Different buffer clears owner on unpatched prev and fails on patched prev.
        const next_other = try (try qs.Tensor.initContiguous(null, 0, null, &.{4}, .float32)).rebindBuffer(other_buf, &backing, 16, null);
        const rec_other = try qs.Tensor.reconcileExternalOp(prev_buf, next_other);
        try std.testing.expectEqual(@as(?*qs.Hold, null), rec_other.owner);
        try std.testing.expectError(qs.Error.InvalidShape, qs.Tensor.reconcileExternalOp(prev_patched, next_other));

        // Mismatched byte_offset vs host_ptr delta MUST fail with InvalidShape.
        const bad_next = try qs.Tensor.initContiguous(buf_raw, 32, backing[16..].ptr, &.{4}, .float32);
        try std.testing.expectError(qs.Error.InvalidShape, qs.Tensor.reconcileExternalOp(prev_buf, bad_next));
        try std.testing.expectError(qs.Error.InvalidShape, qs.Tensor.reconcileExternalOp(prev_patched, bad_next));
    }
}

test "stock_route.routeMatmul matches stock MLX 0.33.0 NAX and non-NAX rules (#579)" {
    const sr = qs.mlx.stock_route;

    // Boundaries that must fall back (M<=1, N<=1, K<=0, batch<=0).
    try std.testing.expect(sr.routeMatmul(.{
        .dtype = .float32,
        .ldb = 0,
        .m = 1,
        .n = 64,
        .k = 128,
        .batch_size_out = 1,
        .transpose_a = false,
        .transpose_b = false,
        .supports_nax = true,
        .arch_size = 's',
    }) == .invalid);
    try std.testing.expect(sr.routeMatmul(.{
        .dtype = .float32,
        .ldb = 0,
        .m = 64,
        .n = 1,
        .k = 128,
        .batch_size_out = 1,
        .transpose_a = false,
        .transpose_b = false,
        .supports_nax = false,
        .arch_size = 'g',
    }) == .invalid);
    try std.testing.expect(sr.routeMatmul(.{
        .dtype = .float32,
        .ldb = 0,
        .m = 64,
        .n = 64,
        .k = 0,
        .batch_size_out = 1,
        .transpose_a = false,
        .transpose_b = false,
        .supports_nax = true,
        .arch_size = 's',
    }) == .invalid);

    // NAX fused across device classes ('s', 'd', 'g') + large-K bk=64 on 's'.
    {
        const ps = sr.routeMatmul(.{
            .dtype = .float32,
            .ldb = 0,
            .m = 128,
            .n = 128,
            .k = 256,
            .batch_size_out = 1,
            .transpose_a = false,
            .transpose_b = false,
            .supports_nax = true,
            .arch_size = 's',
        }).fused_nax;
        try std.testing.expectEqual(@as(i32, 64), ps.bm);
        try std.testing.expectEqual(@as(i32, 128), ps.bn);
        try std.testing.expectEqual(@as(i32, 256), ps.bk);
        try std.testing.expectEqual(@as(i32, 2), ps.swizzle_log);
        try std.testing.expect(ps.align_m and ps.align_n and ps.align_k);
        try std.testing.expectEqualStrings("steel_gemm_fused_nax_nn_float32_float32_bm64_bn128_bk256_wm2_wn4", ps.kernel_name.slice());

        const ps_k64 = sr.routeMatmul(.{
            .dtype = .float32,
            .ldb = 0,
            .m = 64,
            .n = 3072,
            .k = 8192,
            .batch_size_out = 1,
            .transpose_a = false,
            .transpose_b = true,
            .supports_nax = true,
            .arch_size = 's',
        }).fused_nax;
        try std.testing.expectEqual(@as(i32, 64), ps_k64.bk);
        try std.testing.expectEqualStrings("steel_gemm_fused_nax_nt_float32_float32_bm64_bn128_bk64_wm2_wn4", ps_k64.kernel_name.slice());

        const pd_nm = sr.routeMatmul(.{
            .dtype = .float32,
            .ldb = 0,
            .m = 128,
            .n = 256,
            .k = 256,
            .batch_size_out = 1,
            .transpose_a = true,
            .transpose_b = false,
            .supports_nax = true,
            .arch_size = 'd',
        }).fused_nax;
        try std.testing.expectEqual(@as(i32, 128), pd_nm.bm);
        try std.testing.expectEqual(@as(i32, 64), pd_nm.bn);
        try std.testing.expectEqual(@as(i32, 2), pd_nm.swizzle_log);
        try std.testing.expectEqualStrings("steel_gemm_fused_nax_tn_float32_float32_bm128_bn64_bk512_wm4_wn2", pd_nm.kernel_name.slice());

        const pd_mn = sr.routeMatmul(.{
            .dtype = .float32,
            .ldb = 0,
            .m = 256,
            .n = 128,
            .k = 256,
            .batch_size_out = 1,
            .transpose_a = true,
            .transpose_b = true,
            .supports_nax = true,
            .arch_size = 'd',
        }).fused_nax;
        try std.testing.expectEqual(@as(i32, 64), pd_mn.bm);
        try std.testing.expectEqual(@as(i32, 128), pd_mn.bn);
        try std.testing.expectEqual(@as(i32, 0), pd_mn.swizzle_log);
        try std.testing.expectEqualStrings("steel_gemm_fused_nax_tt_float32_float32_bm64_bn128_bk512_wm2_wn4", pd_mn.kernel_name.slice());

        const pg = sr.routeMatmul(.{
            .dtype = .float32,
            .ldb = 0,
            .m = 256,
            .n = 256,
            .k = 256,
            .batch_size_out = 1,
            .transpose_a = false,
            .transpose_b = false,
            .supports_nax = true,
            .arch_size = 'g',
        }).fused_nax;
        try std.testing.expectEqual(@as(i32, 128), pg.bm);
        try std.testing.expectEqual(@as(i32, 128), pg.bn);
        try std.testing.expectEqual(@as(i32, 512), pg.bk);
    }

    // NAX split-K threshold (`K >= 3*max(M,N) || (max(M,N) <= 1024 && K > 2*max(M,N))`, batch==1).
    // Thin NAX is skipped for float32, so small N=32 with large K=520 takes splitk_nax.
    {
        const sk = sr.routeMatmul(.{
            .dtype = .float32,
            .ldb = 0,
            .m = 20,
            .n = 24,
            .k = 520,
            .batch_size_out = 1,
            .transpose_a = false,
            .transpose_b = false,
            .supports_nax = true,
            .arch_size = 's',
        }).splitk_nax;
        try std.testing.expectEqual(@as(i32, 64), sk.bm);
        try std.testing.expectEqual(@as(i32, 64), sk.bn);
        try std.testing.expectEqual(@as(i32, 260), sk.split_k_partition_size);
        try std.testing.expectEqual(@as(i32, 2), sk.split_k_partitions);
        try std.testing.expectEqualStrings("steel_gemm_splitk_nax_nn_float32_float32_bm64_bn64_bk256_wm2_wn2", sk.kernel_name.slice());

        // Batched never takes split-K.
        try std.testing.expect(sr.routeMatmul(.{
            .dtype = .float32,
            .ldb = 0,
            .m = 20,
            .n = 24,
            .k = 520,
            .batch_size_out = 3,
            .transpose_a = false,
            .transpose_b = false,
            .supports_nax = true,
            .arch_size = 's',
        }) == .fused_nax);
    }

    // Non-NAX (`supports_nax = false` or `enable_tf32 = false`): split-K and regular tiles.
    {
        const sk_nn = sr.routeMatmul(.{
            .dtype = .float32,
            .ldb = 0,
            .m = 20,
            .n = 24,
            .k = 520,
            .batch_size_out = 1,
            .transpose_a = false,
            .transpose_b = false,
            .supports_nax = false,
            .arch_size = 'g',
        }).splitk;
        try std.testing.expectEqual(@as(i32, 16), sk_nn.bm);
        try std.testing.expectEqual(@as(i32, 16), sk_nn.bn);
        try std.testing.expectEqual(@as(i32, 32), sk_nn.split_k_partitions);
        try std.testing.expectEqualStrings("steel_gemm_splitk_nn_float32_float32_bm16_bn16_bk16_wm2_wn2_MN_naligned_K_naligned", sk_nn.kernel_name.slice());

        // `enable_tf32 = false` on a NAX device also takes the non-NAX path (`matmul.cpp:1004`).
        try std.testing.expect(sr.routeMatmul(.{
            .dtype = .float32,
            .ldb = 0,
            .m = 20,
            .n = 24,
            .k = 520,
            .batch_size_out = 1,
            .transpose_a = false,
            .transpose_b = false,
            .supports_nax = true,
            .arch_size = 's',
            .enable_tf32 = false,
        }) == .splitk);

        // Regular non-NAX tiles by device class: 'g' NT -> 64x32x32, 'd' small NT -> 32x64x16, 'd' small NN -> 64x32x32, 's' -> 64x64x16.
        const g_nt = sr.routeMatmul(.{
            .dtype = .float32,
            .ldb = 0,
            .m = 20,
            .n = 72,
            .k = 96,
            .batch_size_out = 1,
            .transpose_a = false,
            .transpose_b = true,
            .supports_nax = false,
            .arch_size = 'g',
        }).fused;
        try std.testing.expectEqualStrings("steel_gemm_fused_nt_float32_float32_bm64_bn32_bk32_wm2_wn2", g_nt.kernel_name.slice());

        const d_nt = sr.routeMatmul(.{
            .dtype = .float32,
            .ldb = 0,
            .m = 20,
            .n = 72,
            .k = 96,
            .batch_size_out = 1,
            .transpose_a = false,
            .transpose_b = true,
            .supports_nax = false,
            .arch_size = 'd',
        }).fused;
        try std.testing.expectEqualStrings("steel_gemm_fused_nt_float32_float32_bm32_bn64_bk16_wm1_wn2", d_nt.kernel_name.slice());

        const d_nn = sr.routeMatmul(.{
            .dtype = .float32,
            .ldb = 0,
            .m = 20,
            .n = 72,
            .k = 96,
            .batch_size_out = 1,
            .transpose_a = false,
            .transpose_b = false,
            .supports_nax = false,
            .arch_size = 'd',
        }).fused;
        try std.testing.expectEqualStrings("steel_gemm_fused_nn_float32_float32_bm64_bn32_bk32_wm2_wn2", d_nn.kernel_name.slice());

        const s_nt = sr.routeMatmul(.{
            .dtype = .float32,
            .ldb = 0,
            .m = 20,
            .n = 72,
            .k = 96,
            .batch_size_out = 1,
            .transpose_a = false,
            .transpose_b = true,
            .supports_nax = false,
            .arch_size = 's',
        }).fused;
        try std.testing.expectEqualStrings("steel_gemm_fused_nt_float32_float32_bm64_bn64_bk16_wm2_wn2", s_nt.kernel_name.slice());

        // Few-row override (`M <= 32 && B*K*N >= 1<<18`, `K < max(M, N)` so not split-K).
        const few = sr.routeMatmul(.{
            .dtype = .float32,
            .ldb = 0,
            .m = 16,
            .n = 1024,
            .k = 256,
            .batch_size_out = 1,
            .transpose_a = false,
            .transpose_b = true,
            .supports_nax = false,
            .arch_size = 'g',
        }).fused;
        try std.testing.expectEqualStrings("steel_gemm_fused_nt_float32_float32_bm32_bn32_bk16_wm2_wn2", few.kernel_name.slice());

        // Invariant: every non-NAX route (fused, splitk, and splitk_accum) must come from a Metal 3.2 unit.
        for ([_]u8{ 'g', 'p', 's', 'c', 'd', 0 }) |arch| {
            for ([_]i32{ 2, 16, 64, 256 }) |m_v| {
                for ([_]i32{ 8, 64, 1024 }) |n_v| {
                    for ([_]i32{ 8, 256, 2048 }) |k_v| {
                        switch (sr.routeMatmul(.{
                            .dtype = .float32,
                            .ldb = 0,
                            .m = m_v,
                            .n = n_v,
                            .k = k_v,
                            .batch_size_out = 1,
                            .transpose_a = false,
                            .transpose_b = true,
                            .supports_nax = false,
                            .arch_size = arch,
                        })) {
                            .fused => |p| try std.testing.expectEqual(.metal3_2, qs.metal_units.get(p.unit).metal_std),
                            .splitk => |p| {
                                try std.testing.expectEqual(.metal3_2, qs.metal_units.get(p.unit).metal_std);
                                try std.testing.expectEqual(.metal3_2, qs.metal_units.get(p.accum_unit).metal_std);
                            },
                            .fused_nax, .thin_nax, .splitk_nax => return error.UnexpectedNaxRoute,
                            .invalid => {},
                        }
                    }
                }
            }
        }
    }
}

test "stock_route (#579): bf16 affine quantized_matmul takes stock's kernels at 6 and 8 bits" {
    const sr = qs.mlx.stock_route;
    const base: sr.QmmCall = .{
        .mode = .affine,
        .dtype = .bfloat16,
        .bits = 8,
        .group_size = 64,
        .transpose = true,
        .m = 8192,
        .n = 8192,
        .k = 2048,
        .x_offset = 0,
        .w_offset = 0,
        .supports_nax = true,
        .arch_gen = 17,
        .arch_size = 's',
        .gpu_cores = 40,
    };
    const Case = struct { m: u32, n: u32, k: u32, gs: u32 = 64, off: usize = 0, split_k: u32 = 1, copy_x: bool = false, name: []const u8, dims: [3]u32 = .{ 128, 1, 1 } };
    const staged = "affine_qmm_t_nax_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1";
    const staged128 = "affine_qmm_t_nax_bfloat16_t_gs_128_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1";
    const splitk = "affine_qmm_t_nax_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1";
    for ([_]Case{
        .{ .m = 8192, .n = 8192, .k = 2048, .name = staged },
        .{ .m = 8192, .n = 256, .k = 8192, .name = staged },
        .{ .m = 8192, .n = 512, .k = 2048, .gs = 128, .name = staged128 },
        // 4 x 21 tiles: two partitions fit in 256 threadgroups, four do not.
        .{ .m = 1340, .n = 256, .k = 8192, .split_k = 2, .name = splitk },
        .{ .m = 1340, .n = 256, .k = 8192, .off = 4, .split_k = 2, .copy_x = true, .name = splitk },
        .{ .m = 40, .n = 2048, .k = 2048, .split_k = 4, .name = splitk },
        // Between 17 rows and the row limit of 33.
        .{ .m = 20, .n = 2048, .k = 2048, .split_k = 4, .name = splitk },
        .{ .m = 600, .n = 1000, .k = 2048, .name = "affine_qmm_t_nax_bfloat16_t_gs_64_b_8_hgs_0_alN_0_batch_0_bm_64_bn_64_wm_2_wn_2", .dims = .{ 32, 2, 2 } },
        // qmm_nax does not copy a misaligned x; it takes the unstaged kernel.
        .{ .m = 8192, .n = 8192, .k = 2048, .off = 4, .name = "affine_qmm_t_nax_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_2_wn_2", .dims = .{ 32, 2, 2 } },
    }) |c| {
        var call = base;
        call.m = c.m;
        call.n = c.n;
        call.k = c.k;
        call.group_size = c.gs;
        call.x_offset = c.off;
        const p = sr.routeQmm(call).stock;
        try std.testing.expectEqualStrings(c.name, p.kernel_name.slice());
        try std.testing.expectEqual(c.split_k, p.split_k);
        try std.testing.expectEqual(c.copy_x, p.copy_x);
        try std.testing.expectEqual(c.dims, p.group_dims);
        try std.testing.expectEqual([3]u32{ (c.n + 63) / 64, (c.m + 63) / 64, c.split_k }, p.grid);
    }

    // Up to 32 rows of a wide, unstaged output take 32-row tiles.
    for ([_]struct { n: u32, off: usize, name: []const u8 }{
        .{ .n = 10001, .off = 0, .name = "affine_qmm_t_nax_bfloat16_t_gs_64_b_8_hgs_0_alN_0_batch_0_bm_32_bn_64_wm_2_wn_2" },
        .{ .n = 12352, .off = 2, .name = "affine_qmm_t_nax_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_32_bn_64_wm_2_wn_2" },
    }) |c| {
        var call = base;
        call.m = 16;
        call.n = c.n;
        call.x_offset = c.off;
        const p = sr.routeQmm(call).stock;
        try std.testing.expectEqualStrings(c.name, p.kernel_name.slice());
        try std.testing.expectEqual([3]u32{ (c.n + 63) / 64, 1, 1 }, p.grid);
    }

    // The split follows the cores the GPU reports: a 32-core Max splits this call in two, a 40-core one in four.
    for ([_][2]u32{ .{ 32, 2 }, .{ 40, 4 }, .{ 0, 4 } }) |c| {
        var info: qs.device.DeviceInfo = .{};
        info.gpu_core_count = c[0];
        info.observation.setName("Apple M5 Max");
        var call = base;
        call.m = 20;
        call.n = 3584;
        call.gpu_cores = qs.mlx_nax_qmm.gpuCoreCountFromInfo(info);
        try std.testing.expectEqual(c[1], sr.routeQmm(call).stock.split_k);
    }

    // Few output columns: at most 256 tiles, so qmm_splitk without the tensor units splits K.
    for ([_]struct { m: u32, n: u32, gs: u32, split_k: u32, name: []const u8 }{
        .{ .m = 8192, .n = 32, .gs = 64, .split_k = 2, .name = "affine_qmm_t_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_32_bn_32" },
        .{ .m = 8192, .n = 1, .gs = 128, .split_k = 2, .name = "affine_qmm_t_splitk_bfloat16_t_gs_128_b_8_hgs_0_alN_0_batch_0_bm_32_bn_32" },
        .{ .m = 200, .n = 1000, .gs = 64, .split_k = 2, .name = "affine_qmm_t_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_0_batch_0_bm_32_bn_32" },
        .{ .m = 1340, .n = 32, .gs = 64, .split_k = 8, .name = "affine_qmm_t_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_32_bn_32" },
    }) |c| {
        var call = base;
        call.m = c.m;
        call.n = c.n;
        call.k = 2048;
        call.group_size = c.gs;
        const p = sr.routeQmm(call).stock;
        try std.testing.expectEqualStrings(c.name, p.kernel_name.slice());
        try std.testing.expectEqual(c.split_k, p.split_k);
        try std.testing.expectEqual([3]u32{ (c.n + 31) / 32, (c.m + 31) / 32, c.split_k }, p.grid);
        try std.testing.expectEqual([3]u32{ 32, 2, 2 }, p.group_dims);
    }

    // Vectors: qmv for one row, qmv_wide for more, up to 8 rows a tile.
    for ([_]struct { m: u32, n: u32, k: u32 = 2048, bits: u32 = 8, gs: u32 = 64, off: usize = 0, grid: [3]u32, name: []const u8 }{
        .{ .m = 1, .n = 248320, .bits = 6, .grid = .{ 1, 31040, 1 }, .name = "affine_qmv_fast_bfloat16_t_gs_64_b_6_hgs_0_batch_0_pr_0_r_4" },
        .{ .m = 1, .n = 10001, .gs = 128, .grid = .{ 1, 1251, 1 }, .name = "affine_qmv_fast_bfloat16_t_gs_128_b_8_hgs_0_batch_0_pr_1_r_4" },
        .{ .m = 1, .n = 10001, .k = 2112, .grid = .{ 1, 1251, 1 }, .name = "affine_qmv_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_0_r_4" },
        .{ .m = 5, .n = 8192, .grid = .{ 1, 1024, 1 }, .name = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_5_kl_8_batch_0" },
        .{ .m = 12, .n = 256, .grid = .{ 2, 32, 1 }, .name = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_6_kl_8_batch_0" },
        .{ .m = 32, .n = 256, .bits = 6, .grid = .{ 4, 32, 1 }, .name = "affine_qmv_wide_bfloat16_t_gs_64_b_6_hgs_0_nv_8_kl_8_batch_0" },
        // qmv_quad takes K = 64 and 128 for power-of-two bits only.
        .{ .m = 1, .n = 512, .k = 128, .bits = 6, .grid = .{ 1, 64, 1 }, .name = "affine_qmv_bfloat16_t_gs_64_b_6_hgs_0_batch_0_pr_0_r_4" },
        .{ .m = 4, .n = 512, .k = 128, .bits = 6, .grid = .{ 1, 64, 1 }, .name = "affine_qmv_wide_bfloat16_t_gs_64_b_6_hgs_0_nv_4_kl_8_batch_0" },
        // qmv_nax takes 6 to 16 rows of a large matrix, and needs an x aligned to 16 bytes.
        .{ .m = 6, .n = 1024, .off = 8, .grid = .{ 1, 128, 1 }, .name = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_6_kl_8_batch_0" },
    }) |c| {
        var call = base;
        call.m = c.m;
        call.n = c.n;
        call.k = c.k;
        call.bits = c.bits;
        call.group_size = c.gs;
        call.x_offset = c.off;
        const p = sr.routeQmm(call).stock;
        try std.testing.expectEqualStrings(c.name, p.kernel_name.slice());
        try std.testing.expectEqual(c.grid, p.grid);
        try std.testing.expectEqual([3]u32{ 32, 2, 1 }, p.group_dims);
        try std.testing.expectEqual(c.m > 1, p.takes_m);
    }

    for ([_]struct { m: u32, bits: u32, name: []const u8 }{
        .{ .m = 6, .bits = 8, .name = "affine_qmv_nax_bfloat16_t_gs_64_b_8_hgs_0_wk_8_bn_32" },
        .{ .m = 16, .bits = 6, .name = "affine_qmv_nax_bfloat16_t_gs_64_b_6_hgs_0_wk_8_bn_32" },
    }) |c| {
        var call = base;
        call.m = c.m;
        call.n = 1024;
        call.bits = c.bits;
        const p = sr.routeQmm(call).stock;
        try std.testing.expectEqualStrings(c.name, p.kernel_name.slice());
        try std.testing.expectEqual([3]u32{ 32, 1, 1 }, p.grid);
        try std.testing.expectEqual([3]u32{ 32, 8, 1 }, p.group_dims);
        try std.testing.expect(p.takes_m);
    }

    // Without tensor units, by GPU generation and size.
    const M4: [2]u8 = .{ 16, 'g' };
    const M2: [2]u8 = .{ 14, 'g' };
    const M1_MAX: [2]u8 = .{ 13, 's' };
    const M3_ULTRA: [2]u8 = .{ 15, 'd' };
    for ([_]struct { gpu: [2]u8, m: u32, n: u32, k: u32 = 2048, bits: u32 = 8, grid: [3]u32, split_k: u32 = 1, name: []const u8 }{
        .{ .gpu = M4, .m = 1, .n = 512, .grid = .{ 1, 64, 1 }, .name = "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_0_r_4" },
        .{ .gpu = M4, .m = 3, .n = 8192, .grid = .{ 1, 1024, 1 }, .name = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_3_kl_8_batch_0" },
        .{ .gpu = M2, .m = 2, .n = 512, .grid = .{ 2, 64, 1 }, .name = "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_0_r_4" },
        .{ .gpu = M4, .m = 6, .n = 512, .grid = .{ 32, 1, 1 }, .name = "affine_qmv_mma_bfloat16_t_gs_64_b_8_hgs_0_wk_4_bn_16_tm_1" },
        .{ .gpu = M4, .m = 12, .n = 8192, .bits = 6, .grid = .{ 512, 1, 1 }, .name = "affine_qmv_mma_bfloat16_t_gs_64_b_6_hgs_0_wk_4_bn_16_tm_2" },
        .{ .gpu = M2, .m = 3, .n = 1024, .grid = .{ 32, 1, 1 }, .name = "affine_qmv_mma_bfloat16_t_gs_64_b_8_hgs_0_wk_4_bn_32_tm_1" },
        // Below 2^21 weights before generation 15.
        .{ .gpu = M2, .m = 6, .n = 512, .grid = .{ 6, 64, 1 }, .name = "affine_qmv_fast_bfloat16_t_gs_64_b_8_hgs_0_batch_0_pr_0_r_4" },
        // An M3 Ultra takes qmv_mma for large layers only.
        .{ .gpu = M3_ULTRA, .m = 6, .n = 2048, .grid = .{ 1, 256, 1 }, .name = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_6_kl_8_batch_0" },
        .{ .gpu = M4, .m = 8192, .n = 8192, .grid = .{ 256, 256, 1 }, .name = "affine_qmm_t_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_32_bn_32" },
        .{ .gpu = M4, .m = 340, .n = 256, .grid = .{ 8, 11, 5 }, .split_k = 5, .k = 5120, .name = "affine_qmm_t_splitk_bfloat16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_32_bn_32" },
        // The row limit: 13 on an M4, 7 on an M1 Max for K above 4096.
        .{ .gpu = M4, .m = 12, .n = 256, .grid = .{ 2, 32, 1 }, .name = "affine_qmv_wide_bfloat16_t_gs_64_b_8_hgs_0_nv_6_kl_8_batch_0" },
        .{ .gpu = M1_MAX, .m = 7, .n = 24584, .k = 8256, .grid = .{ 769, 1, 1 }, .name = "affine_qmm_t_bfloat16_t_gs_64_b_8_hgs_0_alN_0_batch_0_bm_32_bn_32" },
    }) |c| {
        var call = base;
        call.supports_nax = false;
        call.arch_gen = c.gpu[0];
        call.arch_size = c.gpu[1];
        call.m = c.m;
        call.n = c.n;
        call.k = c.k;
        call.bits = c.bits;
        const p = sr.routeQmm(call).stock;
        try std.testing.expectEqualStrings(c.name, p.kernel_name.slice());
        try std.testing.expectEqual(c.grid, p.grid);
        try std.testing.expectEqual(c.split_k, p.split_k);
    }

    // A GPU without the tensor units may not compile Metal 4, so none of its kernels come from a Metal 4 unit.
    for ([_]u32{ 1, 4, 12, 16, 40, 8192 }) |m| for ([_]u32{ 1, 32, 1024, 8192 }) |n| for ([_]u32{ 6, 8 }) |bits| for ([_]u32{ 13, 16 }) |gen| {
        var call = base;
        call.supports_nax = false;
        call.arch_gen = gen;
        call.m = m;
        call.n = n;
        call.bits = bits;
        switch (sr.routeQmm(call)) {
            .stock => |pl| try std.testing.expectEqual(.metal3_2, qs.metal_units.get(pl.unit).metal_std),
            .unavailable => {},
        }
    };
    try std.testing.expectEqual(.metal3_2, qs.metal_units.get(sr.SPLITK_ACCUM_UNIT).metal_std);

    // Invalid/unsupported calls fail closed as .unavailable; valid bf16 calls across all group sizes,
    // bit widths, and transpose modes now route through stock_route.zig.
    var calls: [3]sr.QmmCall = @splat(base);
    calls[0].m = 0;
    calls[1].group_size = 16;
    calls[2].bits = 7;
    for (calls) |call| try std.testing.expect(sr.routeQmm(call) == .unavailable);
}

test "stock_route (#1360): bf16 4-bit and 2-bit single-row decode + 1-to-1 MLX decision/mapping split" {
    const sr = qs.mlx.stock_route;
    const base: sr.QmmCall = .{
        .mode = .affine,
        .dtype = .bfloat16,
        .bits = 4,
        .group_size = 64,
        .transpose = true,
        .m = 1,
        .n = 2048,
        .k = 2048,
        .x_offset = 0,
        .w_offset = 0,
        .supports_nax = true,
        .arch_gen = 17,
        .arch_size = 's',
        .gpu_cores = 40,
    };

    // 1. Single-row bf16 4-bit and 2-bit decode (gs=64): qmv_fast (pr=0, pr=1) and qmv (K % 512 != 0),
    //    including unaligned w_offset (4B) and x_offset (2B), on both NAX and non-NAX GPUs.
    for ([_]struct {
        bits: u32,
        n: u32,
        k: u32,
        x_off: usize = 0,
        w_off: usize = 0,
        supports_nax: bool = true,
        arch_gen: u32 = 17,
        arch_size: u8 = 's',
        choice: sr.MlxQmmChoice,
        name: []const u8,
    }{
        .{ .bits = 4, .n = 2048, .k = 2048, .choice = .{ .qmv_fast = .{ .partial_rows = false } }, .name = "affine_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4" },
        .{ .bits = 4, .n = 10240, .k = 2560, .choice = .{ .qmv_fast = .{ .partial_rows = false } }, .name = "affine_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4" },
        .{ .bits = 4, .n = 1003, .k = 2048, .choice = .{ .qmv_fast = .{ .partial_rows = true } }, .name = "affine_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_1_r_4" },
        .{ .bits = 4, .n = 35, .k = 2048, .w_off = 4, .x_off = 2, .choice = .{ .qmv_fast = .{ .partial_rows = true } }, .name = "affine_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_1_r_4" },
        .{ .bits = 4, .n = 2048, .k = 2112, .choice = .qmv, .name = "affine_qmv_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4" },
        .{ .bits = 4, .n = 1003, .k = 2112, .w_off = 4, .x_off = 2, .choice = .qmv, .name = "affine_qmv_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4" },
        .{ .bits = 2, .n = 2048, .k = 2048, .choice = .{ .qmv_fast = .{ .partial_rows = false } }, .name = "affine_qmv_fast_bfloat16_t_gs_64_b_2_hgs_0_batch_0_pr_0_r_4" },
        .{ .bits = 2, .n = 1003, .k = 2048, .w_off = 4, .choice = .{ .qmv_fast = .{ .partial_rows = true } }, .name = "affine_qmv_fast_bfloat16_t_gs_64_b_2_hgs_0_batch_0_pr_1_r_4" },
        .{ .bits = 2, .n = 2048, .k = 2112, .choice = .qmv, .name = "affine_qmv_bfloat16_t_gs_64_b_2_hgs_0_batch_0_pr_0_r_4" },
        .{ .bits = 2, .n = 35, .k = 2112, .supports_nax = false, .arch_gen = 14, .arch_size = 'g', .choice = .qmv, .name = "affine_qmv_bfloat16_t_gs_64_b_2_hgs_0_batch_0_pr_0_r_4" },
        .{ .bits = 4, .n = 2048, .k = 2048, .supports_nax = false, .arch_gen = 16, .arch_size = 'g', .w_off = 4, .choice = .{ .qmv_fast = .{ .partial_rows = false } }, .name = "affine_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4" },
    }) |c| {
        var call = base;
        call.bits = c.bits;
        call.n = c.n;
        call.k = c.k;
        call.x_offset = c.x_off;
        call.w_offset = c.w_off;
        call.supports_nax = c.supports_nax;
        call.arch_gen = c.arch_gen;
        call.arch_size = c.arch_size;
        try std.testing.expectEqual(c.choice, sr.chooseQmm(call));
        const p = sr.routeQmm(call).stock;
        try std.testing.expectEqualStrings(c.name, p.kernel_name.slice());
        try std.testing.expectEqual(qs.metal_units.UnitId.kg_gather_quantized_qmv_bf16, p.unit);
        try std.testing.expectEqual(qs.metal_units.MetalStd.metal3_2, qs.metal_units.get(p.unit).metal_std);
        try std.testing.expectEqual(@as(u32, 1), p.split_k);
        try std.testing.expect(!p.takes_m);
        try std.testing.expect(!p.copy_x);
        try std.testing.expectEqual([3]u32{ 1, (c.n + 7) / 8, 1 }, p.grid);
        try std.testing.expectEqual([3]u32{ 32, 2, 1 }, p.group_dims);
    }

    // 2. Layer-1 / Layer-2 mapping for #1358 part 1: all bf16 gs=64 b={4,2} transposed routes
    //    (including width 32/96 qmm_t_splitk, qmv_quad, qmv_wide, qmv_nax) now map to .stock.
    {
        // K=64 and K=128 choose qmv_quad -> .stock for bf16 gs=64 b={2,4}.
        var c_quad = base;
        c_quad.k = 128;
        try std.testing.expectEqual(sr.MlxQmmChoice.qmv_quad, sr.chooseQmm(c_quad));
        try std.testing.expectEqualStrings("affine_qmv_quad_bfloat16_t_gs_64_b_4_d_128_batch_0", sr.routeQmm(c_quad).stock.kernel_name.slice());

        // #1358 width 32 and width 96 (4-bit and 2-bit): use_qmm_nax_splitk refuses N % 64 != 0,
        // so MLX picks non-NAX qmm_t_splitk (Metal 3.2) with f32 partial sums.
        for ([_]u32{ 4, 2 }) |bits| {
            var c_n32 = base;
            c_n32.bits = bits;
            c_n32.m = 2048;
            c_n32.n = 32;
            c_n32.k = 2560;
            const ch32 = sr.chooseQmm(c_n32);
            try std.testing.expectEqual(sr.MlxQmmChoice{ .qmm_t_splitk = .{ .split_k = 8, .aligned_n = true } }, ch32);
            const p32 = sr.mapQmmChoice(c_n32, ch32).stock;
            try std.testing.expectEqual(@as(u32, 8), p32.split_k);
            try std.testing.expectEqual(qs.metal_units.MetalStd.metal3_2, qs.metal_units.get(p32.unit).metal_std);

            var c_n96 = base;
            c_n96.bits = bits;
            c_n96.m = 64;
            c_n96.n = 96;
            c_n96.k = 2048;
            const ch96 = sr.chooseQmm(c_n96);
            try std.testing.expectEqual(sr.MlxQmmChoice{ .qmm_t_splitk = .{ .split_k = 32, .aligned_n = true } }, ch96);
            const p96 = sr.mapQmmChoice(c_n96, ch96).stock;
            try std.testing.expectEqual(@as(u32, 32), p96.split_k);
            try std.testing.expectEqual(qs.metal_units.MetalStd.metal3_2, qs.metal_units.get(p96.unit).metal_std);
        }

        // Unaligned w_offset refuses qmv_nax (M=6, N=1024, K=2048) -> falls to qmv_wide on gen >= 15 -> .stock.
        var c_mma = base;
        c_mma.m = 6;
        c_mma.n = 1024;
        c_mma.k = 2048;
        try std.testing.expectEqual(sr.MlxQmmChoice.qmv_nax, sr.chooseQmm(c_mma));
        try std.testing.expectEqualStrings("affine_qmv_nax_bfloat16_t_gs_64_b_4_hgs_0_wk_8_bn_32", sr.routeQmm(c_mma).stock.kernel_name.slice());
        c_mma.w_offset = 4;
        try std.testing.expectEqual(sr.MlxQmmChoice{ .qmv_wide = .{ .vecs_per_tg = 6 } }, sr.chooseQmm(c_mma));
        try std.testing.expectEqualStrings("affine_qmv_wide_bfloat16_t_gs_64_b_4_hgs_0_nv_6_kl_8_batch_0", sr.routeQmm(c_mma).stock.kernel_name.slice());

        // Opt-in MLX_ENABLE_INT8_QMM (#1501): off by default (BF16 NAX); when enabled on NAX
        // for bf16, bits in {4, 6, 8}, group_size >= 64, maps to stock affine_qmm_t_int_nax[_splitk].
        var c_int8 = base;
        c_int8.m = 256;
        c_int8.n = 2048;
        c_int8.k = 1024;
        c_int8.gpu_cores = 80;
        try std.testing.expect(sr.chooseQmm(c_int8) != .qmm_int_nax);
        c_int8.enable_int8_qmm = true;
        const ch_int_sk = sr.chooseQmm(c_int8);
        try std.testing.expectEqual(sr.MlxQmmChoice{ .qmm_int_nax = .{ .split_k = 2 } }, ch_int_sk);
        const p_int_sk = sr.mapQmmChoice(c_int8, ch_int_sk).stock;
        try std.testing.expect(p_int_sk.is_int_nax);
        try std.testing.expectEqual(qs.metal_units.UnitId.kg_ops_mlx_all_quantized_nax, p_int_sk.unit);
        try std.testing.expectEqualStrings("affine_quantize_rows_bfloat16_t_gs_64_b_4", p_int_sk.quantizeRowsKernelName().slice());
        try std.testing.expectEqualStrings("affine_qmm_t_int_nax_splitk_bfloat16_t_gs_64_b_4", p_int_sk.kernel_name.slice());

        c_int8.k = 256;
        const ch_int_1 = sr.chooseQmm(c_int8);
        try std.testing.expectEqual(sr.MlxQmmChoice{ .qmm_int_nax = .{ .split_k = 1 } }, ch_int_1);
        const p_int_1 = sr.mapQmmChoice(c_int8, ch_int_1).stock;
        try std.testing.expectEqualStrings("affine_qmm_t_int_nax_bfloat16_t_gs_64_b_4", p_int_1.kernel_name.slice());

        // Stock v0.33.0 supports bits in {4, 6, 8} and group_size >= 64 (64, 128); declines bits=2 or gs=32.
        for ([_]u32{ 64, 128 }) |gs| for ([_]u32{ 4, 6, 8 }) |bits| {
            var c_ok = c_int8;
            c_ok.group_size = gs;
            c_ok.bits = bits;
            c_ok.k = 512;
            const r_ok = sr.routeQmm(c_ok);
            try std.testing.expect(r_ok == .stock and r_ok.stock.is_int_nax);
        };
        var c_no_gs = c_int8;
        c_no_gs.group_size = 32;
        try std.testing.expect(sr.chooseQmm(c_no_gs) != .qmm_int_nax);
        var c_no_bits = c_int8;
        c_no_bits.bits = 2;
        try std.testing.expect(sr.chooseQmm(c_no_bits) != .qmm_int_nax);
        // k_align = max(64, group_size): gs=128 with K=640 (640 % 256 != 0) keeps split_k=1.
        var c_g128 = c_int8;
        c_g128.group_size = 128;
        c_g128.bits = 6;
        c_g128.k = 640;
        try std.testing.expectEqual(sr.MlxQmmChoice{ .qmm_int_nax = .{ .split_k = 1 } }, sr.chooseQmm(c_g128));

        // All group sizes (32, 64, 128), bit widths (2, 3, 4, 5, 6, 8), and non-transposed
        // routes now map to .stock for bf16 (symmetric with f16 and f32).
        for ([_]u32{ 32, 64, 128 }) |gs| for ([_]u32{ 2, 3, 4, 5, 6, 8 }) |bits| {
            var c_t = base;
            c_t.group_size = gs;
            c_t.bits = bits;
            const pt = sr.routeQmm(c_t).stock;
            try std.testing.expectEqual(qs.metal_units.UnitId.kg_gather_quantized_qmv_bf16, pt.unit);

            var c_n = base;
            c_n.group_size = gs;
            c_n.bits = bits;
            c_n.transpose = false;
            c_n.m = 8;
            c_n.n = 128;
            c_n.k = 128;
            try std.testing.expectEqual(sr.MlxQmmChoice.qmm_n_nax, sr.chooseQmm(c_n));
            try std.testing.expectEqual(qs.metal_units.UnitId.kg_gather_quantized_qmm_nax, sr.routeQmm(c_n).stock.unit);

            // Non-transposed qvm_splitk uses external mlx_sum_axis(axis=0) for bf16.
            c_n.m = 2;
            c_n.k = 1024;
            const p_qvm = sr.routeQmm(c_n).stock;
            try std.testing.expectEqual(@as(u32, 8), p_qvm.split_k);
            try std.testing.expect(p_qvm.isQvmSplitK());
            try std.testing.expectEqual(qs.metal_units.UnitId.kg_gather_quantized_qmm, p_qvm.unit);
        };
    }

    // 3. DeviceInfo.gpuCoreCount mirrors SKU fallback without depending on mlx_nax_qmm.
    {
        var info: qs.device.DeviceInfo = .{};
        info.observation.setName("Apple M5 Ultra");
        try std.testing.expectEqual(@as(u32, 80), info.gpuCoreCount());
        info.gpu_core_count = 64;
        try std.testing.expectEqual(@as(u32, 64), info.gpuCoreCount());
    }
}

test "stock_route (#579): float32 affine quantized_matmul routes (NAX + non-NAX, transpose + non-transpose)" {
    const sr = qs.mlx.stock_route;
    const base: sr.QmmCall = .{
        .mode = .affine,
        .dtype = .float32,
        .bits = 8,
        .group_size = 64,
        .transpose = true,
        .m = 64,
        .n = 256,
        .k = 1024,
        .x_offset = 0,
        .w_offset = 0,
        .supports_nax = true,
        .enable_tf32 = true,
        .arch_gen = 17,
        .arch_size = 's',
        .gpu_cores = 40,
    };

    // 1. qmv_quad (omlx.smoke.qlinear_f32 shape: M=2, N=8, K=64, gs=64, b=8)
    {
        var c = base;
        c.m = 2;
        c.n = 8;
        c.k = 64;
        const p = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("affine_qmv_quad_float_gs_64_b_8_d_64_batch_0", p.kernel_name.slice());
        try std.testing.expectEqual(@as(u32, 1), p.split_k);
        try std.testing.expect(!p.takes_m);
        try std.testing.expectEqual([3]u32{ 2, 1, 1 }, p.grid);
        try std.testing.expectEqual([3]u32{ 32, 1, 1 }, p.group_dims);
    }

    // 2. Float32 NAX never uses qmv_nax (quantized.cpp:668); M=16, N=1024, K=2048 -> mid_rows (16*1024>=16384) splitk_nax bm=32 (not staged!)
    {
        var c = base;
        c.m = 16;
        c.n = 1024;
        c.k = 2048;
        c.bits = 4;
        c.group_size = 32;
        const p = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("affine_qmm_t_nax_splitk_float_gs_32_b_4_hgs_0_alN_1_batch_0_bm_32_bn_64_wm_2_wn_2", p.kernel_name.slice());
        try std.testing.expect(!p.copy_x);
        try std.testing.expectEqual([3]u32{ 32, 2, 2 }, p.group_dims);
        try std.testing.expect(p.split_k > 1);
    }

    // 3. Float32 NAX with M=4, N=1024, K=1024 skips qmv_nax -> qmv_wide; non-NAX g16s takes qmv_mma!
    {
        var c = base;
        c.m = 4;
        c.n = 1024;
        c.k = 1024;
        c.bits = 4;
        try std.testing.expectEqualStrings("affine_qmv_wide_float_gs_64_b_4_hgs_0_nv_4_kl_8_batch_0", sr.routeQmm(c).stock.kernel_name.slice());
        c.supports_nax = false;
        c.arch_gen = 16;
        try std.testing.expectEqualStrings("affine_qmv_mma_float_gs_64_b_4_hgs_0_wk_4_bn_16_tm_1", sr.routeQmm(c).stock.kernel_name.slice());
        // x_offset % 32 != 0 (8 * sizeof(f32)) rejects qmv_mma -> falls to qmv_wide on gen>=15.
        c.x_offset = 16;
        try std.testing.expectEqualStrings("affine_qmv_wide_float_gs_64_b_4_hgs_0_nv_4_kl_8_batch_0", sr.routeQmm(c).stock.kernel_name.slice());
    }

    // 4. enable_tf32 == false disables NAX for float32 (quantized.cpp:1423, 1527).
    {
        var c = base;
        c.enable_tf32 = false;
        c.m = 64;
        c.n = 256;
        c.k = 1024;
        const p = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("affine_qmm_t_splitk_float_gs_64_b_8_hgs_0_alN_1_batch_0_bm_32_bn_32", p.kernel_name.slice());
        try std.testing.expectEqual(qs.metal_units.MetalStd.metal3_2, qs.metal_units.get(p.unit).metal_std);
        try std.testing.expectEqual(qs.metal_units.MetalStd.metal3_2, qs.metal_units.get(p.accum_unit).metal_std);
    }

    // 5. K % 64 != 0 (gs=32, K=96) forces non-NAX even on NAX GPU.
    {
        var c = base;
        c.group_size = 32;
        c.bits = 4;
        c.m = 40;
        c.n = 128;
        c.k = 96;
        const p = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("affine_qmm_t_splitk_float_gs_32_b_4_hgs_0_alN_1_batch_0_bm_32_bn_32", p.kernel_name.slice());
        try std.testing.expectEqual(@as(u32, 3), p.split_k);
    }

    // 6. Non-transposed routes: qmm_n_nax, qmm_n, qvm, qvm_splitk (spk=8 and spk=32).
    {
        var c = base;
        c.transpose = false;
        c.m = 8;
        c.n = 128;
        c.k = 128;
        try std.testing.expectEqualStrings("affine_qmm_n_nax_float_gs_64_b_8_hgs_0_alN_0_batch_0_bm_64_bn_64_wm_2_wn_2", sr.routeQmm(c).stock.kernel_name.slice());

        c.enable_tf32 = false;
        try std.testing.expectEqualStrings("affine_qmm_n_float_gs_64_b_8_hgs_0_alN_0_batch_0_bm_32_bn_32", sr.routeQmm(c).stock.kernel_name.slice());

        c.enable_tf32 = true;
        c.m = 2;
        c.k = 256;
        const qvm_p = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("affine_qvm_float_gs_64_b_8_hgs_0_batch_0", qvm_p.kernel_name.slice());
        try std.testing.expect(!qvm_p.takes_m);
        try std.testing.expectEqual([3]u32{ 2, 2, 1 }, qvm_p.grid);
        try std.testing.expectEqual([3]u32{ 32, 2, 1 }, qvm_p.group_dims);

        c.k = 1027;
        const spk8 = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("affine_qvm_splitk_float_gs_64_b_8_hgs_0_spk_8", spk8.kernel_name.slice());
        try std.testing.expectEqual(@as(u32, 8), spk8.split_k);
        try std.testing.expect(spk8.isQvmSplitK());
        try std.testing.expectEqual([3]u32{ 2, 2, 8 }, spk8.grid);

        c.k = 8256;
        const spk32 = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("affine_qvm_splitk_float_gs_64_b_8_hgs_0_spk_32", spk32.kernel_name.slice());
        try std.testing.expectEqual(@as(u32, 32), spk32.split_k);
        try std.testing.expectEqual([3]u32{ 2, 2, 32 }, spk32.grid);

        // Regression: `@min(group_size, @as(u32, 32)) * 2` must stay u32 (not narrow to u6 and wrap 64 -> 0).
        for ([_]u32{ 32, 64, 128 }) |gs| {
            var q = base;
            q.transpose = false;
            q.group_size = gs;
            q.m = 3;
            q.n = 96;
            q.k = 100;
            try std.testing.expectEqual([3]u32{ 3, 2, 1 }, sr.routeQmm(q).stock.grid);
            q.k = 1027;
            try std.testing.expectEqual([3]u32{ 3, 2, 8 }, sr.routeQmm(q).stock.grid);
        }
    }

    // 7. Invariant: every non-NAX float32 route and its split-K accum unit must be Metal 3.2.
    const non_nax_probes = [_]sr.QmmCall{
        .{ .mode = .affine, .dtype = .float32, .bits = 8, .group_size = 64, .transpose = true, .m = 2, .n = 8, .k = 64, .x_offset = 0, .w_offset = 0, .supports_nax = false, .arch_gen = 0, .arch_size = 0, .gpu_cores = 10 },
        .{ .mode = .affine, .dtype = .float32, .bits = 4, .group_size = 64, .transpose = true, .m = 4, .n = 1024, .k = 1024, .x_offset = 0, .w_offset = 0, .supports_nax = false, .arch_gen = 16, .arch_size = 's', .gpu_cores = 40 },
        .{ .mode = .affine, .dtype = .float32, .bits = 8, .group_size = 64, .transpose = true, .m = 48, .n = 256, .k = 1024, .x_offset = 0, .w_offset = 0, .supports_nax = false, .arch_gen = 14, .arch_size = 'g', .gpu_cores = 10 },
        .{ .mode = .affine, .dtype = .float32, .bits = 6, .group_size = 128, .transpose = true, .m = 128, .n = 2048, .k = 1024, .x_offset = 0, .w_offset = 0, .supports_nax = false, .arch_gen = 13, .arch_size = 's', .gpu_cores = 32 },
        .{ .mode = .affine, .dtype = .float32, .bits = 4, .group_size = 32, .transpose = false, .m = 8, .n = 128, .k = 128, .x_offset = 0, .w_offset = 0, .supports_nax = false, .arch_gen = 15, .arch_size = 'd', .gpu_cores = 60 },
        .{ .mode = .affine, .dtype = .float32, .bits = 2, .group_size = 128, .transpose = false, .m = 1, .n = 128, .k = 8256, .x_offset = 0, .w_offset = 0, .supports_nax = false, .arch_gen = 0, .arch_size = 0, .gpu_cores = 10 },
    };
    for (non_nax_probes) |probe| {
        const p = sr.routeQmm(probe).stock;
        try std.testing.expectEqual(qs.metal_units.MetalStd.metal3_2, qs.metal_units.get(p.unit).metal_std);
        try std.testing.expectEqual(qs.metal_units.MetalStd.metal3_2, qs.metal_units.get(p.accum_unit).metal_std);
    }
}

test "stock_route (#579): float16 affine quantized_matmul routes (NAX + non-NAX, transpose + non-transpose)" {
    const sr = qs.mlx.stock_route;
    const base: sr.QmmCall = .{
        .mode = .affine,
        .dtype = .float16,
        .bits = 4,
        .group_size = 64,
        .transpose = true,
        .m = 64,
        .n = 256,
        .k = 1024,
        .x_offset = 0,
        .w_offset = 0,
        .supports_nax = true,
        .enable_tf32 = true,
        .arch_gen = 17,
        .arch_size = 's',
        .gpu_cores = 40,
    };

    // 1. qmv_quad (K=64/128, power-of-two bits) — includes omlx.smoke.qmm_f16 (4x64 @ 32x64^T b4 g64).
    {
        var c = base;
        c.m = 4;
        c.n = 32;
        c.k = 64;
        const p = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("affine_qmv_quad_float16_t_gs_64_b_4_d_64_batch_0", p.kernel_name.slice());
        try std.testing.expectEqual(qs.metal_units.UnitId.kg_gather_quantized_qmv_f16, p.unit);
        try std.testing.expect(!p.takes_m);
        try std.testing.expect(!p.is_qmv_wide);
        try std.testing.expectEqual([3]u32{ 32, 1, 1 }, p.group_dims);
    }

    // 2. qmv_nax (NAX, bits in {3,4,5,6,8}) vs b2 decline vs x_offset % 16 != 0 decline vs non-NAX qmv_mma.
    {
        var c = base;
        c.m = 4;
        c.n = 1024;
        c.k = 1024;
        const nax_b4 = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("affine_qmv_nax_float16_t_gs_64_b_4_hgs_0_wk_8_bn_32", nax_b4.kernel_name.slice());
        try std.testing.expectEqual(qs.metal_units.UnitId.kg_gather_quantized_qmm_f16_nax, nax_b4.unit);

        // b2 declines qmv_nax on NAX and falls through to qmv_wide.
        c.bits = 2;
        c.m = 6;
        const nax_b2 = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("affine_qmv_wide_float16_t_gs_64_b_2_hgs_0_nv_6_kl_8_batch_0", nax_b2.kernel_name.slice());
        try std.testing.expect(nax_b2.is_qmv_wide);

        // Unaligned x_offset (2 bytes, % 16 != 0) declines qmv_nax -> qmv_wide.
        c.bits = 4;
        c.x_offset = 2;
        const off_dec = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("affine_qmv_wide_float16_t_gs_64_b_4_hgs_0_nv_6_kl_8_batch_0", off_dec.kernel_name.slice());

        // Non-NAX gen 16 -> qmv_mma bn=16 tm=1 (N*K >= 2^20); gen 14 -> qmv_mma bn=32 tm=1 (N*K >= 2^21); M=10 -> bn=16 tm=2.
        c.x_offset = 0;
        c.supports_nax = false;
        c.arch_gen = 16;
        try std.testing.expectEqualStrings("affine_qmv_mma_float16_t_gs_64_b_4_hgs_0_wk_4_bn_16_tm_1", sr.routeQmm(c).stock.kernel_name.slice());
        c.arch_gen = 14;
        c.k = 2048;
        try std.testing.expectEqualStrings("affine_qmv_mma_float16_t_gs_64_b_4_hgs_0_wk_4_bn_32_tm_1", sr.routeQmm(c).stock.kernel_name.slice());
        c.m = 10;
        try std.testing.expectEqualStrings("affine_qmv_mma_float16_t_gs_64_b_4_hgs_0_wk_4_bn_16_tm_2", sr.routeQmm(c).stock.kernel_name.slice());
    }

    // 3. NAX staged (wm=4, wn=1) vs TGP (wm=2, wn=2) on unaligned x_offset and unaligned N, plus split-K copy_x.
    {
        var c = base;
        c.m = 40;
        c.n = 256;
        c.k = 1024;
        const sk = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("affine_qmm_t_nax_splitk_float16_t_gs_64_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", sk.kernel_name.slice());
        try std.testing.expectEqualStrings("steel_gemm_splitk_accum_float16_float32", sk.accumKernelName());
        try std.testing.expectEqual(qs.metal_units.UnitId.kg_gather_quantized_qmm_f16, sk.accum_unit);
        try std.testing.expectEqual([3]u32{ 128, 1, 1 }, sk.group_dims);
        try std.testing.expect(!sk.copy_x);

        // Unaligned x_offset in split-K sets copy_x=true and still selects staged wm=4,wn=1.
        c.x_offset = 2;
        const sk_off = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("affine_qmm_t_nax_splitk_float16_t_gs_64_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", sk_off.kernel_name.slice());
        try std.testing.expect(sk_off.copy_x);

        // Non-split-K (K=64) with aligned x_offset -> staged; unaligned x_offset -> TGP bm=64 wm=2 wn=2, copy_x=false.
        c.n = 128;
        c.k = 64;
        c.x_offset = 0;
        try std.testing.expectEqualStrings("affine_qmm_t_nax_float16_t_gs_64_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", sr.routeQmm(c).stock.kernel_name.slice());
        c.x_offset = 2;
        const tgp64 = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("affine_qmm_t_nax_float16_t_gs_64_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_2_wn_2", tgp64.kernel_name.slice());
        try std.testing.expect(!tgp64.copy_x);
        try std.testing.expectEqual([3]u32{ 32, 2, 2 }, tgp64.group_dims);

        // M=28 <= 32, N=2112 > 2048 (vector_limit=25), K=64, x_offset=2 -> TGP bm=32 wm=2 wn=2.
        c.m = 28;
        c.n = 2112;
        c.k = 64;
        c.bits = 8;
        const tgp32 = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("affine_qmm_t_nax_float16_t_gs_64_b_8_hgs_0_alN_1_batch_0_bm_32_bn_64_wm_2_wn_2", tgp32.kernel_name.slice());
    }

    // 4. Non-transposed: qmm_n_nax, qmm_n, qvm, qvm_splitk (spk=8, spk=32; scratchBytes == 0).
    {
        var c = base;
        c.transpose = false;
        c.m = 8;
        c.n = 128;
        c.k = 128;
        try std.testing.expectEqualStrings("affine_qmm_n_nax_float16_t_gs_64_b_4_hgs_0_alN_0_batch_0_bm_64_bn_64_wm_2_wn_2", sr.routeQmm(c).stock.kernel_name.slice());
        c.supports_nax = false;
        try std.testing.expectEqualStrings("affine_qmm_n_float16_t_gs_64_b_4_hgs_0_alN_0_batch_0_bm_32_bn_32", sr.routeQmm(c).stock.kernel_name.slice());
        c.m = 2;
        c.k = 256;
        const qvm = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("affine_qvm_float16_t_gs_64_b_4_hgs_0_batch_0", qvm.kernel_name.slice());
        try std.testing.expectEqual([3]u32{ 2, 2, 1 }, qvm.grid);
        c.k = 1024;
        const spk8 = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("affine_qvm_splitk_float16_t_gs_64_b_4_hgs_0_spk_8", spk8.kernel_name.slice());
        try std.testing.expect(spk8.isQvmSplitK());
        try std.testing.expectEqual(@as(usize, 0), try spk8.scratchBytes(c.m, c.n));
        try std.testing.expectEqual([3]u32{ 2, 2, 8 }, spk8.grid);
        c.k = 8256;
        const spk32 = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("affine_qvm_splitk_float16_t_gs_64_b_4_hgs_0_spk_32", spk32.kernel_name.slice());
        try std.testing.expectEqual([3]u32{ 2, 2, 32 }, spk32.grid);
    }

    // 5. Invariant: every non-NAX float16 route and its split-K accum unit must be Metal 3.2.
    const non_nax_probes = [_]sr.QmmCall{
        .{ .mode = .affine, .dtype = .float16, .bits = 4, .group_size = 64, .transpose = true, .m = 4, .n = 32, .k = 64, .x_offset = 0, .w_offset = 0, .supports_nax = false, .arch_gen = 0, .arch_size = 0, .gpu_cores = 10 },
        .{ .mode = .affine, .dtype = .float16, .bits = 4, .group_size = 64, .transpose = true, .m = 4, .n = 1024, .k = 1024, .x_offset = 0, .w_offset = 0, .supports_nax = false, .arch_gen = 16, .arch_size = 's', .gpu_cores = 40 },
        .{ .mode = .affine, .dtype = .float16, .bits = 8, .group_size = 128, .transpose = true, .m = 40, .n = 256, .k = 1024, .x_offset = 0, .w_offset = 0, .supports_nax = false, .arch_gen = 14, .arch_size = 'g', .gpu_cores = 10 },
        .{ .mode = .affine, .dtype = .float16, .bits = 5, .group_size = 32, .transpose = true, .m = 40, .n = 70, .k = 32, .x_offset = 0, .w_offset = 0, .supports_nax = false, .arch_gen = 13, .arch_size = 's', .gpu_cores = 32 },
        .{ .mode = .affine, .dtype = .float16, .bits = 4, .group_size = 64, .transpose = false, .m = 8, .n = 128, .k = 128, .x_offset = 0, .w_offset = 0, .supports_nax = false, .arch_gen = 15, .arch_size = 'd', .gpu_cores = 60 },
        .{ .mode = .affine, .dtype = .float16, .bits = 8, .group_size = 64, .transpose = false, .m = 1, .n = 128, .k = 8256, .x_offset = 0, .w_offset = 0, .supports_nax = false, .arch_gen = 0, .arch_size = 0, .gpu_cores = 10 },
    };
    for (non_nax_probes) |probe| {
        const p = sr.routeQmm(probe).stock;
        try std.testing.expectEqual(qs.metal_units.MetalStd.metal3_2, qs.metal_units.get(p.unit).metal_std);
        try std.testing.expectEqual(qs.metal_units.MetalStd.metal3_2, qs.metal_units.get(p.accum_unit).metal_std);
    }
}

test "stock_gather_qmm: MLX 0.33.0's path, kernel name and grid for every kind of call" {
    const g = qs.mlx.stock_gather_qmm;
    const base: g.Call = .{ .mode = .affine, .dtype = .bfloat16, .bits = 4, .group_size = 64, .transpose = true, .m = 1, .n = 128, .k = 512, .b = 340, .e = 8, .right_sorted = true, .supports_nax = true, .enable_tf32 = true, .arch_gen = 17, .arch_size = 's' };
    const Set = union(enum) { m: u32, n: u32, k: u32, b: u32, e: u32, bits: u32, group_size: u32, arch_gen: u32, transpose: bool, right_sorted: bool, supports_nax: bool, enable_tf32: bool, has_global_scale: bool };
    const Want = struct { set: []const Set = &.{}, mode: g.Mode = .affine, dtype: g.FloatDType = .bfloat16, name: []const u8, grid: [3]u32, tg: [3]u32 };
    for ([_]Want{
        // Sorted, B / E >= 4: bm 32 below 64 rows per expert, 64 from there; 16 without NAX.
        .{ .name = "affine_gather_qmm_rhs_nax_bfloat16_t_gs_64_b_4_hgs_0_t_1_bm_32_bn_64", .grid = .{ 2, 18, 1 }, .tg = .{ 32, 2, 2 } },
        .{ .set = &.{.{ .b = 512 }}, .name = "affine_gather_qmm_rhs_nax_bfloat16_t_gs_64_b_4_hgs_0_t_1_bm_64_bn_64", .grid = .{ 2, 15, 1 }, .tg = .{ 32, 2, 2 } },
        .{ .set = &.{.{ .supports_nax = false }}, .dtype = .float16, .name = "affine_gather_qmm_rhs_float16_t_gs_64_b_4_hgs_0_t_1", .grid = .{ 4, 29, 1 }, .tg = .{ 32, 2, 1 } },
        .{ .set = &.{.{ .transpose = false }}, .dtype = .float32, .name = "affine_gather_qmm_rhs_nax_float_gs_64_b_4_hgs_0_t_0_bm_32_bn_64", .grid = .{ 2, 18, 1 }, .tg = .{ 32, 2, 2 } },
        // float32 leaves NAX when MLX_ENABLE_TF32=0.
        .{ .set = &.{.{ .enable_tf32 = false }}, .dtype = .float32, .name = "affine_gather_qmm_rhs_float_gs_64_b_4_hgs_0_t_1", .grid = .{ 4, 29, 1 }, .tg = .{ 32, 2, 1 } },
        // Not sorted, fewer than 16 entries, or B / E < 4: a vector kernel.
        .{ .set = &.{.{ .right_sorted = false }}, .name = "affine_gather_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0", .grid = .{ 1, 16, 340 }, .tg = .{ 32, 2, 1 } },
        .{ .set = &.{ .{ .b = 15 }, .{ .e = 2 } }, .name = "affine_gather_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0", .grid = .{ 1, 16, 15 }, .tg = .{ 32, 2, 1 } },
        .{ .set = &.{ .{ .b = 63 }, .{ .e = 16 } }, .name = "affine_gather_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0", .grid = .{ 1, 16, 63 }, .tg = .{ 32, 2, 1 } },
        // qmv_fast needs N % 8 == 0 and an aligned K (256 for 6 and 8 bits, 2048 for 1 bit, else 512).
        .{ .set = &.{ .{ .b = 8 }, .{ .n = 68 } }, .name = "affine_gather_qmv_bfloat16_t_gs_64_b_4_hgs_0", .grid = .{ 1, 9, 8 }, .tg = .{ 32, 2, 1 } },
        .{ .set = &.{ .{ .b = 8 }, .{ .k = 256 } }, .name = "affine_gather_qmv_bfloat16_t_gs_64_b_4_hgs_0", .grid = .{ 1, 16, 8 }, .tg = .{ 32, 2, 1 } },
        .{ .set = &.{ .{ .b = 8 }, .{ .k = 256 }, .{ .bits = 6 } }, .name = "affine_gather_qmv_fast_bfloat16_t_gs_64_b_6_hgs_0", .grid = .{ 1, 16, 8 }, .tg = .{ 32, 2, 1 } },
        .{ .set = &.{ .{ .b = 8 }, .{ .bits = 1 } }, .name = "affine_gather_qmv_bfloat16_t_gs_64_b_1_hgs_0", .grid = .{ 1, 16, 8 }, .tg = .{ 32, 2, 1 } },
        // From the row limit on, a matrix product: 33 rows here, 13 on gen 15, 4 for a plain w.
        .{ .set = &.{ .{ .m = 32 }, .{ .b = 8 } }, .name = "affine_gather_qmv_fast_bfloat16_t_gs_64_b_4_hgs_0", .grid = .{ 32, 16, 8 }, .tg = .{ 32, 2, 1 } },
        .{ .set = &.{ .{ .m = 33 }, .{ .b = 8 } }, .name = "affine_gather_qmm_t_nax_bfloat16_t_gs_64_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_2_wn_2", .grid = .{ 2, 1, 8 }, .tg = .{ 32, 2, 2 } },
        .{ .set = &.{ .{ .m = 13 }, .{ .b = 8 }, .{ .arch_gen = 15 }, .{ .supports_nax = false } }, .name = "affine_gather_qmm_t_bfloat16_t_gs_64_b_4_hgs_0_alN_1_batch_0_bm_32_bn_32", .grid = .{ 4, 1, 8 }, .tg = .{ 32, 2, 2 } },
        .{ .set = &.{ .{ .m = 40 }, .{ .k = 96 }, .{ .n = 40 }, .{ .group_size = 32 } }, .name = "affine_gather_qmm_t_bfloat16_t_gs_32_b_4_hgs_0_alN_0_batch_0_bm_32_bn_32", .grid = .{ 2, 2, 340 }, .tg = .{ 32, 2, 2 } },
        .{ .set = &.{ .{ .m = 4 }, .{ .transpose = false } }, .name = "affine_gather_qmm_n_bfloat16_t_gs_64_b_4_hgs_0_alN_0_batch_0_bm_32_bn_32", .grid = .{ 4, 1, 340 }, .tg = .{ 32, 2, 2 } },
        .{ .set = &.{ .{ .m = 3 }, .{ .transpose = false } }, .name = "affine_gather_qvm_bfloat16_t_gs_64_b_4_hgs_0", .grid = .{ 3, 2, 340 }, .tg = .{ 32, 2, 1 } },
        // The fp modes, and nvfp4's scale per expert.
        .{ .set = &.{ .{ .bits = 8 }, .{ .group_size = 32 } }, .mode = .mxfp8, .name = "mxfp8_gather_qmm_rhs_nax_bfloat16_t_gs_32_b_8_hgs_0_t_1_bm_32_bn_64", .grid = .{ 2, 18, 1 }, .tg = .{ 32, 2, 2 } },
        .{ .set = &.{ .{ .group_size = 32 }, .{ .right_sorted = false } }, .mode = .mxfp4, .dtype = .float16, .name = "mxfp4_gather_qmv_fast_float16_t_gs_32_b_4_hgs_0", .grid = .{ 1, 16, 340 }, .tg = .{ 32, 2, 1 } },
        .{ .set = &.{ .{ .group_size = 16 }, .{ .has_global_scale = true }, .{ .m = 2 }, .{ .transpose = false } }, .mode = .nvfp4, .name = "nvfp4_gather_qvm_bfloat16_t_gs_16_b_4_hgs_1", .grid = .{ 2, 4, 340 }, .tg = .{ 32, 2, 1 } },
    }) |w| {
        var c = base;
        c.mode = w.mode;
        c.dtype = w.dtype;
        for (w.set) |set| switch (set) {
            .m => |v| c.m = v,
            .n => |v| c.n = v,
            .k => |v| c.k = v,
            .b => |v| c.b = v,
            .e => |v| c.e = v,
            .bits => |v| c.bits = v,
            .group_size => |v| c.group_size = v,
            .arch_gen => |v| c.arch_gen = v,
            .transpose => |v| c.transpose = v,
            .right_sorted => |v| c.right_sorted = v,
            .supports_nax => |v| c.supports_nax = v,
            .enable_tf32 => |v| c.enable_tf32 = v,
            .has_global_scale => |v| c.has_global_scale = v,
        };
        const p = g.plan(c);
        try std.testing.expectEqualStrings(w.name, p.kernel_name.slice());
        try std.testing.expectEqual(w.grid, p.grid);
        try std.testing.expectEqual(w.tg, p.group_dims);
        try std.testing.expectEqual(p.use_nax, qs.metal_units.get(p.unit()).metal_std == .metal4_0);
    }
}

test "stock_route (#579): float32 AddMM routes (gemv_wide, gemv/gemv_t, steel fused/splitk NAX + non-NAX)" {
    const sr = qs.mlx.stock_route;

    // 1. gemv_wide: omlx.smoke.linear_f32 shape (M=2, N=8, K=64) -> nv2_kl32 on gen>=15, null on gen<15.
    {
        const base: sr.GemvWideCall = .{
            .dtype = .float32,
            .m = 2,
            .n = 8,
            .k = 64,
            .batch = .one,
            .batch_size = 1,
            .ldb = 64,
            .lda = 64,
            .b_offset = 0,
            .a_offset = 0,
            .arch_gen = 17,
            .has_c = true,
        };
        const p = sr.routeGemvWide(base).?;
        try std.testing.expectEqualStrings("gemv_wide_float32_nv2_kl32", p.kernel_name.slice());
        try std.testing.expect(p.do_axpby);
        try std.testing.expectEqual(qs.metal_units.MetalStd.metal3_2, qs.metal_units.get(p.unit).metal_std);
        try std.testing.expectEqual([3]u32{ 1, 2, 1 }, p.grid);
        try std.testing.expectEqual([3]u32{ 32, 4, 1 }, p.group_dims);
        // fnConstants: index 0 = false (use_batch_ndim), index 1 = true (do_axpby).
        try std.testing.expectEqual(@as(u32, 0), p.fnConstants().slice()[0].value);
        try std.testing.expectEqual(@as(u32, 1), p.fnConstants().slice()[1].value);

        // M=6, N=70 -> passes=2, nv=3, kl=16; M=10, N=80 -> passes=3, nv=4, kl=16.
        var c6 = base;
        c6.m = 6;
        c6.n = 70;
        try std.testing.expectEqualStrings("gemv_wide_float32_nv3_kl16", sr.routeGemvWide(c6).?.kernel_name.slice());
        var c10 = base;
        c10.m = 10;
        c10.n = 80;
        try std.testing.expectEqualStrings("gemv_wide_float32_nv4_kl16", sr.routeGemvWide(c10).?.kernel_name.slice());

        // Rejections: arch_gen < 15, M > 12, K % 4 != 0, offset % 16 != 0, ld % 4 != 0.
        var bad = base;
        bad.arch_gen = 14;
        try std.testing.expect(sr.routeGemvWide(bad) == null);
        bad = base;
        bad.m = 13;
        try std.testing.expect(sr.routeGemvWide(bad) == null);
        bad = base;
        bad.k = 66;
        try std.testing.expect(sr.routeGemvWide(bad) == null);
        bad = base;
        bad.a_offset = 4;
        try std.testing.expect(sr.routeGemvWide(bad) == null);
        bad = base;
        bad.ldb = 66;
        try std.testing.expect(sr.routeGemvWide(bad) == null);

        // The 16-bit types: 5 vectors a tile and 8-byte alignment instead of 4 and 16.
        for ([_]sr.FloatDType{ .float16, .bfloat16 }, [_][]const u8{ "gemv_wide_float16_nv5_kl32", "gemv_wide_bfloat16_nv5_kl32" }) |dt, name| {
            var h = base;
            h.dtype = dt;
            h.m = 5;
            h.a_offset = 8;
            try std.testing.expectEqualStrings(name, sr.routeGemvWide(h).?.kernel_name.slice());
            h.m = 16;
            try std.testing.expect(sr.routeGemvWide(h) == null);
        }
    }

    // 2. gemv / gemv_t (`min(M, N) == 1`): both axpby=1 and axpby=0, M=1, N=1, M=N=1.
    {
        const cases = [_]struct {
            call: sr.GemvCall,
            name: []const u8,
            is_b_mat: bool,
            tmat: bool,
        }{
            .{ .call = .{ .dtype = .float32, .m = 1, .n = 3, .k = 64, .batch_size = 1, .transpose_a = false, .transpose_b = true, .has_c = true, .alpha = 1, .beta = 1 }, .name = "gemv_float32_bm1_bn1_sm8_sn4_tm1_tn4_nc0_axpby1", .is_b_mat = true, .tmat = false },
            .{ .call = .{ .dtype = .float32, .m = 1, .n = 32, .k = 64, .batch_size = 1, .transpose_a = false, .transpose_b = true, .has_c = true, .alpha = 2.5, .beta = 0.5 }, .name = "gemv_float32_bm1_bn1_sm8_sn4_tm4_tn4_nc0_axpby1", .is_b_mat = true, .tmat = false },
            .{ .call = .{ .dtype = .float32, .m = 1, .n = 16, .k = 512, .batch_size = 1, .transpose_a = false, .transpose_b = true, .has_c = true, .alpha = 1, .beta = 1 }, .name = "gemv_float32_bm1_bn8_sm1_sn32_tm4_tn4_nc0_axpby1", .is_b_mat = true, .tmat = false },
            .{ .call = .{ .dtype = .float32, .m = 1, .n = 32, .k = 128, .batch_size = 1, .transpose_a = false, .transpose_b = true, .has_c = true, .alpha = 1, .beta = 0 }, .name = "gemv_float32_bm4_bn1_sm1_sn32_tm4_tn4_nc0_axpby0", .is_b_mat = true, .tmat = false },
            .{ .call = .{ .dtype = .float32, .m = 1, .n = 4096, .k = 128, .batch_size = 1, .transpose_a = false, .transpose_b = true, .has_c = true, .alpha = 2.5, .beta = 0.5 }, .name = "gemv_float32_bm8_bn1_sm1_sn32_tm4_tn4_nc0_axpby1", .is_b_mat = true, .tmat = false },
            .{ .call = .{ .dtype = .float32, .m = 1, .n = 3, .k = 128, .batch_size = 1, .transpose_a = false, .transpose_b = false, .has_c = true, .alpha = 1, .beta = 1 }, .name = "gemv_t_float32_bm1_bn2_sm8_sn4_tm4_tn1_nc0_axpby1", .is_b_mat = true, .tmat = true },
            .{ .call = .{ .dtype = .float32, .m = 1, .n = 64, .k = 256, .batch_size = 1, .transpose_a = false, .transpose_b = false, .has_c = true, .alpha = 2.5, .beta = 0.5 }, .name = "gemv_t_float32_bm4_bn2_sm8_sn4_tm4_tn4_nc0_axpby1", .is_b_mat = true, .tmat = true },
            .{ .call = .{ .dtype = .float32, .m = 1, .n = 512, .k = 128, .batch_size = 1, .transpose_a = false, .transpose_b = false, .has_c = true, .alpha = 1, .beta = 0 }, .name = "gemv_t_float32_bm1_bn4_sm8_sn4_tm4_tn4_nc0_axpby0", .is_b_mat = true, .tmat = true },
            .{ .call = .{ .dtype = .float32, .m = 1, .n = 2048, .k = 128, .batch_size = 1, .transpose_a = false, .transpose_b = false, .has_c = true, .alpha = 1, .beta = 1 }, .name = "gemv_t_float32_bm1_bn16_sm8_sn4_tm4_tn4_nc0_axpby1", .is_b_mat = true, .tmat = true },
            .{ .call = .{ .dtype = .float32, .m = 32, .n = 1, .k = 128, .batch_size = 1, .transpose_a = false, .transpose_b = false, .has_c = true, .alpha = 2.5, .beta = 0.5 }, .name = "gemv_float32_bm4_bn1_sm1_sn32_tm4_tn4_nc0_axpby1", .is_b_mat = false, .tmat = false },
            .{ .call = .{ .dtype = .float32, .m = 32, .n = 1, .k = 256, .batch_size = 1, .transpose_a = true, .transpose_b = false, .has_c = true, .alpha = 1, .beta = 1 }, .name = "gemv_t_float32_bm4_bn2_sm8_sn4_tm4_tn4_nc0_axpby1", .is_b_mat = false, .tmat = true },
            .{ .call = .{ .dtype = .float32, .m = 1, .n = 1, .k = 256, .batch_size = 1, .transpose_a = false, .transpose_b = false, .has_c = true, .alpha = 2.5, .beta = 0.5 }, .name = "gemv_float32_bm1_bn8_sm1_sn32_tm1_tn4_nc0_axpby1", .is_b_mat = false, .tmat = false },
        };
        for (cases) |tc| {
            const p = sr.routeGemv(tc.call).?;
            try std.testing.expectEqualStrings(tc.name, p.kernel_name.slice());
            try std.testing.expectEqual(tc.is_b_mat, p.is_b_matrix);
            try std.testing.expectEqual(tc.tmat, p.transpose_mat);
            try std.testing.expectEqual(qs.metal_units.MetalStd.metal3_2, qs.metal_units.get(p.unit).metal_std);
        }
    }

    // 3. steel_gemm_fused{,_nax} & steel_gemm_splitk{,_nax} AddMM flags and Metal 3.2 non-NAX invariant.
    {
        const base: sr.MatmulCall = .{
            .dtype = .float32,
            .ldb = 32,
            .m = 32,
            .n = 32,
            .k = 64,
            .batch_size_out = 1,
            .transpose_a = false,
            .transpose_b = false,
            .supports_nax = true,
            .arch_size = 's',
            .has_c = true,
            .alpha = 1.0,
            .beta = 1.0,
        };
        // Fused alpha=1, beta=1 -> use_out_source=true, do_axpby=false.
        const pf_eq = sr.routeMatmul(base).fused_nax;
        try std.testing.expect(pf_eq.use_out_source);
        try std.testing.expect(!pf_eq.do_axpby);

        // Fused alpha=2.5, beta=0.5 -> use_out_source=true, do_axpby=true.
        var c_ax = base;
        c_ax.alpha = 2.5;
        c_ax.beta = 0.5;
        const pf_ax = sr.routeMatmul(c_ax).fused_nax;
        try std.testing.expect(pf_ax.use_out_source);
        try std.testing.expect(pf_ax.do_axpby);

        // Fused alpha=0, beta=1 -> Stock matmul.cpp:249/423 sets use_out_source=false, do_axpby=false.
        var c_a0b1 = base;
        c_a0b1.alpha = 0.0;
        c_a0b1.beta = 1.0;
        const pf_a0b1 = sr.routeMatmul(c_a0b1).fused_nax;
        try std.testing.expect(!pf_a0b1.use_out_source);
        try std.testing.expect(!pf_a0b1.do_axpby);
        var c_a0b1_nn = c_a0b1;
        c_a0b1_nn.supports_nax = false;
        const pf_a0b1_nn = sr.routeMatmul(c_a0b1_nn).fused;
        try std.testing.expect(!pf_a0b1_nn.use_out_source);
        try std.testing.expect(!pf_a0b1_nn.do_axpby);

        // Split-K alpha=1, beta=1 -> do_axpby=true; alpha=1, beta=0 -> do_axpby=false.
        var c_sk = base;
        c_sk.k = 512;
        try std.testing.expect(sr.routeMatmul(c_sk).splitk_nax.do_axpby);
        c_sk.beta = 0.0;
        try std.testing.expect(!sr.routeMatmul(c_sk).splitk_nax.do_axpby);

        // Non-NAX invariant: both fused and splitk (including accum_unit) must be Metal 3.2.
        for ([_]i32{ 64, 512 }) |k_val| {
            var c_nn = base;
            c_nn.supports_nax = false;
            c_nn.k = k_val;
            switch (sr.routeMatmul(c_nn)) {
                .fused => |p| try std.testing.expectEqual(qs.metal_units.MetalStd.metal3_2, qs.metal_units.get(p.unit).metal_std),
                .splitk => |p| {
                    try std.testing.expectEqual(qs.metal_units.MetalStd.metal3_2, qs.metal_units.get(p.unit).metal_std);
                    try std.testing.expectEqual(qs.metal_units.MetalStd.metal3_2, qs.metal_units.get(p.accum_unit).metal_std);
                },
                else => return error.UnexpectedRoute,
            }
        }
    }
}

fn sdpaTestDeviceInfo(name: []const u8, arch: []const u8, nax: bool) qs.backend.DeviceInfo {
    var info: qs.backend.DeviceInfo = .{
        .backend = .metal,
        .matrix_accel = if (nax) .apple_nax else .apple_simdgroup,
    };
    const nlen = @min(name.len, info.name_buf.len);
    @memcpy(info.name_buf[0..nlen], name[0..nlen]);
    info.name_len = nlen;
    const alen = @min(arch.len, info.arch_name_buf.len);
    @memcpy(info.arch_name_buf[0..alen], arch[0..alen]);
    info.arch_name_len = alen;
    info.observation.setName(name);
    info.observation.setArchName(arch);
    return info;
}

test "mlx_sdpa_stock (#1302, #1345): single-owner stockSdpaChoice + plan + full branch matrix" {
    const stock = qs.mlx_sdpa_stock;
    const Plan = stock.StockSdpaPlan;

    // 1. visible_keys (`scaled_dot_product_attention.cpp:712-718`, owned by `mlx_sdpa_stock.stockVisibleKeys`)
    try std.testing.expectEqual(@as(u32, 4096), stock.stockVisibleKeys(4096, 1, -1, false));
    try std.testing.expectEqual(@as(u32, 512), stock.stockVisibleKeys(4096, 1, 256, false));
    try std.testing.expectEqual(@as(u32, 259), stock.stockVisibleKeys(4096, 4, 256, true));
    try std.testing.expectEqual(@as(u32, 515), stock.stockVisibleKeys(4096, 4, 256, false));

    const m5_max = sdpaTestDeviceInfo("Apple M5 Max", "applegpu_g17s", true);
    const m5_base = sdpaTestDeviceInfo("Apple M5", "applegpu_g17g", true);
    const m4_max = sdpaTestDeviceInfo("Apple M4 Max", "applegpu_g16s", false);
    const m3_ultra = sdpaTestDeviceInfo("Apple M3 Ultra", "applegpu_g15d", false);
    const pv_gpu = sdpaTestDeviceInfo("Apple Paravirtual device", "", false);

    // 2. 2-pass blocks (single owner `mlx_sdpa_stock.stockSdpa2PassBlocks`)
    try std.testing.expectEqual(@as(u32, 64), stock.stockSdpa2PassBlocks('s', 4, 1, 4099, -1, false));
    try std.testing.expectEqual(@as(u32, 128), stock.stockSdpa2PassBlocks('s', 5, 1, 4099, -1, false));
    try std.testing.expectEqual(@as(u32, 64), stock.stockSdpa2PassBlocks('g', 4, 3, 4099, -1, false));
    try std.testing.expectEqual(@as(u32, 32), stock.stockSdpa2PassBlocks('g', 2, 1, 4099, -1, false));
    try std.testing.expectEqual(@as(u32, 128), stock.stockSdpa2PassBlocks('d', 3, 1, 4096, -1, true));
    try std.testing.expectEqual(@as(u32, 128), stock.stockSdpa2PassBlocks('d', 7, 1, 4096, -1, true));
    try std.testing.expectEqual(@as(u32, 512), stock.stockSdpa2PassBlocks('d', 7, 1, 16384, -1, true));
    try std.testing.expectEqual(@as(u32, 512), stock.stockSdpa2PassBlocks('d', 8, 1, 16384, -1, true));

    const base_shape: stock.StockSdpaShape = .{
        .B = 1,
        .H = 24,
        .kvH = 8,
        .qL = 1,
        .kL = 512,
        .D = 128,
        .V_D = 128,
        .dtype = .float16,
    };

    // 3. Llama 3.2 1-pass & 2-pass
    {
        const p = stock.plan(m5_max, base_shape, .{ .is_causal = true });
        try std.testing.expectEqual(std.meta.Tag(Plan).vector_1pass, std.meta.activeTag(p));
        try std.testing.expect(!p.vector_1pass.csl);
    }
    {
        var sh = base_shape;
        sh.kL = 4099;
        const p = stock.plan(m5_max, sh, .{ .is_causal = true });
        try std.testing.expectEqual(std.meta.Tag(Plan).vector_2pass, std.meta.activeTag(p));
        try std.testing.expectEqual(@as(u32, 64), p.vector_2pass.blocks);
    }
    // 4. Windowed SK=4096, w=256 -> visibleKeys=512 < 1024 -> 1-pass!
    {
        var sh = base_shape;
        sh.H = 2;
        sh.kvH = 2;
        sh.kL = 4096;
        const p = stock.plan(m5_max, sh, .{ .window_size = 256 });
        try std.testing.expectEqual(std.meta.Tag(Plan).vector_1pass, std.meta.activeTag(p));
    }
    // 5. Paravirtual (arch_gen=0 < 15 -> max_vector_rows=8) SQ=3, gqa=4 -> rows=12 > 8 -> split_steel!
    //    Whereas SQ=2, gqa=4 -> rows=8 <= 8 -> vector_2pass with blocks=64 and csl=true!
    {
        var sh = base_shape;
        sh.H = 8;
        sh.kvH = 2;
        sh.qL = 3;
        sh.kL = 4099;
        const p_split = stock.plan(pv_gpu, sh, .{ .is_causal = true });
        try std.testing.expectEqual(std.meta.Tag(Plan).split_steel, std.meta.activeTag(p_split));

        sh.qL = 2;
        const p_vec2 = stock.plan(pv_gpu, sh, .{ .is_causal = true });
        try std.testing.expectEqual(std.meta.Tag(Plan).vector_2pass, std.meta.activeTag(p_vec2));
        try std.testing.expectEqual(@as(u32, 64), p_vec2.vector_2pass.blocks);
        try std.testing.expect(p_vec2.vector_2pass.csl);
    }
    // 6. Split NAX on M5, split Steel on non-NAX M4 HKV>1, unfused on non-NAX HKV==1
    {
        var sh = base_shape;
        sh.H = 16;
        sh.kvH = 2;
        sh.qL = 6;
        sh.kL = 256;
        try std.testing.expectEqual(std.meta.Tag(Plan).split_nax, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_causal = true })));
        try std.testing.expectEqual(std.meta.Tag(Plan).split_steel, std.meta.activeTag(stock.plan(m4_max, sh, .{ .is_causal = true })));
        sh.H = 8;
        sh.kvH = 1;
        try std.testing.expectEqual(std.meta.Tag(Plan).unfused, std.meta.activeTag(stock.plan(m4_max, sh, .{ .is_causal = true })));
    }
    // 7. Sinks with SQ*gqa > 32 -> unfused (never vector!)
    {
        var sh = base_shape;
        sh.H = 16;
        sh.kvH = 2;
        sh.qL = 6;
        sh.kL = 64;
        try std.testing.expectEqual(std.meta.Tag(Plan).unfused, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_causal = true, .has_sinks = true })));
    }
    // 8. Masked prefill SQ=16 -> full_nax on M5, full_steel on non-NAX
    {
        var sh = base_shape;
        sh.qL = 16;
        sh.kL = 64;
        try std.testing.expectEqual(std.meta.Tag(Plan).full_nax, std.meta.activeTag(stock.plan(m5_max, sh, .{ .has_arr_mask = true })));
        try std.testing.expectEqual(std.meta.Tag(Plan).full_steel, std.meta.activeTag(stock.plan(m4_max, sh, .{ .has_arr_mask = true })));
    }
    // 9. D=72 prefill -> full_steel even on NAX; D=192 -> unfused; D=256 f16 SQ=512 BH=8 -> full_nax, f32 SQ=512 -> unfused, f32 SQ=1024 -> full_nax
    {
        var sh = base_shape;
        sh.qL = 41;
        sh.kL = 67;
        sh.D = 72;
        sh.V_D = 72;
        try std.testing.expectEqual(std.meta.Tag(Plan).full_steel, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_causal = true })));
        sh.D = 192;
        sh.V_D = 192;
        try std.testing.expectEqual(std.meta.Tag(Plan).unfused, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_causal = true })));
        sh.D = 256;
        sh.V_D = 256;
        sh.H = 8;
        sh.kvH = 2;
        sh.qL = 512;
        sh.kL = 512;
        try std.testing.expectEqual(std.meta.Tag(Plan).full_nax, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_causal = true })));
        sh.dtype = .float32;
        try std.testing.expectEqual(std.meta.Tag(Plan).unfused, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_causal = true })));
        sh.qL = 1024;
        sh.kL = 1024;
        try std.testing.expectEqual(std.meta.Tag(Plan).full_nax, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_causal = true })));
    }
    // 10. force_fused with SQ > SK causal -> refuse_force_fused; CPU stream -> unfused (or refuse_force_fused)
    {
        var sh = base_shape;
        sh.qL = 32;
        sh.kL = 16;
        try std.testing.expectEqual(std.meta.Tag(Plan).refuse_force_fused, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_causal = true, .force_fused = true })));
        sh.qL = 16;
        sh.kL = 16;
        try std.testing.expectEqual(std.meta.Tag(Plan).unfused, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_gpu_stream = false })));
        try std.testing.expectEqual(std.meta.Tag(Plan).refuse_force_fused, std.meta.activeTag(stock.plan(m5_max, sh, .{ .force_fused = true, .is_gpu_stream = false })));
    }
    // 11. pad96 (f16/bf16 D=72/80 qL=kL=512 non-causal on NAX) -> .full_nax_pad96 (#1468 Row 5).
    {
        stock.resetSdpaStockUnavailableCounts();
        var sh = base_shape;
        sh.H = 8;
        sh.kvH = 8;
        sh.qL = 512;
        sh.kL = 512;
        sh.D = 80;
        sh.V_D = 80;
        sh.dtype = .float16;
        try std.testing.expectEqual(std.meta.Tag(Plan).full_nax_pad96, std.meta.activeTag(stock.plan(m5_max, sh, .{})));
        sh.D = 72;
        sh.V_D = 72;
        sh.dtype = .bfloat16;
        try std.testing.expectEqual(std.meta.Tag(Plan).full_nax_pad96, std.meta.activeTag(stock.plan(m5_max, sh, .{})));
        try std.testing.expectEqual(@as(u64, 0), stock.sdpaStockUnavailableCount(.full_nax_pad96));
    }
    // 12. Asymmetric (96, 64) and (192, 128) head sizes (#1468 Row 5).
    {
        var sh = base_shape;
        sh.H = 8;
        sh.kvH = 4;
        sh.qL = 1;
        sh.kL = 128;
        sh.D = 192;
        sh.V_D = 128;
        sh.dtype = .bfloat16;
        try std.testing.expectEqual(std.meta.Tag(Plan).vector_1pass, std.meta.activeTag(stock.plan(m5_max, sh, .{})));
        sh.kL = 2048;
        try std.testing.expectEqual(std.meta.Tag(Plan).vector_2pass, std.meta.activeTag(stock.plan(m5_max, sh, .{})));
        sh.D = 96;
        sh.V_D = 64;
        sh.qL = 32;
        sh.kL = 64;
        try std.testing.expectEqual(std.meta.Tag(Plan).full_nax, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_causal = true })));
        try std.testing.expectEqual(std.meta.Tag(Plan).full_steel, std.meta.activeTag(stock.plan(m4_max, sh, .{ .is_causal = true })));
    }
    // 13. Exhaustive Cartesian branch matrix: single-pass `plan` MUST agree 1:1 with Stock MLX
    //     Layer-1 (`forceFusedRefusalReason` + `stockSdpaChoice`) across every device, dtype,
    //     head dim pair, GQA ratio, qL, kL, mask/causal/sinks/window/force_fused/tf32 combination.
    {
        const devs = [_]qs.device.DeviceInfo{ m5_max, m5_base, m4_max, m3_ultra, pv_gpu };
        const dts = [_]qs.DType{ .float16, .bfloat16, .float32 };
        const dims = [_][2]u32{
            .{ 32, 32 },   .{ 64, 64 },   .{ 72, 72 },   .{ 80, 80 },
            .{ 96, 96 },   .{ 96, 64 },   .{ 128, 128 }, .{ 192, 192 },
            .{ 192, 128 }, .{ 256, 256 }, .{ 512, 512 },
        };
        const heads = [_][2]u32{ .{ 4, 4 }, .{ 8, 2 }, .{ 16, 2 }, .{ 8, 1 } };
        const q_lens = [_]u32{ 1, 2, 6, 12, 512, 1024, 2048 };
        const k_lens = [_]u32{ 8, 64, 128, 512, 1024, 2048, 8192 };
        const mode_opts = [_]struct { causal: bool, mask: bool, sinks: bool, win: i32, ff: bool, tf32: bool }{
            .{ .causal = false, .mask = false, .sinks = false, .win = -1, .ff = false, .tf32 = true },
            .{ .causal = true, .mask = false, .sinks = false, .win = -1, .ff = false, .tf32 = true },
            .{ .causal = false, .mask = true, .sinks = false, .win = -1, .ff = false, .tf32 = true },
            .{ .causal = true, .mask = false, .sinks = true, .win = -1, .ff = false, .tf32 = true },
            .{ .causal = true, .mask = false, .sinks = false, .win = 256, .ff = false, .tf32 = true },
            .{ .causal = true, .mask = false, .sinks = false, .win = -1, .ff = true, .tf32 = true },
            .{ .causal = true, .mask = false, .sinks = false, .win = -1, .ff = false, .tf32 = false },
        };
        for (devs) |dev_i| {
            for (dts) |dt| {
                for (dims) |dm| {
                    for (heads) |hd| {
                        for (q_lens) |ql| {
                            for (k_lens) |kl| {
                                const sh: stock.StockSdpaShape = .{
                                    .B = 1,
                                    .H = hd[0],
                                    .kvH = hd[1],
                                    .qL = ql,
                                    .kL = kl,
                                    .D = dm[0],
                                    .V_D = dm[1],
                                    .dtype = dt,
                                };
                                for (mode_opts) |mo| {
                                    const p = stock.plan(dev_i, sh, .{
                                        .is_causal = mo.causal,
                                        .has_arr_mask = mo.mask,
                                        .has_sinks = mo.sinks,
                                        .window_size = mo.win,
                                        .force_fused = mo.ff,
                                        .enable_tf32 = mo.tf32,
                                        .is_gpu_stream = true,
                                    });
                                    const has_mask = mo.causal or mo.mask;
                                    if (mo.ff) {
                                        if (stock.forceFusedRefusalReason(dev_i, sh, has_mask, mo.mask, mo.causal, mo.sinks, mo.win, false, mo.tf32)) |reason| {
                                            try std.testing.expectEqual(std.meta.Tag(Plan).refuse_force_fused, std.meta.activeTag(p));
                                            try std.testing.expectEqualStrings(reason, p.refuse_force_fused);
                                            continue;
                                        }
                                    }
                                    const ch = stock.stockSdpaChoice(dev_i, sh, has_mask, mo.mask, mo.causal, mo.sinks, mo.win, false, mo.ff, mo.tf32);
                                    switch (ch) {
                                        .unfused => try std.testing.expectEqual(std.meta.Tag(Plan).unfused, std.meta.activeTag(p)),
                                        .split_nax => try std.testing.expect(std.meta.activeTag(p) == .split_nax or (std.meta.activeTag(p) == .unavailable and p.unavailable == .split_nax)),
                                        .split_metal => try std.testing.expect(std.meta.activeTag(p) == .split_steel or (std.meta.activeTag(p) == .unavailable and p.unavailable == .split_metal)),
                                        .vector_2pass => try std.testing.expect(std.meta.activeTag(p) == .vector_2pass or (std.meta.activeTag(p) == .unavailable and p.unavailable == .vector_2pass)),
                                        .vector => try std.testing.expect(std.meta.activeTag(p) == .vector_1pass or (std.meta.activeTag(p) == .unavailable and p.unavailable == .vector)),
                                        .full_nax => try std.testing.expect(std.meta.activeTag(p) == .full_nax or (std.meta.activeTag(p) == .unavailable and p.unavailable == .full_nax)),
                                        .full_steel => try std.testing.expect(std.meta.activeTag(p) == .full_steel or (std.meta.activeTag(p) == .unavailable and p.unavailable == .full_steel)),
                                        .full_blocked_d512 => try std.testing.expect(std.meta.activeTag(p) == .full_blocked_d512 or (std.meta.activeTag(p) == .unavailable and p.unavailable == .full_blocked_d512)),
                                        .full_nax_pad96 => try std.testing.expect(std.meta.activeTag(p) == .full_nax_pad96 or (std.meta.activeTag(p) == .unavailable and p.unavailable == .full_nax_pad96)),
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

test "stock_reduce (#1362): Stock MLX v0.33.0 reduction decision & kernel mapping contract" {
    const sr = qs.mlx.stock_reduce;

    // Helper to build a contiguous ArrayMeta
    const makeContig = struct {
        fn f(shape_in: []const i32, dt: qs.DType) sr.ArrayMeta {
            var shape: [sr.MAX_DIMS]i32 = @splat(0);
            var strides: [sr.MAX_DIMS]i64 = @splat(0);
            var size: u64 = 1;
            var stride: i64 = 1;
            var i: usize = shape_in.len;
            while (i > 0) {
                i -= 1;
                shape[i] = shape_in[i];
                strides[i] = stride;
                size *= @intCast(shape_in[i]);
                stride *= shape_in[i];
            }
            const elem_bytes: u64 = dt.byteSize();
            return .{
                .ndim = shape_in.len,
                .shape = shape,
                .strides = strides,
                .size = size,
                .data_size = size,
                .nbytes = size * elem_bytes,
                .dtype = dt,
                .contiguous = true,
                .row_contiguous = true,
            };
        }
    }.f;

    // 1. get_kernel_reduce_ndim branches (mlx/backend/metal/reduce.cpp:212-220)
    try std.testing.expectEqual(@as(u32, 1), sr.get_kernel_reduce_ndim(0));
    try std.testing.expectEqual(@as(u32, 1), sr.get_kernel_reduce_ndim(1));
    try std.testing.expectEqual(@as(u32, 2), sr.get_kernel_reduce_ndim(2));
    try std.testing.expectEqual(@as(u32, 5), sr.get_kernel_reduce_ndim(3));
    try std.testing.expectEqual(@as(u32, 5), sr.get_kernel_reduce_ndim(6));

    // 2. threadgroup_size_from_row_size branches (mlx/backend/metal/reduce.cpp:222-238)
    try std.testing.expectEqual(@as(u32, 32), sr.threadgroup_size_from_row_size(65));
    try std.testing.expectEqual(@as(u32, 32), sr.threadgroup_size_from_row_size(512));
    try std.testing.expectEqual(@as(u32, 128), sr.threadgroup_size_from_row_size(513));
    try std.testing.expectEqual(@as(u32, 128), sr.threadgroup_size_from_row_size(1024));
    try std.testing.expectEqual(@as(u32, 288), sr.threadgroup_size_from_row_size(1025));
    try std.testing.expectEqual(@as(u32, 1024), sr.threadgroup_size_from_row_size(4096));
    try std.testing.expectEqual(@as(u32, 1024), sr.threadgroup_size_from_row_size(100000));

    // 3. remap_reduce_types + effectiveOp + outputDType branches (mlx/backend/metal/reduce.cpp:248-302, 980-999)
    try std.testing.expectEqual(sr.ReduceOp.and_, sr.ReduceOp.min.effectiveOp(.bool_));
    try std.testing.expectEqual(sr.ReduceOp.or_, sr.ReduceOp.max.effectiveOp(.bool_));
    try std.testing.expectEqual(sr.ReduceOp.min, sr.ReduceOp.min.effectiveOp(.float16));
    try std.testing.expectEqual(qs.DType.int32, sr.ReduceOp.sum.outputDType(.bool_));
    try std.testing.expectEqual(qs.DType.int32, sr.ReduceOp.prod.outputDType(.int8));
    try std.testing.expectEqual(qs.DType.uint32, sr.ReduceOp.prod.outputDType(.uint16));
    try std.testing.expectEqual(qs.DType.int64, sr.ReduceOp.sum.outputDType(.int64));
    try std.testing.expectEqual(qs.DType.uint64, sr.ReduceOp.prod.outputDType(.uint64));
    try std.testing.expectEqual(qs.DType.float16, sr.ReduceOp.sum.outputDType(.float16));

    const rm_bool_sum = sr.remap_reduce_types(.bool_, .sum);
    try std.testing.expectEqual(qs.DType.int8, rm_bool_sum.in_type);
    try std.testing.expectEqual(qs.DType.int32, rm_bool_sum.out_type);
    const rm_u16_and = sr.remap_reduce_types(.uint16, .and_);
    try std.testing.expectEqual(qs.DType.int16, rm_u16_and.in_type);
    try std.testing.expectEqual(qs.DType.bool_, rm_u16_and.out_type);
    const rm_u64_or = sr.remap_reduce_types(.uint64, .or_);
    try std.testing.expectEqual(qs.DType.int64, rm_u64_or.in_type);
    try std.testing.expectEqual(qs.DType.bool_, rm_u64_or.out_type);
    const rm_f16_max = sr.remap_reduce_types(.float16, .max);
    try std.testing.expectEqual(qs.DType.float16, rm_f16_max.in_type);
    try std.testing.expectEqual(qs.DType.float16, rm_f16_max.out_type);

    // 4. get_reduction_plan all 6 ReductionPlanType branches (mlx/backend/common/reduce.cpp:29-154)
    {
        // ContiguousAllReduce
        const m_all = makeContig(&.{ 4, 8 }, .float32);
        const p_all = sr.get_reduction_plan(m_all, &.{ 0, 1 });
        try std.testing.expectEqual(sr.ReductionPlanType.ContiguousAllReduce, p_all.plan_type);

        // ContiguousReduce (row-contiguous, last reduced stride == 1)
        const m_row = makeContig(&.{ 4, 137 }, .bfloat16);
        const p_row = sr.get_reduction_plan(m_row, &.{1});
        try std.testing.expectEqual(sr.ReductionPlanType.ContiguousReduce, p_row.plan_type);
        try std.testing.expectEqual(@as(usize, 1), p_row.dims.len);
        try std.testing.expectEqual(@as(i32, 137), p_row.dims.shape[0]);

        // ContiguousStridedReduce (row-contiguous, last reduced stride > 1)
        const m_col = makeContig(&.{ 2, 300, 5 }, .float16);
        const p_col = sr.get_reduction_plan(m_col, &.{1});
        try std.testing.expectEqual(sr.ReductionPlanType.ContiguousStridedReduce, p_col.plan_type);
        try std.testing.expectEqual(@as(i64, 5), p_col.dims.strides[0]);

        // GeneralContiguousReduce (non-row-contiguous view where reduced axis has stride 1)
        var m_gc = makeContig(&.{ 3, 7, 70 }, .bfloat16);
        m_gc.shape[1] = 70;
        m_gc.shape[2] = 7;
        m_gc.strides[1] = 1;
        m_gc.strides[2] = 70;
        m_gc.row_contiguous = false;
        const p_gc = sr.get_reduction_plan(m_gc, &.{1});
        try std.testing.expectEqual(sr.ReductionPlanType.GeneralContiguousReduce, p_gc.plan_type);

        // GeneralStridedReduce (transposed [7, 5, 9] with strides [9, 63, 1], reduce axis 0 -> stride 9 > 1, tail contig)
        var m_gs = makeContig(&.{ 5, 7, 9 }, .float16);
        m_gs.shape[0] = 7;
        m_gs.shape[1] = 5;
        m_gs.strides[0] = 9;
        m_gs.strides[1] = 63;
        m_gs.row_contiguous = false;
        const p_gs = sr.get_reduction_plan(m_gs, &.{0});
        try std.testing.expectEqual(sr.ReductionPlanType.GeneralStridedReduce, p_gs.plan_type);

        // GeneralReduce (non-contiguous strided slice with non-unit inner stride -> forces copy)
        var m_gr = makeContig(&.{ 8, 6 }, .float32);
        m_gr.strides[0] = 2;
        m_gr.strides[1] = 24;
        m_gr.contiguous = false;
        m_gr.row_contiguous = false;
        const p_gr = sr.get_reduction_plan(m_gr, &.{0});
        try std.testing.expectEqual(sr.ReductionPlanType.GeneralReduce, p_gr.plan_type);
    }

    // 5. decideReduce all 10 ReduceStrategy branches + exact Stock MLX kernel names (formatKernelName)
    var name_buf: [96]u8 = undefined;
    {
        // init_only (empty input)
        const m_empty = makeContig(&.{ 2, 0, 3 }, .float16);
        const d_init = sr.decideReduce(.prod, m_empty, 6, &.{1}, .{ .plan_type = .ContiguousStridedReduce });
        try std.testing.expectEqual(sr.ReduceStrategy.init_only, d_init.strategy);
        try std.testing.expectEqualStrings("init_reduce_prodfloat16", sr.formatKernelName(&name_buf, d_init.strategy, d_init.op, d_init.out_type, d_init.large, d_init.kernel_ndim));

        // all_1pass (<= 4096)
        const m_a1 = makeContig(&.{4096}, .bfloat16);
        const d_a1 = sr.decideReduce(.sum, m_a1, 1, &.{0}, sr.get_reduction_plan(m_a1, &.{0}));
        try std.testing.expectEqual(sr.ReduceStrategy.all_1pass, d_a1.strategy);
        try std.testing.expectEqualStrings("all_reduce_sumbfloat16", sr.formatKernelName(&name_buf, d_a1.strategy, d_a1.op, d_a1.in_type, d_a1.large, d_a1.kernel_ndim));

        // all_2pass <= 64 MiB (128 blocks, tg2=32) and > 64 MiB (4096 blocks, tg2=1024)
        const m_a2s = makeContig(&.{5000}, .float32);
        const d_a2s = sr.decideReduce(.prod, m_a2s, 1, &.{0}, sr.get_reduction_plan(m_a2s, &.{0}));
        try std.testing.expectEqual(sr.ReduceStrategy.all_2pass, d_a2s.strategy);
        try std.testing.expectEqual(@as(u64, 128), d_a2s.outer_blocks);
        try std.testing.expectEqual(@as(u32, 32), d_a2s.all_2pass_tg2);

        const m_a2b = makeContig(&.{(1 << 24) + 1}, .float32);
        const d_a2b = sr.decideReduce(.sum, m_a2b, 1, &.{0}, sr.get_reduction_plan(m_a2b, &.{0}));
        try std.testing.expectEqual(sr.ReduceStrategy.all_2pass, d_a2b.strategy);
        try std.testing.expectEqual(@as(u64, 4096), d_a2b.outer_blocks);
        try std.testing.expectEqual(@as(u32, 1024), d_a2b.all_2pass_tg2);

        // row_small (row_size <= 64)
        const m_rs = makeContig(&.{ 3, 64 }, .float16);
        const d_rs = sr.decideReduce(.sum, m_rs, 3, &.{1}, sr.get_reduction_plan(m_rs, &.{1}));
        try std.testing.expectEqual(sr.ReduceStrategy.row_small, d_rs.strategy);
        try std.testing.expectEqualStrings("row_reduce_small_1_reduce_sumfloat16", sr.formatKernelName(&name_buf, d_rs.strategy, d_rs.op, d_rs.in_type, d_rs.large, d_rs.kernel_ndim));

        // row_simple (ContiguousReduce, red.len==0, rows >= 32, row_size > 64)
        const m_rsim = makeContig(&.{ 32, 137 }, .bfloat16);
        const d_rsim = sr.decideReduce(.max, m_rsim, 32, &.{1}, sr.get_reduction_plan(m_rsim, &.{1}));
        try std.testing.expectEqual(sr.ReduceStrategy.row_simple, d_rsim.strategy);
        try std.testing.expectEqualStrings("row_reduce_simple_maxbfloat16", sr.formatKernelName(&name_buf, d_rsim.strategy, d_rsim.op, d_rsim.in_type, d_rsim.large, d_rsim.kernel_ndim));

        // row_looped (rows < 32 or non-row reductions)
        const m_rloop = makeContig(&.{ 12, 137 }, .float32);
        const d_rloop = sr.decideReduce(.sum, m_rloop, 12, &.{1}, sr.get_reduction_plan(m_rloop, &.{1}));
        try std.testing.expectEqual(sr.ReduceStrategy.row_looped, d_rloop.strategy);
        try std.testing.expectEqualStrings("row_reduce_looped_1_reduce_sumfloat32", sr.formatKernelName(&name_buf, d_rloop.strategy, d_rloop.op, d_rloop.in_type, d_rloop.large, d_rloop.kernel_ndim));

        // col_small (total < 32)
        const m_cs = makeContig(&.{ 2, 13, 5 }, .bfloat16);
        const d_cs = sr.decideReduce(.min, m_cs, 10, &.{1}, sr.get_reduction_plan(m_cs, &.{1}));
        try std.testing.expectEqual(sr.ReduceStrategy.col_small, d_cs.strategy);
        try std.testing.expectEqualStrings("col_reduce_small_1_reduce_minbfloat16", sr.formatKernelName(&name_buf, d_cs.strategy, d_cs.op, d_cs.in_type, d_cs.large, d_cs.kernel_ndim));

        // col_longcolumn (reduction_stride < 32 && total >= 1024; 32 vs 128 blocks at 32768)
        const m_cl1 = makeContig(&.{ 2, 1024, 5 }, .float16);
        const d_cl1 = sr.decideReduce(.sum, m_cl1, 10, &.{1}, sr.get_reduction_plan(m_cl1, &.{1}));
        try std.testing.expectEqual(sr.ReduceStrategy.col_longcolumn, d_cl1.strategy);
        try std.testing.expectEqual(@as(u64, 32), d_cl1.outer_blocks);
        try std.testing.expectEqualStrings("col_reduce_longcolumn_1_reduce_sumfloat16", sr.formatKernelName(&name_buf, d_cl1.strategy, d_cl1.op, d_cl1.in_type, d_cl1.large, d_cl1.kernel_ndim));

        const m_cl2 = makeContig(&.{ 1, 32768, 2 }, .float16);
        const d_cl2 = sr.decideReduce(.sum, m_cl2, 2, &.{1}, sr.get_reduction_plan(m_cl2, &.{1}));
        try std.testing.expectEqual(sr.ReduceStrategy.col_longcolumn, d_cl2.strategy);
        try std.testing.expectEqual(@as(u64, 128), d_cl2.outer_blocks);

        // col_2pass (total > 256 && out_size / 32 < 1024)
        const m_c2p = makeContig(&.{ 2, 300, 37 }, .float32);
        const d_c2p = sr.decideReduce(.sum, m_c2p, 74, &.{1}, sr.get_reduction_plan(m_c2p, &.{1}));
        try std.testing.expectEqual(sr.ReduceStrategy.col_2pass, d_c2p.strategy);
        try std.testing.expectEqual(@as(u64, 32), d_c2p.outer_blocks);
        try std.testing.expectEqualStrings("col_reduce_2pass_1_32_32_reduce_sumfloat32", sr.formatKernelName(&name_buf, d_c2p.strategy, d_c2p.op, d_c2p.in_type, d_c2p.large, d_c2p.kernel_ndim));

        // col_looped (32 <= total <= 256 or large out_size)
        const m_cloop = makeContig(&.{ 2, 137, 5 }, .bool_);
        const d_cloop = sr.decideReduce(.and_, m_cloop, 10, &.{1}, sr.get_reduction_plan(m_cloop, &.{1}));
        try std.testing.expectEqual(sr.ReduceStrategy.col_looped, d_cloop.strategy);
        try std.testing.expectEqualStrings("col_reduce_looped_1_32_32_reduce_andbool_", sr.formatKernelName(&name_buf, d_cloop.strategy, d_cloop.op, d_cloop.in_type, d_cloop.large, d_cloop.kernel_ndim));
    }
}

test "stock_ternary (#1369): Select picks MLX 0.33.0's kernel, layout and grid" {
    const st = qs.mlx.stock_ternary;
    const Op = st.Operand;
    const scalar = Op{ .strides = @splat(0), .layout = .{ .data_size = 1, .contiguous = true, .row_contiguous = false, .col_contiguous = false } };
    const opOf = struct {
        fn go(strides: []const i64, data_size: u64, row: bool, col: bool) Op {
            var o: Op = .{ .strides = @splat(0), .layout = .{ .data_size = data_size, .contiguous = row or col, .row_contiguous = row, .col_contiguous = col } };
            @memcpy(o.strides[0..strides.len], strides);
            return o;
        }
    }.go;
    const row = opOf(&.{ 13, 1 }, 65, true, false);
    const col = opOf(&.{ 1, 5 }, 65, false, true);
    const sh = [_]i32{ 5, 13 };
    const big = opOf(&.{1}, 70001, true, true);
    const huge: u64 = (1 << 31) + 8;
    const huge_op = opOf(&.{ 1 << 30, 1 }, huge, true, false);
    // A gap in memory past INT32_MAX elements selects the 64-bit index kernels.
    const wide = opOf(&.{ huge / 4, 1 }, huge, false, false);
    const Case = struct { name: []const u8, dt: qs.DType, shape: []const i32, a: Op, b: Op, c: Op, like_b: bool, elems: u64 };
    for ([_]Case{
        .{ .name = "v_Selectfloat32", .dt = .float32, .shape = &sh, .a = row, .b = row, .c = row, .like_b = true, .elems = 65 },
        .{ .name = "v_Selectfloat32", .dt = .float32, .shape = &sh, .a = col, .b = col, .c = col, .like_b = true, .elems = 65 },
        .{ .name = "v_Selectbool_", .dt = .bool_, .shape = &sh, .a = scalar, .b = scalar, .c = scalar, .like_b = true, .elems = 1 },
        .{ .name = "vn_Selectbfloat16", .dt = .bfloat16, .shape = &.{70001}, .a = big, .b = big, .c = big, .like_b = true, .elems = 70001 },
        .{ .name = "v_Selectint64", .dt = .int64, .shape = &.{70001}, .a = big, .b = big, .c = big, .like_b = true, .elems = 70001 },
        .{ .name = "svn_Selectuint8", .dt = .uint8, .shape = &.{70001}, .a = big, .b = scalar, .c = big, .like_b = false, .elems = 70001 },
        .{ .name = "vs_Selectint16", .dt = .int16, .shape = &sh, .a = row, .b = row, .c = scalar, .like_b = false, .elems = 65 },
        .{ .name = "v2_Selectint8", .dt = .int8, .shape = &.{ 2, 1 << 30 }, .a = huge_op, .b = huge_op, .c = huge_op, .like_b = true, .elems = huge },
        // Two scalar values and a dense condition: neither value is row_contiguous, so stock goes general.
        .{ .name = "g1_Selectfloat16", .dt = .float16, .shape = &sh, .a = row, .b = scalar, .c = scalar, .like_b = false, .elems = 65 },
        .{ .name = "g2_Selectuint32", .dt = .uint32, .shape = &sh, .a = row, .b = col, .c = row, .like_b = false, .elems = 65 },
        .{ .name = "g2large_Selectuint32", .dt = .uint32, .shape = &sh, .a = row, .b = wide, .c = row, .like_b = false, .elems = 65 },
    }) |c| {
        const d = st.decideSelect(c.dt, c.shape, c.a, c.b, c.c);
        try std.testing.expectEqualStrings(c.name, d.name.sliceZ());
        try std.testing.expectEqual(c.like_b, d.out_like_b);
        try std.testing.expectEqual(c.elems, d.out_data_size);
    }
    // Four dims that do not collapse.
    const s4 = [_]i32{ 3, 4, 5, 7 };
    const d4 = st.decideSelect(.float32, &s4, opOf(&.{ 35, 0, 7, 1 }, 105, false, false), opOf(&.{ 0, 5, 1, 0 }, 20, false, false), opOf(&.{ 28, 7, 0, 1 }, 84, false, false));
    try std.testing.expectEqualStrings("gn2_Selectfloat32", d4.name.sliceZ());
    try std.testing.expectEqual(@as(usize, 4), d4.collapsed.ndim);
}

test "stock_binary_two, logsumexp, searchsorted, cross_entropy, random (#1369): kernel names" {
    const st = qs.mlx.stock_binary_two;
    const flags = struct {
        fn go(strides: []const i64, data_size: u64, contiguous: bool, row: bool, col: bool) st.Operand {
            var o: st.Operand = .{ .strides = @splat(0), .layout = .{ .data_size = data_size, .contiguous = contiguous, .row_contiguous = row, .col_contiguous = col } };
            @memcpy(o.strides[0..strides.len], strides);
            return o;
        }
    }.go;
    const scalar = flags(&.{ 0, 0 }, 1, true, false, false);
    const row = flags(&.{ 13, 1 }, 65, true, true, false);
    const col = flags(&.{ 1, 5 }, 65, true, false, true);
    // Gapless, but neither row- nor column-major, as a permuted 3-D array is.
    const perm = flags(&.{ 1, 5 }, 65, true, false, false);
    const sh = [_]i32{ 5, 13 };
    const Case = struct { name: []const u8, dt: qs.DType, a: st.Operand, b: st.Operand, out: qs.mlx.stock_binary.OutputLayoutFrom };
    for ([_]Case{
        .{ .name = "ss_DivModfloat32", .dt = .float32, .a = scalar, .b = scalar, .out = .a },
        .{ .name = "sv_DivModint8", .dt = .int8, .a = scalar, .b = perm, .out = .b },
        .{ .name = "vs_DivModuint16", .dt = .uint16, .a = perm, .b = scalar, .out = .a },
        .{ .name = "vv_DivModbfloat16", .dt = .bfloat16, .a = col, .b = col, .out = .a },
        .{ .name = "g2_DivModint64", .dt = .int64, .a = row, .b = col, .out = .row_contiguous },
    }) |c| {
        const d = st.decideDivMod(c.dt, &sh, c.a, c.b);
        try std.testing.expectEqualStrings(c.name, d.name.sliceZ());
        try std.testing.expectEqual(c.out, qs.mlx.stock_binary.outputLayoutFrom(d.bopt));
    }
    const big = flags(&.{1}, 70001, true, true, true);
    try std.testing.expectEqualStrings("vvn_DivModfloat16", st.decideDivMod(.float16, &.{70001}, big, big).name.sliceZ());
    try std.testing.expectEqualStrings("vv_DivModuint64", st.decideDivMod(.uint64, &.{70001}, big, big).name.sliceZ());

    try std.testing.expectEqualStrings("block_logsumexp_float16", qs.mlx.stock_logsumexp.kernelName(.float16, 4096).sliceZ());
    try std.testing.expectEqualStrings("looped_logsumexp_bfloat16", qs.mlx.stock_logsumexp.kernelName(.bfloat16, 4097).sliceZ());
    try std.testing.expectEqualStrings("searchsorted_bool__right", qs.mlx.stock_searchsorted.kernelName(.bool_, true).sliceZ());
    try std.testing.expectEqualStrings("cross_entropy_float32", qs.mlx.stock_cross_entropy.kernelName(.float32).sliceZ());
    try std.testing.expectEqualStrings("arangeuint8", qs.mlx.stock_arange.kernelName(.uint8).sliceZ());
    try std.testing.expectEqualStrings("rbits", qs.mlx.stock_random.kernelName(false));
}

test "stock_kernel (#1369): collapse, 2-D grids and row slices match MLX 0.33.0" {
    const sk = qs.mlx.stock_kernel;
    const strides = struct {
        fn go(v: []const i64) sk.Strides {
            var o: sk.Strides = @splat(0);
            @memcpy(o[0..v.len], v);
            return o;
        }
    }.go;
    // transpose({2,2,2}, {2,0,1}) collapses to {2,4} with strides {1,2} (mlx/backend/common/utils.h:47).
    const one = sk.collapse_contiguous_dims(1, &.{ 2, 2, 2 }, .{strides(&.{ 1, 4, 2 })});
    try std.testing.expectEqual(@as(usize, 2), one.ndim);
    try std.testing.expectEqualSlices(i32, &.{ 2, 4 }, one.shape[0..2]);
    try std.testing.expectEqualSlices(i64, &.{ 1, 2 }, one.strides[0][0..2]);
    // Size-1 dims vanish; an all-1 shape stays {1} with stride 0.
    const ones = sk.collapse_contiguous_dims(2, &.{ 1, 1 }, .{ strides(&.{ 9, 1 }), strides(&.{ 1, 1 }) });
    try std.testing.expectEqual(@as(usize, 1), ones.ndim);
    try std.testing.expectEqual(@as(i64, 0), ones.strides[0][0]);
    // Dims are not joined past INT32_MAX elements.
    const cap = sk.collapse_contiguous_dims(1, &.{ 65536, 65536 }, .{strides(&.{ 65536, 1 })});
    try std.testing.expectEqual(@as(usize, 2), cap.ndim);

    try std.testing.expectEqual([2]u32{ 2, 1 }, try sk.get_2d_grid_dims_divisor(&.{ 2, 4, 9 }, &.{ 36, 9, 1 }, 36));
    const g = try sk.get_2d_grid_dims_divisor(&.{ 65537, 65537 }, &.{ 65537, 1 }, 4);
    try std.testing.expect(@as(u64, g[0]) * g[1] * 4 >= 65537 * 65537);

    var slices: sk.RowSlices = .{ .n_rows = 10_000_000, .group_size = 1024 };
    var next: u64 = 0;
    while (slices.next()) |s| {
        try std.testing.expectEqual(next, s.start);
        try std.testing.expect(@as(u64, s.rows) * 1024 <= std.math.maxInt(u32));
        next += s.rows;
        try std.testing.expect(next == 10_000_000 or s.rows % 16 == 0);
    }
    try std.testing.expectEqual(@as(u64, 10_000_000), next);
}

test "stock_binary (#1362): routing contract matches Stock MLX v0.33.0" {
    const sb = qs.mlx.stock_binary;

    // 1. get_binary_op_type branches (mlx/backend/common/binary.h:19-35)
    const s = sb.ArrayLayout{ .data_size = 1, .contiguous = true, .row_contiguous = true, .col_contiguous = true };
    const rc = sb.ArrayLayout{ .data_size = 1024, .contiguous = true, .row_contiguous = true, .col_contiguous = false };
    const cc = sb.ArrayLayout{ .data_size = 1024, .contiguous = true, .row_contiguous = false, .col_contiguous = true };
    const nc = sb.ArrayLayout{ .data_size = 1024, .contiguous = false, .row_contiguous = false, .col_contiguous = false };
    try std.testing.expectEqual(sb.BinaryOpType.ScalarScalar, sb.get_binary_op_type(s, s));
    try std.testing.expectEqual(sb.BinaryOpType.ScalarVector, sb.get_binary_op_type(s, rc));
    try std.testing.expectEqual(sb.BinaryOpType.ScalarVector, sb.get_binary_op_type(s, cc));
    try std.testing.expectEqual(sb.BinaryOpType.VectorScalar, sb.get_binary_op_type(rc, s));
    try std.testing.expectEqual(sb.BinaryOpType.VectorScalar, sb.get_binary_op_type(cc, s));
    try std.testing.expectEqual(sb.BinaryOpType.VectorVector, sb.get_binary_op_type(rc, rc));
    try std.testing.expectEqual(sb.BinaryOpType.VectorVector, sb.get_binary_op_type(cc, cc));
    try std.testing.expectEqual(sb.BinaryOpType.General, sb.get_binary_op_type(rc, cc));
    try std.testing.expectEqual(sb.BinaryOpType.General, sb.get_binary_op_type(nc, rc));

    // 2. get_work_per_thread threshold 1 << 16 (mlx/backend/metal/utils.h:106-109)
    try std.testing.expectEqual(@as(u32, 1), sb.get_work_per_thread(.bfloat16, 2560));
    try std.testing.expectEqual(@as(u32, 1), sb.get_work_per_thread(.bfloat16, 65535));
    try std.testing.expectEqual(@as(u32, 4), sb.get_work_per_thread(.bfloat16, 65536));
    try std.testing.expectEqual(@as(u32, 4), sb.get_work_per_thread(.float16, 65536));
    try std.testing.expectEqual(@as(u32, 2), sb.get_work_per_thread(.float32, 65536));
    try std.testing.expectEqual(@as(u32, 1), sb.get_work_per_thread(.int64, 65536));
    try std.testing.expectEqual(@as(u32, 1), sb.get_work_per_thread(.uint64, 65536));
    try std.testing.expectEqual(@as(u32, 8), sb.get_work_per_thread(.bool_, 65536));

    // 3. get_block_dims_common (mlx/backend/common/utils.cpp:126-153)
    try std.testing.expectEqual([3]u32{ 32, 32, 1 }, sb.get_block_dims_common(4095, 8192, 1, 10));
    try std.testing.expectEqual([3]u32{ 1024, 1, 1 }, sb.get_block_dims_common(4096, 1, 1, 10));
    try std.testing.expectEqual([3]u32{ 16, 8, 8 }, sb.get_block_dims_common(16, 16, 16, 10));

    // 4. planBinary exact Stock kernel names across all dispatch classes
    const p_ss = sb.planBinary(.add, .bfloat16, 0, &.{}, &.{}, &.{}, .{ .data_size = 1, .contiguous = true, .row_contiguous = true, .col_contiguous = true }, .{ .data_size = 1, .contiguous = true, .row_contiguous = true, .col_contiguous = true }, 1).?;
    try std.testing.expectEqualStrings("ss_Addbfloat16", p_ss.fnNameZ());

    const p_vs = sb.planBinary(.add, .bfloat16, 1, &.{2560}, &.{1}, &.{0}, .{ .data_size = 2560, .contiguous = true, .row_contiguous = true, .col_contiguous = true }, .{ .data_size = 1, .contiguous = true, .row_contiguous = false, .col_contiguous = false }, 2560).?;
    try std.testing.expectEqualStrings("vs_Addbfloat16", p_vs.fnNameZ());

    const p_vsn = sb.planBinary(.multiply, .bfloat16, 1, &.{131072}, &.{1}, &.{0}, .{ .data_size = 131072, .contiguous = true, .row_contiguous = true, .col_contiguous = true }, .{ .data_size = 1, .contiguous = true, .row_contiguous = false, .col_contiguous = false }, 131072).?;
    try std.testing.expectEqualStrings("vsn_Multiplybfloat16", p_vsn.fnNameZ());

    const p_sv = sb.planBinary(.add, .bfloat16, 1, &.{2560}, &.{0}, &.{1}, .{ .data_size = 1, .contiguous = true, .row_contiguous = false, .col_contiguous = false }, .{ .data_size = 2560, .contiguous = true, .row_contiguous = true, .col_contiguous = true }, 2560).?;
    try std.testing.expectEqualStrings("sv_Addbfloat16", p_sv.fnNameZ());

    const p_svn = sb.planBinary(.add, .bfloat16, 1, &.{131072}, &.{0}, &.{1}, .{ .data_size = 1, .contiguous = true, .row_contiguous = false, .col_contiguous = false }, .{ .data_size = 131072, .contiguous = true, .row_contiguous = true, .col_contiguous = true }, 131072).?;
    try std.testing.expectEqualStrings("svn_Addbfloat16", p_svn.fnNameZ());

    const p_vv = sb.planBinary(.power, .bfloat16, 1, &.{10240}, &.{1}, &.{1}, .{ .data_size = 10240, .contiguous = true, .row_contiguous = true, .col_contiguous = true }, .{ .data_size = 10240, .contiguous = true, .row_contiguous = true, .col_contiguous = true }, 10240).?;
    try std.testing.expectEqualStrings("vv_Powerbfloat16", p_vv.fnNameZ());

    const p_vvn = sb.planBinary(.add, .bfloat16, 2, &.{ 8192, 4096 }, &.{ 4096, 1 }, &.{ 4096, 1 }, .{ .data_size = 33554432, .contiguous = true, .row_contiguous = true, .col_contiguous = false }, .{ .data_size = 33554432, .contiguous = true, .row_contiguous = true, .col_contiguous = false }, 8192 * 4096).?;
    try std.testing.expectEqualStrings("vvn_Addbfloat16", p_vvn.fnNameZ());

    // Odd-width 2D broadcast: [8192, 4095] + [1, 4095] -> g2_Addbfloat16
    const p_g2 = sb.planBinary(.add, .bfloat16, 2, &.{ 8192, 4095 }, &.{ 4095, 1 }, &.{ 0, 1 }, .{ .data_size = 33546240, .contiguous = true, .row_contiguous = true, .col_contiguous = false }, .{ .data_size = 33546240, .contiguous = false, .row_contiguous = false, .col_contiguous = false }, 8192 * 4095).?;
    try std.testing.expectEqualStrings("g2_Addbfloat16", p_g2.fnNameZ());
    try std.testing.expectEqual(@as(usize, 2), p_g2.collapsed.ndim);

    // 1D strided -> g1_Addbfloat16
    const p_g1 = sb.planBinary(.add, .bfloat16, 1, &.{16}, &.{2}, &.{1}, .{ .data_size = 16, .contiguous = false, .row_contiguous = false, .col_contiguous = false }, .{ .data_size = 16, .contiguous = true, .row_contiguous = true, .col_contiguous = true }, 16).?;
    try std.testing.expectEqualStrings("g1_Addbfloat16", p_g1.fnNameZ());

    // 3D non-collapsible broadcast -> g3_Multiplyfloat16
    const p_g3 = sb.planBinary(.multiply, .float16, 3, &.{ 2, 3, 4 }, &.{ 12, 0, 1 }, &.{ 0, 4, 1 }, .{ .data_size = 24, .contiguous = false, .row_contiguous = false, .col_contiguous = false }, .{ .data_size = 24, .contiguous = false, .row_contiguous = false, .col_contiguous = false }, 24).?;
    try std.testing.expectEqualStrings("g3_Multiplyfloat16", p_g3.fnNameZ());

    // 4D non-collapsible broadcast -> gn2_Addfloat32
    const p_gn2 = sb.planBinary(.add, .float32, 4, &.{ 2, 3, 4, 5 }, &.{ 60, 0, 5, 1 }, &.{ 0, 20, 5, 0 }, .{ .data_size = 120, .contiguous = false, .row_contiguous = false, .col_contiguous = false }, .{ .data_size = 120, .contiguous = false, .row_contiguous = false, .col_contiguous = false }, 120).?;
    try std.testing.expectEqualStrings("gn2_Addfloat32", p_gn2.fnNameZ());
    try std.testing.expectEqual(@as(usize, 4), p_gn2.collapsed.ndim);

    // int64 >= 65536 stays vv_ (wpt == 1, no vvn_ instantiation)
    const p_i64 = sb.planBinary(.add, .int64, 1, &.{100000}, &.{1}, &.{1}, .{ .data_size = 100000, .contiguous = true, .row_contiguous = true, .col_contiguous = true }, .{ .data_size = 100000, .contiguous = true, .row_contiguous = true, .col_contiguous = true }, 100000).?;
    try std.testing.expectEqualStrings("vv_Addint64", p_i64.fnNameZ());

    // Stage 2 rejects unvendored op/dtype cleanly
    try std.testing.expect(!sb.hasStockKernel(.logaddexp, .int32));
    try std.testing.expect(!sb.hasStockKernel(.left_shift, .bfloat16));
    try std.testing.expect(!sb.hasStockKernel(.nan_equal, .int32));
    try std.testing.expect(!sb.hasStockKernel(.logical_and, .int32));
}

test "mlx: #1380 computeUnaryV2Grid exact N=1 coverage and refusal" {
    // N=1 (int64/uint64): unary_v2 does no bounds check, so gx * gy must equal total exactly
    // (or return null if unfactorizable into u32 x u32).
    {
        // total = 65537 * 32769 = 2,147,581,953 (> 2^31 - 1, not a multiple of 65536).
        const shape = [_]i32{ 65537, 32769 };
        const strides = [_]i64{ 32769, 1 };
        const g = qs.mlx.computeUnaryV2Grid(&shape, &strides, 1) orelse return error.ExpectedGrid;
        try std.testing.expectEqual(@as(u64, 65537) * 32769, @as(u64, g[0]) * @as(u64, g[1]));
    }
    {
        // total = 65536 * 65537 = 4,295,032,832 (> u32::MAX): factors into (65537, 65536).
        const shape = [_]i32{ 65536, 65537 };
        const strides = [_]i64{ 65537, 1 };
        const g = qs.mlx.computeUnaryV2Grid(&shape, &strides, 1) orelse return error.ExpectedGrid;
        try std.testing.expectEqual(@as(u32, 65537), g[0]);
        try std.testing.expectEqual(@as(u32, 65536), g[1]);
    }
    {
        // Unfactorizable into (u32, u32) -> must refuse cleanly with null.
        const shape = [_]i32{ std.math.maxInt(i32), std.math.maxInt(i32), 3 };
        const strides = [_]i64{ 3 * @as(i64, std.math.maxInt(i32)), 3, 1 };
        try std.testing.expectEqual(@as(?[2]u32, null), qs.mlx.computeUnaryV2Grid(&shape, &strides, 1));
    }
    {
        // N=4 with non-divisible dims (65537 x 65537): unary_v2 bounds-checks N > 1, so grid covers >= total.
        const shape = [_]i32{ 65537, 65537 };
        const strides = [_]i64{ 65537, 1 };
        const g = qs.mlx.computeUnaryV2Grid(&shape, &strides, 4) orelse return error.ExpectedGrid;
        const total: u64 = @as(u64, 65537) * 65537;
        try std.testing.expect(@as(u64, g[0]) * @as(u64, g[1]) * 4 >= total);
    }
}

test "stock_route.routeMatmul follows MLX 0.33.0's rules for float16 and bfloat16 (#1369)" {
    const sr = qs.mlx.stock_route;
    const base: sr.MatmulCall = .{
        .dtype = .bfloat16,
        .m = 73,
        .n = 33,
        .k = 275,
        .ldb = 33,
        .batch_size_out = 1,
        .transpose_a = false,
        .transpose_b = false,
        .supports_nax = true,
        .arch_size = 's',
    };
    // Few columns: the thin kernel, one simdgroup column below 2048 rows and two from there.
    const thin = sr.routeMatmul(base).thin_nax;
    try std.testing.expectEqualStrings("steel_gemm_thin_nax_nn_bfloat16_um2_un2_sm1_sn1_ks4", thin.kernel_name.slice());
    try std.testing.expectEqual([3]u32{ 6, 1, 1 }, thin.grid);
    try std.testing.expectEqual([3]u32{ 128, 1, 1 }, thin.group_dims);
    try std.testing.expectEqual(@as(i32, 2), thin.k_iterations);
    try std.testing.expectEqual(@as(usize, 5), thin.fnConstants().slice().len);
    var c = base;
    c.m = 2048;
    try std.testing.expectEqualStrings("steel_gemm_thin_nax_nn_bfloat16_um2_un2_sm1_sn2_ks2", sr.routeMatmul(c).thin_nax.kernel_name.slice());
    // Few rows count only when b is transposed; a transposed, a batch, or float32 never takes it.
    c = base;
    c.m = 40;
    c.n = 300;
    try std.testing.expect(sr.routeMatmul(c) == .fused_nax);
    c.transpose_b = true;
    try std.testing.expect(sr.routeMatmul(c) == .thin_nax);
    c = base;
    c.transpose_a = true;
    try std.testing.expect(sr.routeMatmul(c) == .splitk_nax);
    c = base;
    c.batch_size_out = 2;
    try std.testing.expect(sr.routeMatmul(c) == .fused_nax);
    c = base;
    c.ldb = std.math.maxInt(i32);
    try std.testing.expect(sr.routeMatmul(c) == .splitk_nax);
    // `enable_tf32` turns NAX off for float32 only.
    c = base;
    c.enable_tf32 = false;
    try std.testing.expect(sr.routeMatmul(c) == .thin_nax);

    // Tiles without NAX by device size: 16-bit types have their own rows in GEMM_TPARAM_MACRO.
    const Tile = struct { arch: u8, tb: bool, m: i32, n: i32, k: i32, name: []const u8 };
    for ([_]Tile{
        .{ .arch = 'g', .tb = false, .m = 100, .n = 100, .k = 96, .name = "steel_gemm_fused_nn_float16_float16_bm64_bn64_bk16_wm1_wn2" },
        .{ .arch = 'g', .tb = true, .m = 100, .n = 100, .k = 96, .name = "steel_gemm_fused_nt_float16_float16_bm64_bn32_bk32_wm2_wn2" },
        .{ .arch = 's', .tb = true, .m = 100, .n = 100, .k = 96, .name = "steel_gemm_fused_nt_float16_float16_bm64_bn64_bk16_wm2_wn2" },
        .{ .arch = 'd', .tb = false, .m = 100, .n = 100, .k = 96, .name = "steel_gemm_fused_nn_float16_float16_bm64_bn64_bk16_wm1_wn2" },
        .{ .arch = 'd', .tb = true, .m = 100, .n = 100, .k = 96, .name = "steel_gemm_fused_nt_float16_float16_bm64_bn32_bk32_wm2_wn2" },
        .{ .arch = 'd', .tb = true, .m = 2048, .n = 2048, .k = 96, .name = "steel_gemm_fused_nt_float16_float16_bm64_bn64_bk16_wm1_wn2" },
        .{ .arch = 'd', .tb = true, .m = 2048, .n = 2048, .k = 8192, .name = "steel_gemm_fused_nt_float16_float16_bm64_bn32_bk32_wm2_wn2" },
        .{ .arch = 'd', .tb = false, .m = 2048, .n = 2048, .k = 8192, .name = "steel_gemm_fused_nn_float16_float16_bm32_bn64_bk16_wm1_wn2" },
    }) |tile| {
        const p = sr.routeMatmul(.{
            .dtype = .float16,
            .m = tile.m,
            .n = tile.n,
            .k = tile.k,
            .ldb = tile.n,
            .batch_size_out = 1,
            .transpose_a = false,
            .transpose_b = tile.tb,
            .supports_nax = false,
            .arch_size = tile.arch,
        }).fused;
        try std.testing.expectEqualStrings(tile.name, p.kernel_name.slice());
    }
}

test "stock_route.BatchDims.collapse merges the axes MLX's collapse_contiguous_dims merges (#1369)" {
    const B = qs.mlx.stock_route.BatchDims;
    const none = B.collapse(&.{}, &.{}, &.{}, null);
    try std.testing.expectEqual(@as(u32, 1), none.ndim);
    try std.testing.expectEqual(@as(?u32, 1), none.count());
    // Contiguous in a and b: one axis with the inner strides.
    const joined = B.collapse(&.{ 2, 3 }, &.{ 30, 10 }, &.{ 60, 20 }, null);
    try std.testing.expectEqual(@as(u32, 1), joined.ndim);
    try std.testing.expectEqual(@as(i32, 6), joined.shape[0]);
    try std.testing.expectEqual(@as(i64, 10), joined.a[0]);
    try std.testing.expectEqual(@as(i64, 20), joined.b[0]);
    // The same axes with a c that is not: two axes.
    const split = B.collapse(&.{ 2, 3 }, &.{ 30, 10 }, &.{ 60, 20 }, &.{ 0, 5 });
    try std.testing.expectEqual(@as(u32, 2), split.ndim);
    try std.testing.expectEqualSlices(i32, &.{ 2, 3 }, split.shape[0..2]);
    try std.testing.expectEqualSlices(i64, &.{ 0, 5 }, split.c[0..2]);
    // Axes of size 1 drop out, at either end.
    const units = B.collapse(&.{ 1, 4, 1 }, &.{ 7, 10, 10 }, &.{ 0, 0, 0 }, null);
    try std.testing.expectEqual(@as(u32, 1), units.ndim);
    try std.testing.expectEqual(@as(i32, 4), units.shape[0]);
    try std.testing.expectEqual(@as(i64, 10), units.a[0]);
    const all_ones = B.collapse(&.{ 1, 1 }, &.{ 7, 3 }, &.{ 2, 9 }, null);
    try std.testing.expectEqual(@as(u32, 1), all_ones.ndim);
    try std.testing.expectEqual(@as(i64, 0), all_ones.a[0]);
}

test "stock_sort.planSort matches Stock MLX 0.33.0 sort.cpp bn/multi-block/contiguous routing (#1369)" {
    const ss = qs.mlx.stock_sort;

    // 1. Single-block bn cutoffs (tn=4): 32 -> bn=32, 129 -> bn=64, 257 -> bn=128, 513 -> bn=256, 1025 -> bn=512.
    const p32 = try ss.planSort(.bfloat16, &.{ 4, 32 }, &.{ 32, 1 }, &.{ 32, 1 }, true, 1, true);
    try std.testing.expect(!p32.multi_block);
    try std.testing.expect(p32.contiguous);
    try std.testing.expectEqual(@as(u32, 32), p32.bn);
    try std.testing.expectEqualStrings("carg_block_sort_bfloat16_uint32_bn32_tn4", p32.fnNameZ());

    const p129 = try ss.planSort(.float16, &.{ 2, 129 }, &.{ 129, 1 }, &.{ 129, 1 }, true, 1, false);
    try std.testing.expectEqual(@as(u32, 64), p129.bn);
    try std.testing.expectEqualStrings("c_block_sort_float16_float16_bn64_tn4", p129.fnNameZ());

    const p257 = try ss.planSort(.float32, &.{ 2, 257 }, &.{ 257, 1 }, &.{ 257, 1 }, true, 1, true);
    try std.testing.expectEqual(@as(u32, 128), p257.bn);
    try std.testing.expectEqualStrings("carg_block_sort_float32_uint32_bn128_tn4", p257.fnNameZ());

    const p513 = try ss.planSort(.int32, &.{ 2, 513 }, &.{ 513, 1 }, &.{ 513, 1 }, true, 1, false);
    try std.testing.expectEqual(@as(u32, 256), p513.bn);
    try std.testing.expectEqualStrings("c_block_sort_int32_int32_bn256_tn4", p513.fnNameZ());

    const p2048 = try ss.planSort(.bfloat16, &.{ 2, 2048 }, &.{ 2048, 1 }, &.{ 2048, 1 }, true, 1, true);
    try std.testing.expect(!p2048.multi_block);
    try std.testing.expectEqual(@as(u32, 512), p2048.bn);
    try std.testing.expectEqualStrings("carg_block_sort_bfloat16_uint32_bn512_tn4", p2048.fnNameZ());

    // 2. 64-bit cap: bn=512 clamps to bn=256 (n=1024 single-block, n=1025 multi-block n_blocks=2).
    const p64_1024 = try ss.planSort(.int64, &.{ 2, 1024 }, &.{ 1024, 1 }, &.{ 1024, 1 }, true, 1, true);
    try std.testing.expect(!p64_1024.multi_block);
    try std.testing.expectEqual(@as(u32, 256), p64_1024.bn);
    try std.testing.expectEqualStrings("carg_block_sort_int64_uint32_bn256_tn4", p64_1024.fnNameZ());

    const p64_1025 = try ss.planSort(.int64, &.{ 2, 1025 }, &.{ 1025, 1 }, &.{ 1025, 1 }, true, 1, true);
    try std.testing.expect(p64_1025.multi_block);
    try std.testing.expectEqual(@as(u32, 256), p64_1025.bn);
    try std.testing.expectEqual(@as(u32, 2), p64_1025.n_blocks);
    try std.testing.expectEqual(@as(u32, 1), p64_1025.merge_iters);
    try std.testing.expect(p64_1025.finalMultiBlockIsBuf1());
    try std.testing.expectEqualStrings("sort_mbsort_int64_uint32_bn256_tn4", p64_1025.fnNameZ());

    // 3. Multi-block merge_iters & ping-pong: n=2049 -> n_blocks=2 (1 iter -> buf1), n=6144 -> n_blocks=3 (2 iters -> buf0).
    const p2049 = try ss.planSort(.float32, &.{ 2, 2049 }, &.{ 2049, 1 }, &.{ 2049, 1 }, true, 1, false);
    try std.testing.expect(p2049.multi_block);
    try std.testing.expectEqual(@as(u32, 2), p2049.n_blocks);
    try std.testing.expectEqual(@as(u32, 1), p2049.merge_iters);
    try std.testing.expect(p2049.finalMultiBlockIsBuf1());
    try std.testing.expectEqualStrings("merge_mbsort_float32_uint32_bn512_tn4", p2049.mergeNameZ());

    const p6144 = try ss.planSort(.float32, &.{ 1, 6144 }, &.{ 6144, 1 }, &.{ 6144, 1 }, true, 1, true);
    try std.testing.expectEqual(@as(u32, 3), p6144.n_blocks);
    try std.testing.expectEqual(@as(u32, 2), p6144.merge_iters);
    try std.testing.expect(!p6144.finalMultiBlockIsBuf1());

    // 4. Non-contiguous single-block routes to nc{arg}_block_sort_* (e.g. 3D middle axis or non-contiguous).
    const p_nc = try ss.planSort(.float16, &.{ 2, 32, 3 }, &.{ 96, 3, 1 }, &.{ 96, 3, 1 }, true, 1, true);
    try std.testing.expect(!p_nc.contiguous);
    try std.testing.expectEqualStrings("ncarg_block_sort_float16_uint32_bn32_tn4", p_nc.fnNameZ());

    // 5. Column-contiguous and dense reversed inputs (`flags.contiguous == true`, `row_contiguous == false`)
    //    must take the contiguous `c{arg}_block_sort_*` path (`sort.cpp:58`).
    const p_col = try ss.planSort(.bfloat16, &.{ 4, 33 }, &.{ 1, 4 }, &.{ 33, 1 }, true, 1, true);
    try std.testing.expect(p_col.contiguous);
    try std.testing.expectEqualStrings("carg_block_sort_bfloat16_uint32_bn32_tn4", p_col.fnNameZ());

    const p_rev = try ss.planSort(.float16, &.{ 3, 65 }, &.{ 65, -1 }, &.{ 65, 1 }, true, 1, false);
    try std.testing.expect(p_rev.contiguous);
    try std.testing.expectEqualStrings("c_block_sort_float16_float16_bn32_tn4", p_rev.fnNameZ());
}

test "stock_copy.planCopy and mapStockCopyUnit match Stock MLX 0.33.0 copy.cpp routing (#1369)" {
    const sc = qs.mlx.stock_copy;
    try std.testing.expectEqual(@as(u32, 1), sc.get_work_per_thread(.bfloat16, 1024));
    try std.testing.expectEqual(@as(u32, 4), sc.get_work_per_thread(.bfloat16, 65536));
    try std.testing.expectEqual(@as(u32, 8), sc.get_work_per_thread(.uint8, 65536));
    try std.testing.expectEqual(@as(u32, 2), sc.get_work_per_thread(.float32, 65536));
    try std.testing.expectEqual(@as(u32, 1), sc.get_work_per_thread(.int64, 100000));

    // Vector copy & cast (small vs >=65536 wpt, 8-byte dst always base v_copy)
    const p_v_small = try sc.planCopy(.float32, .bfloat16, &.{ 4, 64 }, &.{ 64, 1 }, &.{ 64, 1 }, 256, 256, .Vector, false);
    try std.testing.expectEqualStrings("v_copyfloat32bfloat16", p_v_small.fnNameZ());

    const p_v_wpt = try sc.planCopy(.float32, .float16, &.{ 256, 512 }, &.{ 512, 1 }, &.{ 512, 1 }, 131072, 131072, .Vector, false);
    try std.testing.expectEqualStrings("vn_copyfloat32float16", p_v_wpt.fnNameZ());
    try std.testing.expectEqual(@as(u32, 4), p_v_wpt.wpt);

    const p_v_i64 = try sc.planCopy(.int32, .int64, &.{100000}, &.{1}, &.{1}, 100000, 100000, .Vector, false);
    try std.testing.expectEqualStrings("v_copyint32int64", p_v_i64.fnNameZ());

    // Scalar fill (small vs >=65536 wpt)
    const p_s_small = try sc.planCopy(.bfloat16, .bfloat16, &.{ 2, 16 }, &.{}, &.{}, 1, 32, .Scalar, false);
    try std.testing.expectEqualStrings("s_copybfloat16bfloat16", p_s_small.fnNameZ());

    const p_s_wpt = try sc.planCopy(.bfloat16, .bfloat16, &.{ 1024, 128 }, &.{}, &.{}, 1, 131072, .Scalar, false);
    try std.testing.expectEqualStrings("sn_copybfloat16bfloat16", p_s_wpt.fnNameZ());
    try std.testing.expectEqual(@as(u32, 4), p_s_wpt.wpt);

    // General transpose collapses to 2D g2_copy; 4D strided GeneralGeneral uses ggn2_copy
    const p_g2 = try sc.planCopy(.float16, .float16, &.{ 3, 5 }, &.{ 1, 3 }, &.{ 5, 1 }, 15, 15, .General, false);
    try std.testing.expectEqualStrings("g2_copyfloat16float16", p_g2.fnNameZ());

    const p_gg4 = try sc.planCopy(
        .bfloat16,
        .bfloat16,
        &.{ 2, 3, 4, 5 },
        &.{ 200, 50, 10, 2 },
        &.{ 300, 70, 14, 3 },
        120,
        1000,
        .GeneralGeneral,
        false,
    );
    try std.testing.expectEqualStrings("ggn2_copybfloat16bfloat16", p_gg4.fnNameZ());
    try std.testing.expectEqual(@as(u32, 2), p_gg4.wpt);

    // Cross-dtype GeneralGeneral must fail closed
    try std.testing.expectError(
        qs.Error.InvalidDType,
        sc.planCopy(.float16, .float32, &.{4}, &.{1}, &.{1}, 4, 4, .GeneralGeneral, false),
    );
}

test "chooseStockRmsNorm and chooseStockLayerNorm match Stock MLX 0.33.0 cutoffs and threadgroup sizing (#1356/#1369)" {
    // RMSNorm: RMS_N_READS=4, RMS_LOOPED_LIMIT=4096, SIMD=32.
    {
        const p67 = try qs.mlx.chooseStockRmsNorm(.float16, 67, 1024);
        try std.testing.expectEqualStrings("rmsfloat16", p67.kernel);
        try std.testing.expectEqual(@as(u32, 32), p67.tg_size);

        const p129 = try qs.mlx.chooseStockRmsNorm(.bfloat16, 129, 1024);
        try std.testing.expectEqualStrings("rmsbfloat16", p129.kernel);
        try std.testing.expectEqual(@as(u32, 64), p129.tg_size);

        const p4096 = try qs.mlx.chooseStockRmsNorm(.float32, 4096, 1024);
        try std.testing.expectEqualStrings("rmsfloat32", p4096.kernel);
        try std.testing.expectEqual(@as(u32, 1024), p4096.tg_size);

        const p4097 = try qs.mlx.chooseStockRmsNorm(.float16, 4097, 1024);
        try std.testing.expectEqualStrings("rms_loopedfloat16", p4097.kernel);
        try std.testing.expectEqual(@as(u32, 1024), p4097.tg_size);

        const p8192 = try qs.mlx.chooseStockRmsNorm(.bfloat16, 8192, 512);
        try std.testing.expectEqualStrings("rms_loopedbfloat16", p8192.kernel);
        try std.testing.expectEqual(@as(u32, 512), p8192.tg_size);

        try std.testing.expectError(qs.Error.InvalidShape, qs.mlx.chooseStockRmsNorm(.float32, 4096, 512));
        try std.testing.expectError(qs.Error.InvalidShape, qs.mlx.chooseStockRmsNorm(.float32, 0, 1024));
        try std.testing.expectError(qs.Error.InvalidDType, qs.mlx.chooseStockRmsNorm(.int32, 64, 1024));
    }

    // LayerNorm: N_READS=8 (single-row), looped_limit=6656, SIMD=32.
    {
        const p37 = try qs.mlx.chooseStockLayerNorm(.float16, 37, 1024);
        try std.testing.expectEqualStrings("layer_normfloat16", p37.kernel);
        try std.testing.expectEqual(@as(u32, 32), p37.tg_size);

        const p257 = try qs.mlx.chooseStockLayerNorm(.bfloat16, 257, 1024);
        try std.testing.expectEqualStrings("layer_normbfloat16", p257.kernel);
        try std.testing.expectEqual(@as(u32, 64), p257.tg_size);

        const p6656 = try qs.mlx.chooseStockLayerNorm(.float32, 6656, 1024);
        try std.testing.expectEqualStrings("layer_normfloat32", p6656.kernel);
        try std.testing.expectEqual(@as(u32, 832), p6656.tg_size);

        const p6657 = try qs.mlx.chooseStockLayerNorm(.float16, 6657, 1024);
        try std.testing.expectEqualStrings("layer_norm_loopedfloat16", p6657.kernel);
        try std.testing.expectEqual(@as(u32, 1024), p6657.tg_size);

        const p8192 = try qs.mlx.chooseStockLayerNorm(.bfloat16, 8192, 512);
        try std.testing.expectEqualStrings("layer_norm_loopedbfloat16", p8192.kernel);
        try std.testing.expectEqual(@as(u32, 512), p8192.tg_size);

        // Stock normalization.cpp:299 throws when single-row tg_size > maxTotalThreadsPerThreadgroup.
        try std.testing.expectError(qs.Error.InvalidShape, qs.mlx.chooseStockLayerNorm(.float32, 6656, 512));
        try std.testing.expectError(qs.Error.InvalidShape, qs.mlx.chooseStockLayerNorm(.float32, 0, 1024));
        try std.testing.expectError(qs.Error.InvalidDType, qs.mlx.chooseStockLayerNorm(.int32, 64, 1024));
    }
}

fn makeStockIndexingTestMeta(dt: qs.DType, dims: []const i32, row_contig: bool) qs.mlx.stock_indexing.ArrayMeta {
    const si = qs.mlx.stock_indexing;
    var shape: [si.MAX_DIMS]i32 = @splat(0);
    var strides: [si.MAX_DIMS]i64 = @splat(0);
    var size: u64 = 1;
    var st: i64 = 1;
    var d: usize = dims.len;
    while (d > 0) {
        d -= 1;
        shape[d] = dims[d];
        strides[d] = st;
        size *= @intCast(dims[d]);
        st *= dims[d];
    }
    return .{
        .ndim = dims.len,
        .shape = shape,
        .strides = strides,
        .size = size,
        .data_size = size,
        .dtype = dt,
        .row_contiguous = row_contig,
    };
}

test "elementsAreDistinct refuses broadcast and overlapping layouts" {
    const distinct = qs.mlx.slice_a_test.elementsAreDistinctForTest;
    try std.testing.expect(distinct(&.{ 3, 4 }, &.{ 4, 1 }));
    try std.testing.expect(distinct(&.{ 4, 3 }, &.{ 1, 4 }));
    try std.testing.expect(distinct(&.{ 3, 4 }, &.{ -8, 2 }));
    try std.testing.expect(distinct(&.{ 1, 4 }, &.{ 0, 1 }));
    try std.testing.expect(!distinct(&.{ 3, 4 }, &.{ 0, 1 }));
    try std.testing.expect(!distinct(&.{ 3, 4 }, &.{ 2, 1 }));
}

test "a run-time kernel is logged once per name" {
    try std.testing.expect(qs.mlx.stock_indexing.firstJitTail("qs_test_tail_a"));
    try std.testing.expect(!qs.mlx.stock_indexing.firstJitTail("qs_test_tail_a"));
    try std.testing.expect(qs.mlx.stock_indexing.firstJitTail("qs_test_tail_b"));
}

test "stock_indexing (#1369): decideGather, decideGatherAxis, decideScatterAxis, decideScatter, decideMaskedScatter" {
    const si = qs.mlx.stock_indexing;

    // 1. decideGather: gather_front wpt=2 vs wpt=1, general gather, precompiled IDX_NDIM clamp, nidx=0, JIT tail
    const src_bf16 = makeStockIndexingTestMeta(.bfloat16, &.{ 1024, 64 }, true);
    const idx_i32 = makeStockIndexingTestMeta(.int32, &.{ 2, 4 }, true);
    const p1 = try si.decideGather(src_bf16, &.{idx_i32}, &.{0}, &.{ 1, 64 }, 8 * 64);
    try std.testing.expectEqual(si.GatherKind.gather_front, p1.kind);
    try std.testing.expectEqual(@as(u32, 2), p1.work_per_thread);
    try std.testing.expectEqualStrings("gather_frontbfloat16_int32_int_2", p1.stock_kernel_name.slice());
    try std.testing.expectEqual(si.KernelBacking{ .precompiled = .kg_ops_mlx_indexing_gather_front }, p1.backing);
    try std.testing.expectEqual([3]u32{ 32, 8, 1 }, p1.grid_dims);

    const src_small = makeStockIndexingTestMeta(.bfloat16, &.{ 10, 8 }, true);
    const p2 = try si.decideGather(src_small, &.{idx_i32}, &.{0}, &.{ 1, 8 }, 8 * 8);
    try std.testing.expectEqual(@as(u32, 1), p2.work_per_thread);
    try std.testing.expectEqualStrings("gather_frontbfloat16_int32_int_1", p2.stock_kernel_name.slice());

    const src_f32 = makeStockIndexingTestMeta(.float32, &.{ 1024, 64 }, true);
    const p3 = try si.decideGather(src_f32, &.{idx_i32}, &.{0}, &.{ 1, 64 }, 8 * 64);
    try std.testing.expectEqual(@as(u32, 1), p3.work_per_thread);
    try std.testing.expectEqualStrings("gather_frontfloat32_int32_int_1", p3.stock_kernel_name.slice());

    const idx_nc = makeStockIndexingTestMeta(.int32, &.{ 2, 4 }, false);
    const p4 = try si.decideGather(src_bf16, &.{idx_nc}, &.{0}, &.{ 1, 64 }, 8 * 64);
    try std.testing.expectEqual(si.GatherKind.gather_general, p4.kind);
    try std.testing.expectEqualStrings("gatherbfloat16int32_1_2_int", p4.stock_kernel_name.slice());
    try std.testing.expectEqual(si.KernelBacking{ .precompiled = .kg_ops_mlx_indexing_gather }, p4.backing);

    const src_3d = makeStockIndexingTestMeta(.uint64, &.{ 4, 6, 5 }, true);
    const idx_r3 = makeStockIndexingTestMeta(.uint64, &.{ 1, 2, 3 }, true);
    const p5 = try si.decideGather(src_3d, &.{ idx_r3, idx_r3, idx_r3 }, &.{ 0, 1, 2 }, &.{ 1, 1, 1 }, 6);
    try std.testing.expectEqualStrings("gatheruint64uint64_3_3_int", p5.stock_kernel_name.slice());
    try std.testing.expectEqualStrings("gatheruint64uint64_3_2_int", p5.dispatch_kernel_name.slice());
    try std.testing.expectEqual(si.KernelBacking{ .precompiled = .kg_ops_mlx_indexing_gather }, p5.backing);

    const p6 = try si.decideGather(src_3d, &.{}, &.{}, &.{ 2, 3, 4 }, 24);
    try std.testing.expectEqualStrings("gatheruint64_0_0_int", p6.stock_kernel_name.slice());
    try std.testing.expectEqual(si.KernelBacking{ .precompiled = .kg_ops_mlx_indexing_gather }, p6.backing);

    const src_4d = makeStockIndexingTestMeta(.float32, &.{ 2, 2, 2, 2 }, true);
    const idx_1d_2 = makeStockIndexingTestMeta(.int32, &.{2}, true);
    const p7 = try si.decideGather(src_4d, &.{ idx_1d_2, idx_1d_2, idx_1d_2, idx_1d_2 }, &.{ 0, 1, 2, 3 }, &.{ 1, 1, 1, 1 }, 2);
    try std.testing.expectEqual(si.KernelBacking.jit_tail, p7.backing);
    try std.testing.expectEqualStrings("gatherfloat32int32_4_1_int", p7.dispatch_kernel_name.slice());

    var huge = src_bf16;
    huge.data_size = @as(u64, std.math.maxInt(i32)) + 1;
    const p8 = try si.decideGather(huge, &.{idx_i32}, &.{0}, &.{ 1, 64 }, 8 * 64);
    try std.testing.expect(p8.large);
    try std.testing.expectEqual(si.KernelBacking.jit_tail, p8.backing);
    try std.testing.expectEqualStrings("gather_frontbfloat16_int32_int64_t_2", p8.stock_kernel_name.slice());

    // 2. decideGatherAxis and decideScatterAxis
    const src_c = makeStockIndexingTestMeta(.float16, &.{ 2, 5, 3 }, true);
    const src_nc = makeStockIndexingTestMeta(.float16, &.{ 2, 5, 3 }, false);
    const idx_c = makeStockIndexingTestMeta(.uint16, &.{ 2, 4, 3 }, true);
    const idx_u16_nc = makeStockIndexingTestMeta(.uint16, &.{ 2, 4, 3 }, false);
    const ga1 = try si.decideGatherAxis(src_c, idx_u16_nc, 1);
    try std.testing.expectEqualStrings("gather_axisfloat16uint16_intcnc", ga1.kernel_name.slice());
    try std.testing.expectEqual([3]u32{ 3, 4, 2 }, ga1.grid_dims);
    try std.testing.expectEqualStrings("gather_axisfloat16uint16_intncc", (try si.decideGatherAxis(src_nc, idx_c, 1)).kernel_name.slice());
    // Stock MLX accepts bool and float indices in take_along_axis (routed via .jit_tail).
    const idx_bool = makeStockIndexingTestMeta(.bool_, &.{ 2, 4, 3 }, true);
    const ga_bool = try si.decideGatherAxis(src_c, idx_bool, 1);
    try std.testing.expectEqualStrings("gather_axisfloat16bool__intcc", ga_bool.kernel_name.slice());
    try std.testing.expectEqual(si.KernelBacking.jit_tail, ga_bool.backing);
    const idx_f32 = makeStockIndexingTestMeta(.float32, &.{ 2, 4, 3 }, true);
    const ga_f32 = try si.decideGatherAxis(src_c, idx_f32, 1);
    try std.testing.expectEqualStrings("gather_axisfloat16float32_intcc", ga_f32.kernel_name.slice());
    try std.testing.expectEqual(si.KernelBacking.jit_tail, ga_f32.backing);

    const upd_nc = makeStockIndexingTestMeta(.float16, &.{ 2, 4, 3 }, false);
    const sa_none = try si.decideScatterAxis(src_c, idx_c, upd_nc, 1, .none);
    try std.testing.expectEqualStrings("scatter_axisfloat16uint16_none_intncc", sa_none.kernel_name.slice());
    try std.testing.expectEqual(si.KernelBacking{ .precompiled = .kg_ops_mlx_indexing_scatter_axis_none }, sa_none.backing);
    const sa_sum = try si.decideScatterAxis(src_c, idx_u16_nc, upd_nc, 1, .sum);
    try std.testing.expectEqualStrings("scatter_axisfloat16uint16_sum_intncnc", sa_sum.kernel_name.slice());
    try std.testing.expectEqual(si.KernelBacking{ .precompiled = .kg_ops_mlx_indexing_scatter_axis_sum }, sa_sum.backing);
    try std.testing.expectError(qs.Error.UnsupportedOperation, si.decideScatterAxis(makeStockIndexingTestMeta(.int64, &.{ 2, 5, 3 }, true), idx_c, makeStockIndexingTestMeta(.int64, &.{ 2, 4, 3 }, true), 1, .none));

    // 3. decideScatter nwork thresholds + precompiled vs JIT tail + 64-bit refusal
    const out = makeStockIndexingTestMeta(.float32, &.{ 4, 5 }, true);
    const idx_1d = makeStockIndexingTestMeta(.int32, &.{100}, true);
    const upd_1d = makeStockIndexingTestMeta(.float32, &.{ 100, 1, 5 }, true);
    const s1 = try si.decideScatter(out, &.{idx_1d}, upd_1d, &.{0}, .sum);
    try std.testing.expectEqual(@as(u32, 1), s1.nwork);
    try std.testing.expectEqualStrings("scatterfloat32int32_sum_1_updc_true_nwork1_int", s1.kernel_name.slice());
    try std.testing.expectEqual(si.KernelBacking{ .precompiled = .kg_ops_mlx_indexing_scatter_reduce }, s1.backing);

    const s2 = try si.decideScatter(out, &.{makeStockIndexingTestMeta(.int32, &.{ 4, 10 }, true)}, makeStockIndexingTestMeta(.float32, &.{ 4, 10, 1, 5 }, false), &.{0}, .none);
    try std.testing.expectEqual(@as(u32, 4), s2.nwork);
    try std.testing.expectEqualStrings("scatterfloat32int32_none_1_updc_false_nwork4_int", s2.kernel_name.slice());
    try std.testing.expectEqual(si.KernelBacking{ .precompiled = .kg_ops_mlx_indexing_scatter_none }, s2.backing);

    const s3 = try si.decideScatter(out, &.{makeStockIndexingTestMeta(.int32, &.{ 10, 20 }, true)}, makeStockIndexingTestMeta(.float32, &.{ 10, 20, 1, 5 }, true), &.{0}, .max);
    try std.testing.expectEqual(@as(u32, 8), s3.nwork);
    try std.testing.expectEqual(si.KernelBacking.jit_tail, s3.backing);
    try std.testing.expectEqual(@as(u32, 16), (try si.decideScatter(out, &.{makeStockIndexingTestMeta(.int32, &.{ 20, 20 }, true)}, makeStockIndexingTestMeta(.float32, &.{ 20, 20, 1, 5 }, true), &.{0}, .min)).nwork);
    try std.testing.expectEqual(@as(u32, 32), (try si.decideScatter(out, &.{makeStockIndexingTestMeta(.int32, &.{ 32, 20 }, true)}, makeStockIndexingTestMeta(.float32, &.{ 32, 20, 1, 5 }, true), &.{0}, .prod)).nwork);
    try std.testing.expectError(qs.Error.UnsupportedOperation, si.decideScatter(makeStockIndexingTestMeta(.uint64, &.{ 4, 5 }, true), &.{idx_1d}, makeStockIndexingTestMeta(.uint64, &.{ 100, 1, 5 }, true), &.{0}, .none));

    // 4. decideMaskedScatter
    const m1 = try si.decideMaskedScatter(.bfloat16, 24, 1, makeStockIndexingTestMeta(.bfloat16, &.{ 1, 6, 4 }, true));
    try std.testing.expectEqualStrings("masked_assign_bfloat16_true", m1.kernel_name.slice());
    try std.testing.expectEqual(@as(i64, 24), m1.src_batch_size);
    const m2 = try si.decideMaskedScatter(.bool_, 12, 1, makeStockIndexingTestMeta(.bool_, &.{ 1, 3, 2 }, false));
    try std.testing.expectEqualStrings("masked_assign_bool__false", m2.kernel_name.slice());
    try std.testing.expectEqual(@as(i64, 6), m2.src_batch_size);
}

test "stock_gated_delta & stock_sdpa_blocked (#1369): Stock MLX v0.33.0 decision and kernel-name contract" {
    const gd = qs.mlx.stock_gated_delta;
    const sb = qs.mlx.stock_sdpa_blocked;

    // Supported shapes (gated_delta_update.cpp:54-61).
    try std.testing.expect(gd.supported_gated_delta_shape(16, 128, 32, 128));
    try std.testing.expect(gd.supported_gated_delta_shape(24, 128, 24, 128));
    try std.testing.expect(gd.supported_gated_delta_shape(32, 128, 32, 128));
    try std.testing.expect(gd.supported_gated_delta_shape(16, 128, 48, 128));
    try std.testing.expect(gd.supported_gated_delta_shape(16, 128, 16, 128));
    try std.testing.expect(gd.supported_gated_delta_shape(16, 128, 64, 128));
    try std.testing.expect(!gd.supported_gated_delta_shape(1, 64, 1, 32));
    try std.testing.expect(!gd.supported_gated_delta_shape(8, 128, 16, 128));
    try std.testing.expect(!gd.supported_gated_delta_shape(16, 128, 32, 64));

    // Unsupported shape -> fallback.
    try std.testing.expect((try gd.planGatedDelta(.{
        .dtype = .bfloat16,
        .B = 1,
        .T = 20,
        .Hk = 2,
        .Dk = 64,
        .Hv = 4,
        .Dv = 64,
        .vectorized_g = false,
        .has_mask = false,
        .supports_nax = true,
    })) == .fallback);

    // NAX + T > 8 -> C=16 gated_delta_fused_nax with ckpt=16 and grid=(32, 8, B*Hv).
    const p_nax = (try gd.planGatedDelta(.{
        .dtype = .bfloat16,
        .B = 2,
        .T = 20,
        .Hk = 16,
        .Dk = 128,
        .Hv = 32,
        .Dv = 128,
        .vectorized_g = false,
        .has_mask = false,
        .supports_nax = true,
    })).kernel;
    try std.testing.expectEqual(gd.GatedDeltaKind.nax_chunk, p_nax.kind);
    try std.testing.expectEqualStrings("gated_delta_fused_nax_bfloat16_t_128_128_16_32_16_16", p_nax.fnNameZ());
    try std.testing.expectEqual([3]u32{ 32, 8, 64 }, p_nax.grid);

    // Non-NAX + T > 8 -> C=8 gated_delta_fused_chunk with grid=(32, 16, B*Hv).
    const p_chunk = (try gd.planGatedDelta(.{
        .dtype = .float16,
        .B = 1,
        .T = 9,
        .Hk = 16,
        .Dk = 128,
        .Hv = 16,
        .Dv = 128,
        .vectorized_g = false,
        .has_mask = false,
        .supports_nax = false,
    })).kernel;
    try std.testing.expectEqual(gd.GatedDeltaKind.simd_chunk, p_chunk.kind);
    try std.testing.expectEqualStrings("gated_delta_fused_chunk_float16_t_128_128_16_16_8", p_chunk.fnNameZ());
    try std.testing.expectEqual([3]u32{ 32, 16, 16 }, p_chunk.grid);

    // enable_tf32=false on float32 disables NAX -> C=8 (gated_delta_update.cpp:23).
    const p_f32_notf32 = (try gd.planGatedDelta(.{
        .dtype = .float32,
        .B = 1,
        .T = 20,
        .Hk = 24,
        .Dk = 128,
        .Hv = 24,
        .Dv = 128,
        .vectorized_g = false,
        .has_mask = false,
        .supports_nax = true,
        .enable_tf32 = false,
    })).kernel;
    try std.testing.expectEqual(gd.GatedDeltaKind.simd_chunk, p_f32_notf32.kind);
    try std.testing.expectEqualStrings("gated_delta_fused_chunk_float_128_128_24_24_8", p_f32_notf32.fnNameZ());

    // T <= 8, vectorized_g, or has_mask -> C=1 seq_gated_delta with ckpt=1 and grid=(32, 128, B*Hv).
    const p_seq = (try gd.planGatedDelta(.{
        .dtype = .bfloat16,
        .B = 1,
        .T = 8,
        .Hk = 16,
        .Dk = 128,
        .Hv = 32,
        .Dv = 128,
        .vectorized_g = false,
        .has_mask = false,
        .supports_nax = true,
    })).kernel;
    try std.testing.expectEqual(gd.GatedDeltaKind.seq, p_seq.kind);
    try std.testing.expectEqualStrings("seq_gated_delta_bfloat16_t_128_128_16_32_1", p_seq.fnNameZ());
    try std.testing.expectEqual([3]u32{ 32, 128, 32 }, p_seq.grid);

    const p_vecg = (try gd.planGatedDelta(.{
        .dtype = .bfloat16,
        .B = 1,
        .T = 20,
        .Hk = 16,
        .Dk = 128,
        .Hv = 32,
        .Dv = 128,
        .vectorized_g = true,
        .has_mask = false,
        .supports_nax = true,
    })).kernel;
    try std.testing.expectEqual(gd.GatedDeltaKind.seq, p_vecg.kind);

    const p_mask = (try gd.planGatedDelta(.{
        .dtype = .bfloat16,
        .B = 1,
        .T = 20,
        .Hk = 16,
        .Dk = 128,
        .Hv = 32,
        .Dv = 128,
        .vectorized_g = false,
        .has_mask = true,
        .supports_nax = true,
    })).kernel;
    try std.testing.expectEqual(gd.GatedDeltaKind.seq, p_mask.kind);

    // sdpa_blocked kernel names (`scaled_dot_product_attention.metal:10-25`).
    try std.testing.expectEqualStrings("sdpa_blocked_scale_copy_bfloat16", sb.BlockedDType.bfloat16.scaleCopyKernelName());
    try std.testing.expectEqualStrings("sdpa_blocked_scale_copy_float16", sb.BlockedDType.float16.scaleCopyKernelName());
    try std.testing.expectEqualStrings("sdpa_blocked_causal_mask_bfloat16", sb.BlockedDType.bfloat16.causalMaskKernelName());
    try std.testing.expectEqualStrings("sdpa_blocked_causal_mask_float16", sb.BlockedDType.float16.causalMaskKernelName());
}

test "stock_quantize (#1369): stockQuantizeDims and stockFpQuantKernelName match Stock MLX 0.33.0" {
    // get_quantize_kernel_dims (quantized.cpp:203-233, dequantize=false):
    // per_thread = max(group_size / 32, 1), nthreads = (rows * K) / per_thread, use_2d = nthreads > UINT_MAX.
    const d16 = qs.mlx_mxfp.stockQuantizeDims(32, 64, 16);
    try std.testing.expectEqual(@as(u32, 1), d16.per_thread);
    try std.testing.expectEqual(@as(u64, 2048), d16.nthreads);
    try std.testing.expect(!d16.use_2d);
    try std.testing.expectEqual(@as(u32, 64), d16.gx_2d);

    const d32 = qs.mlx_mxfp.stockQuantizeDims(8, 512, 32);
    try std.testing.expectEqual(@as(u32, 1), d32.per_thread);
    try std.testing.expectEqual(@as(u64, 4096), d32.nthreads);
    try std.testing.expect(!d32.use_2d);

    const d64 = qs.mlx_mxfp.stockQuantizeDims(8, 512, 64);
    try std.testing.expectEqual(@as(u32, 2), d64.per_thread);
    try std.testing.expectEqual(@as(u64, 2048), d64.nthreads);
    try std.testing.expectEqual(@as(u32, 256), d64.gx_2d);

    const d128 = qs.mlx_mxfp.stockQuantizeDims(8, 512, 128);
    try std.testing.expectEqual(@as(u32, 4), d128.per_thread);
    try std.testing.expectEqual(@as(u64, 1024), d128.nthreads);
    try std.testing.expectEqual(@as(u32, 128), d128.gx_2d);

    // 2D grid boundary when nthreads > maxInt(u32):
    const d_2d = qs.mlx_mxfp.stockQuantizeDims(1_048_577, 4096, 32);
    try std.testing.expect(d_2d.use_2d);
    try std.testing.expectEqual(@as(u32, 4096), d_2d.gx_2d);

    // All 12 stock FP quantize kernel names + invalid dtype refusal:
    try std.testing.expectEqualStrings("mxfp8_quantize_float_gs_32_b_8_hgs_0", try qs.mlx_mxfp.stockFpQuantKernelName(.mxfp8, .float32, false));
    try std.testing.expectEqualStrings("mxfp8_quantize_half_gs_32_b_8_hgs_0", try qs.mlx_mxfp.stockFpQuantKernelName(.mxfp8, .float16, false));
    try std.testing.expectEqualStrings("mxfp8_quantize_bfloat16_t_gs_32_b_8_hgs_0", try qs.mlx_mxfp.stockFpQuantKernelName(.mxfp8, .bfloat16, false));
    try std.testing.expectEqualStrings("mxfp4_quantize_float_gs_32_b_4_hgs_0", try qs.mlx_mxfp.stockFpQuantKernelName(.mxfp4, .float32, false));
    try std.testing.expectEqualStrings("mxfp4_quantize_half_gs_32_b_4_hgs_0", try qs.mlx_mxfp.stockFpQuantKernelName(.mxfp4, .float16, false));
    try std.testing.expectEqualStrings("mxfp4_quantize_bfloat16_t_gs_32_b_4_hgs_0", try qs.mlx_mxfp.stockFpQuantKernelName(.mxfp4, .bfloat16, false));
    try std.testing.expectEqualStrings("nvfp4_quantize_float_gs_16_b_4_hgs_0", try qs.mlx_mxfp.stockFpQuantKernelName(.nvfp4, .float32, false));
    try std.testing.expectEqualStrings("nvfp4_quantize_half_gs_16_b_4_hgs_0", try qs.mlx_mxfp.stockFpQuantKernelName(.nvfp4, .float16, false));
    try std.testing.expectEqualStrings("nvfp4_quantize_bfloat16_t_gs_16_b_4_hgs_0", try qs.mlx_mxfp.stockFpQuantKernelName(.nvfp4, .bfloat16, false));
    try std.testing.expectEqualStrings("nvfp4_quantize_float_gs_16_b_4_hgs_1", try qs.mlx_mxfp.stockFpQuantKernelName(.nvfp4, .float32, true));
    try std.testing.expectEqualStrings("nvfp4_quantize_half_gs_16_b_4_hgs_1", try qs.mlx_mxfp.stockFpQuantKernelName(.nvfp4, .float16, true));
    try std.testing.expectEqualStrings("nvfp4_quantize_bfloat16_t_gs_16_b_4_hgs_1", try qs.mlx_mxfp.stockFpQuantKernelName(.nvfp4, .bfloat16, true));
    try std.testing.expectError(qs.Error.InvalidDType, qs.mlx_mxfp.stockFpQuantKernelName(.mxfp8, .int32, false));
}

test "stock_conv.dispatch_conv_1D matches stock MLX 0.33.0 conv_1D_gpu dispatch rules (#1369)" {
    const sc = qs.mlx.stock_conv;
    const Route = union(enum) { one: sc.Route1D, two: sc.Route2D };
    const mk = struct {
        fn call(
            dt: sc.FloatDType,
            n: i32,
            l_in: i32,
            c_in: i32,
            c_out: i32,
            k_w: i32,
            stride: i32,
            pad: i32,
            dil: i32,
            groups: i32,
        ) !Route {
            const l_out: i32 = @divFloor(l_in + 2 * pad - dil * (k_w - 1) - 1, stride) + 1;
            const cpg: i64 = @divExact(c_in, groups);
            const r = try sc.dispatch_conv_1D(dt, .{
                .N = n,
                .C = c_in,
                .O = c_out,
                .iS = .{l_in},
                .wS = .{k_w},
                .oS = .{l_out},
                .str = .{stride},
                .pad = .{pad},
                .kdil = .{dil},
                .idil = .{1},
                .in_strides = .{ @as(i64, l_in) * c_in, c_in, 1 },
                .wt_strides = .{ @as(i64, k_w) * cpg, cpg, 1 },
                .out_strides = .{ @as(i64, l_out) * c_out, c_out, 1 },
                .groups = groups,
                .flip = false,
            });
            return switch (r) {
                .as_2d => |p| .{ .two = try sc.dispatch_conv_2D(dt, p, .{ .max_buffer_length = 1 << 36, .recommended_max_working_set_size = 1 << 36 }) },
                else => .{ .one = r },
            };
        }
    }.call;

    // 1. Qwen3.5 hot depthwise bf16 [1, 2051, 8192], w [8192, 4, 1], groups=8192 -> depthwise_conv_1d_bfloat16
    {
        const r = try mk(.bfloat16, 1, 2051, 8192, 8192, 4, 1, 0, 1, 8192);
        try std.testing.expect(r.one == .depthwise_1d);
        try std.testing.expectEqualStrings("depthwise_conv_1d_bfloat16", r.one.depthwise_1d.kernel_name.slice());
        try std.testing.expectEqual([3]u32{ 8192, 2048, 1 }, r.one.depthwise_1d.grid);
    }

    // 2. Depthwise stride=2, K<=7, C%8==0 -> depthwise_conv_2d_float16
    {
        const r = try mk(.float16, 2, 16, 16, 16, 5, 2, 1, 1, 16);
        try std.testing.expect(r.two == .depthwise_2d);
        try std.testing.expectEqualStrings("depthwise_conv_2d_float16", r.two.depthwise_2d.kernelName().slice());
        try std.testing.expectEqual([3]u32{ 2, 1, 4 }, try r.two.depthwise_2d.grid());
    }

    // 3. Implicit GEMM 2D (aligned C=16, O=32, small filter K=4) -> channel_l_filter_s
    {
        const r = try mk(.bfloat16, 2, 20, 16, 32, 4, 1, 1, 1, 1);
        try std.testing.expect(r.two == .implicit);
        try std.testing.expectEqualStrings("implicit_gemm_conv_2d_bfloat16_bm32_bn32_bk16_wm2_wn2_channel_l_filter_s", r.two.implicit.kernel_name.slice());
    }

    // 4. Implicit GEMM 2D grouped small channel (C=6, O=4, groups=2 => C_per_group=3, O_per_group=2) -> channel_3_filter_l
    {
        const r = try mk(.float32, 2, 7, 6, 4, 3, 2, 1, 2, 2);
        try std.testing.expect(r.two == .implicit);
        try std.testing.expectEqualStrings("implicit_gemm_conv_2d_float32_bm32_bn8_bk16_wm4_wn1_channel_3_filter_l", r.two.implicit.kernel_name.slice());
    }

    // 5. pad_in_channels_2d: groups=1, C=8, O=16, stride=1, N*L_out>=256, K>=9
    {
        const r = try mk(.float16, 2, 140, 8, 16, 9, 1, 4, 1, 1);
        try std.testing.expect(r.two == .pad_in_channels);
        try std.testing.expectEqual(@as(i32, 8), r.two.pad_in_channels.extra_c);
        try std.testing.expectEqualStrings("implicit_gemm_conv_2d_float16_bm32_bn8_bk16_wm4_wn1_channel_l_filter_s", r.two.pad_in_channels.inner.kernel_name.slice());
    }

    // 6. implicit_2d_general: groups=1, C=8, O=16, N*L_out>=256, K<9 (so not padded)
    {
        const r = try mk(.float32, 2, 140, 8, 16, 5, 1, 2, 1, 1);
        try std.testing.expect(r.two == .general);
        try std.testing.expectEqual(false, r.two.general.align_C);
        try std.testing.expectEqualStrings("implicit_gemm_conv_2d_general_float32_bm32_bn32_bk16_wm2_wn2", r.two.general.kernel_name.slice());
    }

    // 7. explicit_nd2: groups=1, C=8, O=16, N*L_out<256
    {
        const r = try mk(.bfloat16, 2, 10, 8, 16, 3, 1, 0, 1, 1);
        try std.testing.expect(r.two == .explicit);
        try std.testing.expectEqualStrings("naive_unfold_nd_bfloat16_2", r.two.explicit.kernel_name.slice());
    }

    // 8. explicit_nd1: groups=1, unaligned C=5, O=7
    {
        const r = try mk(.float16, 2, 11, 5, 7, 3, 1, 1, 1, 1);
        try std.testing.expect(r.one == .explicit);
        try std.testing.expectEqualStrings("naive_unfold_nd_float16_1", r.one.explicit.kernel_name.slice());
    }

    // 9. explicit_group_nd1: groups=3, unaligned C_per_group=5, O_per_group=7
    {
        const r = try mk(.bfloat16, 2, 11, 15, 21, 3, 1, 1, 1, 3);
        try std.testing.expect(r.one == .explicit);
        try std.testing.expectEqualStrings("naive_unfold_transpose_nd_bfloat16_1", r.one.explicit.kernel_name.slice());
        try std.testing.expectEqual(@as(i32, 3), r.one.explicit.conv_params.groups);
    }

    // 10. Depthwise with padding > 0 and K > L_out falls through to dispatch_conv_2D_gpu (not depthwise_1d)
    {
        const r = try mk(.float32, 1, 3, 8, 8, 5, 1, 2, 1, 8);
        try std.testing.expect(r.two == .depthwise_2d);
    }
}

test "stock_route (#1000): non-NAX plain MXFP8 and MXFP4 quantized_matmul routing" {
    const sr = qs.mlx.stock_route;

    const base_m4: sr.QmmCall = .{
        .mode = .mxfp8,
        .dtype = .bfloat16,
        .bits = 8,
        .group_size = 32,
        .transpose = true,
        .m = 1,
        .n = 256,
        .k = 256,
        .x_offset = 0,
        .w_offset = 0,
        .supports_nax = false,
        .enable_tf32 = true,
        .arch_gen = 16,
        .arch_size = 's',
        .gpu_cores = 40,
    };

    // 1. Both #1000 rows on non-NAX (M4 Max and Apple Paravirtual arch_gen=0) route to Stock mxfp8_qmm_t.
    for ([_]struct { gen: u32, size: u8 }{ .{ .gen = 16, .size = 's' }, .{ .gen = 0, .size = 0 } }) |arch| {
        var c1 = base_m4;
        c1.arch_gen = arch.gen;
        c1.arch_size = arch.size;
        c1.m = 1920;
        c1.n = 1024;
        c1.k = 128;
        const p1 = sr.routeQmm(c1).stock;
        try std.testing.expectEqual(qs.metal_units.UnitId.kg_ops_mlx_all_fp_quantized, p1.unit);
        try std.testing.expectEqual(qs.MathMode.mlx_stock, p1.math_mode);
        try std.testing.expectEqual(@as(u32, 1), p1.split_k);
        try std.testing.expectEqualStrings("mxfp8_qmm_t_bfloat16_t_gs_32_b_8_hgs_0_alN_1_batch_0_bm_32_bn_32", p1.kernel_name.slice());

        var c2 = c1;
        c2.m = 1024;
        c2.n = 1280;
        c2.k = 64;
        const p2 = sr.routeQmm(c2).stock;
        try std.testing.expectEqualStrings("mxfp8_qmm_t_bfloat16_t_gs_32_b_8_hgs_0_alN_1_batch_0_bm_32_bn_32", p2.kernel_name.slice());
    }

    // 2. qmv_quad (K=64/128, has_third_input=false), qmv_fast (pr_0/pr_1), qmv (unaligned K).
    {
        var c = base_m4;
        c.k = 128;
        const pq = sr.routeQmm(c).stock;
        try std.testing.expect(!pq.has_third_input);
        try std.testing.expectEqualStrings("mxfp8_qmv_quad_bfloat16_t_gs_32_b_8_d_128_batch_0", pq.kernel_name.slice());

        c.k = 256;
        c.n = 260;
        const pf = sr.routeQmm(c).stock;
        try std.testing.expect(pf.has_third_input);
        try std.testing.expectEqualStrings("mxfp8_qmv_fast_bfloat16_t_gs_32_b_8_hgs_0_batch_0_pr_1_r_4", pf.kernel_name.slice());

        c.k = 320;
        c.n = 256;
        try std.testing.expectEqualStrings("mxfp8_qmv_bfloat16_t_gs_32_b_8_hgs_0_batch_0_pr_0_r_4", sr.routeQmm(c).stock.kernel_name.slice());
    }

    // 3. fp qmv_wide: runs on ALL gens (even gen 13 and Paravirtual 0), tile_cap=5, kl=16, rows_per_tg=4.
    {
        var c = base_m4;
        c.arch_gen = 0;
        c.arch_size = 0;
        c.m = 4;
        c.n = 256;
        c.k = 256;
        const pw4 = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("mxfp8_qmv_wide_bfloat16_t_gs_32_b_8_hgs_0_nv_4_kl_16_batch_0", pw4.kernel_name.slice());
        try std.testing.expectEqual([3]u32{ 1, 64, 1 }, pw4.grid);

        c.m = 8;
        const pw8 = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("mxfp8_qmv_wide_bfloat16_t_gs_32_b_8_hgs_0_nv_4_kl_16_batch_0", pw8.kernel_name.slice());
        try std.testing.expectEqual([3]u32{ 2, 64, 1 }, pw8.grid);
    }

    // 4. fp qmv_mma: min_rows=6 (M=5 stays on qmv_wide!), wk=8 on gen>=15 vs wk=4 on gen<15, tm=1/2.
    {
        var c = base_m4;
        c.mode = .mxfp4;
        c.bits = 4;
        c.n = 2048;
        c.k = 2048;
        c.m = 5;
        try std.testing.expectEqualStrings("mxfp4_qmv_wide_bfloat16_t_gs_32_b_4_hgs_0_nv_5_kl_16_batch_0", sr.routeQmm(c).stock.kernel_name.slice());

        c.m = 6;
        const pm_g16 = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("mxfp4_qmv_mma_bfloat16_t_gs_32_b_4_hgs_0_wk_8_bn_16_tm_1", pm_g16.kernel_name.slice());
        try std.testing.expectEqual([3]u32{ 32, 8, 1 }, pm_g16.group_dims);

        c.m = 10;
        c.arch_gen = 14;
        const pm_g14 = sr.routeQmm(c).stock;
        try std.testing.expectEqualStrings("mxfp4_qmv_mma_bfloat16_t_gs_32_b_4_hgs_0_wk_4_bn_16_tm_2", pm_g14.kernel_name.slice());
        try std.testing.expectEqual([3]u32{ 32, 4, 1 }, pm_g14.group_dims);
    }

    // 5. non-NAX split-K and Fp4HalfLoader 64x64 tile (`mxfp4`, `float16`).
    {
        var c = base_m4;
        c.m = 32;
        c.n = 256;
        c.k = 2048;
        const psk = sr.routeQmm(c).stock;
        try std.testing.expect(psk.split_k > 1);
        try std.testing.expectEqualStrings("mxfp8_qmm_t_splitk_bfloat16_t_gs_32_b_8_hgs_0_alN_1_batch_0_bm_32_bn_32", psk.kernel_name.slice());

        var cf = base_m4;
        cf.mode = .mxfp4;
        cf.bits = 4;
        cf.dtype = .float16;
        cf.m = 512;
        cf.n = 2048;
        cf.k = 1024;
        const p64 = sr.routeQmm(cf).stock;
        try std.testing.expectEqualStrings("mxfp4_qmm_t_float16_t_gs_32_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64", p64.kernel_name.slice());
        try std.testing.expectEqual([3]u32{ 32, 8, 1 }, p64.grid);
    }

    // 6. Non-transposed: qmm_n (M>=4), qvm (M<4, K<1024), qvm_splitk (M<4, K>=1024 -> spk=8 / K>8192 -> spk=32).
    {
        var c = base_m4;
        c.transpose = false;
        c.m = 16;
        c.n = 256;
        c.k = 256;
        try std.testing.expectEqualStrings("mxfp8_qmm_n_bfloat16_t_gs_32_b_8_hgs_0_alN_0_batch_0_bm_32_bn_32", sr.routeQmm(c).stock.kernel_name.slice());

        c.m = 2;
        c.k = 512;
        try std.testing.expectEqualStrings("mxfp8_qvm_bfloat16_t_gs_32_b_8_hgs_0_batch_0", sr.routeQmm(c).stock.kernel_name.slice());

        c.k = 2048;
        try std.testing.expectEqualStrings("mxfp8_qvm_splitk_bfloat16_t_gs_32_b_8_hgs_0_spk_8", sr.routeQmm(c).stock.kernel_name.slice());

        c.k = 9216;
        try std.testing.expectEqualStrings("mxfp8_qvm_splitk_bfloat16_t_gs_32_b_8_hgs_0_spk_32", sr.routeQmm(c).stock.kernel_name.slice());
    }

    // 7. NAX devices (`supports_nax=true`) route directly to Stock MLX's `.kg_ops_mlx_all_fp_quantized{,_nax}` kernels (#1468 Row 1).
    {
        var c = base_m4;
        c.supports_nax = true;
        c.arch_gen = 17;
        c.m = 1920;
        c.n = 1024;
        c.k = 128;
        try std.testing.expectEqual(std.meta.Tag(sr.MlxQmmChoice).qmm_t_nax, std.meta.activeTag(sr.chooseQmm(c)));
        const pn = sr.routeQmm(c).stock;
        try std.testing.expectEqual(qs.metal_units.UnitId.kg_ops_mlx_all_fp_quantized_nax, pn.unit);
        try std.testing.expectEqualStrings("mxfp8_qmm_t_nax_bfloat16_t_gs_32_b_8_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", pn.kernel_name.slice());

        c.m = 1;
        c.n = 64;
        c.k = 64;
        try std.testing.expectEqual(std.meta.Tag(sr.MlxQmmChoice).qmv_quad, std.meta.activeTag(sr.chooseQmm(c)));
        try std.testing.expectEqualStrings("mxfp8_qmv_quad_bfloat16_t_gs_32_b_8_d_64_batch_0", sr.routeQmm(c).stock.kernel_name.slice());

        c.m = 4;
        c.k = 256;
        try std.testing.expectEqual(std.meta.Tag(sr.MlxQmmChoice).qmv_wide, std.meta.activeTag(sr.chooseQmm(c)));
        try std.testing.expectEqualStrings("mxfp8_qmv_wide_bfloat16_t_gs_32_b_8_hgs_0_nv_4_kl_16_batch_0", sr.routeQmm(c).stock.kernel_name.slice());

        c.transpose = false;
        c.m = 8;
        c.k = 64;
        try std.testing.expectEqual(std.meta.Tag(sr.MlxQmmChoice).qmm_n, std.meta.activeTag(sr.chooseQmm(c)));
        try std.testing.expectEqualStrings("mxfp8_qmm_n_bfloat16_t_gs_32_b_8_hgs_0_alN_0_batch_0_bm_32_bn_32", sr.routeQmm(c).stock.kernel_name.slice());
    }
}

test "stock_matmul_ext (#1369): segmented_mm, block_masked_mm/gemv_masked, gather_mm routing" {
    const sm = qs.mlx.stock_matmul_ext;

    // 1. segmented_mm: NAX (bk=64/128/256) vs non-NAX (GEMM_TPARAM_MACRO).
    {
        const p_nax_64 = sm.planSegmentedMm(.{
            .dtype = .bfloat16,
            .m = 64,
            .n = 64,
            .k = 128,
            .batch_size_out = 2,
            .transpose_a = false,
            .transpose_b = true,
            .segments_contiguous = true,
            .supports_nax = true,
            .enable_tf32 = true,
            .arch_size = 's',
        });
        try std.testing.expectEqual(qs.metal_units.UnitId.kg_ops_mlx_steel_gemm_segmented_nax, p_nax_64.unit);
        try std.testing.expectEqual(@as(u32, 64), p_nax_64.bk);
        try std.testing.expectEqualStrings("steel_segmented_mm_nax_nt_bfloat16_bfloat16_bm64_bn64_bk64_wm2_wn2", p_nax_64.kernel_name.slice());

        const p_nax_256 = sm.planSegmentedMm(.{
            .dtype = .float16,
            .m = 128,
            .n = 128,
            .k = 260,
            .batch_size_out = 1,
            .transpose_a = true,
            .transpose_b = true,
            .segments_contiguous = false,
            .supports_nax = true,
            .enable_tf32 = true,
            .arch_size = 's',
        });
        try std.testing.expectEqual(@as(u32, 256), p_nax_256.bk);
        try std.testing.expect(!p_nax_256.segments_contiguous);
        try std.testing.expectEqualStrings("steel_segmented_mm_nax_tt_float16_float16_bm64_bn64_bk256_wm2_wn2", p_nax_256.kernel_name.slice());

        const p_non_nax = sm.planSegmentedMm(.{
            .dtype = .float32,
            .m = 19,
            .n = 37,
            .k = 70,
            .batch_size_out = 2,
            .transpose_a = false,
            .transpose_b = true,
            .segments_contiguous = true,
            .supports_nax = false,
            .enable_tf32 = true,
            .arch_size = 's',
        });
        try std.testing.expectEqual(qs.metal_units.UnitId.kg_ops_mlx_steel_gemm_segmented, p_non_nax.unit);
        try std.testing.expectEqualStrings("steel_segmented_mm_nt_float32_float32_bm64_bn64_bk16_wm2_wn2", p_non_nax.kernel_name.slice());
    }

    // 2. block_masked_mm: gemv_masked (M=1/N=1, incl. tn=1 small-N) vs steel_gemm_block.
    {
        const p_gemv = sm.planBlockMaskedMm(.{
            .dtype = .bfloat16,
            .block_size = 32,
            .out_mask = .bool_,
            .op_mask = .nomask,
            .m = 1,
            .n = 3,
            .k = 132,
            .transpose_a = false,
            .transpose_b = false,
            .batch_ndim = 1,
            .batch_size_out = 1,
        }).gemv_masked;
        try std.testing.expect(p_gemv.transpose_mat);
        try std.testing.expectEqualStrings("gemv_t_outmask_bool__opmask_nomask_bfloat16_bm1_bn1_sm8_sn4_tm4_tn1_nc0", p_gemv.kernel_name.slice());

        const p_steel = sm.planBlockMaskedMm(.{
            .dtype = .bfloat16,
            .block_size = 64,
            .out_mask = .bool_,
            .op_mask = .bool_,
            .m = 70,
            .n = 95,
            .k = 130,
            .transpose_a = false,
            .transpose_b = true,
            .batch_ndim = 1,
            .batch_size_out = 1,
        }).steel_masked;
        try std.testing.expectEqualStrings(
            "steel_gemm_block_outmask_bool__opmask_bool__nt_bfloat16_bfloat16_bm64_bn64_bk16_wm2_wn2_MN_naligned_K_naligned",
            p_steel.kernel_name.slice(),
        );
    }

    // 3. gather_mm: rhs_nax (bm=16/32/64), rhs non-NAX, gather_mv, gather_mm_wide, steel_gather_mm.
    {
        const p_rhs_nax_16 = sm.planGatherMmRhs(.bfloat16, 12, 64, 64, 4, false, true, true);
        try std.testing.expectEqual(qs.metal_units.UnitId.kg_ops_mlx_steel_gemm_gather_nax, p_rhs_nax_16.unit);
        try std.testing.expectEqual(@as(u32, 16), p_rhs_nax_16.bm);
        try std.testing.expectEqualStrings("steel_gather_mm_rhs_nax_nn_bfloat16_bfloat16_bm16_bn128_bk128_wm1_wn4", p_rhs_nax_16.kernel_name.slice());

        const p_rhs_nax_64 = sm.planGatherMmRhs(.float16, 400, 96, 128, 4, true, true, true);
        try std.testing.expectEqual(@as(u32, 64), p_rhs_nax_64.bm);
        try std.testing.expectEqualStrings("steel_gather_mm_rhs_nax_nt_float16_float16_bm64_bn128_bk128_wm2_wn4", p_rhs_nax_64.kernel_name.slice());

        const p_rhs_non_nax = sm.planGatherMmRhs(.float32, 40, 37, 70, 3, true, false, true);
        try std.testing.expectEqual(qs.metal_units.UnitId.kg_ops_mlx_steel_gemm_gather, p_rhs_non_nax.unit);
        try std.testing.expectEqualStrings("steel_gather_mm_rhs_nt_float32_float32_bm16_bn64_bk16_wm1_wn2", p_rhs_non_nax.kernel_name.slice());

        const p_mv = sm.planGatherMv(.bfloat16, 67, 132, 4, false, true);
        try std.testing.expect(!p_mv.transpose_mat);
        try std.testing.expectEqualStrings("gemv_gather_bfloat16_bm4_bn1_sm1_sn32_tm4_tn4", p_mv.kernel_name.slice());

        const a_bstr = [_]i64{4 * 64};
        const b_bstr = [_]i64{64 * 64};
        const p_wide = sm.planGatherMmWide(.bfloat16, 4, 64, 64, 3, 64, 64, 0, 0, &a_bstr, &b_bstr, 17).?;
        try std.testing.expectEqualStrings("gemv_wide_gather_bfloat16_nv4_kl32", p_wide.kernel_name.slice());

        const p_steel = sm.planGatherMmSteel(.float16, 17, 35, 68, 2, 6, true, false, 's');
        try std.testing.expect(p_steel.has_batch);
        try std.testing.expectEqualStrings("steel_gather_mm_tn_float16_float16_bm64_bn64_bk16_wm1_wn2", p_steel.kernel_name.slice());
    }
}

test "compile_fuse (#1351): prebuilt activation chain matcher and stock_binary routing" {
    const cf = qs.mlx.compile_fuse;
    const sb = qs.mlx.stock_binary;

    for ([_]qs.DType{ .bfloat16, .float16, .float32 }) |dt| {
        const s = struct {
            fn sc(d: qs.DType, v: f32) cf.Operand {
                return .{ .scalar_bits = cf.f32ToDTypeBits(d, v).? };
            }
        };
        const dts1 = [_]qs.DType{dt};
        const dts2 = [_]qs.DType{ dt, dt };

        // 1. silu(x) = x * sigmoid(x) and commutative sigmoid(x) * x
        {
            const n = [_]cf.TapeNode{
                .{ .op = .sigmoid, .dtype = dt, .lhs = .{ .input = 0 } },
                .{ .op = .multiply, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = .{ .node = 0 } },
            };
            const m = cf.matchChain(&n, 1, &dts1) orelse return error.ExpectedMatch;
            try std.testing.expectEqual(cf.ChainKind.silu, m.kind);
            try std.testing.expectEqual(@as(u16, 0), m.in0);
            try std.testing.expectEqual(@as(?u16, null), m.in1);

            const n_rev = [_]cf.TapeNode{
                .{ .op = .sigmoid, .dtype = dt, .lhs = .{ .input = 0 } },
                .{ .op = .multiply, .dtype = dt, .lhs = .{ .node = 0 }, .rhs = .{ .input = 0 } },
            };
            try std.testing.expectEqual(cf.ChainKind.silu, (cf.matchChain(&n_rev, 1, &dts1) orelse return error.ExpectedMatch).kind);

            // Different operands: b * sigmoid(a) must NOT match silu.
            const n_bad = [_]cf.TapeNode{
                .{ .op = .sigmoid, .dtype = dt, .lhs = .{ .input = 0 } },
                .{ .op = .multiply, .dtype = dt, .lhs = .{ .input = 1 }, .rhs = .{ .node = 0 } },
            };
            try std.testing.expectEqual(@as(?cf.MatchResult, null), cf.matchChain(&n_bad, 1, &dts2));
        }

        // 2. swiglu(gate, x) = silu(gate) * x and x * silu(gate)
        {
            const n = [_]cf.TapeNode{
                .{ .op = .sigmoid, .dtype = dt, .lhs = .{ .input = 0 } },
                .{ .op = .multiply, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = .{ .node = 0 } },
                .{ .op = .multiply, .dtype = dt, .lhs = .{ .node = 1 }, .rhs = .{ .input = 1 } },
            };
            const m = cf.matchChain(&n, 2, &dts2) orelse return error.ExpectedMatch;
            try std.testing.expectEqual(cf.ChainKind.swiglu, m.kind);
            try std.testing.expectEqual(@as(u16, 0), m.in0);
            try std.testing.expectEqual(@as(?u16, 1), m.in1);

            // Reversed outer multiply: x * silu(gate) keeps in0 = gate, in1 = x.
            const n_rev = [_]cf.TapeNode{
                .{ .op = .sigmoid, .dtype = dt, .lhs = .{ .input = 1 } },
                .{ .op = .multiply, .dtype = dt, .lhs = .{ .input = 1 }, .rhs = .{ .node = 0 } },
                .{ .op = .multiply, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = .{ .node = 1 } },
            };
            const mr = cf.matchChain(&n_rev, 2, &dts2) orelse return error.ExpectedMatch;
            try std.testing.expectEqual(cf.ChainKind.swiglu, mr.kind);
            try std.testing.expectEqual(@as(u16, 1), mr.in0);
            try std.testing.expectEqual(@as(?u16, 0), mr.in1);

            // Mixed input dtype must refuse fusion.
            const dts_mix = [_]qs.DType{ dt, if (dt == .float32) .bfloat16 else .float32 };
            try std.testing.expectEqual(@as(?cf.MatchResult, null), cf.matchChain(&n, 2, &dts_mix));
        }

        // 3. gelu(x) = x * (1 + erf(x / sqrt(2))) / 2
        {
            const n = [_]cf.TapeNode{
                .{ .op = .divide, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = s.sc(dt, 1.4142135623730951) },
                .{ .op = .erf, .dtype = dt, .lhs = .{ .node = 0 } },
                .{ .op = .add, .dtype = dt, .lhs = s.sc(dt, 1.0), .rhs = .{ .node = 1 } },
                .{ .op = .multiply, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = .{ .node = 2 } },
                .{ .op = .divide, .dtype = dt, .lhs = .{ .node = 3 }, .rhs = s.sc(dt, 2.0) },
            };
            try std.testing.expectEqual(cf.ChainKind.gelu, (cf.matchChain(&n, 4, &dts1) orelse return error.ExpectedMatch).kind);

            // Wrong divisor constant must NOT match.
            var n_bad = n;
            n_bad[0].rhs = s.sc(dt, 2.0);
            try std.testing.expectEqual(@as(?cf.MatchResult, null), cf.matchChain(&n_bad, 4, &dts1));
        }

        // 4. gelu_approx(x) (MLX v0.33.0 clip + stop_gradient) and geglu(gate, x)
        {
            const n = [_]cf.TapeNode{
                .{ .op = .maximum, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = s.sc(dt, -10.0) },
                .{ .op = .minimum, .dtype = dt, .lhs = .{ .node = 0 }, .rhs = s.sc(dt, 10.0) },
                .{ .op = .power, .dtype = dt, .lhs = .{ .node = 1 }, .rhs = s.sc(dt, 3.0) },
                .{ .op = .multiply, .dtype = dt, .lhs = s.sc(dt, 0.044715), .rhs = .{ .node = 2 } },
                .{ .op = .add, .dtype = dt, .lhs = .{ .node = 1 }, .rhs = .{ .node = 3 } },
                .{ .op = .multiply, .dtype = dt, .lhs = s.sc(dt, 0.7978845608028654), .rhs = .{ .node = 4 } },
                .{ .op = .tanh, .dtype = dt, .lhs = .{ .node = 5 } },
                .{ .op = .add, .dtype = dt, .lhs = s.sc(dt, 1.0), .rhs = .{ .node = 6 } },
                .{ .op = .stop_gradient, .dtype = dt, .lhs = .{ .node = 7 } },
                .{ .op = .multiply, .dtype = dt, .lhs = s.sc(dt, 0.5), .rhs = .{ .input = 0 } },
                .{ .op = .multiply, .dtype = dt, .lhs = .{ .node = 9 }, .rhs = .{ .node = 8 } },
                .{ .op = .multiply, .dtype = dt, .lhs = s.sc(dt, 0.5), .rhs = .{ .node = 1 } },
                .{ .op = .subtract, .dtype = dt, .lhs = .{ .node = 7 }, .rhs = .{ .node = 8 } },
                .{ .op = .multiply, .dtype = dt, .lhs = .{ .node = 11 }, .rhs = .{ .node = 12 } },
                .{ .op = .add, .dtype = dt, .lhs = .{ .node = 10 }, .rhs = .{ .node = 13 } },
                .{ .op = .multiply, .dtype = dt, .lhs = .{ .node = 14 }, .rhs = .{ .input = 1 } },
            };
            try std.testing.expectEqual(cf.ChainKind.gelu_approx, (cf.matchChain(n[0..15], 14, &dts1) orelse return error.ExpectedMatch).kind);
            const mg = cf.matchChain(&n, 15, &dts2) orelse return error.ExpectedMatch;
            try std.testing.expectEqual(cf.ChainKind.geglu, mg.kind);
            try std.testing.expectEqual(@as(u16, 0), mg.in0);
            try std.testing.expectEqual(@as(?u16, 1), mg.in1);

            // Mutating clip upper bound from 10 to 9 must refuse fusion.
            var n_bad = n;
            n_bad[1].rhs = s.sc(dt, 9.0);
            try std.testing.expectEqual(@as(?cf.MatchResult, null), cf.matchChain(n_bad[0..15], 14, &dts1));
        }

        // 5. gelu_approx_plain and gelu_fast_approx
        {
            const n_plain = [_]cf.TapeNode{
                .{ .op = .power, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = s.sc(dt, 3.0) },
                .{ .op = .multiply, .dtype = dt, .lhs = s.sc(dt, 0.044715), .rhs = .{ .node = 0 } },
                .{ .op = .add, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = .{ .node = 1 } },
                .{ .op = .multiply, .dtype = dt, .lhs = s.sc(dt, 0.7978845608028654), .rhs = .{ .node = 2 } },
                .{ .op = .tanh, .dtype = dt, .lhs = .{ .node = 3 } },
                .{ .op = .add, .dtype = dt, .lhs = s.sc(dt, 1.0), .rhs = .{ .node = 4 } },
                .{ .op = .multiply, .dtype = dt, .lhs = s.sc(dt, 0.5), .rhs = .{ .input = 0 } },
                .{ .op = .multiply, .dtype = dt, .lhs = .{ .node = 6 }, .rhs = .{ .node = 5 } },
            };
            try std.testing.expectEqual(cf.ChainKind.gelu_approx_plain, (cf.matchChain(&n_plain, 7, &dts1) orelse return error.ExpectedMatch).kind);

            const n_fast = [_]cf.TapeNode{
                .{ .op = .multiply, .dtype = dt, .lhs = s.sc(dt, 1.702), .rhs = .{ .input = 0 } },
                .{ .op = .sigmoid, .dtype = dt, .lhs = .{ .node = 0 } },
                .{ .op = .multiply, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = .{ .node = 1 } },
            };
            try std.testing.expectEqual(cf.ChainKind.gelu_fast_approx, (cf.matchChain(&n_fast, 2, &dts1) orelse return error.ExpectedMatch).kind);
        }

        // 6. stock_binary unit mapping & kernel names for fused binary ops
        const shp = [_]i32{ 2, 16 };
        const str = [_]i64{ 16, 1 };
        const dense: sb.ArrayLayout = .{ .data_size = 32, .contiguous = true, .row_contiguous = true, .col_contiguous = false };
        const p_swi = sb.planBinary(.fused_swiglu, dt, 2, &shp, &str, &str, dense, dense, 32) orelse return error.ExpectedPlan;
        try std.testing.expect(std.mem.startsWith(u8, p_swi.fnNameZ(), "vv_FusedSwiglu"));
        const p_geg = sb.planBinary(.fused_geglu, dt, 2, &shp, &str, &str, dense, dense, 32) orelse return error.ExpectedPlan;
        try std.testing.expect(std.mem.startsWith(u8, p_geg.fnNameZ(), "vv_FusedGeglu"));
    }

    // Fused binary ops reject non-float dtypes cleanly.
    try std.testing.expect(!sb.hasStockKernel(.fused_swiglu, .int32));
    try std.testing.expect(!sb.hasStockKernel(.fused_geglu, .bool_));
}

test "#1369: captureStart / captureStop route through hal.VTable and QsBackendVTable C bridge" {
    const hal = qs.backend;
    const reg = hal.registry;
    const Rec = struct {
        var start_calls: usize = 0;
        var stop_calls: usize = 0;
        var last_dev: usize = 0;
        var last_path_buf: [64]u8 = @splat(0);
        var last_path_len: usize = 0;
        var fail_start: bool = false;

        fn reset() void {
            start_calls = 0;
            stop_calls = 0;
            last_dev = 0;
            last_path_buf = @splat(0);
            last_path_len = 0;
            fail_start = false;
        }
        fn capStart(dev: *anyopaque, path: [:0]const u8) qs.Error!void {
            start_calls += 1;
            last_dev = @intFromPtr(dev);
            const n = @min(path.len, last_path_buf.len);
            @memcpy(last_path_buf[0..n], path[0..n]);
            last_path_len = n;
            if (fail_start) return qs.Error.CaptureStartFailed;
        }
        fn capStop(dev: *anyopaque) void {
            stop_calls += 1;
            last_dev = @intFromPtr(dev);
        }
    };

    const vt_src: hal.VTable = comptime blk: {
        var v = hal.stubVTable(.metal);
        v.captureStart = Rec.capStart;
        v.captureStop = Rec.capStop;
        break :blk v;
    };
    const exported = reg.exportZigVTable(&vt_src, "0.1.0");
    try std.testing.expect(exported.capture_start != null);
    try std.testing.expect(exported.capture_stop != null);

    // Exported C wrapper guards null device and treats null path as "".
    Rec.reset();
    const dummy_dev: *anyopaque = @ptrFromInt(0x4242);
    try std.testing.expectEqual(@as(c_int, -1), exported.capture_start.?(null, ""));
    try std.testing.expectEqual(@as(usize, 0), Rec.start_calls);
    try std.testing.expectEqual(@as(c_int, 0), exported.capture_start.?(dummy_dev, null));
    try std.testing.expectEqual(@as(usize, 1), Rec.start_calls);
    try std.testing.expectEqual(@as(usize, 0), Rec.last_path_len);

    // Dynamic VTable trampoline forwards empty path, non-empty path, failure, and stop.
    reg.registerCBridgeForTest(.metal, &exported);
    defer reg.registerCBridgeForTest(.metal, null);
    const dyn_vt = try hal.getVTable(.metal);

    Rec.reset();
    try dyn_vt.captureStart.?(dummy_dev, "");
    try std.testing.expectEqual(@as(usize, 1), Rec.start_calls);
    try std.testing.expectEqual(@as(usize, 0x4242), Rec.last_dev);
    try std.testing.expectEqualStrings("", Rec.last_path_buf[0..Rec.last_path_len]);

    try dyn_vt.captureStart.?(dummy_dev, "/tmp/trace.gputrace");
    try std.testing.expectEqual(@as(usize, 2), Rec.start_calls);
    try std.testing.expectEqualStrings("/tmp/trace.gputrace", Rec.last_path_buf[0..Rec.last_path_len]);

    Rec.fail_start = true;
    try std.testing.expectError(qs.Error.CaptureStartFailed, dyn_vt.captureStart.?(dummy_dev, ""));
    try std.testing.expectEqual(@as(usize, 3), Rec.start_calls);

    dyn_vt.captureStop.?(dummy_dev);
    try std.testing.expectEqual(@as(usize, 1), Rec.stop_calls);
    try std.testing.expectEqual(@as(usize, 0x4242), Rec.last_dev);

    // mlx_metal_set_metallib_path is accepted with no effect (kernels are embedded).
    try std.testing.expectEqual(@as(c_int, 0), qs.mlx.mlx_metal_set_metallib_path(""));
    try std.testing.expectEqual(@as(c_int, 0), qs.mlx.mlx_metal_set_metallib_path("/tmp/ignored.metallib"));
    try std.testing.expectEqual(@as(c_int, 0), qs.mlx.mlx_metal_set_metallib_path(null));
}

test "compile_fuse (#1351 PR 2): extra activations, hc_act, gdn_g, and gdn_g_beta matcher" {
    const cf = qs.mlx.compile_fuse;

    for ([_]qs.DType{ .bfloat16, .float16, .float32 }) |dt| {
        const sc = struct {
            fn make(d: qs.DType, v: f32) cf.Operand {
                return .{ .scalar_bits = cf.f32ToDTypeBits(d, v).? };
            }
        }.make;
        const dts1 = [_]qs.DType{dt};

        // relu, softplus (RHS const only; swapped const-on-LHS must not fuse), relu2, relu6, hard_tanh
        {
            const n_relu = [_]cf.TapeNode{.{ .op = .maximum, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = sc(dt, 0.0) }};
            try std.testing.expectEqual(cf.ChainKind.relu, (cf.matchChain(&n_relu, 0, &dts1) orelse return error.ExpectedMatch).kind);
            const n_relu_swap = [_]cf.TapeNode{.{ .op = .maximum, .dtype = dt, .lhs = sc(dt, 0.0), .rhs = .{ .input = 0 } }};
            try std.testing.expectEqual(@as(?cf.MatchResult, null), cf.matchChain(&n_relu_swap, 0, &dts1));

            const n_sp = [_]cf.TapeNode{.{ .op = .logaddexp, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = sc(dt, 0.0) }};
            try std.testing.expectEqual(cf.ChainKind.softplus, (cf.matchChain(&n_sp, 0, &dts1) orelse return error.ExpectedMatch).kind);
            const n_sp_swap = [_]cf.TapeNode{.{ .op = .logaddexp, .dtype = dt, .lhs = sc(dt, 0.0), .rhs = .{ .input = 0 } }};
            try std.testing.expectEqual(@as(?cf.MatchResult, null), cf.matchChain(&n_sp_swap, 0, &dts1));

            const n_relu2 = [_]cf.TapeNode{
                .{ .op = .maximum, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = sc(dt, 0.0) },
                .{ .op = .square, .dtype = dt, .lhs = .{ .node = 0 } },
            };
            try std.testing.expectEqual(cf.ChainKind.relu2, (cf.matchChain(&n_relu2, 1, &dts1) orelse return error.ExpectedMatch).kind);
            // Swapped maximum(0, x) must not fuse (signed-zero tie-break differs).
            var n_relu2_swap = n_relu2;
            n_relu2_swap[0].lhs = sc(dt, 0.0);
            n_relu2_swap[0].rhs = .{ .input = 0 };
            try std.testing.expectEqual(@as(?cf.MatchResult, null), cf.matchChain(&n_relu2_swap, 1, &dts1));

            const n_relu6 = [_]cf.TapeNode{
                .{ .op = .maximum, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = sc(dt, 0.0) },
                .{ .op = .minimum, .dtype = dt, .lhs = .{ .node = 0 }, .rhs = sc(dt, 6.0) },
            };
            try std.testing.expectEqual(cf.ChainKind.relu6, (cf.matchChain(&n_relu6, 1, &dts1) orelse return error.ExpectedMatch).kind);
            var n_relu6_swap = n_relu6;
            n_relu6_swap[0].lhs = sc(dt, 0.0);
            n_relu6_swap[0].rhs = .{ .input = 0 };
            try std.testing.expectEqual(@as(?cf.MatchResult, null), cf.matchChain(&n_relu6_swap, 1, &dts1));

            const n_ht = [_]cf.TapeNode{
                .{ .op = .maximum, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = sc(dt, -1.0) },
                .{ .op = .minimum, .dtype = dt, .lhs = .{ .node = 0 }, .rhs = sc(dt, 1.0) },
            };
            try std.testing.expectEqual(cf.ChainKind.hard_tanh, (cf.matchChain(&n_ht, 1, &dts1) orelse return error.ExpectedMatch).kind);
        }

        // log_sigmoid, softsign, mish, hardswish, celu1, hc_act
        {
            const n_ls = [_]cf.TapeNode{
                .{ .op = .negative, .dtype = dt, .lhs = .{ .input = 0 } },
                .{ .op = .logaddexp, .dtype = dt, .lhs = .{ .node = 0 }, .rhs = sc(dt, 0.0) },
                .{ .op = .negative, .dtype = dt, .lhs = .{ .node = 1 } },
            };
            try std.testing.expectEqual(cf.ChainKind.log_sigmoid, (cf.matchChain(&n_ls, 2, &dts1) orelse return error.ExpectedMatch).kind);

            const n_ss = [_]cf.TapeNode{
                .{ .op = .abs, .dtype = dt, .lhs = .{ .input = 0 } },
                .{ .op = .add, .dtype = dt, .lhs = sc(dt, 1.0), .rhs = .{ .node = 0 } },
                .{ .op = .divide, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = .{ .node = 1 } },
            };
            try std.testing.expectEqual(cf.ChainKind.softsign, (cf.matchChain(&n_ss, 2, &dts1) orelse return error.ExpectedMatch).kind);

            const n_mish = [_]cf.TapeNode{
                .{ .op = .logaddexp, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = sc(dt, 0.0) },
                .{ .op = .tanh, .dtype = dt, .lhs = .{ .node = 0 } },
                .{ .op = .multiply, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = .{ .node = 1 } },
            };
            try std.testing.expectEqual(cf.ChainKind.mish, (cf.matchChain(&n_mish, 2, &dts1) orelse return error.ExpectedMatch).kind);

            const n_hs = [_]cf.TapeNode{
                .{ .op = .add, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = sc(dt, 3.0) },
                .{ .op = .maximum, .dtype = dt, .lhs = .{ .node = 0 }, .rhs = sc(dt, 0.0) },
                .{ .op = .minimum, .dtype = dt, .lhs = .{ .node = 1 }, .rhs = sc(dt, 6.0) },
                .{ .op = .multiply, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = .{ .node = 2 } },
                .{ .op = .divide, .dtype = dt, .lhs = .{ .node = 3 }, .rhs = sc(dt, 6.0) },
            };
            try std.testing.expectEqual(cf.ChainKind.hardswish, (cf.matchChain(&n_hs, 4, &dts1) orelse return error.ExpectedMatch).kind);
            var n_hs_bad = n_hs;
            n_hs_bad[4].rhs = sc(dt, 5.0);
            try std.testing.expectEqual(@as(?cf.MatchResult, null), cf.matchChain(&n_hs_bad, 4, &dts1));

            const n_celu = [_]cf.TapeNode{
                .{ .op = .maximum, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = sc(dt, 0.0) },
                .{ .op = .minimum, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = sc(dt, 0.0) },
                .{ .op = .divide, .dtype = dt, .lhs = .{ .node = 1 }, .rhs = sc(dt, 1.0) },
                .{ .op = .exp, .dtype = dt, .lhs = .{ .node = 2 } },
                .{ .op = .subtract, .dtype = dt, .lhs = .{ .node = 3 }, .rhs = sc(dt, 1.0) },
                .{ .op = .multiply, .dtype = dt, .lhs = sc(dt, 1.0), .rhs = .{ .node = 4 } },
                .{ .op = .add, .dtype = dt, .lhs = .{ .node = 0 }, .rhs = .{ .node = 5 } },
            };
            try std.testing.expectEqual(cf.ChainKind.celu1, (cf.matchChain(&n_celu, 6, &dts1) orelse return error.ExpectedMatch).kind);

            const n_hc = [_]cf.TapeNode{
                .{ .op = .divide, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = sc(dt, 4.0) },
                .{ .op = .sigmoid, .dtype = dt, .lhs = .{ .node = 0 } },
                .{ .op = .multiply, .dtype = dt, .lhs = .{ .node = 0 }, .rhs = .{ .node = 1 } },
            };
            try std.testing.expectEqual(cf.ChainKind.hc_act, (cf.matchChain(&n_hc, 2, &dts1) orelse return error.ExpectedMatch).kind);
            var n_hc_bad = n_hc;
            n_hc_bad[0].rhs = sc(dt, 2.0);
            try std.testing.expectEqual(@as(?cf.MatchResult, null), cf.matchChain(&n_hc_bad, 2, &dts1));
        }

        // gdn_g and gdn_g_beta (inputs: 0=A_log, 1=a, 2=dt_bias, 3=b)
        {
            const dts4 = [_]qs.DType{ dt, dt, dt, dt };
            const n_gdn = [_]cf.TapeNode{
                .{ .op = .astype, .dtype = .float32, .lhs = .{ .input = 0 } },
                .{ .op = .exp, .dtype = .float32, .lhs = .{ .node = 0 } },
                .{ .op = .negative, .dtype = .float32, .lhs = .{ .node = 1 } },
                .{ .op = .add, .dtype = dt, .lhs = .{ .input = 1 }, .rhs = .{ .input = 2 } },
                .{ .op = .logaddexp, .dtype = dt, .lhs = .{ .node = 3 }, .rhs = sc(dt, 0.0) },
                .{ .op = .multiply, .dtype = .float32, .lhs = .{ .node = 2 }, .rhs = .{ .node = 4 } },
                .{ .op = .exp, .dtype = .float32, .lhs = .{ .node = 5 } },
                .{ .op = .sigmoid, .dtype = dt, .lhs = .{ .input = 3 } },
            };
            const mg = cf.matchChain(n_gdn[0..7], 6, dts4[0..3]) orelse return error.ExpectedMatch;
            try std.testing.expectEqual(cf.ChainKind.gdn_g, mg.kind);
            try std.testing.expectEqual(dt, mg.dtype);
            try std.testing.expectEqual(@as(u16, 0), mg.in0);

            const m2 = cf.matchTwoOutputChain(&n_gdn, 6, 7, &dts4) orelse return error.ExpectedMatch;
            try std.testing.expectEqual(cf.ChainKind.gdn_g_beta, m2.kind);
            try std.testing.expectEqual(@as(u16, 6), m2.g_root);
            try std.testing.expectEqual(@as(u16, 7), m2.beta_root);
            try std.testing.expectEqual(@as(u16, 3), m2.in_b);

            // Explicit astype(f32) on softplus(a + dt_bias) (Qwen3.5 trace form)
            const n_gdn_cast = [_]cf.TapeNode{
                .{ .op = .exp, .dtype = .float32, .lhs = .{ .input = 0 } },
                .{ .op = .negative, .dtype = .float32, .lhs = .{ .node = 0 } },
                .{ .op = .add, .dtype = dt, .lhs = .{ .input = 1 }, .rhs = .{ .input = 2 } },
                .{ .op = .logaddexp, .dtype = dt, .lhs = .{ .node = 2 }, .rhs = sc(dt, 0.0) },
                .{ .op = .astype, .dtype = .float32, .lhs = .{ .node = 3 } },
                .{ .op = .multiply, .dtype = .float32, .lhs = .{ .node = 1 }, .rhs = .{ .node = 4 } },
                .{ .op = .exp, .dtype = .float32, .lhs = .{ .node = 5 } },
            };
            const dts3_f32 = [_]qs.DType{ .float32, dt, dt };
            const mgc = cf.matchChain(&n_gdn_cast, 6, &dts3_f32) orelse return error.ExpectedMatch;
            try std.testing.expectEqual(cf.ChainKind.gdn_g, mgc.kind);
            try std.testing.expectEqual(dt, mgc.dtype);
            try std.testing.expectEqual(qs.DType.float32, mgc.aux_dtype.?);
        }

        // Qwen3.5 GDN gate_silu_f32: (silu(z.astype(f32)) * y.astype(f32)).astype(T)
        if (dt == .bfloat16 or dt == .float16) {
            const dts2 = [_]qs.DType{ dt, dt };
            const n_sf = [_]cf.TapeNode{
                .{ .op = .astype, .dtype = .float32, .lhs = .{ .input = 0 } },
                .{ .op = .sigmoid, .dtype = .float32, .lhs = .{ .node = 0 } },
                .{ .op = .multiply, .dtype = .float32, .lhs = .{ .node = 0 }, .rhs = .{ .node = 1 } },
                .{ .op = .astype, .dtype = .float32, .lhs = .{ .input = 1 } },
                .{ .op = .multiply, .dtype = .float32, .lhs = .{ .node = 2 }, .rhs = .{ .node = 3 } },
                .{ .op = .astype, .dtype = dt, .lhs = .{ .node = 4 } },
            };
            const msf = cf.matchChain(&n_sf, 5, &dts2) orelse return error.ExpectedMatch;
            try std.testing.expectEqual(cf.ChainKind.swiglu_f32, msf.kind);
            try std.testing.expectEqual(dt, msf.dtype);
            try std.testing.expectEqual(@as(u16, 0), msf.in0);
            try std.testing.expectEqual(@as(u16, 1), msf.in1.?);

            // Reversed outer multiply order: y_f32 * silu(z_f32)
            var n_sf_rev = n_sf;
            n_sf_rev[4].lhs = .{ .node = 3 };
            n_sf_rev[4].rhs = .{ .node = 2 };
            const msf2 = cf.matchChain(&n_sf_rev, 5, &dts2) orelse return error.ExpectedMatch;
            try std.testing.expectEqual(cf.ChainKind.swiglu_f32, msf2.kind);
            try std.testing.expectEqual(@as(u16, 0), msf2.in0);
            try std.testing.expectEqual(@as(u16, 1), msf2.in1.?);
        }

        // GPT-OSS / MiniMax SwigluOAI(gate, x, alpha, limit) with captured scalars
        {
            const sb = qs.mlx.stock_binary;
            const dts2 = [_]qs.DType{ dt, dt };
            const param_sets = [_][2]f32{ .{ 1.702, 7.0 }, .{ 1.5, 5.0 } };
            for (param_sets) |ps| {
                const alpha = ps[0];
                const limit = ps[1];
                // inputs: 0 = gate, 1 = x
                const n_oai = [_]cf.TapeNode{
                    .{ .op = .minimum, .dtype = dt, .lhs = .{ .input = 0 }, .rhs = sc(dt, limit) }, // 0: g_cl
                    .{ .op = .maximum, .dtype = dt, .lhs = .{ .input = 1 }, .rhs = sc(dt, -limit) }, // 1: x_lo
                    .{ .op = .minimum, .dtype = dt, .lhs = .{ .node = 1 }, .rhs = sc(dt, limit) }, // 2: x_cl
                    .{ .op = .add, .dtype = dt, .lhs = .{ .node = 2 }, .rhs = sc(dt, 1.0) }, // 3: x_p1
                    .{ .op = .multiply, .dtype = dt, .lhs = sc(dt, alpha), .rhs = .{ .node = 0 } }, // 4: alpha * g_cl
                    .{ .op = .sigmoid, .dtype = dt, .lhs = .{ .node = 4 } }, // 5: sig
                    .{ .op = .multiply, .dtype = dt, .lhs = .{ .node = 0 }, .rhs = .{ .node = 5 } }, // 6: glu
                    .{ .op = .multiply, .dtype = dt, .lhs = .{ .node = 3 }, .rhs = .{ .node = 6 } }, // 7: out
                };
                const mo = cf.matchChain(&n_oai, 7, &dts2) orelse return error.ExpectedMatch;
                try std.testing.expectEqual(cf.ChainKind.swiglu_oai, mo.kind);
                try std.testing.expectEqual(dt, mo.dtype);
                try std.testing.expectEqual(@as(u16, 0), mo.in0);
                try std.testing.expectEqual(@as(u16, 1), mo.in1.?);
                try std.testing.expectEqual(cf.f32ToDTypeBits(dt, alpha).?, mo.scalar0_bits);
                try std.testing.expectEqual(cf.f32ToDTypeBits(dt, limit).?, mo.scalar1_bits);
                try std.testing.expectEqual(cf.f32ToDTypeBits(dt, -limit).?, mo.scalar2_bits);

                // Commutative outer multiply & alpha multiply orders also match
                var n_oai_comm = n_oai;
                n_oai_comm[4].lhs = .{ .node = 0 };
                n_oai_comm[4].rhs = sc(dt, alpha);
                n_oai_comm[6].lhs = .{ .node = 5 };
                n_oai_comm[6].rhs = .{ .node = 0 };
                n_oai_comm[7].lhs = .{ .node = 6 };
                n_oai_comm[7].rhs = .{ .node = 3 };
                const moc = cf.matchChain(&n_oai_comm, 7, &dts2) orelse return error.ExpectedMatch;
                try std.testing.expectEqual(cf.ChainKind.swiglu_oai, moc.kind);
                try std.testing.expectEqual(@as(u16, 0), moc.in0);
                try std.testing.expectEqual(@as(u16, 1), moc.in1.?);

                // Negative / mutant checks: mismatched limits, asymmetric clip, wrong +1, reversed min/max, mixed dtypes
                var bad_gate_lim = n_oai;
                bad_gate_lim[0].rhs = sc(dt, limit + 1.0);
                try std.testing.expectEqual(@as(?cf.MatchResult, null), cf.matchChain(&bad_gate_lim, 7, &dts2));

                var bad_asym_clip = n_oai;
                bad_asym_clip[1].rhs = sc(dt, -(limit - 1.0));
                try std.testing.expectEqual(@as(?cf.MatchResult, null), cf.matchChain(&bad_asym_clip, 7, &dts2));

                var bad_add = n_oai;
                bad_add[3].rhs = sc(dt, 2.0);
                try std.testing.expectEqual(@as(?cf.MatchResult, null), cf.matchChain(&bad_add, 7, &dts2));

                var bad_min_order = n_oai;
                bad_min_order[0].lhs = sc(dt, limit);
                bad_min_order[0].rhs = .{ .input = 0 };
                try std.testing.expectEqual(@as(?cf.MatchResult, null), cf.matchChain(&bad_min_order, 7, &dts2));

                var bad_max_order = n_oai;
                bad_max_order[1].lhs = sc(dt, -limit);
                bad_max_order[1].rhs = .{ .input = 1 };
                try std.testing.expectEqual(@as(?cf.MatchResult, null), cf.matchChain(&bad_max_order, 7, &dts2));

                var bad_clip_order = n_oai;
                bad_clip_order[1] = .{ .op = .minimum, .dtype = dt, .lhs = .{ .input = 1 }, .rhs = sc(dt, limit) };
                bad_clip_order[2] = .{ .op = .maximum, .dtype = dt, .lhs = .{ .node = 1 }, .rhs = sc(dt, -limit) };
                try std.testing.expectEqual(@as(?cf.MatchResult, null), cf.matchChain(&bad_clip_order, 7, &dts2));

                const other_dt: qs.DType = if (dt == .float32) .bfloat16 else .float32;
                const dts_mix = [_]qs.DType{ dt, other_dt };
                try std.testing.expectEqual(@as(?cf.MatchResult, null), cf.matchChain(&n_oai, 7, &dts_mix));
            }

            // stock_binary kernel availability & naming for fused_swiglu_oai
            const shp = [_]i32{ 2, 16 };
            const str = [_]i64{ 16, 1 };
            const dense: sb.ArrayLayout = .{ .data_size = 32, .contiguous = true, .row_contiguous = true, .col_contiguous = false };
            const p_oai = sb.planBinary(.fused_swiglu_oai, dt, 2, &shp, &str, &str, dense, dense, 32) orelse return error.ExpectedPlan;
            try std.testing.expect(std.mem.startsWith(u8, p_oai.fnNameZ(), "vv_FusedSwigluOai"));
            try std.testing.expect(sb.hasStockKernel(.fused_swiglu_oai, dt));
            try std.testing.expect(!sb.hasStockKernel(.fused_swiglu_oai, .int32));
            try std.testing.expect(!sb.hasStockKernel(.fused_swiglu_oai, .bool_));
        }
    }
}

test "#1231: views made from bufferless tensors are refused where created with op, error, and shape/dtype" {
    const m = qs.mlx;
    const ErrCap = struct {
        calls: usize = 0,
        len: usize = 0,
        buf: [1024]u8 = @splat(0),

        fn onErr(msg_z: ?[*:0]const u8, data: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(data.?));
            self.calls += 1;
            const s = if (msg_z) |p| std.mem.span(p) else "";
            const n = @min(s.len, self.buf.len);
            @memcpy(self.buf[0..n], s[0..n]);
            self.len = n;
        }

        fn reset(self: *@This()) void {
            self.calls = 0;
            self.len = 0;
            var drain: [1024]u8 = undefined;
            _ = m.takeError(&drain);
        }

        fn msg(self: *const @This()) []const u8 {
            return self.buf[0..self.len];
        }
    };

    var cap: ErrCap = .{};
    m.mlx_set_error_handler(&ErrCap.onErr, &cap, null);
    defer m.mlx_set_error_handler(null, null, null);
    defer cap.reset();

    const s = m.mlx_default_cpu_stream_new();
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);

    // 1. Non-empty tensor with no backing buffer (`TensorLoc == .none` via `fromArenaTensor`).
    const raw_1d = try qs.Tensor.initContiguous(null, 0, null, &.{4}, .float32);
    const no_buf_1d = try m.fromArenaTensor(raw_1d);
    defer _ = m.mlx_array_free(no_buf_1d);

    const raw_2d = try qs.Tensor.initContiguous(null, 0, null, &.{ 1, 4 }, .bfloat16);
    const no_buf_2d = try m.fromArenaTensor(raw_2d);
    defer _ = m.mlx_array_free(no_buf_2d);

    const raw_0d = try qs.Tensor.initContiguous(null, 0, null, &.{}, .float32);
    const no_buf_0d = try m.fromArenaTensor(raw_0d);
    defer _ = m.mlx_array_free(no_buf_0d);

    const checkRefusal = struct {
        fn run(c: *ErrCap, rc: c_int, want_op: []const u8, want_err: []const u8, want_shape: []const u8) !void {
            try std.testing.expectEqual(m.MLX_ERR, rc);
            try std.testing.expectEqual(@as(usize, 1), c.calls);
            try std.testing.expect(std.mem.indexOf(u8, c.msg(), want_op) != null);
            try std.testing.expect(std.mem.indexOf(u8, c.msg(), want_err) != null);
            try std.testing.expect(std.mem.indexOf(u8, c.msg(), want_shape) != null);
        }
    }.run;

    cap.reset();
    try checkRefusal(&cap, m.mlx_reshape(&out, no_buf_1d, &[_]c_int{ 2, 2 }, 2, s), "mlx_reshape", "NoBackingBuffer", "float32[4]");

    cap.reset();
    try checkRefusal(&cap, m.mlx_broadcast_to(&out, no_buf_1d, &[_]c_int{ 2, 4 }, 2, s), "mlx_broadcast_to", "NoBackingBuffer", "float32[4]");

    cap.reset();
    try checkRefusal(&cap, m.mlx_slice(&out, no_buf_1d, &[_]c_int{0}, 1, &[_]c_int{2}, 1, &[_]c_int{1}, 1, s), "mlx_slice", "NoBackingBuffer", "float32[4]");

    cap.reset();
    try checkRefusal(&cap, m.mlx_slice(&out, no_buf_0d, null, 0, null, 0, null, 0, s), "mlx_slice", "NoBackingBuffer", "float32[]");

    cap.reset();
    try checkRefusal(&cap, m.mlx_transpose(&out, no_buf_2d, s), "mlx_transpose_axes", "NoBackingBuffer", "bfloat16[1,4]");

    cap.reset();
    try checkRefusal(&cap, m.mlx_transpose_axes(&out, no_buf_2d, &[_]c_int{ 1, 0 }, 2, s), "mlx_transpose_axes", "NoBackingBuffer", "bfloat16[1,4]");

    cap.reset();
    try checkRefusal(&cap, m.mlx_swapaxes(&out, no_buf_2d, 0, 1, s), "mlx_transpose_axes", "NoBackingBuffer", "bfloat16[1,4]");

    cap.reset();
    try checkRefusal(&cap, m.mlx_moveaxis(&out, no_buf_2d, 0, 0, s), "mlx_moveaxis", "NoBackingBuffer", "bfloat16[1,4]");

    cap.reset();
    try checkRefusal(&cap, m.mlx_expand_dims(&out, no_buf_1d, 0, s), "mlx_expand_dims_axes", "NoBackingBuffer", "float32[4]");

    cap.reset();
    try checkRefusal(&cap, m.mlx_squeeze(&out, no_buf_2d, s), "mlx_squeeze_axes", "NoBackingBuffer", "bfloat16[1,4]");

    cap.reset();
    try checkRefusal(&cap, m.mlx_as_strided(&out, no_buf_1d, &[_]c_int{4}, 1, &[_]i64{1}, 1, 0, s), "mlx_as_strided", "NoBackingBuffer", "float32[4]");

    cap.reset();
    try checkRefusal(&cap, m.mlx_view(&out, no_buf_1d, .int32, s), "mlx_view", "NoBackingBuffer", "float32[4]");

    cap.reset();
    try checkRefusal(&cap, m.mlx_stop_gradient(&out, no_buf_1d, s), "mlx_stop_gradient", "NoBackingBuffer", "float32[4]");

    // Nested mlx_slice inside mlx_split_sections must fire the handler exactly once (calls == 1),
    // naming mlx_split_sections and preserving the inner NoBackingBuffer reason (never leaking stale text).
    var split_vec = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(split_vec);
    cap.reset();
    try checkRefusal(&cap, m.mlx_split_sections(&split_vec, no_buf_1d, &[_]c_int{2}, 1, 0, s), "mlx_split_sections", "NoBackingBuffer", "float32[4]");
    var latched_split: [1024]u8 = undefined;
    const latched_s = m.takeError(&latched_split) orelse return error.TestExpectedEqual;
    try std.testing.expect(std.mem.indexOf(u8, latched_s, "mlx_split_sections") != null);
    try std.testing.expect(std.mem.indexOf(u8, latched_s, "NoBackingBuffer") != null);

    // 2. Zero-element host float64 arrays still permit 0-element views on CPU, while non-empty
    //    as_strided views over a 0-byte host buffer are refused with NoBackingBuffer.
    const zf64 = m.mlx_array_new_data(null, &[_]c_int{ 0, 2 }, 2, .float64);
    defer _ = m.mlx_array_free(zf64);
    cap.reset();
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_reshape(&out, zf64, &[_]c_int{ 2, 0 }, 2, s));
    try std.testing.expectEqual(@as(usize, 0), cap.calls);
    cap.reset();
    try checkRefusal(&cap, m.mlx_as_strided(&out, zf64, &[_]c_int{2}, 1, &[_]i64{0}, 1, 0, s), "mlx_as_strided", "NoBackingBuffer", "float64[0,2]");
}

test "#1231: runtime error-recording check catches unrecorded -1 and passes across failing mlx_* exports" {
    const m = qs.mlx;
    const ErrCap = struct {
        calls: usize = 0,
        len: usize = 0,
        buf: [1024]u8 = @splat(0),

        fn onErr(msg_z: ?[*:0]const u8, data: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(data.?));
            self.calls += 1;
            const s = if (msg_z) |p| std.mem.span(p) else "";
            const n = @min(s.len, self.buf.len);
            @memcpy(self.buf[0..n], s[0..n]);
            self.len = n;
        }

        fn reset(self: *@This()) void {
            self.calls = 0;
            self.len = 0;
            var drain: [1024]u8 = undefined;
            _ = m.takeError(&drain);
        }

        fn msg(self: *const @This()) []const u8 {
            return self.buf[0..self.len];
        }
    };

    const assertRecorded = struct {
        fn check(c: *const ErrCap, rc: c_int, want_fn: []const u8) !void {
            if (rc != m.MLX_ERR) return error.ExpectedFailure;
            if (c.calls == 0 or c.len == 0) return error.UnrecordedFailure;
            if (c.calls != 1) return error.DuplicateErrorCallback;
            if (std.mem.indexOf(u8, c.msg(), want_fn) == null) return error.MissingFunctionName;
        }
    }.check;

    var cap: ErrCap = .{};
    m.mlx_set_error_handler(&ErrCap.onErr, &cap, null);
    defer m.mlx_set_error_handler(null, null, null);
    defer cap.reset();

    // Negative proof: the checker itself fails closed when an error return records no message.
    cap.reset();
    try std.testing.expectError(error.UnrecordedFailure, assertRecorded(&cap, m.MLX_ERR, "mlx_fake"));

    const s = m.mlx_default_gpu_stream_new();
    const empty = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty);
    const null_arr: m.mlx_array = .{ .ctx = null };
    const f64_vals = [_]f64{ 1.0, 2.0, 3.0, 4.0 };
    const f64_arr = m.mlx_array_new_data(&f64_vals, &[_]c_int{ 2, 2 }, 2, .float64);
    defer _ = m.mlx_array_free(f64_arr);
    const empty_vec = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(empty_vec);
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    var out_vec = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(out_vec);

    cap.reset();
    try assertRecorded(&cap, m.mlx_take_along_axis(&out, empty, empty, 0, s), "mlx_take_along_axis");
    cap.reset();
    try assertRecorded(&cap, m.mlx_take_along_axis(&out, null_arr, empty, 0, s), "mlx_take_along_axis");
    cap.reset();
    try assertRecorded(&cap, m.mlx_take_along_axis(&out, f64_arr, empty, 0, s), "mlx_take_along_axis");
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "float64[2,2]") != null);

    cap.reset();
    try assertRecorded(&cap, m.mlx_put_along_axis(&out, empty, empty, empty, 0, s), "mlx_put_along_axis");
    cap.reset();
    try assertRecorded(&cap, m.mlx_scatter_add_axis(&out, empty, empty, empty, 0, s), "mlx_scatter_add_axis");
    cap.reset();
    try assertRecorded(&cap, m.mlx_take(&out, empty, empty, s), "mlx_take");
    cap.reset();
    try assertRecorded(&cap, m.mlx_reshape(&out, empty, &[_]c_int{1}, 1, s), "mlx_reshape");
    cap.reset();
    try assertRecorded(&cap, m.mlx_broadcast_to(&out, empty, &[_]c_int{1}, 1, s), "broadcast_to");
    cap.reset();
    try assertRecorded(&cap, m.mlx_slice(&out, empty, null, 0, null, 0, null, 0, s), "mlx_slice");
    cap.reset();
    try assertRecorded(&cap, m.mlx_transpose(&out, empty, s), "mlx_transpose");
    cap.reset();
    try assertRecorded(&cap, m.mlx_swapaxes(&out, empty, 0, 1, s), "mlx_swapaxes");
    cap.reset();
    try assertRecorded(&cap, m.mlx_moveaxis(&out, empty, 0, 1, s), "moveaxis");
    cap.reset();
    try assertRecorded(&cap, m.mlx_expand_dims(&out, empty, 0, s), "mlx_expand_dims");
    cap.reset();
    try assertRecorded(&cap, m.mlx_squeeze(&out, empty, s), "mlx_squeeze");
    cap.reset();
    try assertRecorded(&cap, m.mlx_as_strided(&out, empty, &[_]c_int{1}, 1, &[_]i64{1}, 1, 0, s), "mlx_as_strided");
    cap.reset();
    try assertRecorded(&cap, m.mlx_view(&out, empty, .float32, s), "mlx_view");
    cap.reset();
    try assertRecorded(&cap, m.mlx_matmul(&out, empty, empty, s), "mlx_matmul");
    cap.reset();
    try assertRecorded(&cap, m.mlx_addmm(&out, empty, empty, empty, 1.0, 1.0, s), "mlx_addmm");
    cap.reset();
    try assertRecorded(&cap, m.mlx_add(&out, empty, empty, s), "mlx_add");
    cap.reset();
    try assertRecorded(&cap, m.mlx_bitwise_and(&out, empty, empty, s), "bitwise_and");
    cap.reset();
    try assertRecorded(&cap, m.mlx_astype(&out, empty, .float32, s), "mlx_astype");
    cap.reset();
    try assertRecorded(&cap, m.mlx_sum_axis(&out, empty, 0, false, s), "mlx_sum_axis");
    cap.reset();
    try assertRecorded(&cap, m.mlx_concatenate_axis(&out, empty_vec, 0, s), "mlx_concatenate_axis");
    cap.reset();
    try assertRecorded(&cap, m.mlx_split(&out_vec, empty, 2, 0, s), "mlx_split");
    cap.reset();
    try assertRecorded(&cap, m.mlx_split_sections(&out_vec, empty, &[_]c_int{1}, 1, 0, s), "split");
    cap.reset();
    try assertRecorded(&cap, m.mlx_pad(&out, empty, &[_]c_int{0}, 1, &[_]c_int{0}, 1, &[_]c_int{0}, 1, empty, "constant", s), "mlx_pad");
    cap.reset();
    try assertRecorded(&cap, m.mlx_softmax_axis(&out, empty, 0, false, s), "mlx_softmax_axis");
    var out2 = m.mlx_array_new();
    defer _ = m.mlx_array_free(out2);
    const bad_key_vals = [_]u32{ 1, 2, 3 };
    const bad_key = m.mlx_array_new_data(&bad_key_vals, &[_]c_int{3}, 1, .uint32);
    defer _ = m.mlx_array_free(bad_key);
    cap.reset();
    try assertRecorded(&cap, m.mlx_random_split(&out, &out2, bad_key, s), "[");
    {
        var str_out = m.mlx_string_new();
        defer _ = m.mlx_string_free(str_out);
        cap.reset();
        try assertRecorded(&cap, m.mlx_array_tostring(&str_out, empty), "tostring");
        var i32_out: i32 = 0;
        cap.reset();
        try assertRecorded(&cap, m.mlx_array_item_int32(&i32_out, empty), "mlx_array_item_int32");
        var f32_out: f32 = 0;
        cap.reset();
        try assertRecorded(&cap, m.mlx_array_item_float32(&f32_out, empty), "mlx_array_item_float32");
    }
    cap.reset();
    try assertRecorded(&cap, m.mlx_quantize(&out_vec, empty, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", null_arr, s), "mlx_quantize");
    cap.reset();
    try assertRecorded(&cap, m.mlx_quantized_matmul(&out, empty, empty, empty, empty, true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", s), "mlx_quantized_matmul");
    cap.reset();
    try assertRecorded(&cap, m.mlx_gather_qmm(&out, empty, empty, empty, empty, null_arr, null_arr, true, .{ .value = 64, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", null_arr, false, s), "mlx_gather_qmm");
    cap.reset();
    try assertRecorded(&cap, m.mlx_gather_qmm(&out, empty, empty, empty, null_arr, null_arr, null_arr, true, .{ .value = 32, .has_value = true }, .{ .value = 8, .has_value = true }, "mxfp8", null_arr, false, s), "mlx_gather_qmm");
    cap.reset();
    try assertRecorded(&cap, m.mlx_fast_rms_norm(&out, empty, null_arr, 1e-5, s), "mlx_fast_rms_norm");
    cap.reset();
    try assertRecorded(&cap, m.mlx_fast_layer_norm(&out, empty, null_arr, null_arr, 1e-5, s), "mlx_fast_layer_norm");
    cap.reset();
    try assertRecorded(&cap, m.mlx_fast_rope(&out, empty, 2, false, .{ .value = 10000.0, .has_value = true }, 1.0, 0, null_arr, s), "mlx_fast_rope");
    cap.reset();
    try assertRecorded(&cap, m.mlx_fast_scaled_dot_product_attention(&out, empty, empty, empty, 1.0, "", null_arr, null_arr, false, s), "mlx_fast_scaled_dot_product_attention");
    cap.reset();
    try assertRecorded(&cap, m.mlx_fast_metal_kernel_apply(&out_vec, .{ .ctx = null }, empty_vec, .{ .ctx = null }, s), "mlx_fast_metal_kernel_apply");
}

test "#1231 Row 5: swallowed stream-drain flush error leaves no ErrFrame or global error behind" {
    const m = qs.mlx;
    const sa = m.slice_a_test;
    const Stub = struct {
        var dummy_q: u8 = 0;
        var dummy_e: u8 = 0;
        var vt: qs.backend.VTable = undefined;
        fn failCommit(_: *anyopaque) qs.ext.Error!void {
            return qs.ext.Error.CommandBufferCommitFailed;
        }
        fn noopEncoder(_: *anyopaque) qs.ext.Error!*anyopaque {
            return @ptrCast(&dummy_q);
        }
        fn noopEnd(_: *anyopaque) void {}
        fn noopBegin(_: *anyopaque, _: bool) qs.ext.Error!*anyopaque {
            return @ptrCast(&dummy_q);
        }
        fn noopRelease(_: *anyopaque) void {}
        fn noopSig(_: *anyopaque, _: *anyopaque, _: u64) qs.ext.Error!void {}
        fn noopAddHandler(_: *anyopaque, _: qs.backend.CmdCompletedFn, _: ?*anyopaque) qs.ext.Error!void {}
        fn noopEventVal(_: *anyopaque) u64 {
            return 0;
        }
        fn noopEventSet(_: *anyopaque, _: u64) void {}
    };
    Stub.vt = qs.backend.stubVTable(.metal);
    Stub.vt.cmdBegin = Stub.noopBegin;
    Stub.vt.cmdBeginCompute = Stub.noopEncoder;
    Stub.vt.encEnd = Stub.noopEnd;
    Stub.vt.cmdSignalEvent = Stub.noopSig;
    Stub.vt.cmdAddCompletedHandler = Stub.noopAddHandler;
    Stub.vt.cmdCommitAsync = Stub.failCommit;
    Stub.vt.cmdRelease = Stub.noopRelease;
    Stub.vt.eventValue = Stub.noopEventVal;
    Stub.vt.eventSignalCpu = Stub.noopEventSet;

    const ErrCap = struct {
        calls: usize = 0,
        len: usize = 0,
        buf: [1024]u8 = @splat(0),
        fn onErr(msg_z: ?[*:0]const u8, data: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(data.?));
            self.calls += 1;
            const s = if (msg_z) |p| std.mem.span(p) else "";
            const n = @min(s.len, self.buf.len);
            @memcpy(self.buf[0..n], s[0..n]);
            self.len = n;
        }
        fn reset(self: *@This()) void {
            self.calls = 0;
            self.len = 0;
            var drain: [1024]u8 = undefined;
            _ = m.takeError(&drain);
        }
        fn msg(self: *const @This()) []const u8 {
            return self.buf[0..self.len];
        }
    };
    var cap: ErrCap = .{};
    m.mlx_set_error_handler(&ErrCap.onErr, &cap, null);
    defer m.mlx_set_error_handler(null, null, null);
    defer cap.reset();

    const queue: qs.Stream = .{ .vt = &Stub.vt, .raw = @ptrCast(&Stub.dummy_q) };
    const ev: qs.Event = .{ .vt = &Stub.vt, .raw = @ptrCast(&Stub.dummy_e), .owned = false };
    var st: sa.EpochStream = undefined;
    try sa.initInPlace(&st, queue, ev);
    _ = try sa.openEager(&st);
    cap.reset();
    sa.deinit(&st);
    try std.testing.expect(!sa.activeErrFrameForTest());
    try std.testing.expectEqual(@as(usize, 0), cap.calls);
    try std.testing.expect(!m.errorPending());

    // Subsequent failing call reports ONLY its own failure.
    const empty = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty);
    var qvec = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(qvec);
    const cs = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cs);
    try std.testing.expectEqual(m.MLX_ERR, m.mlx_quantize(&qvec, empty, .{ .value = 7, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", m.mlx_array_new(), cs));
    try std.testing.expectEqual(@as(usize, 1), cap.calls);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "mlx_quantize") != null);
    try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "CommandBufferCommitFailed") == null);
}

test "#1231 Row 6 & Row 7a: map iterator return codes and cross-thread ErrFrame isolation" {
    const m = qs.mlx;
    const ErrCap = struct {
        mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
        calls: usize = 0,
        len: usize = 0,
        buf: [1024]u8 = @splat(0),
        fn onErr(msg_z: ?[*:0]const u8, data: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(data.?));
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            self.calls += 1;
            const s = if (msg_z) |p| std.mem.span(p) else "";
            const n = @min(s.len, self.buf.len);
            @memcpy(self.buf[0..n], s[0..n]);
            self.len = n;
        }
        fn reset(self: *@This()) void {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            self.calls = 0;
            self.len = 0;
            var drain: [1024]u8 = undefined;
            _ = m.takeError(&drain);
        }
    };
    var cap: ErrCap = .{};
    m.mlx_set_error_handler(&ErrCap.onErr, &cap, null);
    defer m.mlx_set_error_handler(null, null, null);
    defer cap.reset();

    // Row 6: mlx_map_string_to_array_iterator_next returns 0 (item), 2 (end, 0 errors), 1 (error, 1 callback).
    const mp = m.mlx_map_string_to_array_new();
    defer _ = m.mlx_map_string_to_array_free(mp);
    const v_arr = m.mlx_array_new_float(3.0);
    defer _ = m.mlx_array_free(v_arr);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_insert(mp, "k1", v_arr));
    const it = m.mlx_map_string_to_array_iterator_new(mp);
    defer _ = m.mlx_map_string_to_array_iterator_free(it);
    var k_out: ?[*:0]const u8 = null;
    var a_out = m.mlx_array_new();
    defer _ = m.mlx_array_free(a_out);
    cap.reset();
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_map_string_to_array_iterator_next(&k_out, &a_out, it));
    try std.testing.expectEqual(@as(c_int, 2), m.mlx_map_string_to_array_iterator_next(&k_out, &a_out, it));
    try std.testing.expectEqual(@as(usize, 0), cap.calls);
    try std.testing.expectEqual(@as(c_int, 1), m.mlx_map_string_to_array_iterator_next(&k_out, &a_out, .{}));
    try std.testing.expectEqual(@as(usize, 1), cap.calls);
    try std.testing.expect(!m.slice_a_test.activeErrFrameForTest());

    // Row 7a: Thread A failing `mlx_add` does not pollute Thread B's `ErrFrame` on `mlx_reshape`.
    cap.reset();
    const Worker = struct {
        fn run() void {
            const s_w = m.mlx_default_cpu_stream_new();
            defer _ = m.mlx_stream_free(s_w);
            const e_w = m.mlx_array_new();
            defer _ = m.mlx_array_free(e_w);
            var out_w = m.mlx_array_new();
            defer _ = m.mlx_array_free(out_w);
            for (0..32) |_| {
                _ = m.mlx_add(&out_w, e_w, e_w, s_w);
            }
        }
    };
    const th = try std.Thread.spawn(.{}, Worker.run, .{});
    const s_m = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(s_m);
    const e_m = m.mlx_array_new();
    defer _ = m.mlx_array_free(e_m);
    var out_m = m.mlx_array_new();
    defer _ = m.mlx_array_free(out_m);
    for (0..32) |_| {
        try std.testing.expectEqual(m.MLX_ERR, m.mlx_reshape(&out_m, e_m, &[_]c_int{1}, 1, s_m));
    }
    th.join();
    try std.testing.expect(!m.slice_a_test.activeErrFrameForTest());
    try std.testing.expectEqual(@as(usize, 64), cap.calls);
}

test "#1231: user closures and error handlers run outside outer ErrFrame without losing or doubling errors" {
    const m = qs.mlx;
    const ErrCap = struct {
        calls: usize = 0,
        len: usize = 0,
        buf: [1024]u8 = @splat(0),
        saw_no_frame_in_handler: bool = false,

        fn onErr(msg_z: ?[*:0]const u8, data: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(data.?));
            self.calls += 1;
            if (!m.slice_a_test.activeErrFrameForTest()) self.saw_no_frame_in_handler = true;
            const s = if (msg_z) |p| std.mem.span(p) else "";
            const n = @min(s.len, self.buf.len);
            @memcpy(self.buf[0..n], s[0..n]);
            self.len = n;
        }
        fn msg(self: *const @This()) []const u8 {
            return self.buf[0..self.len];
        }
        fn reset(self: *@This()) void {
            self.calls = 0;
            self.len = 0;
            self.saw_no_frame_in_handler = false;
            var drain: [1024]u8 = undefined;
            _ = m.takeError(&drain);
        }
    };

    const ClosureCtx = struct {
        ret_rc: c_int,
        inner_rc: c_int = 99,
        saw_no_frame: bool = false,

        fn fun(res: *m.mlx_vector_array, _: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
            const self: *@This() = @ptrCast(@alignCast(payload.?));
            self.saw_no_frame = !m.slice_a_test.activeErrFrameForTest();
            var out = m.mlx_array_new();
            defer _ = m.mlx_array_free(out);
            const vals = [_]f64{ 1, 2, 3, 4 };
            const f = m.mlx_array_new_data(&vals, &[_]c_int{4}, 1, .float64);
            defer _ = m.mlx_array_free(f);
            self.inner_rc = m.mlx_reshape(&out, f, &[_]c_int{ 2, 2 }, 2, m.mlx_default_gpu_stream_new());
            if (res.ctx != null) _ = m.mlx_vector_array_free(res.*);
            res.* = m.mlx_vector_array_new();
            return self.ret_rc;
        }
    };

    var cap: ErrCap = .{};
    m.mlx_set_error_handler(&ErrCap.onErr, &cap, null);
    defer m.mlx_set_error_handler(null, null, null);
    defer cap.reset();

    const empty_in = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(empty_in);

    // (a) Direct closure: failing inner mlx_reshape, closure returns 0 -> rc==0, calls==1, message names float64.
    {
        var cctx: ClosureCtx = .{ .ret_rc = 0 };
        const cls = m.mlx_closure_new_func_payload(&ClosureCtx.fun, &cctx, null);
        defer _ = m.mlx_closure_free(cls);
        var out_v = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(out_v);
        cap.reset();
        const rc = m.mlx_closure_apply(&out_v, cls, empty_in);
        try std.testing.expectEqual(@as(c_int, 0), rc);
        try std.testing.expect(cctx.saw_no_frame);
        try std.testing.expect(cctx.inner_rc != 0);
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "float64") != null);
        try std.testing.expect(m.errorPending());
    }

    // (b) Direct closure: failing inner mlx_reshape, closure returns -1 -> mlx-c normalizes to rc==1, calls==1 (no duplicate fallback).
    {
        var cctx: ClosureCtx = .{ .ret_rc = -1 };
        const cls = m.mlx_closure_new_func_payload(&ClosureCtx.fun, &cctx, null);
        defer _ = m.mlx_closure_free(cls);
        var out_v = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(out_v);
        cap.reset();
        const rc = m.mlx_closure_apply(&out_v, cls, empty_in);
        try std.testing.expectEqual(@as(c_int, 1), rc);
        try std.testing.expect(cctx.saw_no_frame);
        try std.testing.expect(cctx.inner_rc != 0);
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "float64") != null);
    }

    // (c) Compiled closure (mlx_compile -> mlx_closure_apply): ret_rc==0 -> 0, ret_rc==-1 -> 1 (mlx-c).
    for ([_]c_int{ 0, -1 }) |ret_rc| {
        var cctx: ClosureCtx = .{ .ret_rc = ret_rc };
        const raw_cls = m.mlx_closure_new_func_payload(&ClosureCtx.fun, &cctx, null);
        defer _ = m.mlx_closure_free(raw_cls);
        var comp_cls: m.mlx_closure = .{};
        defer _ = m.mlx_closure_free(comp_cls);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp_cls, raw_cls, false));
        var out_v = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(out_v);
        cap.reset();
        const rc = m.mlx_closure_apply(&out_v, comp_cls, empty_in);
        try std.testing.expectEqual(if (ret_rc == 0) @as(c_int, 0) else @as(c_int, 1), rc);
        try std.testing.expect(cctx.saw_no_frame);
        try std.testing.expect(cctx.inner_rc != 0);
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expect(cap.saw_no_frame_in_handler);
        try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "float64") != null);
    }
    try std.testing.expect(!m.slice_a_test.activeErrFrameForTest());
}

test "#1231: concurrent mlx_set_error_handler dtor waits until in-flight error handler returns" {
    const m = qs.mlx;
    const S = struct {
        extern "c" fn usleep(usec: c_uint) c_int;
        var entered = std.atomic.Value(bool).init(false);
        var dtor_ran = std.atomic.Value(bool).init(false);
        var dtor_during = std.atomic.Value(bool).init(false);

        fn onErr(_: ?[*:0]const u8, _: ?*anyopaque) callconv(.c) void {
            entered.store(true, .release);
            var i: usize = 0;
            while (i < 50) : (i += 1) {
                if (dtor_ran.load(.acquire)) {
                    dtor_during.store(true, .release);
                    return;
                }
                _ = usleep(1000);
            }
        }
        fn dtor(_: ?*anyopaque) callconv(.c) void {
            dtor_ran.store(true, .release);
        }
        fn other(_: ?[*:0]const u8, _: ?*anyopaque) callconv(.c) void {}
        fn swapper() void {
            while (!entered.load(.acquire)) _ = usleep(100);
            m.mlx_set_error_handler(&other, null, null);
        }
    };
    S.entered.store(false, .release);
    S.dtor_ran.store(false, .release);
    S.dtor_during.store(false, .release);

    var dummy: u8 = 0;
    m.mlx_set_error_handler(&S.onErr, &dummy, &S.dtor);
    defer {
        m.mlx_set_error_handler(null, null, null);
        var drain: [1024]u8 = undefined;
        _ = m.takeError(&drain);
    }
    const t = try std.Thread.spawn(.{}, S.swapper, .{});
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    const vals = [_]f64{ 1, 2, 3, 4 };
    const f = m.mlx_array_new_data(&vals, &[_]c_int{4}, 1, .float64);
    defer _ = m.mlx_array_free(f);
    try std.testing.expectEqual(m.MLX_ERR, m.mlx_reshape(&out, f, &[_]c_int{ 2, 2 }, 2, m.mlx_default_gpu_stream_new()));
    t.join();
    try std.testing.expect(S.dtor_ran.load(.acquire));
    try std.testing.expect(!S.dtor_during.load(.acquire));
}

test "#1450: fallible handle constructors, closure rc, re-entrant handler, long messages, nested handoff, and error-union entry points" {
    const m = qs.mlx;
    const ErrCap = struct {
        calls: usize = 0,
        len: usize = 0,
        buf: [1024]u8 = @splat(0),

        fn onErr(msg_z: ?[*:0]const u8, data: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(data.?));
            self.calls += 1;
            const s = if (msg_z) |p| std.mem.span(p) else "";
            const n = @min(s.len, self.buf.len);
            @memcpy(self.buf[0..n], s[0..n]);
            self.len = n;
        }
        fn msg(self: *const @This()) []const u8 {
            return self.buf[0..self.len];
        }
        fn reset(self: *@This()) void {
            self.calls = 0;
            self.len = 0;
            var drain: [1024]u8 = undefined;
            _ = m.takeError(&drain);
        }
    };

    var cap: ErrCap = .{};
    m.mlx_set_error_handler(&ErrCap.onErr, &cap, null);
    defer m.mlx_set_error_handler(null, null, null);
    defer cap.reset();

    // Item 1: fallible handle constructors report errors via ErrFrame & handler.
    {
        cap.reset();
        const a1 = m.mlx_array_new_data(null, null, -1, .float32);
        try std.testing.expect(a1.ctx == null);
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "mlx_array_new_data") != null);
        try std.testing.expect(m.errorPending());
        try std.testing.expect(!m.slice_a_test.activeErrFrameForTest());

        cap.reset();
        const a2 = m.mlx_array_new_data(null, null, 1, .float32);
        try std.testing.expect(a2.ctx == null);
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "null shape") != null);

        cap.reset();
        const neg_shape = [_]c_int{-2};
        const a3 = m.mlx_array_new_data(null, &neg_shape, 1, .float32);
        try std.testing.expect(a3.ctx == null);
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "negative") != null);

        cap.reset();
        const pos_shape = [_]c_int{4};
        const a4 = m.mlx_array_new_data(null, &pos_shape, 1, .float32);
        try std.testing.expect(a4.ctx == null);
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "null data") != null);

        cap.reset();
        const m1 = m.mlx_array_new_data_managed_payload(null, &pos_shape, 1, .float64, null, null);
        try std.testing.expect(m1.ctx == null);
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "mlx_array_new_data_managed_payload") != null);

        cap.reset();
        const hm = m.qsArrayFromHostMmap(null, null, -1, .float32, null, null);
        try std.testing.expect(hm.ctx == null);
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "qsArrayFromHostMmap") != null);

        cap.reset();
        const ua = m.qsArrayAllocUninitialized(null, 1, .float32);
        try std.testing.expect(ua.ctx == null);
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "qsArrayAllocUninitialized") != null);

        cap.reset();
        const va = m.mlx_vector_array_new_data(null, 1);
        try std.testing.expect(va.ctx == null);
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "mlx_vector_array_new_data") != null);

        cap.reset();
        const vs = m.mlx_vector_string_new_data(null, 1);
        try std.testing.expect(vs.ctx == null);
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "mlx_vector_string_new_data") != null);

        cap.reset();
        const mk = m.mlx_fast_metal_kernel_new("k", .{}, .{}, "", null, false, false);
        try std.testing.expect(mk.ctx == null);
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expect(std.mem.indexOf(u8, cap.msg(), "mlx_fast_metal_kernel_new") != null);
    }

    // Item 2: runApiErrorUnion (used by syncAll/waitForEpoch) records both plain errors and caused errors.
    {
        cap.reset();
        try std.testing.expectError(error.CommandBufferExecutionFailed, m.slice_a_test.runErrorUnionForTest("syncAll", ""));
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expectEqualStrings("syncAll: CommandBufferExecutionFailed", cap.msg());

        cap.reset();
        try std.testing.expectError(error.CommandBufferExecutionFailed, m.slice_a_test.runErrorUnionForTest("waitForEpoch", "gpu timeout"));
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expectEqualStrings("CommandBufferExecutionFailed: gpu timeout", cap.msg());
    }

    // Item 3: mlx_closure_apply matches mlx-c: normalizes non-zero callback return to 1, frees
    // any callback output leaving caller's `out_v` untouched, records mlx-c's text when no inner
    // MLX call failed, and rejects null input vectors before invoking the callback.
    {
        const PureFailClosure = struct {
            code: c_int,
            called: usize = 0,
            fn fun(res: *m.mlx_vector_array, _: m.mlx_vector_array, payload: ?*anyopaque) callconv(.c) c_int {
                const self: *@This() = @ptrCast(@alignCast(payload.?));
                self.called += 1;
                const a = m.mlx_array_new_int(99);
                defer _ = m.mlx_array_free(a);
                if (res.ctx != null) _ = m.mlx_vector_array_free(res.*);
                res.* = m.mlx_vector_array_new_value(a);
                return self.code;
            }
        };
        const empty_in = m.mlx_vector_array_new();
        defer _ = m.mlx_vector_array_free(empty_in);
        const sentinel = m.mlx_array_new_int(42);
        defer _ = m.mlx_array_free(sentinel);
        var out_v = m.mlx_vector_array_new_value(sentinel);
        defer _ = m.mlx_vector_array_free(out_v);
        const orig_ctx = out_v.ctx;

        var st_direct: PureFailClosure = .{ .code = -7 };
        const cls = m.mlx_closure_new_func_payload(&PureFailClosure.fun, &st_direct, null);
        defer _ = m.mlx_closure_free(cls);
        cap.reset();
        try std.testing.expectEqual(@as(c_int, 1), m.mlx_closure_apply(&out_v, cls, empty_in));
        try std.testing.expectEqual(@as(usize, 1), st_direct.called);
        try std.testing.expectEqual(orig_ctx, out_v.ctx);
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expectEqualStrings("mlx_closure returned a non-zero value", cap.msg());
        try std.testing.expect(m.errorPending());

        // Null input vector fails with rc 1 before entering callback (direct).
        st_direct.called = 0;
        cap.reset();
        const null_in: m.mlx_vector_array = .{ .ctx = null };
        try std.testing.expectEqual(@as(c_int, 1), m.mlx_closure_apply(&out_v, cls, null_in));
        try std.testing.expectEqual(@as(usize, 0), st_direct.called);
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expectEqualStrings("expected a non-empty mlx_vector_array", cap.msg());

        var st_comp: PureFailClosure = .{ .code = -5 };
        const raw_cls = m.mlx_closure_new_func_payload(&PureFailClosure.fun, &st_comp, null);
        defer _ = m.mlx_closure_free(raw_cls);
        var comp_cls: m.mlx_closure = .{};
        defer _ = m.mlx_closure_free(comp_cls);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&comp_cls, raw_cls, false));
        cap.reset();
        try std.testing.expectEqual(@as(c_int, 1), m.mlx_closure_apply(&out_v, comp_cls, empty_in));
        try std.testing.expectEqual(@as(usize, 1), st_comp.called);
        try std.testing.expectEqual(orig_ctx, out_v.ctx);
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expectEqualStrings("mlx_closure returned a non-zero value", cap.msg());

        // Null input vector fails with rc 1 before entering callback (compiled).
        st_comp.called = 0;
        cap.reset();
        try std.testing.expectEqual(@as(c_int, 1), m.mlx_closure_apply(&out_v, comp_cls, null_in));
        try std.testing.expectEqual(@as(usize, 0), st_comp.called);
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expectEqualStrings("expected a non-empty mlx_vector_array", cap.msg());

        // Callback receives a fresh non-null empty vector (mlx-c closure.cpp:45,78-79), so
        // append-style callbacks work on both direct and compiled closures.
        const AppendClosure = struct {
            fn fun(res: *m.mlx_vector_array, _: m.mlx_vector_array, _: ?*anyopaque) callconv(.c) c_int {
                if (m.mlx_vector_array_size(res.*) != 0) return 1;
                const y = m.mlx_array_new_int(123);
                defer _ = m.mlx_array_free(y);
                return m.mlx_vector_array_append_value(res.*, y);
            }
        };
        {
            const app_cls = m.mlx_closure_new_func_payload(&AppendClosure.fun, null, null);
            defer _ = m.mlx_closure_free(app_cls);
            var app_comp: m.mlx_closure = .{};
            defer _ = m.mlx_closure_free(app_comp);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_compile(&app_comp, app_cls, false));
            for ([_]m.mlx_closure{ app_cls, app_comp }) |c_handle| {
                var app_out = m.mlx_vector_array_new();
                defer _ = m.mlx_vector_array_free(app_out);
                cap.reset();
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_closure_apply(&app_out, c_handle, empty_in));
                try std.testing.expectEqual(@as(usize, 0), cap.calls);
                try std.testing.expectEqual(@as(usize, 1), m.mlx_vector_array_size(app_out));
                var elem = m.mlx_array_new();
                defer _ = m.mlx_array_free(elem);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_vector_array_get(&elem, app_out, 0));
                var got_i: c_int = 0;
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_array_item_int32(&got_i, elem));
                try std.testing.expectEqual(@as(c_int, 123), got_i);
            }
        }

        // Map get on missing key returns 2 with no error; null map returns 1 with error (mlx-c map.cpp).
        const amap = m.mlx_map_string_to_array_new();
        defer _ = m.mlx_map_string_to_array_free(amap);
        var got_arr = m.mlx_array_new();
        defer _ = m.mlx_array_free(got_arr);
        cap.reset();
        try std.testing.expectEqual(@as(c_int, 2), m.mlx_map_string_to_array_get(&got_arr, amap, "absent"));
        try std.testing.expectEqual(@as(usize, 0), cap.calls);
        try std.testing.expect(!m.errorPending());
        try std.testing.expectEqual(@as(c_int, 1), m.mlx_map_string_to_array_get(&got_arr, .{ .ctx = null }, "absent"));
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expectEqualStrings("expected a non-empty mlx_map_string_to_array", cap.msg());

        const smap = m.mlx_map_string_to_string_new();
        defer _ = m.mlx_map_string_to_string_free(smap);
        var got_str: [*:0]const u8 = "unchanged";
        cap.reset();
        try std.testing.expectEqual(@as(c_int, 2), m.mlx_map_string_to_string_get(&got_str, smap, "absent"));
        try std.testing.expectEqualStrings("unchanged", std.mem.span(got_str));
        try std.testing.expectEqual(@as(usize, 0), cap.calls);
        try std.testing.expect(!m.errorPending());
        try std.testing.expectEqual(@as(c_int, 1), m.mlx_map_string_to_string_get(&got_str, .{ .ctx = null }, "absent"));
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expectEqualStrings("expected a non-empty mlx_map_string_to_string", cap.msg());

        // random_split / random_split_num refuse empty / null key handles (mlx-c random.cpp:321-353).
        const gpu_s = m.mlx_default_gpu_stream_new();
        defer _ = m.mlx_stream_free(gpu_s);
        const empty_key = m.mlx_array_new();
        defer _ = m.mlx_array_free(empty_key);
        var r0 = m.mlx_array_new();
        defer _ = m.mlx_array_free(r0);
        var r1 = m.mlx_array_new();
        defer _ = m.mlx_array_free(r1);
        for ([_]m.mlx_array{ empty_key, .{ .ctx = null } }) |k| {
            cap.reset();
            try std.testing.expect(m.mlx_random_split_num(&r0, k, 2, gpu_s) != 0);
            try std.testing.expectEqual(@as(usize, 1), cap.calls);
            try std.testing.expectEqualStrings("expected a non-empty mlx_array", cap.msg());
            cap.reset();
            try std.testing.expect(m.mlx_random_split(&r0, &r1, k, gpu_s) != 0);
            try std.testing.expectEqual(@as(usize, 1), cap.calls);
            try std.testing.expectEqualStrings("expected a non-empty mlx_array", cap.msg());
        }
    }

    // Item 5: long inner message (>512 bytes) keeps outer op prefix and truncates cleanly at 1023 bytes.
    {
        var long_700: [700]u8 = @splat('x');
        cap.reset();
        try std.testing.expectEqual(m.MLX_ERR, m.slice_a_test.runLongMsgForTest("op_long_test", &long_700));
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expect(std.mem.startsWith(u8, cap.msg(), "op_long_test: "));
        try std.testing.expectEqual("op_long_test: ".len + 700, cap.msg().len);

        var long_1020: [1020]u8 = @splat('y');
        cap.reset();
        try std.testing.expectEqual(m.MLX_ERR, m.slice_a_test.runLongMsgForTest("op_long_cap", &long_1020));
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expect(std.mem.startsWith(u8, cap.msg(), "op_long_cap: "));
        try std.testing.expectEqual(@as(usize, 1023), cap.msg().len);
    }

    // Item 6: NativeGraph.replayAsync / replayAndWait record plain ext.Error via ErrFrame.
    {
        var g = m.NativeGraph.init(std.testing.allocator);
        defer g.deinit();

        cap.reset();
        try std.testing.expectError(error.UnsupportedOperation, g.replayAsync(&.{}, &.{}));
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expectEqualStrings("NativeGraph.replayAsync: UnsupportedOperation", cap.msg());
        try std.testing.expect(m.errorPending());

        cap.reset();
        try std.testing.expectError(error.UnsupportedOperation, g.replayAndWait(&.{}, &.{}));
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expectEqualStrings("NativeGraph.replayAndWait: UnsupportedOperation", cap.msg());
        try std.testing.expect(m.errorPending());
    }

    // Nested ErrFrame hand-off mutant check: inner wrapped call failing inside outer wrapped call fires handler ONCE.
    {
        cap.reset();
        try std.testing.expectEqual(m.MLX_ERR, m.slice_a_test.runNestedErrFrameForTest("outer_op", "inner_op", "boom"));
        try std.testing.expectEqual(@as(usize, 1), cap.calls);
        try std.testing.expectEqualStrings("outer_op: boom", cap.msg());
        try std.testing.expect(!m.slice_a_test.activeErrFrameForTest());
    }

    // Item 4: re-entrant failing MLX call AND re-entrant mlx_set_error_handler inside error handler do not deadlock or UAF.
    {
        const Reentrant = struct {
            depth: usize = 0,
            total_calls: usize = 0,
            dtor_ran: bool = false,
            dtor_during_handler: bool = false,
            replacement_calls: usize = 0,

            fn onErrReentrantCall(_: ?[*:0]const u8, data: ?*anyopaque) callconv(.c) void {
                const self: *@This() = @ptrCast(@alignCast(data.?));
                self.total_calls += 1;
                if (self.depth == 0) {
                    self.depth += 1;
                    defer self.depth -= 1;
                    // Re-entrant failing MLX call inside the error handler must not deadlock g_err_mu.
                    _ = m.mlx_array_new_data(null, null, -1, .float32);
                }
            }

            fn onErrSwapHandler(_: ?[*:0]const u8, data: ?*anyopaque) callconv(.c) void {
                const self: *@This() = @ptrCast(@alignCast(data.?));
                self.total_calls += 1;
                // Re-entrant mlx_set_error_handler on the same thread must not deadlock or run old dtor mid-handler.
                m.mlx_set_error_handler(&onReplacement, self, null);
                if (self.dtor_ran) self.dtor_during_handler = true;
            }

            fn onDtor(data: ?*anyopaque) callconv(.c) void {
                const self: *@This() = @ptrCast(@alignCast(data.?));
                self.dtor_ran = true;
            }

            fn onReplacement(_: ?[*:0]const u8, data: ?*anyopaque) callconv(.c) void {
                const self: *@This() = @ptrCast(@alignCast(data.?));
                self.replacement_calls += 1;
            }
        };

        var r1: Reentrant = .{};
        m.mlx_set_error_handler(&Reentrant.onErrReentrantCall, &r1, null);
        _ = m.mlx_array_new_data(null, null, -1, .float32);
        try std.testing.expectEqual(@as(usize, 2), r1.total_calls);

        var r2: Reentrant = .{};
        m.mlx_set_error_handler(&Reentrant.onErrSwapHandler, &r2, &Reentrant.onDtor);
        _ = m.mlx_array_new_data(null, null, -1, .float32);
        try std.testing.expectEqual(@as(usize, 1), r2.total_calls);
        try std.testing.expect(!r2.dtor_during_handler);
        try std.testing.expect(r2.dtor_ran);
        _ = m.mlx_array_new_data(null, null, -1, .float32);
        try std.testing.expectEqual(@as(usize, 1), r2.replacement_calls);
    }
}

test "#546: mlx_* refusals return stock MLX error code 1 while map not-found/end stay 2" {
    const m = qs.mlx;
    try std.testing.expectEqual(@as(c_int, 1), m.MLX_ERR);
    const ErrCap = struct {
        calls: usize = 0,
        len: usize = 0,
        buf: [512]u8 = @splat(0),
        fn onErr(msg_z: ?[*:0]const u8, data: ?*anyopaque) callconv(.c) void {
            const self: *@This() = @ptrCast(@alignCast(data.?));
            self.calls += 1;
            const s = if (msg_z) |p| std.mem.span(p) else "";
            const n = @min(s.len, self.buf.len);
            @memcpy(self.buf[0..n], s[0..n]);
            self.len = n;
        }
        fn reset(self: *@This()) void {
            self.calls = 0;
            self.len = 0;
            var drain: [512]u8 = undefined;
            _ = m.takeError(&drain);
        }
    };
    var cap: ErrCap = .{};
    m.mlx_set_error_handler(&ErrCap.onErr, &cap, null);
    defer m.mlx_set_error_handler(null, null, null);
    defer cap.reset();

    const cs = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cs);
    const empty = m.mlx_array_new();
    defer _ = m.mlx_array_free(empty);
    var out = m.mlx_array_new();
    defer _ = m.mlx_array_free(out);
    var qvec = m.mlx_vector_array_new();
    defer _ = m.mlx_vector_array_free(qvec);

    cap.reset();
    try std.testing.expectEqual(@as(c_int, 1), m.mlx_reshape(&out, empty, &[_]c_int{1}, 1, cs));
    try std.testing.expectEqual(@as(usize, 1), cap.calls);
    try std.testing.expect(cap.len > 0);

    cap.reset();
    try std.testing.expectEqual(@as(c_int, 1), m.mlx_add(&out, empty, empty, cs));
    try std.testing.expectEqual(@as(usize, 1), cap.calls);
    try std.testing.expect(cap.len > 0);

    cap.reset();
    try std.testing.expectEqual(@as(c_int, 1), m.mlx_quantize(&qvec, empty, .{ .value = 7, .has_value = true }, .{ .value = 4, .has_value = true }, "affine", m.mlx_array_new(), cs));
    try std.testing.expectEqual(@as(usize, 1), cap.calls);
    try std.testing.expect(cap.len > 0);

    cap.reset();
    try std.testing.expectEqual(@as(c_int, 1), m.mlx_detail_compile_clear_cache(.{ .ctx = null }));
    try std.testing.expectEqual(@as(usize, 1), cap.calls);
    try std.testing.expect(cap.len > 0);

    // Map get & iterator_next return 1 on invalid handle, 2 on missing key / end with 0 errors.
    const mp = m.mlx_map_string_to_array_new();
    defer _ = m.mlx_map_string_to_array_free(mp);
    cap.reset();
    try std.testing.expectEqual(@as(c_int, 2), m.mlx_map_string_to_array_get(&out, mp, "missing"));
    try std.testing.expectEqual(@as(usize, 0), cap.calls);
    try std.testing.expectEqual(@as(c_int, 1), m.mlx_map_string_to_array_get(&out, .{ .ctx = null }, "k"));
    try std.testing.expectEqual(@as(usize, 1), cap.calls);

    const it = m.mlx_map_string_to_array_iterator_new(mp);
    defer _ = m.mlx_map_string_to_array_iterator_free(it);
    var k_out: ?[*:0]const u8 = null;
    cap.reset();
    try std.testing.expectEqual(@as(c_int, 2), m.mlx_map_string_to_array_iterator_next(&k_out, &out, it));
    try std.testing.expectEqual(@as(usize, 0), cap.calls);
    try std.testing.expectEqual(@as(c_int, 1), m.mlx_map_string_to_array_iterator_next(&k_out, &out, .{}));
    try std.testing.expectEqual(@as(usize, 1), cap.calls);
}

test {
    _ = @import("pagesize_slice_b_tests.zig");
    _ = @import("memory_budget_owner_tests.zig");
}

test "mlx_compat: #1514 kv_alloc scope: take closes the rule until leave" {
    const kv = qs.mlx.kv_alloc;
    const outer = kv.enter(.grow);
    defer kv.leave(outer);
    const got = kv.take();
    try std.testing.expectEqual(kv.Rule.grow, got.?);
    try std.testing.expectEqual(@as(?kv.Rule, null), kv.take());
    kv.leave(got);
    try std.testing.expectEqual(kv.Rule.grow, kv.take().?);
}

test "random keys: one sequence per thread, seeding one leaves the others alone" {
    const RandomSequence = qs.mlx.RandomSequence;
    const T = struct {
        fn run(out: *[2][2]u32) void {
            out[0] = RandomSequence.next(); // unseeded: time + count
            RandomSequence.key = 7;
            out[1] = RandomSequence.next();
        }
    };
    const saved = RandomSequence.key;
    defer RandomSequence.key = saved;
    RandomSequence.key = 7;
    const first = RandomSequence.next();
    const expect_second = RandomSequence.next();
    RandomSequence.key = 7;
    _ = RandomSequence.next();
    var a: [2][2]u32 = undefined;
    var b: [2][2]u32 = undefined;
    (try std.Thread.spawn(.{}, T.run, .{&a})).join();
    (try std.Thread.spawn(.{}, T.run, .{&b})).join();
    try std.testing.expect(!std.meta.eql(a[0], b[0]));
    try std.testing.expectEqual(first, a[1]);
    try std.testing.expectEqual(first, b[1]);
    try std.testing.expectEqual(expect_second, RandomSequence.next());
}

test "stock_fft: planFft covers Stockham, Rader, Bluestein, four-step pow2, and multi-upload Bluestein" {
    const sf = qs.mlx.stock_fft;
    const p64 = try sf.planFft(64);
    try std.testing.expect(!p64.four_step);
    try std.testing.expectEqual(@as(i32, 1), p64.rader_n);
    try std.testing.expectEqual(@as(i32, -1), p64.bluestein_n);
    try std.testing.expectEqual(@as(i32, 0), p64.stockham[2]); // radix 8 skipped for < 512
    try std.testing.expectEqual(@as(i32, 3), p64.stockham[6]); // 4^3 = 64

    const p512 = try sf.planFft(512);
    try std.testing.expectEqual(@as(i32, 3), p512.stockham[2]); // 8^3 = 512

    const p17 = try sf.planFft(17);
    try std.testing.expect(!p17.four_step);
    try std.testing.expectEqual(@as(i32, 17), p17.rader_n);
    try std.testing.expectEqual(@as(i32, -1), p17.bluestein_n);
    try std.testing.expectEqual(@as(i32, 2), p17.rader[6]); // 4^2 = 16

    const p47 = try sf.planFft(47);
    try std.testing.expect(!p47.four_step);
    try std.testing.expectEqual(@as(i32, 128), p47.bluestein_n);

    const p323 = try sf.planFft(323);
    try std.testing.expect(!p323.four_step);
    try std.testing.expectEqual(@as(i32, 1024), p323.bluestein_n);

    const p8192 = try sf.planFft(8192);
    try std.testing.expect(p8192.four_step);
    try std.testing.expectEqual(@as(i32, -1), p8192.bluestein_n);
    try std.testing.expectEqual(@as(i32, 128), p8192.n1);
    try std.testing.expectEqual(@as(i32, 64), p8192.n2);

    const p4099 = try sf.planFft(4099);
    try std.testing.expect(p4099.four_step);
    try std.testing.expectEqual(@as(i32, 16384), p4099.bluestein_n);

    try std.testing.expectError(qs.Error.UnsupportedOperation, sf.planFft(4096 * 4096 * 2));
}

test "stock_fft: complex64 GPU array is refused by uint64/generic GPU ops (never runs uint64 kernel)" {
    // Regression guard per #1369: complex64 uses an 8-byte `.uint64` carrier internally,
    // so every generic/uint64 GPU op MUST refuse a complex64 array rather than silently
    // dispatching a uint64 kernel.
    const vals = [_][2]f32{ .{ 1.0, 2.0 }, .{ 3.0, 4.0 } };
    const dims = [_]c_int{2};
    const c_arr = qs.mlx.mlx_array_new_data(&vals, &dims, 1, .complex64);
    try std.testing.expect(c_arr.ctx != null);
    defer _ = qs.mlx.mlx_array_free(c_arr);

    const s = qs.mlx.mlx_default_gpu_stream_new();
    var out = qs.mlx.mlx_array_new();
    defer _ = qs.mlx.mlx_array_free(out);

    try std.testing.expect(qs.mlx.mlx_bitwise_and(&out, c_arr, c_arr, s) != 0);
    try std.testing.expect(qs.mlx.mlx_bitwise_xor(&out, c_arr, c_arr, s) != 0);
    try std.testing.expect(qs.mlx.mlx_bitwise_invert(&out, c_arr, s) != 0);
    try std.testing.expect(qs.mlx.mlx_left_shift(&out, c_arr, c_arr, s) != 0);
    try std.testing.expect(qs.mlx.mlx_right_shift(&out, c_arr, c_arr, s) != 0);
    try std.testing.expect(qs.mlx.mlx_argmax(&out, c_arr, false, s) != 0);
    try std.testing.expect(qs.mlx.mlx_remainder(&out, c_arr, c_arr, s) != 0);
    try std.testing.expect(qs.mlx.mlx_sigmoid(&out, c_arr, s) != 0);
    try std.testing.expect(qs.mlx.mlx_erf(&out, c_arr, s) != 0);
    try std.testing.expect(qs.mlx.mlx_ceil(&out, c_arr, s) != 0);
    try std.testing.expect(qs.mlx.mlx_floor(&out, c_arr, s) != 0);
    qs.mlx.dropLatchedErrorUnless(false);
}

test "#1369 stock_slicing: normalizeDynamicSliceInputs, validateDynamicSliceSize, computeDynamicSliceUpdateShape, dynamic copy plans" {
    const ss = qs.mlx.stock_slicing;
    const sc = qs.mlx.stock_copy;

    // 1. normalizeDynamicSliceInputs (mlx/ops.cpp:766-813)
    const ok1 = try ss.normalizeDynamicSliceInputs(3, 1, 2, .int32, &.{ -1, 0 });
    try std.testing.expectEqualSlices(i32, &.{ 2, 0 }, ok1.axesSlice());
    const ok0d = try ss.normalizeDynamicSliceInputs(2, 0, 1, .uint8, &.{-2});
    try std.testing.expectEqualSlices(i32, &.{0}, ok0d.axesSlice());
    const ok_empty = try ss.normalizeDynamicSliceInputs(2, 1, 0, .int64, &.{});
    try std.testing.expectEqual(@as(usize, 0), ok_empty.n_axes);

    // Refusals: too many starts, >1D start, mismatched axes len, non-integer start, OOB axis, repeat axis.
    try std.testing.expectError(qs.Error.InvalidShape, ss.normalizeDynamicSliceInputs(2, 1, 3, .int32, &.{ 0, 1, 0 }));
    try std.testing.expectError(qs.Error.InvalidShape, ss.normalizeDynamicSliceInputs(2, 2, 1, .int32, &.{0}));
    try std.testing.expectError(qs.Error.InvalidShape, ss.normalizeDynamicSliceInputs(2, 1, 2, .int32, &.{0}));
    try std.testing.expectError(qs.Error.InvalidDType, ss.normalizeDynamicSliceInputs(2, 1, 1, .float32, &.{0}));
    try std.testing.expectError(qs.Error.InvalidDType, ss.normalizeDynamicSliceInputs(2, 1, 1, .bool_, &.{0}));
    try std.testing.expectError(qs.Error.InvalidShape, ss.normalizeDynamicSliceInputs(2, 1, 1, .int32, &.{2}));
    try std.testing.expectError(qs.Error.InvalidShape, ss.normalizeDynamicSliceInputs(2, 1, 1, .int32, &.{-3}));
    try std.testing.expectError(qs.Error.InvalidShape, ss.normalizeDynamicSliceInputs(2, 1, 2, .int32, &.{ 0, -2 }));

    // 2. validateDynamicSliceSize (mlx/ops.cpp:862-876)
    const sz_ok = try ss.validateDynamicSliceSize(&.{ 4, 5 }, &.{ 2, 5 });
    try std.testing.expectEqualSlices(i32, &.{ 2, 5 }, sz_ok[0..2]);
    try std.testing.expectError(qs.Error.InvalidShape, ss.validateDynamicSliceSize(&.{ 4, 5 }, &.{2}));
    try std.testing.expectError(qs.Error.InvalidShape, ss.validateDynamicSliceSize(&.{ 4, 5 }, &.{ 4, 6 }));
    try std.testing.expectError(qs.Error.InvalidShape, ss.validateDynamicSliceSize(&.{ 4, 5 }, &.{ -1, 2 }));

    // 3. computeDynamicSliceUpdateShape (mlx/ops.cpp:946-959)
    // src=(2,3,4), upd=(2,), axes=[1] -> dim_diff=2 -> [2, 3, 2] -> ax=1<2 => [2, 1, 2]
    const upd1 = try ss.computeDynamicSliceUpdateShape(&.{ 2, 3, 4 }, &.{2}, &.{1});
    try std.testing.expectEqualSlices(i32, &.{ 2, 1, 2 }, upd1[0..3]);
    // src=(2,3), upd=(), axes=[0] -> dim_diff=2 -> [1, 3]
    const upd0 = try ss.computeDynamicSliceUpdateShape(&.{ 2, 3 }, &.{}, &.{0});
    try std.testing.expectEqualSlices(i32, &.{ 1, 3 }, upd0[0..2]);
    // upd ndim > src ndim rejected cleanly
    try std.testing.expectError(qs.Error.InvalidShape, ss.computeDynamicSliceUpdateShape(&.{ 2, 3 }, &.{ 1, 2, 3 }, &.{0}));

    // 4. Stock dynamic copy kernel names across 1D/2D/3D/4D/large (mlx/backend/metal/copy.cpp:69-105)
    const p1 = try sc.planCopy(.float32, .float32, &.{6}, &.{1}, &.{1}, 17, 6, .GeneralGeneral, true);
    try std.testing.expectEqualStrings("gg1_dynamic_copyfloat32float32", p1.fnNameZ());
    const p2 = try sc.planCopy(.bfloat16, .bfloat16, &.{ 3, 4 }, &.{ 8, 1 }, &.{ 4, 1 }, 48, 12, .GeneralGeneral, true);
    try std.testing.expectEqualStrings("gg2_dynamic_copybfloat16bfloat16", p2.fnNameZ());
    const p4 = try sc.planCopy(.bfloat16, .bfloat16, &.{ 2, 2, 2, 2 }, &.{ 60, 5, 20, 1 }, &.{ 8, 4, 2, 1 }, 120, 16, .GeneralGeneral, true);
    try std.testing.expectEqualStrings("ggn2_dynamic_copybfloat16bfloat16", p4.fnNameZ());
    const p4l = try sc.planCopy(.float16, .float16, &.{ 2, 2, 2, 2 }, &.{ 60, 5, 20, 1 }, &.{ 8, 4, 2, 1 }, @as(u64, std.math.maxInt(i32)) + 1, 16, .GeneralGeneral, true);
    try std.testing.expectEqualStrings("ggn4large_dynamic_copyfloat16float16", p4l.fnNameZ());
}

test "port-1369-part2 #2: CPU-stream FFT matches MLX pocketfft r2c/c2r/c2c/fftblue bit-for-bit" {
    const m = qs.mlx;
    const cpu_s = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu_s);

    const genVal = struct {
        fn f(i: usize) f32 {
            const k: i32 = @as(i32, @intCast((i * 37 + 13) % 29)) - 14;
            return @as(f32, @floatFromInt(k)) * 0.25 + 0.0625 * @as(f32, @floatFromInt(i % 7));
        }
    }.f;
    const hashF32 = struct {
        fn f(vals: []const f32) u64 {
            var h: u64 = 14695981039346656037;
            for (vals) |v| {
                h ^= @as(u32, @bitCast(v));
                h *%= 1099511628211;
            }
            return h;
        }
    }.f;
    const hashComplex = struct {
        fn f(arr: m.mlx_array, n: usize, s: m.mlx_stream) !u64 {
            var re = m.mlx_array_new();
            defer _ = m.mlx_array_free(re);
            var im = m.mlx_array_new();
            defer _ = m.mlx_array_free(im);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_real(&re, arr, s));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_imag(&im, arr, s));
            const rp = m.mlx_array_data_float32(re).?[0..n];
            const ip = m.mlx_array_data_float32(im).?[0..n];
            var h: u64 = 14695981039346656037;
            for (0..n) |i| {
                h ^= @as(u32, @bitCast(rp[i]));
                h *%= 1099511628211;
                h ^= @as(u32, @bitCast(ip[i]));
                h *%= 1099511628211;
            }
            return h;
        }
    }.f;

    // 1D r2c & c2r across radf4 (16), radf3+5 (15), radf2+radfg prime 7 (14), and fftblue (521).
    const R1dCase = struct { n: usize, r2c_hash: u64, c2r_hash: u64 };
    const r1d_cases = [_]R1dCase{
        .{ .n = 16, .r2c_hash = 0xde0b5c80c12bcfa4, .c2r_hash = 0xf6882a24235a493f },
        .{ .n = 15, .r2c_hash = 0x11f55b8331badf97, .c2r_hash = 0x42a7b598eaf3652a },
        .{ .n = 14, .r2c_hash = 0xc3fd2be6c784ad5b, .c2r_hash = 0x5a7eba362628694e },
        .{ .n = 521, .r2c_hash = 0x99ab5e4a0f437064, .c2r_hash = 0xaa620976a3260c6f },
    };
    for (r1d_cases) |c| {
        const buf = try std.testing.allocator.alloc(f32, c.n);
        defer std.testing.allocator.free(buf);
        for (0..c.n) |i| buf[i] = genVal(i);
        const sh = [_]c_int{@intCast(c.n)};
        const ax = [_]c_int{0};
        const a = m.mlx_array_new_data(buf.ptr, &sh, 1, .float32);
        defer _ = m.mlx_array_free(a);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fft_rfftn(&out, a, &sh, 1, &ax, 1, .backward, cpu_s));
        try std.testing.expectEqual(c.r2c_hash, try hashComplex(out, c.n / 2 + 1, cpu_s));

        var back = m.mlx_array_new();
        defer _ = m.mlx_array_free(back);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fft_irfftn(&back, out, &sh, 1, &ax, 1, .backward, cpu_s));
        try std.testing.expectEqual(c.c2r_hash, hashF32(m.mlx_array_data_float32(back).?[0..c.n]));
    }

    // 1D c2c Bluestein (prime 101 and 521).
    const C1dCase = struct { n: usize, hash: u64 };
    for ([_]C1dCase{
        .{ .n = 101, .hash = 0x56664677093f95b9 },
        .{ .n = 521, .hash = 0x9bc9975d3beebb2d },
    }) |c| {
        const buf = try std.testing.allocator.alloc([2]f32, c.n);
        defer std.testing.allocator.free(buf);
        for (0..c.n) |i| buf[i] = .{ genVal(2 * i), genVal(2 * i + 1) };
        const sh = [_]c_int{@intCast(c.n)};
        const ax = [_]c_int{0};
        const a = m.mlx_array_new_data(buf.ptr, &sh, 1, .complex64);
        defer _ = m.mlx_array_free(a);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fft_fftn(&out, a, &sh, 1, &ax, 1, .backward, cpu_s));
        try std.testing.expectEqual(c.hash, try hashComplex(out, c.n, cpu_s));
    }

    // 2D c2c inverse (3, 16) axes={0, 1}: pins first-axis scaling (1/48 on axis 0, 1.0 on axis 1).
    {
        const H = 3;
        const W = 16;
        var buf: [H * W][2]f32 = undefined;
        for (0..H * W) |i| buf[i] = .{ genVal(2 * i), genVal(2 * i + 1) };
        const sh = [_]c_int{ H, W };
        const ax = [_]c_int{ 0, 1 };
        const a = m.mlx_array_new_data(&buf, &sh, 2, .complex64);
        defer _ = m.mlx_array_free(a);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fft_ifftn(&out, a, &sh, 2, &ax, 2, .backward, cpu_s));
        try std.testing.expectEqual(@as(u64, 0x3186ca3e6e24335c), try hashComplex(out, H * W, cpu_s));
    }

    // 2D r2c & c2r (3, 14) axes={0, 1}: exercises multi-axis r2c + c2r + radfg prime 7.
    {
        const H = 3;
        const W = 14;
        const HW = W / 2 + 1;
        var buf: [H * W]f32 = undefined;
        for (0..H * W) |i| buf[i] = genVal(i);
        const sh = [_]c_int{ H, W };
        const ax = [_]c_int{ 0, 1 };
        const a = m.mlx_array_new_data(&buf, &sh, 2, .float32);
        defer _ = m.mlx_array_free(a);

        var out = m.mlx_array_new();
        defer _ = m.mlx_array_free(out);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fft_rfftn(&out, a, &sh, 2, &ax, 2, .backward, cpu_s));
        try std.testing.expectEqual(@as(u64, 0xf7eb8419eb61b80c), try hashComplex(out, H * HW, cpu_s));

        var back = m.mlx_array_new();
        defer _ = m.mlx_array_free(back);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_fft_irfftn(&back, out, &sh, 2, &ax, 2, .backward, cpu_s));
        try std.testing.expectEqual(@as(u64, 0x0adb74231b6f6bc4), hashF32(m.mlx_array_data_float32(back).?[0 .. H * W]));
    }
}

test "mlx_compat: #1369 single-owner MLX_ENABLE_TF32 and MLX_DISABLE_COMPILE follow qsenv and runtime overrides" {
    const m = qs.mlx;
    defer {
        m.setEnableTf32Override(null);
        m.setEnableInt8QmmOverride(null);
        m.setCompileEnabledOverride(null);
        qs.config.resetForTest();
    }

    // Default qsenv: TF32 enabled, INT8 QMM disabled, compile enabled.
    try qs.config.setForTest(qs.EnvConfig{});
    m.setEnableTf32Override(null);
    m.setEnableInt8QmmOverride(null);
    m.setCompileEnabledOverride(null);
    try std.testing.expectEqual(true, try m.effectiveEnableTf32());
    try std.testing.expectEqual(false, try m.effectiveEnableInt8Qmm());
    try std.testing.expectEqual(true, try m.effectiveCompileEnabled());

    // qsenv MLX_ENABLE_TF32=0, MLX_ENABLE_INT8_QMM=1, and MLX_DISABLE_COMPILE=1 take effect through the single owner.
    try qs.config.setForTest((qs.EnvConfig{}).withOverride(.mlx_enable_tf32, false).withOverride(.mlx_enable_int8_qmm, true).withOverride(.mlx_disable_compile, true));
    try std.testing.expectEqual(false, try m.effectiveEnableTf32());
    try std.testing.expectEqual(true, try m.effectiveEnableInt8Qmm());
    try std.testing.expectEqual(false, try m.effectiveCompileEnabled());

    // Runtime overrides take precedence over env and null restores env.
    m.setEnableTf32Override(true);
    try std.testing.expectEqual(true, try m.effectiveEnableTf32());
    m.setEnableTf32Override(null);
    try std.testing.expectEqual(false, try m.effectiveEnableTf32());

    m.setEnableInt8QmmOverride(false);
    try std.testing.expectEqual(false, try m.effectiveEnableInt8Qmm());
    m.setEnableInt8QmmOverride(null);
    try std.testing.expectEqual(true, try m.effectiveEnableInt8Qmm());

    try std.testing.expectEqual(@as(c_int, 0), m.mlx_enable_compile());
    try std.testing.expectEqual(true, try m.effectiveCompileEnabled());
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_disable_compile());
    try std.testing.expectEqual(false, try m.effectiveCompileEnabled());
    m.setCompileEnabledOverride(null);
    try std.testing.expectEqual(false, try m.effectiveCompileEnabled());
}

test "stock_route: collapseGatherIndexDims matches MLX add_gather_strides_and_shapes" {
    const sr = qs.mlx.stock_route;

    // 1. gpt-oss MoE decode: lhs broadcast [1,1] -> [1,1,4] (stride 0), rhs sliced [1,1,4] from [1,1,32].
    const c_gptoss = sr.collapseGatherIndexDims(&.{ 1, 1, 4 }, &.{ 0, 0, 0 }, &.{ 32, 32, 1 });
    try std.testing.expectEqual(@as(usize, 1), c_gptoss.ndim);
    try std.testing.expectEqualSlices(i32, &.{4}, c_gptoss.shape[0..c_gptoss.ndim]);
    try std.testing.expectEqualSlices(i64, &.{0}, c_gptoss.strides[0][0..c_gptoss.ndim]);
    try std.testing.expectEqualSlices(i64, &.{1}, c_gptoss.strides[1][0..c_gptoss.ndim]);

    // 2. 2D cross-broadcast: lhs [2,1] -> [2,3] (strides [1,0]), rhs [1,3] -> [2,3] (strides [0,1]).
    const c_bcast2 = sr.collapseGatherIndexDims(&.{ 2, 3 }, &.{ 1, 0 }, &.{ 0, 1 });
    try std.testing.expectEqual(@as(usize, 2), c_bcast2.ndim);
    try std.testing.expectEqualSlices(i32, &.{ 2, 3 }, c_bcast2.shape[0..c_bcast2.ndim]);
    try std.testing.expectEqualSlices(i64, &.{ 1, 0 }, c_bcast2.strides[0][0..c_bcast2.ndim]);
    try std.testing.expectEqualSlices(i64, &.{ 0, 1 }, c_bcast2.strides[1][0..c_bcast2.ndim]);

    // 3. Transposed non-contiguous: [3,2] with col-major strides [1,3].
    const c_trans = sr.collapseGatherIndexDims(&.{ 3, 2 }, &.{ 1, 3 }, &.{ 1, 3 });
    try std.testing.expectEqual(@as(usize, 2), c_trans.ndim);
    try std.testing.expectEqualSlices(i32, &.{ 3, 2 }, c_trans.shape[0..c_trans.ndim]);
    try std.testing.expectEqualSlices(i64, &.{ 1, 3 }, c_trans.strides[0][0..c_trans.ndim]);
    try std.testing.expectEqualSlices(i64, &.{ 1, 3 }, c_trans.strides[1][0..c_trans.ndim]);

    // 4. Both contiguous multi-dim: collapses to 1D.
    const c_contig = sr.collapseGatherIndexDims(&.{ 2, 4 }, &.{ 4, 1 }, &.{ 4, 1 });
    try std.testing.expectEqual(@as(usize, 1), c_contig.ndim);
    try std.testing.expectEqualSlices(i32, &.{8}, c_contig.shape[0..c_contig.ndim]);
    try std.testing.expectEqualSlices(i64, &.{1}, c_contig.strides[0][0..c_contig.ndim]);
    try std.testing.expectEqualSlices(i64, &.{1}, c_contig.strides[1][0..c_contig.ndim]);

    // 5. All-ones shape: collapses to 1D {1} with zero strides.
    const c_ones = sr.collapseGatherIndexDims(&.{ 1, 1, 1 }, &.{ 0, 0, 0 }, &.{ 8, 4, 1 });
    try std.testing.expectEqual(@as(usize, 1), c_ones.ndim);
    try std.testing.expectEqualSlices(i32, &.{1}, c_ones.shape[0..c_ones.ndim]);
    try std.testing.expectEqualSlices(i64, &.{0}, c_ones.strides[0][0..c_ones.ndim]);
    try std.testing.expectEqualSlices(i64, &.{0}, c_ones.strides[1][0..c_ones.ndim]);

    // 6. 0-D scalar batch: normalizes to 1D {1} with zero strides so Metal never sees 0-length bytes.
    const c_scalar = sr.collapseGatherIndexDims(&.{}, &.{}, &.{});
    try std.testing.expectEqual(@as(usize, 1), c_scalar.ndim);
    try std.testing.expectEqualSlices(i32, &.{1}, c_scalar.shape[0..c_scalar.ndim]);
    try std.testing.expectEqualSlices(i64, &.{0}, c_scalar.strides[0][0..c_scalar.ndim]);
    try std.testing.expectEqualSlices(i64, &.{0}, c_scalar.strides[1][0..c_scalar.ndim]);
}

test "#1468 stock_unary planUnaryPair: ToFP8 and FromFP8 kernel names and wpt" {
    const su = qs.mlx.stock_unary;
    // Small contiguous -> v_
    const p1 = try su.planUnaryPair(.ToFP8, .float16, .uint8, &.{ 4, 8 }, &.{ 8, 1 }, 32, 32, true);
    try std.testing.expectEqualStrings("v_ToFP8float16uint8", p1.fnNameZ());
    try std.testing.expectEqual(@as(u32, 1), p1.wpt);
    const p2 = try su.planUnaryPair(.FromFP8, .uint8, .bfloat16, &.{ 4, 8 }, &.{ 8, 1 }, 32, 32, true);
    try std.testing.expectEqualStrings("v_FromFP8uint8bfloat16", p2.fnNameZ());
    // Large (>= 65536) contiguous -> vn_ with wpt based on in_dt (float32 -> 2, uint8 -> 8).
    const p3 = try su.planUnaryPair(.ToFP8, .float32, .uint8, &.{ 256, 256 }, &.{ 256, 1 }, 65536, 65536, true);
    try std.testing.expectEqualStrings("vn_ToFP8float32uint8", p3.fnNameZ());
    try std.testing.expectEqual(@as(u32, 2), p3.wpt);
    const p4 = try su.planUnaryPair(.FromFP8, .uint8, .float32, &.{ 256, 256 }, &.{ 256, 1 }, 65536, 65536, true);
    try std.testing.expectEqualStrings("vn_FromFP8uint8float32", p4.fnNameZ());
    try std.testing.expectEqual(@as(u32, 8), p4.wpt);
    // Strided -> gn1_
    const p5 = try su.planUnaryPair(.ToFP8, .bfloat16, .uint8, &.{ 4, 8 }, &.{ 1, 4 }, 32, 32, false);
    try std.testing.expectEqualStrings("gn1_ToFP8bfloat16uint8", p5.fnNameZ());
    // Invalid pairs refused
    try std.testing.expectError(qs.Error.InvalidDType, su.planUnaryPair(.ToFP8, .int32, .uint8, &.{4}, &.{1}, 4, 4, true));
    try std.testing.expectError(qs.Error.InvalidDType, su.planUnaryPair(.FromFP8, .float32, .float32, &.{4}, &.{1}, 4, 4, true));
}

test "#1468 stock_qqmm planQqmm and planGatherQqmm cover MLX 0.33.0 paths" {
    const sq = qs.mlx.stock_qqmm;
    const base_q: sq.QqmmCall = .{
        .mode = .nvfp4,
        .dtype = .bfloat16,
        .w_quantized = true,
        .has_global_scale = false,
        .m = 1,
        .n = 64,
        .k = 64,
        .x_offset = 0,
        .w_offset = 0,
        .scales_offset = 0,
        .supports_nax = true,
        .enable_tf32 = false,
        .arch_gen = 17,
        .arch_size = 's',
        .gpu_cores = 40,
    };
    // K=64, no global_scale -> qmv_quad
    const q1 = sq.planQqmm(base_q);
    try std.testing.expectEqual(sq.QqmmPath.qmv_quad, q1.path);
    try std.testing.expectEqualStrings("nvfp4_qmv_quad_bfloat16_t_gs_16_b_4_d_64_batch_0", q1.kernel_name.slice());
    try std.testing.expect(!q1.has_third_slot);

    // K=64 with global_scale -> skips qmv_quad, runs qmv (not fast since 64 % 512 != 0)
    var gs_q = base_q;
    gs_q.has_global_scale = true;
    const q2 = sq.planQqmm(gs_q);
    try std.testing.expectEqual(sq.QqmmPath.qmv, q2.path);
    try std.testing.expectEqualStrings("nvfp4_qmv_bfloat16_t_gs_16_b_4_hgs_1_batch_0_pr_0_r_4", q2.kernel_name.slice());

    // M=3, K=256 -> qmv_wide
    var wide_q = base_q;
    wide_q.m = 3;
    wide_q.k = 256;
    const q3 = sq.planQqmm(wide_q);
    try std.testing.expectEqual(sq.QqmmPath.qmv_wide, q3.path);
    try std.testing.expectEqualStrings("nvfp4_qmv_wide_bfloat16_t_gs_16_b_4_hgs_0_nv_3_kl_16_batch_0", q3.kernel_name.slice());

    // M=1, K=512, N=4096, gen 17 's' nvfp4 -> narrow qmv_fast r_2
    var nar_q = base_q;
    nar_q.k = 512;
    nar_q.n = 4096;
    const q4 = sq.planQqmm(nar_q);
    try std.testing.expectEqual(sq.QqmmPath.qmv, q4.path);
    try std.testing.expectEqualStrings("nvfp4_qmv_fast_bfloat16_t_gs_16_b_4_hgs_0_batch_0_pr_0_r_2", q4.kernel_name.slice());

    // M=64, N=512, K=512, has_global_scale=true, w_quantized=true, bf16, NAX -> staged qmm_t_nax
    var nax_q = gs_q;
    nax_q.m = 64;
    nax_q.n = 512;
    nax_q.k = 512;
    const q5 = sq.planQqmm(nax_q);
    try std.testing.expectEqual(sq.QqmmPath.qmm_t_nax, q5.path);
    try std.testing.expectEqualStrings("nvfp4_qmm_t_nax_bfloat16_t_gs_16_b_4_hgs_1_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", q5.kernel_name.slice());

    // M=64, N=512, K=512, has_global_scale=true, w_quantized=false -> dispatch_qmv (qmv_wide)
    var fq_q = nax_q;
    fq_q.w_quantized = false;
    const q6 = sq.planQqmm(fq_q);
    try std.testing.expectEqual(sq.QqmmPath.qmv_wide, q6.path);

    // GatherQQMM: sorted rhs with global_scale + bf16 + quantized 3-D w -> rhs_nax
    const g1 = sq.planGatherQqmm(.{
        .mode = .nvfp4,
        .dtype = .bfloat16,
        .w_quantized = true,
        .has_global_scale = true,
        .w_ndim = 3,
        .m = 1,
        .n = 128,
        .k = 64,
        .b = 16,
        .e = 2,
        .right_sorted = true,
        .supports_nax = true,
        .enable_tf32 = false,
        .arch_gen = 17,
        .arch_size = 's',
    });
    try std.testing.expectEqual(sq.GatherPath.rhs, g1.path);
    try std.testing.expectEqualStrings("nvfp4_gather_qmm_rhs_nax_bfloat16_t_gs_16_b_4_hgs_1_t_1_bm_32_bn_64", g1.kernel_name.slice());

    // GatherQQMM without global_scale -> always gather_qmv / gather_qmv_fast
    const g2 = sq.planGatherQqmm(.{
        .mode = .mxfp8,
        .dtype = .float16,
        .w_quantized = false,
        .has_global_scale = false,
        .w_ndim = 3,
        .m = 64,
        .n = 128,
        .k = 256,
        .b = 16,
        .e = 2,
        .right_sorted = true,
        .supports_nax = true,
        .enable_tf32 = false,
        .arch_gen = 17,
        .arch_size = 's',
    });
    try std.testing.expectEqual(sq.GatherPath.qmv, g2.path);
    try std.testing.expectEqualStrings("mxfp8_gather_qmv_fast_float16_t_gs_32_b_8_hgs_0", g2.kernel_name.slice());
}

test "stock_route (#1468): nvfp4 qmv_fast selects narrow r_2 on M5 Max (gen 17 s, N >= 4096)" {
    const sr = qs.mlx.stock_route;
    // M5 Max (gen 17, size 's'): nvfp4 qmv_fast with N >= 4096 selects r_2, bn=4.
    const r_narrow = sr.routeQmm(.{
        .mode = .nvfp4,
        .dtype = .bfloat16,
        .bits = 4,
        .group_size = 16,
        .m = 1,
        .n = 4096,
        .k = 1024,
        .x_offset = 0,
        .w_offset = 0,
        .transpose = true,
        .has_global_scale = true,
        .supports_nax = true,
        .arch_gen = 17,
        .arch_size = 's',
        .gpu_cores = 40,
    });
    try std.testing.expectEqualStrings("nvfp4_qmv_fast_bfloat16_t_gs_16_b_4_hgs_1_batch_0_pr_0_r_2", r_narrow.stock.kernel_name.slice());
    try std.testing.expectEqual([3]u32{ 1, 1024, 1 }, r_narrow.stock.grid);

    // Partial rows still test N % 8 != 0 while grid uses bn = 4 (ceil(4097 / 4) = 1025).
    const r_narrow_pr = sr.routeQmm(.{
        .mode = .nvfp4,
        .dtype = .float16,
        .bits = 4,
        .group_size = 16,
        .m = 1,
        .n = 4097,
        .k = 1024,
        .x_offset = 0,
        .w_offset = 0,
        .transpose = true,
        .has_global_scale = false,
        .supports_nax = true,
        .arch_gen = 17,
        .arch_size = 's',
        .gpu_cores = 40,
    });
    try std.testing.expectEqualStrings("nvfp4_qmv_fast_float16_t_gs_16_b_4_hgs_0_batch_0_pr_1_r_2", r_narrow_pr.stock.kernel_name.slice());
    try std.testing.expectEqual([3]u32{ 1, 1025, 1 }, r_narrow_pr.stock.grid);

    // Below N=4096 keeps r_4, bn=8.
    const r_wide = sr.routeQmm(.{
        .mode = .nvfp4,
        .dtype = .bfloat16,
        .bits = 4,
        .group_size = 16,
        .m = 1,
        .n = 2048,
        .k = 1024,
        .x_offset = 0,
        .w_offset = 0,
        .transpose = true,
        .has_global_scale = true,
        .supports_nax = true,
        .arch_gen = 17,
        .arch_size = 's',
        .gpu_cores = 40,
    });
    try std.testing.expectEqualStrings("nvfp4_qmv_fast_bfloat16_t_gs_16_b_4_hgs_1_batch_0_pr_0_r_4", r_wide.stock.kernel_name.slice());
    try std.testing.expectEqual([3]u32{ 1, 256, 1 }, r_wide.stock.grid);
}

test "#1369 part3: stock_route batched/1-bit/nvfp4 QMM routing" {
    const sr = qs.mlx.stock_route;

    // 1. 1-bit affine routes to `.kg_ops_mlx_all_quantized{,_nax}` across vector & matrix paths.
    {
        var c: sr.QmmCall = .{
            .mode = .affine,
            .dtype = .float16,
            .bits = 1,
            .group_size = 64,
            .transpose = true,
            .m = 1,
            .n = 32,
            .k = 128,
            .x_offset = 0,
            .w_offset = 0,
            .supports_nax = true,
            .arch_gen = 17,
            .arch_size = 's',
            .gpu_cores = 40,
        };
        const pq = sr.routeQmm(c).stock;
        try std.testing.expectEqual(qs.metal_units.UnitId.kg_ops_mlx_all_quantized, pq.unit);
        try std.testing.expectEqualStrings("affine_qmv_quad_float16_t_gs_64_b_1_d_128_batch_0", pq.kernel_name.slice());

        c.m = 64;
        c.n = 128;
        c.k = 256;
        const pnax = sr.routeQmm(c).stock;
        try std.testing.expectEqual(qs.metal_units.UnitId.kg_ops_mlx_all_quantized_nax, pnax.unit);
        try std.testing.expectEqualStrings("affine_qmm_t_nax_float16_t_gs_64_b_1_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_4_wn_1", pnax.kernel_name.slice());
    }

    // 2. Batched (`b > 1`, `non_batched = false`) affine & FP routes emit `batch_1` kernels
    //    (including nvfp4 `has_global_scale = true` with `batch_1`).
    {
        const cb: sr.QmmCall = .{
            .mode = .affine,
            .dtype = .bfloat16,
            .bits = 4,
            .group_size = 64,
            .transpose = true,
            .b = 4,
            .non_batched = false,
            .m = 28,
            .n = 32,
            .k = 64,
            .x_offset = 0,
            .w_offset = 0,
            .supports_nax = true,
            .arch_gen = 17,
            .arch_size = 's',
            .gpu_cores = 40,
        };
        const pb = sr.routeQmm(cb).stock;
        try std.testing.expectEqual(qs.metal_units.UnitId.kg_ops_mlx_all_quantized, pb.unit);
        try std.testing.expect(pb.batched);
        try std.testing.expectEqual(@as(u32, 4), pb.batch_size);
        try std.testing.expectEqualStrings("affine_qmv_quad_bfloat16_t_gs_64_b_4_d_64_batch_1", pb.kernel_name.slice());

        var cf = cb;
        cf.mode = .mxfp8;
        cf.bits = 8;
        cf.group_size = 32;
        cf.m = 64;
        cf.n = 64;
        cf.k = 128;
        const pfnax = sr.routeQmm(cf).stock;
        try std.testing.expectEqual(qs.metal_units.UnitId.kg_ops_mlx_all_fp_quantized_nax, pfnax.unit);
        try std.testing.expect(pfnax.batched);
        try std.testing.expectEqualStrings("mxfp8_qmm_t_nax_bfloat16_t_gs_32_b_8_hgs_0_alN_1_batch_1_bm_64_bn_64_wm_4_wn_1", pfnax.kernel_name.slice());

        var cnv_b = cf;
        cnv_b.mode = .nvfp4;
        cnv_b.bits = 4;
        cnv_b.group_size = 16;
        cnv_b.has_global_scale = true;
        const pnvb = sr.routeQmm(cnv_b).stock;
        try std.testing.expectEqual(qs.metal_units.UnitId.kg_ops_mlx_all_fp_quantized_nax, pnvb.unit);
        try std.testing.expect(pnvb.batched);
        try std.testing.expect(pnvb.has_global_scale);
        try std.testing.expectEqualStrings("nvfp4_qmm_t_nax_bfloat16_t_gs_16_b_4_hgs_1_alN_1_batch_1_bm_64_bn_64_wm_4_wn_1", pnvb.kernel_name.slice());

        var cnv = cf;
        cnv.mode = .nvfp4;
        cnv.bits = 4;
        cnv.group_size = 16;
        cnv.b = 1;
        cnv.non_batched = true;
        cnv.m = 4;
        cnv.n = 64;
        cnv.k = 128;
        const pnv = sr.routeQmm(cnv).stock;
        try std.testing.expectEqual(qs.metal_units.UnitId.kg_ops_mlx_all_fp_quantized, pnv.unit);
        try std.testing.expectEqualStrings("nvfp4_qmv_quad_bfloat16_t_gs_16_b_4_d_128_batch_0", pnv.kernel_name.slice());
    }

    // 3. Odd scales byte offset (`s_offset % 2 != 0`) must decline `qmv_nax` / `qmv_mma`
    //    matching Stock MLX `quantized.cpp:668` (`scales.offset() % 2 == 0`).
    {
        for ([_]sr.FloatDType{ .float16, .bfloat16 }) |dt| {
            var c_ultra: sr.QmmCall = .{
                .mode = .nvfp4,
                .dtype = dt,
                .bits = 4,
                .group_size = 16,
                .transpose = true,
                .m = 16,
                .n = 4128,
                .k = 4224,
                .x_offset = 0,
                .w_offset = 0,
                .s_offset = 0,
                .supports_nax = true,
                .arch_gen = 17,
                .arch_size = 'd',
                .gpu_cores = 80,
            };
            try std.testing.expectEqual(sr.MlxQmmChoice.qmv_nax, sr.chooseQmm(c_ultra));

            c_ultra.s_offset = 1;
            try std.testing.expect(sr.chooseQmm(c_ultra) != .qmv_nax);
            try std.testing.expect(std.meta.activeTag(sr.chooseQmm(c_ultra)) != .qmv_mma);
            const p_odd = sr.routeQmm(c_ultra).stock;
            try std.testing.expect(!std.mem.containsAtLeast(u8, p_odd.kernel_name.slice(), 1, "qmv_nax"));

            // Non-NAX (`qmv_mma`) also declines odd `s_offset`.
            var c_non_nax = c_ultra;
            c_non_nax.supports_nax = false;
            c_non_nax.arch_gen = 16;
            c_non_nax.s_offset = 0;
            try std.testing.expectEqual(std.meta.Tag(sr.MlxQmmChoice).qmv_mma, std.meta.activeTag(sr.chooseQmm(c_non_nax)));
            c_non_nax.s_offset = 1;
            try std.testing.expect(std.meta.activeTag(sr.chooseQmm(c_non_nax)) != .qmv_mma);
        }
    }

    // 4. Batch product `b == 1` with `non_batched = false` (e.g. `w[1, N, K']`):
    //    `M >= vector_limit` must still take split-K (`qmm_t_splitk` / `qmm_t_nax_splitk`)
    //    and non-split-K routes must keep `batched = false` (`_batch_0`), matching `quantized.cpp:2539`.
    {
        var c_sk: sr.QmmCall = .{
            .mode = .affine,
            .dtype = .bfloat16,
            .bits = 4,
            .group_size = 64,
            .transpose = true,
            .b = 1,
            .non_batched = false,
            .m = 64,
            .n = 256,
            .k = 4096,
            .x_offset = 0,
            .w_offset = 0,
            .supports_nax = false,
            .arch_gen = 16,
            .arch_size = 's',
            .gpu_cores = 40,
        };
        const ch_plain = sr.chooseQmm(c_sk);
        try std.testing.expectEqual(std.meta.Tag(sr.MlxQmmChoice).qmm_t_splitk, std.meta.activeTag(ch_plain));
        try std.testing.expectEqual(@as(u32, 32), ch_plain.qmm_t_splitk.split_k);
        try std.testing.expect(!sr.routeQmm(c_sk).stock.batched);

        c_sk.supports_nax = true;
        c_sk.arch_gen = 17;
        const ch_nax = sr.chooseQmm(c_sk);
        try std.testing.expectEqual(std.meta.Tag(sr.MlxQmmChoice).qmm_t_nax_splitk, std.meta.activeTag(ch_nax));
        try std.testing.expectEqual(@as(u32, 4), ch_nax.qmm_t_nax_splitk.split_k);
        try std.testing.expect(!sr.routeQmm(c_sk).stock.batched);

        // Non-split-K case with `b == 1, non_batched = false` keeps `batched = false` (`batch_0`).
        c_sk.k = 256;
        const p_b0 = sr.routeQmm(c_sk).stock;
        try std.testing.expect(!p_b0.batched);
        try std.testing.expect(std.mem.containsAtLeast(u8, p_b0.kernel_name.slice(), 1, "_batch_0_"));
    }
}

test "stock_route: #1484 complex64 matmul and gemv routing (non-NAX, small-dev tile, split-K complex64 partials)" {
    const sr = qs.mlx.stock_route;

    // 1. Even when supports_nax = true, complex64 never routes to NAX; small device ('g') uses bm64_bn32_bk8_wm4_wn1.
    const r_small = sr.routeMatmul(.{
        .dtype = .float32,
        .is_complex64 = true,
        .m = 64,
        .n = 64,
        .k = 64,
        .ldb = 64,
        .batch_size_out = 1,
        .transpose_a = false,
        .transpose_b = false,
        .supports_nax = true,
        .enable_tf32 = true,
        .arch_size = 'g',
    });
    try std.testing.expectEqual(std.meta.Tag(sr.MatmulRoute).fused, std.meta.activeTag(r_small));
    try std.testing.expect(r_small.fused.is_complex64);
    try std.testing.expectEqual(qs.metal_units.UnitId.kg_ops_mlx_all_steel_gemm_fused, r_small.fused.unit);
    try std.testing.expectEqualStrings("steel_gemm_fused_nn_complex64_complex64_bm64_bn32_bk8_wm4_wn1", r_small.fused.kernel_name.slice());

    // 2. Large K split-K uses complex64 partial buffer & kg_ops_mlx_all_steel_gemm_splitk.
    const r_splitk = sr.routeMatmul(.{
        .dtype = .float32,
        .is_complex64 = true,
        .m = 16,
        .n = 16,
        .k = 512,
        .ldb = 16,
        .batch_size_out = 1,
        .transpose_a = false,
        .transpose_b = false,
        .supports_nax = true,
        .enable_tf32 = true,
        .arch_size = 'd',
    });
    try std.testing.expectEqual(std.meta.Tag(sr.MatmulRoute).splitk, std.meta.activeTag(r_splitk));
    try std.testing.expect(r_splitk.splitk.is_complex64);
    try std.testing.expectEqual(qs.metal_units.UnitId.kg_ops_mlx_all_steel_gemm_splitk, r_splitk.splitk.unit);
    try std.testing.expect(std.mem.startsWith(u8, r_splitk.splitk.kernel_name.slice(), "steel_gemm_splitk_nn_complex64_complex64_"));

    // 3. GEMV uses kg_ops_mlx_all_gemv with complex64 kernel names.
    const g = sr.routeGemv(.{
        .dtype = .float32,
        .is_complex64 = true,
        .m = 1,
        .n = 16,
        .k = 64,
        .batch_size = 1,
        .transpose_a = false,
        .transpose_b = false,
        .has_c = false,
    }).?;
    try std.testing.expect(g.is_complex64);
    try std.testing.expectEqual(qs.metal_units.UnitId.kg_ops_mlx_all_gemv, g.unit);
    try std.testing.expect(std.mem.startsWith(u8, g.kernel_name.slice(), "gemv_t_complex64_"));
}

test "#1477 prewarm: build-generated manifest, SCHEDULE ordering, device filtering, and QS_NO_PREWARM opt-out" {
    const pw = qs.mlx.prewarm;

    // 1. Build-generated prewarm manifest is non-empty and every entry is a precompiled unit
    //    whose prewarm mode is declared in its `.unit` sidecar.
    try std.testing.expect(qs.metal_units.prewarm_units.len >= 20);
    for (qs.metal_units.prewarm_units) |entry| {
        const u = qs.metal_units.get(entry.id);
        try std.testing.expectEqual(qs.metal_units.AotPolicy.precompiled, u.aot);
        try std.testing.expect(qs.metal_units.unitSupportsMode(u, entry.mode));
        try std.testing.expect(qs.metal_units.unitPrewarmsMode(u, entry.mode));
        try std.testing.expectEqual(u.metal_std, entry.metal_std);
    }

    // 2. SCHEDULE places rope_freqs_float16 first for immediate MTLCompilerService XPC wakeup,
    //    covers every build-generated prewarm unit, and filters cleanly by supports_nax.
    try std.testing.expectEqual(qs.metal_units.UnitId.kg_ops_rope_mlx, pw.SCHEDULE[0].unit_id);
    try std.testing.expectEqualStrings("rope_freqs_float16", pw.SCHEDULE[0].fn_name);
    try std.testing.expect(pw.SCHEDULE[0].fc.len > 0);

    var nax_count: usize = 0;
    var non_nax_count: usize = 0;
    var saw_non_nax_attn_on_nax = false;
    var saw_metal4_on_non_nax = false;
    for (pw.SCHEDULE) |item| {
        if (pw.itemEligibleForDevice(item, true)) {
            nax_count += 1;
            if (item.unit_id == .kg_ops_mlx_steel_attention) saw_non_nax_attn_on_nax = true;
        }
        if (pw.itemEligibleForDevice(item, false)) {
            non_nax_count += 1;
            if (item.metal_std == .metal4_0) saw_metal4_on_non_nax = true;
        }
    }
    try std.testing.expect(nax_count > 15);
    try std.testing.expect(non_nax_count > 10);
    try std.testing.expect(!saw_non_nax_attn_on_nax);
    try std.testing.expect(!saw_metal4_on_non_nax);

    // 3. Auto-start gate obeys backend kind, QS_NO_PREWARM=1, and precompile_enabled.
    try std.testing.expect(!pw.shouldAutoStart(.cuda, false, true));
    try std.testing.expect(!pw.shouldAutoStart(.metal, true, true));
    try std.testing.expect(!pw.shouldAutoStart(.metal, false, false));
    try std.testing.expectEqual(@import("builtin").os.tag == .macos, pw.shouldAutoStart(.metal, false, true));

    // 4. QS_NO_PREWARM parses strictly through qsenv -> config.Memo -> config.Snapshot.
    const Lookup = struct {
        val: ?[]const u8,
        fn get(self: @This(), k: [:0]const u8) ?[]const u8 {
            if (std.mem.eql(u8, k, qs.config.envName(.no_prewarm))) return self.val;
            return null;
        }
    };
    {
        var memo: qs.config.Memo = .{};
        _ = try memo.loadFromLookup(Lookup{ .val = null }, Lookup.get);
        const snap = try memo.makeSnapshot();
        try std.testing.expect(!snap.no_prewarm);
    }
    {
        var memo: qs.config.Memo = .{};
        _ = try memo.loadFromLookup(Lookup{ .val = "1" }, Lookup.get);
        const snap = try memo.makeSnapshot();
        try std.testing.expect(snap.no_prewarm);
    }
    {
        var memo: qs.config.Memo = .{};
        try std.testing.expectError(qs.Error.InvalidEnvValue, memo.loadFromLookup(Lookup{ .val = "yes" }, Lookup.get));
    }
}

test "#1477 prewarm: foreground compile backoff, immediate stop cancellation, and concurrent start/stop race safety" {
    const pw = qs.mlx.prewarm;

    const State = struct {
        var calls: std.atomic.Value(u32) = .init(0);
        var last_ctx: std.atomic.Value(u64) = .init(0);
        var saw_fg_active: std.atomic.Value(bool) = .init(false);

        fn reset() void {
            calls.store(0, .release);
            last_ctx.store(0, .release);
            saw_fg_active.store(false, .release);
        }

        fn record(target_ctx_id: u64, _: *const pw.PrewarmItem) pw.CompileItemResult {
            if (qs.PipelineCache.foregroundCompilingCount() > 0) {
                saw_fg_active.store(true, .release);
            }
            last_ctx.store(target_ctx_id, .release);
            _ = calls.fetchAdd(1, .acq_rel);
            return .ok;
        }

        fn failFirst(_: u64, _: *const pw.PrewarmItem) pw.CompileItemResult {
            const idx = calls.fetchAdd(1, .acq_rel);
            return if (idx == 0) .failed else .ok;
        }

        fn stopFirst(_: u64, _: *const pw.PrewarmItem) pw.CompileItemResult {
            _ = calls.fetchAdd(1, .acq_rel);
            return .stop;
        }

        fn waitIdle() void {
            var spins: usize = 0;
            while (pw.activeWorkerCount() > 0 and spins < 500) : (spins += 1) {
                var ts: std.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
                _ = std.c.nanosleep(&ts, null);
            }
        }
    };

    const two_items = pw.SCHEDULE[0..2];

    // 1. While foreground compiling > 0, background prewarm pauses and does not invoke compile_fn.
    //    Calling stop() cancels the paused worker immediately without waiting for foreground.
    State.reset();
    qs.PipelineCache.enterForegroundCompileForTest();
    var fg_held = true;
    defer if (fg_held) qs.PipelineCache.leaveForegroundCompileForTest();

    try std.testing.expect(pw.startWithItems(42, true, 's', two_items, &State.record));
    {
        var ts: std.c.timespec = .{ .sec = 0, .nsec = 5_000_000 };
        _ = std.c.nanosleep(&ts, null);
    }
    try std.testing.expectEqual(@as(u32, 0), State.calls.load(.acquire));

    pw.stop();
    State.waitIdle();
    try std.testing.expectEqual(@as(u32, 0), pw.activeWorkerCount());
    try std.testing.expectEqual(@as(u32, 0), State.calls.load(.acquire));

    // 2. When foreground finishes, background prewarm resumes and completes all items.
    State.reset();
    try std.testing.expect(pw.startWithItems(99, true, 's', two_items, &State.record));
    {
        var ts: std.c.timespec = .{ .sec = 0, .nsec = 3_000_000 };
        _ = std.c.nanosleep(&ts, null);
    }
    try std.testing.expectEqual(@as(u32, 0), State.calls.load(.acquire));

    qs.PipelineCache.leaveForegroundCompileForTest();
    fg_held = false;
    State.waitIdle();
    try std.testing.expectEqual(@as(u32, 0), pw.activeWorkerCount());
    try std.testing.expectEqual(@as(u32, 2), State.calls.load(.acquire));
    try std.testing.expectEqual(@as(u64, 99), State.last_ctx.load(.acquire));
    try std.testing.expect(!State.saw_fg_active.load(.acquire));

    // 3. Rapid repeated start/stop cycles never hang, race, or leak active workers.
    State.reset();
    for (0..16) |i| {
        _ = pw.startWithItems(@as(u64, 1000 + i), true, 's', &pw.SCHEDULE, &State.record);
        pw.stop();
    }
    State.waitIdle();
    try std.testing.expectEqual(@as(u32, 0), pw.activeWorkerCount());

    // 4. Failed items increment failedItemCount() and NOT completedItemCount(); .stop halts immediately.
    State.reset();
    const ok_before = pw.completedItemCount();
    const fail_before = pw.failedItemCount();
    try std.testing.expect(pw.startWithItems(101, true, 's', two_items, &State.failFirst));
    State.waitIdle();
    try std.testing.expectEqual(@as(u32, 2), State.calls.load(.acquire));
    try std.testing.expectEqual(ok_before + 1, pw.completedItemCount());
    try std.testing.expectEqual(fail_before + 1, pw.failedItemCount());

    State.reset();
    const ok_before_stop = pw.completedItemCount();
    const fail_before_stop = pw.failedItemCount();
    try std.testing.expect(pw.startWithItems(102, true, 's', two_items, &State.stopFirst));
    State.waitIdle();
    try std.testing.expectEqual(@as(u32, 1), State.calls.load(.acquire));
    try std.testing.expectEqual(ok_before_stop, pw.completedItemCount());
    try std.testing.expectEqual(fail_before_stop, pw.failedItemCount());
}

fn fnConstantsEqual(a: qs.FnConstants, b: qs.FnConstants) bool {
    const as = a.slice();
    const bs = b.slice();
    if (as.len != bs.len) return false;
    for (as, bs) |ca, cb| {
        if (ca.index != cb.index or ca.kind != cb.kind or ca.value != cb.value) return false;
    }
    return true;
}

fn prewarmKeyMatchesRuntimeChooser(item: qs.mlx.prewarm.PrewarmItem, arch_char: u8) !bool {
    const sdpa = qs.mlx_sdpa_stock;
    const sr = qs.mlx.stock_route;
    switch (item.unit_id) {
        .kg_ops_mlx_steel_attention_nax => {
            const want_fc = sdpa.buildFullFc(true, true, false, true, false, false, -1);
            if (!fnConstantsEqual(item.fc, want_fc)) return false;
            inline for (.{ qs.DType.float16, qs.DType.bfloat16 }) |dt| {
                inline for (.{ @as(u32, 64), @as(u32, 128) }) |d| {
                    const name = try sdpa.fullNaxName(dt, d, d, false);
                    if (std.mem.eql(u8, item.fn_name, name)) return true;
                }
            }
            return false;
        },
        .kg_ops_mlx_steel_attention => {
            const want_fc = sdpa.buildFullFc(true, true, false, true, false, false, -1);
            if (!fnConstantsEqual(item.fc, want_fc)) return false;
            var info: qs.DeviceInfo = .{ .backend = .metal, .matrix_accel = .none };
            const arch = [_]u8{ 'a', 'p', 'p', 'l', 'e', 'g', 'p', 'u', '_', 'g', '1', '6', arch_char };
            @memcpy(info.arch_name_buf[0..arch.len], &arch);
            info.arch_name_len = arch.len;
            const p = sdpa.plan(
                info,
                .{ .B = 1, .H = 4, .kvH = 1, .qL = 64, .kL = 64, .D = 128, .V_D = 128, .dtype = .float16 },
                .{ .is_causal = true, .is_gpu_stream = true, .force_fused = true },
            );
            const bk = switch (p) {
                .full_steel => |fs| fs.bk,
                else => return false,
            };
            const name = try sdpa.fullSteelName(.float16, bk, 128, 128, false);
            return std.mem.eql(u8, item.fn_name, name);
        },
        .kg_ops_mlx_scaled_dot_product_attention => {
            if (item.sdpa_2pass_gqa == 0) return false;
            var info: qs.DeviceInfo = .{ .backend = .metal };
            const arch = [_]u8{ 'a', 'p', 'p', 'l', 'e', 'g', 'p', 'u', '_', 'g', '1', '7', arch_char };
            @memcpy(info.arch_name_buf[0..arch.len], &arch);
            info.arch_name_len = arch.len;
            const p = sdpa.plan(
                info,
                .{
                    .B = 1,
                    .H = item.sdpa_2pass_gqa,
                    .kvH = 1,
                    .qL = qs.mlx.prewarm.SDPA_2PASS_PREWARM_QL,
                    .kL = qs.mlx.prewarm.SDPA_2PASS_PREWARM_KL,
                    .D = 128,
                    .V_D = 128,
                    .dtype = .bfloat16,
                },
                .{ .is_gpu_stream = true, .force_fused = true },
            );
            const blocks = switch (p) {
                .vector_2pass => |vp| blk_vp: {
                    if (vp.use_gqa_p1) return false;
                    break :blk_vp vp.blocks;
                },
                else => return false,
            };
            const want_fc = sdpa.buildVectorFc(false, false, false, false, @intCast(blocks), -1);
            if (!fnConstantsEqual(item.fc, want_fc)) return false;
            inline for (.{ qs.DType.float16, qs.DType.bfloat16 }) |dt| {
                inline for (.{ @as(u32, 64), @as(u32, 128) }) |d| {
                    const name = try sdpa.vector2Pass1Name(dt, d, d);
                    if (std.mem.eql(u8, item.fn_name, name)) return true;
                }
            }
            return false;
        },
        .kg_ops_mlx_all_quantized_nax => {
            inline for (.{ sr.FloatDType.float16, sr.FloatDType.bfloat16 }) |dt| {
                const route = sr.routeQmm(.{
                    .mode = .affine,
                    .dtype = dt,
                    .bits = 4,
                    .group_size = 64,
                    .transpose = true,
                    .m = 64,
                    .n = 64,
                    .k = 64,
                    .b = 2,
                    .non_batched = false,
                    .x_offset = 0,
                    .w_offset = 0,
                    .supports_nax = true,
                    .arch_gen = 16,
                    .arch_size = arch_char,
                    .gpu_cores = 40,
                });
                switch (route) {
                    .stock => |p| if (p.unit == item.unit_id and p.math_mode == item.math_mode and std.mem.eql(u8, p.kernel_name.slice(), item.fn_name)) return true,
                    else => {},
                }
            }
            return false;
        },
        .kg_ops_mlx_all_quantized => {
            inline for (.{ sr.FloatDType.float16, sr.FloatDType.bfloat16 }) |dt| {
                const route = sr.routeQmm(.{
                    .mode = .affine,
                    .dtype = dt,
                    .bits = 4,
                    .group_size = 64,
                    .transpose = true,
                    .m = 1,
                    .n = 64,
                    .k = 512,
                    .b = 2,
                    .non_batched = false,
                    .x_offset = 0,
                    .w_offset = 0,
                    .supports_nax = true,
                    .arch_gen = 16,
                    .arch_size = arch_char,
                    .gpu_cores = 40,
                });
                switch (route) {
                    .stock => |p| if (p.unit == item.unit_id and p.math_mode == item.math_mode and std.mem.eql(u8, p.kernel_name.slice(), item.fn_name)) return true,
                    else => {},
                }
            }
            return false;
        },
        else => return true,
    }
}

fn scheduleCoversSdpa2Pass(
    items: []const qs.mlx.prewarm.PrewarmItem,
    arch_char: u8,
    gqa: u32,
    dt: qs.DType,
    d: u32,
) !bool {
    const sdpa = qs.mlx_sdpa_stock;
    var info: qs.DeviceInfo = .{ .backend = .metal };
    const arch = [_]u8{ 'a', 'p', 'p', 'l', 'e', 'g', 'p', 'u', '_', 'g', '1', '7', arch_char };
    @memcpy(info.arch_name_buf[0..arch.len], &arch);
    info.arch_name_len = arch.len;
    const p = sdpa.plan(
        info,
        .{
            .B = 1,
            .H = gqa,
            .kvH = 1,
            .qL = qs.mlx.prewarm.SDPA_2PASS_PREWARM_QL,
            .kL = qs.mlx.prewarm.SDPA_2PASS_PREWARM_KL,
            .D = d,
            .V_D = d,
            .dtype = dt,
        },
        .{ .is_gpu_stream = true, .force_fused = true },
    );
    const blocks = switch (p) {
        .vector_2pass => |vp| blk_vp: {
            if (vp.use_gqa_p1) return false;
            break :blk_vp vp.blocks;
        },
        else => return false,
    };
    const want_name = try sdpa.vector2Pass1Name(dt, d, d);
    const want_fc = sdpa.buildVectorFc(false, false, false, false, @intCast(blocks), -1);
    for (items) |raw_item| {
        if (raw_item.unit_id != .kg_ops_mlx_scaled_dot_product_attention) continue;
        const item = qs.mlx.prewarm.resolveItemForArch(raw_item, arch_char);
        if (std.mem.eql(u8, item.fn_name, want_name) and fnConstantsEqual(item.fc, want_fc)) {
            return true;
        }
    }
    return false;
}

test "mlx: #1477 prewarm schedule keys match runtime choosers across Apple tiers and reject dead keys" {
    const pw = qs.mlx.prewarm;
    const sdpa = qs.mlx_sdpa_stock;
    const all_tiers = [_]u8{ 'g', 'c', 's', 'd', 'p', 'l' };

    // 1. Every SCHEDULE entry resolved for each Apple Silicon tier ('g', 'c', 's', 'd', 'p', 'l')
    //    must match an actual runtime chooser key (unit, fn_name, math_mode, fc).
    for (all_tiers) |arch_char| {
        for (pw.SCHEDULE) |raw_item| {
            const item = pw.resolveItemForArch(raw_item, arch_char);
            try std.testing.expect(try prewarmKeyMatchesRuntimeChooser(item, arch_char));
        }
    }

    // 2. Verify device-tier SDPA 2-pass blocks resolve dynamically:
    //    - Max ('s'): gqa=4 -> 64, gqa=8 -> 128 (never stuck at 32 or gqa=4-only 64).
    //    - Ultra ('d'): 128 for both gqa=4 and gqa=8.
    const sdpa_gqa4_item = blk: {
        for (pw.SCHEDULE) |it| {
            if (it.unit_id == .kg_ops_mlx_scaled_dot_product_attention and it.sdpa_2pass_gqa == 4) break :blk it;
        }
        unreachable;
    };
    const sdpa_gqa8_item = blk: {
        for (pw.SCHEDULE) |it| {
            if (it.unit_id == .kg_ops_mlx_scaled_dot_product_attention and it.sdpa_2pass_gqa == 8) break :blk it;
        }
        unreachable;
    };
    try std.testing.expectEqual(
        sdpa.buildVectorFc(false, false, false, false, 64, -1).slice()[6].value,
        pw.resolveItemForArch(sdpa_gqa4_item, 's').fc.slice()[6].value,
    );
    try std.testing.expectEqual(
        sdpa.buildVectorFc(false, false, false, false, 128, -1).slice()[6].value,
        pw.resolveItemForArch(sdpa_gqa8_item, 's').fc.slice()[6].value,
    );
    try std.testing.expectEqual(
        sdpa.buildVectorFc(false, false, false, false, 128, -1).slice()[6].value,
        pw.resolveItemForArch(sdpa_gqa4_item, 'd').fc.slice()[6].value,
    );
    try std.testing.expectEqual(
        sdpa.buildVectorFc(false, false, false, false, 128, -1).slice()[6].value,
        pw.resolveItemForArch(sdpa_gqa8_item, 'd').fc.slice()[6].value,
    );

    // 2b. Full SCHEDULE covers both gqa=4 and gqa=8 across all (dt, D) on every tier,
    //     while a gqa=4-only schedule fails to cover M5 Max ('s') gqa=8 (blocks=128).
    for (all_tiers) |arch_char| {
        inline for (.{ @as(u32, 4), @as(u32, 8) }) |gqa| {
            inline for (.{ qs.DType.float16, qs.DType.bfloat16 }) |dt| {
                inline for (.{ @as(u32, 64), @as(u32, 128) }) |d| {
                    try std.testing.expect(try scheduleCoversSdpa2Pass(&pw.SCHEDULE, arch_char, gqa, dt, d));
                }
            }
        }
    }
    var gqa4_only_buf: [pw.SCHEDULE.len]pw.PrewarmItem = undefined;
    var gqa4_only_len: usize = 0;
    for (pw.SCHEDULE) |it| {
        if (it.unit_id == .kg_ops_mlx_scaled_dot_product_attention and it.sdpa_2pass_gqa == 8) continue;
        gqa4_only_buf[gqa4_only_len] = it;
        gqa4_only_len += 1;
    }
    const gqa4_only = gqa4_only_buf[0..gqa4_only_len];
    inline for (.{ qs.DType.float16, qs.DType.bfloat16 }) |dt| {
        inline for (.{ @as(u32, 64), @as(u32, 128) }) |d| {
            try std.testing.expect(!try scheduleCoversSdpa2Pass(gqa4_only, 's', 8, dt, d));
        }
    }

    // 3. Negative mutant checks: the previously dead keys MUST be rejected.
    var dead_steel = pw.SCHEDULE[0];
    dead_steel.unit_id = .kg_ops_mlx_steel_attention_nax;
    dead_steel.fn_name = "steel_attention_float16_bq64_bk32_bd128_bv128_wm4_wn1_maskbool_";
    dead_steel.fc = sdpa.buildFullFc(true, true, false, true, false, false, -1);
    try std.testing.expect(!try prewarmKeyMatchesRuntimeChooser(dead_steel, 's'));

    var dead_sdpa = sdpa_gqa4_item;
    dead_sdpa.fc = sdpa.buildVectorFc(false, false, false, false, 32, -1);
    try std.testing.expect(!try prewarmKeyMatchesRuntimeChooser(dead_sdpa, 's'));
    try std.testing.expect(!try prewarmKeyMatchesRuntimeChooser(dead_sdpa, 'd'));

    var dead_qmm = pw.SCHEDULE[0];
    dead_qmm.unit_id = .kg_ops_mlx_all_quantized_nax;
    dead_qmm.math_mode = .mlx_stock;
    dead_qmm.fn_name = "affine_qmm_t_nax_float16_t_gs_64_b_4_hgs_0_alN_1_batch_0_bm_64_bn_64_wm_2_wn_2";
    try std.testing.expect(!try prewarmKeyMatchesRuntimeChooser(dead_qmm, 's'));
    dead_qmm.fn_name = "affine_qmm_t_nax_float16_t_gs_64_b_4_hgs_0_alN_1_batch_1_bm_64_bn_64_wm_2_wn_2";
    try std.testing.expect(!try prewarmKeyMatchesRuntimeChooser(dead_qmm, 's'));

    var dead_qmv = pw.SCHEDULE[0];
    dead_qmv.unit_id = .kg_ops_mlx_all_quantized;
    dead_qmv.math_mode = .mlx_stock;
    dead_qmv.fn_name = "affine_qmv_fast_float16_t_gs_64_b_4_hgs_0_batch_0_pr_0_r_4";
    try std.testing.expect(!try prewarmKeyMatchesRuntimeChooser(dead_qmv, 's'));
}

test "mlx: #1457 single-array collapse_contiguous_dims, large binary vv2/vs2/sv2, copy 2d grid, and neg-stride reduce plan" {
    const sr = qs.mlx.stock_reduce;
    const ss = qs.mlx.stock_sort;
    const su = qs.mlx.stock_unary;
    const sb = qs.mlx.stock_binary;
    const sc = qs.mlx.stock_copy;
    const sk = qs.mlx.stock_kernel;

    // 1. Single-array collapse_contiguous_dims skips size-1 axes before merging adjacent dims
    //    (Stock `mlx/backend/common/utils.cpp:84-117`).
    {
        const c = sr.collapse_contiguous_dims_1(&.{ 8, 3, 1, 5 }, &.{ 15, 5, 1, 1 }, std.math.maxInt(i32));
        try std.testing.expectEqual(@as(usize, 1), c.len);
        try std.testing.expectEqual(@as(i32, 120), c.shape[0]);
        try std.testing.expectEqual(@as(i64, 1), c.strides[0]);

        const c_all1 = sr.collapse_contiguous_dims_1(&.{ 1, 1, 1 }, &.{ 0, 5, 1 }, std.math.maxInt(i32));
        try std.testing.expectEqual(@as(usize, 1), c_all1.len);
        try std.testing.expectEqual(@as(i32, 1), c_all1.shape[0]);
        try std.testing.expectEqual(@as(i64, 1), c_all1.strides[0]);

        // Sort on axis 0 of [4, 8, 3, 1, 5] strides [120, 15, 5, 1, 1]: non-sort axes [8, 3, 1, 5]
        // collapse to single dim [120] stride 1 -> contiguous `c_block_sort`.
        const p_sort = try ss.planSort(
            .float32,
            &.{ 4, 8, 3, 1, 5 },
            &.{ 120, 15, 5, 1, 1 },
            &.{ 120, 15, 5, 1, 1 },
            true,
            0,
            false,
        );
        try std.testing.expect(p_sort.contiguous);
        try std.testing.expectEqualStrings("c_block_sort_float32_float32_bn32_tn4", p_sort.fnNameZ());

        // Non-contiguous unary on [8, 3, 1, 5] strides [30, 10, 1, 2] collapses to [120] stride 2.
        const p_un = try su.planUnary(.Exp, .float32, &.{ 8, 3, 1, 5 }, &.{ 30, 10, 1, 2 }, 120, 240, false);
        try std.testing.expectEqual(@as(u32, 2), p_un.ndim);
        try std.testing.expectEqual(@as(i32, 1), p_un.shape[0]);
        try std.testing.expectEqual(@as(i32, 120), p_un.shape[1]);
        try std.testing.expectEqual(@as(i64, 2), p_un.strides[1]);
    }

    // 2. Reduction on reversed outer axis [64, 128] strides [-128, 1] reducing axis 1 selects
    //    `GeneralContiguousReduce` (row_reduce, no pre-copy); negative reduction axis selects `GeneralReduce`.
    {
        const m_outer_neg: sr.ArrayMeta = .{
            .ndim = 2,
            .shape = .{ 64, 128, 0, 0, 0, 0, 0, 0 },
            .strides = .{ -128, 1, 0, 0, 0, 0, 0, 0 },
            .size = 64 * 128,
            .data_size = 64 * 128,
            .nbytes = 64 * 128 * 4,
            .dtype = .float32,
            .contiguous = false,
            .row_contiguous = false,
        };
        const p_ok = sr.get_reduction_plan(m_outer_neg, &.{1});
        try std.testing.expectEqual(sr.ReductionPlanType.GeneralContiguousReduce, p_ok.plan_type);
        const dec = sr.decideReduce(.sum, m_outer_neg, 64, &.{1}, p_ok);
        try std.testing.expectEqual(sr.ReduceStrategy.row_looped, dec.strategy);

        var m_red_neg = m_outer_neg;
        m_red_neg.strides = .{ 128, -1, 0, 0, 0, 0, 0, 0 };
        const p_gen = sr.get_reduction_plan(m_red_neg, &.{1});
        try std.testing.expectEqual(sr.ReductionPlanType.GeneralReduce, p_gen.plan_type);
    }

    // 3. Binary ops with > UINT32_MAX elements select vv2_/vs2_/sv2_ with Stock 2D grid dims.
    {
        const big_total: u64 = @as(u64, 65536) * 65537; // 4,295,032,832 > u32::MAX
        const big_shape = [_]i32{ 65536, 65537 };
        const big_str = [_]i64{ 65537, 1 };
        const scalar_str = [_]i64{ 0, 0 };
        const vec_l: sb.ArrayLayout = .{ .data_size = big_total, .contiguous = true, .row_contiguous = true, .col_contiguous = false };
        const sca_l: sb.ArrayLayout = .{ .data_size = 1, .contiguous = true, .row_contiguous = false, .col_contiguous = false };

        const p_vv2 = sb.planBinary(.add, .float32, 2, &big_shape, &big_str, &big_str, vec_l, vec_l, big_total).?;
        try std.testing.expect(p_vv2.large);
        try std.testing.expectEqual(@as(u32, 2), p_vv2.wpt);
        try std.testing.expectEqualStrings("vv2_Addfloat32", p_vv2.fnNameZ());
        try std.testing.expectEqual([2]u32{ 32768 * 65537, 1 }, p_vv2.grid_2d);

        const p_vs2 = sb.planBinary(.add, .float32, 2, &big_shape, &big_str, &scalar_str, vec_l, sca_l, big_total).?;
        try std.testing.expectEqualStrings("vs2_Addfloat32", p_vs2.fnNameZ());
        try std.testing.expectEqual([2]u32{ 32768 * 65537, 1 }, p_vs2.grid_2d);

        const p_sv2 = sb.planBinary(.add, .float32, 2, &big_shape, &scalar_str, &big_str, sca_l, vec_l, big_total).?;
        try std.testing.expectEqualStrings("sv2_Addfloat32", p_sv2.fnNameZ());
        try std.testing.expectEqual([2]u32{ 32768 * 65537, 1 }, p_sv2.grid_2d);

        // True 2D split when total / wpt > UINT32_MAX: [131072, 65537] / 2 -> (65537, 65536).
        const huge_total: u64 = @as(u64, 131072) * 65537;
        const huge_shape = [_]i32{ 131072, 65537 };
        const huge_l: sb.ArrayLayout = .{ .data_size = huge_total, .contiguous = true, .row_contiguous = true, .col_contiguous = false };
        const p_vv2_2d = sb.planBinary(.add, .float32, 2, &huge_shape, &big_str, &big_str, huge_l, huge_l, huge_total).?;
        try std.testing.expectEqualStrings("vv2_Addfloat32", p_vv2_2d.fnNameZ());
        try std.testing.expectEqual([2]u32{ 65537, 65536 }, p_vv2_2d.grid_2d);

        const p_i64 = sb.planBinary(.add, .int64, 2, &big_shape, &big_str, &big_str, vec_l, vec_l, big_total).?;
        try std.testing.expectEqualStrings("vv2_Addint64", p_i64.fnNameZ());
        try std.testing.expectEqual([2]u32{ 65537, 65536 }, p_i64.grid_2d);

        // Unfactorizable > u32::MAX int64 shape returns null cleanly.
        const bad_shape = [_]i32{ std.math.maxInt(i32), std.math.maxInt(i32), 3 };
        const bad_str = [_]i64{ 3 * @as(i64, std.math.maxInt(i32)), 3, 1 };
        const bad_total: u64 = @as(u64, std.math.maxInt(i32)) * std.math.maxInt(i32) * 3;
        const bad_l: sb.ArrayLayout = .{ .data_size = bad_total, .contiguous = true, .row_contiguous = true, .col_contiguous = false };
        try std.testing.expectEqual(@as(?sb.BinaryPlan, null), sb.planBinary(.add, .int64, 3, &bad_shape, &bad_str, &bad_str, bad_l, bad_l, bad_total));
    }

    // 4. stock_copy large v2/s2 uses stock_kernel.get_2d_grid_dims_divisor directly.
    {
        const big_total: u64 = @as(u64, 65536) * 65537;
        const big_shape = [_]i32{ 65536, 65537 };
        const big_str = [_]i64{ 65537, 1 };
        const p_v2 = try sc.planCopy(.float32, .float16, &big_shape, &big_str, &big_str, big_total, big_total, .Vector, false);
        try std.testing.expect(p_v2.large);
        try std.testing.expectEqualStrings("v2_copyfloat32float16", p_v2.fnNameZ());
        try std.testing.expectEqual(try sk.get_2d_grid_dims_divisor(&big_shape, &big_str, 4), p_v2.grid_2d);

        const p_s2 = try sc.planCopy(.float32, .float32, &big_shape, &.{}, &.{}, 1, big_total, .Scalar, false);
        try std.testing.expect(p_s2.large);
        try std.testing.expectEqualStrings("s2_copyfloat32float32", p_s2.fnNameZ());
        try std.testing.expectEqual(try sk.get_2d_grid_dims_divisor(&big_shape, &big_str, 2), p_s2.grid_2d);

        const bad_shape = [_]i32{ std.math.maxInt(i32), std.math.maxInt(i32), 3 };
        const bad_str = [_]i64{ 3 * @as(i64, std.math.maxInt(i32)), 3, 1 };
        const bad_total: u64 = @as(u64, std.math.maxInt(i32)) * std.math.maxInt(i32) * 3;
        try std.testing.expectError(
            qs.Error.InvalidShape,
            sc.planCopy(.int64, .int64, &bad_shape, &bad_str, &bad_str, bad_total, bad_total, .Vector, false),
        );
        try std.testing.expectEqual(@as(?[2]u32, null), su.computeUnaryV2Grid(&.{ 4, 0 }, &.{ 1, 1 }, 1));
        try std.testing.expectEqual(@as(?[2]u32, null), su.computeUnaryV2Grid(&.{4}, &.{1}, 0));
    }
}

test "#1514 MemPool.acquireExact: page-exact sizing, exact mark, ledger/residency, backpressure, wide bypass, and first-free release" {
    const FakeExact = struct {
        var dev_raw: u8 = 0;
        var queue_raw: u8 = 0;
        var adds: std.atomic.Value(usize) = .init(0);
        var removes: std.atomic.Value(usize) = .init(0);
        var flushes: std.atomic.Value(usize) = .init(0);
        var freed_ptrs: std.atomic.Value(usize) = .init(0);
        var alloc_lens_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
        var alloc_map: [64]struct { ptr: usize = 0, len: usize = 0 } = @splat(.{});

        fn reset() void {
            adds.store(0, .release);
            removes.store(0, .release);
            flushes.store(0, .release);
            freed_ptrs.store(0, .release);
            _ = std.c.pthread_mutex_lock(&alloc_lens_mu);
            defer _ = std.c.pthread_mutex_unlock(&alloc_lens_mu);
            alloc_map = @splat(.{});
        }

        fn resAdd(_: *anyopaque, _: *anyopaque) void {
            _ = adds.fetchAdd(1, .monotonic);
        }
        fn resRemove(_: *anyopaque, _: *anyopaque) void {
            _ = removes.fetchAdd(1, .monotonic);
        }
        fn resCommit(_: *anyopaque) void {}
        fn flushCb(_: *anyopaque) void {
            _ = flushes.fetchAdd(1, .acq_rel);
        }

        var fail_alloc: std.atomic.Value(bool) = .init(false);

        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            if (fail_alloc.load(.acquire)) return qs.Error.OutOfMemory;
            // Allocate metadata-only slice capped at 64 KiB backing while reporting logical `len`
            // so 16+ MiB backpressure tests do not burn host RAM in headless unit tests.
            const host_len = @min(len, 64 * 1024);
            const slice = std.heap.c_allocator.alloc(u8, host_len) catch return qs.Error.OutOfMemory;
            _ = std.c.pthread_mutex_lock(&alloc_lens_mu);
            defer _ = std.c.pthread_mutex_unlock(&alloc_lens_mu);
            for (&alloc_map) |*slot| {
                if (slot.ptr == 0) {
                    slot.* = .{ .ptr = @intFromPtr(slice.ptr), .len = host_len };
                    break;
                }
            }
            return .{ .raw = @ptrCast(slice.ptr), .host_ptr = slice.ptr, .len = len, .domain = domain };
        }

        fn bufRelease(raw: *anyopaque) void {
            const addr = @intFromPtr(raw);
            var host_len: usize = 0;
            {
                _ = std.c.pthread_mutex_lock(&alloc_lens_mu);
                defer _ = std.c.pthread_mutex_unlock(&alloc_lens_mu);
                for (&alloc_map) |*slot| {
                    if (slot.ptr == addr) {
                        host_len = slot.len;
                        slot.* = .{};
                        break;
                    }
                }
            }
            if (host_len > 0) {
                const p: [*]u8 = @ptrCast(raw);
                std.heap.c_allocator.free(p[0..host_len]);
                _ = freed_ptrs.fetchAdd(1, .acq_rel);
            }
        }

        const vt: qs.backend.VTable = .{
            .kind = .metal,
            .deviceInitDefault = undefined,
            .deviceRelease = undefined,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = undefined,
            .streamRelease = undefined,
            .residencyAdd = resAdd,
            .residencyRemove = resRemove,
            .residencyCommit = resCommit,
            .bufferAlloc = bufAlloc,
            .bufferWrapHostNoCopy = undefined,
            .bufferRetain = undefined,
            .bufferRelease = bufRelease,
            .copyH2D = undefined,
            .copyD2H = undefined,
            .kernelCompile = undefined,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = undefined,
            .eventCreate = undefined,
            .eventRelease = undefined,
            .eventValue = undefined,
            .eventSignalCpu = undefined,
            .cmdBegin = undefined,
            .cmdWaitEvent = undefined,
            .cmdSignalEvent = undefined,
            .cmdBeginCompute = undefined,
            .cmdBeginComputeConcurrent = null,
            .encSetKernel = undefined,
            .encSetBuffer = undefined,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = undefined,
            .encSetSharedMem = undefined,
            .encBarrier = undefined,
            .encLaunchBlocks = undefined,
            .encLaunchThreads = undefined,
            .encEnd = undefined,
            .cmdAddCompletedHandler = undefined,
            .cmdCommitAsync = undefined,
            .cmdWait = undefined,
            .cmdCommitAndWait = undefined,
            .cmdRelease = undefined,
            .lastError = undefined,
        };
    };
    FakeExact.reset();

    var prof: qs.quickdevice.DeviceProfile = .{};
    defer prof.deinit(std.testing.allocator);
    try prof.setField(std.testing.allocator, .page_size, 16 * 1024, .host);
    try prof.setField(std.testing.allocator, .total_memory_bytes, 4 * 1024 * 1024 * 1024, .host);
    try prof.setField(std.testing.allocator, .max_buffer_bytes, 2 * 1024 * 1024 * 1024, .host);
    try prof.setField(std.testing.allocator, .recommended_working_set_bytes, 2 * 1024 * 1024 * 1024, .host);
    try prof.setField(std.testing.allocator, .unified_memory, true, .host);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);

    const dev: qs.Device = .{
        .vt = &FakeExact.vt,
        .raw = @ptrCast(&FakeExact.dev_raw),
        .info = .{ .backend = .metal, .has_unified_memory = true, .matrix_accel = .none },
        .env = try qs.config.snapshot(),
        .facts = facts,
    };
    const queue: qs.Stream = .{ .vt = &FakeExact.vt, .raw = @ptrCast(&FakeExact.queue_raw) };
    const hc = try qs.HoldContext.createForQueue(queue.raw, FakeExact.resAdd, FakeExact.resRemove, FakeExact.resCommit, &facts.ledger);
    defer hc.destroy();

    var pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, dev, queue, hc);
    defer pool.deinit();

    var active_bytes = std.atomic.Value(usize).init(0);
    var memory_limit = std.atomic.Value(usize).init(512 * 1024 * 1024);
    var flush_dummy: u8 = 0;
    pool.setBackpressure(&active_bytes, &memory_limit, @ptrCast(&flush_dummy), &FakeExact.flushCb);

    // 1. Page-exact rounding: 16 MiB + 1 byte -> 16 MiB + 16 KiB (NOT 24 MiB slab class).
    const req1: usize = 16 * 1024 * 1024 + 1;
    const expected1: usize = 16 * 1024 * 1024 + 16 * 1024;
    const pb_exact = try pool.acquireExact(req1, .idle);
    try std.testing.expect(pb_exact.exact);
    try std.testing.expectEqual(qs.pool.UNPOOLED_CLASS, pb_exact.class_idx);
    try std.testing.expect(!pb_exact.from_pool);
    try std.testing.expectEqual(@as(u64, 0), pb_exact.wide_gen);
    try std.testing.expectEqual(expected1, pb_exact.capacity);
    try std.testing.expectEqual(req1, pb_exact.requested);
    try std.testing.expectEqual(expected1, pool.kv_usage.kv_bytes.load(.monotonic));
    try std.testing.expectEqual(@as(usize, 1), pool.kv_usage.kv_buffers.load(.monotonic));
    try std.testing.expect(pb_exact.buf.isWired());
    try std.testing.expectEqual(@as(u64, expected1), facts.ledger.snapshot().reserved);

    // Normal acquire and acquireExactIdle (weights) keep exact == false.
    const norm_req: usize = 1024 * 1024 + 1;
    const pb_norm = try pool.acquireForGpu(norm_req);
    try std.testing.expect(!pb_norm.exact);
    try std.testing.expectEqual(@as(usize, 1536 * 1024), pb_norm.capacity);
    try std.testing.expectEqual(norm_req, pb_norm.requested);
    try std.testing.expectEqual(@as(usize, 1536 * 1024), pool.kv_usage.large_bytes.load(.monotonic));
    try std.testing.expectEqual(@as(usize, 1536 * 1024 - norm_req), pool.kv_usage.large_waste.load(.monotonic));
    const pb_weight = try pool.acquireExactIdle(64 * 1024);
    try std.testing.expect(!pb_weight.exact);
    try std.testing.expectEqual(qs.pool.UNPOOLED_CLASS, pb_weight.class_idx);

    // 2. Release of exact buffer frees immediately (never pooled in live_pooled_bytes) and releases ledger.
    const freed_before = FakeExact.freed_ptrs.load(.acquire);
    pool.release(pb_exact);
    try std.testing.expectEqual(freed_before + 1, FakeExact.freed_ptrs.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
    try std.testing.expectEqual(@as(usize, 0), pool.kv_usage.kv_bytes.load(.monotonic));
    try std.testing.expectEqual(@as(usize, 0), pool.kv_usage.kv_buffers.load(.monotonic));
    try std.testing.expectEqual(@as(u64, pb_norm.capacity + pb_weight.capacity), facts.ledger.snapshot().reserved);

    // Releasing normal slab pools it and decrements large_* counters; releasing weight frees it.
    pool.release(pb_norm);
    pool.release(pb_weight);
    try std.testing.expectEqual(@as(usize, 0), pool.kv_usage.large_bytes.load(.monotonic));
    try std.testing.expectEqual(@as(usize, 0), pool.kv_usage.large_waste.load(.monotonic));
    try std.testing.expectEqual(@as(usize, 1536 * 1024), pool.pooledBytes());

    // 3. Memory-limit backpressure fires on large exact miss when active + miss > memory_limit.
    active_bytes.store(500 * 1024 * 1024, .release);
    const flushes_before = FakeExact.flushes.load(.acquire);
    const pb_bp = try pool.acquireExact(20 * 1024 * 1024, .idle);
    try std.testing.expect(pb_bp.exact);
    try std.testing.expectEqual(@as(usize, 20 * 1024 * 1024), pb_bp.capacity);
    try std.testing.expect(FakeExact.flushes.load(.acquire) >= flushes_before + 1);
    // Pooled slab was evicted under memory pressure.
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
    pool.release(pb_bp);

    // 4. Wide reserve bypass: exact acquire must not draw from wide_idle.
    active_bytes.store(0, .release);
    const arm_res = pool.wideReserveSet(1024 * 1024, &.{2 * 1024 * 1024});
    try std.testing.expectEqual(@as(c_int, 0), arm_res.rc);
    const pb_no_wide = try pool.acquireExact(1024 * 1024 + 4096, .idle);
    try std.testing.expect(pb_no_wide.exact);
    try std.testing.expectEqual(@as(u64, 0), pb_no_wide.wide_gen);
    try std.testing.expectEqual(@as(usize, 1024 * 1024 + 16 * 1024), pb_no_wide.capacity);
    pool.release(pb_no_wide);
    _ = pool.wideReserveSet(0, &.{});

    // 5. Edge sizes (0, 16384, 16385, 32768), > 1 GiB request, alignUpChecked overflow, and failed alloc.
    memory_limit.store(2 * 1024 * 1024 * 1024, .release);
    const edge_cases = [_]struct { req: usize, want: usize }{
        .{ .req = 0, .want = 16 * 1024 },
        .{ .req = 16 * 1024, .want = 16 * 1024 },
        .{ .req = 16 * 1024 + 1, .want = 32 * 1024 },
        .{ .req = 32 * 1024, .want = 32 * 1024 },
        .{ .req = 1024 * 1024 * 1024 + 4096, .want = 1024 * 1024 * 1024 + 16 * 1024 },
    };
    for (edge_cases) |ec| {
        const pb = try pool.acquireExact(ec.req, .idle);
        try std.testing.expect(pb.exact);
        try std.testing.expectEqual(ec.want, pb.capacity);
        try std.testing.expectEqual(ec.want, pool.kv_usage.kv_bytes.load(.monotonic));
        try std.testing.expectEqual(@as(usize, 1), pool.kv_usage.kv_buffers.load(.monotonic));
        pool.release(pb);
        try std.testing.expectEqual(@as(usize, 0), pool.kv_usage.kv_bytes.load(.monotonic));
        try std.testing.expectEqual(@as(usize, 0), pool.kv_usage.kv_buffers.load(.monotonic));
    }
    // Repeated 16 KiB (0 -> 16384) and 32 KiB (16385 -> 32768) earned reuse; >1 GiB was never parked.
    try std.testing.expectEqual(@as(usize, 48 * 1024), pool.pooledBytes());
    pool.clearCache();
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());

    // Overflow in alignUpChecked returns OutOfMemory with zero ledger/kv_usage leak.
    try std.testing.expectError(qs.Error.OutOfMemory, pool.acquireExact(std.math.maxInt(usize), .idle));
    try std.testing.expectEqual(@as(usize, 0), pool.kv_usage.kv_bytes.load(.monotonic));
    try std.testing.expectEqual(@as(usize, 0), pool.kv_usage.kv_buffers.load(.monotonic));
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.snapshot().reserved);

    // Failed backend allocation returns OutOfMemory and leaves kv_usage & ledger at 0.
    FakeExact.fail_alloc.store(true, .release);
    defer FakeExact.fail_alloc.store(false, .release);
    try std.testing.expectError(qs.Error.OutOfMemory, pool.acquireExact(64 * 1024, .idle));
    try std.testing.expectEqual(@as(usize, 0), pool.kv_usage.kv_bytes.load(.monotonic));
    try std.testing.expectEqual(@as(usize, 0), pool.kv_usage.kv_buffers.load(.monotonic));
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.snapshot().reserved);
}

test "#1514 MemPool exact reuse: growing 36-layer cache keeps 0 bytes, repeated & 8x16K sizes reuse, stale/excess expire, pressure & holds safe" {
    const FakeReuse = struct {
        var dev_raw: u8 = 0;
        var queue_raw: u8 = 0;
        var next_ptr: std.atomic.Value(usize) = .init(0x7000_0000);
        var alloc_count: std.atomic.Value(usize) = .init(0);
        var free_count: std.atomic.Value(usize) = .init(0);

        fn reset() void {
            next_ptr.store(0x7000_0000, .release);
            alloc_count.store(0, .release);
            free_count.store(0, .release);
        }

        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            _ = alloc_count.fetchAdd(1, .acq_rel);
            const addr = next_ptr.fetchAdd(0x1000, .acq_rel);
            return .{ .raw = @ptrFromInt(addr), .host_ptr = null, .len = len, .domain = domain };
        }

        fn bufRelease(_: *anyopaque) void {
            _ = free_count.fetchAdd(1, .acq_rel);
        }

        fn resAdd(_: *anyopaque, _: *anyopaque) void {}
        fn resRemove(_: *anyopaque, _: *anyopaque) void {}
        fn resCommit(_: *anyopaque) void {}

        const vt: qs.backend.VTable = .{
            .kind = .metal,
            .deviceInitDefault = undefined,
            .deviceRelease = undefined,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = undefined,
            .streamRelease = undefined,
            .residencyAdd = resAdd,
            .residencyRemove = resRemove,
            .residencyCommit = resCommit,
            .bufferAlloc = bufAlloc,
            .bufferWrapHostNoCopy = undefined,
            .bufferRetain = undefined,
            .bufferRelease = bufRelease,
            .copyH2D = undefined,
            .copyD2H = undefined,
            .kernelCompile = undefined,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = undefined,
            .eventCreate = undefined,
            .eventRelease = undefined,
            .eventValue = undefined,
            .eventSignalCpu = undefined,
            .cmdBegin = undefined,
            .cmdWaitEvent = undefined,
            .cmdSignalEvent = undefined,
            .cmdBeginCompute = undefined,
            .cmdBeginComputeConcurrent = null,
            .encSetKernel = undefined,
            .encSetBuffer = undefined,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = undefined,
            .encSetSharedMem = undefined,
            .encBarrier = undefined,
            .encLaunchBlocks = undefined,
            .encLaunchThreads = undefined,
            .encEnd = undefined,
            .cmdAddCompletedHandler = undefined,
            .cmdCommitAsync = undefined,
            .cmdWait = undefined,
            .cmdCommitAndWait = undefined,
            .cmdRelease = undefined,
            .lastError = undefined,
        };
    };

    FakeReuse.reset();
    var prof: qs.quickdevice.DeviceProfile = .{};
    defer prof.deinit(std.testing.allocator);
    try prof.setField(std.testing.allocator, .page_size, 16 * 1024, .host);
    try prof.setField(std.testing.allocator, .total_memory_bytes, 64 * 1024 * 1024 * 1024, .host);
    try prof.setField(std.testing.allocator, .max_buffer_bytes, 8 * 1024 * 1024 * 1024, .host);
    try prof.setField(std.testing.allocator, .recommended_working_set_bytes, 32 * 1024 * 1024 * 1024, .host);
    try prof.setField(std.testing.allocator, .unified_memory, true, .host);
    const facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(facts);

    const dev: qs.Device = .{
        .vt = &FakeReuse.vt,
        .raw = @ptrCast(&FakeReuse.dev_raw),
        .info = .{ .backend = .metal, .has_unified_memory = true, .matrix_accel = .none },
        .env = try qs.config.snapshot(),
        .facts = facts,
    };
    const queue: qs.Stream = .{ .vt = &FakeReuse.vt, .raw = @ptrCast(&FakeReuse.queue_raw) };
    const hc = try qs.HoldContext.createForQueue(queue.raw, FakeReuse.resAdd, FakeReuse.resRemove, FakeReuse.resCommit, &facts.ledger);
    defer hc.destroy();

    var pool = try qs.MemPool.initWithHoldContext(std.testing.allocator, dev, queue, hc);
    defer pool.deinit();

    const NUM_LAYERS: usize = 36;
    const BUFS_PER_STEP: usize = NUM_LAYERS * 2; // K + V per layer

    // 1. 36-layer monotonically growing single-conversation cache:
    //    keeps 0 parked bytes at every point (mid-step, end-of-step, teardown), and peak
    //    reserved memory equals today's unpooled peak (72 * S_final + 2 * S_prev).
    const step_sizes = [_]usize{
        4 * 1024 * 1024 + 16 * 1024,
        8 * 1024 * 1024 + 16 * 1024,
        16 * 1024 * 1024 + 16 * 1024,
        32 * 1024 * 1024 + 16 * 1024,
    };
    var live_kv: [BUFS_PER_STEP]?qs.pool.PooledBuf = @splat(null);
    var peak_reserved: u64 = 0;
    for (step_sizes) |sz| {
        for (0..NUM_LAYERS) |layer| {
            const k_new = try pool.acquireExact(sz, .idle);
            const v_new = try pool.acquireExact(sz, .idle);
            try std.testing.expect(!k_new.from_pool);
            try std.testing.expect(!v_new.from_pool);
            peak_reserved = @max(peak_reserved, facts.ledger.snapshot().reserved);
            try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
            if (live_kv[layer * 2]) |old_k| pool.release(old_k);
            if (live_kv[layer * 2 + 1]) |old_v| pool.release(old_v);
            live_kv[layer * 2] = k_new;
            live_kv[layer * 2 + 1] = v_new;
            try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
        }
    }
    const expected_grow_peak: u64 =
        @as(u64, BUFS_PER_STEP) * step_sizes[step_sizes.len - 1] +
        2 * @as(u64, step_sizes[step_sizes.len - 2]);
    try std.testing.expectEqual(expected_grow_peak, peak_reserved);
    for (&live_kv) |*slot| {
        pool.release(slot.*.?);
        slot.* = null;
        try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
    }
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.snapshot().reserved);

    // 2. Repeated same-size 36-layer sequential requests:
    //    Req 1 frees immediately (0 parked); Req 2 earns reuse and parks all 72 on release
    //    (with zero dip as exact_live drops 72 -> 1 -> 0); Req 3 gets 72/72 hits.
    const kv_16k: usize = 30 * 1024 * 1024 + 16 * 1024;
    for (0..BUFS_PER_STEP) |i| live_kv[i] = try pool.acquireExact(kv_16k, .idle);
    for (&live_kv) |*slot| {
        pool.release(slot.*.?);
        slot.* = null;
    }
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
    for (0..BUFS_PER_STEP) |i| live_kv[i] = try pool.acquireExact(kv_16k, .idle);
    for (&live_kv) |*slot| {
        pool.release(slot.*.?);
        slot.* = null;
    }
    try std.testing.expectEqual(BUFS_PER_STEP * kv_16k, pool.pooledBytes());
    const allocs_before_r3 = FakeReuse.alloc_count.load(.acquire);
    for (0..BUFS_PER_STEP) |i| {
        const pb = try pool.acquireExact(kv_16k, .idle);
        try std.testing.expect(pb.from_pool);
        try std.testing.expect(pb.exact);
        try std.testing.expectEqual(kv_16k, pb.capacity);
        live_kv[i] = pb;
    }
    try std.testing.expectEqual(allocs_before_r3, FakeReuse.alloc_count.load(.acquire));
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
    for (&live_kv) |*slot| {
        pool.release(slot.*.?);
        slot.* = null;
    }
    try std.testing.expectEqual(BUFS_PER_STEP * kv_16k, pool.pooledBytes());
    pool.clearCache();
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());

    // 3. Continuous-batching 8 x 16K simulation (exact_live never drops to 0):
    //    Each request allocates 72 x S1 (29.5 MiB) -> 72 x S2 (32 MiB, freeing S1) ->
    //    72 x B_k (k * S2, freeing B_{k-1} and S2).
    //    Req 3..8 must hit 72/72 on BOTH S1 and S2; growing B_2..B_7 must park 0 bytes.
    const s1: usize = 29 * 1024 * 1024 + 512 * 1024; // 29.5 MiB
    const s2: usize = 32 * 1024 * 1024; // 32 MiB
    var batch_kv: [BUFS_PER_STEP]?qs.pool.PooledBuf = @splat(null);
    var req_kv: [BUFS_PER_STEP]?qs.pool.PooledBuf = @splat(null);
    for (1..9) |req_idx| {
        // Stage A: prefill S1
        const allocs_s1_before = FakeReuse.alloc_count.load(.acquire);
        for (0..BUFS_PER_STEP) |i| {
            const pb = try pool.acquireExact(s1, .idle);
            if (req_idx >= 3) try std.testing.expect(pb.from_pool);
            req_kv[i] = pb;
        }
        if (req_idx >= 3) {
            try std.testing.expectEqual(allocs_s1_before, FakeReuse.alloc_count.load(.acquire));
            // Exact parked check: all 72 S1 were popped; only 72 S2 remain (0 bytes of B_{k-1}).
            try std.testing.expectEqual(BUFS_PER_STEP * s2, pool.pooledBytes());
        } else {
            try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
        }

        // Stage B: extend S1 -> S2 (frees S1)
        const allocs_s2_before = FakeReuse.alloc_count.load(.acquire);
        for (0..BUFS_PER_STEP) |i| {
            const pb = try pool.acquireExact(s2, .idle);
            if (req_idx >= 3) try std.testing.expect(pb.from_pool);
            pool.release(req_kv[i].?);
            req_kv[i] = pb;
        }
        if (req_idx >= 3) {
            try std.testing.expectEqual(allocs_s2_before, FakeReuse.alloc_count.load(.acquire));
        }
        // Req 1 frees S1 for the first time (0 parked); Req 2..8 park exactly 72 S1 (0 bytes of S2 or B_{k-1}).
        try std.testing.expectEqual(if (req_idx == 1) @as(usize, 0) else BUFS_PER_STEP * s1, pool.pooledBytes());

        // Stage C: merge into growing batch B_k (frees B_{k-1} and S2)
        const bk_size: usize = (req_idx + 1) * s2;
        for (0..BUFS_PER_STEP) |i| {
            const pb = try pool.acquireExact(bk_size, .idle);
            try std.testing.expect(!pb.from_pool);
            if (batch_kv[i]) |old_b| pool.release(old_b);
            pool.release(req_kv[i].?);
            req_kv[i] = null;
            batch_kv[i] = pb;
        }
        // Exact byte proof: growing B_{k-1} buffers park 0 bytes (Req 1: 0; Req 2..8: exactly 72*(s1+s2)).
        try std.testing.expectEqual(if (req_idx == 1) @as(usize, 0) else BUFS_PER_STEP * (s1 + s2), pool.pooledBytes());
    }
    for (&batch_kv) |*slot| {
        pool.release(slot.*.?);
        slot.* = null;
    }
    pool.clearCache();
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());

    // 4. Hybrid 36-layer 2-size model (27 layers S_a + 9 layers S_b = 72 bufs/req):
    //    Req 1 -> Req 2 -> Req 3 gets 72/72 hits across both sizes.
    const sa: usize = 320 * 1024;
    const sb: usize = 192 * 1024;
    for (0..3) |req| {
        const allocs_start = FakeReuse.alloc_count.load(.acquire);
        for (0..NUM_LAYERS) |layer| {
            const sz = if (layer % 4 == 3) sb else sa;
            const pk = try pool.acquireExact(sz, .idle);
            const pv = try pool.acquireExact(sz, .idle);
            if (req == 2) {
                try std.testing.expect(pk.from_pool);
                try std.testing.expect(pv.from_pool);
            }
            live_kv[layer * 2] = pk;
            live_kv[layer * 2 + 1] = pv;
        }
        if (req == 2) {
            try std.testing.expectEqual(allocs_start, FakeReuse.alloc_count.load(.acquire));
        }
        for (&live_kv) |*slot| {
            pool.release(slot.*.?);
            slot.* = null;
        }
    }
    // 5. Stale-size expiry: switching to another size for > W exact allocs sweeps all parked
    //    S_a/S_b buffers automatically.
    const kv_other: usize = 112 * 1024;
    for (0..(BUFS_PER_STEP * 2 + 2)) |_| {
        const pb = try pool.acquireExact(kv_other, .idle);
        pool.release(pb);
    }
    try std.testing.expect(pool.pooledBytes() <= kv_other);
    pool.clearCache();
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());

    // 6. Pressure eviction prefers parked exact buffers BEFORE regular size-class slabs,
    //    and setCacheLimit(0) drains and disables exact parking.
    const reg = try pool.acquireForGpu(64 * 1024);
    pool.release(reg);
    try std.testing.expectEqual(@as(usize, 64 * 1024), pool.pooledBytes());
    const ex_sz: usize = 80 * 1024;
    const e1 = try pool.acquireExact(ex_sz, .idle);
    pool.release(e1);
    const e2 = try pool.acquireExact(ex_sz, .idle);
    pool.release(e2);
    try std.testing.expectEqual(@as(usize, 64 * 1024 + ex_sz), pool.pooledBytes());
    const prev_lim = pool.setCacheLimit(64 * 1024);
    try std.testing.expectEqual(@as(usize, 64 * 1024), pool.pooledBytes());
    const reg2 = try pool.acquireForGpu(64 * 1024);
    try std.testing.expect(reg2.from_pool);
    pool.release(reg2);

    _ = pool.setCacheLimit(0);
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
    const e_nolim1 = try pool.acquireExact(ex_sz, .idle);
    pool.release(e_nolim1);
    const e_nolim2 = try pool.acquireExact(ex_sz, .idle);
    pool.release(e_nolim2);
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
    _ = pool.setCacheLimit(prev_lim);

    // 6b. B1 regression (#1514): an exact miss of a never-freed size must NOT evict regular
    //     size-class slabs when the pool is full at `setCacheLimit(X)` (release evicts only if
    //     a buffer actually parks; a growing cache miss must leave size-class buckets untouched).
    const prev_lim_b1 = pool.setCacheLimit(256 * 1024);
    var b1_regs: [4]qs.pool.PooledBuf = undefined;
    for (0..4) |i| b1_regs[i] = try pool.acquireForGpu(64 * 1024);
    for (b1_regs) |r| pool.release(r);
    try std.testing.expectEqual(@as(usize, 256 * 1024), pool.pooledBytes());
    const b1_exact = try pool.acquireExact(128 * 1024, .idle);
    try std.testing.expectEqual(@as(usize, 256 * 1024), pool.pooledBytes());
    pool.release(b1_exact);
    try std.testing.expectEqual(@as(usize, 256 * 1024), pool.pooledBytes());
    _ = pool.setCacheLimit(prev_lim_b1);
    pool.clearCache();
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());

    // 7. Residency hold safety: an exact buffer parked while foreign-GPU-held (`acquireOpen` +
    //    `promoteOpenToGpu` => `gpu_holds == 1, foreign_holds == 1`) must NOT be popped by
    //    `.idle` OR `.timeline`, and defers backend free past clearCache() until releaseGpu().
    const hold_sz: usize = 96 * 1024;
    const h1 = try pool.acquireExact(hold_sz, .idle);
    pool.release(h1);
    const h2 = try pool.acquireExact(hold_sz, .idle);
    const h2_hold = h2.buf.ownerHold().?;
    h2_hold.acquireOpen();
    h2_hold.promoteOpenToGpu();
    const frees_before_hold_clear = FakeReuse.free_count.load(.acquire);
    pool.release(h2);
    try std.testing.expectEqual(hold_sz, pool.pooledBytes());
    // `.idle` must not reuse the GPU-busy parked buffer.
    const h3_idle = try pool.acquireExact(hold_sz, .idle);
    try std.testing.expect(!h3_idle.from_pool);
    pool.release(h3_idle);
    try std.testing.expectEqual(2 * hold_sz, pool.pooledBytes());
    // `.timeline` pops the idle `h3_idle` buffer, then refuses foreign-held `h2`.
    const h4_tl = try pool.acquireExact(hold_sz, .timeline);
    try std.testing.expect(h4_tl.from_pool);
    const h5_tl = try pool.acquireExact(hold_sz, .timeline);
    try std.testing.expect(!h5_tl.from_pool);
    pool.release(h4_tl);
    pool.release(h5_tl);
    // clearCache drops MemPool's ref on the busy buffer without freeing it until releaseGpu.
    pool.clearCache();
    try std.testing.expectEqual(@as(usize, 0), pool.pooledBytes());
    try std.testing.expectEqual(frees_before_hold_clear + 2, FakeReuse.free_count.load(.acquire)); // h3_idle + h5_tl freed; h2 still GPU-held
    _ = h2_hold.releaseGpu();
    try std.testing.expectEqual(frees_before_hold_clear + 3, FakeReuse.free_count.load(.acquire));

    // 8. Heap-core teardown path (`deinitReportingWideFreed`) drains exact_idle cleanly.
    const heap_pool = try qs.MemPool.createHeapForTest(std.testing.allocator, dev, queue, hc);
    const hp1 = try heap_pool.acquireExact(hold_sz, .idle);
    heap_pool.release(hp1);
    const hp2 = try heap_pool.acquireExact(hold_sz, .idle);
    heap_pool.release(hp2);
    try std.testing.expectEqual(hold_sz, heap_pool.pooledBytes());
    _ = heap_pool.deinitReportingWideFreed();
    try std.testing.expect(heap_pool.isPoisonedForTest());
    try std.testing.expectEqual(@as(u64, 0), facts.ledger.snapshot().reserved);
}

test "#484 ReplayGraph: bakeReplayBatch promotes divisible dispatchThreads and passes inline-scalar patches to encReplayBatch" {
    const hal = qs.backend;
    const Spy = struct {
        var batch_calls: usize = 0;
        var last_n_cmds: u32 = 0;
        var last_n_binds: u32 = 0;
        var last_n_patches: u32 = 0;
        var last_cmds: [4]hal.ReplayCmd = undefined;
        var last_binds: [8]hal.ReplayBind = undefined;
        var last_patches: [4]hal.ReplayPatchTensor = undefined;
        var fallback_dispatches: usize = 0;

        fn encReplayBatch(
            _: *anyopaque,
            cmds: [*]const hal.ReplayCmd,
            n_cmds: u32,
            binds: [*]const hal.ReplayBind,
            n_binds: u32,
            _: ?[*]const u8,
            _: usize,
            patches: ?[*]const hal.ReplayPatchTensor,
            n_patches: u32,
            _: u8,
        ) qs.Error!void {
            batch_calls += 1;
            last_n_cmds = n_cmds;
            last_n_binds = n_binds;
            last_n_patches = n_patches;
            for (0..@min(n_cmds, 4)) |i| last_cmds[i] = cmds[i];
            for (0..@min(n_binds, 8)) |i| last_binds[i] = binds[i];
            if (patches) |ps| {
                for (0..@min(n_patches, 4)) |i| last_patches[i] = ps[i];
            }
        }

        var fake_cb_obj: u8 = 0;
        var fake_enc_obj: u8 = 0;
        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            return @ptrCast(&fake_cb_obj);
        }
        fn cmdBeginCompute(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrCast(&fake_enc_obj);
        }
        fn encEnd(_: *anyopaque) void {}
        fn cmdRelease(_: *anyopaque) void {}
        fn encLaunchBlocks(_: *anyopaque, _: [3]u32, _: [3]u32) void {
            fallback_dispatches += 1;
        }
        fn encLaunchThreads(_: *anyopaque, _: [3]u32, _: [3]u32) void {
            fallback_dispatches += 1;
        }
    };
    Spy.batch_calls = 0;
    Spy.fallback_dispatches = 0;

    var vt = qs.backend.stubVTable(.metal);
    vt.cmdBegin = Spy.cmdBegin;
    vt.cmdBeginCompute = Spy.cmdBeginCompute;
    vt.encEnd = Spy.encEnd;
    vt.cmdRelease = Spy.cmdRelease;
    vt.encReplayBatch = Spy.encReplayBatch;
    vt.encLaunchBlocks = Spy.encLaunchBlocks;
    vt.encLaunchThreads = Spy.encLaunchThreads;

    var fake_pso_obj: u8 = 0;
    var fake_buf_obj: u8 = 0;
    var fake_stream_obj: u8 = 0;
    const pso: qs.Pipeline = .{
        .vt = &vt,
        .raw = @ptrCast(&fake_pso_obj),
        .max_tg_threads = 1024,
        .simd_width = 32,
        .static_tg_memory_bytes = 0,
        .math_mode = .fast,
    };

    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();

    // Record 3 commands:
    // cmd 0: divisible dispatchThreads (1024, 8, 1) with tg (256, 4, 1) -> promoted to threadgroups (4, 2, 1), tg (256, 4, 1)
    // cmd 1: non-divisible dispatchThreads (1000, 1, 1) with tg (256, 1, 1) -> stays dispatchThreads (1000, 1, 1), tg (256, 1, 1)
    // cmd 2: small dispatchThreads (16, 1, 1) with tg (256, 1, 1) -> clamped tg (16, 1, 1), divisible -> promoted to threadgroups (1, 1, 1), tg (16, 1, 1)
    const cap_scalar_bytes = std.mem.toBytes(@as(f32, 2.5));
    const cap_inline = try (try qs.Tensor.initInline(&cap_scalar_bytes, &.{1}, .float32)).withPatch(1);
    const cap_buf = try (try qs.Tensor.initContiguous(@ptrCast(&fake_buf_obj), 0, null, &.{16}, .float32)).withPatch(0);

    {
        var b0 = graph.beginCmd();
        try b0.bindTensor(0, cap_buf);
        try b0.bindTensorReadOnly(1, cap_inline);
        try b0.finish(pso, .{ 1024, 8, 1 }, .{ 256, 4, 1 }, false, false);
    }
    {
        var b1 = graph.beginCmd();
        try b1.bindTensor(0, cap_buf);
        try b1.finish(pso, .{ 1000, 1, 1 }, .{ 256, 1, 1 }, false, true);
    }
    {
        var b2 = graph.beginCmd();
        try b2.bindTensor(0, cap_buf);
        try b2.finish(pso, .{ 16, 1, 1 }, .{ 256, 1, 1 }, false, false);
    }

    try graph.bakeReplayBatch();
    try std.testing.expect(graph.baked_valid);
    try std.testing.expectEqual(@as(usize, 3), graph.baked_cmds.items.len);

    // cmd 0 promoted to dispatchThreadgroups
    try std.testing.expectEqual(@as(u8, 1), graph.baked_cmds.items[0].use_threadgroups);
    try std.testing.expectEqual([3]u32{ 4, 2, 1 }, graph.baked_cmds.items[0].grid);
    try std.testing.expectEqual([3]u32{ 256, 4, 1 }, graph.baked_cmds.items[0].tg);
    // cmd 1 kept as dispatchThreads (1000 % 256 != 0)
    try std.testing.expectEqual(@as(u8, 0), graph.baked_cmds.items[1].use_threadgroups);
    try std.testing.expectEqual([3]u32{ 1000, 1, 1 }, graph.baked_cmds.items[1].grid);
    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, graph.baked_cmds.items[1].tg);
    // cmd 2 clamped tg to (16,1,1) and promoted to dispatchThreadgroups (1,1,1)
    try std.testing.expectEqual(@as(u8, 1), graph.baked_cmds.items[2].use_threadgroups);
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, graph.baked_cmds.items[2].grid);
    try std.testing.expectEqual([3]u32{ 16, 1, 1 }, graph.baked_cmds.items[2].tg);
    // Inline patch binding carries recorded span_len (4 bytes) in bytes_pool_off
    try std.testing.expectEqual(@as(u32, 4), graph.baked_binds.items[1].bytes_pool_off);

    // Replay with mixed buffer patch + inline scalar patch MUST hit encReplayBatch (0 fallback dispatches).
    const live_scalar = std.mem.toBytes(@as(f32, 7.25));
    const live_buf = try qs.Tensor.initContiguous(@ptrCast(&fake_buf_obj), 64, null, &.{16}, .float32);
    const live_inline = try qs.Tensor.initInline(&live_scalar, &.{1}, .float32);

    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrCast(&fake_stream_obj) };
    var cb = try qs.CommandBuffer.begin(stream, false);
    defer cb.release();
    var live_enc = try cb.beginCompute();
    try graph.replayWithMode(&live_enc, &.{ live_buf, live_inline }, .scheduled);
    live_enc.end();

    if (comptime !qs.custom_kernel.VERIFY_READONLY_INPUTS) {
        try std.testing.expectEqual(@as(usize, 1), Spy.batch_calls);
        try std.testing.expectEqual(@as(usize, 0), Spy.fallback_dispatches);
        try std.testing.expectEqual(@as(u32, 2), Spy.last_n_patches);
        try std.testing.expectEqual(@as(?*anyopaque, @ptrCast(&fake_buf_obj)), Spy.last_patches[0].mtl_buf);
        try std.testing.expectEqual(@as(usize, 64), Spy.last_patches[0].byte_offset);
        try std.testing.expect(Spy.last_patches[0].inline_ptr == null);
        try std.testing.expect(Spy.last_patches[1].mtl_buf == null);
        try std.testing.expectEqual(@as(?[*]const u8, &live_scalar), Spy.last_patches[1].inline_ptr);
        try std.testing.expectEqual(@as(usize, 4), Spy.last_patches[1].inline_len);
    }
}
