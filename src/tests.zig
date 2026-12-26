//! Headless CPU unit tests for Quicksilver (zero Metal / GPU calls — safe in headless CI).

const std = @import("std");
const qs = @import("quicksilver");
const quickllm = @import("quickllm");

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
    try b.finish(qs.op_contract.mintTestTicket(), dummy_pso, .{ 16, 1, 1 }, .{ 64, 1, 1 }, true, false);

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

    // `ext.llm` bundles resolve generated KGDAG Metal units in their declared math modes,
    // and fall back to `.precise` on non-Metal backends (with CUDA `fused_gate_up` keeping its `.cu` entry).
    const core_metal = try qs.ext.llm.groupLlmCoreBundle(.metal, "qs_fus__llm_combine_bf16");
    try std.testing.expectEqual(qs.types.MathMode.precise, core_metal.math_mode);
    try core_metal.preflight(.metal);
    const trans_metal = try qs.ext.llm.groupLlmTranscendentalBundle(.metal, "qs_fus__llm_fused_gate_up_bf16");
    try std.testing.expectEqual(qs.types.MathMode.mlx_safe, trans_metal.math_mode);
    try trans_metal.preflight(.metal);
    const trans_cuda = try qs.ext.llm.groupLlmTranscendentalBundle(.cuda, "qs_llm_fused_gate_up_bf16");
    try std.testing.expectEqual(qs.types.MathMode.precise, trans_cuda.math_mode);
    try trans_cuda.preflight(.cuda);
    try std.testing.expectError(qs.Error.FunctionNotFound, qs.ext.llm.groupLlmCoreBundle(.metal, "qs_nonexistent_llm_core"));
    try std.testing.expectError(qs.Error.FunctionNotFound, qs.ext.llm.groupLlmTranscendentalBundle(.metal, "qs_nonexistent_llm_trans"));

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
        const rms = try memo.loadedRmsFormula();
        try std.testing.expectEqual(@as(usize, 2), rms.len);
        try std.testing.expectEqual(@as(u32, 128), rms.rules[0].limit);
        try std.testing.expectEqual(@as(u32, 64), rms.rules[0].threads);
        try std.testing.expectEqual(@as(u32, std.math.maxInt(u32)), rms.rules[1].limit);
        try std.testing.expectEqual(@as(u32, 256), rms.rules[1].threads);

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

        fn record(ctx: *anyopaque, ev: qs.ext.DoubleBufferedScheduler(quickllm.llm.Step).TraceEvent) void {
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
        var sched = try qs.ext.DoubleBufferedScheduler(quickllm.llm.Step).initWithContext(&ctx, 16384);
        defer sched.deinit();
        const sink: qs.ext.DoubleBufferedScheduler(quickllm.llm.Step).TraceSink = .{ .ctx = @ptrCast(&rec), .recordFn = Recorder.record };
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
        var step_stale = try quickllm.llm.Step.begin(&ctx, t1.arena);
        defer step_stale.deinit();
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.submitAsync(t0, &step_stale));
        try std.testing.expectEqual(@as(?qs.encoder.Phase, .encoding), step_stale.phase());
        try step_stale.finish();

        // Commit slot 1 -> committed_timeline advances to 1.
        var step1 = try quickllm.llm.Step.begin(&ctx, t1.arena);
        defer step1.deinit();
        try sched.submitAsync(t1, &step1);
        try std.testing.expectEqual(@as(?qs.encoder.Phase, null), step1.phase());
        // R2-5 test 2a: defer deinit() on moved-from Step is a no-op; scheduler's in-flight Step stays committed.
        step1.deinit();
        try std.testing.expectEqual(qs.encoder.Phase.committed, sched.inflight[1].?.phase().?);
        try std.testing.expectEqual(@as(u64, 1), sched.committed_timeline);

        // Double commit of t1 MUST be rejected.
        var step_dup = try quickllm.llm.Step.begin(&ctx, t1.arena);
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
        var step_forged = try quickllm.llm.Step.begin(&ctx, t2.arena);
        defer step_forged.deinit();
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.submitAsync(forged, &step_forged));
        try step_forged.finish();

        // Commit slot 0 -> committed_timeline advances to 2.
        var step2 = try quickllm.llm.Step.beginWithWait(&ctx, t2.arena, t2.event, t2.wait_value);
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
        var sched = try qs.ext.DoubleBufferedScheduler(quickllm.llm.Step).initWithContext(&ctx, 16384);
        defer sched.deinit();
        const sink: qs.ext.DoubleBufferedScheduler(quickllm.llm.Step).TraceSink = .{ .ctx = @ptrCast(&rec), .recordFn = Recorder.record };
        sched.trace_sink = &sink;
        defer sched.trace_sink = null;

        const old_ev_raw = sched.event.raw;
        const t0 = try sched.beginRound();
        var step0 = try quickllm.llm.Step.begin(&ctx, t0.arena);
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
        var step1 = try quickllm.llm.Step.begin(&ctx, t1.arena);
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
        var sched = try qs.ext.DoubleBufferedScheduler(quickllm.llm.Step).initWithContext(&ctx, 16384);
        defer sched.deinit();
        sched.committed_timeline = std.math.maxInt(u64);
        try std.testing.expectError(qs.Error.UnsupportedOperation, sched.beginRound());
    }

    // 4. K20 (#409): submitAsync MUST refuse a Step bound to or holding the other slot's scratch arena
    //    or a forged ticket.arena pointer without mutating scheduler state; the ticket's own arena succeeds.
    {
        var sched = try qs.ext.DoubleBufferedScheduler(quickllm.llm.Step).initWithContext(&ctx, 16384);
        defer sched.deinit();

        const t0 = try sched.beginRound();
        try std.testing.expectEqual(@as(u1, 0), t0.slot);
        try std.testing.expectEqual(&sched.arenas[0], t0.arena);

        // Step bound to the OTHER slot's scratch arena (`arenas[1]`) MUST be refused at submitAsync.
        var step_wrong = try quickllm.llm.Step.begin(&ctx, &sched.arenas[1]);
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
        var step_cross = try quickllm.llm.Step.begin(&ctx, t0.arena);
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

        var step_ok = try quickllm.llm.Step.begin(&ctx, t0.arena);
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
            if (@hasField(quickllm.llm.Step, "phase")) {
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

        var step = try quickllm.llm.Step.begin(&ctx, &scratch);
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
    try std.testing.expect(!@hasField(quickllm.llm.Step, "phase"));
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
        try cmd_b.finish(qs.op_contract.mintTestTicket(), pso, .{ 1, 1, 1 }, .{ 1, 1, 1 }, false, false);

        const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrCast(&fake_stream_val) };
        var cb = try qs.CommandBuffer.begin(stream, false);
        defer cb.release();
        var live_enc = try cb.beginCompute();
        defer live_enc.end();
        try std.testing.expectError(qs.Error.BufferSlotOverflow, graph.replayWithMode(&live_enc, &.{}, .scheduled));
        try std.testing.expectEqual(@as(usize, 1), OverflowHooks.set_bufs_calls);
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

test "llm preflight: capability_only built-ins never resolve as dispatchable kernels, fail-closed zero caps, and lastRegistryError preservation" {
    const alloc = std.testing.allocator;
    const llm = quickllm.llm;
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

    // Runtime kernel-group bundle bytes match the table byte-for-byte (KGDAG llm core/transcendental, argmax_partials, fusion standalone).
    const llm_core_b = try qs.ext.llm.groupLlmCoreBundle(.metal, "qs_fus__llm_greedy_argmax_bf16");
    try std.testing.expectEqualStrings(mu.getFusion("qs_fus__llm_greedy_argmax_bf16").source, llm_core_b.msl_source.?);
    const llm_ap_b = qs.ext.llm.groupLlmArgmaxPartialsBundle(.metal, "qs_llm_argmax_partials_f32");
    try std.testing.expectEqualStrings(mu.get(.kg_llm_argmax_partials).source, llm_ap_b.msl_source.?);
    const llm_tr_b = try qs.ext.llm.groupLlmTranscendentalBundle(.metal, "qs_fus__llm_fused_gate_up_bf16");
    try std.testing.expectEqualStrings(mu.getFusion("qs_fus__llm_fused_gate_up_bf16").source, llm_tr_b.msl_source.?);
    const kg_fusion_standalone = @import("quickgroup_fusion_standalone_msl");
    try std.testing.expectEqualStrings(mu.get(.kg_fusion_moe_group_dedup).source, kg_fusion_standalone.MOE_GROUP_DEDUP_MSL);
    try std.testing.expectEqualStrings(mu.get(.kg_fusion_head_pick).source, kg_fusion_standalone.HEAD_PICK_MSL);
    try std.testing.expectEqualStrings(mu.get(.kg_fusion_rdna_decode_ops).source, kg_fusion_standalone.RDNA_DECODE_OPS_MSL);
    try std.testing.expectEqualStrings(mu.get(.kg_fusion_rdna_qwen4_aux).source, kg_fusion_standalone.RDNA_QWEN4_AUX_MSL);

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
    try std.testing.expect(mu.expectsPrecompiled(mu.getFusion("qs_fus__nax_bf16_gemm_nt_nax").source, .mlx_safe));
    try std.testing.expect(!mu.expectsPrecompiled(mu.getFusion("qs_fus__nax_bf16_gemm_nt_nax").source, .fast));

    // Single-owner math_mode.MathMode is shared directly by metal_units and runtime (no bridge needed).
    comptime std.debug.assert(mu.MathMode == qs.MathMode);
    for (std.enums.values(mu.UnitId)) |id| {
        try std.testing.expectEqual(mu.get(id).modes[0], mu.primaryMode(id));
    }
    try std.testing.expect(mu.elemUnitFor("qs_nonexistent_elem_kernel") == null);
    try std.testing.expect(mu.expectsPrecompiled(mu.getFusion("qs_fus__llm_fused_gate_up_bf16").source, .mlx_safe));

    // PR 0b (#922): every migrated Metal unit inlines qs_kernel.h with no unexpanded include marker,
    // and elemUnitFor resolves every quickgroup-elem entry to its single-owner Unit.
    for ([_]mu.UnitId{
        .kg_elem_index_sort_quant,
        .kg_ops_copy,
        .kg_ops_layout,
        .kg_ops_matmul_mlx,
        .kg_ops_sdpa,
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
    // unit's declared primary mode. packages/quickmlx/test/tests.zig checks the mlx getter.
    try std.testing.expectEqual(
        mu.primaryMode(.kg_ops_sdpa),
        qs.ops.groupOpsSdpaBundleForTest("qs_sdpa_prefill_bf16_d64").math_mode,
    );
    try std.testing.expectEqual(
        qs.MathMode.mlx_safe,
        qs.ops.groupOpsSdpaBundleForTest("qs_sdpa_prefill_bf16_d64").math_mode,
    );
    try std.testing.expect(!mu.expectsPrecompiled(mu.getFusion("qs_fus__llm_fused_gate_up_bf16").source, .precise));
    // #520 MM-2b: Sites 1, 2, 4, 5, 6 dropped `.fast` AOT variants (compile primaryMode + `.mlx_stock` only).
    {
        const fu = mu.getFusion("qs_fus__ops_bf16_gemm_nt");
        try std.testing.expect(mu.expectsPrecompiled(fu.source, .precise));
        try std.testing.expect(!mu.expectsPrecompiled(fu.source, .fast));
        try std.testing.expect(mu.expectsPrecompiled(fu.source, .mlx_stock));
    }
    {
        const fu = mu.getFusion("qs_fus__nax_bf16_gemm_nt_nax");
        try std.testing.expect(mu.expectsPrecompiled(fu.source, .mlx_safe));
        try std.testing.expect(!mu.expectsPrecompiled(fu.source, .fast));
        try std.testing.expect(mu.expectsPrecompiled(fu.source, .mlx_stock));
    }
    inline for (.{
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
    // Site 7 (`qs_mlx_nax_sdpa`) retains `.fast` AOT variant per #520 D5 exception.
    inline for (.{.qs_mlx_nax_sdpa}) |uid| {
        try std.testing.expect(mu.expectsPrecompiled(mu.get(uid).source, .fast));
        try std.testing.expect(mu.expectsPrecompiled(mu.get(uid).source, .mlx_stock));
    }
    try std.testing.expect(!mu.expectsPrecompiled(mu.getFusion("qs_fus__llm_greedy_argmax_bf16").source, .mlx_stock));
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
        // missCount() by exactly 1; hit=true, uncataloged source, or undeclared mode must not fire.
        const before_misses = qs.precompiled_catalog.missCount();
        try std.testing.expect(!qs.precompiled_catalog.checkPrecompiledHitOrMissForTest(true, mu.get(.kg_ops_copy).source, .precise, true, "qs_hit", false));
        try std.testing.expect(!qs.precompiled_catalog.checkPrecompiledHitOrMissForTest(true, "kernel void inline_only() {}", .precise, false, "qs_inline", false));
        try std.testing.expect(!qs.precompiled_catalog.checkPrecompiledHitOrMissForTest(true, mu.get(.kg_ops_copy).source, .fast, false, "qs_undeclared_mode", false));
        try std.testing.expectEqual(before_misses, qs.precompiled_catalog.missCount());
        try std.testing.expect(qs.precompiled_catalog.checkPrecompiledHitOrMissForTest(true, mu.get(.kg_ops_copy).source, .precise, false, "qs_miss_positive", false));
        try std.testing.expectEqual(before_misses + 1, qs.precompiled_catalog.missCount());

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

test "metal_units D1a (#1644): no metal3_2 catalog unit contains a __METAL_VERSION__ guard above 320, and planted guards fail red" {
    const mu = qs.metal_units;
    var checked: usize = 0;
    for (mu.units) |u| {
        if (u.metal_std != .metal3_2) continue;
        checked += 1;
        if (mu.hasMetalVersionGuardAbove320(u.source)) {
            std.debug.print("D1a failure: metal3_2 unit '{s}' has __METAL_VERSION__ guard > 320\n", .{u.name});
            return error.TestUnexpectedResult;
        }
    }
    try std.testing.expect(checked > 0);

    // Safe guards (identical for 320 and 400+) pass.
    try std.testing.expect(!mu.hasMetalVersionGuardAbove320("#if defined(__METAL_VERSION__)\n#endif\n"));
    try std.testing.expect(!mu.hasMetalVersionGuardAbove320("#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 320)\n#endif\n"));
    try std.testing.expect(!mu.hasMetalVersionGuardAbove320("#if __METAL_VERSION__ >= 310\n#endif\n"));
    try std.testing.expect(!mu.hasMetalVersionGuardAbove320("#if 320 <= __METAL_VERSION__\n#endif\n"));
    try std.testing.expect(!mu.hasMetalVersionGuardAbove320("// #if __METAL_VERSION__ >= 400\n"));

    // Red-first negative tests: guards that branch differently between 3.2 (320) and 4.x (400+) fail.
    try std.testing.expect(mu.hasMetalVersionGuardAbove320("#if __METAL_VERSION__ >= 400\n#endif\n"));
    try std.testing.expect(mu.hasMetalVersionGuardAbove320("#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)\n#endif\n"));
    try std.testing.expect(mu.hasMetalVersionGuardAbove320("#elif __METAL_VERSION__ > 320\n"));
    try std.testing.expect(mu.hasMetalVersionGuardAbove320("#if __METAL_VERSION__ == 320\n"));
    try std.testing.expect(mu.hasMetalVersionGuardAbove320("#if __METAL_VERSION__ < 400\n"));
    try std.testing.expect(mu.hasMetalVersionGuardAbove320("#if 400 <= __METAL_VERSION__\n"));
    try std.testing.expect(mu.hasMetalVersionGuardAbove320("#if defined(__METAL_VERSION__) && \\\n    (__METAL_VERSION__ >= 400)\n"));
}

test "precompiled_catalog (#1644): compileUnit routes through PipelineCache and expectedRegisteredCountForApiVersion is monotonic" {
    const pc = qs.precompiled_catalog;
    const mu = qs.metal_units;
    const hal = qs.backend;

    const Spy = struct {
        var compile_calls: usize = 0;
        var dummy_pso: u8 = 0;

        fn devInit(_: hal.BackendConfig, _: *hal.DeviceInfo) qs.Error!*anyopaque {
            return @ptrFromInt(0x1000);
        }
        fn noop1(_: *anyopaque) void {}
        fn noop2(_: *anyopaque, _: *anyopaque) void {}
        fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x2000);
        }
        fn bufAlloc(_: *anyopaque, _: usize, _: qs.MemoryDomain) qs.Error!hal.RawBuffer {
            return qs.Error.UnsupportedOperation;
        }
        fn bufWrap(_: *anyopaque, _: *anyopaque, _: usize) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn bufRetain(_: *anyopaque) ?*anyopaque {
            return null;
        }
        fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) qs.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) qs.Error!void {}
        fn compile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!hal.CompiledKernel {
            compile_calls += 1;
            return .{ .raw = @ptrCast(&dummy_pso), .max_threads_per_block = 256, .warp_size = 32, .static_tg_memory_bytes = 0 };
        }
        fn regA(_: *anyopaque, _: []const u8, _: []const qs.PrecompiledEntry) qs.Error!void {}
        fn evCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x3000);
        }
        fn evVal(_: *anyopaque) u64 {
            return 0;
        }
        fn evSig(_: *anyopaque, _: u64) void {}
        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            return @ptrFromInt(0x4000);
        }
        fn cmdEv(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {}
        fn cmdEnc(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x5000);
        }
        fn setBuf(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
        fn setBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
        fn setShm(_: *anyopaque, _: usize, _: u32) void {}
        fn launch(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn addHandler(_: *anyopaque, _: hal.CmdCompletedFn, _: ?*anyopaque) qs.Error!void {}
        fn commit(_: *anyopaque) qs.Error!void {}
        fn wait(_: *anyopaque, _: u64) qs.Error!hal.Timing {
            return .{};
        }
        fn lastErr() []const u8 {
            return "";
        }

        const vt: hal.VTable = .{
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
            .kernelCompile = compile,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = regA,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = noop1,
            .eventCreate = evCreate,
            .eventRelease = noop1,
            .eventValue = evVal,
            .eventSignalCpu = evSig,
            .cmdBegin = cmdBegin,
            .cmdWaitEvent = cmdEv,
            .cmdSignalEvent = cmdEv,
            .cmdBeginCompute = cmdEnc,
            .cmdBeginComputeConcurrent = null,
            .encSetKernel = noop2,
            .encSetBuffer = setBuf,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = setBytes,
            .encSetSharedMem = setShm,
            .encBarrier = noop1,
            .encLaunchBlocks = launch,
            .encLaunchThreads = launch,
            .encEnd = noop1,
            .cmdAddCompletedHandler = addHandler,
            .cmdCommitAsync = commit,
            .cmdWait = wait,
            .cmdCommitAndWait = wait,
            .cmdRelease = noop1,
            .lastError = lastErr,
        };
    };

    const copy_src = mu.get(.kg_ops_copy).source;
    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();
    const env_snap = try qs.config.snapshot();
    const dev: qs.Device = .{
        .vt = &Spy.vt,
        .raw = @ptrFromInt(0x1000),
        .info = .{ .backend = .metal, .api_version = 0x00040001 },
        .env = env_snap,
    };

    // First call compiles once; second call hits PipelineCache fast path without re-calling backend.
    Spy.compile_calls = 0;
    const p1 = try pc.compileUnit(&cache, dev, .msl, copy_src, "qs_embed_take_bf16", .precise);
    const p2 = try pc.compileUnit(&cache, dev, .msl, copy_src, "qs_embed_take_bf16", .precise);
    try std.testing.expectEqual(@as(usize, 1), Spy.compile_calls);
    try std.testing.expectEqual(p1.raw, p2.raw);

    // Monotonic registration counts across Metal 3.2 and Metal 4.1.
    const cnt_32 = pc.expectedRegisteredCountForApiVersion(0x00030002);
    const cnt_41 = pc.expectedRegisteredCountForApiVersion(0x00040001);
    try std.testing.expect(cnt_32 <= cnt_41);
    try std.testing.expectEqual(@as(usize, 0), pc.expectedRegisteredCountForApiVersion(0));

    // Condition (2) (#1644): ensureRegisteredVTable is a strict no-op for non-Metal and mock vtables.
    const NoopProbe = struct {
        var reg_calls: usize = 0;
        var last_lang_ver: u32 = 0;
        fn reg(_: *anyopaque, _: []const u8, entries: []const qs.PrecompiledEntry) qs.Error!void {
            reg_calls += 1;
            if (entries.len > 0) last_lang_ver = entries[0].lang_ver;
        }
    };
    var cuda_vt = Spy.vt;
    cuda_vt.kind = .cuda;
    cuda_vt.kernelRegisterPrecompiled = NoopProbe.reg;
    var null_reg_vt = Spy.vt;
    null_reg_vt.kernelRegisterPrecompiled = null;
    var zero_api_vt = Spy.vt;
    zero_api_vt.kernelRegisterPrecompiled = NoopProbe.reg;

    NoopProbe.reg_calls = 0;
    try pc.ensureRegisteredVTable(&cuda_vt, @ptrFromInt(0x1000), 0x00040001);
    try pc.ensureRegisteredVTable(&null_reg_vt, @ptrFromInt(0x1000), 0x00040001);
    try pc.ensureRegisteredVTable(&zero_api_vt, @ptrFromInt(0x1000), 0);
    try std.testing.expectEqual(@as(usize, 0), NoopProbe.reg_calls);

    // Point (a) (#1644): host effectiveMetalLangVer shares one latched value with metal.zig compiles.
    const prev_lv = hal.swapMetalLangVerForTest(0x00030002);
    defer _ = hal.swapMetalLangVerForTest(prev_lv);
    try std.testing.expectEqual(@as(u32, 0x00030002), hal.effectiveMetalLangVer(0x00040001));
    try std.testing.expectEqual(@as(u32, 0), hal.effectiveMetalLangVer(0));
    _ = hal.swapMetalLangVerForTest(0);
    try std.testing.expectEqual(@as(u32, 0x00040001), hal.effectiveMetalLangVer(0x00040001));

    // D3 (#1644): staticUnitSha256 matches build-time digest for static units and returns null for heap copies;
    // SourceShaHint matches exact (ptr, len) and ignores heap copies with identical bytes.
    const copy_sha_expected = mu.sourceSha256(copy_src);
    const copy_dup = try std.testing.allocator.dupe(u8, copy_src);
    defer std.testing.allocator.free(copy_dup);
    if (comptime pc.precompile_enabled) {
        var sha_checked: usize = 0;
        for (mu.units) |u| {
            const hint = pc.staticUnitSha256(u.source) orelse continue;
            const actual = mu.sourceSha256(u.source);
            try std.testing.expectEqualSlices(u8, &actual, hint);
            sha_checked += 1;
        }
        try std.testing.expect(sha_checked > 0);
        const static_sha = pc.staticUnitSha256(copy_src) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(u8, &copy_sha_expected, static_sha);
    }
    try std.testing.expect(pc.staticUnitSha256(copy_dup) == null);
    const prev_hint = hal.pushSourceShaHint(copy_src, copy_sha_expected);
    defer hal.popSourceShaHint(prev_hint);
    try std.testing.expectEqualSlices(u8, &copy_sha_expected, hal.matchSourceShaHint(copy_src).?);
    try std.testing.expect(hal.matchSourceShaHint(copy_dup) == null);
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

test "readback: discrete VRAM guard, unbound refusal, stream_epoch fault propagation, and late deinit (Rev 2.8 §3.3)" {
    const FakeRb = struct {
        var backing: [256]u8 align(16) = @splat(0);
        var buf_released: usize = 0;

        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            if (len > backing.len) return qs.Error.OutOfMemory;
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
    try std.testing.expectError(qs.Error.UnsupportedOperation, qs.Readback(f32, quickllm.llm.Step).initWithHoldContext(discrete_dev, hc, 4));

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
    var rb = try qs.Readback(u32, quickllm.llm.Step).initWithHoldContext(uma_dev, hc, 4);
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
    // Slabs of a size class: the pool keeps them, so their holds live until `pool.deinit()`. Both are
    // checked out before the first goes back, so the second is not a reuse of the first.
    const pb_busy = try pool.acquireForGpu(SLAB);
    defer std.heap.c_allocator.free(pb_busy.buf.ptr.?[0..pb_busy.buf.len]);
    const pb_idle_victim = try pool.acquireForGpu(SLAB);
    defer std.heap.c_allocator.free(pb_idle_victim.buf.ptr.?[0..pb_idle_victim.buf.len]);
    try std.testing.expect(pb_busy.buf.isWired());
    try std.testing.expect(pb_idle_victim.buf.isWired());
    const busy_hold = pb_busy.buf.ownerHold().?;
    var busy_hl: qs.lifecycle.hold.HoldList = .{ .is_timeline = true };
    errdefer busy_hl.releaseAllOpen();
    try busy_hl.appendOpen(busy_hold);
    pool.release(pb_busy); // back in bucket, but still has open_holds == 1 (not sole-idle)
    pool.release(pb_idle_victim); // sole-idle in bucket
    try std.testing.expectEqual(@as(usize, 2 * SLAB), pool.pooledBytes());

    const removes_before_trim = FakeRes.removes.load(.acquire);
    const wired_before_trim = hc.wiredBytes();
    pool.trimResidencyToLimit(0);
    // Only the sole-idle slab is unwired; the busy slab and the checked-out ones stay resident.
    try std.testing.expectEqual(removes_before_trim + 1, FakeRes.removes.load(.acquire));
    try std.testing.expectEqual(wired_before_trim - SLAB, hc.wiredBytes());
    try std.testing.expectEqual(@as(usize, 2 * SLAB), pool.pooledBytes());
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

test "PipelineCache: getOrCompileBundleFc isolates distinct model constants and fails red without fc in cache key" {
    const Rec = struct {
        var next_handle: usize = 0x1000;
        var plain_calls: u32 = 0;
        var fc_calls: u32 = 0;
        var last_fc: qs.FnConstants = .{};

        fn compile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            plain_calls += 1;
            next_handle += 0x10;
            return .{ .raw = @ptrFromInt(next_handle), .max_threads_per_block = 1024, .warp_size = 32, .static_tg_memory_bytes = null };
        }
        fn compileFc(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode, fc: *const qs.FnConstants) qs.Error!qs.backend.CompiledKernel {
            fc_calls += 1;
            last_fc = fc.*;
            next_handle += 0x10;
            return .{ .raw = @ptrFromInt(next_handle), .max_threads_per_block = 1024, .warp_size = 32, .static_tg_memory_bytes = null };
        }
        fn release(_: *anyopaque) void {}
        const vt: qs.backend.VTable = blk: {
            var v = qs.backend.cuda.vtable;
            v.kind = .metal;
            v.kernelCompile = compile;
            v.kernelCompileFc = compileFc;
            v.kernelRelease = release;
            break :blk v;
        };
    };

    const env_snap = try qs.config.snapshot();
    const dev: qs.Device = .{ .vt = &Rec.vt, .raw = @ptrFromInt(0x100), .info = .{}, .env = env_snap };
    const bundle: qs.KernelBundle = .{
        .fn_name_z = "qs_fus__model_fc_test",
        .msl_source = "kernel void qs_fus__model_fc_test() {}",
        .math_mode = .mlx_safe,
    };

    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();

    // Model A: K=2048, KG=8; Model B: K=4096, KG=16.
    var fc_a: qs.FnConstants = .{};
    try fc_a.putUint32(0, 2048);
    try fc_a.putUint32(1, 8);
    var fc_a_reordered: qs.FnConstants = .{};
    try fc_a_reordered.putUint32(1, 8);
    try fc_a_reordered.putUint32(0, 2048);
    var fc_b: qs.FnConstants = .{};
    try fc_b.putUint32(0, 4096);
    try fc_b.putUint32(1, 16);
    var fc_missing: qs.FnConstants = .{};
    try fc_missing.putUint32(0, 8192);

    // 1. Distinct K values MUST compile distinct pipelines and NEVER share a cache entry.
    const p_a = try cache.getOrCompileBundleFc(dev, bundle, &fc_a);
    const p_b = try cache.getOrCompileBundleFc(dev, bundle, &fc_b);
    const p_none = try cache.getOrCompileBundle(dev, bundle);
    try std.testing.expect(p_a.raw != p_b.raw);
    try std.testing.expect(p_a.raw != p_none.raw);
    try std.testing.expect(p_b.raw != p_none.raw);
    try std.testing.expectEqual(@as(u32, 2), Rec.fc_calls);
    try std.testing.expectEqual(@as(u32, 1), Rec.plain_calls);
    try std.testing.expectEqual(@as(usize, 3), cache.count());

    // 2. Canonical order and repeat lookups hit the exact same cached pipeline without recompiling.
    const p_a_hit = try cache.getOrCompileBundleFc(dev, bundle, &fc_a_reordered);
    const p_b_hit = try cache.getOrCompileBundleFc(dev, bundle, &fc_b);
    try std.testing.expectEqual(p_a.raw, p_a_hit.raw);
    try std.testing.expectEqual(p_b.raw, p_b_hit.raw);
    try std.testing.expectEqual(@as(u32, 2), Rec.fc_calls);

    // 3. findBundleFc distinguishes each constant set and returns null for uncompiled K=8192.
    try std.testing.expectEqual(p_a.raw, cache.findBundleFc(dev, bundle, &fc_a).?.raw);
    try std.testing.expectEqual(p_b.raw, cache.findBundleFc(dev, bundle, &fc_b).?.raw);
    try std.testing.expectEqual(p_none.raw, cache.findBundleFc(dev, bundle, &.none).?.raw);
    try std.testing.expect(cache.findBundleFc(dev, bundle, &fc_missing) == null);

    // 4. Dynamic hashKeyFc / getOrCompileFc also isolate distinct K values.
    const d_a = try cache.getOrCompileFc(dev, bundle.msl_source.?, bundle.fn_name_z, .mlx_safe, &fc_a);
    const d_b = try cache.getOrCompileFc(dev, bundle.msl_source.?, bundle.fn_name_z, .mlx_safe, &fc_b);
    try std.testing.expect(d_a.raw != d_b.raw);
    try std.testing.expectEqual(qs.PipelineCache.hashKey(.metal, .msl, bundle.msl_source.?, bundle.fn_name_z, .mlx_safe), qs.PipelineCache.hashKeyFc(.metal, .msl, bundle.msl_source.?, bundle.fn_name_z, .mlx_safe, &.none));
    try std.testing.expect(qs.PipelineCache.hashKeyFc(.metal, .msl, bundle.msl_source.?, bundle.fn_name_z, .mlx_safe, &fc_a) != qs.PipelineCache.hashKeyFc(.metal, .msl, bundle.msl_source.?, bundle.fn_name_z, .mlx_safe, &fc_b));

    // 5. Request-path requireBundleFc returns prepared pipelines without compiling, records the
    //    compiled constants on Pipeline.fn_consts, and refuses unprepared K=8192 with
    //    PipelineNotPrepared (zero backend compiles).
    const fc_calls_before = Rec.fc_calls;
    const plain_calls_before = Rec.plain_calls;
    try std.testing.expectEqual(p_a.raw, (try cache.requireBundleFc(dev, bundle, &fc_a)).raw);
    try std.testing.expectEqual(p_b.raw, (try cache.requireBundleFc(dev, bundle, &fc_b)).raw);
    try std.testing.expectEqual(p_none.raw, (try cache.requireBundleFc(dev, bundle, &.none)).raw);
    try std.testing.expectError(qs.Error.PipelineNotPrepared, cache.requireBundleFc(dev, bundle, &fc_missing));
    try std.testing.expectEqual(fc_calls_before, Rec.fc_calls);
    try std.testing.expectEqual(plain_calls_before, Rec.plain_calls);
    try std.testing.expect(p_a.fn_consts != null and p_a.fn_consts.?.slice()[0].value == 2048);
    try std.testing.expect(p_b.fn_consts != null and p_b.fn_consts.?.slice()[0].value == 4096);
    try std.testing.expect(p_none.fn_consts == null);

    const static_none = qs.PipelineCache.hashStaticKey(.metal, .msl, bundle.msl_source.?, bundle.fn_name_z, .mlx_safe);
    const static_fc_none = qs.PipelineCache.hashStaticKeyFc(.metal, .msl, bundle.msl_source.?, bundle.fn_name_z, .mlx_safe, &.none);
    const static_fc_a = qs.PipelineCache.hashStaticKeyFc(.metal, .msl, bundle.msl_source.?, bundle.fn_name_z, .mlx_safe, &fc_a);
    const static_fc_b = qs.PipelineCache.hashStaticKeyFc(.metal, .msl, bundle.msl_source.?, bundle.fn_name_z, .mlx_safe, &fc_b);
    try std.testing.expectEqual(static_none, static_fc_none);
    try std.testing.expect(static_fc_a != static_fc_b);
    try std.testing.expect(static_fc_a != static_none);

    // 6. Encoder.bindPipeline MUST refuse any specialized pipeline (cached or direct compileKernelFc)
    //    so callers cannot skip constant-vs-Params verification; bindSpecializedPipeline enforces
    //    exact constant-set matching and accepts matching sets, while unspecialized p_none keeps
    //    working with bindPipeline.
    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();
    const tt = qs.op_contract.mintTestTicket();
    var rec_enc: qs.Encoder = .{ .vt = dev.vt, .raw = null };
    try rec_enc.attachRecorder(&graph);
    try std.testing.expectError(qs.Error.UnvalidatedDispatch, rec_enc.bindPipeline(tt, p_a));
    try std.testing.expectError(qs.Error.UnvalidatedDispatch, rec_enc.bindPipeline(tt, p_b));
    const direct_a = try dev.compileKernelFc(.msl, bundle.msl_source.?, bundle.fn_name_z, .mlx_safe, &fc_a);
    try std.testing.expect(direct_a.has_fn_consts);
    try std.testing.expectError(qs.Error.UnvalidatedDispatch, rec_enc.bindPipeline(tt, direct_a));
    try std.testing.expectError(qs.Error.FnConstParamMismatch, rec_enc.bindSpecializedPipeline(tt, p_a, &fc_b));
    try std.testing.expectError(qs.Error.FnConstParamMismatch, rec_enc.bindSpecializedPipeline(tt, direct_a, &fc_b));
    try rec_enc.bindSpecializedPipeline(tt, p_a, &fc_a);
    try rec_enc.bindSpecializedPipeline(tt, direct_a, &fc_a);
    try rec_enc.bindPipeline(tt, p_none);
    rec_enc.end();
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

    const ticket = qs.op_contract.mintTestTicket();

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
    try std.testing.expect(!@hasDecl(quickllm.llm, "KV"));
    try std.testing.expect(!@hasDecl(quickllm.llm.Step, "appendKV"));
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
        try std.testing.expectError(qs.Error.InvalidShape, quickllm.llm.slice(none_t, 1, 2));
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
        try cb.finish(qs.op_contract.mintTestTicket(), pso, .{ 1, 1, 1 }, .{ 1, 1, 1 }, true, false);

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
        const custom_ticket = qs.op_contract.mintTestTicket();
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

test {
    _ = @import("pagesize_slice_b_tests.zig");
    _ = @import("memory_budget_owner_tests.zig");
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
            // The full length, because `wideReserveSet` writes to every page. Fresh pages cost memory only
            // when they are touched, and `rawAlloc` does not fill them as `alloc` does in a safe build.
            const ptr = std.heap.page_allocator.rawAlloc(len, .@"1", @returnAddress()) orelse return qs.Error.OutOfMemory;
            const slice = ptr[0..len];
            _ = std.c.pthread_mutex_lock(&alloc_lens_mu);
            defer _ = std.c.pthread_mutex_unlock(&alloc_lens_mu);
            for (&alloc_map) |*slot| {
                if (slot.ptr == 0) {
                    slot.* = .{ .ptr = @intFromPtr(slice.ptr), .len = len };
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
                std.heap.page_allocator.rawFree(p[0..host_len], .@"1", @returnAddress());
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

    const tt = qs.op_contract.mintTestTicket();
    {
        var b0 = graph.beginCmd();
        try b0.bindTensor(0, cap_buf);
        try b0.bindTensorReadOnly(1, cap_inline);
        try b0.finish(tt, pso, .{ 1024, 8, 1 }, .{ 256, 4, 1 }, false, false);
    }
    {
        var b1 = graph.beginCmd();
        try b1.bindTensor(0, cap_buf);
        try b1.finish(tt, pso, .{ 1000, 1, 1 }, .{ 256, 1, 1 }, false, true);
    }
    {
        var b2 = graph.beginCmd();
        try b2.bindTensor(0, cap_buf);
        try b2.finish(tt, pso, .{ 16, 1, 1 }, .{ 256, 1, 1 }, false, false);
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

    if (comptime !qs.verify_readonly.VERIFY_READONLY_INPUTS) {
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

test "PipelineCache single-flight: stampede, distinct keys, failure wakeup, fg-on-bg QoS boost, and error-path OOM" {
    const SfMock = struct {
        const State = struct {
            mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
            cv: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
            block_fn: ?[]const u8 = null,
            entered_blocked: bool = false,
            release_blocked: bool = false,
            fail_fn: ?[]const u8 = null,
            compile_calls: std.atomic.Value(usize) = .init(0),
            release_calls: std.atomic.Value(usize) = .init(0),
            next_handle: std.atomic.Value(usize) = .init(0x1000),
        };

        fn deviceInitDefault(_: qs.backend.BackendConfig, _: *qs.DeviceInfo) qs.Error!*anyopaque {
            return error.UnsupportedOperation;
        }
        fn deviceRelease(_: *anyopaque) void {}
        fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x200);
        }
        fn streamRelease(_: *anyopaque) void {}
        fn bufferAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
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
        fn kernelCompile(
            dev_raw: *anyopaque,
            _: qs.KernelLanguage,
            _: []const u8,
            fn_name_z: [:0]const u8,
            _: qs.MathMode,
        ) qs.Error!qs.backend.CompiledKernel {
            const st: *State = @ptrCast(@alignCast(dev_raw));
            _ = st.compile_calls.fetchAdd(1, .acq_rel);
            const should_block = blk: {
                _ = std.c.pthread_mutex_lock(&st.mu);
                defer _ = std.c.pthread_mutex_unlock(&st.mu);
                if (st.block_fn) |bfn| {
                    if (std.mem.eql(u8, bfn, fn_name_z)) {
                        st.entered_blocked = true;
                        _ = std.c.pthread_cond_broadcast(&st.cv);
                        while (!st.release_blocked) {
                            _ = std.c.pthread_cond_wait(&st.cv, &st.mu);
                        }
                        break :blk true;
                    }
                }
                break :blk false;
            };
            _ = should_block;
            const should_fail = blk: {
                _ = std.c.pthread_mutex_lock(&st.mu);
                defer _ = std.c.pthread_mutex_unlock(&st.mu);
                if (st.fail_fn) |ffn| {
                    break :blk std.mem.eql(u8, ffn, fn_name_z);
                }
                break :blk false;
            };
            if (should_fail) return qs.Error.PipelineCompileFailed;
            const handle = st.next_handle.fetchAdd(0x10, .acq_rel);
            return .{
                .raw = @ptrFromInt(handle),
                .max_threads_per_block = 1024,
                .warp_size = 32,
                .static_tg_memory_bytes = null,
            };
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

        fn waitEntered(st: *State) void {
            _ = std.c.pthread_mutex_lock(&st.mu);
            defer _ = std.c.pthread_mutex_unlock(&st.mu);
            while (!st.entered_blocked) {
                _ = std.c.pthread_cond_wait(&st.cv, &st.mu);
            }
        }

        fn releaseBlocked(st: *State) void {
            _ = std.c.pthread_mutex_lock(&st.mu);
            st.release_blocked = true;
            _ = std.c.pthread_cond_broadcast(&st.cv);
            _ = std.c.pthread_mutex_unlock(&st.mu);
        }

        fn resetGate(st: *State, block_fn: ?[]const u8, fail_fn: ?[]const u8) void {
            _ = std.c.pthread_mutex_lock(&st.mu);
            st.block_fn = block_fn;
            st.fail_fn = fail_fn;
            st.entered_blocked = false;
            st.release_blocked = false;
            _ = std.c.pthread_mutex_unlock(&st.mu);
        }
    };

    var st: SfMock.State = .{};
    defer {
        _ = std.c.pthread_cond_destroy(&st.cv);
        _ = std.c.pthread_mutex_destroy(&st.mu);
    }
    const dev: qs.Device = .{
        .vt = &SfMock.vtable,
        .raw = @ptrCast(&st),
        .info = std.mem.zeroes(qs.DeviceInfo),
        .env = try qs.config.snapshot(),
    };

    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();

    // 1. 8-thread stampede on the same missing key: exactly 1 backend compile, 7 waiters,
    //    and a distinct key compiles concurrently without waiting for the blocked key.
    {
        const N_THREADS = 8;
        SfMock.resetGate(&st, "sf_stampede_k", null);

        const WorkerCtx = struct {
            cache: *qs.PipelineCache,
            dev: qs.Device,
            out_pipe: ?qs.Pipeline = null,
            out_err: ?qs.Error = null,
            built_new: bool = false,
            fn run(self: *@This()) void {
                self.out_pipe = self.cache.getOrCompileTracked(self.dev, "src_stampede", "sf_stampede_k", .mlx_safe, &self.built_new) catch |err| {
                    self.out_err = err;
                    return;
                };
            }
        };

        var ctxs: [N_THREADS]WorkerCtx = undefined;
        var threads: [N_THREADS]std.Thread = undefined;
        for (0..N_THREADS) |i| {
            ctxs[i] = .{ .cache = &cache, .dev = dev };
            threads[i] = try std.Thread.spawn(.{}, WorkerCtx.run, .{&ctxs[i]});
        }

        // Wait until the single builder enters backend compile, then wait until all 7 siblings
        // have joined the in-flight entry.
        SfMock.waitEntered(&st);
        var spins: usize = 0;
        while (cache.singleFlightWaitCount() < N_THREADS - 1 and spins < 60_000) : (spins += 1) {
            var ts: std.c.timespec = .{ .sec = 0, .nsec = 500_000 };
            _ = std.c.nanosleep(&ts, null);
        }
        try std.testing.expectEqual(@as(u64, N_THREADS - 1), cache.singleFlightWaitCount());
        try std.testing.expectEqual(@as(usize, 1), st.compile_calls.load(.acquire));

        // While "sf_stampede_k" is blocked in compile, a distinct key MUST NOT block.
        var other_built = false;
        const other_pipe = try cache.getOrCompileTracked(dev, "src_other", "sf_other_k", .mlx_safe, &other_built);
        try std.testing.expect(other_built);
        try std.testing.expectEqual(@as(usize, 2), st.compile_calls.load(.acquire));

        // Unblock the stampede builder and join all 8 threads.
        SfMock.releaseBlocked(&st);
        for (&threads) |*t| t.join();

        var built_count: usize = 0;
        const first_raw = ctxs[0].out_pipe.?.raw;
        try std.testing.expect(first_raw != other_pipe.raw);
        for (&ctxs) |*c| {
            try std.testing.expectEqual(@as(?qs.Error, null), c.out_err);
            try std.testing.expectEqual(first_raw, c.out_pipe.?.raw);
            if (c.built_new) built_count += 1;
        }
        try std.testing.expectEqual(@as(usize, 1), built_count);
        try std.testing.expectEqual(@as(usize, 2), st.compile_calls.load(.acquire));
    }

    // 2. Failed build wakes all waiters with the builder's error, and a subsequent retry succeeds.
    {
        const N_FAIL = 4;
        SfMock.resetGate(&st, "sf_fail_k", "sf_fail_k");
        const calls_before = st.compile_calls.load(.acquire);
        const waits_before = cache.singleFlightWaitCount();

        const FailCtx = struct {
            cache: *qs.PipelineCache,
            dev: qs.Device,
            out_err: ?qs.Error = null,
            fn run(self: *@This()) void {
                _ = self.cache.getOrCompile(self.dev, "src_fail", "sf_fail_k", .mlx_safe) catch |err| {
                    self.out_err = err;
                };
            }
        };

        var ctxs: [N_FAIL]FailCtx = undefined;
        var threads: [N_FAIL]std.Thread = undefined;
        for (0..N_FAIL) |i| {
            ctxs[i] = .{ .cache = &cache, .dev = dev };
            threads[i] = try std.Thread.spawn(.{}, FailCtx.run, .{&ctxs[i]});
        }
        SfMock.waitEntered(&st);
        var spins: usize = 0;
        while (cache.singleFlightWaitCount() < waits_before + N_FAIL - 1 and spins < 60_000) : (spins += 1) {
            var ts: std.c.timespec = .{ .sec = 0, .nsec = 500_000 };
            _ = std.c.nanosleep(&ts, null);
        }
        SfMock.releaseBlocked(&st);
        for (&threads) |*t| t.join();

        for (&ctxs) |*c| {
            try std.testing.expectEqual(@as(?qs.Error, qs.Error.PipelineCompileFailed), c.out_err);
        }
        try std.testing.expectEqual(calls_before + 1, st.compile_calls.load(.acquire));

        // Retry after failure must succeed cleanly.
        SfMock.resetGate(&st, null, null);
        const retry_pipe = try cache.getOrCompile(dev, "src_fail", "sf_fail_k", .mlx_safe);
        try std.testing.expect(retry_pipe.maxTotalThreadsPerThreadgroup() > 0);
        try std.testing.expectEqual(calls_before + 2, st.compile_calls.load(.acquire));
    }

    // 3. Foreground caller arriving on the SAME key as background pre-warm waits with QoS boost
    //    and never double-builds (compile count rises by exactly 1).
    {
        SfMock.resetGate(&st, "sf_bg_k", null);
        const calls_before = st.compile_calls.load(.acquire);
        const waits_before = cache.singleFlightWaitCount();
        const boosts_before = cache.backgroundQosBoostCount();

        const BgCtx = struct {
            cache: *qs.PipelineCache,
            dev: qs.Device,
            out_pipe: ?qs.Pipeline = null,
            out_err: ?qs.Error = null,
            fn run(self: *@This()) void {
                self.out_pipe = self.cache.getOrCompileStaticFcBackground(
                    self.dev,
                    .msl,
                    "src_bg_static",
                    "sf_bg_k",
                    .mlx_safe,
                    &.none,
                ) catch |err| {
                    self.out_err = err;
                    return;
                };
            }
        };
        const FgCtx = struct {
            cache: *qs.PipelineCache,
            dev: qs.Device,
            out_pipe: ?qs.Pipeline = null,
            out_err: ?qs.Error = null,
            fn run(self: *@This()) void {
                self.out_pipe = self.cache.getOrCompileStaticFc(
                    self.dev,
                    .msl,
                    "src_bg_static",
                    "sf_bg_k",
                    .mlx_safe,
                    &.none,
                ) catch |err| {
                    self.out_err = err;
                    return;
                };
            }
        };

        var bg_ctx: BgCtx = .{ .cache = &cache, .dev = dev };
        var bg_thr = try std.Thread.spawn(.{}, BgCtx.run, .{&bg_ctx});
        SfMock.waitEntered(&st);

        var fg_ctx: FgCtx = .{ .cache = &cache, .dev = dev };
        var fg_thr = try std.Thread.spawn(.{}, FgCtx.run, .{&fg_ctx});
        var spins: usize = 0;
        while (cache.singleFlightWaitCount() < waits_before + 1 and spins < 60_000) : (spins += 1) {
            var ts: std.c.timespec = .{ .sec = 0, .nsec = 500_000 };
            _ = std.c.nanosleep(&ts, null);
        }
        try std.testing.expectEqual(waits_before + 1, cache.singleFlightWaitCount());
        try std.testing.expectEqual(calls_before + 1, st.compile_calls.load(.acquire));

        SfMock.releaseBlocked(&st);
        bg_thr.join();
        fg_thr.join();

        // Read after the joins: the waiter counts its wait first and its boost only after the override call.
        if (comptime @import("builtin").os.tag == .macos) {
            try std.testing.expectEqual(boosts_before + 1, cache.backgroundQosBoostCount());
        }
        try std.testing.expectEqual(@as(?qs.Error, null), bg_ctx.out_err);
        try std.testing.expectEqual(@as(?qs.Error, null), fg_ctx.out_err);
        try std.testing.expectEqual(bg_ctx.out_pipe.?.raw, fg_ctx.out_pipe.?.raw);
        try std.testing.expectEqual(calls_before + 1, st.compile_calls.load(.acquire));
    }

    // 4. error-path: OOM during PipelineCache.getOrCompileTracked never leaks or deadlocks.
    {
        SfMock.resetGate(&st, null, null);
        try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
            fn run(alloc: std.mem.Allocator, d: qs.Device) !void {
                var oom_cache = qs.PipelineCache.init(alloc);
                defer oom_cache.deinit();
                var built = false;
                _ = try oom_cache.getOrCompileTracked(d, "src_oom", "sf_oom_k", .mlx_safe, &built);
            }
        }.run, .{dev});
    }
}

test "metal_units declared subset: getDeclared/findDeclared enforce owner manifests and track dispatches" {
    const ops_kernels = qs.metal_units.ops_kernels;
    const mlx_nax_qmm_kernels = qs.metal_units.mlx_nax_qmm_kernels;
    const llm_linear_kernels = qs.metal_units.llm_linear_kernels;
    const ext_llm_kernels = qs.metal_units.ext_llm_kernels;
    const kv_kernels = qs.metal_units.kv_kernels;
    const compiled_kernels = qs.metal_units.compiled_kernels;

    try std.testing.expectEqual(@as(usize, 47), ops_kernels.USED_KERNELS.len);
    try std.testing.expectEqual(@as(usize, 2), mlx_nax_qmm_kernels.USED_KERNELS.len);
    try std.testing.expectEqual(@as(usize, 13), llm_linear_kernels.USED_KERNELS.len);
    try std.testing.expectEqual(@as(usize, 11), ext_llm_kernels.USED_KERNELS.len);
    try std.testing.expectEqual(@as(usize, 4), kv_kernels.USED_KERNELS.len);
    try std.testing.expectEqual(@as(usize, 13), compiled_kernels.USED_KERNELS.len);
    try std.testing.expectEqual(@as(usize, 77), qs.metal_units.CORE_RUNTIME_DECLARED_KERNELS.len);
    try std.testing.expect(compiled_kernels.isDeclared("qs_fus__mlx_b2_swiglu_vv_bf16"));
    try std.testing.expect(compiled_kernels.isDeclared("qs_fus__mlx_q4_swiglu_nax_bf16"));
    try std.testing.expect(!compiled_kernels.isDeclared("qs_fus__mlx_u1_celu1_v_f32"));
    try std.testing.expect(!compiled_kernels.isDeclared("qs_fus__mlx_q4_swiglu_nax_f16"));

    // Declared kernel lookup succeeds and undeclared kernel name is rejected by findDeclared.
    const u_ops = qs.metal_units.findDeclared(&ops_kernels.OPS_MATMUL, "qs_fus__ops_bf16_gemm_nt") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings("qs_fus__ops_bf16_gemm_nt", u_ops.fn_name.?);
    try std.testing.expectEqual(@as(?qs.metal_units.Unit, null), qs.metal_units.findDeclared(&ops_kernels.OPS_MATMUL, "qs_fus__nax_bf16_gemm_nt_nax"));

    const u_nax = qs.metal_units.getDeclared(&ops_kernels.NAX_OPS, "qs_fus__nax_bf16_gemm_nt_nax");
    try std.testing.expectEqualStrings("qs_fus__nax_bf16_gemm_nt_nax", u_nax.fn_name.?);

    const summary = qs.metal_units.declaredDispatchSummary();
    try std.testing.expectEqual(@as(usize, 77), summary.declared_core);
    try std.testing.expect(summary.dispatched_core >= 2);
}

test "Device runtimeCompileCountForName (#1697): filters by kernel name, ignores unrelated background compiles, fails closed on overflow" {
    const MockLog = struct {
        const CAP: usize = 4;
        const State = struct {
            total: u64 = 0,
            names: [CAP][]const u8 = @splat(""),
            fn record(self: *@This(), name: []const u8) void {
                self.names[@intCast(self.total % CAP)] = name;
                self.total += 1;
            }
        };

        fn entry(dev_raw: *anyopaque, index: u64, out_total: *u64, out_name: []u8) []const u8 {
            const st: *State = @ptrCast(@alignCast(dev_raw));
            out_total.* = st.total;
            if (out_name.len == 0) return "";
            if (index < st.total and (st.total - index) <= CAP) {
                const src = st.names[@intCast(index % CAP)];
                const n = @min(src.len, out_name.len);
                @memcpy(out_name[0..n], src[0..n]);
                return out_name[0..n];
            }
            return "";
        }

        const vtable: qs.backend.VTable = .{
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
            .kernelRuntimeCompileEntry = entry,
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

    var st: MockLog.State = .{};
    const dev: qs.Device = .{
        .vt = &MockLog.vtable,
        .raw = @ptrCast(&st),
        .info = std.mem.zeroes(qs.DeviceInfo),
        .env = try qs.config.snapshot(),
    };

    st.record("earlier_kernel");
    const mark = dev.markRuntimeCompiles();
    st.record("bg_unrelated_1");
    st.record("target_k");
    st.record("bg_unrelated_2");

    // Total rose by 3, but per-name counts isolate only matching kernels.
    try std.testing.expectEqual(@as(u64, 4), dev.runtimeCompileCount());
    try std.testing.expectEqual(@as(u64, 1), try dev.runtimeCompileCountForName(mark, "target_k"));
    try std.testing.expectEqual(@as(u64, 0), try dev.runtimeCompileCountForName(mark, "earlier_kernel"));
    try std.testing.expectEqual(@as(u64, 2), try dev.runtimeCompileCountForNames(mark, &.{ "bg_unrelated_1", "bg_unrelated_2" }));

    // Ring-buffer eviction fails closed rather than silently undercounting.
    st.record("bg_overflow_3");
    st.record("bg_overflow_4");
    try std.testing.expectError(error.RuntimeCompileLogOverflow, dev.runtimeCompileCountForName(mark, "target_k"));

    // Overlong kernel name fails closed.
    const too_long: [256]u8 = @splat('k');
    try std.testing.expectError(error.RuntimeCompileNameTooLong, dev.runtimeCompileCountForName(dev.markRuntimeCompiles(), &too_long));
}
