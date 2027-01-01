// SPDX-License-Identifier: Apache-2.0

//! Headless CPU tests of `packages/quickllm`: `llm` helpers, preflight, fusion, `Step`, and the core types that carry a `Step`.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const raw_enc = @import("raw_encoder_vtable");
const quickllm = @import("quickllm");
const quickcache = @import("quickcache");
const ext_llm = @import("quickgroup_llm_host").llm;
const ops_host = @import("quickgroup_ops_host");
const RawEncVt = raw_enc.Table(qs.Error, qs.backend.ReplayCmd, qs.backend.ReplayBind, qs.backend.ReplayPatchTensor);

test {
    _ = @import("op_contract_tests.zig");
}

test "native llm: projection contracts and backend preflight" {
    const llm = quickllm.llm;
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

test "native llm: view, slice and structured preflight errors" {
    const llm = quickllm.llm;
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
            ._raw_enc_vt = (&RawEncVt{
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
            }).erase(),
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
        var step = try quickllm.llm.Step.beginFused(&ctx, &scratch);
        defer step.deinit();
        const s = try step.add(x, r);
        try std.testing.expectEqual(@as(usize, 0), Mock.dispatched_len);
        _ = try step.rmsNorm(s, maybe_w, 1e-6);
        try step.submit();
        _ = try step.wait();
        try std.testing.expectEqual(@as(usize, 1), Mock.dispatched_len);
        try std.testing.expectEqualStrings("qs_fus__llm_rmsnorm_residual_bf16", Mock.dispatched[0]);
        const st = step.fusionStats();
        try std.testing.expectEqual(@as(u32, 1), st.fusions_applied);
        try std.testing.expectEqual(@as(u32, 2), st.launches_before);
        try std.testing.expectEqual(@as(u32, 1), st.launches_after);
    }

    // 2. 3D [2, 4, 256] also fuses through the single op_contract owner.
    {
        Mock.reset();
        var step = try quickllm.llm.Step.beginFused(&ctx, &scratch);
        defer step.deinit();
        const s = try step.add(x_3d, r_3d);
        _ = try step.rmsNorm(s, w, 1e-6);
        try step.submit();
        _ = try step.wait();
        try std.testing.expectEqual(@as(usize, 1), Mock.dispatched_len);
        try std.testing.expectEqualStrings("qs_fus__llm_rmsnorm_residual_bf16", Mock.dispatched[0]);
    }

    // 3. Unfused `Step.begin` records 2 separate dispatches (`add`, then `rmsNorm`).
    {
        Mock.reset();
        var step = try quickllm.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        const s = try step.add(x, r);
        _ = try step.rmsNorm(s, w, 1e-6);
        try step.submit();
        _ = try step.wait();
        try std.testing.expectEqual(@as(usize, 2), Mock.dispatched_len);
        try std.testing.expectEqualStrings("qs_elemwise_bf16_v8", Mock.dispatched[0]);
        try std.testing.expectEqualStrings("qs_fus__ops_rms_norm_bf16", Mock.dispatched[1]);
        try std.testing.expectEqual(@as(u32, 0), step.fusionStats().fusions_applied);
    }

    // 4. Negative: intervening op between `add` and `rmsNorm` flushes in exact program order (no fusion).
    {
        Mock.reset();
        var step = try quickllm.llm.Step.beginFused(&ctx, &scratch);
        defer step.deinit();
        const s = try step.add(x, r);
        _ = try step.cast(x, .float32);
        _ = try step.rmsNorm(s, w, 1e-6);
        try step.submit();
        _ = try step.wait();
        try std.testing.expectEqual(@as(usize, 3), Mock.dispatched_len);
        try std.testing.expectEqualStrings("qs_elemwise_bf16_v8", Mock.dispatched[0]);
        try std.testing.expectEqualStrings("qs_fus__ops_rms_norm_bf16", Mock.dispatched[2]);
        try std.testing.expectEqual(@as(u32, 0), step.fusionStats().fusions_applied);
    }

    // 5. Negative: `view` or `slice` of pending `add` output flushes first and does NOT fuse.
    {
        Mock.reset();
        var step = try quickllm.llm.Step.beginFused(&ctx, &scratch);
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
        var step = try quickllm.llm.Step.beginFused(&ctx, &scratch);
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
        var step = try quickllm.llm.Step.beginFused(&ctx, &scratch);
        defer step.deinit();
        const s = try step.add(x, r);
        var w_alias = try qs.Tensor.initContiguous(s.mtlBuf(), s.byteOffset(), null, &.{256}, .bfloat16);
        w_alias.strides = .{ 1, 0, 0, 0, 0, 0, 0, 0 };
        _ = try step.rmsNorm(s, w_alias, 1e-6);
        try step.submit();
        _ = try step.wait();
        try std.testing.expectEqual(@as(usize, 2), Mock.dispatched_len);
        try std.testing.expectEqual(@as(u32, 0), step.fusionStats().fusions_applied);
        try std.testing.expectEqual(quickllm.llm.FusionRefusalReason.aliasing_tensors, step.fusionStats().last_refusal.?.reason);
    }

    // 7. Negative: MathOrder.mlx never defers or fuses; rmsNormResidual fails closed with unsupported_math_order.
    {
        defer qs.types.setMathOrder(.fast_lossless);
        qs.types.setMathOrder(.mlx);
        Mock.reset();
        var step = try quickllm.llm.Step.beginFused(&ctx, &scratch);
        defer step.deinit();
        const s = try step.add(x, r);
        try std.testing.expectEqual(@as(usize, 1), Mock.dispatched_len);
        _ = try step.rmsNorm(s, w, 1e-6);
        try std.testing.expectError(qs.Error.UnsupportedOperation, step.rmsNormResidual(x, r, w, 1e-6));
        try std.testing.expectEqual(quickllm.llm.FusionRefusalReason.unsupported_math_order, step.fusionStats().last_refusal.?.reason);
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
        var step = try quickllm.llm.Step.beginFused(&ctx, &tiny);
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
        var step = try quickllm.llm.Step.beginFused(&fresh_ctx, &scratch);
        defer step.deinit();
        _ = try step.add(x, r);
        Mock.fail_next_compile = true;
        try std.testing.expectError(qs.Error.PipelineCompileFailed, step.flushPending());
        try std.testing.expect(step.phase() == null);
    }

    // 10. Layer 1 `Step.map`: single-owner fail-closed semantics + R6 shape validation on `.mul`/`.silu_mul`.
    {
        Mock.reset();
        var step = try quickllm.llm.Step.begin(&ctx, &scratch);
        defer step.deinit();
        try std.testing.expectError(qs.Error.InvalidShape, step.map(x, &.{}));
        try std.testing.expectEqual(quickllm.llm.FusionRefusalReason.empty_chain, step.fusionStats().last_refusal.?.reason);
        // Unmatched 3-op chain fails closed with zero dispatches (never mixed refuse+fuse).
        try std.testing.expectError(qs.Error.UnsupportedOperation, step.map(x, &.{
            .{ .add = r },
            .{ .rms_norm = .{ .weight = w, .eps = 1e-6 } },
            .{ .mul = r },
        }));
        try std.testing.expectEqual(@as(usize, 0), Mock.dispatched_len);
        try std.testing.expectEqual(quickllm.llm.FusionRefusalReason.no_prebuilt_kernel, step.fusionStats().last_refusal.?.reason);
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
        try std.testing.expectEqualStrings("qs_fus__llm_rmsnorm_residual_bf16", Mock.dispatched[0]);
    }
}

test "llm preflight: frozen KernelRegistry and DeviceProfile drive Metal, CUDA, and RDNA4" {
    const alloc = std.testing.allocator;
    const llm = quickllm.llm;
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

test "llm preflight: exhaustive 19,968-tuple comparison against legacy preflightOne locks exact diff set" {
    const llm = quickllm.llm;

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
    const wfs = [_]?ext_llm.QuantFormat{ null, .bf16_nt, .bf16_nn, .q4_g64_affine };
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
    const llm = quickllm.llm;
    const ops_mod = ops_host.ops;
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
                        try expectSubset(caps.dtypes, ops_host.ops.bf16_gemm_nt_contract.args.get(.x).dtypes);
                        try expectSubset(caps.dtypes, ops_host.ops.bf16_gemm_nn_contract.args.get(.x).dtypes);
                        try expectSubset(caps.dtypes, ops_host.ops.q4_g64_gemm_contract.args.get(.x).dtypes);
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
                        // 3. Ledger-backed paged GQA attention via `quickllm.kv_pool.KvPool` + `Step.pagedAttention` (`packages/quickgroup-llm-host/src/kv.zig`).
                        try std.testing.expect(ext_llm.dense_gqa_attn_contract.kernels.get(.metal).len > 0);
                        try expectSubset(caps.dtypes, ext_llm.dense_gqa_attn_contract.args.get(.q).dtypes);
                        // State modes: dense, contiguous KV, and Ledger-backed paged KV; recurrent is forbidden.
                        const allowed_sm = llm.stateModeBit(.none) | llm.stateModeBit(.contiguous_kv) | llm.stateModeBit(.paged_kv);
                        try std.testing.expectEqual(@as(u8, 0), caps.state_modes_mask & ~allowed_sm);
                    },
                    .append_kv => {
                        // Public Metal KV append paths (#225 Lane A):
                        // 1. Contiguous KV launcher `ops.kvAppendPairBf16` (`kv_append_pair_contract`).
                        // 2. Ledger-backed paged KV append via `quickllm.kv_pool.KvPool` + `Step.{pagedAppend,ropePagedAppend}` (`packages/quickgroup-llm-host/src/kv.zig`).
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

test "native llm: Step.linear comptime KGDAG resolution, metal_units ABI slots, dispatch, and fail-closed refusals" {
    defer qs.types.setMathOrder(null);
    qs.types.setMathOrder(.fast_lossless);

    const llm = quickllm.llm;
    const mu = catalog.metal_units;

    // 1. Comptime kernel resolution across both nax_bf16 and nax_int8, plus comptime refusal of unsupported pairs.
    comptime {
        std.debug.assert(llm.resolveLinearKernel(.bf16_nt, .none, .residual_add, false).?.id == .bf16_gemm_nt_residual);
        std.debug.assert(llm.resolveLinearKernel(.bf16_nt, .none, .residual_add, true).?.id == .bf16_narrow_nt_residual);
        std.debug.assert(llm.resolveLinearKernel(.bf16_nt, .none, .bias_add, false).?.id == .bf16_gemm_nt_bias);
        std.debug.assert(llm.resolveLinearKernel(.q4_g64_affine, .none, .residual_add, false).?.id == .bf16_gemm_q4_residual);
        std.debug.assert(llm.resolveLinearKernel(.q4_g64_affine, .none, .silu, false).?.id == .bf16_gemm_q4_silu);
        std.debug.assert(llm.resolveLinearKernel(.q4_g64_affine, .none, .silu, true).?.id == .bf16_narrow_q4_silu);
        std.debug.assert(llm.resolveLinearKernel(.int8_b256f, .int8_scales, .none, false).?.id == .int8_gemm_b256f);
        std.debug.assert(llm.resolveLinearKernel(.int8_b256f, .int8_scales, .bias_add, false).?.id == .int8_gemm_b256f_bias);
        std.debug.assert(llm.resolveLinearKernel(.int8_b256f, .none, .none, false).?.id == .int8_w8a16_b256f);
        std.debug.assert(llm.resolveLinearKernel(.hint4l_g16_h256, .int8_scales, .none, false).?.id == .int8_gemm_hint4l);
        std.debug.assert(llm.resolveLinearKernel(.hint4l_g16_h256, .int8_scales, .residual_add, false).?.id == .int8_gemm_hint4l_residual);
        std.debug.assert(llm.resolveLinearKernel(.hint4l_g16_h256, .none, .none, false).?.id == .int8_gemv_hint4l);
        std.debug.assert(llm.resolveLinearKernel(.hint4l_g16_h256, .none, .residual_add, false).?.id == .int8_gemv_hint4l_residual);
        // Unsupported compositions resolve to null at compile time.
        std.debug.assert(llm.resolveLinearKernel(.bf16_nn, .none, .residual_add, false) == null);
        std.debug.assert(llm.resolveLinearKernel(.bf16_nt, .none, .silu, false) == null);
        std.debug.assert(llm.resolveLinearKernel(.q4_g64_affine, .none, .bias_add, false) == null);
        std.debug.assert(llm.resolveLinearKernel(.bf16_nt, .rms_norm, .none, false) == null);
        std.debug.assert(llm.resolveLinearKernel(.int8_b256f, .int8_scales, .residual_add, false) == null);
        std.debug.assert(llm.resolveLinearKernel(.hint4l_g16_h256, .int8_scales, .bias_add, false) == null);
    }

    // 2. Every KGDAG linear kernel in KGDAG_LINEAR_KERNELS exists in metal_units.units with ABI slots.
    inline for (llm.KGDAG_LINEAR_KERNELS) |k| {
        const u = comptime mu.findGeneratedUnit(k.fn_name) orelse
            @compileError("missing generated metal_unit for KGDAG linear kernel: " ++ k.fn_name);
        try std.testing.expect(u.buffers.len >= 3);
        try std.testing.expect(u.params_buffer_index != null);
        try std.testing.expect(mu.expectsPrecompiled(u.source, u.modes[0]));
    }

    // 3. Headless dispatch & fail-closed refusal verification with mock Metal (NAX and non-NAX) + CUDA VTables.
    const Mock = struct {
        var next_buf_id: usize = 0x10000;
        var next_cmd_id: usize = 0x20000;
        var next_enc_id: usize = 0x30000;
        var buf_allocs: usize = 0;
        var compiled_names: [64][]const u8 = undefined;
        var compiled_len: usize = 0;
        var current_kernel: []const u8 = "";
        var dispatched: [64][]const u8 = undefined;
        var dispatched_len: usize = 0;
        var report_nax: bool = true;

        fn reset() void {
            buf_allocs = 0;
            current_kernel = "";
            dispatched_len = 0;
        }

        fn devInit(_: qs.backend.BackendConfig, info: *qs.DeviceInfo) qs.Error!*anyopaque {
            info.matrix_accel = if (report_nax) .apple_nax else .none;
            info.has_unified_memory = true;
            return @ptrFromInt(0x100);
        }
        fn noop1(_: *anyopaque) void {}
        fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x200);
        }
        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            buf_allocs += 1;
            next_buf_id += 0x10000;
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
            const name = fn_name_z[0..fn_name_z.len];
            for (compiled_names[0..compiled_len], 0..) |existing, i| {
                if (std.mem.eql(u8, existing, name)) {
                    return .{ .raw = @ptrFromInt(0x400 + i * 0x10), .max_threads_per_block = 512, .warp_size = 32, .static_tg_memory_bytes = 8192 };
                }
            }
            const idx = compiled_len;
            compiled_names[idx] = name;
            compiled_len += 1;
            return .{ .raw = @ptrFromInt(0x400 + idx * 0x10), .max_threads_per_block = 512, .warp_size = 32, .static_tg_memory_bytes = 8192 };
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

        fn makeVt(comptime kind: qs.BackendKind) qs.backend.VTable {
            return .{
                .kind = kind,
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
                .cmdBeginComputeConcurrent = null,
                .cmdAddCompletedHandler = cmdAddCompletedHandler,
                .cmdCommitAsync = cmdCommitAsync,
                .cmdWait = cmdWait,
                .cmdCommitAndWait = cmdCommitAndWait,
                .cmdRelease = noop1,
                ._raw_enc_vt = (&RawEncVt{
                    .encSetKernel = encSetKernel,
                    .encSetBuffer = encSetBuffer,
                    .encSetBuffers = encSetBuffers,
                    .encSetBytes = encSetBytes,
                    .encSetSharedMem = encSetShared,
                    .encBarrier = encBarrier,
                    .encLaunchBlocks = encLaunchBlocks,
                    .encLaunchThreads = encLaunchThreads,
                    .encReplayBatch = encReplayBatch,
                    .encEnd = noop1,
                }).erase(),
                .lastError = lastErr,
            };
        }

        const MockCtx = struct {
            facts: *qs.device_facts.DeviceFacts,
            ctx: qs.Context,

            fn deinit(self: *MockCtx) void {
                self.ctx.deinit();
                qs.device_facts.deinitForTest(self.facts);
            }
        };

        fn makeCtx(vt: *const qs.backend.VTable, kind: qs.BackendKind, has_nax: bool) !MockCtx {
            var prof: qs.quickdevice.DeviceProfile = .{};
            defer prof.deinit(std.testing.allocator);
            try prof.setField(std.testing.allocator, .page_size, 16384, .host);
            try prof.setField(std.testing.allocator, .max_buffer_bytes, 64 * 1024 * 1024, .host);
            try prof.setField(std.testing.allocator, .recommended_working_set_bytes, 128 * 1024 * 1024, .host);
            const facts = try qs.device_facts.initForTest(&prof);
            errdefer qs.device_facts.deinitForTest(facts);
            const dev: qs.Device = .{
                .vt = vt,
                .raw = @ptrFromInt(0x100),
                .info = .{
                    .backend = kind,
                    .matrix_accel = if (has_nax) .apple_nax else .none,
                    .has_unified_memory = true,
                },
                .env = try qs.config.snapshot(),
                .facts = facts,
            };
            const queue: qs.Stream = .{ .vt = vt, .raw = @ptrFromInt(0x200) };
            const hc = try qs.HoldContext.createForQueue(queue.raw, queue.vt.residencyAdd, queue.vt.residencyRemove, queue.vt.residencyCommit, try dev.ledger());
            return .{
                .facts = facts,
                .ctx = .{
                    .allocator = std.testing.allocator,
                    .dev = dev,
                    .queue = queue,
                    .queue_id = 1,
                    .pipelines = qs.PipelineCache.init(std.testing.allocator),
                    .wraps = qs.WrapCache.initWithVTableAndHoldContext(std.testing.allocator, vt, hc),
                    .hold_ctx = hc,
                },
            };
        }
    };

    const vt_metal = Mock.makeVt(.metal);
    const vt_cuda = Mock.makeVt(.cuda);

    // 3a. Live Metal+NAX dispatches exact KGDAG symbols for nax_bf16 and nax_int8, and refuses unsupported pairs with 0 dispatches and 0 scratch used.
    Mock.reset();
    var mctx = try Mock.makeCtx(&vt_metal, .metal, true);
    defer mctx.deinit();
    const ctx = &mctx.ctx;
    var arena = try ctx.createArena(16 * 1024 * 1024);
    defer arena.deinit();
    var weight_arena = try ctx.createArena(16 * 1024 * 1024);
    defer weight_arena.deinit();

    const x_bf = try weight_arena.allocTensor(&.{ 4, 256 }, .bfloat16);
    const x_big = try weight_arena.allocTensor(&.{ 32, 256 }, .bfloat16);
    const x_i8 = try weight_arena.allocTensor(&.{ 32, 256 }, .int8);
    const x_s = try weight_arena.allocTensor(&.{ 1, 32 }, .float32);
    const w_nt_t = try weight_arena.allocTensor(&.{ 64, 256 }, .bfloat16);
    const w_nn_t = try weight_arena.allocTensor(&.{ 256, 64 }, .bfloat16);
    const w_q4_c = try weight_arena.allocTensor(&.{ 64, 32 }, .uint32);
    const w_q4_s = try weight_arena.allocTensor(&.{ 64, 4 }, .bfloat16);
    const w_q4_b = try weight_arena.allocTensor(&.{ 64, 4 }, .bfloat16);
    const w_i8_q = try weight_arena.allocTensor(&.{ 64, 256 }, .int8);
    const w_i8_s = try weight_arena.allocTensor(&.{ 1, 64 }, .float32);
    const w_h4_p = try weight_arena.allocTensor(&.{ 64, 128 }, .uint8);
    const w_h4_m = try weight_arena.allocTensor(&.{ 64, 1 }, .uint64);
    const res_small = try weight_arena.allocTensor(&.{ 4, 64 }, .bfloat16);
    const res_big = try weight_arena.allocTensor(&.{ 32, 64 }, .bfloat16);
    const bias_t = try weight_arena.allocTensor(&.{64}, .bfloat16);

    const w_nt: llm.Weight = .{ .format = .bf16_nt, .weight = w_nt_t };
    const w_nn: llm.Weight = .{ .format = .bf16_nn, .weight = w_nn_t };
    const w_q4: llm.Weight = .{ .format = .q4_g64_affine, .weight = w_q4_c, .scales = w_q4_s, .biases = w_q4_b };
    const w_i8: llm.Weight = .{ .format = .int8_b256f, .weight = w_i8_q, .scales = w_i8_s };
    const w_h4: llm.Weight = .{ .format = .hint4l_g16_h256, .weight = w_h4_p, .mscales = w_h4_m, .scales = w_i8_s };

    {
        var step = try llm.Step.begin(ctx, &arena);
        defer step.deinit();
        const used0 = arena.used();
        // Refused combinations allocate ZERO scratch and emit ZERO dispatches.
        try std.testing.expectError(qs.Error.UnsupportedOperation, step.linear(x_bf, w_nt, .{ .prologue = .{ .rms_norm = .{ .eps = 1e-5 } } }));
        try std.testing.expectError(qs.Error.UnsupportedOperation, step.linear(x_bf, w_nt, .{ .prologue = .rms_norm }));
        try std.testing.expectError(qs.Error.UnsupportedOperation, step.linear(x_bf, w_nn, .{ .epilogue = .{ .residual_add = res_small } }));
        try std.testing.expectError(qs.Error.UnsupportedOperation, step.linear(x_bf, w_nt, .{ .epilogue = .silu }));
        try std.testing.expectError(qs.Error.UnsupportedOperation, step.linear(x_bf, w_q4, .{ .epilogue = .{ .bias_add = bias_t } }));
        try std.testing.expectError(qs.Error.UnsupportedOperation, step.linear(x_i8, w_i8, .{ .prologue = .{ .int8_scales = x_s }, .epilogue = .{ .residual_add = res_big } }));
        try std.testing.expectError(qs.Error.UnsupportedOperation, step.linear(x_i8, w_h4, .{ .prologue = .{ .int8_scales = x_s }, .epilogue = .{ .bias_add = bias_t } }));
        try std.testing.expectEqual(used0, arena.used());
        try std.testing.expectEqual(@as(usize, 0), Mock.dispatched_len);
        try std.testing.expectEqual(llm.FusionRefusalReason.no_prebuilt_kernel, step.fusionStats().last_refusal.?.reason);

        // Supported KGDAG compositions dispatch exact nax_bf16 and nax_int8 kernels.
        _ = try step.linear(x_bf, w_nt, .{ .epilogue = .{ .residual_add = res_small } });
        _ = try step.linear(x_big, w_nt, .{ .epilogue = .{ .residual_add = res_big } });
        _ = try step.linear(x_big, w_nt, .{ .epilogue = .{ .bias_add = bias_t } });
        _ = try step.linear(x_bf, w_q4, .{ .epilogue = .silu });
        _ = try step.linear(x_big, w_q4, .{ .epilogue = .{ .residual_add = res_big } });
        _ = try step.linear(x_i8, w_i8, .{ .prologue = .{ .int8_scales = x_s }, .epilogue = .{ .bias_add = bias_t } });
        _ = try step.linear(x_i8, w_h4, .{ .prologue = .{ .int8_scales = x_s }, .epilogue = .{ .residual_add = res_big } });
        _ = try step.linear(x_bf, w_h4, .{ .epilogue = .{ .residual_add = res_small } });
        try step.submit();
        _ = try step.wait();

        try std.testing.expectEqual(@as(usize, 8), Mock.dispatched_len);
        try std.testing.expectEqualStrings("qs_fus__nax_bf16_narrow_nt_residual_bf16", Mock.dispatched[0]);
        try std.testing.expectEqualStrings("qs_fus__nax_bf16_gemm_nt_residual_bf16", Mock.dispatched[1]);
        try std.testing.expectEqualStrings("qs_fus__nax_bf16_gemm_nt_bias_bf16", Mock.dispatched[2]);
        try std.testing.expectEqualStrings("qs_fus__nax_bf16_narrow_q4_g64_silu_bf16", Mock.dispatched[3]);
        try std.testing.expectEqualStrings("qs_fus__nax_bf16_gemm_q4_g64_residual_bf16", Mock.dispatched[4]);
        try std.testing.expectEqualStrings("qs_fus__nax_int8_gemm_b256f_bias_bf16", Mock.dispatched[5]);
        try std.testing.expectEqualStrings("qs_fus__nax_int8_gemm_hint4l_g16_residual_bf16", Mock.dispatched[6]);
        try std.testing.expectEqualStrings("qs_fus__nax_int8_gemv_hint4l_g16_m1_residual_bf16", Mock.dispatched[7]);
        try std.testing.expectEqual(@as(u32, 8), step.fusionStats().fusions_applied);
    }

    // 3b. Non-NAX Metal device and MathOrder.mlx refuse fused KGDAG linear with 0 dispatches & 0 scratch used.
    {
        qs.types.setMathOrder(.mlx);
        defer qs.types.setMathOrder(.fast_lossless);
        Mock.reset();
        var step_mlx = try llm.Step.begin(ctx, &arena);
        defer step_mlx.deinit();
        const used0 = arena.used();
        try std.testing.expectError(qs.Error.UnsupportedOperation, step_mlx.linear(x_bf, w_nt, .{ .epilogue = .{ .residual_add = res_small } }));
        try std.testing.expectEqual(used0, arena.used());
        try std.testing.expectEqual(@as(usize, 0), Mock.dispatched_len);
        try std.testing.expectEqual(llm.FusionRefusalReason.unsupported_math_order, step_mlx.fusionStats().last_refusal.?.reason);
    }
    {
        Mock.reset();
        var mctx_nonax = try Mock.makeCtx(&vt_metal, .metal, false);
        defer mctx_nonax.deinit();
        var arena_nonax = try mctx_nonax.ctx.createArena(1024 * 1024);
        defer arena_nonax.deinit();
        var step_nonax = try llm.Step.begin(&mctx_nonax.ctx, &arena_nonax);
        defer step_nonax.deinit();
        const used0 = arena_nonax.used();
        try std.testing.expectError(qs.Error.UnsupportedOperation, step_nonax.linear(x_bf, w_nt, .{ .epilogue = .{ .residual_add = res_small } }));
        try std.testing.expectEqual(used0, arena_nonax.used());
        try std.testing.expectEqual(@as(usize, 0), Mock.dispatched_len);
        try std.testing.expectEqual(llm.FusionRefusalReason.unsupported_backend, step_nonax.fusionStats().last_refusal.?.reason);
    }

    // 4. Unsupported operators refused BEFORE persistent state allocation (#111):
    //    - KvPool.init on CUDA refuses with 0 GPU buffer allocations and leaves ledger unbound.
    //    - Step.rmsNormResidual on CUDA and Metal .mlx refuses with 0 scratch bytes consumed.
    //    - preflight / preflightWithDeviceProfile refuses unsupported linear options & non-NAX profiles.
    {
        var mctx_cuda = try Mock.makeCtx(&vt_cuda, .cuda, false);
        defer mctx_cuda.deinit();
        var led_cuda = try quickcache.Ledger.init(std.testing.allocator, .{
            .max_slots = 2,
            .num_pages = 4,
            .page_size = 4,
            .bytes_per_page = 1024,
            .state_kinds = .attention_only,
            .enforce_owner_thread = true,
        });
        defer led_cuda.deinit();

        Mock.reset();
        try std.testing.expectError(qs.Error.UnsupportedOperation, quickllm.kv_pool.KvPool.init(std.testing.allocator, &mctx_cuda.ctx, &led_cuda, .{
            .num_layers = 2,
            .num_kv_heads = 2,
            .head_dim = 16,
        }));
        try std.testing.expectEqual(@as(usize, 0), Mock.buf_allocs);
        try led_cuda.checkBindPool(mctx_cuda.ctx.queueId(), led_cuda.config().bytes_per_page);
        try led_cuda.close();

        var arena_cuda = try mctx_cuda.ctx.createArena(65536);
        defer arena_cuda.deinit();
        var st_cuda = try llm.Step.begin(&mctx_cuda.ctx, &arena_cuda);
        defer st_cuda.deinit();
        const used_cuda = arena_cuda.used();
        try std.testing.expectError(qs.Error.UnsupportedOperation, st_cuda.rmsNormResidual(x_bf, x_bf, null, 1e-5));
        try std.testing.expectError(qs.Error.UnsupportedOperation, st_cuda.linear(x_bf, w_q4, .{}));
        try std.testing.expectEqual(used_cuda, arena_cuda.used());
    }

    // 5. Preflight refuses fused linear options when no device profile has been matched (`llm.preflight`),
    //    refuses bare `"nax"` and non-NAX profiles via `devmatch`, and admits only matching NAX feature sets.
    {
        const unmatched_err = llm.preflight(.metal, .fast_lossless, &.{
            .{ .layer = 0, .op = .linear, .weight_format = .bf16_nt, .linear_epilogue = .residual_add },
        }).?;
        try std.testing.expectEqual(@as(u32, 0), unmatched_err.layer);
        try std.testing.expectEqual(llm.PreflightReason.unsupported_op, unmatched_err.reason);

        const bad_pro = llm.preflight(.metal, .fast_lossless, &.{
            .{ .layer = 2, .op = .linear, .weight_format = .bf16_nt, .linear_prologue = .rms_norm },
        }).?;
        try std.testing.expectEqual(@as(u32, 2), bad_pro.layer);
        try std.testing.expectEqual(llm.PreflightReason.unsupported_op, bad_pro.reason);

        const bad_cuda = llm.preflight(.cuda, .fast_lossless, &.{
            .{ .layer = 0, .op = .linear, .weight_format = .bf16_nt, .linear_epilogue = .residual_add },
        }).?;
        try std.testing.expectEqual(llm.PreflightReason.unsupported_op, bad_cuda.reason);

        const reg = try qs.ext.Registry.create(std.testing.allocator);
        defer {
            _ = reg.shutdown() catch {};
            reg.deinit();
        }
        try llm.registerBuiltinKernels(reg);
        try reg.freeze();

        const qd_dm = qs.kernel_groups.devmatch;
        const apple9_feats = [_][]const u8{"simdgroup_matrix"};
        const bare_nax_feats = [_][]const u8{ "simdgroup_matrix", "nax" };
        const metal_eps = [_][]const u8{"metal"};

        const apple9_prof: qd_dm.DeviceProfile = .{
            .vendor = .apple,
            .arch = .arm64,
            .os = .macos,
            .gpu_family = "apple9",
            .endpoints = &metal_eps,
            .features = &apple9_feats,
        };
        const nonax_err = (try llm.preflightWithDeviceProfile(reg, &apple9_prof, .metal, .fast_lossless, &.{
            .{ .layer = 0, .op = .linear, .weight_format = .bf16_nt, .linear_epilogue = .residual_add },
        })).?;
        try std.testing.expectEqual(llm.PreflightReason.unsupported_op, nonax_err.reason);

        // Bare "nax" is not emitted by quickdevice probe and must NOT satisfy nax_bf16/nax_int8.
        const bare_nax_prof: qd_dm.DeviceProfile = .{
            .vendor = .apple,
            .arch = .arm64,
            .os = .macos,
            .gpu_family = "apple10",
            .endpoints = &metal_eps,
            .features = &bare_nax_feats,
        };
        const bare_err = (try llm.preflightWithDeviceProfile(reg, &bare_nax_prof, .metal, .fast_lossless, &.{
            .{ .layer = 0, .op = .linear, .weight_format = .bf16_nt, .linear_epilogue = .residual_add },
        })).?;
        try std.testing.expectEqual(llm.PreflightReason.unsupported_op, bare_err.reason);

        // User-declared (unprobed) nax_bf16 must fail closed via devmatch feature-origin attestation.
        var unattested_prof: qd_dm.DeviceProfile = .{};
        defer unattested_prof.deinit(std.testing.allocator);
        try unattested_prof.setField(std.testing.allocator, .vendor, .apple, .host);
        try unattested_prof.setField(std.testing.allocator, .arch, .arm64, .host);
        try unattested_prof.setField(std.testing.allocator, .os, .macos, .host);
        try unattested_prof.setField(std.testing.allocator, .gpu_family, "apple10", .metal);
        try unattested_prof.addEndpointWithOrigin(std.testing.allocator, "metal", .host);
        try unattested_prof.addFeatureWithOrigin(std.testing.allocator, "nax_bf16", .user);
        const unatt_err = (try llm.preflightWithDeviceProfile(reg, &unattested_prof, .metal, .fast_lossless, &.{
            .{ .layer = 0, .op = .linear, .weight_format = .bf16_nt, .linear_epilogue = .residual_add },
        })).?;
        try std.testing.expectEqual(llm.PreflightReason.unsupported_op, unatt_err.reason);

        // Probed profile with only nax_bf16 admits nax_bf16 kernels and refuses nax_int8 kernels.
        var bf16_only_prof: qd_dm.DeviceProfile = .{};
        defer bf16_only_prof.deinit(std.testing.allocator);
        try bf16_only_prof.setField(std.testing.allocator, .vendor, .apple, .host);
        try bf16_only_prof.setField(std.testing.allocator, .arch, .arm64, .host);
        try bf16_only_prof.setField(std.testing.allocator, .os, .macos, .host);
        try bf16_only_prof.setField(std.testing.allocator, .gpu_family, "apple10", .metal);
        try bf16_only_prof.addEndpointWithOrigin(std.testing.allocator, "metal", .host);
        try bf16_only_prof.addFeatureWithOrigin(std.testing.allocator, "simdgroup_matrix", .metal);
        try bf16_only_prof.addFeatureWithOrigin(std.testing.allocator, "nax_bf16", .metal);
        try std.testing.expect((try llm.preflightWithDeviceProfile(reg, &bf16_only_prof, .metal, .fast_lossless, &.{
            .{ .layer = 0, .op = .linear, .weight_format = .bf16_nt, .linear_epilogue = .residual_add },
        })) == null);
        const miss_i8 = (try llm.preflightWithDeviceProfile(reg, &bf16_only_prof, .metal, .fast_lossless, &.{
            .{ .layer = 1, .op = .linear, .dtype = .int8, .weight_format = .int8_b256f, .linear_prologue = .int8_scales, .linear_epilogue = .bias_add },
        })).?;
        try std.testing.expectEqual(llm.PreflightReason.unsupported_op, miss_i8.reason);

        // Full probed Apple10 NAX profile admits both nax_bf16 and nax_int8 under fast_lossless, and refuses MathOrder.mlx.
        var apple10_prof: qd_dm.DeviceProfile = .{};
        defer apple10_prof.deinit(std.testing.allocator);
        try apple10_prof.setField(std.testing.allocator, .vendor, .apple, .host);
        try apple10_prof.setField(std.testing.allocator, .arch, .arm64, .host);
        try apple10_prof.setField(std.testing.allocator, .os, .macos, .host);
        try apple10_prof.setField(std.testing.allocator, .gpu_family, "apple10", .metal);
        try apple10_prof.addEndpointWithOrigin(std.testing.allocator, "metal", .host);
        try apple10_prof.addFeatureWithOrigin(std.testing.allocator, "simdgroup_matrix", .metal);
        try apple10_prof.addFeatureWithOrigin(std.testing.allocator, "nax_bf16", .metal);
        try apple10_prof.addFeatureWithOrigin(std.testing.allocator, "nax_int8", .metal);
        try std.testing.expect((try llm.preflightWithDeviceProfile(reg, &apple10_prof, .metal, .fast_lossless, &.{
            .{ .layer = 0, .op = .linear, .weight_format = .bf16_nt, .linear_epilogue = .residual_add },
            .{ .layer = 1, .op = .linear, .dtype = .int8, .weight_format = .int8_b256f, .linear_prologue = .int8_scales, .linear_epilogue = .bias_add },
        })) == null);
        const bad_order = (try llm.preflightWithDeviceProfile(reg, &apple10_prof, .metal, .mlx, &.{
            .{ .layer = 0, .op = .linear, .weight_format = .bf16_nt, .linear_epilogue = .residual_add },
        })).?;
        try std.testing.expectEqual(llm.PreflightReason.unsupported_math_order, bad_order.reason);
    }

    // 6. Synthetic fixture recipe selection (non-shadowing paths): non-NAX profile selects
    //    `metal/fixture-generic`, while Apple10 NAX profile selects `metal/fixture-tuned` (`extends: fixture-generic`).
    {
        const qd = qs.quickdevice;
        const generic_yaml =
            \\recipe:
            \\  schema: 2
            \\  description: "Synthetic generic Metal fixture recipe"
            \\target:
            \\  vendor: apple
            \\  os: macos
            \\  arch: arm64
            \\  required_features: [simdgroup_matrix]
            \\serve:
            \\  engine_options:
            \\    step_fusion: false
            \\
        ;
        const tuned_yaml =
            \\recipe:
            \\  schema: 2
            \\  extends: fixture-generic
            \\  description: "Synthetic tuned Apple10 NAX fixture recipe"
            \\target:
            \\  vendor: apple
            \\  os: macos
            \\  arch: arm64
            \\  gpu_family: apple10
            \\  required_features: [metal4, nax_bf16, simdgroup_matrix]
            \\serve:
            \\  engine_options:
            \\    step_fusion: true
            \\
        ;
        const bufs = [_]qd.RecipeBuffer{
            .{ .path = "recipes/metal/fixture-generic.yaml", .bytes = generic_yaml },
            .{ .path = "recipes/metal/fixture-tuned.yaml", .bytes = tuned_yaml },
        };
        var set = try qd.recipes.loadRecipesWithBuffers(std.testing.allocator, std.testing.io, &bufs, &.{}, "serve", null);
        defer set.deinit(std.testing.allocator);

        var prof_a9: qd.DeviceProfile = .{};
        defer prof_a9.deinit(std.testing.allocator);
        try prof_a9.setField(std.testing.allocator, .vendor, .apple, .host);
        try prof_a9.setField(std.testing.allocator, .os, .macos, .host);
        try prof_a9.setField(std.testing.allocator, .arch, .arm64, .host);
        try prof_a9.setField(std.testing.allocator, .gpu_family, "apple9", .metal);
        try prof_a9.addEndpointWithOrigin(std.testing.allocator, "metal", .host);
        try prof_a9.addFeatureWithOrigin(std.testing.allocator, "simdgroup_matrix", .metal);

        var sel_diag: qd.SelectDiagnostic = .{};
        var sel_a9 = try qd.recipes.selectChain(std.testing.allocator, &set, &prof_a9, "metal", null, null, &sel_diag);
        defer sel_a9.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(usize, 1), sel_a9.chain.len);
        try std.testing.expectEqualStrings("metal/fixture-generic", set.recipes[sel_a9.chain[0]].name);

        var prof_a10: qd.DeviceProfile = .{};
        defer prof_a10.deinit(std.testing.allocator);
        try prof_a10.setField(std.testing.allocator, .vendor, .apple, .host);
        try prof_a10.setField(std.testing.allocator, .os, .macos, .host);
        try prof_a10.setField(std.testing.allocator, .arch, .arm64, .host);
        try prof_a10.setField(std.testing.allocator, .gpu_family, "apple10", .metal);
        try prof_a10.addEndpointWithOrigin(std.testing.allocator, "metal", .host);
        try prof_a10.addFeatureWithOrigin(std.testing.allocator, "simdgroup_matrix", .metal);
        try prof_a10.addFeatureWithOrigin(std.testing.allocator, "metal4", .metal);
        try prof_a10.addFeatureWithOrigin(std.testing.allocator, "nax_bf16", .metal);

        var sel_a10 = try qd.recipes.selectChain(std.testing.allocator, &set, &prof_a10, "metal", null, null, &sel_diag);
        defer sel_a10.deinit(std.testing.allocator);
        try std.testing.expectEqual(@as(usize, 2), sel_a10.chain.len);
        try std.testing.expectEqualStrings("metal/fixture-generic", set.recipes[sel_a10.chain[0]].name);
        try std.testing.expectEqualStrings("metal/fixture-tuned", set.recipes[sel_a10.chain[1]].name);
    }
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
            ._raw_enc_vt = (&RawEncVt{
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
            }).erase(),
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
        try expectMatchesFixture(alloc, "packages/quicksilver-core/fixtures/scheduler-traces/corrected.tsv", rec.buf.items);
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
        try expectMatchesFixture(alloc, "packages/quicksilver-core/fixtures/scheduler-traces/reset-recovery.tsv", rec.buf.items);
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
            ._raw_enc_vt = (&RawEncVt{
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
            }).erase(),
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
        try std.testing.expectEqual(@as(usize, 1), graph.cmdCount());

        // Replay into ended Encoder copy (unbaked AND baked) -> EncoderBeginFailed, 0 backend calls.
        var cb_rep = try qs.CommandBuffer.begin(stream, false);
        var enc_rep = try cb_rep.beginCompute();
        var enc_ended_copy = enc_rep;
        enc_rep.end();

        const before_unbaked = Counting.calls;
        try std.testing.expectError(qs.Error.EncoderBeginFailed, graph.replay(&enc_ended_copy, &.{}));
        try std.testing.expectEqual(before_unbaked, Counting.calls);

        try graph.bakeReplayBatch();
        try std.testing.expect(graph.isBaked());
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
            ._raw_enc_vt = (&RawEncVt{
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
            }).erase(),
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
        .capabilities = .{ .dtypes = qs.op_contract.DTypeSet.any, .math_orders_mask = 0xFF, .weight_formats_mask = 0, .state_modes_mask = 0xFF },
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
        .bundle = .{ .fn_name_z = "qs_plugin_rms_norm", .msl_source = "kernel void qs_plugin_rms_norm() {}", .math_mode = .fast },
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
            ._raw_enc_vt = qs.backend.stubVTable(.metal)._raw_enc_vt,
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

test "#409 step 1: K02 (llm.KV/appendKV) and K03 (ext.KvPool) deleted; K04 raw paged kernels removed from public API" {
    try std.testing.expect(!@hasDecl(quickllm.llm, "KV"));
    try std.testing.expect(!@hasDecl(quickllm.llm.Step, "appendKV"));
    try std.testing.expect(!@hasDecl(qs.ext, "kv_pool"));
    try std.testing.expect(!@hasDecl(qs.ext, "KvPool"));
    try std.testing.expect(!@hasDecl(qs.ext, "KvPoolConfig"));
    try std.testing.expect(!@hasDecl(ext_llm, "ropePagedKvAppend"));
    try std.testing.expect(!@hasDecl(ext_llm, "pagedGqaAttention"));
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

        try std.testing.expectEqual(@as(usize, 16), inner.bindingsMutForTest()[0].offset_or_len);
        try std.testing.expectEqual(@as(usize, 12), inner.bindingsMutForTest()[0].span_back);
        try std.testing.expectEqual(@as(usize, 16), inner.bindingsMutForTest()[0].span_len);

        // 5a. Outer buffer patch at rel_offset=32 (patch_id=4): combined offset_or_len == 48, span preserved!
        var outer_buf_graph = qs.ReplayGraph.init(std.testing.allocator);
        defer outer_buf_graph.deinit();
        var rec_out_buf: qs.Encoder = .{ .vt = &StubVt.vt, .raw = null };
        try rec_out_buf.attachRecorder(&outer_buf_graph);
        const outer_buf_pt = try (try (try qs.Tensor.initContiguous(buf_raw, 0, &backing, &.{32}, .float32)).withPatch(4)).advanceBytes(32);
        try inner.replay(&rec_out_buf, &.{outer_buf_pt});
        try std.testing.expectEqual(@as(usize, 1), outer_buf_graph.bindingsMutForTest().len);
        const ob = outer_buf_graph.bindingsMutForTest()[0];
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
        const oi = outer_inl_graph.bindingsMutForTest()[0];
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

test "RecurrentStateSlot: single copy callback idempotency, unbacked/offset guards, and unseeded accept refusal" {
    const a = std.testing.allocator;
    const RecurrentStateSlot = quickcache.RecurrentStateSlot;
    const StateBuffer = quickcache.StateBuffer;
    const unbacked: StateBuffer = .{ .nbytes = 64 };
    try std.testing.expectError(quickcache.Error.InvalidArgument, unbacked.validate());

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
    try std.testing.expectError(quickcache.Error.InvalidArgument, RecurrentStateSlot.init(a, &.{.{ sb_c, sb_p_bad }}));

    var slot = try RecurrentStateSlot.init(a, &.{.{ sb_c, sb_p_ok }});
    defer slot.deinit();
    try slot.beginRound(0, 1);
    try std.testing.expectError(quickcache.Error.InvalidState, slot.applyVerdict(0, 1, true));
    try slot.abortRound(0, 1);
    try std.testing.expect(!slot.hasAnyPendingRound());
}
