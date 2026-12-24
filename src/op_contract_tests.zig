// SPDX-License-Identifier: Apache-2.0
//! Headless contract tests for `op_contract` and contracted GPU operations using a
//! counting mock backend that records every compiled and bound pipeline name.

const std = @import("std");
const qs = @import("quicksilver");
const op_contract = @import("op_contract");

const Error = qs.Error;
const Tensor = qs.Tensor;
const DType = qs.DType;
const hal = qs.backend;

/// Counting mock HAL backend that records kernel compilations, bound pipeline names,
/// and dispatch counts across all backends without touching GPU hardware.
const CountingMock = struct {
    const MAX_KERNELS = 256;
    const MAX_BOUND = 64;
    const KERNEL_TAG_BASE: usize = 0x100000;

    var compile_calls: usize = 0;
    var last_compile_math_mode: ?qs.types.MathMode = null;
    var set_kernel_calls: usize = 0;
    var dispatch_calls: usize = 0;
    var mock_max_threads_per_block: u32 = 1024;
    var mock_cap_kernel_name: ?[]const u8 = null;
    var mock_cap_max_tg: u32 = 1024;
    var last_block_dims: [3]u32 = .{ 0, 0, 0 };
    var last_bytes_slot2: [64]u8 = @splat(0);
    var last_bytes_slot2_len: usize = 0;

    var kernel_names: [MAX_KERNELS][]const u8 = @splat("");
    var kernel_count: usize = 0;

    var bound_names: [MAX_BOUND][]const u8 = @splat("");
    var bound_count: usize = 0;

    var last_bound_name: []const u8 = "";
    var dispatched_names: [MAX_BOUND][]const u8 = @splat("");
    var dispatched_count: usize = 0;

    const MAX_SLOTS = 16;
    var bound_bufs: [MAX_SLOTS]?*anyopaque = @splat(null);
    var bound_buf_offsets: [MAX_SLOTS]usize = @splat(0);
    var next_buf_addr: usize = 0x3000_0000;
    var pending_cb_fn: ?hal.CmdCompletedFn = null;
    var pending_cb_ctx: ?*anyopaque = null;

    fn resetAll() void {
        compile_calls = 0;
        last_compile_math_mode = null;
        set_kernel_calls = 0;
        dispatch_calls = 0;
        mock_max_threads_per_block = 1024;
        mock_cap_kernel_name = null;
        mock_cap_max_tg = 1024;
        last_block_dims = .{ 0, 0, 0 };
        last_bytes_slot2 = @splat(0);
        last_bytes_slot2_len = 0;
        kernel_count = 0;
        bound_count = 0;
        last_bound_name = "";
        dispatched_count = 0;
        bound_bufs = @splat(null);
        bound_buf_offsets = @splat(0);
        next_buf_addr = 0x3000_0000;
        pending_cb_fn = null;
        pending_cb_ctx = null;
    }

    fn resetCounts() void {
        compile_calls = 0;
        last_compile_math_mode = null;
        set_kernel_calls = 0;
        dispatch_calls = 0;
        last_block_dims = .{ 0, 0, 0 };
        last_bytes_slot2 = @splat(0);
        last_bytes_slot2_len = 0;
        bound_count = 0;
        dispatched_count = 0;
        bound_bufs = @splat(null);
        bound_buf_offsets = @splat(0);
    }

    fn boundPipelines() []const []const u8 {
        return bound_names[0..bound_count];
    }

    fn dispatchedPipelines() []const []const u8 {
        return dispatched_names[0..dispatched_count];
    }

    fn deviceInitDefault(_: hal.BackendConfig, _: *hal.DeviceInfo) Error!*anyopaque {
        return @ptrFromInt(0x1000);
    }
    fn deviceRelease(_: *anyopaque) void {}
    fn streamCreate(_: *anyopaque) Error!*anyopaque {
        return @ptrFromInt(0x2000);
    }
    fn streamRelease(_: *anyopaque) void {}
    fn bufferAlloc(_: *anyopaque, len: usize, domain: hal.MemoryDomain) Error!hal.RawBuffer {
        const addr = next_buf_addr;
        next_buf_addr += std.mem.alignForward(usize, @max(len, 4096), 4096);
        return .{ .raw = @ptrFromInt(addr), .host_ptr = null, .len = len, .domain = domain };
    }
    fn bufferWrapHostNoCopy(_: *anyopaque, _: *anyopaque, _: usize) Error!*anyopaque {
        return @ptrFromInt(0x3100);
    }
    fn bufferRetain(buf: *anyopaque) ?*anyopaque {
        return buf;
    }
    fn bufferRelease(_: *anyopaque) void {}
    fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) Error!void {}
    fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) Error!void {}

    fn kernelCompile(
        dev: *anyopaque,
        lang: hal.KernelLanguage,
        src: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: qs.types.MathMode,
    ) Error!hal.CompiledKernel {
        _ = dev;
        _ = lang;
        _ = src;
        compile_calls += 1;
        last_compile_math_mode = math_mode;
        if (kernel_count >= MAX_KERNELS) return Error.OutOfMemory;
        const idx = kernel_count;
        kernel_names[idx] = fn_name_z;
        kernel_count += 1;
        const max_tg: u32 = if (mock_cap_kernel_name) |cap_nm|
            (if (std.mem.eql(u8, fn_name_z, cap_nm)) mock_cap_max_tg else mock_max_threads_per_block)
        else
            mock_max_threads_per_block;
        return .{
            .raw = @ptrFromInt(KERNEL_TAG_BASE + idx),
            .max_threads_per_block = max_tg,
            .warp_size = 32,
            .static_tg_memory_bytes = null,
            .written_slots = 0,
        };
    }

    fn kernelCompileFc(
        dev: *anyopaque,
        lang: hal.KernelLanguage,
        src: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: qs.types.MathMode,
        _: *const hal.FnConstants,
    ) Error!hal.CompiledKernel {
        return kernelCompile(dev, lang, src, fn_name_z, math_mode);
    }

    fn kernelRelease(_: *anyopaque) void {}
    fn eventCreate(_: *anyopaque) Error!*anyopaque {
        return @ptrFromInt(0x4000);
    }
    fn eventRelease(_: *anyopaque) void {}
    fn eventValue(_: *anyopaque) u64 {
        return 0;
    }
    fn eventSignalCpu(_: *anyopaque, _: u64) void {}
    fn cmdBegin(_: *anyopaque, _: bool) Error!*anyopaque {
        return @ptrFromInt(0x5000);
    }
    fn cmdWaitEvent(_: *anyopaque, _: *anyopaque, _: u64) Error!void {}
    fn cmdSignalEvent(_: *anyopaque, _: *anyopaque, _: u64) Error!void {}
    fn cmdBeginCompute(_: *anyopaque) Error!*anyopaque {
        return @ptrFromInt(0x6000);
    }

    fn encSetKernel(_: *anyopaque, kernel: *anyopaque) void {
        set_kernel_calls += 1;
        const addr = @intFromPtr(kernel);
        if (addr >= KERNEL_TAG_BASE) {
            const idx = addr - KERNEL_TAG_BASE;
            if (idx < kernel_count) {
                last_bound_name = kernel_names[idx];
                if (bound_count < MAX_BOUND) {
                    bound_names[bound_count] = kernel_names[idx];
                    bound_count += 1;
                }
            }
        }
    }

    fn encSetBuffer(_: *anyopaque, buf: *anyopaque, offset: usize, index: u32) void {
        if (index < MAX_SLOTS) {
            bound_bufs[index] = buf;
            bound_buf_offsets[index] = offset;
        }
    }
    fn encSetBytes(_: *anyopaque, ptr: *const anyopaque, len: usize, index: u32) void {
        if (index == 2 and len <= last_bytes_slot2.len) {
            const src: [*]const u8 = @ptrCast(ptr);
            @memcpy(last_bytes_slot2[0..len], src[0..len]);
            last_bytes_slot2_len = len;
        }
    }
    fn lastReduceParamsOp() u32 {
        std.debug.assert(last_bytes_slot2_len >= 16);
        return std.mem.readInt(u32, last_bytes_slot2[12..16], .little);
    }
    fn encSetSharedMem(_: *anyopaque, _: usize, _: u32) void {}
    fn encBarrier(_: *anyopaque) void {}
    fn encLaunchBlocks(_: *anyopaque, _: [3]u32, block_dims: [3]u32) void {
        if (dispatched_count < MAX_BOUND) {
            dispatched_names[dispatched_count] = last_bound_name;
            dispatched_count += 1;
        }
        last_block_dims = block_dims;
        dispatch_calls += 1;
    }
    fn encLaunchThreads(_: *anyopaque, _: [3]u32, _: [3]u32) void {
        if (dispatched_count < MAX_BOUND) {
            dispatched_names[dispatched_count] = last_bound_name;
            dispatched_count += 1;
        }
        dispatch_calls += 1;
    }
    fn encEnd(_: *anyopaque) void {}
    fn cmdCommitAsync(_: *anyopaque) Error!void {}
    fn cmdWait(_: *anyopaque, _: u64) Error!hal.Timing {
        return .{};
    }
    fn cmdAddCompletedHandler(_: *anyopaque, _: hal.CmdCompletedFn, _: ?*anyopaque) Error!void {
        return Error.UnsupportedOperation;
    }
    fn cmdCommitAndWait(_: *anyopaque, _: u64) Error!hal.Timing {
        return .{};
    }
    fn cmdRelease(_: *anyopaque) void {}
    fn lastError() []const u8 {
        return "";
    }

    fn makeVTable(kind: hal.BackendKind) hal.VTable {
        return .{
            .kind = kind,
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
            .kernelCompileFc = kernelCompileFc,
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
    }
};

fn makeBufTensor(buf_addr: usize, offset: usize, dims: []const i32, dtype: DType) Tensor {
    return Tensor.initContiguous(@ptrFromInt(buf_addr), offset, null, dims, dtype) catch unreachable;
}

fn makeStridedTensor(buf_addr: usize, offset: usize, dims: []const i32, strides: []const i64, dtype: DType) Tensor {
    var t = makeBufTensor(buf_addr, offset, dims, dtype);
    for (strides, 0..) |s, i| t.strides[i] = s;
    return t;
}

test "op_contract E01 (A5): rmsNormResidual refuses strided weight and forbidden aliases with zero dispatches" {
    CountingMock.resetAll();
    const vt = CountingMock.makeVTable(.metal);
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };
    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();

    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    const x = makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16);
    const residual = makeBufTensor(0x20000, 0, &.{ 2, 8 }, .bfloat16);
    const weight = makeBufTensor(0x30000, 0, &.{8}, .bfloat16);
    const x_out = makeBufTensor(0x40000, 0, &.{ 2, 8 }, .bfloat16);
    const normed = makeBufTensor(0x50000, 0, &.{ 2, 8 }, .bfloat16);

    // A5: strided weight (stride 2) must be refused before any dispatch.
    {
        CountingMock.resetCounts();
        const w_strided = makeStridedTensor(0x30000, 0, &.{8}, &.{2}, .bfloat16);
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, w_strided, x_out, normed, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Deliberate alias narrowing: x_out == residual, normed == x, normed == x_out, normed == residual,
    // x_out/normed overlapping weight, and partial overlap with x all refused with 0 dispatches.
    {
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, residual, normed, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out, x, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out, x_out, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out, residual, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        const x_out_on_w = makeBufTensor(0x30000, 0, &.{ 2, 8 }, .bfloat16);
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out_on_w, normed, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        const normed_on_w = makeBufTensor(0x30000, 0, &.{ 2, 8 }, .bfloat16);
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out, normed_on_w, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        const x_out_partial = makeBufTensor(0x10000, 2, &.{ 2, 8 }, .bfloat16);
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out_partial, normed, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Valid in-place x_out == x, read-only alias residual == x, optional weight == null (binds x at slot 2),
    // and disjoint slices of one backing buffer succeed.
    {
        CountingMock.resetCounts();
        try qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x, normed, 1e-5);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    }
    {
        // E01 residual == x: both are buffer_ro, so aliasing is accepted (kills buffer_ro -> buffer_rw mutant).
        CountingMock.resetCounts();
        try qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, x, weight, x_out, normed, 1e-5);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    }
    {
        // E01 optional weight = null: accepted under real contract and binds x at slot 2.
        CountingMock.resetCounts();
        const x_off = makeBufTensor(0x10000, 128, &.{ 2, 8 }, .bfloat16);
        try qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x_off, residual, null, x_out, normed, 1e-5);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try std.testing.expectEqual(x_off.mtlBuf(), CountingMock.bound_bufs[2]);
        try std.testing.expectEqual(@as(usize, 128), CountingMock.bound_buf_offsets[2]);
    }
    {
        CountingMock.resetCounts();
        const a0 = makeBufTensor(0x90000, 0, &.{ 2, 8 }, .bfloat16); // [0, 32)
        const a1 = makeBufTensor(0x90000, 32, &.{ 2, 8 }, .bfloat16); // [32, 64)
        const a2 = makeBufTensor(0x90000, 64, &.{8}, .bfloat16); // [64, 80)
        const a3 = makeBufTensor(0x90000, 80, &.{ 2, 8 }, .bfloat16); // [80, 112)
        const a4 = makeBufTensor(0x90000, 112, &.{ 2, 8 }, .bfloat16); // [112, 144)
        try qs.ext.llm.rmsNormResidual(dev, &cache, &enc, a0, a1, a2, a3, a4, 1e-5);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    }
}

test "op_contract E01 (A8 & single-clause table): every violated clause fails with typed error and zero dispatches" {
    CountingMock.resetAll();
    const vt = CountingMock.makeVTable(.metal);
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };
    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();

    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    const x = makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16);
    const residual = makeBufTensor(0x20000, 0, &.{ 2, 8 }, .bfloat16);
    const weight = makeBufTensor(0x30000, 0, &.{8}, .bfloat16);
    const x_out = makeBufTensor(0x40000, 0, &.{ 2, 8 }, .bfloat16);
    const normed = makeBufTensor(0x50000, 0, &.{ 2, 8 }, .bfloat16);

    // A8: weight extent `at_least` — 1 element short refused, larger accepted.
    {
        CountingMock.resetCounts();
        const w_short = makeBufTensor(0x30000, 0, &.{7}, .bfloat16);
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, w_short, x_out, normed, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        const w_larger = makeBufTensor(0x30000, 0, &.{12}, .bfloat16);
        try qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, w_larger, x_out, normed, 1e-5);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    }

    // Wrong dtype on each argument AND all-five-f32 (breaks DTypeSet only; dtype_as passes) -> InvalidDType, 0 dispatches.
    const x_f32 = makeBufTensor(0x10000, 0, &.{ 2, 8 }, .float32);
    const res_f32 = makeBufTensor(0x20000, 0, &.{ 2, 8 }, .float32);
    const w_f32 = makeBufTensor(0x30000, 0, &.{8}, .float32);
    const xo_f32 = makeBufTensor(0x40000, 0, &.{ 2, 8 }, .float32);
    const n_f32 = makeBufTensor(0x50000, 0, &.{ 2, 8 }, .float32);
    const dtype_cases = .{
        .{ x_f32, residual, @as(?Tensor, weight), x_out, normed },
        .{ x, res_f32, @as(?Tensor, weight), x_out, normed },
        .{ x, residual, @as(?Tensor, w_f32), x_out, normed },
        .{ x, residual, @as(?Tensor, weight), xo_f32, normed },
        .{ x, residual, @as(?Tensor, weight), x_out, n_f32 },
        .{ x_f32, res_f32, @as(?Tensor, w_f32), xo_f32, n_f32 },
    };
    inline for (dtype_cases) |c| {
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidDType, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, c[0], c[1], c[2], c[3], c[4], 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Step 4 only through `validate` with a dims fn that does NOT recheck computeSpan:
    // byte_offset overflow, negative-stride underflow, and elems > index_limit all fail in step 4 with 0 dispatches.
    {
        const S4Arg = enum(u8) { x = 0 };
        const S4Route = enum(u8) { metal = 0 };
        const s4Dims = struct {
            fn call(_: *const op_contract.Facts(S4Arg), _: void) op_contract.Error!op_contract.Need(S4Arg, void) {
                return .{ .dims = {}, .elems = .init(.{ .x = 1 }) };
            }
        }.call;
        const s4_contract: op_contract.OpContract(S4Arg, S4Route, void, void) = comptime .{
            .args = .init(.{
                .x = .{
                    .role = .buffer_ro,
                    .required = true,
                    .rank = op_contract.Rank.at_least_1,
                    .dtypes = op_contract.DTypeSet.only(.bfloat16),
                    .dtype_as = null,
                    .layout = .init(.{ .metal = .strided }),
                    .extent = .at_least,
                    .in_place_with = null,
                },
            }),
            .kernels = .init(.{ .metal = &.{"s4_kernel"} }),
            .dims = s4Dims,
        };
        const pso_s4 = try dev.compileKernel(.msl, "", "s4_kernel", .precise);
        const runS4 = struct {
            fn call(e: *qs.Encoder, pso: qs.Pipeline, t: Tensor) Error!void {
                const facts: op_contract.Facts(S4Arg) = .init(.{ .x = t.facts() });
                const v = try op_contract.validate(&s4_contract, .metal, &facts, {});
                const ticket = v.ticket();
                try e.bindPipeline(ticket, pso);
                try e.launchThreadgroups(ticket, .{ 1, 1, 1 }, .{ 1, 1, 1 });
            }
        }.call;

        // 1. byte_offset overflow past maxInt(u64)
        CountingMock.resetCounts();
        const t_off_ovf = makeStridedTensor(0x10000, std.math.maxInt(u64) - 2, &.{2}, &.{std.math.maxInt(i64)}, .bfloat16);
        try std.testing.expectError(Error.InvalidShape, runS4(&enc, pso_s4, t_off_ovf));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // 2. negative-stride span underflow below byte 0
        CountingMock.resetCounts();
        const t_neg_under = makeStridedTensor(0x10000, 4, &.{4}, &.{-1}, .bfloat16);
        try std.testing.expectError(Error.InvalidShape, runS4(&enc, pso_s4, t_neg_under));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // 3. element count > index_limit (2^32) with dims fn that never calls checkedElemCount
        CountingMock.resetCounts();
        const t_over_lim = makeBufTensor(0x10000, 0, &.{ 65536, 65536 }, .bfloat16);
        try std.testing.expectError(Error.InvalidShape, runS4(&enc, pso_s4, t_over_lim));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // Control: valid tensor passes validate and dispatches once.
        CountingMock.resetCounts();
        try runS4(&enc, pso_s4, x);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    }

    // Step 4 only (element count > index_limit, valid bf16/rank/layout) -> InvalidShape, 0 dispatches.
    {
        CountingMock.resetCounts();
        const big_x = makeBufTensor(0x10000, 0, &.{ 65536, 65536 }, .bfloat16);
        const big_res = makeBufTensor(0x20000, 0, &.{ 65536, 65536 }, .bfloat16);
        const big_w = makeBufTensor(0x30000, 0, &.{65536}, .bfloat16);
        const big_xo = makeBufTensor(0x40000, 0, &.{ 65536, 65536 }, .bfloat16);
        const big_n = makeBufTensor(0x50000, 0, &.{ 65536, 65536 }, .bfloat16);
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, big_x, big_res, big_w, big_xo, big_n, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Step 1 only on E01 contract (missing required `normed`) -> InvalidShape, 0 dispatches.
    {
        CountingMock.resetCounts();
        const missing_normed: op_contract.Facts(qs.ext.llm.RmsNormResidualArg) = .init(.{
            .x = x.facts(),
            .residual = residual.facts(),
            .weight = weight.facts(),
            .x_out = x_out.facts(),
            .normed = null,
        });
        try std.testing.expectError(Error.InvalidShape, op_contract.validate(&qs.ext.llm.rms_norm_residual_contract, .metal, &missing_normed, {}));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Only `dtype_as` violated (both args are inside DTypeSet.all_floats, but disagree) -> InvalidDType, 0 dispatches.
    {
        const PairArg = enum(u8) { src = 0, dst = 1 };
        const PairRoute = enum(u8) { metal = 0 };
        const pairDims = struct {
            fn call(f: *const op_contract.Facts(PairArg), _: void) op_contract.Error!op_contract.Need(PairArg, void) {
                const sf = f.get(.src) orelse return error.InvalidShape;
                const n = try op_contract.checkedElemCount(sf);
                return .{ .dims = {}, .elems = .init(.{ .src = n, .dst = n }) };
            }
        }.call;
        const pair_contract: op_contract.OpContract(PairArg, PairRoute, void, void) = comptime .{
            .args = .init(.{
                .src = .{
                    .role = .buffer_ro,
                    .required = true,
                    .rank = op_contract.Rank.at_least_1,
                    .dtypes = op_contract.DTypeSet.all_floats,
                    .dtype_as = null,
                    .layout = .init(.{ .metal = .row_contiguous }),
                    .extent = .exact,
                    .in_place_with = null,
                },
                .dst = .{
                    .role = .buffer_wo,
                    .required = true,
                    .rank = op_contract.Rank.at_least_1,
                    .dtypes = op_contract.DTypeSet.all_floats,
                    .dtype_as = @backingInt(PairArg.src),
                    .layout = .init(.{ .metal = .row_contiguous }),
                    .extent = .exact,
                    .in_place_with = null,
                },
            }),
            .kernels = .init(.{ .metal = &.{"pair_kernel"} }),
            .dims = pairDims,
        };
        CountingMock.resetCounts();
        const bad_pair: op_contract.Facts(PairArg) = .init(.{
            .src = x.facts(), // bfloat16 (in all_floats)
            .dst = n_f32.facts(), // float32 (also in all_floats, violates dtype_as only)
        });
        try std.testing.expectError(Error.InvalidDType, op_contract.validate(&pair_contract, .metal, &bad_pair, {}));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Rank 0 on x, H == 0, strided on each tensor, mismatched counts on exact args -> InvalidShape, 0 dispatches.
    const shape_cases = .{
        .{ makeBufTensor(0x10000, 0, &.{}, .bfloat16), residual, @as(?Tensor, weight), x_out, normed },
        .{ makeBufTensor(0x10000, 0, &.{ 2, 0 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 0 }, .bfloat16), @as(?Tensor, null), makeBufTensor(0x40000, 0, &.{ 2, 0 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 2, 0 }, .bfloat16) },
        .{ makeStridedTensor(0x10000, 0, &.{ 2, 8 }, &.{ 16, 1 }, .bfloat16), residual, @as(?Tensor, weight), x_out, normed },
        .{ x, makeStridedTensor(0x20000, 0, &.{ 2, 8 }, &.{ 16, 1 }, .bfloat16), @as(?Tensor, weight), x_out, normed },
        .{ x, residual, @as(?Tensor, weight), makeStridedTensor(0x40000, 0, &.{ 2, 8 }, &.{ 16, 1 }, .bfloat16), normed },
        .{ x, residual, @as(?Tensor, weight), x_out, makeStridedTensor(0x50000, 0, &.{ 2, 8 }, &.{ 16, 1 }, .bfloat16) },
        .{ x, makeBufTensor(0x20000, 0, &.{ 2, 7 }, .bfloat16), @as(?Tensor, weight), x_out, normed },
        .{ x, residual, @as(?Tensor, weight), makeBufTensor(0x40000, 0, &.{ 2, 9 }, .bfloat16), normed },
        .{ x, residual, @as(?Tensor, weight), x_out, makeBufTensor(0x50000, 0, &.{ 2, 7 }, .bfloat16) },
    };
    inline for (shape_cases) |c| {
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, c[0], c[1], c[2], c[3], c[4], 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // M == 0 (empty batch, H > 0) returns OK with 0 dispatches.
    {
        CountingMock.resetCounts();
        const z0 = makeBufTensor(0x10000, 0, &.{ 0, 8 }, .bfloat16);
        const z1 = makeBufTensor(0x20000, 0, &.{ 0, 8 }, .bfloat16);
        const z3 = makeBufTensor(0x40000, 0, &.{ 0, 8 }, .bfloat16);
        const z4 = makeBufTensor(0x50000, 0, &.{ 0, 8 }, .bfloat16);
        try qs.ext.llm.rmsNormResidual(dev, &cache, &enc, z0, z1, weight, z3, z4, 1e-5);
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Unsupported backends return UnsupportedOperation with 0 compiles and 0 dispatches.
    for ([_]hal.BackendKind{ .cuda, .hip, .rdna4_hsa }) |bk| {
        CountingMock.resetCounts();
        const bvt = CountingMock.makeVTable(bk);
        const bdev: qs.Device = .{ .vt = &bvt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
        try std.testing.expectError(Error.UnsupportedOperation, qs.ext.llm.rmsNormResidual(bdev, &cache, &enc, x, residual, weight, x_out, normed, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.compile_calls);
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
}

test "op_contract E01 route-to-kernel table: every route binds only a kernel listed for that route" {
    CountingMock.resetAll();
    const x = makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16);
    const residual = makeBufTensor(0x20000, 0, &.{ 2, 8 }, .bfloat16);
    const weight = makeBufTensor(0x30000, 0, &.{8}, .bfloat16);
    const x_out = makeBufTensor(0x40000, 0, &.{ 2, 8 }, .bfloat16);
    const normed = makeBufTensor(0x50000, 0, &.{ 2, 8 }, .bfloat16);

    for (std.enums.values(qs.ext.llm.RmsNormResidualRoute)) |route| {
        const bk: hal.BackendKind = switch (route) {
            .metal => .metal,
        };
        const vt = CountingMock.makeVTable(bk);
        const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
        const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };
        var cache = qs.PipelineCache.init(std.testing.allocator);
        defer cache.deinit();

        var cb = try qs.CommandBuffer.begin(stream, true);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();

        CountingMock.resetCounts();
        try qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out, normed, 1e-5);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);

        const bound = CountingMock.boundPipelines();
        try std.testing.expectEqual(@as(usize, 1), bound.len);
        const allowed = qs.ext.llm.rms_norm_residual_contract.kernels.get(route);
        var matched = false;
        for (allowed) |kname| {
            if (std.mem.eql(u8, bound[0], kname)) {
                matched = true;
                break;
            }
        }
        try std.testing.expect(matched);
    }
}

test "op_contract DispatchTicket: bindPipeline enforces route kernel IDs with zero vtable calls on refusal" {
    CountingMock.resetAll();
    const vt = CountingMock.makeVTable(.metal);
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };

    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    const Arg = enum(u8) { x = 0 };
    const RouteA = enum(u8) { fast = 0, fallback = 1 };
    const RouteB = enum(u8) { metal = 0 };
    const dimsFn = struct {
        fn call(f: *const op_contract.Facts(Arg), _: void) op_contract.Error!op_contract.Need(Arg, void) {
            const xf = f.get(.x) orelse return error.InvalidShape;
            return .{ .dims = {}, .elems = .init(.{ .x = try op_contract.checkedElemCount(xf) }) };
        }
    }.call;

    const contract_a: op_contract.OpContract(Arg, RouteA, void, void) = comptime .{
        .args = .init(.{
            .x = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.at_least_1,
                .dtypes = op_contract.DTypeSet.only(.bfloat16),
                .dtype_as = null,
                .layout = .init(.{ .fast = .row_contiguous, .fallback = .strided }),
                .extent = .exact,
                .in_place_with = null,
            },
        }),
        .kernels = .init(.{
            .fast = &.{ "op_a_fast_v0", "op_a_fast_v1" },
            .fallback = &.{"op_a_fallback"},
        }),
        .dims = dimsFn,
    };

    const contract_b: op_contract.OpContract(Arg, RouteB, void, void) = comptime .{
        .args = .init(.{
            .x = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.at_least_1,
                .dtypes = op_contract.DTypeSet.only(.bfloat16),
                .dtype_as = null,
                .layout = .init(.{ .metal = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
        }),
        .kernels = .init(.{ .metal = &.{"op_b_kernel"} }),
        .dims = dimsFn,
    };

    const pso_a_fast_0 = try dev.compileKernel(.msl, "", "op_a_fast_v0", .precise);
    const pso_a_fast_1 = try dev.compileKernel(.msl, "", "op_a_fast_v1", .precise);
    const pso_a_fallback = try dev.compileKernel(.msl, "", "op_a_fallback", .precise);
    const pso_b = try dev.compileKernel(.msl, "", "op_b_kernel", .precise);
    const pso_unlisted = try dev.compileKernel(.msl, "", "unlisted_kernel", .precise);
    const pso_zero_id: qs.Pipeline = .{
        .vt = &vt,
        .raw = @ptrFromInt(0x109999),
        .max_tg_threads = 1024,
        .simd_width = 32,
        .static_tg_memory_bytes = null,
        .math_mode = .precise,
    };

    const x = makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16);
    const facts: op_contract.Facts(Arg) = .init(.{ .x = x.facts() });

    const va_fast = try op_contract.validate(&contract_a, .fast, &facts, {});
    const va_fallback = try op_contract.validate(&contract_a, .fallback, &facts, {});
    const vb = try op_contract.validate(&contract_b, .metal, &facts, {});

    // 0. Launch with no bind since `beginCompute` must fail closed with 0 vtable calls.
    CountingMock.resetCounts();
    try std.testing.expectError(Error.UnvalidatedDispatch, enc.launchThreadgroups(va_fast.ticket(), .{ 1, 1, 1 }, .{ 16, 1, 1 }));
    try std.testing.expectError(Error.UnvalidatedDispatch, enc.launchThreads(va_fast.ticket(), .{ 16, 1, 1 }, .{ 16, 1, 1 }));
    try std.testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
    try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    // 1. Validated route refuses an unlisted kernel, another route's kernel, another op's kernel,
    //    and a default-initialized kernel_id=0 pipeline — with 0 encSetKernel and 0 dispatch calls.
    for ([_]qs.Pipeline{ pso_unlisted, pso_a_fallback, pso_b, pso_zero_id }) |bad_pso| {
        CountingMock.resetCounts();
        try std.testing.expectError(Error.UnvalidatedDispatch, enc.bindPipeline(va_fast.ticket(), bad_pso));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // 1b. Unticketed `setPipeline` followed by a ticketed launch with another route's validated
    //     ticket fails closed with 0 dispatch calls.
    CountingMock.resetCounts();
    enc.setPipeline(pso_b);
    try std.testing.expectEqual(@as(usize, 1), CountingMock.set_kernel_calls);
    try std.testing.expectError(Error.UnvalidatedDispatch, enc.launchThreadgroups(va_fast.ticket(), .{ 1, 1, 1 }, .{ 16, 1, 1 }));
    try std.testing.expectError(Error.UnvalidatedDispatch, enc.launchThreads(va_fast.ticket(), .{ 16, 1, 1 }, .{ 16, 1, 1 }));
    try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    // 1c. Previous ticketed bind followed by a different op's launch without re-binding fails closed
    //     with 0 dispatch calls.
    CountingMock.resetCounts();
    try enc.bindPipeline(va_fast.ticket(), pso_a_fast_0);
    try std.testing.expectEqual(@as(usize, 1), CountingMock.set_kernel_calls);
    try std.testing.expectError(Error.UnvalidatedDispatch, enc.launchThreadgroups(vb.ticket(), .{ 1, 1, 1 }, .{ 16, 1, 1 }));
    try std.testing.expectError(Error.UnvalidatedDispatch, enc.launchThreads(vb.ticket(), .{ 16, 1, 1 }, .{ 16, 1, 1 }));
    try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    // 2. Ticket from Op B cannot bind Op A's kernel.
    CountingMock.resetCounts();
    try std.testing.expectError(Error.UnvalidatedDispatch, enc.bindPipeline(vb.ticket(), pso_a_fast_0));
    try std.testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
    try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    // 3. Ticket from `.fallback` refuses `.fast` kernels and accepts `.fallback`.
    CountingMock.resetCounts();
    try std.testing.expectError(Error.UnvalidatedDispatch, enc.bindPipeline(va_fallback.ticket(), pso_a_fast_0));
    try std.testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
    try enc.bindPipeline(va_fallback.ticket(), pso_a_fallback);
    try enc.launchThreadgroups(va_fallback.ticket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });
    try std.testing.expectEqual(@as(usize, 1), CountingMock.set_kernel_calls);
    try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);

    // 4. Multi-kernel route accepts every listed variant and launches via ticketed methods.
    CountingMock.resetCounts();
    try enc.bindPipeline(va_fast.ticket(), pso_a_fast_0);
    try enc.launchThreads(va_fast.ticket(), .{ 16, 1, 1 }, .{ 16, 1, 1 });
    try enc.bindPipeline(va_fast.ticket(), pso_a_fast_1);
    try enc.launchThreadgroups(va_fast.ticket(), .{ 1, 1, 1 }, .{ 16, 1, 1 });
    try std.testing.expectEqual(@as(usize, 2), CountingMock.set_kernel_calls);
    try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);

    // 5. Test mint succeeds in test builds for any pipeline (including synthetic kernel_id=0).
    CountingMock.resetCounts();
    const tt = op_contract.mintTestTicket();
    try enc.bindPipeline(tt, pso_unlisted);
    try enc.launchThreads(tt, .{ 8, 1, 1 }, .{ 8, 1, 1 });
    try enc.bindPipeline(tt, pso_zero_id);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 8, 1, 1 });
    try std.testing.expectEqual(@as(usize, 2), CountingMock.set_kernel_calls);
    try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
}

test "op_contract: Tensor.facts() and llm.preflightOne index_limit integration" {
    const t_buf = makeBufTensor(0x12340, 64, &.{ 2, 4 }, .bfloat16);
    const f_buf = t_buf.facts();
    try std.testing.expectEqual(DType.bfloat16, f_buf.dtype);
    try std.testing.expectEqual(@as(u8, 2), f_buf.ndim);
    try std.testing.expectEqual(@as(usize, 0x12340), f_buf.buffer_id);
    try std.testing.expectEqual(@as(usize, 64), f_buf.byte_offset);
    try std.testing.expectEqual(@as(i32, 2), f_buf.shape[0]);
    try std.testing.expectEqual(@as(i32, 4), f_buf.shape[1]);
    try std.testing.expectEqual(@as(i64, 4), f_buf.strides[0]);
    try std.testing.expectEqual(@as(i64, 1), f_buf.strides[1]);

    var inline_data = [_]u16{ 0, 1, 2, 3 };
    const t_inline = try Tensor.initInline(&inline_data, &.{4}, .bfloat16);
    const f_inline = t_inline.facts();
    try std.testing.expectEqual(@intFromPtr(&inline_data), f_inline.buffer_id);
    try std.testing.expectEqual(@as(usize, 0), f_inline.byte_offset);

    const t_none = try Tensor.initContiguous(null, 0, null, &.{4}, .float32);
    try std.testing.expectEqual(@as(usize, 0), t_none.facts().buffer_id);

    // preflightOne uses op_contract.index_limit (2^32 - 1 accepted; 2^32 refused).
    const ok_req: qs.llm.Requirement = .{
        .layer = 0,
        .op = .rms_norm,
        .dtype = .bfloat16,
        .max_shape = try qs.llm.Shape.from(&.{ 65535, 65535 }),
    };
    try std.testing.expectEqual(@as(?qs.llm.PreflightError, null), qs.llm.preflight(.metal, .fast_lossless, &.{ok_req}));

    const over_req: qs.llm.Requirement = .{
        .layer = 0,
        .op = .rms_norm,
        .dtype = .bfloat16,
        .max_shape = try qs.llm.Shape.from(&.{ 65536, 65536 }),
    };
    const err = qs.llm.preflight(.metal, .fast_lossless, &.{over_req}) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(qs.llm.PreflightReason.shape_exceeds_limit, err.reason);
}

test "op_contract: Tensor.isRowContiguous agrees with op_contract.layoutOf across table" {
    const Case = struct {
        t: Tensor,
        expect_rc: bool,
    };

    var bad_neg = makeBufTensor(0x10000, 0, &.{ 2, 4 }, .bfloat16);
    bad_neg.shape[1] = -1;

    var bad_i64_ovf = makeBufTensor(0x10000, 0, &.{ 1, 1, 1, 1 }, .bfloat16);
    bad_i64_ovf.shape[0] = 2;
    bad_i64_ovf.shape[1] = 1 << 30;
    bad_i64_ovf.shape[2] = 1 << 30;
    bad_i64_ovf.shape[3] = 1 << 30;
    bad_i64_ovf.strides[0] = 0;
    bad_i64_ovf.strides[1] = @as(i64, 1) << 60;
    bad_i64_ovf.strides[2] = @as(i64, 1) << 30;
    bad_i64_ovf.strides[3] = 1;

    const cases = [_]Case{
        .{ .t = makeBufTensor(0x10000, 0, &.{}, .bfloat16), .expect_rc = true },
        .{ .t = makeBufTensor(0x10000, 0, &.{8}, .bfloat16), .expect_rc = true },
        .{ .t = makeBufTensor(0x10000, 0, &.{ 2, 4 }, .bfloat16), .expect_rc = true },
        .{ .t = makeStridedTensor(0x10000, 0, &.{ 2, 1, 4 }, &.{ 4, 999, 1 }, .bfloat16), .expect_rc = true },
        .{ .t = makeStridedTensor(0x10000, 0, &.{ 1, 4 }, &.{ 77, 1 }, .bfloat16), .expect_rc = true },
        .{ .t = makeStridedTensor(0x10000, 0, &.{ 2, 4 }, &.{ 8, 1 }, .bfloat16), .expect_rc = false },
        .{ .t = makeStridedTensor(0x10000, 0, &.{ 2, 4 }, &.{ 8, 2 }, .bfloat16), .expect_rc = false },
        .{ .t = makeStridedTensor(0x10000, 64, &.{ 2, 4 }, &.{ -4, 1 }, .bfloat16), .expect_rc = false },
        .{ .t = bad_neg, .expect_rc = false },
        .{ .t = bad_i64_ovf, .expect_rc = false },
    };

    for (cases) |c| {
        const from_layout = (op_contract.layoutOf(c.t.facts()) catch null) == .row_contiguous;
        try std.testing.expectEqual(c.expect_rc, from_layout);
        try std.testing.expectEqual(from_layout, c.t.isRowContiguous());
    }
}

test "op_contract T1R: ext/llm ops refuse invalid args, forbidden overlaps, and bad backends with zero dispatches" {
    CountingMock.resetAll();
    const vt = CountingMock.makeVTable(.metal);
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };
    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();

    const cuda_vt = CountingMock.makeVTable(.cuda);
    const cuda_dev: qs.Device = .{ .vt = &cuda_vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const hip_vt = CountingMock.makeVTable(.hip);
    const hip_dev: qs.Device = .{ .vt = &hip_vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };

    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    // 1. fusedGateUp / fusedSwiglu / fusedGeglu
    {
        const gu = makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16);
        const out = makeBufTensor(0x20000, 0, &.{ 2, 4 }, .bfloat16);
        const out_alias = makeBufTensor(0x10000, 0, &.{ 2, 4 }, .bfloat16);
        const gu_odd = makeBufTensor(0x10000, 0, &.{ 2, 7 }, .bfloat16);
        const gu_f32 = makeBufTensor(0x10000, 0, &.{ 2, 8 }, .float32);
        const gu_strided = makeStridedTensor(0x10000, 0, &.{ 2, 8 }, &.{ 16, 1 }, .bfloat16);

        // Fails on main: Metal fusedGateUp previously accepted overlapping gate_up/out.
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.fusedSwiglu(dev, &cache, &enc, gu, out_alias));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.fusedGeglu(dev, &cache, &enc, gu_odd, out));
        try std.testing.expectError(Error.InvalidDType, qs.ext.llm.fusedSwiglu(dev, &cache, &enc, gu_f32, out));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.fusedSwiglu(dev, &cache, &enc, gu_strided, out));
        try std.testing.expectError(Error.UnsupportedOperation, qs.ext.llm.fusedSwiglu(hip_dev, &cache, &enc, gu, out));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // CUDA route checks: unaligned byte_offset, overlapping output, inline tensor, and valid dispatch.
        const out_unaligned = makeBufTensor(0x20000, 1, &.{ 2, 4 }, .bfloat16);
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.fusedSwiglu(cuda_dev, &cache, &enc, gu, out_unaligned));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.fusedGeglu(cuda_dev, &cache, &enc, gu, out_alias));
        var inline_buf: [16]u16 = @splat(0);
        const gu_inline = try Tensor.initInline(&inline_buf, &.{ 2, 8 }, .bfloat16);
        try std.testing.expectError(Error.UnsupportedOperation, qs.ext.llm.fusedSwiglu(cuda_dev, &cache, &enc, gu_inline, out));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.ext.llm.fusedSwiglu(dev, &cache, &enc, gu, out);
        try qs.ext.llm.fusedGeglu(cuda_dev, &cache, &enc, gu, out);
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        try std.testing.expectEqualStrings("qs_llm_fused_gate_up_bf16", CountingMock.boundPipelines()[0]);
        try std.testing.expectEqualStrings("qs_llm_fused_gate_up_bf16", CountingMock.boundPipelines()[1]);
    }

    // 2. KvPool + Step pagedAppend, ropePagedAppend, and pagedAttention contracts
    {
        const alloc = std.testing.allocator;
        var prof: qs.quickdevice.DeviceProfile = .{};
        defer prof.deinit(alloc);
        try prof.setField(alloc, .os, .macos, .host);
        try prof.setField(alloc, .unified_memory, true, .host);
        try prof.setField(alloc, .page_size, 16384, .host);
        try prof.setField(alloc, .max_buffer_bytes, 64 * 1024 * 1024, .host);
        try prof.setField(alloc, .total_memory_bytes, 64 * 1024 * 1024, .host);
        try prof.setField(alloc, .recommended_working_set_bytes, 64 * 1024 * 1024, .host);
        const kv_facts = try qs.device_facts.initForTest(&prof);
        defer qs.device_facts.deinitForTest(kv_facts);

        var kv_vt = CountingMock.makeVTable(.metal);
        kv_vt.cmdAddCompletedHandler = struct {
            fn f(_: *anyopaque, cb_fn: hal.CmdCompletedFn, cb_ctx: ?*anyopaque) Error!void {
                CountingMock.pending_cb_fn = cb_fn;
                CountingMock.pending_cb_ctx = cb_ctx;
            }
        }.f;
        kv_vt.cmdCommitAsync = struct {
            fn f(_: *anyopaque) Error!void {
                if (CountingMock.pending_cb_fn) |cb_fn| {
                    const cb_ctx = CountingMock.pending_cb_ctx;
                    CountingMock.pending_cb_fn = null;
                    cb_fn(cb_ctx, 0);
                }
            }
        }.f;

        var kv_ctx = try qs.Context.initForTest(alloc, &kv_vt, kv_facts);
        defer kv_ctx.deinit();
        var kv_arena = try kv_ctx.createArena(65536);
        defer kv_arena.deinit();

        var ledger = try qs.kv.Ledger.init(alloc, .{
            .max_slots = 4,
            .num_pages = 4,
            .page_size = 4,
            .bytes_per_page = 1024,
            .state_kinds = .attention_only,
            .enforce_owner_thread = true,
        });
        defer ledger.deinit();
        var pool = try qs.kv.KvPool.init(alloc, &kv_ctx, &ledger, .{
            .num_layers = 1,
            .num_kv_heads = 1,
            .head_dim = 8,
        });
        defer pool.deinit();
        const seq = try pool.open();

        var qkv_buf = try kv_ctx.allocBuffer(2 * 32 * 2);
        defer qkv_buf.deinit();
        var qnw_buf = try kv_ctx.allocBuffer(8 * 2);
        defer qnw_buf.deinit();
        var knw_buf = try kv_ctx.allocBuffer(8 * 2);
        defer knw_buf.deinit();
        var pos_buf = try kv_ctx.allocBuffer(2 * 4);
        defer pos_buf.deinit();
        var k_in_buf = try kv_ctx.allocBuffer(2 * 1 * 8 * 2);
        defer k_in_buf.deinit();
        var v_in_buf = try kv_ctx.allocBuffer(2 * 1 * 8 * 2);
        defer v_in_buf.deinit();
        var q_attn_buf = try kv_ctx.allocBuffer(1 * 2 * 2 * 8 * 2);
        defer q_attn_buf.deinit();

        const qkv = try qkv_buf.asTensor(&.{ 2, 32 }, .bfloat16);
        const qnw = try qnw_buf.asTensor(&.{8}, .bfloat16);
        const knw = try knw_buf.asTensor(&.{8}, .bfloat16);
        const pos = try pos_buf.asTensor(&.{2}, .int32);
        const pos_strided = makeStridedTensor(0x13000, 0, &.{2}, &.{2}, .int32);
        const qnw_strided = makeStridedTensor(0x11000, 0, &.{8}, &.{2}, .bfloat16);
        const k_in = try k_in_buf.asTensor(&.{ 2, 1, 8 }, .bfloat16);
        const v_in = try v_in_buf.asTensor(&.{ 2, 1, 8 }, .bfloat16);
        const v_strided = makeStridedTensor(0x15000, 0, &.{ 2, 1, 8 }, &.{ 16, 16, 2 }, .bfloat16);
        const q_attn = try q_attn_buf.asTensor(&.{ 1, 2, 2, 8 }, .bfloat16);
        const rcfg: qs.kv.RopeAppendConfig = .{ .hq = 2, .rope_dims = 8 };
        const acfg: qs.kv.PagedAttentionConfig = .{ .scale = 0.25 };
        const toks2 = [_]i32{ 1, 2 };

        // Contract refusals on Step.ropePagedAppend (non-finite config, strided inputs, bad dtype, overflow hq).
        const rope_bad_cases = [_]struct {
            pos_t: Tensor,
            qnw_t: ?Tensor,
            knw_t: ?Tensor,
            cfg: qs.kv.RopeAppendConfig,
            want: Error,
        }{
            .{ .pos_t = pos_strided, .qnw_t = qnw, .knw_t = knw, .cfg = rcfg, .want = Error.InvalidShape },
            .{ .pos_t = pos, .qnw_t = qnw_strided, .knw_t = knw, .cfg = rcfg, .want = Error.InvalidShape },
            .{ .pos_t = pos, .qnw_t = qnw, .knw_t = knw, .cfg = .{ .hq = 2, .rope_dims = 8, .rope_theta = std.math.nan(f64) }, .want = Error.InvalidShape },
            .{ .pos_t = pos, .qnw_t = qnw, .knw_t = knw, .cfg = .{ .hq = 2, .rope_dims = 8, .rope_theta = std.math.inf(f64) }, .want = Error.InvalidShape },
            .{ .pos_t = pos, .qnw_t = qnw, .knw_t = knw, .cfg = .{ .hq = 2, .rope_dims = 8, .pos_scale = std.math.nan(f32) }, .want = Error.InvalidShape },
            .{ .pos_t = pos, .qnw_t = qnw, .knw_t = knw, .cfg = .{ .hq = 2, .rope_dims = 8, .eps = std.math.inf(f32) }, .want = Error.InvalidShape },
            .{ .pos_t = pos, .qnw_t = qnw, .knw_t = knw, .cfg = .{ .hq = std.math.maxInt(u32), .rope_dims = 8 }, .want = Error.InvalidShape },
            .{ .pos_t = makeBufTensor(0x13000, 0, &.{2}, .float32), .qnw_t = null, .knw_t = null, .cfg = rcfg, .want = Error.InvalidDType },
        };
        CountingMock.resetCounts();
        for (rope_bad_cases) |bc| {
            var st = try qs.llm.Step.begin(&kv_ctx, &kv_arena);
            defer st.deinit();
            const lease = try st.bindKv(&pool, &.{.{ .seq = seq, .append = 2, .tokens = &toks2 }}, .{});
            try std.testing.expectError(bc.want, st.ropePagedAppend(lease, 0, qkv, bc.qnw_t, bc.knw_t, bc.pos_t, bc.cfg));
            try st.finish();
        }
        // Contract refusals on Step.pagedAppend (strided v, dtype mismatch, shape mismatch).
        {
            var st = try qs.llm.Step.begin(&kv_ctx, &kv_arena);
            defer st.deinit();
            const lease = try st.bindKv(&pool, &.{.{ .seq = seq, .append = 2, .tokens = &toks2 }}, .{});
            try std.testing.expectError(Error.InvalidShape, st.pagedAppend(lease, 0, k_in, v_strided));
            try st.finish();
        }
        // Contract refusals on Step.pagedAttention (non-finite scale/softcap, negative softcap).
        for ([_]qs.kv.PagedAttentionConfig{
            .{ .scale = std.math.nan(f32) },
            .{ .scale = 0.25, .softcap = std.math.inf(f32) },
            .{ .scale = 0.25, .softcap = -1.0 },
        }) |bad_acfg| {
            var st = try qs.llm.Step.begin(&kv_ctx, &kv_arena);
            defer st.deinit();
            const lease = try st.bindKv(&pool, &.{.{ .seq = seq, .append = 2, .tokens = &toks2 }}, .{});
            try std.testing.expectError(Error.InvalidShape, st.pagedAttention(lease, 0, q_attn, bad_acfg));
            try st.finish();
        }
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // Valid dispatches through KvPool + Step emit exact single-owner kernels.
        CountingMock.resetCounts();
        {
            var st = try qs.llm.Step.begin(&kv_ctx, &kv_arena);
            defer st.deinit();
            const lease = try st.bindKv(&pool, &.{.{ .seq = seq, .append = 2, .tokens = &toks2 }}, .{});
            _ = try st.ropePagedAppend(lease, 0, qkv, qnw, knw, pos, rcfg);
            try st.pagedAppend(lease, 0, k_in, v_in);
            _ = try st.pagedAttention(lease, 0, q_attn, acfg);
            try st.submit();
            _ = try st.wait();
        }
        try std.testing.expectEqual(@as(usize, 3), CountingMock.dispatch_calls);
        try std.testing.expectEqualStrings("qs_llm_rope_paged_kv_bf16", CountingMock.boundPipelines()[0]);
        try std.testing.expectEqualStrings("qs_llm_paged_kv_append_bf16", CountingMock.boundPipelines()[1]);
        try std.testing.expectEqualStrings("qs_llm_paged_gqa_attn_bf16", CountingMock.boundPipelines()[2]);

        _ = try pool.end(seq, 0, null);
        try pool.close();
        try ledger.close();

        // CUDA backend refusal on Step.pagedAppend, Step.ropePagedAppend, and Step.pagedAttention (0 dispatches).
        var kv_cuda_vt = CountingMock.makeVTable(.cuda);
        var cuda_ctx = try qs.Context.initForTest(alloc, &kv_cuda_vt, kv_facts);
        defer cuda_ctx.deinit();
        var cuda_arena = try cuda_ctx.createArena(65536);
        defer cuda_arena.deinit();
        var cuda_ledger = try qs.kv.Ledger.init(alloc, .{
            .max_slots = 2,
            .num_pages = 4,
            .page_size = 4,
            .bytes_per_page = 1024,
            .state_kinds = .attention_only,
            .enforce_owner_thread = true,
        });
        defer cuda_ledger.deinit();
        var cuda_pool = try qs.kv.KvPool.init(alloc, &cuda_ctx, &cuda_ledger, .{
            .num_layers = 1,
            .num_kv_heads = 1,
            .head_dim = 8,
        });
        defer cuda_pool.deinit();
        const cuda_seq = try cuda_pool.open();

        var cuda_qkv_b = try cuda_ctx.allocBuffer(2 * 32 * 2);
        defer cuda_qkv_b.deinit();
        var cuda_pos_b = try cuda_ctx.allocBuffer(2 * 4);
        defer cuda_pos_b.deinit();
        var cuda_k_b = try cuda_ctx.allocBuffer(2 * 1 * 8 * 2);
        defer cuda_k_b.deinit();
        var cuda_v_b = try cuda_ctx.allocBuffer(2 * 1 * 8 * 2);
        defer cuda_v_b.deinit();
        var cuda_qa_b = try cuda_ctx.allocBuffer(1 * 2 * 2 * 8 * 2);
        defer cuda_qa_b.deinit();

        CountingMock.resetCounts();
        {
            var st = try qs.llm.Step.begin(&cuda_ctx, &cuda_arena);
            defer st.deinit();
            const lease = try st.bindKv(&cuda_pool, &.{.{ .seq = cuda_seq, .append = 2, .tokens = &toks2 }}, .{});
            try std.testing.expectError(Error.UnsupportedOperation, st.ropePagedAppend(lease, 0, try cuda_qkv_b.asTensor(&.{ 2, 32 }, .bfloat16), null, null, try cuda_pos_b.asTensor(&.{2}, .int32), rcfg));
            try std.testing.expectError(Error.UnsupportedOperation, st.pagedAppend(lease, 0, try cuda_k_b.asTensor(&.{ 2, 1, 8 }, .bfloat16), try cuda_v_b.asTensor(&.{ 2, 1, 8 }, .bfloat16)));
            try std.testing.expectError(Error.UnsupportedOperation, st.pagedAttention(lease, 0, try cuda_qa_b.asTensor(&.{ 1, 2, 2, 8 }, .bfloat16), acfg));
            try st.finish();
        }
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
        _ = try cuda_pool.end(cuda_seq, 0, null);
        try cuda_pool.close();
        try cuda_ledger.close();
    }

    // 4. moeRouteTopK
    {
        const cfg: qs.ext.llm.MoeRouteConfig = .{ .top_k = 2 };
        const logits = makeBufTensor(0x30000, 0, &.{ 2, 8 }, .bfloat16);
        const bias = makeBufTensor(0x31000, 0, &.{8}, .float32);
        const ids = makeBufTensor(0x32000, 0, &.{ 2, 2 }, .int32);
        const w_f32 = makeBufTensor(0x33000, 0, &.{ 2, 2 }, .float32);
        const w_bf16 = makeBufTensor(0x34000, 0, &.{ 2, 2 }, .bfloat16);
        const w_alias = makeBufTensor(0x32000, 0, &.{ 2, 2 }, .float32);

        // Fails on main: out_ids overlapping out_weights was not checked.
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.moeRouteTopK(dev, &cache, &enc, logits, bias, ids, w_alias, cfg));
        try std.testing.expectError(Error.InvalidDType, qs.ext.llm.moeRouteTopK(dev, &cache, &enc, logits, bias, ids, w_bf16, .{ .top_k = 2, .use_sigmoid = true }));
        try std.testing.expectError(Error.UnsupportedOperation, qs.ext.llm.moeRouteTopK(cuda_dev, &cache, &enc, logits, bias, ids, w_f32, cfg));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.ext.llm.moeRouteTopK(dev, &cache, &enc, logits, bias, ids, w_f32, cfg);
        try qs.ext.llm.moeRouteTopK(dev, &cache, &enc, logits, null, ids, w_bf16, cfg);
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        try std.testing.expectEqualStrings("qs_llm_moe_route_topk_bf16", CountingMock.boundPipelines()[0]);
        try std.testing.expectEqualStrings("qs_llm_moe_route_topk_bf16_out_bf16", CountingMock.boundPipelines()[1]);
    }

    // 5. greedyArgmax
    {
        const logits_bf = makeBufTensor(0x40000, 0, &.{ 2, 16 }, .bfloat16);
        const logits_f32 = makeBufTensor(0x41000, 0, &.{ 2, 16 }, .float32);
        const ids = makeBufTensor(0x42000, 0, &.{2}, .int32);
        const vals = makeBufTensor(0x43000, 0, &.{2}, .float32);
        const vals_alias = makeBufTensor(0x42000, 0, &.{2}, .float32);

        // Fails on main: out_ids overlapping out_vals was not checked.
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.greedyArgmax(dev, &cache, &enc, logits_bf, ids, vals_alias));
        try std.testing.expectError(Error.InvalidDType, qs.ext.llm.greedyArgmax(dev, &cache, &enc, makeBufTensor(0x40000, 0, &.{ 2, 16 }, .float16), ids, vals));
        try std.testing.expectError(Error.UnsupportedOperation, qs.ext.llm.greedyArgmax(cuda_dev, &cache, &enc, logits_bf, ids, vals));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.ext.llm.greedyArgmax(dev, &cache, &enc, logits_bf, ids, vals);
        try qs.ext.llm.greedyArgmax(dev, &cache, &enc, logits_f32, ids, vals);
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        try std.testing.expectEqualStrings("qs_llm_greedy_argmax_bf16", CountingMock.boundPipelines()[0]);
        try std.testing.expectEqualStrings("qs_llm_greedy_argmax_f32", CountingMock.boundPipelines()[1]);
    }

    // 6. gdnStep
    {
        const q = makeBufTensor(0x50000, 0, &.{ 1, 2, 8 }, .bfloat16);
        const k = makeBufTensor(0x51000, 0, &.{ 1, 2, 8 }, .bfloat16);
        const v = makeBufTensor(0x52000, 0, &.{ 1, 2, 4 }, .bfloat16);
        const decay = makeBufTensor(0x53000, 0, &.{ 1, 2 }, .float32);
        const beta = makeBufTensor(0x54000, 0, &.{ 1, 2 }, .float32);
        const state = makeBufTensor(0x55000, 0, &.{ 1, 2, 4, 8 }, .float32);
        const out = makeBufTensor(0x56000, 0, &.{ 1, 2, 4 }, .bfloat16);

        // Fails on main: strided decay and out == v overlap were not checked.
        const decay_strided = makeStridedTensor(0x53000, 0, &.{ 1, 2 }, &.{ 4, 2 }, .float32);
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.gdnStep(dev, &cache, &enc, q, k, v, decay_strided, beta, state, out));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.gdnStep(dev, &cache, &enc, q, k, v, decay, beta, state, v));
        try std.testing.expectError(Error.InvalidDType, qs.ext.llm.gdnStep(dev, &cache, &enc, q, k, v, decay, makeBufTensor(0x54000, 0, &.{ 1, 2 }, .bfloat16), state, out));
        try std.testing.expectError(Error.UnsupportedOperation, qs.ext.llm.gdnStep(cuda_dev, &cache, &enc, q, k, v, decay, beta, state, out));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.ext.llm.gdnStep(dev, &cache, &enc, q, k, v, decay, beta, state, out);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try std.testing.expectEqualStrings("qs_llm_gdn_step_bf16", CountingMock.boundPipelines()[0]);
    }

    // 7. dispatchGrouped
    {
        const x = makeBufTensor(0x60000, 0, &.{ 2, 64 }, .bfloat16);
        const w_bf = makeBufTensor(0x61000, 0, &.{ 4, 16, 64 }, .bfloat16);
        const w_q4 = makeBufTensor(0x62000, 0, &.{ 4, 16, 8 }, .uint32);
        const scales = makeBufTensor(0x63000, 0, &.{ 4, 16, 1 }, .bfloat16);
        const biases = makeBufTensor(0x64000, 0, &.{ 4, 16, 1 }, .bfloat16);
        const ids = makeBufTensor(0x65000, 0, &.{ 2, 2 }, .int32);
        const out = makeBufTensor(0x66000, 0, &.{ 2, 2, 16 }, .bfloat16);
        const out_alias = makeBufTensor(0x60000, 0, &.{ 2, 2, 16 }, .bfloat16);

        // Fails on main: dispatchGrouped had no validation on dtype, layout, shape, E > 0, x/ids dim match, or alias.
        const x_bad_m = makeBufTensor(0x60000, 0, &.{ 1, 64 }, .bfloat16);
        const x3_bad_m = makeBufTensor(0x60000, 0, &.{ 1, 2, 64 }, .bfloat16);
        const x3_bad_r = makeBufTensor(0x60000, 0, &.{ 2, 1, 64 }, .bfloat16);
        const out_bad_m = makeBufTensor(0x66000, 0, &.{ 1, 2, 16 }, .bfloat16);
        const w_zero_e = makeBufTensor(0x61000, 0, &.{ 0, 16, 64 }, .bfloat16);
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchGrouped(dev, &cache, &enc, x, .{ .format = .bf16_nt, .weight = w_bf }, ids, out_alias));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchGrouped(dev, &cache, &enc, x_bad_m, .{ .format = .bf16_nt, .weight = w_bf }, ids, out));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchGrouped(dev, &cache, &enc, x3_bad_m, .{ .format = .bf16_nt, .weight = w_bf }, ids, out));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchGrouped(dev, &cache, &enc, x3_bad_r, .{ .format = .bf16_nt, .weight = w_bf }, ids, out));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchGrouped(dev, &cache, &enc, x, .{ .format = .bf16_nt, .weight = w_bf }, ids, out_bad_m));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchGrouped(dev, &cache, &enc, x, .{ .format = .bf16_nt, .weight = w_zero_e }, ids, out));
        try std.testing.expectError(Error.InvalidDType, qs.ext.llm.dispatchGrouped(dev, &cache, &enc, makeBufTensor(0x60000, 0, &.{ 2, 64 }, .float32), .{ .format = .bf16_nt, .weight = w_bf }, ids, out));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchGrouped(dev, &cache, &enc, x, .{ .format = .q4_g64_affine, .weight = w_q4, .scales = null, .biases = biases }, ids, out));
        try std.testing.expectError(Error.UnsupportedOperation, qs.ext.llm.dispatchGrouped(cuda_dev, &cache, &enc, x, .{ .format = .bf16_nt, .weight = w_bf }, ids, out));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.ext.llm.dispatchGrouped(dev, &cache, &enc, x, .{ .format = .bf16_nt, .weight = w_bf }, ids, out);
        try qs.ext.llm.dispatchGrouped(dev, &cache, &enc, x, .{ .format = .q4_g64_affine, .weight = w_q4, .scales = scales, .biases = biases }, ids, out);
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        try std.testing.expectEqualStrings("qs_gather_mm_bf16", CountingMock.boundPipelines()[0]);
        try std.testing.expectEqualStrings("qs_gather_qmm_affine_bf16", CountingMock.boundPipelines()[1]);
    }

    // 8. dispatchCombine
    {
        const x = makeBufTensor(0x70000, 0, &.{ 2, 2, 16 }, .bfloat16);
        const w = makeBufTensor(0x71000, 0, &.{ 2, 2 }, .float32);
        const out = makeBufTensor(0x72000, 0, &.{ 2, 16 }, .bfloat16);
        const out_alias = makeBufTensor(0x70000, 0, &.{ 2, 16 }, .bfloat16);

        // Fails on main: dispatchCombine had no validation on dtype, shape, or alias.
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchCombine(dev, &cache, &enc, x, w, out_alias));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchCombine(dev, &cache, &enc, x, makeBufTensor(0x71000, 0, &.{ 1, 2 }, .float32), out));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchCombine(dev, &cache, &enc, x, makeBufTensor(0x71000, 0, &.{ 2, 3 }, .float32), out));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchCombine(dev, &cache, &enc, x, w, makeBufTensor(0x72000, 0, &.{ 1, 16 }, .bfloat16)));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchCombine(dev, &cache, &enc, x, w, makeBufTensor(0x72000, 0, &.{ 2, 8 }, .bfloat16)));
        try std.testing.expectError(Error.InvalidDType, qs.ext.llm.dispatchCombine(dev, &cache, &enc, x, makeBufTensor(0x71000, 0, &.{ 2, 2 }, .bfloat16), out));
        try std.testing.expectError(Error.UnsupportedOperation, qs.ext.llm.dispatchCombine(cuda_dev, &cache, &enc, x, w, out));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.ext.llm.dispatchCombine(dev, &cache, &enc, x, w, out);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try std.testing.expectEqualStrings("qs_llm_combine_bf16", CountingMock.boundPipelines()[0]);
    }

    // 9. ropePositions
    {
        const cfg: qs.ext.llm.RopePositionsConfig = .{ .dims = 8 };
        const x_bf = makeBufTensor(0x80000, 0, &.{ 1, 2, 3, 8 }, .bfloat16);
        const x_f32 = makeBufTensor(0x81000, 0, &.{ 1, 2, 3, 8 }, .float32);
        const pos = makeBufTensor(0x82000, 0, &.{ 1, 3 }, .int32);
        const out_bf = makeBufTensor(0x83000, 0, &.{ 1, 2, 3, 8 }, .bfloat16);
        const out_f32 = makeBufTensor(0x84000, 0, &.{ 1, 2, 3, 8 }, .float32);

        // Fails on main: partial out/x overlap and out/positions overlap were not checked.
        // Exact-same-view in-place (out == x) is explicitly allowed via in_place_with.
        const out_partial = makeBufTensor(0x80000, 2, &.{ 1, 2, 3, 8 }, .bfloat16);
        const out_on_pos = makeBufTensor(0x82000, 0, &.{ 1, 2, 3, 8 }, .bfloat16);
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.ropePositions(dev, &cache, &enc, x_bf, pos, out_partial, cfg));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.ropePositions(dev, &cache, &enc, x_bf, pos, out_on_pos, cfg));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.ropePositions(dev, &cache, &enc, x_bf, pos, out_bf, .{ .dims = 8, .base = std.math.nan(f32) }));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.ropePositions(dev, &cache, &enc, x_bf, pos, out_bf, .{ .dims = 8, .scale = std.math.inf(f32) }));
        try std.testing.expectError(Error.InvalidDType, qs.ext.llm.ropePositions(dev, &cache, &enc, x_bf, pos, out_f32, cfg));
        try std.testing.expectError(Error.UnsupportedOperation, qs.ext.llm.ropePositions(cuda_dev, &cache, &enc, x_bf, pos, out_bf, cfg));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.ext.llm.ropePositions(dev, &cache, &enc, x_bf, pos, x_bf, cfg);
        try qs.ext.llm.ropePositions(dev, &cache, &enc, x_bf, pos, out_bf, cfg);
        try qs.ext.llm.ropePositions(dev, &cache, &enc, x_f32, pos, out_f32, cfg);
        try std.testing.expectEqual(@as(usize, 3), CountingMock.dispatch_calls);
        try std.testing.expectEqual(@as(usize, 3), CountingMock.dispatchedPipelines().len);
        try std.testing.expectEqualStrings("qs_llm_rope_positions_bf16", CountingMock.dispatchedPipelines()[0]);
        try std.testing.expectEqualStrings("qs_llm_rope_positions_bf16", CountingMock.dispatchedPipelines()[1]);
        try std.testing.expectEqualStrings("qs_llm_rope_positions_f32", CountingMock.dispatchedPipelines()[2]);
        // Consecutive identical BF16 PSO binds are deduplicated.
        const rope_binds = CountingMock.boundPipelines();
        try std.testing.expectEqual(@as(usize, 2), rope_binds.len);
        try std.testing.expectEqualStrings("qs_llm_rope_positions_bf16", rope_binds[0]);
        try std.testing.expectEqualStrings("qs_llm_rope_positions_f32", rope_binds[1]);
    }

    // 10. denseGqaAttention
    {
        const cfg: qs.ext.llm.DenseAttnConfig = .{ .scale = 0.25 };
        const q = makeBufTensor(0x90000, 0, &.{ 1, 2, 2, 8 }, .bfloat16);
        const k = makeBufTensor(0x91000, 0, &.{ 1, 1, 4, 8 }, .bfloat16);
        const v = makeBufTensor(0x92000, 0, &.{ 1, 1, 4, 8 }, .bfloat16);
        const out = makeBufTensor(0x93000, 0, &.{ 1, 2, 2, 8 }, .bfloat16);

        // Fails on main: out == q overlap was not checked; also covers window rule and non-finite config.
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, q, cfg));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, out, .{ .scale = 0.25, .is_causal = false, .window_size = 2 }));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, out, .{ .scale = std.math.nan(f32) }));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, out, .{ .scale = 0.25, .softcap = std.math.inf(f32) }));
        try std.testing.expectError(Error.InvalidShape, qs.ext.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, out, .{ .scale = 0.25, .softcap = -1.0 }));
        try std.testing.expectError(Error.InvalidDType, qs.ext.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, makeBufTensor(0x93000, 0, &.{ 1, 2, 2, 8 }, .float32), cfg));
        try std.testing.expectError(Error.UnsupportedOperation, qs.ext.llm.denseGqaAttention(cuda_dev, &cache, &enc, q, k, v, out, cfg));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        const q_sq1 = makeBufTensor(0x90000, 0, &.{ 1, 2, 1, 8 }, .bfloat16);
        const out_sq1 = makeBufTensor(0x93000, 0, &.{ 1, 2, 1, 8 }, .bfloat16);
        CountingMock.resetCounts();
        try qs.ext.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, out, cfg);
        try qs.ext.llm.denseGqaAttention(dev, &cache, &enc, q_sq1, k, v, out_sq1, .{ .scale = 0.25, .is_causal = false, .window_size = 2 });
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatchedPipelines().len);
        try std.testing.expectEqualStrings("qs_llm_dense_gqa_attn_bf16", CountingMock.dispatchedPipelines()[0]);
        try std.testing.expectEqualStrings("qs_llm_dense_gqa_attn_bf16", CountingMock.dispatchedPipelines()[1]);
        const dense_binds = CountingMock.boundPipelines();
        try std.testing.expectEqual(@as(usize, 1), dense_binds.len);
        try std.testing.expectEqualStrings("qs_llm_dense_gqa_attn_bf16", dense_binds[0]);
    }
}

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
    const shape_infos = [_]qs.custom_kernel.ShapeInfo{.{}};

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
        const rms_facts: op_contract.Facts(qs.ext.llm.RmsNormResidualArg) = .init(.{
            .x = x_bf.facts(),
            .residual = res_bf.facts(),
            .weight = null,
            .x_out = xo_bf.facts(),
            .normed = no_bf.facts(),
        });
        const v_rms = try op_contract.validate(&qs.ext.llm.rms_norm_residual_contract, .metal, &rms_facts, {});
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
            qs.custom_kernel.dispatchPsoRw(dev, &cache, &enc, bad_pso, &shape_infos, &.{in0}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, 0.0),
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
            qs.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_no_refl, &shape_infos, &.{in0}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, 0.0),
        );
        try std.testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Invalid contract inputs: empty outputs, short shape_infos, zero grid, unsupported backend.
    CountingMock.resetCounts();
    try std.testing.expectError(
        Error.InvalidShape,
        qs.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{in0}, &.{}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null),
    );
    try std.testing.expectError(
        Error.InvalidShape,
        qs.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &.{}, &.{in0}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null),
    );
    try std.testing.expectError(
        Error.InvalidShape,
        qs.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{in0}, &.{out0}, .{ 0, 1, 1 }, .{ 16, 1, 1 }, null),
    );
    try std.testing.expectError(
        Error.UnsupportedOperation,
        qs.custom_kernel.dispatchPsoRw(cuda_dev, &cache, &enc, pso_ck, &shape_infos, &.{in0}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null),
    );
    try std.testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
    try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    // Valid custom_kernel pipeline succeeds via dispatchPsoRw and dispatch (or refuses live
    // caller-owned encoders under `-Dverify-readonly-inputs`, where recorder-only encoders work).
    if (comptime qs.custom_kernel.VERIFY_READONLY_INPUTS) {
        CountingMock.resetCounts();
        try std.testing.expectError(
            Error.UnsupportedOperation,
            qs.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{in0}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null),
        );
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    } else {
        CountingMock.resetCounts();
        try qs.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{in0}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null);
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

    if (comptime !qs.custom_kernel.VERIFY_READONLY_INPUTS) {
        const want_repeat_binds: usize = 0;
        CountingMock.resetCounts();
        try qs.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{big_in}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null);
        try std.testing.expectEqual(want_repeat_binds, CountingMock.set_kernel_calls);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);

        // Per-dimension boundary: maxInt(i32) (2^31 - 1) x 3 exceeds u32::max total elements but
        // every dimension fits in signed 32-bit `const constant int* <name>_shape`, so it succeeds.
        const max_i32_dim_in = makeBufTensor(0x30000, 0, &.{ std.math.maxInt(i32), 3 }, .uint8);
        CountingMock.resetCounts();
        try qs.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{max_i32_dim_in}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null);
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
        qs.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{bad_dim_in}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null),
    );
    try std.testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
    try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    const bad_big_in = try big_in.rebindBuffer(big_in.mtlBuf().?, null, std.math.maxInt(u64) - 16, big_in.owner);
    CountingMock.resetCounts();
    try std.testing.expectError(
        Error.InvalidShape,
        qs.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{bad_big_in}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null),
    );
    try std.testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
    try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    if (comptime !qs.custom_kernel.VERIFY_READONLY_INPUTS) {
        CountingMock.resetCounts();
        try qs.custom_kernel.dispatch(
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

test "op_contract T1R: ReplayGraph.replay dispatches threadgroups and threads via mintReplayTicket" {
    CountingMock.resetAll();
    const vt = CountingMock.makeVTable(.metal);
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };

    const pso_compiled = try dev.compileKernel(.msl, "", "replay_k0", .precise);
    const pso_synth: qs.Pipeline = .{
        .vt = &vt,
        .raw = @ptrFromInt(0x108888),
        .max_tg_threads = 1024,
        .simd_width = 32,
        .static_tg_memory_bytes = null,
        .math_mode = .precise,
    };

    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();

    const t0 = try qs.Tensor.initContiguous(@ptrFromInt(0x10000), 0, null, &.{4}, .float32);
    const t1 = try qs.Tensor.initContiguous(@ptrFromInt(0x20000), 0, null, &.{4}, .float32);

    var c0 = graph.beginCmd();
    try c0.bindTensor(0, t0);
    try c0.finish(pso_compiled, .{ 2, 1, 1 }, .{ 32, 1, 1 }, true, false);

    var c1 = graph.beginCmd();
    try c1.bindTensor(0, t1);
    try c1.finish(pso_synth, .{ 64, 1, 1 }, .{ 32, 1, 1 }, false, true);

    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    CountingMock.resetCounts();
    try graph.replay(&enc, &.{});
    try std.testing.expectEqual(@as(usize, 2), CountingMock.set_kernel_calls);
    try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
}

test "#225 Lane B (R01/R02): ReplayGraph.replay and replayWithMode refuse KV graphs with zero dispatches" {
    CountingMock.resetAll();
    const BatchSpy = struct {
        var calls: usize = 0;
        fn replayBatch(
            _: *anyopaque,
            _: [*]const hal.ReplayCmd,
            _: u32,
            _: [*]const hal.ReplayBind,
            _: u32,
            _: ?[*]const u8,
            _: usize,
            _: ?[*]const hal.ReplayPatchTensor,
            _: u32,
            _: u8,
        ) Error!void {
            calls += 1;
        }
    };
    BatchSpy.calls = 0;

    var vt = CountingMock.makeVTable(.metal);
    vt.encReplayBatch = BatchSpy.replayBatch;
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };

    const pso_normal = try dev.compileKernel(.msl, "", "replay_k0", .precise);
    const kv_names = [_][:0]const u8{
        "qs_llm_kv_cow_copy_bf16",
        "qs_llm_paged_kv_append_bf16",
        "qs_llm_rope_paged_kv_bf16",
        "qs_llm_paged_gqa_attn_bf16",
    };

    const t0 = try qs.Tensor.initContiguous(@ptrFromInt(0x10000), 0, null, &.{4}, .float32);
    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    for (kv_names) |kv_name| {
        const pso_kv = try dev.compileKernel(.msl, "", kv_name, .precise);

        var graph = qs.ReplayGraph.init(std.testing.allocator);
        defer graph.deinit();

        // Non-KV dispatch first, followed by a KV dispatch: refusal MUST happen before any dispatch.
        var c0 = graph.beginCmd();
        try c0.bindTensor(0, t0);
        try c0.finish(pso_normal, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false);
        try std.testing.expect(!graph.isKvGraph());

        var c1 = graph.beginCmd();
        try c1.bindTensor(0, t0);
        try c1.finish(pso_kv, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false);
        try std.testing.expect(graph.isKvGraph());

        // 1. Unbaked replay + all barrier modes refused with zero dispatches.
        CountingMock.resetCounts();
        BatchSpy.calls = 0;
        try std.testing.expectError(Error.UnsupportedOperation, graph.replay(&enc, &.{}));
        for ([_]qs.ReplayGraph.BarrierMode{ .scheduled, .none, .every_cmd }) |mode| {
            try std.testing.expectError(Error.UnsupportedOperation, graph.replayWithMode(&enc, &.{}, mode));
        }
        try std.testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
        try std.testing.expectEqual(@as(usize, 0), BatchSpy.calls);

        // 2. Baked fast path MUST also refuse with zero encReplayBatch calls.
        try graph.bakeReplayBatch();
        try std.testing.expect(graph.baked_valid);
        try std.testing.expectError(Error.UnsupportedOperation, graph.replay(&enc, &.{}));
        try std.testing.expectError(Error.UnsupportedOperation, graph.replayWithMode(&enc, &.{}, .none));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
        try std.testing.expectEqual(@as(usize, 0), BatchSpy.calls);

        // 3. Nested replay into a recorder-only encoder MUST refuse without appending commands.
        var outer = qs.ReplayGraph.init(std.testing.allocator);
        defer outer.deinit();
        var rec_enc: qs.Encoder = .{ .vt = &vt, .raw = null };
        try rec_enc.attachRecorder(&outer);
        try std.testing.expectError(Error.UnsupportedOperation, graph.replay(&rec_enc, &.{}));
        try std.testing.expectEqual(@as(usize, 0), outer.cmdCount());

        // 4. Direct cmds.append bypassing CmdBuilder.finish (has_kv_ops == false) is still caught.
        var manual = qs.ReplayGraph.init(std.testing.allocator);
        defer manual.deinit();
        try manual.cmds.append(std.testing.allocator, .{
            .pso = pso_kv,
            .binding_start = 0,
            .binding_count = 0,
            .barrier_before = false,
            .use_threadgroups = true,
            .grid = .{ 1, 1, 1 },
            .tg = .{ 32, 1, 1 },
        });
        try std.testing.expect(manual.isKvGraph());
        try std.testing.expectError(Error.UnsupportedOperation, manual.replay(&enc, &.{}));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // 5. Recorded via Encoder.attachRecorder: isKvGraph() is set and replay is refused with 0 dispatches.
        var recorded = qs.ReplayGraph.init(std.testing.allocator);
        defer recorded.deinit();
        var cap_enc: qs.Encoder = .{ .vt = &vt, .raw = null };
        try cap_enc.attachRecorder(&recorded);
        const rtick = op_contract.mintReplayTicket();
        try cap_enc.bindPipeline(rtick, pso_kv);
        try cap_enc.setTensorReadOnly(t0, 0);
        try cap_enc.launchThreadgroups(rtick, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        try std.testing.expect(recorded.isKvGraph());
        CountingMock.resetCounts();
        BatchSpy.calls = 0;
        try std.testing.expectError(Error.UnsupportedOperation, recorded.replay(&enc, &.{}));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
        try std.testing.expectEqual(@as(usize, 0), BatchSpy.calls);

        // 6. clear() resets KV status so subsequent non-KV graphs replay normally.
        graph.clear();
        try std.testing.expect(!graph.isKvGraph());
        var c2 = graph.beginCmd();
        try c2.bindTensor(0, t0);
        try c2.finish(pso_normal, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false);
        try std.testing.expect(!graph.isKvGraph());
        CountingMock.resetCounts();
        try graph.replay(&enc, &.{});
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    }
}

test "op_contract T1K: mlx_nax_sdpa route ticket enforces its kernel list and refuses unlisted pipelines with zero dispatches" {
    CountingMock.resetAll();
    const vt = CountingMock.makeVTable(.metal);
    const dev: qs.Device = .{
        .vt = &vt,
        .raw = @ptrFromInt(0x1000),
        .info = .{ .backend = .metal, .matrix_accel = .apple_nax },
        .env = try qs.config.snapshot(),
    };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };

    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();

    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    // 1. Validate `full_sdpa_nax_contract` and verify its ticket refuses unlisted pipelines with 0 calls.
    const q_t = makeBufTensor(0x100000, 0, &.{ 1, 16, 32, 64 }, .bfloat16);
    const k_t = makeBufTensor(0x200000, 0, &.{ 1, 2, 64, 64 }, .bfloat16);
    const v_t = makeBufTensor(0x300000, 0, &.{ 1, 2, 64, 64 }, .bfloat16);
    const o_t = makeBufTensor(0x400000, 0, &.{ 1, 16, 32, 64 }, .bfloat16);
    const facts: op_contract.Facts(qs.mlx_nax_sdpa.FullSdpaNaxArg) = .init(.{
        .q = q_t.facts(),
        .k = k_t.facts(),
        .v = v_t.facts(),
        .o = o_t.facts(),
    });
    const val = try op_contract.validate(&qs.mlx_nax_sdpa.full_sdpa_nax_contract, .metal_nax, &facts, 32);
    const sdpa_ticket = val.ticket();

    const pso_unlisted = try dev.compileKernel(.msl, "", "qs_mlx_attn_split_nax_bf16_d64", .precise);
    const pso_other = try dev.compileKernel(.msl, "", "qs_dense_sdpa_bf16", .precise);
    const pso_synth: qs.Pipeline = .{
        .vt = &vt,
        .raw = @ptrFromInt(0x109999),
        .max_tg_threads = 1024,
        .simd_width = 32,
        .static_tg_memory_bytes = null,
        .math_mode = .precise,
    };

    CountingMock.resetCounts();
    try std.testing.expectError(qs.Error.UnvalidatedDispatch, enc.bindPipeline(sdpa_ticket, pso_unlisted));
    try std.testing.expectError(qs.Error.UnvalidatedDispatch, enc.bindPipeline(sdpa_ticket, pso_other));
    try std.testing.expectError(qs.Error.UnvalidatedDispatch, enc.bindPipeline(sdpa_ticket, pso_synth));
    try std.testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
    try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    // 2. End-to-end headless dispatch of `fullSdpaMlxNaxWithOffset` (native) vs `mlx_abi.fullSdpaMlxNax`
    //    verifies native callers stay on `qs_mlx_attn_nax_*` while `mlx_abi` dispatches vendored `steel_attention_*`.
    CountingMock.resetCounts();
    const native_nax_cases = [_]struct { d: i32, name: []const u8 }{
        .{ .d = 64, .name = "qs_mlx_attn_nax_bf16_d64" },
        .{ .d = 128, .name = "qs_mlx_attn_nax_bf16_d128" },
        .{ .d = 256, .name = "qs_mlx_attn_nax_dsplit_bf16_d256" },
    };
    for (native_nax_cases) |cs| {
        const q = makeBufTensor(0x500000, 0, &.{ 1, 16, 32, cs.d }, .bfloat16);
        const k = makeBufTensor(0x600000, 0, &.{ 1, 2, 64, cs.d }, .bfloat16);
        const v = makeBufTensor(0x700000, 0, &.{ 1, 2, 64, cs.d }, .bfloat16);
        const o = makeBufTensor(0x800000, 0, &.{ 1, 16, 32, cs.d }, .bfloat16);
        try qs.mlx_nax_sdpa.fullSdpaMlxNaxWithOffset(dev, &cache, &enc, q, k, v, o, 0.125, true, 32, .fast_lossless);
    }
    try std.testing.expectEqual(@as(usize, 3), CountingMock.dispatch_calls);
    const native_dispatched = CountingMock.dispatchedPipelines();
    for (native_nax_cases, 0..) |cs, idx| {
        try std.testing.expectEqualStrings(cs.name, native_dispatched[idx]);
    }

    CountingMock.resetCounts();
    const stock_nax_cases = [_]struct { d: i32, name: []const u8 }{
        .{ .d = 64, .name = "steel_attention_bfloat16_bq64_bk32_bd64_bv64_wm4_wn1_maskbfloat16" },
        .{ .d = 96, .name = "steel_attention_bfloat16_bq64_bk32_bd96_bv96_wm4_wn1_maskbfloat16" },
        .{ .d = 128, .name = "steel_attention_bfloat16_bq64_bk32_bd128_bv128_wm4_wn1_maskbfloat16" },
        .{ .d = 256, .name = "steel_attention_dsplit_bfloat16_bq64_bk32_bd256_bv256_wm4_wn2_maskbfloat16" },
    };
    for (stock_nax_cases) |cs| {
        const q = makeBufTensor(0x500000, 0, &.{ 1, 16, 32, cs.d }, .bfloat16);
        const k = makeBufTensor(0x600000, 0, &.{ 1, 2, 64, cs.d }, .bfloat16);
        const v = makeBufTensor(0x700000, 0, &.{ 1, 2, 64, cs.d }, .bfloat16);
        const o = makeBufTensor(0x800000, 0, &.{ 1, 16, 32, cs.d }, .bfloat16);
        const sh: qs.mlx_sdpa_stock.StockSdpaShape = .{ .B = 1, .H = 16, .kvH = 2, .qL = 32, .kL = 64, .D = @intCast(cs.d), .V_D = @intCast(cs.d), .dtype = .bfloat16 };
        const p = qs.mlx_sdpa_stock.plan(dev.info, sh, .{ .is_causal = true, .force_fused = (cs.d == 256) });
        try std.testing.expectEqual(std.meta.Tag(qs.mlx_sdpa_stock.StockSdpaPlan).full_nax, std.meta.activeTag(p));
        try qs.mlx_sdpa_stock.dispatchFused(dev, &cache, &enc, p, q, k, v, o, 0.125, .{ .is_causal = true });
    }
    const stock_dispatched = CountingMock.dispatchedPipelines();
    try std.testing.expectEqual(@as(usize, stock_nax_cases.len), stock_dispatched.len);
    for (stock_nax_cases, 0..) |cs, idx| {
        try std.testing.expectEqualStrings(cs.name, stock_dispatched[idx]);
    }

    // 3. #1345 / #1302: Native `denseSdpaBf16`, `denseSdpaMlx2PassBf16`, and `ops.sdpa` stay strictly
    //    on native `qs_dense_sdpa_mlx_*`; `mlx_sdpa_stock.dispatchFused` dispatches vendored Stock MLX
    //    bf16 `sdpa_vector` single-pass, 2-pass (incl. _gqa and _tk1 fallback), and single-lookup PSO.
    {
        // Native callers stay strictly on native kernels.
        CountingMock.resetCounts();
        for ([_]i32{ 64, 96, 128, 256 }) |d| {
            const q = makeBufTensor(0x510000, 0, &.{ 1, 8, 2, d }, .bfloat16);
            const k = makeBufTensor(0x610000, 0, &.{ 1, 2, 67, d }, .bfloat16);
            const v = makeBufTensor(0x710000, 0, &.{ 1, 2, 67, d }, .bfloat16);
            const o = makeBufTensor(0x810000, 0, &.{ 1, 8, 2, d }, .bfloat16);
            try qs.ops.denseSdpaBf16(dev, &cache, &enc, q, k, v, o, 0.125, true, 65);
        }
        for (CountingMock.dispatchedPipelines()) |name| {
            try std.testing.expectEqualStrings("qs_dense_sdpa_mlx_bf16", name);
        }

        CountingMock.resetCounts();
        {
            const q = makeBufTensor(0x520000, 0, &.{ 1, 8, 2, 128 }, .bfloat16);
            const k = makeBufTensor(0x620000, 0, &.{ 1, 2, 4099, 128 }, .bfloat16);
            const v = makeBufTensor(0x720000, 0, &.{ 1, 2, 4099, 128 }, .bfloat16);
            const po = makeBufTensor(0x820000, 0, &.{ 8, 2, 64, 128 }, .bfloat16);
            const pm = makeBufTensor(0x920000, 0, &.{ 8, 2, 64 }, .float32);
            const pl = makeBufTensor(0xa20000, 0, &.{ 8, 2, 64 }, .float32);
            const o = makeBufTensor(0xb20000, 0, &.{ 1, 8, 2, 128 }, .bfloat16);
            try qs.ops.denseSdpaMlx2PassBf16(dev, &cache, &enc, q, k, v, po, pm, pl, o, 0.125, true, 4097, 64);
        }
        const nat_2p = CountingMock.dispatchedPipelines();
        try std.testing.expectEqual(@as(usize, 2), nat_2p.len);
        try std.testing.expectEqualStrings("qs_dense_sdpa_mlx_2pass_1_bf16", nat_2p[0]);
        try std.testing.expectEqualStrings("qs_dense_sdpa_mlx_2pass_2_bf16", nat_2p[1]);

        // Stock MLX single-pass vector (64, 96, 128, 256) via single-owner `mlx_sdpa_stock.dispatchFused`.
        CountingMock.resetCounts();
        const vec_cases = [_]struct { d: i32, name: []const u8 }{
            .{ .d = 64, .name = "sdpa_vector_bfloat16_t_64_64" },
            .{ .d = 96, .name = "sdpa_vector_bfloat16_t_96_96" },
            .{ .d = 128, .name = "sdpa_vector_bfloat16_t_128_128" },
            .{ .d = 256, .name = "sdpa_vector_bfloat16_t_256_256" },
        };
        for (vec_cases) |cs| {
            const q = makeBufTensor(0x510000, 0, &.{ 1, 8, 2, cs.d }, .bfloat16);
            const k = makeBufTensor(0x610000, 0, &.{ 1, 2, 67, cs.d }, .bfloat16);
            const v = makeBufTensor(0x710000, 0, &.{ 1, 2, 67, cs.d }, .bfloat16);
            const o = makeBufTensor(0x810000, 0, &.{ 1, 8, 2, cs.d }, .bfloat16);
            const sh: qs.mlx_sdpa_stock.StockSdpaShape = .{ .B = 1, .H = 8, .kvH = 2, .qL = 2, .kL = 67, .D = @intCast(cs.d), .V_D = @intCast(cs.d), .dtype = .bfloat16 };
            const p = qs.mlx_sdpa_stock.plan(dev.info, sh, .{ .is_causal = true });
            try std.testing.expectEqual(std.meta.Tag(qs.mlx_sdpa_stock.StockSdpaPlan).vector_1pass, std.meta.activeTag(p));
            try qs.mlx_sdpa_stock.dispatchFused(dev, &cache, &enc, p, q, k, v, o, 0.125, .{ .is_causal = true });
        }
        const vec_disp = CountingMock.dispatchedPipelines();
        try std.testing.expectEqual(@as(usize, vec_cases.len), vec_disp.len);
        for (vec_cases, 0..) |cs, idx| {
            try std.testing.expectEqualStrings(cs.name, vec_disp[idx]);
        }

        // Single-lookup contract (#1302 Condition 3): `resolveVector1PassPso` + `dispatchVector1PassWithPso`
        // performs exactly one compile/lookup per call (dispatch takes pre-resolved PSO, no PipelineCache).
        {
            var fresh_cache = qs.PipelineCache.init(std.testing.allocator);
            defer fresh_cache.deinit();
            CountingMock.resetCounts();
            const q = makeBufTensor(0x510000, 0, &.{ 1, 8, 1, 128 }, .bfloat16);
            const k = makeBufTensor(0x610000, 0, &.{ 1, 2, 67, 128 }, .bfloat16);
            const v = makeBufTensor(0x710000, 0, &.{ 1, 2, 67, 128 }, .bfloat16);
            const o = makeBufTensor(0x810000, 0, &.{ 1, 8, 1, 128 }, .bfloat16);
            const resolved = try qs.mlx_sdpa_stock.resolveVector1PassPso(dev, &fresh_cache, .bfloat16, 128, 128, false, false, false, false, -1, .mlx_abi);
            try std.testing.expect(resolved.fits_1024);
            try std.testing.expectEqual(@as(usize, 1), CountingMock.compile_calls);
            try qs.mlx_sdpa_stock.dispatchVector1PassWithPso(dev, &enc, resolved.pso, q, k, v, null, null, o, 0.125, .{});
            try std.testing.expectEqual(@as(usize, 1), CountingMock.compile_calls);
            try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
            try std.testing.expectEqualStrings("sdpa_vector_bfloat16_t_128_128", CountingMock.dispatchedPipelines()[0]);
        }

        // Stock MLX 2-pass head sizes 64, 96, 128, 256 + gqa8/gqa12/gqa16 (including SK=8191 vs 8192 boundary).
        CountingMock.resetCounts();
        const tp_cases = [_]struct { hq: i32, hkv: i32, sq: i32, sk: i32, d: i32, blocks: u32, use_gqa: bool, max_tg: u32, p1: []const u8, p2: []const u8 }{
            .{ .hq = 8, .hkv = 2, .sq = 2, .sk = 4099, .d = 64, .blocks = 64, .use_gqa = false, .max_tg = 1024, .p1 = "sdpa_vector_2pass_1_bfloat16_t_64_64", .p2 = "sdpa_vector_2pass_2_bfloat16_t_64" },
            .{ .hq = 8, .hkv = 2, .sq = 2, .sk = 4099, .d = 96, .blocks = 64, .use_gqa = false, .max_tg = 1024, .p1 = "sdpa_vector_2pass_1_bfloat16_t_96_96", .p2 = "sdpa_vector_2pass_2_bfloat16_t_96" },
            .{ .hq = 8, .hkv = 2, .sq = 1, .sk = 4099, .d = 128, .blocks = 64, .use_gqa = false, .max_tg = 1024, .p1 = "sdpa_vector_2pass_1_bfloat16_t_128_128", .p2 = "sdpa_vector_2pass_2_bfloat16_t_128" },
            .{ .hq = 8, .hkv = 2, .sq = 2, .sk = 4099, .d = 256, .blocks = 64, .use_gqa = false, .max_tg = 1024, .p1 = "sdpa_vector_2pass_1_bfloat16_t_256_256", .p2 = "sdpa_vector_2pass_2_bfloat16_t_256" },
            .{ .hq = 8, .hkv = 1, .sq = 1, .sk = 8191, .d = 128, .blocks = 64, .use_gqa = false, .max_tg = 1024, .p1 = "sdpa_vector_2pass_1_bfloat16_t_128_128", .p2 = "sdpa_vector_2pass_2_bfloat16_t_128" },
            .{ .hq = 8, .hkv = 1, .sq = 1, .sk = 8192, .d = 128, .blocks = 64, .use_gqa = true, .max_tg = 1024, .p1 = "sdpa_vector_2pass_1_gqa_8_bfloat16_t_128_128", .p2 = "sdpa_vector_2pass_2_bfloat16_t_128" },
            .{ .hq = 12, .hkv = 1, .sq = 1, .sk = 8195, .d = 128, .blocks = 64, .use_gqa = true, .max_tg = 1024, .p1 = "sdpa_vector_2pass_1_gqa_12_bfloat16_t_128_128", .p2 = "sdpa_vector_2pass_2_bfloat16_t_128" },
            .{ .hq = 16, .hkv = 1, .sq = 1, .sk = 8195, .d = 128, .blocks = 64, .use_gqa = true, .max_tg = 1024, .p1 = "sdpa_vector_2pass_1_gqa_16_bfloat16_t_128_128", .p2 = "sdpa_vector_2pass_2_bfloat16_t_128" },
        };
        for (tp_cases) |cs| {
            CountingMock.mock_max_threads_per_block = cs.max_tg;
            const q = makeBufTensor(0x520000, 0, &.{ 1, cs.hq, cs.sq, cs.d }, .bfloat16);
            const k = makeBufTensor(0x620000, 0, &.{ 1, cs.hkv, cs.sk, cs.d }, .bfloat16);
            const v = makeBufTensor(0x720000, 0, &.{ 1, cs.hkv, cs.sk, cs.d }, .bfloat16);
            const po = makeBufTensor(0x820000, 0, &.{ 1, cs.hq, cs.sq, @intCast(cs.blocks), cs.d }, .bfloat16);
            const pm = makeBufTensor(0x920000, 0, &.{ 1, cs.hq, cs.sq, @intCast(cs.blocks) }, .float32);
            const pl = makeBufTensor(0xa20000, 0, &.{ 1, cs.hq, cs.sq, @intCast(cs.blocks) }, .float32);
            const o = makeBufTensor(0xb20000, 0, &.{ 1, cs.hq, cs.sq, cs.d }, .bfloat16);
            const p: qs.mlx_sdpa_stock.StockSdpaPlan = .{ .vector_2pass = .{ .csl = cs.sq > 1, .blocks = cs.blocks, .use_gqa_p1 = cs.use_gqa } };
            try qs.mlx_sdpa_stock.dispatchFused(dev, &cache, &enc, p, q, k, v, o, 0.125, .{ .scratch = .{ po, pm, pl }, .is_causal = true });
        }
        const tp_disp = CountingMock.dispatchedPipelines();
        try std.testing.expectEqual(@as(usize, tp_cases.len * 2), tp_disp.len);
        for (tp_cases, 0..) |cs, idx| {
            try std.testing.expectEqualStrings(cs.p1, tp_disp[idx * 2]);
            try std.testing.expectEqualStrings(cs.p2, tp_disp[idx * 2 + 1]);
        }

        // D=256 _tk1 fallback when `sdpa_vector_2pass_1_bfloat16_t_256_256` reports max_tg < 32*gqa*SQ.
        {
            var tk1_cache = qs.PipelineCache.init(std.testing.allocator);
            defer tk1_cache.deinit();
            CountingMock.resetCounts();
            CountingMock.mock_cap_kernel_name = "sdpa_vector_2pass_1_bfloat16_t_256_256";
            CountingMock.mock_cap_max_tg = 512;
            defer {
                CountingMock.mock_cap_kernel_name = null;
                CountingMock.mock_cap_max_tg = 1024;
            }
            const q = makeBufTensor(0x520000, 0, &.{ 1, 16, 2, 256 }, .bfloat16);
            const k = makeBufTensor(0x620000, 0, &.{ 1, 1, 4099, 256 }, .bfloat16);
            const v = makeBufTensor(0x720000, 0, &.{ 1, 1, 4099, 256 }, .bfloat16);
            const po = makeBufTensor(0x820000, 0, &.{ 1, 16, 2, 64, 256 }, .bfloat16);
            const pm = makeBufTensor(0x920000, 0, &.{ 1, 16, 2, 64 }, .float32);
            const pl = makeBufTensor(0xa20000, 0, &.{ 1, 16, 2, 64 }, .float32);
            const o = makeBufTensor(0xb20000, 0, &.{ 1, 16, 2, 256 }, .bfloat16);
            const p: qs.mlx_sdpa_stock.StockSdpaPlan = .{ .vector_2pass = .{ .csl = true, .blocks = 64, .use_gqa_p1 = false } };
            try qs.mlx_sdpa_stock.dispatchFused(dev, &tk1_cache, &enc, p, q, k, v, o, 0.0625, .{ .scratch = .{ po, pm, pl }, .is_causal = true });
            const tk1_disp = CountingMock.dispatchedPipelines();
            try std.testing.expectEqual(@as(usize, 2), tk1_disp.len);
            try std.testing.expectEqualStrings("sdpa_vector_2pass_1_bfloat16_t_256_256_tk1", tk1_disp[0]);
            try std.testing.expectEqualStrings("sdpa_vector_2pass_2_bfloat16_t_256", tk1_disp[1]);
        }
    }
}

fn expectDispatchedInList(dispatched: []const []const u8, allowed: []const [:0]const u8) !void {
    try std.testing.expect(dispatched.len > 0);
    for (dispatched) |name| {
        var found = false;
        for (allowed) |k| {
            if (std.mem.eql(u8, name, k)) {
                found = true;
                break;
            }
        }
        try std.testing.expect(found);
    }
}

const expectAllInKernelList = expectDispatchedInList;

fn makeNamedNaxDev(vt: *const hal.VTable, dev_name: []const u8, supports_nax: bool) qs.Error!qs.Device {
    var info: hal.DeviceInfo = .{
        .backend = .metal,
        .matrix_accel = if (supports_nax) .apple_nax else .none,
    };
    const n = @min(dev_name.len, info.name_buf.len);
    @memcpy(info.name_buf[0..n], dev_name[0..n]);
    info.name_len = @intCast(n);
    return .{ .vt = vt, .raw = @ptrFromInt(0x1000), .info = info, .env = try qs.config.snapshot() };
}

test "op_contract GEMM/QMM: single-clause failures, strided refusals, at_least extents, raw-stride OOB, and zero dispatches" {
    CountingMock.resetAll();

    const vt = CountingMock.makeVTable(.metal);
    const dev_non_nax = try makeNamedNaxDev(&vt, "Apple M3", false);
    const dev_nax = try makeNamedNaxDev(&vt, "Apple M5 Ultra", true);
    const cuda_vt = CountingMock.makeVTable(.cuda);
    const cuda_dev: qs.Device = .{ .vt = &cuda_vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };

    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();

    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    // 1. bf16DotProductMlx: dtype, strided, K bounds, at_least extents, alias, backend.
    {
        const a = makeBufTensor(0x10000, 0, &.{64}, .bfloat16);
        const b = makeBufTensor(0x20000, 0, &.{64}, .bfloat16);
        const out = makeBufTensor(0x30000, 0, &.{1}, .bfloat16);
        const a_strided = makeStridedTensor(0x10000, 0, &.{64}, &.{2}, .bfloat16);
        const b_strided = makeStridedTensor(0x20000, 0, &.{64}, &.{2}, .bfloat16);
        const a_short = makeBufTensor(0x10000, 0, &.{63}, .bfloat16);
        const a_large = makeBufTensor(0x10000, 0, &.{96}, .bfloat16);
        const out_large = makeBufTensor(0x30000, 0, &.{4}, .bfloat16);

        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidDType, qs.ops.bf16DotProductMlx(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{64}, .float32), b, out, 64));
        try std.testing.expectError(Error.InvalidShape, qs.ops.bf16DotProductMlx(dev_non_nax, &cache, &enc, a_strided, b, out, 64));
        try std.testing.expectError(Error.InvalidShape, qs.ops.bf16DotProductMlx(dev_non_nax, &cache, &enc, a, b_strided, out, 64));
        try std.testing.expectError(Error.InvalidShape, qs.ops.bf16DotProductMlx(dev_non_nax, &cache, &enc, a, b, out, 0));
        try std.testing.expectError(Error.InvalidShape, qs.ops.bf16DotProductMlx(dev_non_nax, &cache, &enc, a_short, b, out, 64));
        try std.testing.expectError(Error.InvalidShape, qs.ops.bf16DotProductMlx(dev_non_nax, &cache, &enc, a, b, makeBufTensor(0x10000, 0, &.{1}, .bfloat16), 64));
        try std.testing.expectError(Error.UnsupportedOperation, qs.ops.bf16DotProductMlx(cuda_dev, &cache, &enc, a, b, out, 64));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // Larger at_least buffers accepted.
        CountingMock.resetCounts();
        try qs.ops.bf16DotProductMlx(dev_non_nax, &cache, &enc, a_large, b, out_large, 64);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try expectDispatchedInList(CountingMock.dispatchedPipelines(), qs.ops.bf16_dot_product_mlx_contract.kernels.get(.metal));
    }

    // 2. gemvWideBatchedMlx: dtype, canUse checks, ld < K, raw-stride OOB, alias, batch==0.
    {
        const a = makeBufTensor(0x10000, 0, &.{ 2, 64 }, .bfloat16);
        const b = makeBufTensor(0x20000, 0, &.{ 8, 64 }, .bfloat16);
        const out = makeBufTensor(0x30000, 0, &.{ 2, 8 }, .bfloat16);
        const a_unaligned = makeBufTensor(0x10000, 2, &.{ 2, 64 }, .bfloat16);
        const a_bad_inner = makeStridedTensor(0x10000, 0, &.{ 2, 64 }, &.{ 128, 2 }, .bfloat16);

        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidDType, qs.ops.gemvWideBatchedMlx(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 64 }, .float16), b, out, 1, 2, 8, 64, 64, 64, 0, 0, 0));
        try std.testing.expectError(Error.InvalidShape, qs.ops.gemvWideBatchedMlx(dev_non_nax, &cache, &enc, a_unaligned, b, out, 1, 2, 8, 64, 64, 64, 0, 0, 0));
        try std.testing.expectError(Error.InvalidShape, qs.ops.gemvWideBatchedMlx(dev_non_nax, &cache, &enc, a, b, out, 1, 2, 8, 64, 60, 64, 0, 0, 0));
        try std.testing.expectError(Error.InvalidShape, qs.ops.gemvWideBatchedMlx(dev_non_nax, &cache, &enc, a, b, out, 2, 2, 8, 64, 64, 64, 1024, 0, 16));
        try std.testing.expectError(Error.InvalidShape, qs.ops.gemvWideBatchedMlx(dev_non_nax, &cache, &enc, a_bad_inner, b, out, 1, 2, 8, 64, 64, 64, 0, 0, 0));
        try std.testing.expectError(Error.InvalidShape, qs.ops.gemvWideBatchedMlx(dev_non_nax, &cache, &enc, a, b, makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16), 1, 2, 8, 64, 64, 64, 0, 0, 0));
        try std.testing.expectError(Error.UnsupportedOperation, qs.ops.gemvWideBatchedMlx(cuda_dev, &cache, &enc, a, b, out, 1, 2, 8, 64, 64, 64, 0, 0, 0));
        // batch == 0 returns cleanly with 0 dispatches.
        try qs.ops.gemvWideBatchedMlx(dev_non_nax, &cache, &enc, a, b, out, 0, 2, 8, 64, 64, 64, 0, 0, 0);
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // Valid broadcast batch_stride == 0 and strided transposed b succeed.
        const b_trans = makeStridedTensor(0x20000, 0, &.{ 64, 8 }, &.{ 1, 64 }, .bfloat16);
        const out_b2 = makeBufTensor(0x30000, 0, &.{ 2, 2, 8 }, .bfloat16);
        CountingMock.resetCounts();
        try qs.ops.gemvWideBatchedMlx(dev_non_nax, &cache, &enc, a, b_trans, out_b2, 2, 2, 8, 64, 64, 64, 0, 0, 16);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try expectDispatchedInList(CountingMock.dispatchedPipelines(), qs.ops.gemv_wide_batched_mlx_contract.kernels.get(.metal));
    }

    // 3. bf16GemvMlx: dtype, ld < cols, OOB mat_ld / batch_stride, non-unit vec inner stride, alias.
    {
        const mat = makeBufTensor(0x10000, 0, &.{ 8, 64 }, .bfloat16);
        const vec = makeBufTensor(0x20000, 0, &.{ 1, 64 }, .bfloat16);
        const out = makeBufTensor(0x30000, 0, &.{ 1, 8 }, .bfloat16);
        const vec_bad_inner = makeStridedTensor(0x20000, 0, &.{ 1, 64 }, &.{ 128, 2 }, .bfloat16);

        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidDType, qs.ops.bf16GemvMlx(dev_non_nax, &cache, &enc, mat, makeBufTensor(0x20000, 0, &.{ 1, 64 }, .float32), out, 1, 64, 8, 64, 0, 0, 0, false));
        try std.testing.expectError(Error.InvalidShape, qs.ops.bf16GemvMlx(dev_non_nax, &cache, &enc, mat, vec, out, 1, 64, 8, 32, 0, 0, 0, false));
        try std.testing.expectError(Error.InvalidShape, qs.ops.bf16GemvMlx(dev_non_nax, &cache, &enc, mat, vec, out, 1, 64, 8, 256, 0, 0, 0, false));
        try std.testing.expectError(Error.InvalidShape, qs.ops.bf16GemvMlx(dev_non_nax, &cache, &enc, mat, vec, out, 2, 64, 8, 64, 512, 0, 8, false));
        try std.testing.expectError(Error.InvalidShape, qs.ops.bf16GemvMlx(dev_non_nax, &cache, &enc, mat, vec_bad_inner, out, 1, 64, 8, 64, 0, 0, 0, false));
        try std.testing.expectError(Error.InvalidShape, qs.ops.bf16GemvMlx(dev_non_nax, &cache, &enc, mat, vec, makeBufTensor(0x20000, 0, &.{ 1, 8 }, .bfloat16), 1, 64, 8, 64, 0, 0, 0, false));
        try std.testing.expectError(Error.UnsupportedOperation, qs.ops.bf16GemvMlx(cuda_dev, &cache, &enc, mat, vec, out, 1, 64, 8, 64, 0, 0, 0, false));
        try qs.ops.bf16GemvMlx(dev_non_nax, &cache, &enc, mat, vec, out, 0, 64, 8, 64, 0, 0, 0, false);
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // Both routes dispatch kernels listed in contract.
        const mat_t = makeBufTensor(0x10000, 0, &.{ 64, 8 }, .bfloat16);
        CountingMock.resetCounts();
        try qs.ops.bf16GemvMlx(dev_non_nax, &cache, &enc, mat, vec, out, 1, 64, 8, 64, 0, 0, 0, false);
        try expectDispatchedInList(CountingMock.dispatchedPipelines(), qs.ops.bf16_gemv_mlx_contract.kernels.get(.metal_no_trans));
        CountingMock.resetCounts();
        try qs.ops.bf16GemvMlx(dev_non_nax, &cache, &enc, mat_t, vec, out, 1, 64, 8, 8, 0, 0, 0, true);
        try expectDispatchedInList(CountingMock.dispatchedPipelines(), qs.ops.bf16_gemv_mlx_contract.kernels.get(.metal_trans));
    }

    // 4. bf16GemmNt & bf16GemmNn (+ matmul wrappers): single-clause failures + strided on both math orders + at_least extents.
    {
        const x = makeBufTensor(0x10000, 0, &.{ 2, 64 }, .bfloat16);
        const w_nt = makeBufTensor(0x20000, 0, &.{ 8, 64 }, .bfloat16);
        const w_nn = makeBufTensor(0x20000, 0, &.{ 64, 8 }, .bfloat16);
        const y = makeBufTensor(0x30000, 0, &.{ 2, 8 }, .bfloat16);
        const y_short = makeBufTensor(0x30000, 0, &.{15}, .bfloat16);
        const y_large = makeBufTensor(0x30000, 0, &.{32}, .bfloat16);
        const x_strided = makeStridedTensor(0x10000, 0, &.{ 2, 64 }, &.{ 128, 1 }, .bfloat16);
        const w_nt_strided = makeStridedTensor(0x20000, 0, &.{ 8, 64 }, &.{ 128, 1 }, .bfloat16);
        const w_nn_strided = makeStridedTensor(0x20000, 0, &.{ 64, 8 }, &.{ 16, 1 }, .bfloat16);
        const y_strided = makeStridedTensor(0x30000, 0, &.{ 2, 8 }, &.{ 16, 1 }, .bfloat16);

        for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
            CountingMock.resetCounts();
            try std.testing.expectError(Error.InvalidDType, qs.ops.bf16GemmNt(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 64 }, .float32), w_nt, y, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.bf16GemmNt(dev_non_nax, &cache, &enc, x_strided, w_nt, y, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.bf16GemmNt(dev_non_nax, &cache, &enc, x, w_nt_strided, y, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.bf16GemmNt(dev_non_nax, &cache, &enc, x, w_nt, y_strided, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.bf16GemmNt(dev_non_nax, &cache, &enc, x, w_nt, y_short, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.bf16GemmNt(dev_non_nax, &cache, &enc, x, w_nt, makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16), ord));
            try std.testing.expectError(Error.UnsupportedOperation, qs.ops.bf16GemmNt(cuda_dev, &cache, &enc, x, w_nt, y, ord));

            try std.testing.expectError(Error.InvalidDType, qs.ops.bf16GemmNn(dev_non_nax, &cache, &enc, x, makeBufTensor(0x20000, 0, &.{ 64, 8 }, .float32), y, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.bf16GemmNn(dev_non_nax, &cache, &enc, x_strided, w_nn, y, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.bf16GemmNn(dev_non_nax, &cache, &enc, x, w_nn_strided, y, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.bf16GemmNn(dev_non_nax, &cache, &enc, x, w_nn, y_strided, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.bf16GemmNn(dev_non_nax, &cache, &enc, x, w_nn, y_short, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.bf16GemmNn(dev_non_nax, &cache, &enc, x, w_nn, makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16), ord));
            try std.testing.expectError(Error.UnsupportedOperation, qs.ops.bf16GemmNn(cuda_dev, &cache, &enc, x, w_nn, y, ord));

            try std.testing.expectError(Error.InvalidShape, qs.ops.matmul(dev_non_nax, &cache, &enc, x_strided, w_nt, y, true, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.matmul(dev_non_nax, &cache, &enc, x_strided, w_nn, y, false, ord));
            try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

            // Larger at_least output accepted.
            CountingMock.resetCounts();
            try qs.ops.matmulBf16NT(dev_non_nax, &cache, &enc, x, w_nt, y_large, ord);
            try qs.ops.matmulBf16NN(dev_non_nax, &cache, &enc, x, w_nn, y_large, ord);
            try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        }
    }

    // 5. q4G64GemmWithScratch & q2G64GemmWithScratch + ext.llm.quantLinear: single-clause failures + at_least extents.
    {
        const x = makeBufTensor(0x10000, 0, &.{ 2, 64 }, .bfloat16);
        const w_q4 = makeBufTensor(0x20000, 0, &.{ 8, 8 }, .uint32);
        const w_q2 = makeBufTensor(0x21000, 0, &.{ 8, 4 }, .uint32);
        const scales = makeBufTensor(0x30000, 0, &.{ 8, 1 }, .bfloat16);
        const biases = makeBufTensor(0x40000, 0, &.{ 8, 1 }, .bfloat16);
        const y = makeBufTensor(0x50000, 0, &.{ 2, 8 }, .bfloat16);
        const x_strided = makeStridedTensor(0x10000, 0, &.{ 2, 64 }, &.{ 128, 1 }, .bfloat16);
        const s_short = makeBufTensor(0x30000, 0, &.{7}, .bfloat16);
        const s_large = makeBufTensor(0x30000, 0, &.{16}, .bfloat16);
        const y_short = makeBufTensor(0x50000, 0, &.{15}, .bfloat16);

        for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
            CountingMock.resetCounts();
            try std.testing.expectError(Error.InvalidDType, qs.ops.q4G64Gemm(dev_non_nax, &cache, &enc, x, makeBufTensor(0x20000, 0, &.{ 8, 8 }, .bfloat16), scales, biases, y, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.q4G64Gemm(dev_non_nax, &cache, &enc, x_strided, w_q4, scales, biases, y, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.q4G64Gemm(dev_non_nax, &cache, &enc, x, w_q4, s_short, biases, y, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.q4G64Gemm(dev_non_nax, &cache, &enc, x, w_q4, scales, biases, y_short, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.q4G64Gemm(dev_non_nax, &cache, &enc, x, w_q4, scales, biases, makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16), ord));
            try std.testing.expectError(Error.UnsupportedOperation, qs.ops.q4G64Gemm(cuda_dev, &cache, &enc, x, w_q4, scales, biases, y, ord));

            try std.testing.expectError(Error.InvalidDType, qs.ops.q2G64Gemm(dev_non_nax, &cache, &enc, x, makeBufTensor(0x21000, 0, &.{ 8, 4 }, .int32), scales, biases, y, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.q2G64Gemm(dev_non_nax, &cache, &enc, x_strided, w_q2, scales, biases, y, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.q2G64Gemm(dev_non_nax, &cache, &enc, x, w_q2, s_short, biases, y, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.q2G64Gemm(dev_non_nax, &cache, &enc, x, w_q2, scales, biases, y_short, ord));
            try std.testing.expectError(Error.UnsupportedOperation, qs.ops.q2G64Gemm(cuda_dev, &cache, &enc, x, w_q2, scales, biases, y, ord));

            // ext.llm.quantLinear single-clause checks.
            try std.testing.expectError(Error.InvalidShape, qs.ext.llm.quantLinear(dev_non_nax, &cache, &enc, x_strided, .{ .format = .q4_g64_affine, .weight = w_q4, .scales = scales, .biases = biases }, y, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ext.llm.quantLinear(dev_non_nax, &cache, &enc, x, .{ .format = .q4_g64_affine, .weight = w_q4, .scales = null, .biases = biases }, y, ord));
            try std.testing.expectError(Error.InvalidDType, qs.ext.llm.quantLinear(dev_non_nax, &cache, &enc, x, .{ .format = .bf16_nt, .weight = w_q4 }, y, ord));
            try std.testing.expectError(Error.UnsupportedOperation, qs.ext.llm.quantLinear(cuda_dev, &cache, &enc, x, .{ .format = .q4_g64_affine, .weight = w_q4, .scales = scales, .biases = biases }, y, ord));
            try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

            // Larger at_least scales/biases accepted.
            CountingMock.resetCounts();
            try qs.ops.q4G64Gemm(dev_non_nax, &cache, &enc, x, w_q4, s_large, s_large, y, ord);
            try qs.ops.q2G64Gemm(dev_non_nax, &cache, &enc, x, w_q2, s_large, s_large, y, ord);
            try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        }
    }

    // 6. mlx_nax_gemm.bf16GemmMlxNax & matmulFusedBatched: NAX gate, split-K scratch at_least, raw-stride OOB.
    {
        const x = makeBufTensor(0x10000, 0, &.{ 16, 2048 }, .bfloat16);
        const w = makeBufTensor(0x20000, 0, &.{ 2048, 256 }, .bfloat16);
        const y = makeBufTensor(0x30000, 0, &.{ 16, 256 }, .bfloat16);
        const need_sc = qs.mlx_nax_gemm.splitKScratchElemsFor(16, 256, 2048, false);
        const sc_short = makeBufTensor(0x40000, 0, &.{@as(i32, @intCast(need_sc - 1))}, .float32);
        const sc_ok = makeBufTensor(0x40000, 0, &.{@as(i32, @intCast(need_sc + 16))}, .float32);

        CountingMock.resetCounts();
        try std.testing.expectError(Error.UnsupportedOperation, qs.mlx_nax_gemm.bf16GemmMlxNax(dev_non_nax, &cache, &enc, x, w, y, sc_ok, false, .mlx));
        try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_gemm.bf16GemmMlxNax(dev_nax, &cache, &enc, x, w, y, null, false, .mlx));
        try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_gemm.bf16GemmMlxNax(dev_nax, &cache, &enc, x, w, y, sc_short, false, .mlx));
        try std.testing.expectError(Error.InvalidDType, qs.mlx_nax_gemm.bf16GemmMlxNax(dev_nax, &cache, &enc, x, w, y, makeBufTensor(0x40000, 0, &.{@as(i32, @intCast(need_sc))}, .bfloat16), false, .mlx));
        try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_gemm.bf16GemmMlxNax(dev_nax, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 16, 2048 }, &.{ 4096, 1 }, .bfloat16), w, y, sc_ok, false, .mlx));
        // matmulFusedBatched raw-stride OOB and lda < K.
        const lhs = makeBufTensor(0x10000, 0, &.{ 4, 64 }, .bfloat16);
        const rhs = makeBufTensor(0x20000, 0, &.{ 64, 8 }, .bfloat16);
        const dst = makeBufTensor(0x30000, 0, &.{ 4, 8 }, .bfloat16);
        try std.testing.expectError(Error.UnsupportedOperation, qs.mlx_nax_gemm.matmulFusedBatched(dev_non_nax, &cache, &enc, lhs, rhs, dst, 1, 4, 8, 64, 64, 8, 8, 0, 0, 0, false, .mlx));
        try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_gemm.matmulFusedBatched(dev_nax, &cache, &enc, lhs, rhs, dst, 1, 4, 8, 64, 32, 8, 8, 0, 0, 0, false, .mlx));
        try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_gemm.matmulFusedBatched(dev_nax, &cache, &enc, lhs, rhs, dst, 2, 4, 8, 64, 64, 8, 8, 1024, 0, 32, false, .mlx));
        try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_gemm.matmulFusedBatched(dev_nax, &cache, &enc, lhs, rhs, makeBufTensor(0x10000, 0, &.{ 4, 8 }, .bfloat16), 1, 4, 8, 64, 64, 8, 8, 0, 0, 0, false, .mlx));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // Valid split-K with larger scratch dispatches 2 kernels (splitk + accum).
        CountingMock.resetCounts();
        try qs.mlx_nax_gemm.bf16GemmMlxNax(dev_nax, &cache, &enc, x, w, y, sc_ok, false, .mlx);
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        try expectDispatchedInList(CountingMock.dispatchedPipelines(), qs.mlx_nax_gemm.bf16_gemm_mlx_nax_contract.kernels.get(.splitk));
    }
}

test "op_contract GEMM/QMM route-to-kernel table: every route binds only kernels listed for that route" {
    CountingMock.resetAll();

    const vt = CountingMock.makeVTable(.metal);
    const dev_non_nax = try makeNamedNaxDev(&vt, "Apple M3", false);
    const dev_nax = try makeNamedNaxDev(&vt, "Apple M5 Ultra", true);
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };

    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();

    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    // 1. Bf16GemmNtRoute: all 11 routes.
    for (std.enums.values(qs.ops.Bf16GemmNtRoute)) |route| {
        CountingMock.resetCounts();
        switch (route) {
            .mlx_dot => {
                try qs.ops.bf16GemmNt(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 1, 64 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 1, 1 }, .bfloat16), .mlx);
            },
            .mlx_gemv_wide => {
                try qs.ops.bf16GemmNt(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 4, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 16, 64 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 4, 16 }, .bfloat16), .mlx);
            },
            .mlx_gemv_n1 => {
                try qs.ops.bf16GemmNt(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 4, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 1, 64 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 4, 1 }, .bfloat16), .mlx);
            },
            .mlx_gemv_m1 => {
                try qs.ops.bf16GemmNt(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 16, 64 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 1, 16 }, .bfloat16), .mlx);
            },
            .mlx_nax => {
                try qs.ops.bf16GemmNt(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 32, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 32, 64 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 32, 32 }, .bfloat16), .mlx);
            },
            .mlx_fallback => {
                try qs.ops.bf16GemmNt(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 32, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 32, 64 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 32, 32 }, .bfloat16), .mlx);
            },
            .fast_nax_mlx => {
                try qs.ops.bf16GemmNt(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 32, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 32, 64 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 32, 32 }, .bfloat16), .fast_lossless);
            },
            .fast_nax => {
                // M=128, N=128, K=512 selects splitk (> 0 scratch), so skips fast_nax_mlx and hits fast_nax.
                try qs.ops.bf16GemmNt(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 128, 512 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 128, 512 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 128, 128 }, .bfloat16), .fast_lossless);
            },
            .fast_small_n_bm8 => {
                try qs.ops.bf16GemmNt(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 4, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 16, 64 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 4, 16 }, .bfloat16), .fast_lossless);
            },
            .fast_bm8 => {
                try qs.ops.bf16GemmNt(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 16, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 16, 64 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 16, 16 }, .bfloat16), .fast_lossless);
            },
            .fast_base => {
                try qs.ops.bf16GemmNt(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 16, 64 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 1, 16 }, .bfloat16), .fast_lossless);
            },
        }
        try expectDispatchedInList(CountingMock.dispatchedPipelines(), qs.ops.bf16_gemm_nt_contract.kernels.get(route));
    }

    // 2. Bf16GemmNnRoute: all 12 routes.
    for (std.enums.values(qs.ops.Bf16GemmNnRoute)) |route| {
        CountingMock.resetCounts();
        switch (route) {
            .mlx_dot => {
                try qs.ops.bf16GemmNn(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 64, 1 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 1, 1 }, .bfloat16), .mlx);
            },
            .mlx_gemv_n1 => {
                try qs.ops.bf16GemmNn(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 4, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 64, 1 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 4, 1 }, .bfloat16), .mlx);
            },
            .mlx_gemv_m1 => {
                try qs.ops.bf16GemmNn(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 64, 16 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 1, 16 }, .bfloat16), .mlx);
            },
            .mlx_nax => {
                try qs.ops.bf16GemmNn(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 32, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 64, 32 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 32, 32 }, .bfloat16), .mlx);
            },
            .mlx_fallback => {
                try qs.ops.bf16GemmNn(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 32, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 64, 32 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 32, 32 }, .bfloat16), .mlx);
            },
            .fast_n1 => {
                try qs.ops.bf16GemmNn(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 4, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 64, 1 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 4, 1 }, .bfloat16), .fast_lossless);
            },
            .fast_nax_mlx => {
                try qs.ops.bf16GemmNn(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 32, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 64, 32 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 32, 32 }, .bfloat16), .fast_lossless);
            },
            .fast_nax => {
                try qs.ops.bf16GemmNn(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 128, 512 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 512, 128 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 128, 128 }, .bfloat16), .fast_lossless);
            },
            .fast_tiled => {
                try qs.ops.bf16GemmNn(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 32, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 64, 32 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 32, 32 }, .bfloat16), .fast_lossless);
            },
            .fast_small_n_bm8 => {
                try qs.ops.bf16GemmNn(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 4, 128 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 128, 16 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 4, 16 }, .bfloat16), .fast_lossless);
            },
            .fast_bm8 => {
                try qs.ops.bf16GemmNn(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 4, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 64, 16 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 4, 16 }, .bfloat16), .fast_lossless);
            },
            .fast_base => {
                try qs.ops.bf16GemmNn(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 64, 16 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 1, 16 }, .bfloat16), .fast_lossless);
            },
        }
        try expectDispatchedInList(CountingMock.dispatchedPipelines(), qs.ops.bf16_gemm_nn_contract.kernels.get(route));
    }

    // 3. Q4G64GemmRoute: all 6 routes.
    for (std.enums.values(qs.ops.Q4G64GemmRoute)) |route| {
        CountingMock.resetCounts();
        switch (route) {
            .mlx_qmm => {
                try qs.ops.q4G64Gemm(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 8, 8 }, .uint32), makeBufTensor(0x30000, 0, &.{ 8, 1 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 8, 1 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 1, 8 }, .bfloat16), .mlx);
            },
            .fast_nax => {
                // M=32, N=2048, K=2048 needs split-K scratch in q4G64Mlx, so scratch_opt=null falls through to fast_nax.
                try qs.ops.q4G64Gemm(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 32, 2048 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2048, 256 }, .uint32), makeBufTensor(0x30000, 0, &.{ 2048, 32 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 2048, 32 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 32, 2048 }, .bfloat16), .fast_lossless);
            },
            .fast_nax_smallm => {
                // M=4, N=8192, K=64 (K < 1024 skips mlx_qmm) hits fast_nax_smallm.
                try qs.ops.q4G64Gemm(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 4, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 8192, 8 }, .uint32), makeBufTensor(0x30000, 0, &.{ 8192, 1 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 8192, 1 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 4, 8192 }, .bfloat16), .fast_lossless);
            },
            .fast_bm8 => {
                try qs.ops.q4G64Gemm(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 6, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 8, 8 }, .uint32), makeBufTensor(0x30000, 0, &.{ 8, 1 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 8, 1 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 6, 8 }, .bfloat16), .fast_lossless);
            },
            .fast_bm4 => {
                try qs.ops.q4G64Gemm(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 3, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 8, 8 }, .uint32), makeBufTensor(0x30000, 0, &.{ 8, 1 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 8, 1 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 3, 8 }, .bfloat16), .fast_lossless);
            },
            .fast_base => {
                try qs.ops.q4G64Gemm(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 8, 8 }, .uint32), makeBufTensor(0x30000, 0, &.{ 8, 1 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 8, 1 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 1, 8 }, .bfloat16), .fast_lossless);
            },
        }
        try expectDispatchedInList(CountingMock.dispatchedPipelines(), qs.ops.q4_g64_gemm_contract.kernels.get(route));
    }

    // 4. Q2G64GemmRoute: all 3 routes.
    for (std.enums.values(qs.ops.Q2G64GemmRoute)) |route| {
        CountingMock.resetCounts();
        switch (route) {
            .mlx_qmm => {
                try qs.ops.q2G64Gemm(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 8, 4 }, .uint32), makeBufTensor(0x30000, 0, &.{ 8, 1 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 8, 1 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 1, 8 }, .bfloat16), .mlx);
            },
            .fast_bm4 => {
                try qs.ops.q2G64Gemm(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 8, 4 }, .uint32), makeBufTensor(0x30000, 0, &.{ 8, 1 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 8, 1 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 2, 8 }, .bfloat16), .fast_lossless);
            },
            .fast_bm8 => {
                try qs.ops.q2G64Gemm(dev_non_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 6, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 8, 4 }, .uint32), makeBufTensor(0x30000, 0, &.{ 8, 1 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 8, 1 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 6, 8 }, .bfloat16), .fast_lossless);
            },
        }
        try expectDispatchedInList(CountingMock.dispatchedPipelines(), qs.ops.q2_g64_gemm_contract.kernels.get(route));
    }

    // 5. Bf16GemmMlxNaxRoute (all 3 routes) + MatmulFusedBatchedRoute + QuantLinearRoute (all 3 routes).
    for (std.enums.values(qs.mlx_nax_gemm.Bf16GemmMlxNaxRoute)) |route| {
        CountingMock.resetCounts();
        switch (route) {
            .thin => {
                try qs.mlx_nax_gemm.bf16GemmMlxNax(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 16, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 64, 32 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 16, 32 }, .bfloat16), null, false, .mlx);
            },
            .splitk => {
                const need_sc = qs.mlx_nax_gemm.splitKScratchElemsFor(16, 256, 2048, false);
                try qs.mlx_nax_gemm.bf16GemmMlxNax(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 16, 2048 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2048, 256 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 16, 256 }, .bfloat16), makeBufTensor(0x40000, 0, &.{@as(i32, @intCast(need_sc))}, .float32), false, .mlx);
            },
            .fused => {
                try qs.mlx_nax_gemm.bf16GemmMlxNax(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 256, 256 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 256, 256 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 256, 256 }, .bfloat16), null, false, .mlx);
            },
        }
        try expectDispatchedInList(CountingMock.dispatchedPipelines(), qs.mlx_nax_gemm.bf16_gemm_mlx_nax_contract.kernels.get(route));
    }
    CountingMock.resetCounts();
    try qs.mlx_nax_gemm.matmulFusedBatched(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 16, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 64, 32 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 2, 16, 32 }, .bfloat16), 2, 16, 32, 64, 64, 32, 32, 1024, 2048, 512, false, .mlx);
    try expectDispatchedInList(CountingMock.dispatchedPipelines(), qs.mlx_nax_gemm.matmul_fused_batched_contract.kernels.get(.metal_nax));

    for (std.enums.values(qs.ext.llm.QuantLinearRoute)) |route| {
        CountingMock.resetCounts();
        const x = makeBufTensor(0x10000, 0, &.{ 2, 64 }, .bfloat16);
        const y = makeBufTensor(0x50000, 0, &.{ 2, 8 }, .bfloat16);
        switch (route) {
            .bf16_nt => try qs.ext.llm.quantLinear(dev_non_nax, &cache, &enc, x, .{ .format = .bf16_nt, .weight = makeBufTensor(0x20000, 0, &.{ 8, 64 }, .bfloat16) }, y, .fast_lossless),
            .bf16_nn => try qs.ext.llm.quantLinear(dev_non_nax, &cache, &enc, x, .{ .format = .bf16_nn, .weight = makeBufTensor(0x20000, 0, &.{ 64, 8 }, .bfloat16) }, y, .fast_lossless),
            .q4_g64_affine => try qs.ext.llm.quantLinear(dev_non_nax, &cache, &enc, x, .{
                .format = .q4_g64_affine,
                .weight = makeBufTensor(0x20000, 0, &.{ 8, 8 }, .uint32),
                .scales = makeBufTensor(0x30000, 0, &.{ 8, 1 }, .bfloat16),
                .biases = makeBufTensor(0x40000, 0, &.{ 8, 1 }, .bfloat16),
            }, y, .fast_lossless),
        }
        try expectDispatchedInList(CountingMock.dispatchedPipelines(), qs.ext.llm.quant_linear_contract.kernels.get(route));
    }

    // 6. Q4G64MlxRoute (all 9 routes) and Q2G64MlxRoute (all 7 routes).
    for (std.enums.values(qs.mlx_nax_qmm.Q4G64MlxRoute)) |route| {
        CountingMock.resetCounts();
        const sc_big = makeBufTensor(0x60000, 0, &.{64 * 1024 * 1024}, .uint8);
        switch (route) {
            .qmv_quad => try qs.mlx_nax_qmm.q4G64Mlx(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 64, 8 }, .uint32), makeBufTensor(0x30000, 0, &.{ 64, 1 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 64, 1 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 1, 64 }, .bfloat16), 1, 64, 64, null, .bf16, .mlx),
            .qmv_general => try qs.mlx_nax_qmm.q4G64Mlx(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 256 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 64, 32 }, .uint32), makeBufTensor(0x30000, 0, &.{ 64, 4 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 64, 4 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 1, 64 }, .bfloat16), 1, 64, 256, null, .bf16, .mlx),
            .qmv_fast => try qs.mlx_nax_qmm.q4G64Mlx(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 512 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 64, 64 }, .uint32), makeBufTensor(0x30000, 0, &.{ 64, 8 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 64, 8 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 1, 64 }, .bfloat16), 1, 64, 512, null, .bf16, .mlx),
            .qmv_wide => try qs.mlx_nax_qmm.q4G64Mlx(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 512 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 64, 64 }, .uint32), makeBufTensor(0x30000, 0, &.{ 64, 8 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 64, 8 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 2, 64 }, .bfloat16), 2, 64, 512, null, .bf16, .mlx),
            .qmv_nax => try qs.mlx_nax_qmm.q4G64Mlx(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 4, 1024 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 512, 128 }, .uint32), makeBufTensor(0x30000, 0, &.{ 512, 16 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 512, 16 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 4, 512 }, .bfloat16), 4, 512, 1024, null, .bf16, .mlx),
            .qmm_int_nax => try qs.mlx_nax_qmm.q4G64Mlx(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 256, 2048 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2048, 256 }, .uint32), makeBufTensor(0x30000, 0, &.{ 2048, 32 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 2048, 32 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 256, 2048 }, .bfloat16), 256, 2048, 2048, sc_big, .int8_auto, .mlx),
            .qmm_splitk_nax => try qs.mlx_nax_qmm.q4G64Mlx(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 64, 2048 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2048, 256 }, .uint32), makeBufTensor(0x30000, 0, &.{ 2048, 32 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 2048, 32 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 64, 2048 }, .bfloat16), 64, 2048, 2048, sc_big, .bf16, .mlx),
            .qmm_nax_staged => try qs.mlx_nax_qmm.q4G64Mlx(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 512, 512 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2048, 64 }, .uint32), makeBufTensor(0x30000, 0, &.{ 2048, 8 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 2048, 8 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 512, 2048 }, .bfloat16), 512, 2048, 512, null, .bf16, .mlx),
            .qmm_nax_tgp => try qs.mlx_nax_qmm.q4G64Mlx(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 64, 512 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 96, 64 }, .uint32), makeBufTensor(0x30000, 0, &.{ 96, 8 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 96, 8 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 64, 96 }, .bfloat16), 64, 96, 512, null, .bf16, .mlx),
        }
        try expectDispatchedInList(CountingMock.dispatchedPipelines(), qs.mlx_nax_qmm.q4_g64_mlx_contract.kernels.get(route));
    }

    for (std.enums.values(qs.mlx_nax_qmm.Q2G64MlxRoute)) |route| {
        CountingMock.resetCounts();
        const sc_big = makeBufTensor(0x60000, 0, &.{64 * 1024 * 1024}, .uint8);
        switch (route) {
            .qmv_quad => try qs.mlx_nax_qmm.q2G64Mlx(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 64 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 64, 4 }, .uint32), makeBufTensor(0x30000, 0, &.{ 64, 1 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 64, 1 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 1, 64 }, .bfloat16), 1, 64, 64, null, .mlx),
            .qmv_general => try qs.mlx_nax_qmm.q2G64Mlx(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 256 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 64, 16 }, .uint32), makeBufTensor(0x30000, 0, &.{ 64, 4 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 64, 4 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 1, 64 }, .bfloat16), 1, 64, 256, null, .mlx),
            .qmv_fast => try qs.mlx_nax_qmm.q2G64Mlx(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 512 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 64, 32 }, .uint32), makeBufTensor(0x30000, 0, &.{ 64, 8 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 64, 8 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 1, 64 }, .bfloat16), 1, 64, 512, null, .mlx),
            .qmv_wide => try qs.mlx_nax_qmm.q2G64Mlx(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 512 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 64, 32 }, .uint32), makeBufTensor(0x30000, 0, &.{ 64, 8 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 64, 8 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 2, 64 }, .bfloat16), 2, 64, 512, null, .mlx),
            .qmm_splitk_nax => try qs.mlx_nax_qmm.q2G64Mlx(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 64, 2048 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2048, 128 }, .uint32), makeBufTensor(0x30000, 0, &.{ 2048, 32 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 2048, 32 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 64, 2048 }, .bfloat16), 64, 2048, 2048, sc_big, .mlx),
            .qmm_nax_staged => try qs.mlx_nax_qmm.q2G64Mlx(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 512, 512 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2048, 32 }, .uint32), makeBufTensor(0x30000, 0, &.{ 2048, 8 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 2048, 8 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 512, 2048 }, .bfloat16), 512, 2048, 512, null, .mlx),
            .qmm_nax_tgp => try qs.mlx_nax_qmm.q2G64Mlx(dev_nax, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 64, 512 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 96, 32 }, .uint32), makeBufTensor(0x30000, 0, &.{ 96, 8 }, .bfloat16), makeBufTensor(0x40000, 0, &.{ 96, 8 }, .bfloat16), makeBufTensor(0x50000, 0, &.{ 64, 96 }, .bfloat16), 64, 96, 512, null, .mlx),
        }
        try expectDispatchedInList(CountingMock.dispatchedPipelines(), qs.mlx_nax_qmm.q2_g64_mlx_contract.kernels.get(route));
    }
}

test "op_contract GEMM/QMM: NAX pipeline lookup fallback resolves before validate without UnvalidatedDispatch" {
    CountingMock.resetAll();

    const FailNaxCompile = struct {
        fn compile(
            raw: *anyopaque,
            lang: hal.KernelLanguage,
            src: []const u8,
            fn_name_z: [:0]const u8,
            mm: qs.types.MathMode,
        ) Error!hal.CompiledKernel {
            if (std.mem.eql(u8, fn_name_z, "qs_bf16_gemm_nt_nax") or
                std.mem.eql(u8, fn_name_z, "qs_bf16_gemm_nn_nax") or
                std.mem.eql(u8, fn_name_z, "qs_q4_g64_gemm_nax_bf16"))
            {
                return Error.UnsupportedOperation;
            }
            return CountingMock.kernelCompile(raw, lang, src, fn_name_z, mm);
        }
    };

    var vt = CountingMock.makeVTable(.metal);
    vt.kernelCompile = FailNaxCompile.compile;
    const dev_nax = try makeNamedNaxDev(&vt, "Apple M5 Ultra", true);
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };

    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();
    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    // bf16GemmNt: NAX compile fails -> route resolves to fast_bm8 before validate and dispatches qs_bf16_gemm_nt_bm8.
    CountingMock.resetCounts();
    try qs.ops.bf16GemmNt(
        dev_nax,
        &cache,
        &enc,
        makeBufTensor(0x10000, 0, &.{ 128, 512 }, .bfloat16),
        makeBufTensor(0x20000, 0, &.{ 128, 512 }, .bfloat16),
        makeBufTensor(0x30000, 0, &.{ 128, 128 }, .bfloat16),
        .fast_lossless,
    );
    try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    try std.testing.expectEqualStrings("qs_bf16_gemm_nt_bm8", CountingMock.dispatchedPipelines()[0]);

    // bf16GemmNn: NAX compile fails -> route resolves to fast_tiled before validate and dispatches qs_bf16_gemm_nn_tiled.
    CountingMock.resetCounts();
    try qs.ops.bf16GemmNn(
        dev_nax,
        &cache,
        &enc,
        makeBufTensor(0x10000, 0, &.{ 128, 512 }, .bfloat16),
        makeBufTensor(0x20000, 0, &.{ 512, 128 }, .bfloat16),
        makeBufTensor(0x30000, 0, &.{ 128, 128 }, .bfloat16),
        .fast_lossless,
    );
    try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    try std.testing.expectEqualStrings("qs_bf16_gemm_nn_tiled", CountingMock.dispatchedPipelines()[0]);

    // q4G64Gemm: NAX compile fails -> route resolves to fast_bm8 before validate and dispatches qs_q4_g64_gemm_bm8_bf16.
    CountingMock.resetCounts();
    try qs.ops.q4G64Gemm(
        dev_nax,
        &cache,
        &enc,
        makeBufTensor(0x10000, 0, &.{ 32, 2048 }, .bfloat16),
        makeBufTensor(0x20000, 0, &.{ 2048, 256 }, .uint32),
        makeBufTensor(0x30000, 0, &.{ 2048, 32 }, .bfloat16),
        makeBufTensor(0x40000, 0, &.{ 2048, 32 }, .bfloat16),
        makeBufTensor(0x50000, 0, &.{ 32, 2048 }, .bfloat16),
        .fast_lossless,
    );
    try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    try std.testing.expectEqualStrings("qs_q4_g64_gemm_bm8_bf16", CountingMock.dispatchedPipelines()[0]);
}

test "op_contract checkStridedAccess: exact span boundary accepted and +1 element past end refused" {
    CountingMock.resetAll();

    // Direct unit checks at exact span.byte_hi and one element past span.byte_hi.
    const f_zero = makeBufTensor(0x10000, 0, &.{ 2, 64 }, .bfloat16).facts();
    try op_contract.checkStridedAccess(f_zero, 2, 1, 64, 64, 64);
    try std.testing.expectError(Error.InvalidShape, op_contract.checkStridedAccess(f_zero, 2, 1, 64, 64, 65));
    try op_contract.checkStridedAccess(f_zero, 1, 2, 64, 64, 0);
    try std.testing.expectError(Error.InvalidShape, op_contract.checkStridedAccess(f_zero, 1, 2, 64, 65, 0));

    const f_off = makeBufTensor(0x10000, 16, &.{128}, .bfloat16).facts();
    try op_contract.checkStridedAccess(f_off, 2, 1, 64, 64, 64);
    try std.testing.expectError(Error.InvalidShape, op_contract.checkStridedAccess(f_off, 2, 1, 64, 64, 65));

    // End-to-end checks via bf16GemvMlx and matmulFusedBatched at exact boundary vs +1 element past end.
    const vt = CountingMock.makeVTable(.metal);
    const dev_non_nax = try makeNamedNaxDev(&vt, "Apple M3", false);
    const dev_nax = try makeNamedNaxDev(&vt, "Apple M5 Ultra", true);
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };

    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();
    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    const mat = makeBufTensor(0x10000, 0, &.{ 2, 8, 64 }, .bfloat16);
    const vec = makeBufTensor(0x20000, 0, &.{ 2, 64 }, .bfloat16);
    const out = makeBufTensor(0x30000, 0, &.{ 2, 8 }, .bfloat16);

    CountingMock.resetCounts();
    try qs.ops.bf16GemvMlx(dev_non_nax, &cache, &enc, mat, vec, out, 2, 64, 8, 64, 64, 512, 8, false);
    try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);

    CountingMock.resetCounts();
    try std.testing.expectError(
        Error.InvalidShape,
        qs.ops.bf16GemvMlx(dev_non_nax, &cache, &enc, mat, vec, out, 2, 64, 8, 64, 65, 512, 8, false),
    );
    try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    const lhs = makeBufTensor(0x10000, 0, &.{ 2, 4, 64 }, .bfloat16);
    const rhs = makeBufTensor(0x20000, 0, &.{ 2, 64, 8 }, .bfloat16);
    const dst = makeBufTensor(0x30000, 0, &.{ 2, 4, 8 }, .bfloat16);

    CountingMock.resetCounts();
    try qs.mlx_nax_gemm.matmulFusedBatched(dev_nax, &cache, &enc, lhs, rhs, dst, 2, 4, 8, 64, 64, 8, 8, 256, 512, 32, false, .fast_lossless);
    try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);

    CountingMock.resetCounts();
    try std.testing.expectError(
        Error.InvalidShape,
        qs.mlx_nax_gemm.matmulFusedBatched(dev_nax, &cache, &enc, lhs, rhs, dst, 2, 4, 8, 64, 64, 8, 8, 257, 512, 32, false, .fast_lossless),
    );
    try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
}

test "op_contract mlx_nax_qmm: q4G64Mlx and q2G64Mlx refuse non-row-contiguous layout on each operand" {
    CountingMock.resetAll();

    const vt = CountingMock.makeVTable(.metal);
    const dev_nax = try makeNamedNaxDev(&vt, "Apple M5 Ultra", true);
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };

    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();
    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    const x = makeBufTensor(0x10000, 0, &.{ 2, 128 }, .bfloat16);
    const w_q4 = makeBufTensor(0x20000, 0, &.{ 64, 16 }, .uint32);
    const w_q2 = makeBufTensor(0x21000, 0, &.{ 64, 8 }, .uint32);
    const scales = makeBufTensor(0x30000, 0, &.{ 64, 2 }, .bfloat16);
    const biases = makeBufTensor(0x40000, 0, &.{ 64, 2 }, .bfloat16);
    const y = makeBufTensor(0x50000, 0, &.{ 2, 64 }, .bfloat16);

    const x_nrc = makeStridedTensor(0x10000, 0, &.{ 2, 128 }, &.{ 256, 1 }, .bfloat16);
    const w_q4_nrc = makeStridedTensor(0x20000, 0, &.{ 64, 16 }, &.{ 32, 1 }, .uint32);
    const w_q2_nrc = makeStridedTensor(0x21000, 0, &.{ 64, 8 }, &.{ 16, 1 }, .uint32);
    const scales_nrc = makeStridedTensor(0x30000, 0, &.{ 64, 2 }, &.{ 4, 1 }, .bfloat16);
    const biases_nrc = makeStridedTensor(0x40000, 0, &.{ 64, 2 }, &.{ 4, 1 }, .bfloat16);
    const y_nrc = makeStridedTensor(0x50000, 0, &.{ 2, 64 }, &.{ 128, 1 }, .bfloat16);

    // Contiguous baselines succeed.
    CountingMock.resetCounts();
    try qs.mlx_nax_qmm.q4G64Mlx(dev_nax, &cache, &enc, x, w_q4, scales, biases, y, 2, 64, 128, null, .bf16, .mlx);
    try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);

    CountingMock.resetCounts();
    try qs.mlx_nax_qmm.q2G64Mlx(dev_nax, &cache, &enc, x, w_q2, scales, biases, y, 2, 64, 128, null, .mlx);
    try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);

    // q4G64Mlx: each of the 5 operands made non-row-contiguous one at a time.
    CountingMock.resetCounts();
    try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_qmm.q4G64Mlx(dev_nax, &cache, &enc, x_nrc, w_q4, scales, biases, y, 2, 64, 128, null, .bf16, .mlx));
    try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_qmm.q4G64Mlx(dev_nax, &cache, &enc, x, w_q4_nrc, scales, biases, y, 2, 64, 128, null, .bf16, .mlx));
    try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_qmm.q4G64Mlx(dev_nax, &cache, &enc, x, w_q4, scales_nrc, biases, y, 2, 64, 128, null, .bf16, .mlx));
    try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_qmm.q4G64Mlx(dev_nax, &cache, &enc, x, w_q4, scales, biases_nrc, y, 2, 64, 128, null, .bf16, .mlx));
    try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_qmm.q4G64Mlx(dev_nax, &cache, &enc, x, w_q4, scales, biases, y_nrc, 2, 64, 128, null, .bf16, .mlx));
    try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    // q2G64Mlx: each of the 5 operands made non-row-contiguous one at a time.
    CountingMock.resetCounts();
    try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_qmm.q2G64Mlx(dev_nax, &cache, &enc, x_nrc, w_q2, scales, biases, y, 2, 64, 128, null, .mlx));
    try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_qmm.q2G64Mlx(dev_nax, &cache, &enc, x, w_q2_nrc, scales, biases, y, 2, 64, 128, null, .mlx));
    try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_qmm.q2G64Mlx(dev_nax, &cache, &enc, x, w_q2, scales_nrc, biases, y, 2, 64, 128, null, .mlx));
    try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_qmm.q2G64Mlx(dev_nax, &cache, &enc, x, w_q2, scales, biases_nrc, y, 2, 64, 128, null, .mlx));
    try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_qmm.q2G64Mlx(dev_nax, &cache, &enc, x, w_q2, scales, biases, y_nrc, 2, 64, 128, null, .mlx));
    try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    // Optional scratch operand non-row-contiguous refused on split-K route for both Q4 and Q2.
    const x_sk = makeBufTensor(0x10000, 0, &.{ 64, 2048 }, .bfloat16);
    const w_q4_sk = makeBufTensor(0x20000, 0, &.{ 2048, 256 }, .uint32);
    const w_q2_sk = makeBufTensor(0x21000, 0, &.{ 2048, 128 }, .uint32);
    const sb_sk = makeBufTensor(0x30000, 0, &.{ 2048, 32 }, .bfloat16);
    const b_sk = makeBufTensor(0x40000, 0, &.{ 2048, 32 }, .bfloat16);
    const y_sk = makeBufTensor(0x50000, 0, &.{ 64, 2048 }, .bfloat16);
    const sc_ok = makeBufTensor(0x60000, 0, &.{ 64 * 1024, 1024 }, .uint8);
    const sc_nrc = makeStridedTensor(0x60000, 0, &.{ 64 * 1024, 1024 }, &.{ 128 * 1024, 1 }, .uint8);

    CountingMock.resetCounts();
    try qs.mlx_nax_qmm.q4G64Mlx(dev_nax, &cache, &enc, x_sk, w_q4_sk, sb_sk, b_sk, y_sk, 64, 2048, 2048, sc_ok, .bf16, .mlx);
    try std.testing.expect(CountingMock.dispatch_calls > 0);

    CountingMock.resetCounts();
    try qs.mlx_nax_qmm.q2G64Mlx(dev_nax, &cache, &enc, x_sk, w_q2_sk, sb_sk, b_sk, y_sk, 64, 2048, 2048, sc_ok, .mlx);
    try std.testing.expect(CountingMock.dispatch_calls > 0);

    CountingMock.resetCounts();
    try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_qmm.q4G64Mlx(dev_nax, &cache, &enc, x_sk, w_q4_sk, sb_sk, b_sk, y_sk, 64, 2048, 2048, sc_nrc, .bf16, .mlx));
    try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_qmm.q2G64Mlx(dev_nax, &cache, &enc, x_sk, w_q2_sk, sb_sk, b_sk, y_sk, 64, 2048, 2048, sc_nrc, .mlx));
    try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
}

test "op_contract GEMM/GEMV strided access: isolated per-argument OOB checks refuse with zero dispatches" {
    CountingMock.resetAll();

    const vt = CountingMock.makeVTable(.metal);
    const dev_non_nax = try makeNamedNaxDev(&vt, "Apple M3", false);
    const dev_nax = try makeNamedNaxDev(&vt, "Apple M5 Ultra", true);
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };

    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();
    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    // 1. bf16GemvMlx: isolate mat, vec, and out OOB one at a time.
    {
        const mat = makeBufTensor(0x10000, 0, &.{ 2, 8, 64 }, .bfloat16);
        const vec = makeBufTensor(0x20000, 0, &.{ 2, 64 }, .bfloat16);
        const out = makeBufTensor(0x30000, 0, &.{ 2, 8 }, .bfloat16);

        CountingMock.resetCounts();
        try qs.ops.bf16GemvMlx(dev_non_nax, &cache, &enc, mat, vec, out, 2, 64, 8, 64, 64, 512, 8, false);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        // mat OOB only (mat_batch_stride = 513 -> 1025 > 1024).
        try std.testing.expectError(Error.InvalidShape, qs.ops.bf16GemvMlx(dev_non_nax, &cache, &enc, mat, vec, out, 2, 64, 8, 64, 64, 513, 8, false));
        // vec OOB only (vec_batch_stride = 65 -> 129 > 128).
        try std.testing.expectError(Error.InvalidShape, qs.ops.bf16GemvMlx(dev_non_nax, &cache, &enc, mat, vec, out, 2, 64, 8, 64, 65, 512, 8, false));
        // out OOB only (out_batch_stride = 9 -> 17 > 16).
        try std.testing.expectError(Error.InvalidShape, qs.ops.bf16GemvMlx(dev_non_nax, &cache, &enc, mat, vec, out, 2, 64, 8, 64, 64, 512, 9, false));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // 2. gemvWideBatchedMlx: isolate a, b, and out OOB one at a time.
    {
        const a = makeBufTensor(0x10000, 0, &.{ 2, 2, 64 }, .bfloat16);
        const b = makeBufTensor(0x20000, 0, &.{ 2, 8, 64 }, .bfloat16);
        const out = makeBufTensor(0x30000, 0, &.{ 2, 2, 8 }, .bfloat16);

        CountingMock.resetCounts();
        try qs.ops.gemvWideBatchedMlx(dev_non_nax, &cache, &enc, a, b, out, 2, 2, 8, 64, 64, 64, 128, 512, 16);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        // a OOB only (a_batch_stride = 132 -> 260 > 256; remains 4-aligned for eligibility).
        try std.testing.expectError(Error.InvalidShape, qs.ops.gemvWideBatchedMlx(dev_non_nax, &cache, &enc, a, b, out, 2, 2, 8, 64, 64, 64, 132, 512, 16));
        // b OOB only (b_batch_stride = 516 -> 1028 > 1024; remains 4-aligned for eligibility).
        try std.testing.expectError(Error.InvalidShape, qs.ops.gemvWideBatchedMlx(dev_non_nax, &cache, &enc, a, b, out, 2, 2, 8, 64, 64, 64, 128, 516, 16));
        // out OOB only (out_batch_stride = 17 -> 33 > 32).
        try std.testing.expectError(Error.InvalidShape, qs.ops.gemvWideBatchedMlx(dev_non_nax, &cache, &enc, a, b, out, 2, 2, 8, 64, 64, 64, 128, 512, 17));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // 3. matmulFusedBatched: isolate a, b, and out OOB one at a time.
    {
        const lhs = makeBufTensor(0x10000, 0, &.{ 2, 4, 64 }, .bfloat16);
        const rhs = makeBufTensor(0x20000, 0, &.{ 2, 64, 8 }, .bfloat16);
        const dst = makeBufTensor(0x30000, 0, &.{ 2, 4, 8 }, .bfloat16);

        CountingMock.resetCounts();
        try qs.mlx_nax_gemm.matmulFusedBatched(dev_nax, &cache, &enc, lhs, rhs, dst, 2, 4, 8, 64, 64, 8, 8, 256, 512, 32, false, .fast_lossless);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        // a OOB only (a_batch_stride = 257 -> 513 > 512).
        try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_gemm.matmulFusedBatched(dev_nax, &cache, &enc, lhs, rhs, dst, 2, 4, 8, 64, 64, 8, 8, 257, 512, 32, false, .fast_lossless));
        // b OOB only (b_batch_stride = 513 -> 1025 > 1024).
        try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_gemm.matmulFusedBatched(dev_nax, &cache, &enc, lhs, rhs, dst, 2, 4, 8, 64, 64, 8, 8, 256, 513, 32, false, .fast_lossless));
        // out OOB only (d_batch_stride = 33 -> 65 > 64).
        try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_gemm.matmulFusedBatched(dev_nax, &cache, &enc, lhs, rhs, dst, 2, 4, 8, 64, 64, 8, 8, 256, 512, 33, false, .fast_lossless));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
}

test "op_contract SDPA: denseSdpaBf16, denseSdpaMlx2PassBf16, flashSdpaPrefillBf16, sdpa, and mlx_nax_sdpa route-to-kernel table" {
    CountingMock.resetAll();
    const vt = CountingMock.makeVTable(.metal);
    const dev_non_nax: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot() };
    const dev_nax: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal, .matrix_accel = .apple_nax }, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };
    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();

    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    // 1. denseSdpaBf16
    {
        const q = makeBufTensor(0x10000, 0, &.{ 1, 4, 2, 64 }, .bfloat16);
        const k = makeStridedTensor(0x20000, 0, &.{ 1, 2, 32, 64 }, &.{ 8192, 4096, 64, 1 }, .bfloat16);
        const v = makeStridedTensor(0x30000, 0, &.{ 1, 2, 32, 64 }, &.{ 8192, 4096, 64, 1 }, .bfloat16);
        const out = makeBufTensor(0x40000, 0, &.{ 1, 4, 2, 64 }, .bfloat16);

        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ops.denseSdpaBf16(dev_non_nax, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 1, 4, 2, 64 }, &.{ 1024, 256, 128, 1 }, .bfloat16), k, v, out, 0.125, false, 0));
        try std.testing.expectError(Error.InvalidShape, qs.ops.denseSdpaBf16(dev_non_nax, &cache, &enc, q, k, v, q, 0.125, false, 0));
        try std.testing.expectError(Error.InvalidDType, qs.ops.denseSdpaBf16(dev_non_nax, &cache, &enc, q, k, v, makeBufTensor(0x40000, 0, &.{ 1, 4, 2, 64 }, .float32), 0.125, false, 0));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.ops.denseSdpaBf16(dev_non_nax, &cache, &enc, q, k, v, out, 0.125, false, 0);
        try expectAllInKernelList(CountingMock.dispatchedPipelines(), qs.ops.dense_sdpa_bf16_contract.kernels.get(.metal));
    }

    // 2. denseSdpaMlx2PassBf16 (at_least, wrong dtype, blocks==0, SQ==0 safe zero-dispatch, valid 2-stage)
    {
        const blocks: u32 = 4;
        const q = makeBufTensor(0x10000, 0, &.{ 1, 4, 2, 64 }, .bfloat16);
        const k = makeBufTensor(0x20000, 0, &.{ 1, 2, 64, 64 }, .bfloat16);
        const v = makeBufTensor(0x30000, 0, &.{ 1, 2, 64, 64 }, .bfloat16);
        const po = makeBufTensor(0x40000, 0, &.{ 4, 2, 4, 64 }, .bfloat16);
        const pm = makeBufTensor(0x50000, 0, &.{ 4, 2, 4 }, .float32);
        const pl = makeBufTensor(0x60000, 0, &.{ 4, 2, 4 }, .float32);
        const out = makeBufTensor(0x70000, 0, &.{ 1, 4, 2, 64 }, .bfloat16);

        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ops.denseSdpaMlx2PassBf16(dev_non_nax, &cache, &enc, q, k, v, po, pm, pl, out, 0.125, false, 0, 0));
        try std.testing.expectError(Error.InvalidDType, qs.ops.denseSdpaMlx2PassBf16(dev_non_nax, &cache, &enc, q, k, v, makeBufTensor(0x40000, 0, &.{ 4, 2, 4, 64 }, .float32), pm, pl, out, 0.125, false, 0, blocks));
        try std.testing.expectError(Error.InvalidShape, qs.ops.denseSdpaMlx2PassBf16(dev_non_nax, &cache, &enc, q, k, v, makeBufTensor(0x40000, 0, &.{4 * 2 * 4 * 64 - 1}, .bfloat16), pm, pl, out, 0.125, false, 0, blocks));
        try std.testing.expectError(Error.InvalidShape, qs.ops.denseSdpaMlx2PassBf16(dev_non_nax, &cache, &enc, q, k, v, po, makeBufTensor(0x50000, 0, &.{31}, .float32), pl, out, 0.125, false, 0, blocks));
        try std.testing.expectError(Error.InvalidShape, qs.ops.denseSdpaMlx2PassBf16(dev_non_nax, &cache, &enc, q, k, v, po, pm, pm, out, 0.125, false, 0, blocks));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // SQ == 0 early return must not divide by zero or dispatch.
        const q_z = makeBufTensor(0x10000, 0, &.{ 1, 4, 0, 64 }, .bfloat16);
        const o_z = makeBufTensor(0x70000, 0, &.{ 1, 4, 0, 64 }, .bfloat16);
        CountingMock.resetCounts();
        try qs.ops.denseSdpaMlx2PassBf16(dev_non_nax, &cache, &enc, q_z, k, v, po, pm, pl, o_z, 0.125, false, 0, blocks);
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // Valid larger partials (at_least) dispatch both stages.
        const po_big = makeBufTensor(0x40000, 0, &.{4 * 2 * 4 * 64 + 32}, .bfloat16);
        CountingMock.resetCounts();
        try qs.ops.denseSdpaMlx2PassBf16(dev_non_nax, &cache, &enc, q, k, v, po_big, pm, pl, out, 0.125, false, 0, blocks);
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        try expectAllInKernelList(CountingMock.dispatchedPipelines(), qs.ops.dense_sdpa_mlx_2pass_bf16_contract.kernels.get(.metal));
    }

    // 3. flashSdpaPrefillBf16: every route binds only kernels in its route kernel list.
    for (std.enums.values(qs.ops.FlashSdpaPrefillRoute)) |route| {
        const q = makeBufTensor(0x10000, 0, &.{ 1, 4, 16, 64 }, .bfloat16);
        const k = makeBufTensor(0x20000, 0, &.{ 1, 2, 32, 64 }, .bfloat16);
        const v = makeBufTensor(0x30000, 0, &.{ 1, 2, 32, 64 }, .bfloat16);
        const out = makeBufTensor(0x40000, 0, &.{ 1, 4, 16, 64 }, .bfloat16);
        const target_dev = switch (route) {
            .metal_nax => dev_nax,
            .metal_portable => dev_non_nax,
        };
        CountingMock.resetCounts();
        try qs.ops.flashSdpaPrefillBf16(target_dev, &cache, &enc, q, k, v, out, 0.125, true, 16, .fast_lossless);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try expectAllInKernelList(CountingMock.dispatchedPipelines(), qs.ops.flash_sdpa_prefill_bf16_contract.kernels.get(route));
    }

    // flashSdpaPrefillBf16 refusals (strided q, overflow causal_offset on metal_nax, alias).
    {
        const q = makeBufTensor(0x10000, 0, &.{ 1, 4, 16, 64 }, .bfloat16);
        const k = makeBufTensor(0x20000, 0, &.{ 1, 2, 32, 64 }, .bfloat16);
        const v = makeBufTensor(0x30000, 0, &.{ 1, 2, 32, 64 }, .bfloat16);
        const out = makeBufTensor(0x40000, 0, &.{ 1, 4, 16, 64 }, .bfloat16);
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ops.flashSdpaPrefillBf16(dev_nax, &cache, &enc, q, k, v, out, 0.125, true, std.math.maxInt(u32), .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.ops.flashSdpaPrefillBf16(dev_nax, &cache, &enc, q, k, v, q, 0.125, true, 16, .fast_lossless));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // 4. sdpa: every route in SdpaRoute binds only kernels in sdpa_contract.kernels.get(route).
    for (std.enums.values(qs.ops.SdpaRoute)) |route| {
        const sq: i32 = switch (route) {
            .metal_decode => 8,
            .metal_prefill_nax, .metal_prefill_portable => 16,
        };
        const target_dev = switch (route) {
            .metal_decode, .metal_prefill_portable => dev_non_nax,
            .metal_prefill_nax => dev_nax,
        };
        const q = makeBufTensor(0x10000, 0, &.{ 1, 4, sq, 64 }, .bfloat16);
        const k = makeBufTensor(0x20000, 0, &.{ 1, 2, 32, 64 }, .bfloat16);
        const v = makeBufTensor(0x30000, 0, &.{ 1, 2, 32, 64 }, .bfloat16);
        const out = makeBufTensor(0x40000, 0, &.{ 1, 4, sq, 64 }, .bfloat16);
        CountingMock.resetCounts();
        try qs.ops.sdpa(target_dev, &cache, &enc, q, k, v, out, 0.125, true, 16, .fast_lossless);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try expectAllInKernelList(CountingMock.dispatchedPipelines(), qs.ops.sdpa_contract.kernels.get(route));
    }

    // 5. mlx_nax_sdpa.fullSdpaMlxNax: inner_unit strided q/o accepted, non-unit/alias/non-NAX/unsupported D refused, all D variants match contract.
    {
        const q_iu = makeStridedTensor(0x10000, 0, &.{ 1, 8, 16, 64 }, &.{ 16384, 2048, 128, 1 }, .bfloat16);
        const k_iu = makeStridedTensor(0x20000, 0, &.{ 1, 2, 32, 64 }, &.{ 8192, 4096, 128, 1 }, .bfloat16);
        const v_iu = makeStridedTensor(0x30000, 0, &.{ 1, 2, 32, 64 }, &.{ 8192, 4096, 128, 1 }, .bfloat16);
        const o_iu = makeStridedTensor(0x40000, 0, &.{ 1, 8, 16, 64 }, &.{ 16384, 2048, 128, 1 }, .bfloat16);

        CountingMock.resetCounts();
        try std.testing.expectError(Error.UnsupportedOperation, qs.mlx_nax_sdpa.fullSdpaMlxNax(dev_non_nax, &cache, &enc, q_iu, k_iu, v_iu, o_iu, 0.125, true, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_sdpa.fullSdpaMlxNax(dev_nax, &cache, &enc, q_iu, k_iu, v_iu, q_iu, 0.125, true, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_sdpa.fullSdpaMlxNax(dev_nax, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 1, 8, 16, 64 }, &.{ 32768, 4096, 256, 2 }, .bfloat16), k_iu, v_iu, o_iu, 0.125, true, .fast_lossless));
        const q96 = makeBufTensor(0x10000, 0, &.{ 1, 8, 16, 96 }, .bfloat16);
        const k96 = makeBufTensor(0x20000, 0, &.{ 1, 2, 32, 96 }, .bfloat16);
        const v96 = makeBufTensor(0x30000, 0, &.{ 1, 2, 32, 96 }, .bfloat16);
        const o96 = makeBufTensor(0x40000, 0, &.{ 1, 8, 16, 96 }, .bfloat16);
        try std.testing.expectError(Error.UnsupportedOperation, qs.mlx_nax_sdpa.fullSdpaMlxNax(dev_nax, &cache, &enc, q96, k96, v96, o96, 0.125, true, .fast_lossless));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.mlx_nax_sdpa.fullSdpaMlxNax(dev_nax, &cache, &enc, q_iu, k_iu, v_iu, o_iu, 0.125, true, .fast_lossless);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try expectAllInKernelList(CountingMock.dispatchedPipelines(), qs.mlx_nax_sdpa.full_sdpa_nax_right_aligned_contract.kernels.get(.metal_nax));
    }

    // 6. mlx_nax_sdpa.splitSdpaMlxNax: single-clause, at_least extent, strided partials, alias, non-NAX, and all 3 D variants.
    {
        const sb = qs.mlx_sdpa_stock.planSplitNax(dev_nax.info, 1, 16, 2, 4, 256, 64);
        const q_iu = makeStridedTensor(0x10000, 0, &.{ 1, 16, 4, 64 }, &.{ 8192, 512, 128, 1 }, .bfloat16);
        const k = makeBufTensor(0x20000, 0, &.{ 1, 2, 256, 64 }, .bfloat16);
        const v = makeBufTensor(0x30000, 0, &.{ 1, 2, 256, 64 }, .bfloat16);
        const sm_elems: i32 = @intCast(1 * 16 * 4 * sb.blocks);
        const p_elems: i32 = sm_elems * 64;
        const partials = makeBufTensor(0x40000, 0, &.{p_elems}, .float32);
        const sums = makeBufTensor(0x50000, 0, &.{sm_elems}, .float32);
        const maxs = makeBufTensor(0x60000, 0, &.{sm_elems}, .float32);
        const o_iu = makeStridedTensor(0x70000, 0, &.{ 1, 16, 4, 64 }, &.{ 8192, 512, 128, 1 }, .bfloat16);

        CountingMock.resetCounts();
        try std.testing.expectError(Error.UnsupportedOperation, qs.mlx_nax_sdpa.splitSdpaMlxNax(dev_non_nax, &cache, &enc, q_iu, k, v, partials, sums, maxs, o_iu, 0.125, true, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_sdpa.splitSdpaMlxNax(dev_nax, &cache, &enc, q_iu, k, v, makeBufTensor(0x40000, 0, &.{p_elems - 1}, .float32), sums, maxs, o_iu, 0.125, true, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_sdpa.splitSdpaMlxNax(dev_nax, &cache, &enc, q_iu, k, v, partials, makeBufTensor(0x50000, 0, &.{sm_elems - 1}, .float32), maxs, o_iu, 0.125, true, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_sdpa.splitSdpaMlxNax(dev_nax, &cache, &enc, q_iu, k, v, partials, sums, makeBufTensor(0x60000, 0, &.{sm_elems - 1}, .float32), o_iu, 0.125, true, .fast_lossless));
        try std.testing.expectError(Error.InvalidDType, qs.mlx_nax_sdpa.splitSdpaMlxNax(dev_nax, &cache, &enc, q_iu, k, v, makeBufTensor(0x40000, 0, &.{p_elems}, .bfloat16), sums, maxs, o_iu, 0.125, true, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_sdpa.splitSdpaMlxNax(dev_nax, &cache, &enc, q_iu, k, v, makeStridedTensor(0x40000, 0, &.{p_elems}, &.{2}, .float32), sums, maxs, o_iu, 0.125, true, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.mlx_nax_sdpa.splitSdpaMlxNax(dev_nax, &cache, &enc, q_iu, k, v, partials, sums, sums, o_iu, 0.125, true, .fast_lossless));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        for ([_]i32{ 64, 128, 256 }) |d| {
            const qd = makeBufTensor(0x10000, 0, &.{ 1, 16, 4, d }, .bfloat16);
            const kd = makeBufTensor(0x20000, 0, &.{ 1, 2, 256, d }, .bfloat16);
            const vd = makeBufTensor(0x30000, 0, &.{ 1, 2, 256, d }, .bfloat16);
            const pd = makeBufTensor(0x40000, 0, &.{sm_elems * d + 16}, .float32);
            const sd = makeBufTensor(0x50000, 0, &.{sm_elems + 8}, .float32);
            const md = makeBufTensor(0x60000, 0, &.{sm_elems + 8}, .float32);
            const od = makeBufTensor(0x70000, 0, &.{ 1, 16, 4, d }, .bfloat16);
            CountingMock.resetCounts();
            try qs.mlx_nax_sdpa.splitSdpaMlxNax(dev_nax, &cache, &enc, qd, kd, vd, pd, sd, md, od, 0.125, true, .fast_lossless);
            try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
            try expectAllInKernelList(CountingMock.dispatchedPipelines(), qs.mlx_nax_sdpa.split_sdpa_nax_contract.kernels.get(.metal_nax));
        }
    }
}

test "op_contract: ops rmsNorm and embedTakeTile refuse strided views and aliases with zero dispatches" {
    CountingMock.resetAll();

    const metal_vt = CountingMock.makeVTable(.metal);
    const metal_dev: qs.Device = .{ .vt = &metal_vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const metal_stream: qs.Stream = .{ .vt = &metal_vt, .raw = @ptrFromInt(0x2000) };
    const cuda_vt = CountingMock.makeVTable(.cuda);
    const cuda_dev: qs.Device = .{ .vt = &cuda_vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();

    var cb = try qs.CommandBuffer.begin(metal_stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    // 1. ops.rmsNorm: strided x, strided weight, strided out must fail with InvalidShape and 0 dispatches
    //    on Metal fast_lossless, Metal mlx, and CUDA routes.
    for ([_]DType{ .bfloat16, .float32 }) |dt| {
        const x_ok = makeBufTensor(0x10000, 0, &.{ 2, 8 }, dt);
        const w_ok = makeBufTensor(0x20000, 0, &.{8}, dt);
        const o_ok = makeBufTensor(0x30000, 0, &.{ 2, 8 }, dt);
        const x_str = makeStridedTensor(0x10000, 0, &.{ 2, 8 }, &.{ 16, 1 }, dt);
        const w_str = makeStridedTensor(0x20000, 0, &.{8}, &.{2}, dt);
        const o_str = makeStridedTensor(0x30000, 0, &.{ 2, 8 }, &.{ 16, 1 }, dt);

        for ([_]qs.types.MathOrder{ .fast_lossless, .mlx }) |ord| {
            CountingMock.resetCounts();
            try std.testing.expectError(Error.InvalidShape, qs.ops.rmsNorm(metal_dev, &cache, &enc, x_str, w_ok, o_ok, 1e-5, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.rmsNorm(metal_dev, &cache, &enc, x_ok, w_str, o_ok, 1e-5, ord));
            try std.testing.expectError(Error.InvalidShape, qs.ops.rmsNorm(metal_dev, &cache, &enc, x_ok, w_ok, o_str, 1e-5, ord));
            try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
        }

        // CUDA route: strided inputs must return InvalidShape (not UnsupportedOperation) with 0 dispatches.
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ops.rmsNorm(cuda_dev, &cache, &enc, x_str, w_ok, o_ok, 1e-5, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.ops.rmsNorm(cuda_dev, &cache, &enc, x_ok, w_str, o_ok, 1e-5, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.ops.rmsNorm(cuda_dev, &cache, &enc, x_ok, w_ok, o_str, 1e-5, .fast_lossless));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // 2. ops.embedTakeTile: strided table/ids/out and aliasing refused with InvalidShape and 0 dispatches
    //    across vec16 bf16, scalar bf16, and scalar f32 routes.
    const EmbedCase = struct { dt: DType, h: i32, tc: u32 };
    for ([_]EmbedCase{
        .{ .dt = .bfloat16, .h = 16, .tc = 1 },
        .{ .dt = .bfloat16, .h = 12, .tc = 1 },
        .{ .dt = .bfloat16, .h = 16, .tc = 2 },
        .{ .dt = .float32, .h = 8, .tc = 1 },
    }) |ec| {
        const t_ok = makeBufTensor(0x40000, 0, &.{ 4, ec.h }, ec.dt);
        const t_str = makeStridedTensor(0x40000, 0, &.{ 4, ec.h }, &.{ @as(i64, ec.h) * 2, 1 }, ec.dt);
        const ids_ok = makeBufTensor(0x50000, 0, &.{2}, .int32);
        const ids_str = makeStridedTensor(0x50000, 0, &.{2}, &.{2}, .int32);
        const out_w: i32 = ec.h * @as(i32, @intCast(ec.tc));
        const out_ok = makeBufTensor(0x60000, 0, &.{ 2, out_w }, ec.dt);
        const out_str = makeStridedTensor(0x60000, 0, &.{ 2, out_w }, &.{ @as(i64, out_w) * 2, 1 }, ec.dt);
        const out_alias = makeBufTensor(0x40000, 0, &.{ 2, out_w }, ec.dt);

        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ops.embedTakeTile(metal_dev, &cache, &enc, t_str, ids_ok, out_ok, ec.tc));
        try std.testing.expectError(Error.InvalidShape, qs.ops.embedTakeTile(metal_dev, &cache, &enc, t_ok, ids_str, out_ok, ec.tc));
        try std.testing.expectError(Error.InvalidShape, qs.ops.embedTakeTile(metal_dev, &cache, &enc, t_ok, ids_ok, out_str, ec.tc));
        try std.testing.expectError(Error.InvalidShape, qs.ops.embedTakeTile(metal_dev, &cache, &enc, t_ok, ids_ok, out_alias, ec.tc));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
}

test "op_contract: ops tileBf16 refuses strided layouts, short extents, bad dtypes, and aliasing with zero dispatches" {
    CountingMock.resetAll();

    const metal_vt = CountingMock.makeVTable(.metal);
    const metal_dev: qs.Device = .{ .vt = &metal_vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const metal_stream: qs.Stream = .{ .vt = &metal_vt, .raw = @ptrFromInt(0x2000) };
    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();

    var cb = try qs.CommandBuffer.begin(metal_stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    const s_ok = makeBufTensor(0x70000, 0, &.{ 2, 4 }, .bfloat16);
    const d_ok = makeBufTensor(0x80000, 0, &.{ 2, 3, 4 }, .bfloat16);
    const s_str = makeStridedTensor(0x70000, 0, &.{ 2, 4 }, &.{ 8, 1 }, .bfloat16);
    const d_str = makeStridedTensor(0x80000, 0, &.{ 2, 3, 4 }, &.{ 24, 8, 1 }, .bfloat16);
    const d_alias = makeBufTensor(0x70000, 0, &.{ 2, 3, 4 }, .bfloat16);
    const s_f32 = makeBufTensor(0x70000, 0, &.{ 2, 4 }, .float32);

    CountingMock.resetCounts();
    try std.testing.expectError(Error.InvalidShape, qs.ops.tileBf16(metal_dev, &cache, &enc, s_str, d_ok, 2, 4, 3));
    try std.testing.expectError(Error.InvalidShape, qs.ops.tileBf16(metal_dev, &cache, &enc, s_ok, d_str, 2, 4, 3));
    try std.testing.expectError(Error.InvalidShape, qs.ops.tileBf16(metal_dev, &cache, &enc, makeBufTensor(0x70000, 0, &.{7}, .bfloat16), d_ok, 2, 4, 3));
    try std.testing.expectError(Error.InvalidShape, qs.ops.tileBf16(metal_dev, &cache, &enc, s_ok, makeBufTensor(0x80000, 0, &.{23}, .bfloat16), 2, 4, 3));
    try std.testing.expectError(Error.InvalidDType, qs.ops.tileBf16(metal_dev, &cache, &enc, s_f32, d_ok, 2, 4, 3));
    try std.testing.expectError(Error.InvalidShape, qs.ops.tileBf16(metal_dev, &cache, &enc, s_ok, d_alias, 2, 4, 3));
    try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
}

test "op_contract: ops elemwiseBroadcast refuses strided output, shape mismatch, bad dtypes, and forbidden aliases with zero dispatches" {
    CountingMock.resetAll();

    const metal_vt = CountingMock.makeVTable(.metal);
    const metal_dev: qs.Device = .{ .vt = &metal_vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const metal_stream: qs.Stream = .{ .vt = &metal_vt, .raw = @ptrFromInt(0x2000) };
    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();

    var cb = try qs.CommandBuffer.begin(metal_stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    for ([_]DType{ .bfloat16, .float32 }) |dt| {
        const a = makeBufTensor(0x90000, 0, &.{ 2, 8 }, dt);
        const b = makeBufTensor(0xa0000, 0, &.{ 2, 8 }, dt);
        const out = makeBufTensor(0xb0000, 0, &.{ 2, 8 }, dt);
        const a_bcast = makeBufTensor(0x90000, 0, &.{ 1, 8 }, dt);
        const out_str = makeStridedTensor(0xb0000, 0, &.{ 2, 8 }, &.{ 16, 1 }, dt);
        const out_partial_a = makeBufTensor(0x90000, 4, &.{ 2, 8 }, dt);
        const out_alias_a_bcast = makeBufTensor(0x90000, 0, &.{ 2, 8 }, dt);
        const a_bad = makeBufTensor(0x90000, 0, &.{ 2, 3 }, dt);

        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ops.elemwiseBroadcast(metal_dev, &cache, &enc, a, b, out_str, .add));
        try std.testing.expectError(Error.InvalidShape, qs.ops.elemwiseBroadcast(metal_dev, &cache, &enc, a_bad, b, out, .add));
        try std.testing.expectError(Error.InvalidShape, qs.ops.elemwiseBroadcast(metal_dev, &cache, &enc, a, b, b, .sub));
        try std.testing.expectError(Error.InvalidShape, qs.ops.elemwiseBroadcast(metal_dev, &cache, &enc, a, b, out_partial_a, .sub));
        try std.testing.expectError(Error.InvalidShape, qs.ops.elemwiseBroadcast(metal_dev, &cache, &enc, a_bcast, b, out_alias_a_bcast, .add));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    CountingMock.resetCounts();
    try std.testing.expectError(
        Error.InvalidDType,
        qs.ops.elemwiseBroadcast(
            metal_dev,
            &cache,
            &enc,
            makeBufTensor(0x90000, 0, &.{ 2, 8 }, .float16),
            makeBufTensor(0xa0000, 0, &.{ 2, 8 }, .float16),
            makeBufTensor(0xb0000, 0, &.{ 2, 8 }, .float16),
            .add,
        ),
    );
    try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
}

fn expectDispatchedInRoute(comptime Contract: type, contract: *const Contract, route: Contract.RouteType, dispatched: []const []const u8) !void {
    try std.testing.expect(dispatched.len > 0);
    const allowed = contract.kernels.get(route);
    for (dispatched) |name| {
        var found = false;
        for (allowed) |k| {
            if (std.mem.eql(u8, name, k)) {
                found = true;
                break;
            }
        }
        if (!found) return error.UnexpectedKernelForRoute;
    }
}

test "op_contract ops layout/norm/copy/kv: single-clause refusals, at_least extents, aliasing, and zero dispatches" {
    CountingMock.resetAll();

    const vt = CountingMock.makeVTable(.metal);
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };
    const cuda_vt = CountingMock.makeVTable(.cuda);
    const cuda_dev: qs.Device = .{ .vt = &cuda_vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const hip_vt = CountingMock.makeVTable(.hip);
    const hip_dev: qs.Device = .{ .vt = &hip_vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();

    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    // 1. rmsNorm: at_least weight & out, exact in-place x==out, partial overlap, CUDA capability & alignment.
    {
        const x = makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16);
        const w = makeBufTensor(0x20000, 0, &.{8}, .bfloat16);
        const out = makeBufTensor(0x30000, 0, &.{ 2, 8 }, .bfloat16);

        CountingMock.resetCounts();
        // Short weight (7 < 8), oversized weight (12 > 8), 2-D weight ([2, 4]), and short out (15 < 16) refused (#318).
        try std.testing.expectError(Error.InvalidShape, qs.ops.rmsNorm(dev, &cache, &enc, x, makeBufTensor(0x20000, 0, &.{7}, .bfloat16), out, 1e-5, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.ops.rmsNorm(dev, &cache, &enc, x, makeBufTensor(0x20000, 0, &.{12}, .bfloat16), out, 1e-5, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.ops.rmsNorm(dev, &cache, &enc, x, makeBufTensor(0x20000, 0, &.{ 2, 4 }, .bfloat16), out, 1e-5, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.ops.rmsNorm(dev, &cache, &enc, x, w, makeBufTensor(0x30000, 0, &.{15}, .bfloat16), 1e-5, .fast_lossless));
        // Partial overlap out/x and out overlapping weight refused.
        try std.testing.expectError(Error.InvalidShape, qs.ops.rmsNorm(dev, &cache, &enc, x, w, makeBufTensor(0x10000, 2, &.{ 2, 8 }, .bfloat16), 1e-5, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.ops.rmsNorm(dev, &cache, &enc, x, w, makeBufTensor(0x20000, 0, &.{ 2, 8 }, .bfloat16), 1e-5, .fast_lossless));
        // Wrong dtype (int32), mismatched weight dtype, float16 on CUDA, rank 0, H == 0 refused.
        try std.testing.expectError(Error.InvalidDType, qs.ops.rmsNorm(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 8 }, .int32), null, makeBufTensor(0x30000, 0, &.{ 2, 8 }, .int32), 1e-5, .fast_lossless));
        try std.testing.expectError(Error.InvalidDType, qs.ops.rmsNorm(cuda_dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 8 }, .float16), null, makeBufTensor(0x30000, 0, &.{ 2, 8 }, .float16), 1e-5, .fast_lossless));
        try std.testing.expectError(Error.InvalidDType, qs.ops.rmsNorm(dev, &cache, &enc, x, makeBufTensor(0x20000, 0, &.{8}, .float32), out, 1e-5, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.ops.rmsNorm(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{}, .bfloat16), null, out, 1e-5, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.ops.rmsNorm(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 0 }, .bfloat16), null, out, 1e-5, .fast_lossless));
        // CUDA misaligned byte_offset -> InvalidShape; CUDA inline -> UnsupportedOperation; CUDA mlx order -> UnsupportedOperation; HIP -> UnsupportedOperation.
        try std.testing.expectError(Error.InvalidShape, qs.ops.rmsNorm(cuda_dev, &cache, &enc, makeBufTensor(0x10000, 1, &.{ 2, 8 }, .bfloat16), w, out, 1e-5, .fast_lossless));
        var inline_w_data = [_]u16{ 1, 2, 3, 4, 5, 6, 7, 8 };
        const w_inline = try Tensor.initInline(&inline_w_data, &.{8}, .bfloat16);
        try std.testing.expectError(Error.UnsupportedOperation, qs.ops.rmsNorm(cuda_dev, &cache, &enc, x, w_inline, out, 1e-5, .fast_lossless));
        try std.testing.expectError(Error.UnsupportedOperation, qs.ops.rmsNorm(hip_dev, &cache, &enc, x, w, out, 1e-5, .fast_lossless));
        try std.testing.expectError(Error.UnsupportedOperation, qs.ops.rmsNorm(cuda_dev, &cache, &enc, x, w, out, 1e-5, .mlx));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // Exact 1-D weight, larger out (24 >= 16), float16 on Metal, and exact in-place out == x accepted.
        CountingMock.resetCounts();
        try qs.ops.rmsNorm(dev, &cache, &enc, x, w, makeBufTensor(0x30000, 0, &.{24}, .bfloat16), 1e-5, .fast_lossless);
        try qs.ops.rmsNorm(dev, &cache, &enc, x, w, x, 1e-5, .fast_lossless);
        try qs.ops.rmsNorm(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 8 }, .float16), makeBufTensor(0x20000, 0, &.{8}, .float16), makeBufTensor(0x30000, 0, &.{ 2, 8 }, .float16), 1e-5, .fast_lossless);
        try std.testing.expectEqual(@as(usize, 3), CountingMock.dispatch_calls);

        // #318 item 4: MLX-order rmsNorm reads pso.max_tg_threads for H > 4096 (never hardcoded 1024).
        {
            var cache_512 = qs.PipelineCache.init(std.testing.allocator);
            defer cache_512.deinit();
            CountingMock.resetAll();
            CountingMock.mock_max_threads_per_block = 512;
            defer CountingMock.mock_max_threads_per_block = 1024;
            const x_big = makeBufTensor(0x10000, 0, &.{ 2, 8192 }, .bfloat16);
            const w_big = makeBufTensor(0x40000, 0, &.{8192}, .bfloat16);
            const o_big = makeBufTensor(0x80000, 0, &.{ 2, 8192 }, .bfloat16);
            try qs.ops.rmsNorm(dev, &cache_512, &enc, x_big, w_big, o_big, 1e-5, .mlx);
            try std.testing.expectEqual(@as(u32, 512), CountingMock.last_block_dims[0]);
            // H <= 4096 needing more than pso.max_tg_threads also clamps to pso.max_tg_threads.
            const x_4k = makeBufTensor(0x10000, 0, &.{ 2, 4096 }, .bfloat16);
            const w_4k = makeBufTensor(0x40000, 0, &.{4096}, .bfloat16);
            const o_4k = makeBufTensor(0x80000, 0, &.{ 2, 4096 }, .bfloat16);
            try qs.ops.rmsNorm(dev, &cache_512, &enc, x_4k, w_4k, o_4k, 1e-5, .mlx);
            try std.testing.expectEqual(@as(u32, 512), CountingMock.last_block_dims[0]);
            // Small H=128 uses ceil(128/4)=32 threads, not max_tg_threads.
            const x_sm = makeBufTensor(0x10000, 0, &.{ 2, 128 }, .bfloat16);
            const w_sm = makeBufTensor(0x40000, 0, &.{128}, .bfloat16);
            const o_sm = makeBufTensor(0x80000, 0, &.{ 2, 128 }, .bfloat16);
            try qs.ops.rmsNorm(dev, &cache_512, &enc, x_sm, w_sm, o_sm, 1e-5, .mlx);
            try std.testing.expectEqual(@as(u32, 32), CountingMock.last_block_dims[0]);
        }
    }

    // 2. embedTakeTile / takeAxisVec16Bf16: at_least out extent, alias, bad dtypes, tile_copies == 0, H%16!=0.
    {
        const tbl = makeBufTensor(0x10000, 0, &.{ 4, 16 }, .bfloat16);
        const ids = makeBufTensor(0x20000, 0, &.{2}, .int32);
        const out = makeBufTensor(0x30000, 0, &.{ 2, 16 }, .bfloat16);

        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ops.embedTakeTile(dev, &cache, &enc, tbl, ids, makeBufTensor(0x30000, 0, &.{31}, .bfloat16), 1));
        try std.testing.expectError(Error.InvalidShape, qs.ops.embedTakeTile(dev, &cache, &enc, tbl, ids, out, 0));
        try std.testing.expectError(Error.InvalidShape, qs.ops.embedTakeTile(dev, &cache, &enc, tbl, ids, makeBufTensor(0x10000, 0, &.{ 2, 16 }, .bfloat16), 1));
        try std.testing.expectError(Error.InvalidDType, qs.ops.embedTakeTile(dev, &cache, &enc, tbl, makeBufTensor(0x20000, 0, &.{2}, .uint32), out, 1));
        try std.testing.expectError(Error.InvalidShape, qs.ops.takeAxisVec16Bf16(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 4, 12 }, .bfloat16), ids, out));
        try std.testing.expectError(Error.InvalidShape, qs.ops.takeAxisVec16Bf16(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 4, 16 }, &.{ 32, 1 }, .bfloat16), ids, out));
        try std.testing.expectError(Error.UnsupportedOperation, qs.ops.takeAxisVec16Bf16(cuda_dev, &cache, &enc, tbl, ids, out));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // Larger out accepted.
        CountingMock.resetCounts();
        try qs.ops.embedTakeTile(dev, &cache, &enc, tbl, ids, makeBufTensor(0x30000, 0, &.{40}, .bfloat16), 1);
        try qs.ops.takeAxisVec16Bf16(dev, &cache, &enc, tbl, makeBufTensor(0x20000, 0, &.{2}, .uint32), makeBufTensor(0x30000, 0, &.{40}, .bfloat16));
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
    }

    // 3. stridedSliceCopyBf16 & tileBf16: strided refused, alias refused, at_least short refused / larger accepted.
    {
        const s = makeBufTensor(0x10000, 0, &.{ 2, 4, 8 }, .bfloat16);
        const d = makeBufTensor(0x20000, 0, &.{ 4, 8 }, .bfloat16);
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ops.stridedSliceCopyBf16(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 2, 4, 8 }, &.{ 64, 8, 1 }, .bfloat16), d, 2, 4, 1, 2, 8));
        try std.testing.expectError(Error.InvalidShape, qs.ops.stridedSliceCopyBf16(dev, &cache, &enc, s, makeBufTensor(0x10000, 0, &.{ 4, 8 }, .bfloat16), 2, 4, 1, 2, 8));
        try std.testing.expectError(Error.InvalidShape, qs.ops.stridedSliceCopyBf16(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{63}, .bfloat16), d, 2, 4, 1, 2, 8));
        try std.testing.expectError(Error.InvalidShape, qs.ops.stridedSliceCopyBf16(dev, &cache, &enc, s, makeBufTensor(0x20000, 0, &.{31}, .bfloat16), 2, 4, 1, 2, 8));
        try std.testing.expectError(Error.InvalidShape, qs.ops.stridedSliceCopyBf16(dev, &cache, &enc, s, d, 2, 4, 3, 2, 8));
        try std.testing.expectError(Error.InvalidShape, qs.ops.tileBf16(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 2, 4 }, &.{ 8, 1 }, .bfloat16), d, 2, 4, 3));
        try std.testing.expectError(Error.InvalidShape, qs.ops.tileBf16(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{7}, .bfloat16), d, 2, 4, 3));
        try std.testing.expectError(Error.InvalidShape, qs.ops.tileBf16(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{8}, .bfloat16), makeBufTensor(0x20000, 0, &.{23}, .bfloat16), 2, 4, 3));
        try std.testing.expectError(Error.InvalidShape, qs.ops.tileBf16(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{8}, .bfloat16), makeBufTensor(0x10000, 0, &.{24}, .bfloat16), 2, 4, 3));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.ops.stridedSliceCopyBf16(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{70}, .bfloat16), makeBufTensor(0x20000, 0, &.{40}, .bfloat16), 2, 4, 1, 2, 8);
        try qs.ops.tileBf16(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{12}, .bfloat16), makeBufTensor(0x20000, 0, &.{30}, .bfloat16), 2, 4, 3);
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
    }

    // 4. concatAxis2 & concatAxis: aliasing (incl. 3rd input overlapping out), strided, at_least extents.
    {
        const a = makeBufTensor(0x10000, 0, &.{ 2, 3, 8 }, .bfloat16);
        const b = makeBufTensor(0x20000, 0, &.{ 2, 5, 8 }, .bfloat16);
        const c = makeBufTensor(0x30000, 0, &.{ 2, 2, 8 }, .bfloat16);
        const out2 = makeBufTensor(0x40000, 0, &.{ 2, 8, 8 }, .bfloat16);
        const out3 = makeBufTensor(0x50000, 0, &.{ 2, 10, 8 }, .bfloat16);

        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, qs.ops.concatAxis2(dev, &cache, &enc, a, b, makeBufTensor(0x20000, 0, &.{ 2, 8, 8 }, .bfloat16), 2, 3, 5, 8));
        try std.testing.expectError(Error.InvalidShape, qs.ops.concatAxis2(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{47}, .bfloat16), b, out2, 2, 3, 5, 8));
        try std.testing.expectError(Error.InvalidShape, qs.ops.concatAxis2(dev, &cache, &enc, a, b, makeBufTensor(0x40000, 0, &.{127}, .bfloat16), 2, 3, 5, 8));
        try std.testing.expectError(Error.InvalidDType, qs.ops.concatAxis2(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 3, 8 }, .int64), makeBufTensor(0x20000, 0, &.{ 2, 5, 8 }, .int64), makeBufTensor(0x40000, 0, &.{ 2, 8, 8 }, .int64), 2, 3, 5, 8));
        // 3rd input overlapping out must be refused before ANY dispatch!
        const c_alias_out = makeBufTensor(0x50000, 16, &.{ 2, 2, 8 }, .bfloat16);
        try std.testing.expectError(Error.InvalidShape, qs.ops.concatAxis(dev, &cache, &enc, &.{ a, b, c_alias_out }, out3, 1));
        try std.testing.expectError(Error.InvalidShape, qs.ops.concatAxis(dev, &cache, &enc, &.{}, out3, 1));
        try std.testing.expectError(Error.InvalidShape, qs.ops.concatAxis(dev, &cache, &enc, &.{ a, makeStridedTensor(0x20000, 0, &.{ 2, 5, 8 }, &.{ 80, 8, 1 }, .bfloat16), c }, out3, 1));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.ops.concatAxis2(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{50}, .bfloat16), makeBufTensor(0x20000, 0, &.{90}, .bfloat16), makeBufTensor(0x40000, 0, &.{140}, .bfloat16), 2, 3, 5, 8);
        try qs.ops.concatAxis(dev, &cache, &enc, &.{ a, b, c }, out3, 1);
        try std.testing.expectEqual(@as(usize, 4), CountingMock.dispatch_calls);
    }

    // 5. elemwiseBf16, elemwiseBroadcast, cast, sigmoid, fill*, copyStrided.
    {
        const a = makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16);
        const b = makeBufTensor(0x20000, 0, &.{ 2, 8 }, .bfloat16);
        const out = makeBufTensor(0x30000, 0, &.{ 2, 8 }, .bfloat16);
        const out_f32 = makeBufTensor(0x40000, 0, &.{ 2, 8 }, .float32);

        CountingMock.resetCounts();
        // Partial overlap on elemwiseBf16 refused; out == b refused.
        try std.testing.expectError(Error.InvalidShape, qs.ops.elemwiseBf16(dev, &cache, &enc, a, b, makeBufTensor(0x10000, 2, &.{ 2, 8 }, .bfloat16), .add));
        try std.testing.expectError(Error.InvalidShape, qs.ops.elemwiseBf16(dev, &cache, &enc, a, b, b, .add));
        try std.testing.expectError(Error.InvalidShape, qs.ops.elemwiseBf16(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 2, 8 }, &.{ 16, 1 }, .bfloat16), b, out, .add));
        // elemwiseBroadcast: strided out refused; incompatible broadcast shape refused.
        try std.testing.expectError(Error.InvalidShape, qs.ops.elemwiseBroadcast(dev, &cache, &enc, a, b, makeStridedTensor(0x30000, 0, &.{ 2, 8 }, &.{ 16, 1 }, .bfloat16), .add));
        try std.testing.expectError(Error.InvalidShape, qs.ops.elemwiseBroadcast(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 3 }, .bfloat16), b, out, .add));
        // cast: bf16 -> f32 aliasing src refused; unsupported dtype pair refused.
        try std.testing.expectError(Error.InvalidShape, qs.ops.cast(dev, &cache, &enc, a, makeBufTensor(0x10000, 0, &.{ 2, 8 }, .float32)));
        try std.testing.expectError(Error.InvalidDType, qs.ops.cast(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 8 }, .float16), out_f32));
        // sigmoid: partial overlap refused; strided refused.
        try std.testing.expectError(Error.InvalidShape, qs.ops.sigmoid(dev, &cache, &enc, a, makeBufTensor(0x10000, 2, &.{ 2, 8 }, .bfloat16), .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.ops.sigmoid(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 2, 8 }, &.{ 16, 1 }, .bfloat16), out, .fast_lossless));
        // fillAny: NaN / negative for uint32 refused; strided fill refused.
        try std.testing.expectError(Error.InvalidShape, qs.ops.fillAny(dev, &cache, &enc, makeBufTensor(0x30000, 0, &.{8}, .uint32), -1.0));
        try std.testing.expectError(Error.InvalidShape, qs.ops.fillAny(dev, &cache, &enc, makeBufTensor(0x30000, 0, &.{8}, .int32), std.math.nan(f32)));
        try std.testing.expectError(Error.InvalidShape, qs.ops.fillBf16(dev, &cache, &enc, makeStridedTensor(0x30000, 0, &.{8}, &.{2}, .bfloat16), 1.0));
        // copyStrided: in-place transpose (dst == src buffer) refused; strided dst refused.
        try std.testing.expectError(Error.InvalidShape, qs.ops.copyStrided(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 8, 8 }, &.{ 1, 8 }, .bfloat16), makeBufTensor(0x10000, 0, &.{ 8, 8 }, .bfloat16)));
        try std.testing.expectError(Error.InvalidShape, qs.ops.copyStrided(dev, &cache, &enc, a, makeStridedTensor(0x30000, 0, &.{ 2, 8 }, &.{ 16, 1 }, .bfloat16)));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // Exact in-place out == a on elemwiseBf16, elemwiseBroadcast, and dst == src on sigmoid accepted.
        CountingMock.resetCounts();
        try qs.ops.elemwiseBf16(dev, &cache, &enc, a, b, a, .add);
        try qs.ops.elemwiseBroadcast(dev, &cache, &enc, a, b, a, .sub);
        try qs.ops.sigmoid(dev, &cache, &enc, a, a, .fast_lossless);
        try std.testing.expectEqual(@as(usize, 3), CountingMock.dispatch_calls);
    }

    // 6. rope, ropeDynamic, reduceAxis, softmaxAxisPrecise, sliceUpdate, kvAppendBf16, kvAppendPairBf16.
    {
        const rx = makeBufTensor(0x10000, 0, &.{ 2, 4, 3, 8 }, .bfloat16);
        const rout = makeBufTensor(0x20000, 0, &.{ 2, 4, 3, 8 }, .bfloat16);
        const roff = makeBufTensor(0x30000, 0, &.{2}, .int32);

        CountingMock.resetCounts();
        // rope: inner stride 2 refused, strided out refused, partial overlap refused, odd dims refused, bad base refused.
        try std.testing.expectError(Error.InvalidShape, qs.ops.rope(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 2, 4, 3, 8 }, &.{ 192, 48, 16, 2 }, .bfloat16), rout, 8, false, 10000.0, 1.0, 0, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.ops.rope(dev, &cache, &enc, rx, makeStridedTensor(0x20000, 0, &.{ 2, 4, 3, 8 }, &.{ 192, 48, 16, 1 }, .bfloat16), 8, false, 10000.0, 1.0, 0, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.ops.rope(dev, &cache, &enc, rx, makeBufTensor(0x10000, 2, &.{ 2, 4, 3, 8 }, .bfloat16), 8, false, 10000.0, 1.0, 0, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.ops.rope(dev, &cache, &enc, rx, rout, 7, false, 10000.0, 1.0, 0, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.ops.rope(dev, &cache, &enc, rx, rout, 8, false, 0.0, 1.0, 0, .fast_lossless));
        // ropeDynamic: strided offsets refused, bad offsets length refused.
        try std.testing.expectError(Error.InvalidShape, qs.ops.ropeDynamic(dev, &cache, &enc, rx, makeStridedTensor(0x30000, 0, &.{2}, &.{2}, .int32), rout, 8, false, 10000.0, 1.0, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.ops.ropeDynamic(dev, &cache, &enc, rx, makeBufTensor(0x30000, 0, &.{3}, .int32), rout, 8, false, 10000.0, 1.0, .fast_lossless));
        // reduceAxis: short dst refused, i32 logsumexp refused, strided src refused, alias refused.
        try std.testing.expectError(Error.InvalidShape, qs.ops.reduceAxis(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16), makeBufTensor(0x20000, 0, &.{1}, .bfloat16), 1, .sum, .fast_lossless));
        try std.testing.expectError(Error.InvalidDType, qs.ops.reduceAxis(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 8 }, .int32), makeBufTensor(0x20000, 0, &.{2}, .int32), 1, .logsumexp, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.ops.reduceAxis(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 2, 8 }, &.{ 16, 1 }, .bfloat16), makeBufTensor(0x20000, 0, &.{2}, .bfloat16), 1, .sum, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.ops.reduceAxis(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16), makeBufTensor(0x10000, 0, &.{2}, .bfloat16), 1, .sum, .fast_lossless));
        // softmaxAxisPrecise: wrong dst count, strided src, alias refused.
        try std.testing.expectError(Error.InvalidShape, qs.ops.softmaxAxisPrecise(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 7 }, .bfloat16), 1, true, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.ops.softmaxAxisPrecise(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 2, 8 }, &.{ 16, 1 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 8 }, .bfloat16), 1, true, .fast_lossless));
        try std.testing.expectError(Error.InvalidShape, qs.ops.softmaxAxisPrecise(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16), makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16), 1, true, .fast_lossless));
        // sliceUpdate: out-of-bounds start and alias dst==update refused.
        try std.testing.expectError(Error.InvalidShape, qs.ops.sliceUpdate(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 4, 8 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 4 }, .bfloat16), &.{ 3, 0 }));
        try std.testing.expectError(Error.InvalidShape, qs.ops.sliceUpdate(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 4, 8 }, .bfloat16), makeBufTensor(0x10000, 0, &.{ 2, 4 }, .bfloat16), &.{ 0, 0 }));
        // kvAppendBf16 & kvAppendPairBf16: src/dst overlap, k_dst/v_dst overlap, inner stride 2, step OOB, split-route bad V with 0 dispatches!
        const ks = makeBufTensor(0x10000, 0, &.{ 1, 2, 2, 8 }, .bfloat16);
        const vs = makeBufTensor(0x20000, 0, &.{ 1, 2, 2, 8 }, .bfloat16);
        const kd = makeBufTensor(0x30000, 0, &.{ 1, 2, 4, 8 }, .bfloat16);
        const vd = makeBufTensor(0x40000, 0, &.{ 1, 2, 4, 8 }, .bfloat16);
        try std.testing.expectError(Error.InvalidShape, qs.ops.kvAppendBf16(dev, &cache, &enc, ks, makeBufTensor(0x10000, 0, &.{ 1, 2, 4, 8 }, .bfloat16), 0));
        try std.testing.expectError(Error.InvalidShape, qs.ops.kvAppendBf16(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 1, 2, 2, 8 }, &.{ 64, 32, 16, 2 }, .bfloat16), kd, 0));
        try std.testing.expectError(Error.InvalidShape, qs.ops.kvAppendBf16(dev, &cache, &enc, ks, kd, 3));
        try std.testing.expectError(Error.InvalidShape, qs.ops.kvAppendPairBf16(dev, &cache, &enc, ks, vs, kd, kd, 0));
        try std.testing.expectError(Error.InvalidShape, qs.ops.kvAppendPairBf16(dev, &cache, &enc, ks, makeBufTensor(0x20000, 0, &.{ 1, 2, 3, 8 }, .bfloat16), kd, vd, 2));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // Positive: rope exact in-place & inner-unit strided input; reduceAxis larger dst; ropeDynamic valid offsets.
        CountingMock.resetCounts();
        try qs.ops.rope(dev, &cache, &enc, rx, rx, 8, false, 10000.0, 1.0, 0, .fast_lossless);
        try qs.ops.rope(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 2, 4, 3, 8 }, &.{ 192, 48, 16, 1 }, .bfloat16), rout, 8, false, 10000.0, 1.0, 0, .fast_lossless);
        try qs.ops.ropeDynamic(dev, &cache, &enc, rx, roff, rout, 8, false, 10000.0, 1.0, .fast_lossless);
        try qs.ops.reduceAxis(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16), makeBufTensor(0x20000, 0, &.{8}, .bfloat16), 1, .sum, .fast_lossless);
        try std.testing.expectEqual(@as(usize, 4), CountingMock.dispatch_calls);
    }
}

test "op_contract ops route-to-kernel table: every route binds and dispatches only kernels declared for that route" {
    CountingMock.resetAll();

    const vt = CountingMock.makeVTable(.metal);
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };
    const cuda_vt = CountingMock.makeVTable(.cuda);
    const cuda_dev: qs.Device = .{ .vt = &cuda_vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();

    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    // 1. embedTakeTile: all 3 routes (vec16_bf16, scalar_bf16, scalar_f32)
    {
        const ids = makeBufTensor(0x20000, 0, &.{2}, .int32);
        CountingMock.resetCounts();
        try qs.ops.embedTakeTile(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 4, 16 }, .bfloat16), ids, makeBufTensor(0x30000, 0, &.{ 2, 16 }, .bfloat16), 1);
        try expectDispatchedInRoute(@TypeOf(qs.ops.embed_take_tile_contract), &qs.ops.embed_take_tile_contract, .vec16_bf16, CountingMock.dispatchedPipelines());

        CountingMock.resetCounts();
        try qs.ops.embedTakeTile(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 4, 12 }, .bfloat16), ids, makeBufTensor(0x30000, 0, &.{ 2, 12 }, .bfloat16), 1);
        try expectDispatchedInRoute(@TypeOf(qs.ops.embed_take_tile_contract), &qs.ops.embed_take_tile_contract, .scalar_bf16, CountingMock.dispatchedPipelines());

        CountingMock.resetCounts();
        try qs.ops.embedTakeTile(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 4, 8 }, .float32), ids, makeBufTensor(0x30000, 0, &.{ 2, 8 }, .float32), 1);
        try expectDispatchedInRoute(@TypeOf(qs.ops.embed_take_tile_contract), &qs.ops.embed_take_tile_contract, .scalar_f32, CountingMock.dispatchedPipelines());
    }

    // 2. rmsNorm: all 3 routes (metal_fast, metal_mlx, cuda)
    {
        const x = makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16);
        const w = makeBufTensor(0x20000, 0, &.{8}, .bfloat16);
        const o = makeBufTensor(0x30000, 0, &.{ 2, 8 }, .bfloat16);

        CountingMock.resetCounts();
        try qs.ops.rmsNorm(dev, &cache, &enc, x, w, o, 1e-5, .fast_lossless);
        try expectDispatchedInRoute(@TypeOf(qs.ops.rms_norm_contract), &qs.ops.rms_norm_contract, .metal_fast, CountingMock.dispatchedPipelines());

        CountingMock.resetCounts();
        try qs.ops.rmsNorm(dev, &cache, &enc, x, w, o, 1e-5, .mlx);
        try expectDispatchedInRoute(@TypeOf(qs.ops.rms_norm_contract), &qs.ops.rms_norm_contract, .metal_mlx, CountingMock.dispatchedPipelines());

        CountingMock.resetCounts();
        try qs.ops.rmsNorm(cuda_dev, &cache, &enc, x, w, o, 1e-5, .fast_lossless);
        try expectDispatchedInRoute(@TypeOf(qs.ops.rms_norm_contract), &qs.ops.rms_norm_contract, .cuda, CountingMock.dispatchedPipelines());
    }

    // 3. concatAxis2 (vec16, scalar) & concatAxis (pair, place)
    {
        const a16 = makeBufTensor(0x10000, 0, &.{ 2, 3, 8 }, .bfloat16);
        const b16 = makeBufTensor(0x20000, 0, &.{ 2, 5, 8 }, .bfloat16);
        const o16 = makeBufTensor(0x30000, 0, &.{ 2, 8, 8 }, .bfloat16);
        CountingMock.resetCounts();
        try qs.ops.concatAxis2(dev, &cache, &enc, a16, b16, o16, 2, 3, 5, 8);
        try expectDispatchedInRoute(@TypeOf(qs.ops.concat_axis2_contract), &qs.ops.concat_axis2_contract, .vec16, CountingMock.dispatchedPipelines());

        const a3 = makeBufTensor(0x10000, 0, &.{ 2, 3, 3 }, .bfloat16);
        const b3 = makeBufTensor(0x20000, 0, &.{ 2, 5, 3 }, .bfloat16);
        const o3 = makeBufTensor(0x30000, 0, &.{ 2, 8, 3 }, .bfloat16);
        CountingMock.resetCounts();
        try qs.ops.concatAxis2(dev, &cache, &enc, a3, b3, o3, 2, 3, 5, 3);
        try expectDispatchedInRoute(@TypeOf(qs.ops.concat_axis2_contract), &qs.ops.concat_axis2_contract, .scalar, CountingMock.dispatchedPipelines());

        CountingMock.resetCounts();
        try qs.ops.concatAxis(dev, &cache, &enc, &.{ a16, b16 }, o16, 1);
        try expectDispatchedInRoute(@TypeOf(qs.ops.concat_axis_contract), &qs.ops.concat_axis_contract, .pair, CountingMock.dispatchedPipelines());

        const c16 = makeBufTensor(0x40000, 0, &.{ 2, 2, 8 }, .bfloat16);
        const o16_3 = makeBufTensor(0x50000, 0, &.{ 2, 10, 8 }, .bfloat16);
        CountingMock.resetCounts();
        try qs.ops.concatAxis(dev, &cache, &enc, &.{ a16, b16, c16 }, o16_3, 1);
        try expectDispatchedInRoute(@TypeOf(qs.ops.concat_axis_contract), &qs.ops.concat_axis_contract, .place, CountingMock.dispatchedPipelines());
    }

    // 4. elemwiseBf16 (metal_v8, metal_scalar), elemwiseBroadcast (fast_bf16, bcast_bf16, bcast_f32), tileBf16 (metal)
    {
        CountingMock.resetCounts();
        try qs.ops.elemwiseBf16(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{16}, .bfloat16), makeBufTensor(0x20000, 0, &.{16}, .bfloat16), makeBufTensor(0x30000, 0, &.{16}, .bfloat16), .add);
        try expectDispatchedInRoute(@TypeOf(qs.ops.elemwise_bf16_contract), &qs.ops.elemwise_bf16_contract, .metal_v8, CountingMock.dispatchedPipelines());

        CountingMock.resetCounts();
        try qs.ops.elemwiseBf16(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{4}, .bfloat16), makeBufTensor(0x20000, 0, &.{4}, .bfloat16), makeBufTensor(0x30000, 0, &.{4}, .bfloat16), .mul);
        try expectDispatchedInRoute(@TypeOf(qs.ops.elemwise_bf16_contract), &qs.ops.elemwise_bf16_contract, .metal_scalar, CountingMock.dispatchedPipelines());

        CountingMock.resetCounts();
        try qs.ops.elemwiseBroadcast(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 8 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 2, 8 }, .bfloat16), .add);
        try expectDispatchedInRoute(@TypeOf(qs.ops.elemwise_broadcast_contract), &qs.ops.elemwise_broadcast_contract, .fast_bf16, CountingMock.dispatchedPipelines());

        CountingMock.resetCounts();
        try qs.ops.elemwiseBroadcast(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 2, 8 }, &.{ 16, 1 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 1, 8 }, .bfloat16), makeBufTensor(0x30000, 0, &.{ 2, 8 }, .bfloat16), .mul);
        try expectDispatchedInRoute(@TypeOf(qs.ops.elemwise_broadcast_contract), &qs.ops.elemwise_broadcast_contract, .bcast_bf16, CountingMock.dispatchedPipelines());

        CountingMock.resetCounts();
        try qs.ops.elemwiseBroadcast(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 1 }, .float32), makeBufTensor(0x20000, 0, &.{ 1, 8 }, .float32), makeBufTensor(0x30000, 0, &.{ 2, 8 }, .float32), .sub);
        try expectDispatchedInRoute(@TypeOf(qs.ops.elemwise_broadcast_contract), &qs.ops.elemwise_broadcast_contract, .bcast_f32, CountingMock.dispatchedPipelines());

        CountingMock.resetCounts();
        try qs.ops.tileBf16(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 4 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 3, 4 }, .bfloat16), 2, 4, 3);
        try expectDispatchedInRoute(@TypeOf(qs.ops.tile_bf16_contract), &qs.ops.tile_bf16_contract, .metal, CountingMock.dispatchedPipelines());
    }

    // 5. fillBf16, fillU32, fillF32, fillAny, cast, sigmoid
    {
        CountingMock.resetCounts();
        try qs.ops.fillBf16(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{16}, .bfloat16), 1.0);
        try expectDispatchedInRoute(@TypeOf(qs.ops.fill_bf16_contract), &qs.ops.fill_bf16_contract, .vec8, CountingMock.dispatchedPipelines());
        CountingMock.resetCounts();
        try qs.ops.fillBf16(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{4}, .bfloat16), 1.0);
        try expectDispatchedInRoute(@TypeOf(qs.ops.fill_bf16_contract), &qs.ops.fill_bf16_contract, .scalar, CountingMock.dispatchedPipelines());

        CountingMock.resetCounts();
        try qs.ops.fillU32(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{64}, .uint32), 7);
        try expectDispatchedInRoute(@TypeOf(qs.ops.fill_u32_contract), &qs.ops.fill_u32_contract, .vec16, CountingMock.dispatchedPipelines());
        CountingMock.resetCounts();
        try qs.ops.fillU32(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{8}, .uint32), 7);
        try expectDispatchedInRoute(@TypeOf(qs.ops.fill_u32_contract), &qs.ops.fill_u32_contract, .vec4, CountingMock.dispatchedPipelines());
        CountingMock.resetCounts();
        try qs.ops.fillU32(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{3}, .uint32), 7);
        try expectDispatchedInRoute(@TypeOf(qs.ops.fill_u32_contract), &qs.ops.fill_u32_contract, .scalar, CountingMock.dispatchedPipelines());

        CountingMock.resetCounts();
        try qs.ops.fillF32(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{64}, .float32), 1.5);
        try expectDispatchedInRoute(@TypeOf(qs.ops.fill_f32_contract), &qs.ops.fill_f32_contract, .vec16, CountingMock.dispatchedPipelines());
        CountingMock.resetCounts();
        try qs.ops.fillF32(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{8}, .float32), 1.5);
        try expectDispatchedInRoute(@TypeOf(qs.ops.fill_f32_contract), &qs.ops.fill_f32_contract, .vec4, CountingMock.dispatchedPipelines());
        CountingMock.resetCounts();
        try qs.ops.fillF32(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{3}, .float32), 1.5);
        try expectDispatchedInRoute(@TypeOf(qs.ops.fill_f32_contract), &qs.ops.fill_f32_contract, .scalar, CountingMock.dispatchedPipelines());

        // cast: all 7 routes
        const cast_pairs = [_]struct { s: DType, d: DType, r: qs.ops.CastRoute }{
            .{ .s = .bfloat16, .d = .float32, .r = .bf16_to_f32 },
            .{ .s = .float32, .d = .bfloat16, .r = .f32_to_bf16 },
            .{ .s = .int32, .d = .uint32, .r = .u32_to_u32 },
            .{ .s = .int32, .d = .float32, .r = .i32_to_f32 },
            .{ .s = .float32, .d = .int32, .r = .f32_to_i32 },
            .{ .s = .int32, .d = .bfloat16, .r = .i32_to_bf16 },
            .{ .s = .bfloat16, .d = .int32, .r = .bf16_to_i32 },
        };
        for (cast_pairs) |cp| {
            CountingMock.resetCounts();
            try qs.ops.cast(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{8}, cp.s), makeBufTensor(0x20000, 0, &.{8}, cp.d));
            try expectDispatchedInRoute(@TypeOf(qs.ops.cast_contract), &qs.ops.cast_contract, cp.r, CountingMock.dispatchedPipelines());
        }

        // sigmoid: all 4 routes
        const sig_cases = [_]struct { ord: qs.types.MathOrder, dt: DType, r: qs.ops.SigmoidRoute }{
            .{ .ord = .fast_lossless, .dt = .bfloat16, .r = .metal_fast_bf16 },
            .{ .ord = .mlx, .dt = .bfloat16, .r = .metal_mlx_bf16 },
            .{ .ord = .fast_lossless, .dt = .float32, .r = .metal_fast_f32 },
            .{ .ord = .mlx, .dt = .float32, .r = .metal_mlx_f32 },
        };
        for (sig_cases) |sc| {
            CountingMock.resetCounts();
            try qs.ops.sigmoid(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{8}, sc.dt), makeBufTensor(0x20000, 0, &.{8}, sc.dt), sc.ord);
            try expectDispatchedInRoute(@TypeOf(qs.ops.sigmoid_contract), &qs.ops.sigmoid_contract, sc.r, CountingMock.dispatchedPipelines());
        }
    }

    // 6. copyStrided: all 8 routes (including stride-capable strided src)
    {
        // vec16_2d
        CountingMock.resetCounts();
        try qs.ops.copyStrided(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 2, 8 }, &.{ 16, 1 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 8 }, .bfloat16));
        try expectDispatchedInRoute(@TypeOf(qs.ops.copy_strided_contract), &qs.ops.copy_strided_contract, .vec16_2d, CountingMock.dispatchedPipelines());
        // vec16_nd
        CountingMock.resetCounts();
        try qs.ops.copyStrided(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 2, 3, 8 }, &.{ 100, 16, 1 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 3, 8 }, .bfloat16));
        try expectDispatchedInRoute(@TypeOf(qs.ops.copy_strided_contract), &qs.ops.copy_strided_contract, .vec16_nd, CountingMock.dispatchedPipelines());
        // bf16x4_2d
        CountingMock.resetCounts();
        try qs.ops.copyStrided(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 2, 4 }, &.{ 8, 1 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 4 }, .bfloat16));
        try expectDispatchedInRoute(@TypeOf(qs.ops.copy_strided_contract), &qs.ops.copy_strided_contract, .bf16x4_2d, CountingMock.dispatchedPipelines());
        // bf16x4_nd
        CountingMock.resetCounts();
        try qs.ops.copyStrided(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 2, 3, 4 }, &.{ 100, 8, 1 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 3, 4 }, .bfloat16));
        try expectDispatchedInRoute(@TypeOf(qs.ops.copy_strided_contract), &qs.ops.copy_strided_contract, .bf16x4_nd, CountingMock.dispatchedPipelines());
        // transpose_tiled_u16
        CountingMock.resetCounts();
        try qs.ops.copyStrided(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 8, 8 }, &.{ 1, 8 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 8, 8 }, .bfloat16));
        try expectDispatchedInRoute(@TypeOf(qs.ops.copy_strided_contract), &qs.ops.copy_strided_contract, .transpose_tiled_u16, CountingMock.dispatchedPipelines());
        // gen_2d_u16
        CountingMock.resetCounts();
        try qs.ops.copyStrided(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 4, 3 }, &.{ 8, 2 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 4, 3 }, .bfloat16));
        try expectDispatchedInRoute(@TypeOf(qs.ops.copy_strided_contract), &qs.ops.copy_strided_contract, .gen_2d_u16, CountingMock.dispatchedPipelines());
        // gen_3d_u16
        CountingMock.resetCounts();
        try qs.ops.copyStrided(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 2, 3, 3 }, &.{ 40, 8, 2 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 3, 3 }, .bfloat16));
        try expectDispatchedInRoute(@TypeOf(qs.ops.copy_strided_contract), &qs.ops.copy_strided_contract, .gen_3d_u16, CountingMock.dispatchedPipelines());
        // generic_nd
        CountingMock.resetCounts();
        try qs.ops.copyStrided(dev, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 2, 3 }, &.{ 8, 2 }, .float32), makeBufTensor(0x20000, 0, &.{ 2, 3 }, .float32));
        try expectDispatchedInRoute(@TypeOf(qs.ops.copy_strided_contract), &qs.ops.copy_strided_contract, .generic_nd, CountingMock.dispatchedPipelines());
    }

    // 7. rope & ropeDynamic (all 4 routes, explicit .mlx beats process default), reduceAxis (all 4 routes), softmaxAxisPrecise (all 3 routes)
    {
        const rope_cases = [_]struct { ord: qs.types.MathOrder, dt: DType, r: qs.ops.RopeRoute }{
            .{ .ord = .fast_lossless, .dt = .bfloat16, .r = .metal_fast_bf16 },
            .{ .ord = .mlx, .dt = .bfloat16, .r = .metal_mlx_bf16 },
            .{ .ord = .fast_lossless, .dt = .float32, .r = .metal_f32 },
            .{ .ord = .mlx, .dt = .float32, .r = .metal_mlx_f32 },
        };
        const off = makeBufTensor(0x30000, 0, &.{1}, .int32);
        for (rope_cases) |rc| {
            CountingMock.resetCounts();
            try qs.ops.rope(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 2, 2, 8 }, rc.dt), makeBufTensor(0x20000, 0, &.{ 1, 2, 2, 8 }, rc.dt), 8, false, 10000.0, 1.0, 0, rc.ord);
            try expectDispatchedInRoute(@TypeOf(qs.ops.rope_contract), &qs.ops.rope_contract, rc.r, CountingMock.dispatchedPipelines());

            CountingMock.resetCounts();
            try qs.ops.ropeDynamic(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 2, 2, 8 }, rc.dt), off, makeBufTensor(0x20000, 0, &.{ 1, 2, 2, 8 }, rc.dt), 8, false, 10000.0, 1.0, rc.ord);
            try expectDispatchedInRoute(@TypeOf(qs.ops.rope_dynamic_contract), &qs.ops.rope_dynamic_contract, rc.r, CountingMock.dispatchedPipelines());
        }

        // Explicit `.mlx` always selects stock-MLX kernels even when the process default is `.fast_lossless`.
        qs.types.setMathOrder(.fast_lossless);
        defer qs.types.setMathOrder(null);
        const rope_mlx_cases = [_]struct { dt: DType, r: qs.ops.RopeRoute }{
            .{ .dt = .bfloat16, .r = .metal_mlx_bf16 },
            .{ .dt = .float32, .r = .metal_mlx_f32 },
        };
        for (rope_mlx_cases) |rc| {
            CountingMock.resetCounts();
            try qs.ops.rope(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 2, 2, 8 }, rc.dt), makeBufTensor(0x20000, 0, &.{ 1, 2, 2, 8 }, rc.dt), 8, false, 10000.0, 1.0, 0, .mlx);
            try expectDispatchedInRoute(@TypeOf(qs.ops.rope_contract), &qs.ops.rope_contract, rc.r, CountingMock.dispatchedPipelines());

            CountingMock.resetCounts();
            try qs.ops.ropeDynamic(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 2, 2, 8 }, rc.dt), off, makeBufTensor(0x20000, 0, &.{ 1, 2, 2, 8 }, rc.dt), 8, false, 10000.0, 1.0, .mlx);
            try expectDispatchedInRoute(@TypeOf(qs.ops.rope_dynamic_contract), &qs.ops.rope_dynamic_contract, rc.r, CountingMock.dispatchedPipelines());
        }

        // reduceAxis: native routes (.small, .tree; mlx_* reductions run stock_reduce)
        CountingMock.resetCounts();
        try qs.ops.reduceAxis(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16), makeBufTensor(0x20000, 0, &.{2}, .bfloat16), 1, .max, .fast_lossless);
        try expectDispatchedInRoute(@TypeOf(qs.ops.reduce_axis_contract), &qs.ops.reduce_axis_contract, .small, CountingMock.dispatchedPipelines());

        CountingMock.resetCounts();
        try qs.ops.reduceAxis(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 64 }, .float32), makeBufTensor(0x20000, 0, &.{2}, .float32), 1, .sum, .fast_lossless);
        try expectDispatchedInRoute(@TypeOf(qs.ops.reduce_axis_contract), &qs.ops.reduce_axis_contract, .tree, CountingMock.dispatchedPipelines());

        // softmaxAxisPrecise: all 3 routes
        CountingMock.resetCounts();
        try qs.ops.softmaxAxisPrecise(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 16 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 16 }, .bfloat16), 1, false, .mlx);
        try expectDispatchedInRoute(@TypeOf(qs.ops.softmax_axis_contract), &qs.ops.softmax_axis_contract, .mlx_row, CountingMock.dispatchedPipelines());

        CountingMock.resetCounts();
        try qs.ops.softmaxAxisPrecise(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 16 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 16 }, .bfloat16), 1, true, .fast_lossless);
        try expectDispatchedInRoute(@TypeOf(qs.ops.softmax_axis_contract), &qs.ops.softmax_axis_contract, .small, CountingMock.dispatchedPipelines());

        CountingMock.resetCounts();
        try qs.ops.softmaxAxisPrecise(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 2, 64 }, .float32), makeBufTensor(0x20000, 0, &.{ 2, 64 }, .float32), 1, true, .fast_lossless);
        try expectDispatchedInRoute(@TypeOf(qs.ops.softmax_axis_contract), &qs.ops.softmax_axis_contract, .tree, CountingMock.dispatchedPipelines());
    }

    // 8. sliceUpdate (vec16 inner_unit & scalar strided), sliceUpdateInplace, kvAppendBf16, kvAppendPairBf16 (fused & split)
    {
        // vec16 inner_unit update
        CountingMock.resetCounts();
        try qs.ops.sliceUpdate(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 4, 32 }, .bfloat16), makeStridedTensor(0x20000, 0, &.{ 2, 16 }, &.{ 32, 1 }, .bfloat16), &.{ 1, 8 });
        try expectDispatchedInRoute(@TypeOf(qs.ops.slice_update_contract), &qs.ops.slice_update_contract, .vec16, CountingMock.dispatchedPipelines());

        // scalar inner-stride-2 update
        CountingMock.resetCounts();
        try qs.ops.sliceUpdate(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 4, 8 }, .bfloat16), makeStridedTensor(0x20000, 0, &.{ 2, 4 }, &.{ 8, 2 }, .bfloat16), &.{ 1, 2 });
        try expectDispatchedInRoute(@TypeOf(qs.ops.slice_update_contract), &qs.ops.slice_update_contract, .scalar, CountingMock.dispatchedPipelines());

        // sliceUpdateInplace: kv_append & generic
        CountingMock.resetCounts();
        try qs.ops.sliceUpdateInplace(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 1, 2, 4, 8 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 1, 2, 1, 8 }, .bfloat16), &.{ 0, 0, 1, 0 });
        try expectDispatchedInRoute(@TypeOf(qs.ops.slice_update_inplace_contract), &qs.ops.slice_update_inplace_contract, .kv_append, CountingMock.dispatchedPipelines());

        CountingMock.resetCounts();
        try qs.ops.sliceUpdateInplace(dev, &cache, &enc, makeBufTensor(0x10000, 0, &.{ 4, 8 }, .bfloat16), makeStridedTensor(0x20000, 0, &.{ 2, 4 }, &.{ 8, 2 }, .bfloat16), &.{ 1, 2 });
        try expectDispatchedInRoute(@TypeOf(qs.ops.slice_update_inplace_contract), &qs.ops.slice_update_inplace_contract, .generic, CountingMock.dispatchedPipelines());

        // kvAppendBf16 & kvAppendPairBf16 (fused + split)
        const ks = makeBufTensor(0x10000, 0, &.{ 1, 2, 1, 8 }, .bfloat16);
        const vs = makeBufTensor(0x20000, 0, &.{ 1, 2, 1, 8 }, .bfloat16);
        const kd = makeBufTensor(0x30000, 0, &.{ 1, 2, 4, 8 }, .bfloat16);
        const vd = makeBufTensor(0x40000, 0, &.{ 1, 2, 4, 8 }, .bfloat16);

        CountingMock.resetCounts();
        try qs.ops.kvAppendBf16(dev, &cache, &enc, ks, kd, 0);
        try expectDispatchedInRoute(@TypeOf(qs.ops.kv_append_bf16_contract), &qs.ops.kv_append_bf16_contract, .metal, CountingMock.dispatchedPipelines());

        CountingMock.resetCounts();
        try qs.ops.kvAppendPairBf16(dev, &cache, &enc, ks, vs, kd, vd, 0);
        try expectDispatchedInRoute(@TypeOf(qs.ops.kv_append_pair_contract), &qs.ops.kv_append_pair_contract, .fused, CountingMock.dispatchedPipelines());

        const vs_diff_d = makeBufTensor(0x20000, 0, &.{ 1, 2, 1, 16 }, .bfloat16);
        const vd_diff_d = makeBufTensor(0x40000, 0, &.{ 1, 2, 4, 16 }, .bfloat16);
        CountingMock.resetCounts();
        try qs.ops.kvAppendPairBf16(dev, &cache, &enc, ks, vs_diff_d, kd, vd_diff_d, 0);
        try expectDispatchedInRoute(@TypeOf(qs.ops.kv_append_pair_contract), &qs.ops.kv_append_pair_contract, .split, CountingMock.dispatchedPipelines());
    }
}

test "stockMlxReducePlan: single-owner Stock MLX 0.33.0 boundary splits (#1209, #1235)" {
    // R == 1 identity copy (preserves -0.0).
    {
        const p = qs.ops.stockMlxReducePlan(.{ .outer = 2, .reduce_len = 1, .inner = 5, .all_reduce = false }, 2);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.identity_r1, p.kind);
    }

    // Column reductions (inner > 1): col_small (R < 32), col_looped (32 <= R <= 256 or large out),
    // col_2pass (R > 256 && out/32 < 1024), col_longcolumn (inner < 32 && R >= 1024).
    {
        const p5 = qs.ops.stockMlxReducePlan(.{ .outer = 2, .reduce_len = 5, .inner = 5, .all_reduce = false }, 2);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.col_small, p5.kind);
        try std.testing.expectEqual(@as(u32, 5), p5.outer_blocks);

        const p13 = qs.ops.stockMlxReducePlan(.{ .outer = 2, .reduce_len = 13, .inner = 5, .all_reduce = false }, 2);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.col_small, p13.kind);
        try std.testing.expectEqual(@as(u32, 8), p13.outer_blocks);

        const p31 = qs.ops.stockMlxReducePlan(.{ .outer = 2, .reduce_len = 31, .inner = 9, .all_reduce = false }, 4);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.col_small, p31.kind);
        try std.testing.expectEqual(@as(u32, 8), p31.outer_blocks);

        const p32 = qs.ops.stockMlxReducePlan(.{ .outer = 2, .reduce_len = 32, .inner = 5, .all_reduce = false }, 2);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.col_looped, p32.kind);
        try std.testing.expectEqual(@as(u32, 1024), p32.tg_x);

        const p256 = qs.ops.stockMlxReducePlan(.{ .outer = 2, .reduce_len = 256, .inner = 5, .all_reduce = false }, 2);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.col_looped, p256.kind);

        const p257_2p = qs.ops.stockMlxReducePlan(.{ .outer = 2, .reduce_len = 257, .inner = 5, .all_reduce = false }, 2);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.col_2pass, p257_2p.kind);
        try std.testing.expectEqual(@as(u32, 1024), p257_2p.tg_x);
        try std.testing.expectEqual(@as(u32, 32), p257_2p.outer_blocks);

        // out_size / 32 == 1024 -> stays col_looped (not < 1024).
        const p257_big = qs.ops.stockMlxReducePlan(.{ .outer = 1024, .reduce_len = 257, .inner = 32, .all_reduce = false }, 2);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.col_looped, p257_big.kind);

        const p1024_lc = qs.ops.stockMlxReducePlan(.{ .outer = 2, .reduce_len = 1024, .inner = 31, .all_reduce = false }, 2);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.col_longcolumn, p1024_lc.kind);
        try std.testing.expectEqual(@as(u32, 256), p1024_lc.tg_x);
        try std.testing.expectEqual(@as(u32, 32), p1024_lc.outer_blocks);

        // inner == 32 is NOT < 32 -> col_2pass when out/32 < 1024.
        const p1024_i32 = qs.ops.stockMlxReducePlan(.{ .outer = 2, .reduce_len = 1024, .inner = 32, .all_reduce = false }, 2);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.col_2pass, p1024_i32.kind);

        const p32767 = qs.ops.stockMlxReducePlan(.{ .outer = 1, .reduce_len = 32767, .inner = 5, .all_reduce = false }, 2);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.col_longcolumn, p32767.kind);
        try std.testing.expectEqual(@as(u32, 32), p32767.outer_blocks);

        const p32768 = qs.ops.stockMlxReducePlan(.{ .outer = 1, .reduce_len = 32768, .inner = 5, .all_reduce = false }, 2);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.col_longcolumn, p32768.kind);
        try std.testing.expectEqual(@as(u32, 128), p32768.outer_blocks);
    }

    // Row reductions (inner == 1, ndim >= 2): row_small (R <= 64), row_chunk (tg 32/128/up-to-1024).
    {
        const r64 = qs.ops.stockMlxReducePlan(.{ .outer = 3, .reduce_len = 64, .inner = 1, .all_reduce = false }, 2);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.row_small, r64.kind);

        const r65 = qs.ops.stockMlxReducePlan(.{ .outer = 3, .reduce_len = 65, .inner = 1, .all_reduce = false }, 2);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.row_chunk, r65.kind);
        try std.testing.expectEqual(@as(u32, 32), r65.tg_x);
        try std.testing.expectEqual(@as(u32, 0), r65.blocks);
        try std.testing.expectEqual(@as(u32, 65), r65.extra);

        // #1235 regression: R == 137 must use lsize=32, blocks=1, extra=9 (not tg_x=64).
        const r137 = qs.ops.stockMlxReducePlan(.{ .outer = 64, .reduce_len = 137, .inner = 1, .all_reduce = false }, 2);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.row_chunk, r137.kind);
        try std.testing.expectEqual(@as(u32, 32), r137.tg_x);
        try std.testing.expectEqual(@as(u32, 1), r137.blocks);
        try std.testing.expectEqual(@as(u32, 9), r137.extra);

        const r512 = qs.ops.stockMlxReducePlan(.{ .outer = 3, .reduce_len = 512, .inner = 1, .all_reduce = false }, 2);
        try std.testing.expectEqual(@as(u32, 32), r512.tg_x);
        try std.testing.expectEqual(@as(u32, 4), r512.blocks);
        try std.testing.expectEqual(@as(u32, 0), r512.extra);

        const r513 = qs.ops.stockMlxReducePlan(.{ .outer = 3, .reduce_len = 513, .inner = 1, .all_reduce = false }, 2);
        try std.testing.expectEqual(@as(u32, 128), r513.tg_x);
        try std.testing.expectEqual(@as(u32, 1), r513.blocks);
        try std.testing.expectEqual(@as(u32, 1), r513.extra);

        const r1024 = qs.ops.stockMlxReducePlan(.{ .outer = 3, .reduce_len = 1024, .inner = 1, .all_reduce = false }, 4);
        try std.testing.expectEqual(@as(u32, 128), r1024.tg_x);
        try std.testing.expectEqual(@as(u32, 2), r1024.blocks);
        try std.testing.expectEqual(@as(u32, 0), r1024.extra);

        const r1025 = qs.ops.stockMlxReducePlan(.{ .outer = 2, .reduce_len = 1025, .inner = 1, .all_reduce = false }, 4);
        try std.testing.expectEqual(@as(u32, 288), r1025.tg_x);
        try std.testing.expectEqual(@as(u32, 0), r1025.blocks);
        try std.testing.expectEqual(@as(u32, 1025), r1025.extra);

        const r5000 = qs.ops.stockMlxReducePlan(.{ .outer = 2, .reduce_len = 5000, .inner = 1, .all_reduce = false }, 4);
        try std.testing.expectEqual(@as(u32, 1024), r5000.tg_x);
        try std.testing.expectEqual(@as(u32, 1), r5000.blocks);
        try std.testing.expectEqual(@as(u32, 904), r5000.extra);
    }

    // 1D all_reduce (inner == 1, ndim == 1): all_1pass (R <= 4096) and all_2pass (R > 4096).
    {
        const a19 = qs.ops.stockMlxReducePlan(.{ .outer = 1, .reduce_len = 19, .inner = 1, .all_reduce = true }, 2);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.all_1pass, a19.kind);
        try std.testing.expectEqual(@as(u32, 32), a19.tg_x);
        try std.testing.expectEqual(@as(u32, 0), a19.blocks);
        try std.testing.expectEqual(@as(u32, 19), a19.extra);

        const a137 = qs.ops.stockMlxReducePlan(.{ .outer = 1, .reduce_len = 137, .inner = 1, .all_reduce = true }, 2);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.all_1pass, a137.kind);
        try std.testing.expectEqual(@as(u32, 64), a137.tg_x);
        try std.testing.expectEqual(@as(u32, 0), a137.blocks);
        try std.testing.expectEqual(@as(u32, 137), a137.extra);

        const a4096_dims: qs.ops.ReduceAxisDims = .{ .outer = 1, .reduce_len = 4096, .inner = 1, .all_reduce = true };
        const a4096 = qs.ops.stockMlxReducePlan(a4096_dims, 4);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.all_1pass, a4096.kind);
        try std.testing.expectEqual(@as(u32, 1024), a4096.tg_x);
        try std.testing.expectEqual(@as(u32, 1), a4096.blocks);
        try std.testing.expectEqual(@as(u32, 0), a4096.extra);
        try std.testing.expectEqual(@as(u32, 0), a4096.scratchElems(a4096_dims));

        const a5000_dims: qs.ops.ReduceAxisDims = .{ .outer = 1, .reduce_len = 5000, .inner = 1, .all_reduce = true };
        const a5000 = qs.ops.stockMlxReducePlan(a5000_dims, 2);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.all_2pass, a5000.kind);
        try std.testing.expectEqual(@as(u32, 128), a5000.outer_blocks);
        try std.testing.expectEqual(@as(u32, 40), a5000.chunk_len);
        try std.testing.expectEqual(@as(u32, 32), a5000.tg_x);
        try std.testing.expectEqual(@as(u32, 32), a5000.tg2);
        try std.testing.expectEqual(@as(u32, 128), a5000.scratchElems(a5000_dims));

        const a_big_dims: qs.ops.ReduceAxisDims = .{ .outer = 1, .reduce_len = 16_777_217, .inner = 1, .all_reduce = true };
        const a_big_f32 = qs.ops.stockMlxReducePlan(a_big_dims, 4);
        try std.testing.expectEqual(qs.ops.StockMlxReduceKind.all_2pass, a_big_f32.kind);
        try std.testing.expectEqual(@as(u32, 4096), a_big_f32.outer_blocks);
        try std.testing.expectEqual(@as(u32, 1024), a_big_f32.tg_x);
        try std.testing.expectEqual(@as(u32, 1024), a_big_f32.tg2);
        try std.testing.expectEqual(@as(u32, 4096), a_big_f32.scratchElems(a_big_dims));
    }

    // Contract + multi-TG 2-pass dispatch checks for argmax (mlx_* reductions use verbatim stock_reduce).
    {
        const vt = CountingMock.makeVTable(.metal);
        const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
        const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };
        var cache = qs.PipelineCache.init(std.testing.allocator);
        defer cache.deinit();
        var cb = try qs.CommandBuffer.begin(stream, true);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();

        // argmaxAxis / argminAxis: single-pass strided Stock MLX arg_reduce.metal across all 12 dtypes (zero scratch).
        const am_big = makeBufTensor(0x10000, 0, &.{ 1, 248320 }, .bfloat16);
        const am_dst = makeBufTensor(0x20000, 0, &.{1}, .uint32);
        try std.testing.expectEqual(@as(u32, 0), try qs.ops.argmaxAxisScratchElems(dev, am_big, 1));
        CountingMock.resetCounts();
        try qs.ops.argmaxAxis(dev, &cache, &enc, am_big, am_dst, 1);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatchedPipelines().len);
        try std.testing.expectEqualStrings("argmax_bfloat16", CountingMock.dispatchedPipelines()[0]);
        try expectDispatchedInRoute(@TypeOf(qs.ops.argmax_axis_contract), &qs.ops.argmax_axis_contract, .mlx_stock, CountingMock.dispatchedPipelines());

        const am_f16_strided = makeStridedTensor(0x10000, 0, &.{ 2, 64, 5 }, &.{ 640, 5, 1 }, .float16);
        const am_small_dst = makeBufTensor(0x20000, 0, &.{ 2, 5 }, .uint32);
        try std.testing.expectEqual(@as(u32, 0), try qs.ops.argmaxAxisScratchElems(dev, am_f16_strided, 1));
        CountingMock.resetCounts();
        try qs.ops.argmaxAxis(dev, &cache, &enc, am_f16_strided, am_small_dst, 1);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatchedPipelines().len);
        try std.testing.expectEqualStrings("argmax_float16", CountingMock.dispatchedPipelines()[0]);
        CountingMock.resetCounts();
        try qs.ops.argminAxis(dev, &cache, &enc, am_f16_strided, am_small_dst, 1);
        try std.testing.expectEqualStrings("argmin_float16", CountingMock.dispatchedPipelines()[0]);
        // Alias refusal still enforced
        try std.testing.expectError(Error.InvalidShape, qs.ops.argmaxAxis(dev, &cache, &enc, makeBufTensor(0x20000, 0, &.{ 2, 5 }, .float32), makeBufTensor(0x20000, 0, &.{2}, .uint32), 1));
    }

    // logsumexpLastDim contract + block (<= 4096) vs looped (> 4096) dispatch check across f32/bf16/f16.
    {
        CountingMock.resetAll();
        const vt = CountingMock.makeVTable(.metal);
        const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
        const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };
        var cache = qs.PipelineCache.init(std.testing.allocator);
        defer cache.deinit();
        var cb = try qs.CommandBuffer.begin(stream, true);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();

        const dts = [_]qs.DType{ .float32, .bfloat16, .float16 };
        const block_routes = [_]qs.ops.LogsumexpLastDimRoute{ .block_f32, .block_bf16, .block_f16 };
        const looped_routes = [_]qs.ops.LogsumexpLastDimRoute{ .looped_f32, .looped_bf16, .looped_f16 };
        for (dts, block_routes, looped_routes) |dt, br, lr| {
            const s_blk = makeBufTensor(0x10000, 0, &.{ 4, 4096 }, dt);
            const s_loop = makeBufTensor(0x10000, 0, &.{ 4, 248320 }, dt);
            const d_ok = makeBufTensor(0x20000, 0, &.{ 4, 1 }, dt);
            const d_bad_shape = makeBufTensor(0x20000, 0, &.{ 3, 1 }, dt);
            const d_bad_dt = makeBufTensor(0x20000, 0, &.{ 4, 1 }, .int32);
            const s_strided = makeStridedTensor(0x10000, 0, &.{ 4, 64 }, &.{ 128, 1 }, dt);

            try std.testing.expectError(Error.InvalidShape, qs.ops.logsumexpLastDim(dev, &cache, &enc, s_blk, d_bad_shape));
            try std.testing.expectError(Error.InvalidDType, qs.ops.logsumexpLastDim(dev, &cache, &enc, s_blk, d_bad_dt));
            try std.testing.expectError(Error.InvalidShape, qs.ops.logsumexpLastDim(dev, &cache, &enc, s_strided, d_ok));

            CountingMock.resetCounts();
            try qs.ops.logsumexpLastDim(dev, &cache, &enc, s_blk, d_ok);
            try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatchedPipelines().len);
            try expectDispatchedInRoute(@TypeOf(qs.ops.logsumexp_last_dim_contract), &qs.ops.logsumexp_last_dim_contract, br, CountingMock.dispatchedPipelines());

            CountingMock.resetCounts();
            try qs.ops.logsumexpLastDim(dev, &cache, &enc, s_loop, d_ok);
            try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatchedPipelines().len);
            try expectDispatchedInRoute(@TypeOf(qs.ops.logsumexp_last_dim_contract), &qs.ops.logsumexp_last_dim_contract, lr, CountingMock.dispatchedPipelines());
        }

        // Single-owner mlxThreadgroupThreads: CPU mock test at max_threads_per_block=512 (and 2048
        // array-cap guard) across all four MLX-order callers: logsumexp block, logsumexp looped,
        // softmax MLX row, and RMSNorm MLX.
        {
            var cache_512 = qs.PipelineCache.init(std.testing.allocator);
            defer cache_512.deinit();
            CountingMock.resetAll();
            CountingMock.mock_max_threads_per_block = 512;
            defer CountingMock.mock_max_threads_per_block = 1024;

            // 1. logsumexp block (axis_size <= pso_max * 4): clamped to 512 (2048 -> 512, 128 -> 32);
            //    axis_size = 4096 > 512 * 4 automatically promotes to looped so tail elements aren't dropped.
            CountingMock.resetCounts();
            try qs.ops.logsumexpLastDim(dev, &cache_512, &enc, makeBufTensor(0x10000, 0, &.{ 2, 2048 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 1 }, .bfloat16));
            try std.testing.expectEqual(@as(u32, 512), CountingMock.last_block_dims[0]);
            try expectDispatchedInRoute(@TypeOf(qs.ops.logsumexp_last_dim_contract), &qs.ops.logsumexp_last_dim_contract, .block_bf16, CountingMock.dispatchedPipelines());
            try qs.ops.logsumexpLastDim(dev, &cache_512, &enc, makeBufTensor(0x10000, 0, &.{ 2, 128 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 1 }, .bfloat16));
            try std.testing.expectEqual(@as(u32, 32), CountingMock.last_block_dims[0]);
            CountingMock.resetCounts();
            try qs.ops.logsumexpLastDim(dev, &cache_512, &enc, makeBufTensor(0x10000, 0, &.{ 2, 4096 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 1 }, .bfloat16));
            try std.testing.expectEqual(@as(u32, 512), CountingMock.last_block_dims[0]);
            try expectDispatchedInRoute(@TypeOf(qs.ops.logsumexp_last_dim_contract), &qs.ops.logsumexp_last_dim_contract, .looped_bf16, CountingMock.dispatchedPipelines());

            // 2. logsumexp looped (axis_size > 4096): uses pso max 512
            try qs.ops.logsumexpLastDim(dev, &cache_512, &enc, makeBufTensor(0x10000, 0, &.{ 2, 248320 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 1 }, .bfloat16));
            try std.testing.expectEqual(@as(u32, 512), CountingMock.last_block_dims[0]);

            // 3. softmax MLX row at 512 limit: 2048 <= 4*512 takes block_softmax_* (safe at 512
            //    because `softmax_single_row` initializes `local_max[0..31]`); 4096 > 4*512 and
            //    8192 > 4096 require `softmax_looped` which reads all 32 simdgroup slots -> fail closed.
            CountingMock.resetCounts();
            try qs.ops.softmaxAxisPrecise(dev, &cache_512, &enc, makeBufTensor(0x10000, 0, &.{ 2, 2048 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 2048 }, .bfloat16), 1, true, .mlx);
            try std.testing.expectEqual(@as(u32, 512), CountingMock.last_block_dims[0]);
            try std.testing.expectEqualStrings("block_softmax_precise_bfloat16", CountingMock.dispatchedPipelines()[0]);
            try std.testing.expectError(Error.ThreadgroupSizeExceeded, qs.ops.softmaxAxisPrecise(dev, &cache_512, &enc, makeBufTensor(0x10000, 0, &.{ 2, 4096 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 4096 }, .bfloat16), 1, true, .mlx));
            try std.testing.expectError(Error.ThreadgroupSizeExceeded, qs.ops.softmaxAxisPrecise(dev, &cache_512, &enc, makeBufTensor(0x10000, 0, &.{ 2, 8192 }, .float16), makeBufTensor(0x20000, 0, &.{ 2, 8192 }, .float16), 1, false, .mlx));

            // 4. RMSNorm MLX (both <= 4096 and > 4096): clamped to 512
            try qs.ops.rmsNorm(dev, &cache_512, &enc, makeBufTensor(0x10000, 0, &.{ 2, 4096 }, .bfloat16), makeBufTensor(0x40000, 0, &.{4096}, .bfloat16), makeBufTensor(0x80000, 0, &.{ 2, 4096 }, .bfloat16), 1e-5, .mlx);
            try std.testing.expectEqual(@as(u32, 512), CountingMock.last_block_dims[0]);
            try qs.ops.rmsNorm(dev, &cache_512, &enc, makeBufTensor(0x10000, 0, &.{ 2, 8192 }, .bfloat16), makeBufTensor(0x40000, 0, &.{8192}, .bfloat16), makeBufTensor(0x80000, 0, &.{ 2, 8192 }, .bfloat16), 1e-5, .mlx);
            try std.testing.expectEqual(@as(u32, 512), CountingMock.last_block_dims[0]);

            // 5. Argmax 1-pass / 2-pass clamp cleanly to 512; fixed-BN=32 SDPA fails closed with ThreadgroupSizeExceeded.
            {
                const p512_big = qs.ops.stockMlxReducePlanWithLimit(.{ .outer = 1, .reduce_len = 32_000_000, .inner = 1, .all_reduce = true }, 4, 512);
                try std.testing.expectEqual(@as(u32, 512), p512_big.tg_x);
                try std.testing.expectEqual(@as(u32, 512), p512_big.tg2);
                try qs.ops.argmaxAxis(dev, &cache_512, &enc, makeBufTensor(0x10000, 0, &.{ 2, 4096 }, .bfloat16), makeBufTensor(0x20000, 0, &.{2}, .uint32), 1);
                try std.testing.expectEqual(@as(u32, 512), CountingMock.last_block_dims[0]);
                try qs.ops.argmaxAxis(
                    dev,
                    &cache_512,
                    &enc,
                    makeBufTensor(0x10000, 0, &.{ 1, 20_000_000 }, .float16),
                    makeBufTensor(0x20000, 0, &.{1}, .uint32),
                    1,
                );
                try std.testing.expectEqual(@as(u32, 512), CountingMock.last_block_dims[0]);

                const q = makeBufTensor(0x10000, 0, &.{ 1, 4, 2, 64 }, .bfloat16);
                const k = makeBufTensor(0x20000, 0, &.{ 1, 2, 64, 64 }, .bfloat16);
                const v_t = makeBufTensor(0x30000, 0, &.{ 1, 2, 64, 64 }, .bfloat16);
                const po = makeBufTensor(0x40000, 0, &.{ 4, 2, 4, 64 }, .bfloat16);
                const pm = makeBufTensor(0x50000, 0, &.{ 4, 2, 4 }, .float32);
                const pl = makeBufTensor(0x60000, 0, &.{ 4, 2, 4 }, .float32);
                const out = makeBufTensor(0x70000, 0, &.{ 1, 4, 2, 64 }, .bfloat16);
                try std.testing.expectError(Error.ThreadgroupSizeExceeded, qs.ops.denseSdpaBf16(dev, &cache_512, &enc, q, k, v_t, out, 0.125, false, 0));
                try std.testing.expectError(Error.ThreadgroupSizeExceeded, qs.ops.denseSdpaMlx2PassBf16(dev, &cache_512, &enc, q, k, v_t, po, pm, pl, out, 0.125, false, 0, 4));
            }

            // 6. Host-side launch owner enforces pso.max_tg_threads for EVERY kernel on both
            //    launchThreadgroups and launchThreads (even when grid_threads < tg_threads), and
            //    fails closed when no pipeline is bound (current_max_tg == 0).
            {
                const ticket_512 = op_contract.mintTestTicket();
                const pso_512: qs.Pipeline = .{
                    .vt = &vt,
                    .raw = @ptrFromInt(0x200000),
                    .max_tg_threads = 512,
                    .simd_width = 32,
                    .static_tg_memory_bytes = null,
                    .math_mode = .precise,
                    .kernel_id = op_contract.kernelId("qs_test_limit_512"),
                };
                // Direct helper check independent of Encoder's own launch-owner guard.
                try std.testing.expectError(Error.ThreadgroupSizeExceeded, qs.ops.mlxRequiredThreadgroupThreads(pso_512, 1024));
                try std.testing.expectEqual(@as(u32, 512), try qs.ops.mlxRequiredThreadgroupThreads(pso_512, 512));

                var cb_lim = try qs.CommandBuffer.begin(stream, true);
                var enc_lim = try cb_lim.beginCompute();
                // Fresh encoder before any bindPipeline starts with current_max_tg == 0 and fails closed.
                try std.testing.expectEqual(@as(u32, 0), enc_lim.current_max_tg);
                try std.testing.expectError(Error.FunctionNotFound, enc_lim.launchThreadgroups(ticket_512, .{ 1, 1, 1 }, .{ 32, 1, 1 }));
                try enc_lim.bindPipeline(ticket_512, pso_512);
                try std.testing.expectError(Error.ThreadgroupSizeExceeded, enc_lim.launchThreadgroups(ticket_512, .{ 1, 1, 1 }, .{ 1024, 1, 1 }));
                try std.testing.expectError(Error.ThreadgroupSizeExceeded, enc_lim.launchThreads(ticket_512, .{ 64, 1, 1 }, .{ 1024, 1, 1 }));
                try enc_lim.launchThreadgroups(ticket_512, .{ 1, 1, 1 }, .{ 512, 1, 1 });
                try enc_lim.launchThreads(ticket_512, .{ 64, 1, 1 }, .{ 512, 1, 1 });
                enc_lim.invalidateCachedState();
                // After invalidateCachedState(), current_max_tg == 0 fails closed.
                try std.testing.expectError(Error.ThreadgroupSizeExceeded, enc_lim.launchThreadgroups(ticket_512, .{ 1, 1, 1 }, .{ 32, 1, 1 }));
                // Rebind and end(): end() resets current_max_tg back to 0.
                try enc_lim.bindPipeline(ticket_512, pso_512);
                try std.testing.expectEqual(@as(u32, 512), enc_lim.current_max_tg);
                enc_lim.end();
                try std.testing.expectEqual(@as(u32, 0), enc_lim.current_max_tg);
            }

            // 7. Larger PSO maximum (2048) never overruns kernel's fixed local_max[32]/local_sums[32] (1024).
            var cache_2048 = qs.PipelineCache.init(std.testing.allocator);
            defer cache_2048.deinit();
            CountingMock.resetAll();
            CountingMock.mock_max_threads_per_block = 2048;
            try qs.ops.logsumexpLastDim(dev, &cache_2048, &enc, makeBufTensor(0x10000, 0, &.{ 2, 248320 }, .bfloat16), makeBufTensor(0x20000, 0, &.{ 2, 1 }, .bfloat16));
            try std.testing.expectEqual(@as(u32, qs.ops.MLX_LOCAL_REDUCE_MAX_THREADS), CountingMock.last_block_dims[0]);
        }
    }
}

test "op_contract: #1302 mlx_sdpa_stock.plan, scratch, and dispatchFused cover every branch" {
    const stock = qs.mlx_sdpa_stock;
    const makeInfo = struct {
        fn build(name_str: []const u8, arch_str: []const u8, nax: bool, cores: u32) qs.device.DeviceInfo {
            var info: qs.device.DeviceInfo = .{
                .backend = .metal,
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
    const m5_max = makeInfo("Apple M5 Max", "applegpu_g17s", true, 40);
    const m5_base = makeInfo("Apple M5", "applegpu_g17g", true, 10);
    const m4_max = makeInfo("Apple M4 Max", "applegpu_g16s", false, 40);
    const bf = struct {
        fn s(B: u32, H: u32, kvH: u32, qL: u32, kL: u32, D: u32) stock.StockSdpaShape {
            return .{ .B = B, .H = H, .kvH = kvH, .qL = qL, .kL = kL, .D = D, .V_D = D, .dtype = .bfloat16 };
        }
    }.s;

    // Invalid / empty / non-divisible GQA return `.unfused` (or `.refuse_force_fused` when force_fused=true).
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(0, 16, 2, 1, 64, 128), .{}));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 15, 2, 1, 64, 128), .{}));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 16, 0, 1, 64, 128), .{}));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 16, 2, 0, 64, 128), .{}));
    // CPU stream never plans a Metal kernel even when DeviceInfo is Apple M5 Max (#1302 Commit 1).
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 16, 2, 16, 64, 128), .{ .is_causal = true, .is_gpu_stream = false }));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).refuse_force_fused, std.meta.activeTag(stock.plan(m5_max, bf(1, 16, 2, 16, 64, 128), .{ .is_causal = true, .force_fused = true, .is_gpu_stream = false })));

    // Decode vector & 2-pass (GQA 8, D 256).
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).vector_1pass, std.meta.activeTag(stock.plan(m5_max, bf(1, 16, 2, 1, 512, 256), .{})));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).vector_1pass, std.meta.activeTag(stock.plan(m5_base, bf(1, 16, 2, 1, 2048, 256), .{})));
    const p_2p_max = stock.plan(m5_max, bf(1, 16, 2, 1, 2048, 256), .{});
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).vector_2pass, std.meta.activeTag(p_2p_max));
    const p_2p_base = stock.plan(m5_base, bf(1, 16, 2, 1, 4096, 256), .{});
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).vector_2pass, std.meta.activeTag(p_2p_base));

    // SQ 5..8 GQA 8: split NAX when NAX + SK >= 128 (and takes priority over 2-pass when SK >= 1024);
    // split steel without NAX when SK >= 128; unfused when SK < 128.
    const p_sn = stock.plan(m5_max, bf(1, 16, 2, 6, 256, 256), .{ .is_causal = true });
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).split_nax, std.meta.activeTag(p_sn));
    const p_sn_over_2p = stock.plan(m5_max, bf(1, 16, 2, 6, 2048, 256), .{ .is_causal = true });
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).split_nax, std.meta.activeTag(p_sn_over_2p));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 16, 2, 6, 64, 256), .{ .is_causal = true }));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).split_steel, std.meta.activeTag(stock.plan(m4_max, bf(1, 16, 2, 6, 256, 256), .{ .is_causal = true })));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).split_steel, std.meta.activeTag(stock.plan(m4_max, bf(1, 16, 2, 6, 256, 256), .{ .is_causal = true, .force_fused = true })));

    // SQ > 8 at D = 256: causal SQ >= 512 with B*HQ >= 8 takes full NAX on Apple10;
    // SQ < 512, non-causal, or non-NAX takes unfused; force_fused overrides unfused.
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 16, 2, 12, 64, 256), .{ .is_causal = true }));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 16, 2, 511, 520, 256), .{ .is_causal = true }));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 16, 2, 512, 520, 256), .{}));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 4, 1, 512, 520, 256), .{ .is_causal = true }));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax, std.meta.activeTag(stock.plan(m5_max, bf(1, 16, 2, 512, 520, 256), .{ .is_causal = true })));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax, std.meta.activeTag(stock.plan(m5_max, bf(1, 4, 1, 1024, 1024, 256), .{ .is_causal = true })));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m4_max, bf(1, 16, 2, 512, 520, 256), .{ .is_causal = true }));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax, std.meta.activeTag(stock.plan(m5_max, bf(1, 16, 2, 12, 64, 256), .{ .is_causal = true, .force_fused = true })));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_steel, std.meta.activeTag(stock.plan(m4_max, bf(1, 16, 2, 12, 64, 256), .{ .is_causal = true, .force_fused = true })));

    // SQ > 8 at D = 128, 96, 192, unsupported head dims, and causal SQ > SK.
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax, std.meta.activeTag(stock.plan(m5_max, bf(1, 16, 2, 12, 64, 128), .{ .is_causal = true })));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_steel, std.meta.activeTag(stock.plan(m4_max, bf(1, 16, 2, 12, 64, 128), .{ .is_causal = true })));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax, std.meta.activeTag(stock.plan(m5_max, bf(1, 16, 2, 12, 64, 96), .{ .is_causal = true })));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_steel, std.meta.activeTag(stock.plan(m4_max, bf(1, 16, 2, 12, 64, 96), .{ .is_causal = true })));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 16, 2, 12, 64, 192), .{ .is_causal = true }));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 16, 2, 16, 8, 128), .{ .is_causal = true }));
    // Causal SQ > SK with force_fused=true is refused by Stock MLX `force_fused` contract.
    const p_q_gt_k = stock.plan(m5_max, bf(1, 16, 2, 16, 8, 128), .{ .is_causal = true, .force_fused = true });
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).refuse_force_fused, std.meta.activeTag(p_q_gt_k));
    try std.testing.expect(std.mem.indexOf(u8, p_q_gt_k.refuse_force_fused, "query sequence to be no longer than the key sequence") != null);
    // Unsupported head dims fall back to .unfused on both full and vector paths (Stock use_fallback R2/R4).
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 8, 4, 16, 64, 32), .{}));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 8, 4, 1, 64, 80), .{}));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_steel, std.meta.activeTag(stock.plan(m5_max, bf(1, 8, 4, 16, 64, 80), .{})));

    // Non-NAX D = 256 causal SQ >= 2048 rule (Stock use_fallback Branch B): SQ == SK -> full_steel, SQ != SK -> unfused.
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_steel, std.meta.activeTag(stock.plan(m4_max, bf(1, 8, 4, 2048, 2048, 256), .{ .is_causal = true })));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m4_max, bf(1, 8, 4, 2048, 3071, 256), .{ .is_causal = true }));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m4_max, bf(1, 8, 4, 2048, 2048, 256), .{ .has_arr_mask = true }));

    // Array mask (#1358): Stock complete use_fallback rule allows NAX full attention at D=256 when
    // SQ >= 1024 or (SQ >= 512 and B*HQ >= 8), and for D in {64, 96, 128} at SQ > 8.
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 16, 2, 12, 64, 256), .{ .has_arr_mask = true }));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 8, 4, 511, 512, 256), .{ .has_arr_mask = true }));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 4, 2, 512, 512, 256), .{ .has_arr_mask = true }));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax, std.meta.activeTag(stock.plan(m5_max, bf(1, 8, 4, 512, 512, 256), .{ .has_arr_mask = true })));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax, std.meta.activeTag(stock.plan(m5_max, bf(1, 8, 4, 700, 1723, 256), .{ .has_arr_mask = true })));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax, std.meta.activeTag(stock.plan(m5_max, bf(1, 8, 4, 2048, 3071, 256), .{ .has_arr_mask = true })));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax, std.meta.activeTag(stock.plan(m5_max, bf(1, 4, 2, 1024, 1024, 256), .{ .has_arr_mask = true })));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 16, 2, 6, 256, 256), .{ .has_arr_mask = true }));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).vector_1pass, std.meta.activeTag(stock.plan(m5_max, bf(1, 16, 2, 1, 64, 128), .{ .has_arr_mask = true })));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax, std.meta.activeTag(stock.plan(m5_max, bf(1, 16, 2, 12, 64, 128), .{ .has_arr_mask = true })));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_steel, std.meta.activeTag(stock.plan(m4_max, bf(1, 16, 2, 12, 64, 128), .{ .has_arr_mask = true })));

    // gpt-oss 20B prefill sinks (D=64, 64x8, SQ=2048, SK=2048): causal+sinks, bool+sinks, window+causal+sinks -> .full_nax on NAX;
    // on non-NAX (m4_max), MLX chooses .full_steel.
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax, std.meta.activeTag(stock.plan(m5_max, bf(1, 64, 8, 2048, 2048, 64), .{ .is_causal = true, .has_sinks = true })));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax, std.meta.activeTag(stock.plan(m5_max, bf(1, 64, 8, 2048, 2048, 64), .{ .has_arr_mask = true, .has_sinks = true })));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax, std.meta.activeTag(stock.plan(m5_max, bf(1, 64, 8, 2048, 2048, 64), .{ .is_causal = true, .has_sinks = true, .window_size = 128 })));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_steel, std.meta.activeTag(stock.plan(m4_max, bf(1, 64, 8, 2048, 2048, 64), .{ .is_causal = true, .has_sinks = true })));
    // gpt-oss 20B decode sinks (D=64, 64x8, SQ=1): SK=67 -> .vector_1pass, SK=4099 -> .vector_2pass, SK=4099 win=128 -> .vector_1pass (visible_keys=256 < 1024).
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).vector_1pass, std.meta.activeTag(stock.plan(m5_max, bf(1, 64, 8, 1, 67, 64), .{ .is_causal = true, .has_sinks = true })));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).vector_2pass, std.meta.activeTag(stock.plan(m5_max, bf(1, 64, 8, 1, 4099, 64), .{ .is_causal = true, .has_sinks = true })));
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).vector_1pass, std.meta.activeTag(stock.plan(m5_max, bf(1, 64, 8, 1, 4099, 64), .{ .is_causal = true, .has_sinks = true, .window_size = 128 })));
    // L1 rows 3 & 4: sinks HQ=8 HKV=1 SQ=5 (SQ*gqa=40 > 32) -> .unfused (both bool mask and unmasked).
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 8, 1, 5, 64, 128), .{ .has_arr_mask = true, .has_sinks = true }));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 8, 1, 5, 64, 128), .{ .has_sinks = true }));
    // Non-fused bf16 masked/sinks/window shapes (e.g. D=48, SQ>SK) route to Stock .unfused.
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 4, 2, 2, 16, 48), .{ .is_causal = true, .has_sinks = true }));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 4, 2, 2, 4096, 48), .{ .is_causal = true, .has_sinks = true }));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m4_max, bf(1, 4, 2, 2, 16, 48), .{ .has_arr_mask = true, .has_sinks = true }));
    try std.testing.expectEqual(stock.StockSdpaPlan.unfused, stock.plan(m5_max, bf(1, 4, 2, 20, 16, 64), .{ .is_causal = true, .has_sinks = true }));

    // Scratch sizing: 3 specs for .split_nax, .split_steel, and .vector_2pass; null for single-pass / full / non-fused plans.
    const sn_scr = (try stock.scratch(p_sn, bf(1, 16, 2, 6, 256, 256))).?;
    try std.testing.expectEqual(qs.DType.float32, sn_scr[0].dtype);
    try std.testing.expectEqualSlices(i32, &.{ 1, 16, 6, @intCast(p_sn.split_nax.blocks), 256 }, sn_scr[0].shape());
    try std.testing.expectEqualSlices(i32, &.{ 1, 16, 6, @intCast(p_sn.split_nax.blocks) }, sn_scr[1].shape());
    const tp_scr = (try stock.scratch(p_2p_max, bf(2, 16, 2, 1, 2048, 256))).?;
    try std.testing.expectEqual(qs.DType.bfloat16, tp_scr[0].dtype);
    try std.testing.expectEqualSlices(i32, &.{ 2, 16, 1, @intCast(p_2p_max.vector_2pass.blocks), 256 }, tp_scr[0].shape());
    try std.testing.expectEqualSlices(i32, &.{ 2, 16, 1, @intCast(p_2p_max.vector_2pass.blocks) }, tp_scr[2].shape());
    try std.testing.expectEqual(@as(?[3]stock.ScratchSpec, null), try stock.scratch(.{ .vector_1pass = .{ .csl = false } }, bf(1, 16, 2, 1, 512, 256)));
    try std.testing.expectEqual(@as(?[3]stock.ScratchSpec, null), try stock.scratch(.{ .full_nax = .{ .bq = 64, .bk = 32, .wm = 4, .wn = 1, .dsplit = false } }, bf(1, 16, 2, 12, 64, 128)));
    try std.testing.expectEqual(@as(?[3]stock.ScratchSpec, null), try stock.scratch(.unfused, bf(1, 16, 2, 12, 64, 256)));

    // Dispatch contracts: non-metal rejected, non-fused plans rejected with UnsupportedOperation,
    // missing scratch rejected with InvalidShape.
    CountingMock.resetAll();
    const metal_vt = CountingMock.makeVTable(.metal);
    const cuda_vt = CountingMock.makeVTable(.cuda);
    const dev_nax: qs.Device = .{ .vt = &metal_vt, .raw = @ptrFromInt(0x1000), .info = m5_max, .env = try qs.config.snapshot() };
    const cuda_dev: qs.Device = .{ .vt = &cuda_vt, .raw = @ptrFromInt(0x1000), .info = m5_max, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &metal_vt, .raw = @ptrFromInt(0x2000) };
    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();
    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();
    const q = makeBufTensor(0x10000, 0, &.{ 1, 16, 6, 256 }, .bfloat16);
    const k = makeBufTensor(0x20000, 0, &.{ 1, 2, 64, 256 }, .bfloat16);
    const v = makeBufTensor(0x30000, 0, &.{ 1, 2, 64, 256 }, .bfloat16);
    const o = makeBufTensor(0x40000, 0, &.{ 1, 16, 6, 256 }, .bfloat16);

    try std.testing.expectError(Error.UnsupportedOperation, stock.dispatchFused(cuda_dev, &cache, &enc, .{ .vector_1pass = .{ .csl = false } }, q, k, v, o, 0.0625, .{}));
    try std.testing.expectError(Error.UnsupportedOperation, stock.dispatchFused(dev_nax, &cache, &enc, .unfused, q, k, v, o, 0.0625, .{ .is_causal = true }));
    try std.testing.expectError(Error.UnsupportedOperation, stock.dispatchFused(dev_nax, &cache, &enc, .full_blocked_d512, q, k, v, o, 0.0625, .{ .is_causal = true }));
    try std.testing.expectError(Error.UnsupportedOperation, stock.dispatchFused(dev_nax, &cache, &enc, .full_nax_pad96, q, k, v, o, 0.0625, .{}));
    try std.testing.expectError(Error.UnsupportedOperation, stock.dispatchFused(dev_nax, &cache, &enc, .{ .refuse_force_fused = "refused" }, q, k, v, o, 0.0625, .{}));
    try std.testing.expectError(Error.UnsupportedOperation, stock.dispatchFused(dev_nax, &cache, &enc, .{ .unavailable = .full_nax }, q, k, v, o, 0.0625, .{}));
    try std.testing.expectError(Error.InvalidShape, stock.dispatchFused(dev_nax, &cache, &enc, p_sn, q, k, v, o, 0.0625, .{ .is_causal = true }));
    try std.testing.expectError(Error.InvalidShape, stock.dispatchFused(dev_nax, &cache, &enc, p_2p_max, q, k, v, o, 0.0625, .{ .is_causal = true }));

    // Full NAX D=256 dispatches Stock MLX's dsplit kernel (`wn=2`), with `.mlx_stock` math mode.
    const p_full256 = stock.plan(m5_max, bf(1, 16, 2, 12, 64, 256), .{ .is_causal = true, .force_fused = true });
    CountingMock.resetCounts();
    try stock.dispatchFused(dev_nax, &cache, &enc, p_full256, q, k, v, o, 0.0625, .{ .is_causal = true });
    try std.testing.expectEqual(@as(?qs.types.MathMode, .mlx_stock), CountingMock.last_compile_math_mode);
    try std.testing.expectEqualStrings("steel_attention_dsplit_bfloat16_bq64_bk32_bd256_bv256_wm4_wn2_maskbfloat16", CountingMock.dispatchedPipelines()[0]);
    try std.testing.expectEqual([3]u32{ 32, 4, 2 }, CountingMock.last_block_dims);

    // #1383 / #1345 unmasked causal D=256 NAX prefill (Qwen3.5 / Gemma 3 prompt shapes: q=2048, k=4096 & 16384):
    // mlx_sdpa_stock MUST pick `.full_nax` and dispatch Stock MLX's dsplit kernel (`wn=2`).
    for ([_]u32{ 4096, 16384 }) |sk_256| {
        const picked_256 = stock.plan(m5_max, bf(1, 32, 2, 2048, sk_256, 256), .{ .is_causal = true });
        try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax, std.meta.activeTag(picked_256));
        const q256 = makeBufTensor(0x10000, 0, &.{ 1, 32, 2048, 256 }, .bfloat16);
        const k256 = makeBufTensor(0x20000, 0, &.{ 1, 2, @intCast(sk_256), 256 }, .bfloat16);
        const v256 = makeBufTensor(0x30000, 0, &.{ 1, 2, @intCast(sk_256), 256 }, .bfloat16);
        const o256 = makeBufTensor(0x40000, 0, &.{ 1, 32, 2048, 256 }, .bfloat16);
        CountingMock.resetCounts();
        try stock.dispatchFused(dev_nax, &cache, &enc, picked_256, q256, k256, v256, o256, 0.0625, .{ .is_causal = true });
        try std.testing.expectEqualStrings("steel_attention_dsplit_bfloat16_bq64_bk32_bd256_bv256_wm4_wn2_maskbfloat16", CountingMock.dispatchedPipelines()[0]);
        try std.testing.expectEqual([3]u32{ 32, 4, 2 }, CountingMock.last_block_dims);
    }

    // Stock NAX full attention (#1358): dispatches steel_attention_dsplit with bool and bfloat16 masks,
    // dispatches stock NAX D=96 through .full_nax (leaving native supportsFullNax(96) == false),
    // rejects mismatched float32 mask on bf16 full dispatch.
    const m_bool = makeBufTensor(0x50000, 0, &.{ 1, 1, 6, 64 }, .bool_);
    const m_bf16 = makeBufTensor(0x60000, 0, &.{ 1, 1, 6, 64 }, .bfloat16);
    const m_f32 = makeBufTensor(0x70000, 0, &.{ 1, 1, 6, 64 }, .float32);
    try std.testing.expect(!qs.mlx_nax_sdpa.supportsFullNax(96));
    try std.testing.expect(stock.supportsNaxFullDims(96, 96));
    CountingMock.resetCounts();
    try stock.dispatchFused(dev_nax, &cache, &enc, p_full256, q, k, v, o, 0.0625, .{ .mask = m_bool, .full_mask_strides = .{ 0, 0, 64 } });
    try std.testing.expectEqual(@as(?qs.types.MathMode, .mlx_stock), CountingMock.last_compile_math_mode);
    try std.testing.expectEqualStrings("steel_attention_dsplit_bfloat16_bq64_bk32_bd256_bv256_wm4_wn2_maskbool_", CountingMock.last_bound_name);
    CountingMock.resetCounts();
    try stock.dispatchFused(dev_nax, &cache, &enc, p_full256, q, k, v, o, 0.0625, .{ .mask = m_bf16, .full_mask_strides = .{ 0, 0, 64 } });
    try std.testing.expectEqualStrings("steel_attention_dsplit_bfloat16_bq64_bk32_bd256_bv256_wm4_wn2_maskbfloat16", CountingMock.last_bound_name);
    const q96 = makeBufTensor(0x10000, 0, &.{ 1, 8, 12, 96 }, .bfloat16);
    const k96 = makeBufTensor(0x20000, 0, &.{ 1, 4, 64, 96 }, .bfloat16);
    const v96 = makeBufTensor(0x30000, 0, &.{ 1, 4, 64, 96 }, .bfloat16);
    const o96 = makeBufTensor(0x40000, 0, &.{ 1, 8, 12, 96 }, .bfloat16);
    const p_full96 = stock.plan(m5_max, bf(1, 8, 4, 12, 64, 96), .{ .is_causal = true });
    CountingMock.resetCounts();
    try stock.dispatchFused(dev_nax, &cache, &enc, p_full96, q96, k96, v96, o96, 0.10206207, .{ .is_causal = true });
    try std.testing.expectEqual(@as(?qs.types.MathMode, .mlx_stock), CountingMock.last_compile_math_mode);
    try std.testing.expectEqualStrings("steel_attention_bfloat16_bq64_bk32_bd96_bv96_wm4_wn1_maskbfloat16", CountingMock.last_bound_name);
    try std.testing.expectError(Error.InvalidDType, stock.dispatchFused(dev_nax, &cache, &enc, p_full256, q, k, v, o, 0.0625, .{ .mask = m_f32, .full_mask_strides = .{ 0, 0, 64 } }));

    // gpt-oss 20B full NAX prefill with sinks (FC 302, buffer 7) and sliding window (FC 304):
    // D=64, HQ=64, HKV=8, SQ=2048, SK=2048 -> steel_attention_bfloat16_bq64_bk32_bd64_bv64_wm4_wn1_mask{bfloat16,bool_}.
    {
        const q64 = makeBufTensor(0x10000, 0, &.{ 1, 64, 2048, 64 }, .bfloat16);
        const k64 = makeBufTensor(0x20000, 0, &.{ 1, 8, 2048, 64 }, .bfloat16);
        const v64 = makeBufTensor(0x30000, 0, &.{ 1, 8, 2048, 64 }, .bfloat16);
        const o64 = makeBufTensor(0x40000, 0, &.{ 1, 64, 2048, 64 }, .bfloat16);
        const s64 = makeBufTensor(0x50000, 0, &.{64}, .bfloat16);
        const s_bad = makeBufTensor(0x58000, 0, &.{32}, .bfloat16);
        const mb64 = makeBufTensor(0x60000, 0, &.{ 1, 1, 2048, 2048 }, .bool_);
        const p64 = stock.plan(m5_max, bf(1, 64, 8, 2048, 2048, 64), .{ .is_causal = true, .has_sinks = true });
        CountingMock.resetCounts();
        try stock.dispatchFused(dev_nax, &cache, &enc, p64, q64, k64, v64, o64, 0.125, .{ .sinks = s64, .is_causal = true });
        try std.testing.expectEqual(@as(?qs.types.MathMode, .mlx_stock), CountingMock.last_compile_math_mode);
        try std.testing.expectEqualStrings("steel_attention_bfloat16_bq64_bk32_bd64_bv64_wm4_wn1_maskbfloat16", CountingMock.dispatchedPipelines()[0]);
        CountingMock.resetCounts();
        try stock.dispatchFused(dev_nax, &cache, &enc, p64, q64, k64, v64, o64, 0.125, .{ .mask = mb64, .full_mask_strides = .{ 0, 0, 2048 }, .sinks = s64 });
        try std.testing.expectEqual(@as(?qs.types.MathMode, .mlx_stock), CountingMock.last_compile_math_mode);
        try std.testing.expectEqualStrings("steel_attention_bfloat16_bq64_bk32_bd64_bv64_wm4_wn1_maskbool_", CountingMock.dispatchedPipelines()[0]);
        CountingMock.resetCounts();
        try stock.dispatchFused(dev_nax, &cache, &enc, p64, q64, k64, v64, o64, 0.125, .{ .sinks = s64, .is_causal = true, .window_size = 128 });
        try std.testing.expectEqualStrings("steel_attention_bfloat16_bq64_bk32_bd64_bv64_wm4_wn1_maskbfloat16", CountingMock.dispatchedPipelines()[0]);
        // Bad sink length and invalid window_size == 0 fail closed.
        try std.testing.expectError(Error.InvalidShape, stock.dispatchFused(dev_nax, &cache, &enc, p64, q64, k64, v64, o64, 0.125, .{ .sinks = s_bad, .is_causal = true }));
        try std.testing.expectError(Error.InvalidShape, stock.dispatchFused(dev_nax, &cache, &enc, p64, q64, k64, v64, o64, 0.125, .{ .sinks = s64, .is_causal = true, .window_size = 0 }));
    }

    // Masked / sinks / windowed vector SDPA contracts (1-pass and 2-pass):
    {
        const qv = makeBufTensor(0x10000, 0, &.{ 1, 8, 2, 128 }, .bfloat16);
        const kv = makeBufTensor(0x20000, 0, &.{ 1, 2, 64, 128 }, .bfloat16);
        const vv = makeBufTensor(0x30000, 0, &.{ 1, 2, 64, 128 }, .bfloat16);
        const ov = makeBufTensor(0x40000, 0, &.{ 1, 8, 2, 128 }, .bfloat16);
        const mv = makeBufTensor(0x50000, 0, &.{ 1, 8, 2, 64 }, .bool_);
        const sv = makeBufTensor(0x60000, 0, &.{8}, .bfloat16);
        const s_bad = makeBufTensor(0x68000, 0, &.{4}, .bfloat16);
        const po = makeBufTensor(0x70000, 0, &.{ 1, 8, 2, 64, 128 }, .bfloat16);
        const pm = makeBufTensor(0x80000, 0, &.{ 1, 8, 2, 64 }, .float32);
        const pl = makeBufTensor(0x90000, 0, &.{ 1, 8, 2, 64 }, .float32);
        const pv1: stock.StockSdpaPlan = .{ .vector_1pass = .{ .csl = false } };
        const pv2: stock.StockSdpaPlan = .{ .vector_2pass = .{ .csl = false, .blocks = 64, .use_gqa_p1 = false } };
        CountingMock.resetCounts();
        try stock.dispatchFused(dev_nax, &cache, &enc, pv1, qv, kv, vv, ov, 0.08838835, .{ .mask = mv, .vector_mask_strides = .{ .kv_seq = 1, .q_seq = 64, .head = 128 }, .sinks = sv });
        try std.testing.expectEqualStrings("sdpa_vector_bfloat16_t_128_128", CountingMock.dispatchedPipelines()[0]);
        CountingMock.resetCounts();
        try stock.dispatchFused(dev_nax, &cache, &enc, pv2, qv, kv, vv, ov, 0.08838835, .{ .mask = mv, .vector_mask_strides = .{ .kv_seq = 1, .q_seq = 64, .head = 128 }, .sinks = sv, .scratch = .{ po, pm, pl } });
        try std.testing.expectEqualStrings("sdpa_vector_2pass_1_bfloat16_t_128_128", CountingMock.dispatchedPipelines()[0]);
        try std.testing.expectEqualStrings("sdpa_vector_2pass_2_bfloat16_t_128", CountingMock.dispatchedPipelines()[1]);
        try std.testing.expectError(Error.InvalidShape, stock.dispatchFused(dev_nax, &cache, &enc, pv1, qv, kv, vv, ov, 0.08838835, .{ .mask = mv, .sinks = s_bad }));
    }

    // Stock NAX D=512 (#1395): dispatches steel_attention_dsplit_bfloat16_bq32_bk32_bd512_bv512_wm2_wn4_mask{bfloat16,bool_},
    // refuses .full_blocked_d512 with UnsupportedOperation.
    const q512 = makeBufTensor(0x10000, 0, &.{ 1, 32, 64, 512 }, .bfloat16);
    const k512 = makeBufTensor(0x20000, 0, &.{ 1, 4, 64, 512 }, .bfloat16);
    const v512 = makeBufTensor(0x30000, 0, &.{ 1, 4, 64, 512 }, .bfloat16);
    const o512 = makeBufTensor(0x40000, 0, &.{ 1, 32, 64, 512 }, .bfloat16);
    const m512_bool = makeBufTensor(0x50000, 0, &.{ 1, 1, 64, 64 }, .bool_);
    const m512_bf16 = makeBufTensor(0x60000, 0, &.{ 1, 1, 64, 64 }, .bfloat16);
    try std.testing.expect(!qs.mlx_nax_sdpa.supportsFullNax(512));
    try std.testing.expect(stock.supportsNaxFullDims(512, 512));
    const p512 = stock.plan(m5_max, bf(1, 32, 4, 1024, 1024, 512), .{ .is_causal = true });
    try std.testing.expectEqual(std.meta.Tag(stock.StockSdpaPlan).full_nax, std.meta.activeTag(p512));
    CountingMock.resetCounts();
    try stock.dispatchFused(dev_nax, &cache, &enc, p512, q512, k512, v512, o512, 0.044194174, .{ .is_causal = true });
    try std.testing.expectEqual(@as(?qs.types.MathMode, .mlx_stock), CountingMock.last_compile_math_mode);
    try std.testing.expectEqualStrings("steel_attention_dsplit_bfloat16_bq32_bk32_bd512_bv512_wm2_wn4_maskbfloat16", CountingMock.last_bound_name);
    CountingMock.resetCounts();
    try stock.dispatchFused(dev_nax, &cache, &enc, p512, q512, k512, v512, o512, 0.044194174, .{ .mask = m512_bool, .full_mask_strides = .{ 0, 0, 64 } });
    try std.testing.expectEqual(@as(?qs.types.MathMode, .mlx_stock), CountingMock.last_compile_math_mode);
    try std.testing.expectEqualStrings("steel_attention_dsplit_bfloat16_bq32_bk32_bd512_bv512_wm2_wn4_maskbool_", CountingMock.last_bound_name);
    CountingMock.resetCounts();
    try stock.dispatchFused(dev_nax, &cache, &enc, p512, q512, k512, v512, o512, 0.044194174, .{ .mask = m512_bf16, .full_mask_strides = .{ 0, 0, 64 } });
    try std.testing.expectEqualStrings("steel_attention_dsplit_bfloat16_bq32_bk32_bd512_bv512_wm2_wn4_maskbfloat16", CountingMock.last_bound_name);
    try std.testing.expectError(Error.UnsupportedOperation, stock.dispatchFused(dev_nax, &cache, &enc, .full_blocked_d512, q512, k512, v512, o512, 0.044194174, .{ .is_causal = true }));
}

test "op_contract: #1358 #1374 1-to-1 MLX v0.33.0 use_split, has_fused_kernel, use_fallback, and single-owner plan" {
    const stock = qs.mlx_sdpa_stock;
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
    try std.testing.expectEqual(stock.StockSdpaPlan.full_nax_pad96, stock.plan(m5_max, mk(1, 8, 4, 512, 512, 80, 80, .bfloat16), .{}));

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
    const m1_call: qs.mlx.stock_route.MatmulCall = .{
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
    try std.testing.expectEqual(std.meta.Tag(qs.mlx.stock_route.MatmulRoute).invalid, std.meta.activeTag(qs.mlx.stock_route.routeMatmul(m1_call)));
    var m1_direct = m1_call;
    m1_direct.allow_m1 = true;
    try std.testing.expectEqual(std.meta.Tag(qs.mlx.stock_route.MatmulRoute).fused, std.meta.activeTag(qs.mlx.stock_route.routeMatmul(m1_direct)));
}

test "op_contract mlx_sdpa_stock (#1345 PR 2): f16/f32 vector, 2pass, split (NAX+Steel), full (NAX+Steel) dispatch and contracts" {
    CountingMock.resetAll();
    const metal_vt = CountingMock.makeVTable(.metal);
    const cuda_vt = CountingMock.makeVTable(.cuda);
    const dev_nax = try makeNamedNaxDev(&metal_vt, "Apple M5 Max", true);
    const dev_non_nax = try makeNamedNaxDev(&metal_vt, "Apple M4 Max", false);
    const dev_cuda = try makeNamedNaxDev(&cuda_vt, "NVIDIA", false);
    const stream: qs.Stream = .{ .vt = &metal_vt, .raw = @ptrFromInt(0x2000) };

    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();
    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    const stock = qs.mlx_sdpa_stock;
    for ([_]qs.DType{ .float16, .float32 }) |dt| {
        const q1 = makeBufTensor(0x10000, 0, &.{ 1, 8, 1, 128 }, dt);
        const k1 = makeBufTensor(0x20000, 0, &.{ 1, 2, 67, 128 }, dt);
        const v1 = makeBufTensor(0x30000, 0, &.{ 1, 2, 67, 128 }, dt);
        const o1 = makeBufTensor(0x40000, 0, &.{ 1, 8, 1, 128 }, dt);
        const mb = makeBufTensor(0x50000, 0, &.{ 1, 8, 1, 67 }, .bool_);
        const sb = makeBufTensor(0x60000, 0, &.{8}, dt);

        // 1-pass vector (masked + sinks + window) compiles .mlx_stock and dispatches 1 kernel.
        CountingMock.resetCounts();
        try stock.dispatchVector1Pass(dev_nax, &cache, &enc, q1, k1, v1, mb, sb, o1, 0.088, false, 64, .{ .kv_seq = 1, .q_seq = 67, .head = 67 }, .mlx_abi);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try std.testing.expectEqual(@as(?qs.types.MathMode, .mlx_stock), CountingMock.last_compile_math_mode);

        // 2-pass vector (general + _gqa_) dispatches 2 kernels.
        const po2 = makeBufTensor(0x70000, 0, &.{ 1, 8, 1, 64, 128 }, dt);
        const sm2 = makeBufTensor(0x80000, 0, &.{ 1, 8, 1, 64 }, .float32);
        const mx2 = makeBufTensor(0x90000, 0, &.{ 1, 8, 1, 64 }, .float32);
        CountingMock.resetCounts();
        try stock.dispatchVector2Pass(dev_nax, &cache, &enc, q1, k1, v1, mb, sb, po2, sm2, mx2, o1, 0.088, false, 64, false, -1, .{ .kv_seq = 1, .q_seq = 67, .head = 67 }, .mlx_abi);
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);

        const qg = makeBufTensor(0x10000, 0, &.{ 1, 8, 1, 128 }, dt);
        const kg = makeBufTensor(0x20000, 0, &.{ 1, 1, 8195, 128 }, dt);
        const vg = makeBufTensor(0x30000, 0, &.{ 1, 1, 8195, 128 }, dt);
        CountingMock.resetCounts();
        try stock.dispatchVector2Pass(dev_nax, &cache, &enc, qg, kg, vg, null, null, po2, sm2, mx2, o1, 0.088, false, 64, true, -1, .{}, .mlx_abi);
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);

        // Split attention: NAX on M5, Steel on non-NAX M4; NAX refused on non-NAX.
        const qs_t = makeBufTensor(0x10000, 0, &.{ 1, 16, 6, 128 }, dt);
        const ks_t = makeBufTensor(0x20000, 0, &.{ 1, 2, 256, 128 }, dt);
        const vs_t = makeBufTensor(0x30000, 0, &.{ 1, 2, 256, 128 }, dt);
        const os_t = makeBufTensor(0x40000, 0, &.{ 1, 16, 6, 128 }, dt);
        const po_s = makeBufTensor(0x70000, 0, &.{ 1, 16, 6, 8, 128 }, .float32);
        const sm_s = makeBufTensor(0x80000, 0, &.{ 1, 16, 6, 8 }, .float32);
        const mx_s = makeBufTensor(0x90000, 0, &.{ 1, 16, 6, 8 }, .float32);
        CountingMock.resetCounts();
        try stock.dispatchSplit(dev_nax, &cache, &enc, qs_t, ks_t, vs_t, po_s, sm_s, mx_s, os_t, 0.088, true, true, 8, 1, 3, 16, 32, 1, 1, .mlx_abi);
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        CountingMock.resetCounts();
        try stock.dispatchSplit(dev_non_nax, &cache, &enc, qs_t, ks_t, vs_t, po_s, sm_s, mx_s, os_t, 0.088, true, false, 8, 1, 2, 32, 32, 4, 2, .mlx_abi);
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        try std.testing.expectError(Error.UnsupportedOperation, stock.dispatchSplit(dev_non_nax, &cache, &enc, qs_t, ks_t, vs_t, po_s, sm_s, mx_s, os_t, 0.088, true, true, 8, 1, 3, 16, 32, 1, 1, .mlx_abi));

        // Full attention: NAX on M5 (with bool mask + sinks + window), Steel on non-NAX M4; non-Metal rejected.
        const qf = makeBufTensor(0x10000, 0, &.{ 1, 8, 16, 128 }, dt);
        const kf = makeBufTensor(0x20000, 0, &.{ 1, 2, 64, 128 }, dt);
        const vf = makeBufTensor(0x30000, 0, &.{ 1, 2, 64, 128 }, dt);
        const of = makeBufTensor(0x40000, 0, &.{ 1, 8, 16, 128 }, dt);
        const mf = makeBufTensor(0x50000, 0, &.{ 1, 8, 16, 64 }, .bool_);
        CountingMock.resetCounts();
        try stock.dispatchFull(dev_nax, &cache, &enc, qf, kf, vf, mf, .{ 8 * 16 * 64, 16 * 64, 64 }, sb, of, 0.088, false, -1, true, 64, 32, 4, 1, .mlx_abi);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        CountingMock.resetCounts();
        try stock.dispatchFull(dev_non_nax, &cache, &enc, qf, kf, vf, mf, .{ 8 * 16 * 64, 16 * 64, 64 }, sb, of, 0.088, false, -1, false, 32, 16, 4, 1, .mlx_abi);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try std.testing.expectError(Error.UnsupportedOperation, stock.dispatchFull(dev_cuda, &cache, &enc, qf, kf, vf, null, .{ 0, 0, 0 }, null, of, 0.088, true, -1, false, 32, 16, 4, 1, .mlx_abi));
        try std.testing.expectError(Error.UnsupportedOperation, stock.dispatchVector1Pass(dev_cuda, &cache, &enc, q1, k1, v1, null, null, o1, 0.088, false, -1, .{}, .mlx_abi));
    }
}

test "op_contract: #1345 Stock MLX 0.33.0 SDPA 2-pass decision & block count per architecture letter" {
    const stock = qs.mlx_sdpa_stock;

    // Architecture suffix derivation via observed MTLDevice.architecture.name (overrides generic Paravirtual name).
    const ArchRow = struct {
        arch_name: []const u8,
        devc: u8,
        tgs: u32,
        use_2p_1024_mha: bool,
        use_2p_4096_gqa: bool,
        blks_ns2_sk16k: u32,
        blks_ns4_sk4k: u32,
        blks_ns8_sk4k: u32,
        blks_ns8_sk16k: u32,
        blks_ns8_sk64k: u32,
        blks_ns8_sk80k: u32,
    };
    const rows = [_]ArchRow{
        // 'g': base Mac / Paravirtual base
        .{ .arch_name = "applegpu_g15g", .devc = 'g', .tgs = 160, .use_2p_1024_mha = false, .use_2p_4096_gqa = true, .blks_ns2_sk16k = 32, .blks_ns4_sk4k = 64, .blks_ns8_sk4k = 64, .blks_ns8_sk16k = 64, .blks_ns8_sk64k = 64, .blks_ns8_sk80k = 64 },
        // 'p': phone / Paravirtual phone
        .{ .arch_name = "applegpu_g17p", .devc = 'p', .tgs = 160, .use_2p_1024_mha = false, .use_2p_4096_gqa = true, .blks_ns2_sk16k = 32, .blks_ns4_sk4k = 64, .blks_ns8_sk4k = 64, .blks_ns8_sk16k = 64, .blks_ns8_sk64k = 64, .blks_ns8_sk80k = 64 },
        // 'c': Pro
        .{ .arch_name = "applegpu_g16c", .devc = 'c', .tgs = 320, .use_2p_1024_mha = false, .use_2p_4096_gqa = true, .blks_ns2_sk16k = 32, .blks_ns4_sk4k = 64, .blks_ns8_sk4k = 64, .blks_ns8_sk16k = 64, .blks_ns8_sk64k = 64, .blks_ns8_sk80k = 64 },
        // Virtual Macs: MLX takes the last letter of any name, so this is not a base GPU.
        .{ .arch_name = "paravirtual", .devc = 'l', .tgs = 320, .use_2p_1024_mha = false, .use_2p_4096_gqa = true, .blks_ns2_sk16k = 32, .blks_ns4_sk4k = 64, .blks_ns8_sk4k = 64, .blks_ns8_sk16k = 64, .blks_ns8_sk64k = 64, .blks_ns8_sk80k = 64 },
        // 's': Max
        .{ .arch_name = "applegpu_g17s", .devc = 's', .tgs = 320, .use_2p_1024_mha = true, .use_2p_4096_gqa = true, .blks_ns2_sk16k = 64, .blks_ns4_sk4k = 64, .blks_ns8_sk4k = 128, .blks_ns8_sk16k = 256, .blks_ns8_sk64k = 512, .blks_ns8_sk80k = 1024 },
        // 'd': Ultra
        .{ .arch_name = "applegpu_g17d", .devc = 'd', .tgs = 320, .use_2p_1024_mha = true, .use_2p_4096_gqa = true, .blks_ns2_sk16k = 256, .blks_ns4_sk4k = 128, .blks_ns8_sk4k = 128, .blks_ns8_sk16k = 512, .blks_ns8_sk64k = 1024, .blks_ns8_sk80k = 1024 },
    };
    for (rows) |r| {
        var info: qs.device.DeviceInfo = .{ .backend = .metal };
        info.observation.setName("Apple Paravirtual device");
        info.observation.setArchName(r.arch_name);
        try std.testing.expectEqual(r.devc, stock.stockArchChar(info));
        try std.testing.expectEqual(r.tgs, stock.targetTgsForInfo(info));
        try std.testing.expectEqual(r.use_2p_1024_mha, stock.stockShouldUseSdpa2Pass(r.devc, 8, 8, 1, 1024, -1, true));
        try std.testing.expectEqual(r.use_2p_4096_gqa, stock.stockShouldUseSdpa2Pass(r.devc, 8, 2, 1, 4096, -1, true));
        try std.testing.expectEqual(r.blks_ns2_sk16k, stock.stockSdpa2PassBlocks(r.devc, 2, 1, 16384, -1, true));
        try std.testing.expectEqual(r.blks_ns4_sk4k, stock.stockSdpa2PassBlocks(r.devc, 4, 1, 4096, -1, true));
        try std.testing.expectEqual(r.blks_ns8_sk4k, stock.stockSdpa2PassBlocks(r.devc, 8, 1, 4096, -1, true));
        try std.testing.expectEqual(r.blks_ns8_sk16k, stock.stockSdpa2PassBlocks(r.devc, 8, 1, 16384, -1, true));
        try std.testing.expectEqual(r.blks_ns8_sk64k, stock.stockSdpa2PassBlocks(r.devc, 8, 1, 65536, -1, true));
        try std.testing.expectEqual(r.blks_ns8_sk80k, stock.stockSdpa2PassBlocks(r.devc, 8, 1, 80000, -1, true));
    }

    // visible_keys & window_size routing (`scaled_dot_product_attention.cpp:712-718, 2017-2023`):
    // SK=4099 with causal window=513 and SQ=2 -> visible_keys = min(4099, 513 + 2 - 1) = 514 (< 1024 -> 1-pass!).
    try std.testing.expectEqual(@as(u32, 514), stock.stockVisibleKeys(4099, 2, 513, true));
    try std.testing.expectEqual(@as(u32, 1027), stock.stockVisibleKeys(4099, 2, 513, false));
    try std.testing.expect(!stock.stockShouldUseSdpa2Pass('d', 4, 2, 2, 4099, 513, true));
    try std.testing.expect(stock.stockShouldUseSdpa2Pass('d', 4, 2, 2, 4099, 1500, true));
    // Single-token causal window: csl = do_causal && SQ > 1 = false -> span = 2*window_size.
    try std.testing.expect(stock.stockShouldUseSdpa2Pass('d', 4, 2, 1, 4099, 513, true));

    // Single-owner `stockSdpaChoice` and `plan` vector shape gates (`scaled_dot_product_attention.cpp:1300-1312, 1950`):
    var m5_info: qs.device.DeviceInfo = .{ .backend = .metal, .matrix_accel = .apple_nax };
    m5_info.observation.setArchName("applegpu_g17s");
    const mk = struct {
        fn s(B: u32, H: u32, kvH: u32, qL: u32, kL: u32, D: u32) stock.StockSdpaShape {
            return .{ .B = B, .H = H, .kvH = kvH, .qL = qL, .kL = kL, .D = D, .V_D = D, .dtype = .bfloat16 };
        }
    }.s;
    // SQ=8, gqa=4, SQ*gqa=32, SQ<=SK -> .vector; SQ*gqa=48 > 32 with sinks -> .unfused.
    try std.testing.expectEqual(stock.StockSdpaChoice.vector, stock.stockSdpaChoice(m5_info, mk(1, 8, 2, 8, 64, 128), false, false, false, true, -1, false, false, false));
    try std.testing.expectEqual(stock.StockSdpaChoice.unfused, stock.stockSdpaChoice(m5_info, mk(1, 8, 1, 6, 64, 128), true, false, true, true, -1, false, false, false));
    // Non-causal sinks with SQ=6 > SK=4 -> .unfused.
    try std.testing.expectEqual(stock.StockSdpaChoice.unfused, stock.stockSdpaChoice(m5_info, mk(1, 4, 2, 6, 4, 128), false, false, false, true, -1, false, false, false));
    // Sinks with SQ=12, D=256 -> .unfused.
    try std.testing.expectEqual(stock.StockSdpaChoice.unfused, stock.stockSdpaChoice(m5_info, mk(1, 4, 2, 12, 64, 256), true, false, true, true, -1, false, false, false));
    // Valid vector sinks (SQ=2, gqa=2, SK=64) -> .vector (fused).
    try std.testing.expectEqual(stock.StockSdpaChoice.vector, stock.stockSdpaChoice(m5_info, mk(1, 4, 2, 2, 64, 128), true, false, true, true, -1, false, false, false));
    // Windowed visible_keys < 1024 <= SK -> .vector (not .vector_2pass).
    try std.testing.expectEqual(stock.StockSdpaChoice.vector, stock.stockSdpaChoice(m5_info, mk(2, 4, 2, 2, 4099, 128), true, false, true, false, 513, false, false, false));
    // Windowed visible_keys >= 1024 -> .vector_2pass.
    try std.testing.expectEqual(stock.StockSdpaChoice.vector_2pass, stock.stockSdpaChoice(m5_info, mk(2, 4, 2, 2, 4099, 128), true, false, true, false, 1500, false, false, false));

    // Stock MLX `force_fused=True` refusal reasons (`test_sdpa_force_fused_metal`).
    const r_d1024 = stock.forceFusedRefusalReason(m5_info, mk(1, 8, 8, 16, 512, 1024), false, false, false, false, -1, false, false).?;
    try std.testing.expect(std.mem.indexOf(u8, r_d1024, "supports head dims") != null);
    const r_qgtk = stock.forceFusedRefusalReason(m5_info, mk(1, 8, 8, 32, 16, 64), true, false, true, false, -1, false, false).?;
    try std.testing.expect(std.mem.indexOf(u8, r_qgtk, "query sequence to be no longer than the key sequence") != null);
    const r_vec72 = stock.forceFusedRefusalReason(m5_info, mk(1, 8, 8, 1, 128, 72), false, false, false, false, -1, false, false).?;
    try std.testing.expect(std.mem.indexOf(u8, r_vec72, "supports head dims") != null);
    const r_gqa = stock.forceFusedRefusalReason(m5_info, mk(1, 32, 1, 8, 128, 64), false, false, false, false, -1, false, false).?;
    try std.testing.expect(std.mem.indexOf(u8, r_gqa, "GQA factor to be at most 32") != null);
    const r_d512_kl = stock.forceFusedRefusalReason(m5_info, mk(1, 32, 4, 1, 512, 512), false, false, false, false, -1, false, false).?;
    try std.testing.expect(std.mem.indexOf(u8, r_d512_kl, "requires at least 1024 keys") != null);
    const non_metal_info: qs.device.DeviceInfo = .{ .backend = .cuda };
    const r_non_metal = stock.forceFusedRefusalReason(non_metal_info, mk(1, 8, 8, 8, 128, 64), false, false, false, false, -1, false, false).?;
    try std.testing.expect(std.mem.indexOf(u8, r_non_metal, "require a GPU") != null);
}

test "#409 K11: Ledger refuses a second KvPool (live or after pool1.deinit)" {
    const alloc = std.testing.allocator;
    var prof = qs.quickdevice.DeviceProfile{};
    defer prof.deinit(alloc);
    try prof.setField(alloc, .vendor, .apple, .host);
    try prof.setField(alloc, .os, .macos, .host);
    try prof.setField(alloc, .unified_memory, true, .host);
    try prof.setField(alloc, .page_size, 16384, .host);
    try prof.setField(alloc, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(alloc, .total_memory_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(alloc, .recommended_working_set_bytes, 64 * 1024 * 1024, .host);
    const kv_facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(kv_facts);

    var kv_vt = CountingMock.makeVTable(.metal);
    var kv_ctx = try qs.Context.initForTest(alloc, &kv_vt, kv_facts);
    defer kv_ctx.deinit();

    var ledger = try qs.kv.Ledger.init(alloc, .{
        .max_slots = 4,
        .num_pages = 4,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer ledger.deinit();

    const pool_cfg: qs.kv.KvPoolConfig = .{
        .num_layers = 1,
        .num_kv_heads = 1,
        .head_dim = 8,
    };

    // Failed init (bad shape / unsupported dtype) must leave the ledger cleanly unbound.
    try std.testing.expectError(Error.InvalidShape, qs.kv.KvPool.init(alloc, &kv_ctx, &ledger, .{
        .num_layers = 0,
        .num_kv_heads = 1,
        .head_dim = 8,
    }));
    try std.testing.expectError(Error.UnsupportedDType, qs.kv.KvPool.init(alloc, &kv_ctx, &ledger, .{
        .num_layers = 1,
        .num_kv_heads = 1,
        .head_dim = 8,
        .dtype = .float32,
    }));
    try std.testing.expect(!ledger.pool_bound);

    var pool1 = try qs.kv.KvPool.init(alloc, &kv_ctx, &ledger, pool_cfg);
    {
        // K11a: a second live KvPool on the same Ledger must be refused.
        const res_live = qs.kv.KvPool.init(alloc, &kv_ctx, &ledger, pool_cfg);
        if (res_live) |*p2| {
            var tmp = p2.*;
            tmp.deinit();
            return error.TestExpectedError;
        } else |err| {
            try std.testing.expectEqual(qs.kv.Error.InvalidState, err);
        }
    }
    try pool1.close();
    try pool1.deinitChecked();
    pool1.deinit(); // idempotent after deinitChecked

    // K11b: after pool1.deinit(), a second KvPool on the same Ledger must still be refused
    // (pool1 owned the GPU page bytes for this ledger's lifetime).
    const res_after = qs.kv.KvPool.init(alloc, &kv_ctx, &ledger, pool_cfg);
    if (res_after) |*p2| {
        var tmp = p2.*;
        tmp.deinit();
        return error.TestExpectedError;
    } else |err| {
        try std.testing.expectEqual(qs.kv.Error.InvalidState, err);
    }
    try ledger.close();
}

test "#409 K12: KvPool.close and deinitChecked refuse while live or capture Steps hold pool bindings" {
    const alloc = std.testing.allocator;
    var prof = qs.quickdevice.DeviceProfile{};
    defer prof.deinit(alloc);
    try prof.setField(alloc, .vendor, .apple, .host);
    try prof.setField(alloc, .os, .macos, .host);
    try prof.setField(alloc, .unified_memory, true, .host);
    try prof.setField(alloc, .page_size, 16384, .host);
    try prof.setField(alloc, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(alloc, .total_memory_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(alloc, .recommended_working_set_bytes, 64 * 1024 * 1024, .host);
    const kv_facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(kv_facts);

    var kv_vt = CountingMock.makeVTable(.metal);
    kv_vt.cmdAddCompletedHandler = struct {
        fn f(_: *anyopaque, cb_fn: hal.CmdCompletedFn, cb_ctx: ?*anyopaque) Error!void {
            CountingMock.pending_cb_fn = cb_fn;
            CountingMock.pending_cb_ctx = cb_ctx;
        }
    }.f;
    kv_vt.cmdCommitAsync = struct {
        fn f(_: *anyopaque) Error!void {
            if (CountingMock.pending_cb_fn) |cb_fn| {
                const cb_ctx = CountingMock.pending_cb_ctx;
                CountingMock.pending_cb_fn = null;
                cb_fn(cb_ctx, 0);
            }
        }
    }.f;

    var kv_ctx = try qs.Context.initForTest(alloc, &kv_vt, kv_facts);
    defer kv_ctx.deinit();
    var kv_arena = try kv_ctx.createArena(65536);
    defer kv_arena.deinit();

    var ledger = try qs.kv.Ledger.init(alloc, .{
        .max_slots = 2,
        .num_pages = 4,
        .page_size = 4,
        .bytes_per_page = 1024,
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer ledger.deinit();

    var pool = try qs.kv.KvPool.init(alloc, &kv_ctx, &ledger, .{
        .num_layers = 1,
        .num_kv_heads = 1,
        .head_dim = 8,
    });
    defer pool.deinit();

    // 1. Capture Step binding: close() and deinitChecked() refuse non-destructively until finish().
    var graph = qs.ReplayGraph.init(alloc);
    defer graph.deinit();
    {
        var cap = try qs.llm.Step.beginCapture(&kv_ctx, &kv_arena, &graph);
        defer cap.deinit();
        _ = try cap.bindKvForCapture(&pool, .{
            .batch_size = 1,
            .slot_mapping_len = 1,
            .max_pages = 2,
            .reserved_patch_base = 0,
        });
        try std.testing.expectEqual(@as(u32, 1), pool.activeStepBindings());
        try std.testing.expectError(qs.kv.Error.ActiveLease, pool.close());
        try std.testing.expectError(qs.kv.Error.ActiveLease, pool.deinitChecked());
        try std.testing.expect(!pool.closed);
        try cap.finish();
        try std.testing.expectEqual(@as(u32, 0), pool.activeStepBindings());
    }

    // 2. Live Step lease: close() and deinitChecked() refuse non-destructively; Step continues
    //    safely (no UAF) and releases its binding on wait().
    const seq = try pool.open();
    var k_in_buf = try kv_ctx.allocBuffer(2 * 1 * 8 * 2);
    defer k_in_buf.deinit();
    var v_in_buf = try kv_ctx.allocBuffer(2 * 1 * 8 * 2);
    defer v_in_buf.deinit();
    const k_in = try k_in_buf.asTensor(&.{ 2, 1, 8 }, .bfloat16);
    const v_in = try v_in_buf.asTensor(&.{ 2, 1, 8 }, .bfloat16);
    const toks2 = [_]i32{ 1, 2 };

    CountingMock.resetCounts();
    {
        var st = try qs.llm.Step.begin(&kv_ctx, &kv_arena);
        defer st.deinit();
        const lease = try st.bindKv(&pool, &.{.{ .seq = seq, .append = 2, .tokens = &toks2 }}, .{});
        try std.testing.expectEqual(@as(u32, 1), pool.activeStepBindings());
        try std.testing.expectError(qs.kv.Error.ActiveLease, pool.close());
        try std.testing.expectError(qs.kv.Error.ActiveLease, pool.deinitChecked());
        try std.testing.expect(!pool.closed);

        // Pool buffers remain live and usable after refused deinitChecked().
        try st.pagedAppend(lease, 0, k_in, v_in);
        try st.submit();
        _ = try st.wait();
        try std.testing.expectEqual(@as(u32, 0), pool.activeStepBindings());
    }
    try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);

    // 3. Moved Step (submitAndTakeForScheduler) keeps binding count == 1 across move, drops to 0 on wait().
    {
        var st = try qs.llm.Step.begin(&kv_ctx, &kv_arena);
        defer st.deinit();
        _ = try st.bindKv(&pool, &.{.{ .seq = seq, .append = 2, .tokens = &toks2 }}, .{});
        var moved = try st.submitAndTakeForScheduler(null, 0);
        defer moved.deinit();
        try std.testing.expectEqual(@as(u32, 1), pool.activeStepBindings());
        try std.testing.expectError(qs.kv.Error.ActiveLease, pool.deinitChecked());
        _ = try moved.wait();
        try std.testing.expectEqual(@as(u32, 0), pool.activeStepBindings());
    }

    // 4. Once idle, deinitChecked() succeeds and subsequent defer pool.deinit() is idempotent.
    _ = try pool.end(seq, 0, null);
    try pool.close();
    try pool.deinitChecked();
    try pool.deinitChecked();
    try ledger.close();
}
