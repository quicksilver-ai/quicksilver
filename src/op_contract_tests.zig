// SPDX-License-Identifier: Apache-2.0
//! Headless contract tests for `op_contract` and contracted GPU operations using a
//! counting mock backend that records every compiled and bound pipeline name.

const std = @import("std");
const qs = @import("quicksilver");
const op_contract = @import("op_contract");

const testing = std.testing;
const Error = qs.Error;
const Tensor = qs.Tensor;
const DType = qs.DType;
const hal = qs.backend;

/// Counting mock HAL backend that records kernel compilations, bound pipeline names,
/// and dispatch counts across all backends without touching GPU hardware.
const CountingMock = struct {
    const MAX_KERNELS = 64;
    const MAX_BOUND = 64;
    const KERNEL_TAG_BASE: usize = 0x100000;

    var compile_calls: usize = 0;
    var set_kernel_calls: usize = 0;
    var dispatch_calls: usize = 0;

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

    fn resetAll() void {
        compile_calls = 0;
        set_kernel_calls = 0;
        dispatch_calls = 0;
        kernel_count = 0;
        bound_count = 0;
        last_bound_name = "";
        dispatched_count = 0;
        bound_bufs = @splat(null);
        bound_buf_offsets = @splat(0);
    }

    fn resetCounts() void {
        compile_calls = 0;
        set_kernel_calls = 0;
        dispatch_calls = 0;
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
        return .{ .raw = @ptrFromInt(0x3000), .host_ptr = null, .len = len, .domain = domain };
    }
    fn bufferWrapHostNoCopy(_: *anyopaque, _: *anyopaque, _: usize) Error!*anyopaque {
        return @ptrFromInt(0x3100);
    }
    fn bufferRetain(buf: *anyopaque) ?*anyopaque {
        return buf;
    }
    fn bufferRelease(_: *anyopaque) void {}
    fn copyH2D(_: *anyopaque, _: *anyopaque, _: usize, _: []const u8) Error!void {}
    fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: usize) Error!void {}

    fn kernelCompile(
        _: *anyopaque,
        _: hal.KernelLanguage,
        _: []const u8,
        fn_name_z: [:0]const u8,
        _: qs.types.MathMode,
    ) Error!hal.CompiledKernel {
        compile_calls += 1;
        if (kernel_count >= MAX_KERNELS) return Error.OutOfMemory;
        const idx = kernel_count;
        kernel_names[idx] = fn_name_z;
        kernel_count += 1;
        return .{
            .raw = @ptrFromInt(KERNEL_TAG_BASE + idx),
            .max_threads_per_block = 1024,
            .warp_size = 32,
        };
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
    fn encSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
    fn encSetSharedMem(_: *anyopaque, _: usize, _: u32) void {}
    fn encBarrier(_: *anyopaque) void {}
    fn encLaunchBlocks(_: *anyopaque, _: [3]u32, _: [3]u32) void {
        if (dispatched_count < MAX_BOUND) {
            dispatched_names[dispatched_count] = last_bound_name;
            dispatched_count += 1;
        }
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
    fn cmdWait(_: *anyopaque) Error!hal.Timing {
        return .{};
    }
    fn cmdAddCompletedHandler(_: *anyopaque, _: hal.CmdCompletedFn, _: ?*anyopaque) Error!void {
        return Error.UnsupportedOperation;
    }
    fn cmdCommitAndWait(_: *anyopaque) Error!hal.Timing {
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
            .streamCreate = streamCreate,
            .streamRelease = streamRelease,
            .residencyAdd = null,
            .residencyRemove = null,
            .residencyCommit = null,
            .bufferAlloc = bufferAlloc,
            .bufferWrapHostNoCopy = bufferWrapHostNoCopy,
            .bufferRetain = bufferRetain,
            .bufferPurge = null,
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
    var cache = qs.PipelineCache.init(testing.allocator);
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
        try testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, w_strided, x_out, normed, 1e-5));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Deliberate alias narrowing: x_out == residual, normed == x, normed == x_out, normed == residual,
    // x_out/normed overlapping weight, and partial overlap with x all refused with 0 dispatches.
    {
        CountingMock.resetCounts();
        try testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, residual, normed, 1e-5));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        try testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out, x, 1e-5));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        try testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out, x_out, 1e-5));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        try testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out, residual, 1e-5));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        const x_out_on_w = makeBufTensor(0x30000, 0, &.{ 2, 8 }, .bfloat16);
        try testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out_on_w, normed, 1e-5));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        const normed_on_w = makeBufTensor(0x30000, 0, &.{ 2, 8 }, .bfloat16);
        try testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out, normed_on_w, 1e-5));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        const x_out_partial = makeBufTensor(0x10000, 2, &.{ 2, 8 }, .bfloat16);
        try testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out_partial, normed, 1e-5));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Valid in-place x_out == x, read-only alias residual == x, optional weight == null (binds x at slot 2),
    // and disjoint slices of one backing buffer succeed.
    {
        CountingMock.resetCounts();
        try qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x, normed, 1e-5);
        try testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    }
    {
        // E01 residual == x: both are buffer_ro, so aliasing is accepted (kills buffer_ro -> buffer_rw mutant).
        CountingMock.resetCounts();
        try qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, x, weight, x_out, normed, 1e-5);
        try testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    }
    {
        // E01 optional weight = null: accepted under real contract and binds x at slot 2.
        CountingMock.resetCounts();
        const x_off = makeBufTensor(0x10000, 128, &.{ 2, 8 }, .bfloat16);
        try qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x_off, residual, null, x_out, normed, 1e-5);
        try testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try testing.expectEqual(x_off.mtl_buf, CountingMock.bound_bufs[2]);
        try testing.expectEqual(@as(usize, 128), CountingMock.bound_buf_offsets[2]);
    }
    {
        CountingMock.resetCounts();
        const a0 = makeBufTensor(0x90000, 0, &.{ 2, 8 }, .bfloat16); // [0, 32)
        const a1 = makeBufTensor(0x90000, 32, &.{ 2, 8 }, .bfloat16); // [32, 64)
        const a2 = makeBufTensor(0x90000, 64, &.{8}, .bfloat16); // [64, 80)
        const a3 = makeBufTensor(0x90000, 80, &.{ 2, 8 }, .bfloat16); // [80, 112)
        const a4 = makeBufTensor(0x90000, 112, &.{ 2, 8 }, .bfloat16); // [112, 144)
        try qs.ext.llm.rmsNormResidual(dev, &cache, &enc, a0, a1, a2, a3, a4, 1e-5);
        try testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    }
}

test "op_contract E01 (A8 & single-clause table): every violated clause fails with typed error and zero dispatches" {
    CountingMock.resetAll();
    const vt = CountingMock.makeVTable(.metal);
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };
    var cache = qs.PipelineCache.init(testing.allocator);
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
        try testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, w_short, x_out, normed, 1e-5));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        const w_larger = makeBufTensor(0x30000, 0, &.{12}, .bfloat16);
        try qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, w_larger, x_out, normed, 1e-5);
        try testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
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
        try testing.expectError(Error.InvalidDType, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, c[0], c[1], c[2], c[3], c[4], 1e-5));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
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
        try testing.expectError(Error.InvalidShape, runS4(&enc, pso_s4, t_off_ovf));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // 2. negative-stride span underflow below byte 0
        CountingMock.resetCounts();
        const t_neg_under = makeStridedTensor(0x10000, 4, &.{4}, &.{-1}, .bfloat16);
        try testing.expectError(Error.InvalidShape, runS4(&enc, pso_s4, t_neg_under));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // 3. element count > index_limit (2^32) with dims fn that never calls checkedElemCount
        CountingMock.resetCounts();
        const t_over_lim = makeBufTensor(0x10000, 0, &.{ 65536, 65536 }, .bfloat16);
        try testing.expectError(Error.InvalidShape, runS4(&enc, pso_s4, t_over_lim));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // Control: valid tensor passes validate and dispatches once.
        CountingMock.resetCounts();
        try runS4(&enc, pso_s4, x);
        try testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    }

    // Step 4 only (element count > index_limit, valid bf16/rank/layout) -> InvalidShape, 0 dispatches.
    {
        CountingMock.resetCounts();
        const big_x = makeBufTensor(0x10000, 0, &.{ 65536, 65536 }, .bfloat16);
        const big_res = makeBufTensor(0x20000, 0, &.{ 65536, 65536 }, .bfloat16);
        const big_w = makeBufTensor(0x30000, 0, &.{65536}, .bfloat16);
        const big_xo = makeBufTensor(0x40000, 0, &.{ 65536, 65536 }, .bfloat16);
        const big_n = makeBufTensor(0x50000, 0, &.{ 65536, 65536 }, .bfloat16);
        try testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, big_x, big_res, big_w, big_xo, big_n, 1e-5));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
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
        try testing.expectError(Error.InvalidShape, op_contract.validate(&qs.ext.llm.rms_norm_residual_contract, .metal, &missing_normed, {}));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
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
        try testing.expectError(Error.InvalidDType, op_contract.validate(&pair_contract, .metal, &bad_pair, {}));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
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
        try testing.expectError(Error.InvalidShape, qs.ext.llm.rmsNormResidual(dev, &cache, &enc, c[0], c[1], c[2], c[3], c[4], 1e-5));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // M == 0 (empty batch, H > 0) returns OK with 0 dispatches.
    {
        CountingMock.resetCounts();
        const z0 = makeBufTensor(0x10000, 0, &.{ 0, 8 }, .bfloat16);
        const z1 = makeBufTensor(0x20000, 0, &.{ 0, 8 }, .bfloat16);
        const z3 = makeBufTensor(0x40000, 0, &.{ 0, 8 }, .bfloat16);
        const z4 = makeBufTensor(0x50000, 0, &.{ 0, 8 }, .bfloat16);
        try qs.ext.llm.rmsNormResidual(dev, &cache, &enc, z0, z1, weight, z3, z4, 1e-5);
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Unsupported backends return UnsupportedOperation with 0 compiles and 0 dispatches.
    for ([_]hal.BackendKind{ .cuda, .hip, .rdna4_hsa }) |bk| {
        CountingMock.resetCounts();
        const bvt = CountingMock.makeVTable(bk);
        const bdev: qs.Device = .{ .vt = &bvt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
        try testing.expectError(Error.UnsupportedOperation, qs.ext.llm.rmsNormResidual(bdev, &cache, &enc, x, residual, weight, x_out, normed, 1e-5));
        try testing.expectEqual(@as(usize, 0), CountingMock.compile_calls);
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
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
        var cache = qs.PipelineCache.init(testing.allocator);
        defer cache.deinit();

        var cb = try qs.CommandBuffer.begin(stream, true);
        defer cb.release();
        var enc = try cb.beginCompute();
        defer enc.end();

        CountingMock.resetCounts();
        try qs.ext.llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out, normed, 1e-5);
        try testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);

        const bound = CountingMock.boundPipelines();
        try testing.expectEqual(@as(usize, 1), bound.len);
        const allowed = qs.ext.llm.rms_norm_residual_contract.kernels.get(route);
        var matched = false;
        for (allowed) |kname| {
            if (std.mem.eql(u8, bound[0], kname)) {
                matched = true;
                break;
            }
        }
        try testing.expect(matched);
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
        .math_mode = .precise,
    };

    const x = makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16);
    const facts: op_contract.Facts(Arg) = .init(.{ .x = x.facts() });

    const va_fast = try op_contract.validate(&contract_a, .fast, &facts, {});
    const va_fallback = try op_contract.validate(&contract_a, .fallback, &facts, {});
    const vb = try op_contract.validate(&contract_b, .metal, &facts, {});

    // 0. Launch with no bind since `beginCompute` must fail closed with 0 vtable calls.
    CountingMock.resetCounts();
    try testing.expectError(Error.UnvalidatedDispatch, enc.launchThreadgroups(va_fast.ticket(), .{ 1, 1, 1 }, .{ 16, 1, 1 }));
    try testing.expectError(Error.UnvalidatedDispatch, enc.launchThreads(va_fast.ticket(), .{ 16, 1, 1 }, .{ 16, 1, 1 }));
    try testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
    try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    // 1. Validated route refuses an unlisted kernel, another route's kernel, another op's kernel,
    //    and a default-initialized kernel_id=0 pipeline — with 0 encSetKernel and 0 dispatch calls.
    for ([_]qs.Pipeline{ pso_unlisted, pso_a_fallback, pso_b, pso_zero_id }) |bad_pso| {
        CountingMock.resetCounts();
        try testing.expectError(Error.UnvalidatedDispatch, enc.bindPipeline(va_fast.ticket(), bad_pso));
        try testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // 1b. Unticketed `setPipeline` followed by a ticketed launch with another route's validated
    //     ticket fails closed with 0 dispatch calls.
    CountingMock.resetCounts();
    enc.setPipeline(pso_b);
    try testing.expectEqual(@as(usize, 1), CountingMock.set_kernel_calls);
    try testing.expectError(Error.UnvalidatedDispatch, enc.launchThreadgroups(va_fast.ticket(), .{ 1, 1, 1 }, .{ 16, 1, 1 }));
    try testing.expectError(Error.UnvalidatedDispatch, enc.launchThreads(va_fast.ticket(), .{ 16, 1, 1 }, .{ 16, 1, 1 }));
    try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    // 1c. Previous ticketed bind followed by a different op's launch without re-binding fails closed
    //     with 0 dispatch calls.
    CountingMock.resetCounts();
    try enc.bindPipeline(va_fast.ticket(), pso_a_fast_0);
    try testing.expectEqual(@as(usize, 1), CountingMock.set_kernel_calls);
    try testing.expectError(Error.UnvalidatedDispatch, enc.launchThreadgroups(vb.ticket(), .{ 1, 1, 1 }, .{ 16, 1, 1 }));
    try testing.expectError(Error.UnvalidatedDispatch, enc.launchThreads(vb.ticket(), .{ 16, 1, 1 }, .{ 16, 1, 1 }));
    try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    // 2. Ticket from Op B cannot bind Op A's kernel.
    CountingMock.resetCounts();
    try testing.expectError(Error.UnvalidatedDispatch, enc.bindPipeline(vb.ticket(), pso_a_fast_0));
    try testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
    try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    // 3. Ticket from `.fallback` refuses `.fast` kernels and accepts `.fallback`.
    CountingMock.resetCounts();
    try testing.expectError(Error.UnvalidatedDispatch, enc.bindPipeline(va_fallback.ticket(), pso_a_fast_0));
    try testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
    try enc.bindPipeline(va_fallback.ticket(), pso_a_fallback);
    try enc.launchThreadgroups(va_fallback.ticket(), .{ 1, 1, 1 }, .{ 32, 1, 1 });
    try testing.expectEqual(@as(usize, 1), CountingMock.set_kernel_calls);
    try testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);

    // 4. Multi-kernel route accepts every listed variant and launches via ticketed methods.
    CountingMock.resetCounts();
    try enc.bindPipeline(va_fast.ticket(), pso_a_fast_0);
    try enc.launchThreads(va_fast.ticket(), .{ 16, 1, 1 }, .{ 16, 1, 1 });
    try enc.bindPipeline(va_fast.ticket(), pso_a_fast_1);
    try enc.launchThreadgroups(va_fast.ticket(), .{ 1, 1, 1 }, .{ 16, 1, 1 });
    try testing.expectEqual(@as(usize, 2), CountingMock.set_kernel_calls);
    try testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);

    // 5. Test mint succeeds in test builds for any pipeline (including synthetic kernel_id=0).
    CountingMock.resetCounts();
    const tt = op_contract.mintTestTicket();
    try enc.bindPipeline(tt, pso_unlisted);
    try enc.launchThreads(tt, .{ 8, 1, 1 }, .{ 8, 1, 1 });
    try enc.bindPipeline(tt, pso_zero_id);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 8, 1, 1 });
    try testing.expectEqual(@as(usize, 2), CountingMock.set_kernel_calls);
    try testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
}

test "op_contract: Tensor.facts() and llm.preflightOne index_limit integration" {
    const t_buf = makeBufTensor(0x12340, 64, &.{ 2, 4 }, .bfloat16);
    const f_buf = t_buf.facts();
    try testing.expectEqual(DType.bfloat16, f_buf.dtype);
    try testing.expectEqual(@as(u8, 2), f_buf.ndim);
    try testing.expectEqual(@as(usize, 0x12340), f_buf.buffer_id);
    try testing.expectEqual(@as(usize, 64), f_buf.byte_offset);
    try testing.expectEqual(@as(i32, 2), f_buf.shape[0]);
    try testing.expectEqual(@as(i32, 4), f_buf.shape[1]);
    try testing.expectEqual(@as(i64, 4), f_buf.strides[0]);
    try testing.expectEqual(@as(i64, 1), f_buf.strides[1]);

    var inline_data = [_]u16{ 0, 1, 2, 3 };
    const t_inline = try Tensor.initInline(&inline_data, &.{4}, .bfloat16);
    const f_inline = t_inline.facts();
    try testing.expectEqual(@intFromPtr(&inline_data), f_inline.buffer_id);
    try testing.expectEqual(@as(usize, 0), f_inline.byte_offset);

    const t_none = try Tensor.initContiguous(null, 0, null, &.{4}, .float32);
    try testing.expectEqual(@as(usize, 0), t_none.facts().buffer_id);

    // preflightOne uses op_contract.index_limit (2^32 - 1 accepted; 2^32 refused).
    const ok_req: qs.llm.Requirement = .{
        .layer = 0,
        .op = .rms_norm,
        .dtype = .bfloat16,
        .max_shape = try qs.llm.Shape.from(&.{ 65535, 65535 }),
    };
    try testing.expectEqual(@as(?qs.llm.PreflightError, null), qs.llm.preflight(.metal, .fast_lossless, &.{ok_req}));

    const over_req: qs.llm.Requirement = .{
        .layer = 0,
        .op = .rms_norm,
        .dtype = .bfloat16,
        .max_shape = try qs.llm.Shape.from(&.{ 65536, 65536 }),
    };
    const err = qs.llm.preflight(.metal, .fast_lossless, &.{over_req}) orelse return error.TestUnexpectedResult;
    try testing.expectEqual(qs.llm.PreflightReason.shape_exceeds_limit, err.reason);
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
        try testing.expectEqual(c.expect_rc, from_layout);
        try testing.expectEqual(from_layout, c.t.isRowContiguous());
    }
}

test "op_contract T1R: ext/llm ops refuse invalid args, forbidden overlaps, and bad backends with zero dispatches" {
    CountingMock.resetAll();
    const vt = CountingMock.makeVTable(.metal);
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };
    var cache = qs.PipelineCache.init(testing.allocator);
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
        try testing.expectError(Error.InvalidShape, qs.ext.llm.fusedSwiglu(dev, &cache, &enc, gu, out_alias));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try testing.expectError(Error.InvalidShape, qs.ext.llm.fusedGeglu(dev, &cache, &enc, gu_odd, out));
        try testing.expectError(Error.InvalidDType, qs.ext.llm.fusedSwiglu(dev, &cache, &enc, gu_f32, out));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.fusedSwiglu(dev, &cache, &enc, gu_strided, out));
        try testing.expectError(Error.UnsupportedOperation, qs.ext.llm.fusedSwiglu(hip_dev, &cache, &enc, gu, out));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // CUDA route checks: unaligned byte_offset, overlapping output, inline tensor, and valid dispatch.
        const out_unaligned = makeBufTensor(0x20000, 1, &.{ 2, 4 }, .bfloat16);
        CountingMock.resetCounts();
        try testing.expectError(Error.InvalidShape, qs.ext.llm.fusedSwiglu(cuda_dev, &cache, &enc, gu, out_unaligned));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.fusedGeglu(cuda_dev, &cache, &enc, gu, out_alias));
        var inline_buf: [16]u16 = @splat(0);
        const gu_inline = try Tensor.initInline(&inline_buf, &.{ 2, 8 }, .bfloat16);
        try testing.expectError(Error.UnsupportedOperation, qs.ext.llm.fusedSwiglu(cuda_dev, &cache, &enc, gu_inline, out));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.ext.llm.fusedSwiglu(dev, &cache, &enc, gu, out);
        try qs.ext.llm.fusedGeglu(cuda_dev, &cache, &enc, gu, out);
        try testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        try testing.expectEqualStrings("qs_llm_fused_gate_up_bf16", CountingMock.boundPipelines()[0]);
        try testing.expectEqualStrings("qs_llm_fused_gate_up_bf16", CountingMock.boundPipelines()[1]);
    }

    // 2. ropePagedKvAppend
    {
        const cfg: qs.ext.llm.RopeConfig = .{ .hq = 2, .hkv = 1, .head_dim = 8, .rope_dims = 8 };
        const qkv = makeBufTensor(0x10000, 0, &.{ 2, 32 }, .bfloat16);
        const qnw = makeBufTensor(0x11000, 0, &.{8}, .bfloat16);
        const knw = makeBufTensor(0x12000, 0, &.{8}, .bfloat16);
        const pos = makeBufTensor(0x13000, 0, &.{2}, .int32);
        const slots = makeBufTensor(0x14000, 0, &.{2}, .int32);
        const q_out = makeBufTensor(0x15000, 0, &.{ 2, 2, 8 }, .bfloat16);
        const kc = makeBufTensor(0x16000, 0, &.{ 4, 1, 8 }, .bfloat16);
        const vc = makeBufTensor(0x17000, 0, &.{ 4, 1, 8 }, .bfloat16);

        // Fails on main: strided positions/norm weights, non-finite config, and k_cache==v_cache overlap were not checked.
        const pos_strided = makeStridedTensor(0x13000, 0, &.{2}, &.{2}, .int32);
        const qnw_strided = makeStridedTensor(0x11000, 0, &.{8}, &.{2}, .bfloat16);
        CountingMock.resetCounts();
        try testing.expectError(Error.InvalidShape, qs.ext.llm.ropePagedKvAppend(dev, &cache, &enc, qkv, qnw, knw, pos_strided, slots, q_out, kc, vc, cfg));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.ropePagedKvAppend(dev, &cache, &enc, qkv, qnw_strided, knw, pos, slots, q_out, kc, vc, cfg));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.ropePagedKvAppend(dev, &cache, &enc, qkv, qnw, knw, pos, slots, q_out, kc, kc, cfg));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.ropePagedKvAppend(dev, &cache, &enc, qkv, qnw, knw, pos, slots, q_out, kc, vc, .{ .hq = 2, .hkv = 1, .head_dim = 8, .rope_dims = 8, .rope_theta = std.math.nan(f64) }));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.ropePagedKvAppend(dev, &cache, &enc, qkv, qnw, knw, pos, slots, q_out, kc, vc, .{ .hq = 2, .hkv = 1, .head_dim = 8, .rope_dims = 8, .rope_theta = std.math.inf(f64) }));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.ropePagedKvAppend(dev, &cache, &enc, qkv, qnw, knw, pos, slots, q_out, kc, vc, .{ .hq = 2, .hkv = 1, .head_dim = 8, .rope_dims = 8, .pos_scale = std.math.nan(f32) }));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.ropePagedKvAppend(dev, &cache, &enc, qkv, qnw, knw, pos, slots, q_out, kc, vc, .{ .hq = 2, .hkv = 1, .head_dim = 8, .rope_dims = 8, .eps = std.math.inf(f32) }));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.ropePagedKvAppend(dev, &cache, &enc, qkv, qnw, knw, pos, slots, q_out, kc, vc, .{ .hq = std.math.maxInt(u32), .hkv = 1, .head_dim = 8, .rope_dims = 8 }));
        try testing.expectError(Error.InvalidDType, qs.ext.llm.ropePagedKvAppend(dev, &cache, &enc, qkv, null, null, makeBufTensor(0x13000, 0, &.{2}, .float32), slots, q_out, kc, vc, cfg));
        try testing.expectError(Error.UnsupportedOperation, qs.ext.llm.ropePagedKvAppend(cuda_dev, &cache, &enc, qkv, qnw, knw, pos, slots, q_out, kc, vc, cfg));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.ext.llm.ropePagedKvAppend(dev, &cache, &enc, qkv, qnw, knw, pos, slots, q_out, kc, vc, cfg);
        try testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try testing.expectEqualStrings("qs_llm_rope_paged_kv_bf16", CountingMock.boundPipelines()[0]);
    }

    // 3. pagedGqaAttention
    {
        const cfg: qs.ext.llm.PagedAttnConfig = .{ .page_size = 4, .scale = 0.25 };
        const q = makeBufTensor(0x20000, 0, &.{ 1, 2, 2, 8 }, .bfloat16);
        const kc = makeBufTensor(0x21000, 0, &.{ 2, 4, 1, 8 }, .bfloat16);
        const vc = makeBufTensor(0x22000, 0, &.{ 2, 4, 1, 8 }, .bfloat16);
        const bt = makeBufTensor(0x23000, 0, &.{ 1, 2 }, .int32);
        const sl = makeBufTensor(0x24000, 0, &.{1}, .int32);
        const out = makeBufTensor(0x25000, 0, &.{ 1, 2, 2, 8 }, .bfloat16);

        // Fails on main: out == q overlap, strided block_tables/seq_lens, non-finite config, and >maxInt(i32) page_size.
        const bt_strided = makeStridedTensor(0x23000, 0, &.{ 1, 2 }, &.{ 4, 2 }, .int32);
        const sl_strided = makeStridedTensor(0x24000, 0, &.{2}, &.{2}, .int32);
        CountingMock.resetCounts();
        try testing.expectError(Error.InvalidShape, qs.ext.llm.pagedGqaAttention(dev, &cache, &enc, q, kc, vc, bt, sl, q, cfg));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.pagedGqaAttention(dev, &cache, &enc, q, kc, vc, bt_strided, sl, out, cfg));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.pagedGqaAttention(dev, &cache, &enc, q, kc, vc, bt, sl_strided, out, cfg));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.pagedGqaAttention(dev, &cache, &enc, q, kc, vc, bt, sl, out, .{ .page_size = std.math.maxInt(u32), .scale = 0.25 }));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.pagedGqaAttention(dev, &cache, &enc, q, kc, vc, bt, sl, out, .{ .page_size = 4, .scale = std.math.nan(f32) }));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.pagedGqaAttention(dev, &cache, &enc, q, kc, vc, bt, sl, out, .{ .page_size = 4, .scale = 0.25, .softcap = std.math.inf(f32) }));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.pagedGqaAttention(dev, &cache, &enc, q, kc, vc, bt, sl, out, .{ .page_size = 4, .scale = 0.25, .softcap = -1.0 }));
        try testing.expectError(Error.InvalidDType, qs.ext.llm.pagedGqaAttention(dev, &cache, &enc, q, kc, vc, bt, makeBufTensor(0x24000, 0, &.{1}, .float32), out, cfg));
        try testing.expectError(Error.UnsupportedOperation, qs.ext.llm.pagedGqaAttention(cuda_dev, &cache, &enc, q, kc, vc, bt, sl, out, cfg));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.ext.llm.pagedGqaAttention(dev, &cache, &enc, q, kc, vc, bt, sl, out, cfg);
        try testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try testing.expectEqualStrings("qs_llm_paged_gqa_attn_bf16", CountingMock.boundPipelines()[0]);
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
        try testing.expectError(Error.InvalidShape, qs.ext.llm.moeRouteTopK(dev, &cache, &enc, logits, bias, ids, w_alias, cfg));
        try testing.expectError(Error.InvalidDType, qs.ext.llm.moeRouteTopK(dev, &cache, &enc, logits, bias, ids, w_bf16, .{ .top_k = 2, .use_sigmoid = true }));
        try testing.expectError(Error.UnsupportedOperation, qs.ext.llm.moeRouteTopK(cuda_dev, &cache, &enc, logits, bias, ids, w_f32, cfg));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.ext.llm.moeRouteTopK(dev, &cache, &enc, logits, bias, ids, w_f32, cfg);
        try qs.ext.llm.moeRouteTopK(dev, &cache, &enc, logits, null, ids, w_bf16, cfg);
        try testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        try testing.expectEqualStrings("qs_llm_moe_route_topk_bf16", CountingMock.boundPipelines()[0]);
        try testing.expectEqualStrings("qs_llm_moe_route_topk_bf16_out_bf16", CountingMock.boundPipelines()[1]);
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
        try testing.expectError(Error.InvalidShape, qs.ext.llm.greedyArgmax(dev, &cache, &enc, logits_bf, ids, vals_alias));
        try testing.expectError(Error.InvalidDType, qs.ext.llm.greedyArgmax(dev, &cache, &enc, makeBufTensor(0x40000, 0, &.{ 2, 16 }, .float16), ids, vals));
        try testing.expectError(Error.UnsupportedOperation, qs.ext.llm.greedyArgmax(cuda_dev, &cache, &enc, logits_bf, ids, vals));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.ext.llm.greedyArgmax(dev, &cache, &enc, logits_bf, ids, vals);
        try qs.ext.llm.greedyArgmax(dev, &cache, &enc, logits_f32, ids, vals);
        try testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        try testing.expectEqualStrings("qs_llm_greedy_argmax_bf16", CountingMock.boundPipelines()[0]);
        try testing.expectEqualStrings("qs_llm_greedy_argmax_f32", CountingMock.boundPipelines()[1]);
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
        try testing.expectError(Error.InvalidShape, qs.ext.llm.gdnStep(dev, &cache, &enc, q, k, v, decay_strided, beta, state, out));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.gdnStep(dev, &cache, &enc, q, k, v, decay, beta, state, v));
        try testing.expectError(Error.InvalidDType, qs.ext.llm.gdnStep(dev, &cache, &enc, q, k, v, decay, makeBufTensor(0x54000, 0, &.{ 1, 2 }, .bfloat16), state, out));
        try testing.expectError(Error.UnsupportedOperation, qs.ext.llm.gdnStep(cuda_dev, &cache, &enc, q, k, v, decay, beta, state, out));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.ext.llm.gdnStep(dev, &cache, &enc, q, k, v, decay, beta, state, out);
        try testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try testing.expectEqualStrings("qs_llm_gdn_step_bf16", CountingMock.boundPipelines()[0]);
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
        try testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchGrouped(dev, &cache, &enc, x, .{ .format = .bf16_nt, .weight = w_bf }, ids, out_alias));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchGrouped(dev, &cache, &enc, x_bad_m, .{ .format = .bf16_nt, .weight = w_bf }, ids, out));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchGrouped(dev, &cache, &enc, x3_bad_m, .{ .format = .bf16_nt, .weight = w_bf }, ids, out));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchGrouped(dev, &cache, &enc, x3_bad_r, .{ .format = .bf16_nt, .weight = w_bf }, ids, out));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchGrouped(dev, &cache, &enc, x, .{ .format = .bf16_nt, .weight = w_bf }, ids, out_bad_m));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchGrouped(dev, &cache, &enc, x, .{ .format = .bf16_nt, .weight = w_zero_e }, ids, out));
        try testing.expectError(Error.InvalidDType, qs.ext.llm.dispatchGrouped(dev, &cache, &enc, makeBufTensor(0x60000, 0, &.{ 2, 64 }, .float32), .{ .format = .bf16_nt, .weight = w_bf }, ids, out));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchGrouped(dev, &cache, &enc, x, .{ .format = .q4_g64_affine, .weight = w_q4, .scales = null, .biases = biases }, ids, out));
        try testing.expectError(Error.UnsupportedOperation, qs.ext.llm.dispatchGrouped(cuda_dev, &cache, &enc, x, .{ .format = .bf16_nt, .weight = w_bf }, ids, out));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.ext.llm.dispatchGrouped(dev, &cache, &enc, x, .{ .format = .bf16_nt, .weight = w_bf }, ids, out);
        try qs.ext.llm.dispatchGrouped(dev, &cache, &enc, x, .{ .format = .q4_g64_affine, .weight = w_q4, .scales = scales, .biases = biases }, ids, out);
        try testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        try testing.expectEqualStrings("qs_gather_mm_bf16", CountingMock.boundPipelines()[0]);
        try testing.expectEqualStrings("qs_gather_qmm_affine_bf16", CountingMock.boundPipelines()[1]);
    }

    // 8. dispatchCombine
    {
        const x = makeBufTensor(0x70000, 0, &.{ 2, 2, 16 }, .bfloat16);
        const w = makeBufTensor(0x71000, 0, &.{ 2, 2 }, .float32);
        const out = makeBufTensor(0x72000, 0, &.{ 2, 16 }, .bfloat16);
        const out_alias = makeBufTensor(0x70000, 0, &.{ 2, 16 }, .bfloat16);

        // Fails on main: dispatchCombine had no validation on dtype, shape, or alias.
        CountingMock.resetCounts();
        try testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchCombine(dev, &cache, &enc, x, w, out_alias));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchCombine(dev, &cache, &enc, x, makeBufTensor(0x71000, 0, &.{ 1, 2 }, .float32), out));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchCombine(dev, &cache, &enc, x, makeBufTensor(0x71000, 0, &.{ 2, 3 }, .float32), out));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchCombine(dev, &cache, &enc, x, w, makeBufTensor(0x72000, 0, &.{ 1, 16 }, .bfloat16)));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.dispatchCombine(dev, &cache, &enc, x, w, makeBufTensor(0x72000, 0, &.{ 2, 8 }, .bfloat16)));
        try testing.expectError(Error.InvalidDType, qs.ext.llm.dispatchCombine(dev, &cache, &enc, x, makeBufTensor(0x71000, 0, &.{ 2, 2 }, .bfloat16), out));
        try testing.expectError(Error.UnsupportedOperation, qs.ext.llm.dispatchCombine(cuda_dev, &cache, &enc, x, w, out));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.ext.llm.dispatchCombine(dev, &cache, &enc, x, w, out);
        try testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try testing.expectEqualStrings("qs_llm_combine_bf16", CountingMock.boundPipelines()[0]);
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
        try testing.expectError(Error.InvalidShape, qs.ext.llm.ropePositions(dev, &cache, &enc, x_bf, pos, out_partial, cfg));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.ropePositions(dev, &cache, &enc, x_bf, pos, out_on_pos, cfg));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.ropePositions(dev, &cache, &enc, x_bf, pos, out_bf, .{ .dims = 8, .base = std.math.nan(f32) }));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.ropePositions(dev, &cache, &enc, x_bf, pos, out_bf, .{ .dims = 8, .scale = std.math.inf(f32) }));
        try testing.expectError(Error.InvalidDType, qs.ext.llm.ropePositions(dev, &cache, &enc, x_bf, pos, out_f32, cfg));
        try testing.expectError(Error.UnsupportedOperation, qs.ext.llm.ropePositions(cuda_dev, &cache, &enc, x_bf, pos, out_bf, cfg));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.ext.llm.ropePositions(dev, &cache, &enc, x_bf, pos, x_bf, cfg);
        try qs.ext.llm.ropePositions(dev, &cache, &enc, x_bf, pos, out_bf, cfg);
        try qs.ext.llm.ropePositions(dev, &cache, &enc, x_f32, pos, out_f32, cfg);
        try testing.expectEqual(@as(usize, 3), CountingMock.dispatch_calls);
        try testing.expectEqual(@as(usize, 3), CountingMock.dispatchedPipelines().len);
        try testing.expectEqualStrings("qs_llm_rope_positions_bf16", CountingMock.dispatchedPipelines()[0]);
        try testing.expectEqualStrings("qs_llm_rope_positions_bf16", CountingMock.dispatchedPipelines()[1]);
        try testing.expectEqualStrings("qs_llm_rope_positions_f32", CountingMock.dispatchedPipelines()[2]);
        // Under QS_EAGER_V2=1, the consecutive identical BF16 PSO bind is deduplicated.
        const rope_binds = CountingMock.boundPipelines();
        if (qs.device.isEagerV2Enabled()) {
            try testing.expectEqual(@as(usize, 2), rope_binds.len);
            try testing.expectEqualStrings("qs_llm_rope_positions_bf16", rope_binds[0]);
            try testing.expectEqualStrings("qs_llm_rope_positions_f32", rope_binds[1]);
        } else {
            try testing.expectEqual(@as(usize, 3), rope_binds.len);
            try testing.expectEqualStrings("qs_llm_rope_positions_bf16", rope_binds[0]);
            try testing.expectEqualStrings("qs_llm_rope_positions_bf16", rope_binds[1]);
            try testing.expectEqualStrings("qs_llm_rope_positions_f32", rope_binds[2]);
        }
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
        try testing.expectError(Error.InvalidShape, qs.ext.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, q, cfg));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, out, .{ .scale = 0.25, .is_causal = false, .window_size = 2 }));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, out, .{ .scale = std.math.nan(f32) }));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, out, .{ .scale = 0.25, .softcap = std.math.inf(f32) }));
        try testing.expectError(Error.InvalidShape, qs.ext.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, out, .{ .scale = 0.25, .softcap = -1.0 }));
        try testing.expectError(Error.InvalidDType, qs.ext.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, makeBufTensor(0x93000, 0, &.{ 1, 2, 2, 8 }, .float32), cfg));
        try testing.expectError(Error.UnsupportedOperation, qs.ext.llm.denseGqaAttention(cuda_dev, &cache, &enc, q, k, v, out, cfg));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        const q_sq1 = makeBufTensor(0x90000, 0, &.{ 1, 2, 1, 8 }, .bfloat16);
        const out_sq1 = makeBufTensor(0x93000, 0, &.{ 1, 2, 1, 8 }, .bfloat16);
        CountingMock.resetCounts();
        try qs.ext.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, out, cfg);
        try qs.ext.llm.denseGqaAttention(dev, &cache, &enc, q_sq1, k, v, out_sq1, .{ .scale = 0.25, .is_causal = false, .window_size = 2 });
        try testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        try testing.expectEqual(@as(usize, 2), CountingMock.dispatchedPipelines().len);
        try testing.expectEqualStrings("qs_llm_dense_gqa_attn_bf16", CountingMock.dispatchedPipelines()[0]);
        try testing.expectEqualStrings("qs_llm_dense_gqa_attn_bf16", CountingMock.dispatchedPipelines()[1]);
        const dense_binds = CountingMock.boundPipelines();
        if (qs.device.isEagerV2Enabled()) {
            try testing.expectEqual(@as(usize, 1), dense_binds.len);
            try testing.expectEqualStrings("qs_llm_dense_gqa_attn_bf16", dense_binds[0]);
        } else {
            try testing.expectEqual(@as(usize, 2), dense_binds.len);
            try testing.expectEqualStrings("qs_llm_dense_gqa_attn_bf16", dense_binds[0]);
            try testing.expectEqualStrings("qs_llm_dense_gqa_attn_bf16", dense_binds[1]);
        }
    }
}

test "op_contract T1R: custom_kernel enforces family kernel_id and refuses non-family pipelines with zero dispatches" {
    CountingMock.resetAll();
    const vt = CountingMock.makeVTable(.metal);
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };
    var cache = qs.PipelineCache.init(testing.allocator);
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
    try testing.expectEqual(op_contract.kernelId(op_contract.CUSTOM_KERNEL_FAMILY_NAME), pso_ck.kernel_id);
    const pso_builtin = try dev.compileKernel(.msl, "", "qs_llm_rmsnorm_residual_bf16", .precise);
    try testing.expect(pso_builtin.kernel_id != pso_ck.kernel_id);
    const pso_other = try dev.compileKernel(.msl, "", "arbitrary_user_kernel", .precise);
    const pso_zero: qs.Pipeline = .{
        .vt = &vt,
        .raw = @ptrFromInt(0x109999),
        .max_tg_threads = 1024,
        .simd_width = 32,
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
        try testing.expectError(Error.UnvalidatedDispatch, enc.bindPipeline(v_rms.ticket(), pso_ck));
        try testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Fails on main: non-custom-kernel pipelines (built-in, arbitrary, synthetic kernel_id=0)
    // must be refused by custom_kernel.dispatchPsoRw / dispatchPso with 0 vtable calls,
    // even when init_value != null.
    for ([_]qs.Pipeline{ pso_builtin, pso_other, pso_zero }) |bad_pso| {
        CountingMock.resetCounts();
        try testing.expectError(
            Error.UnvalidatedDispatch,
            qs.custom_kernel.dispatchPsoRw(dev, &cache, &enc, bad_pso, &shape_infos, &.{in0}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, 0.0, 0),
        );
        try testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Invalid contract inputs: empty outputs, short shape_infos, zero grid, unsupported backend.
    CountingMock.resetCounts();
    try testing.expectError(
        Error.InvalidShape,
        qs.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{in0}, &.{}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null, 0),
    );
    try testing.expectError(
        Error.InvalidShape,
        qs.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &.{}, &.{in0}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null, 0),
    );
    try testing.expectError(
        Error.InvalidShape,
        qs.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{in0}, &.{out0}, .{ 0, 1, 1 }, .{ 16, 1, 1 }, null, 0),
    );
    try testing.expectError(
        Error.UnsupportedOperation,
        qs.custom_kernel.dispatchPsoRw(cuda_dev, &cache, &enc, pso_ck, &shape_infos, &.{in0}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null, 0),
    );
    try testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
    try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    // Valid custom_kernel pipeline succeeds via dispatchPsoRw and dispatch.
    CountingMock.resetCounts();
    try qs.custom_kernel.dispatchPsoRw(dev, &cache, &enc, pso_ck, &shape_infos, &.{in0}, &.{out0}, .{ 16, 1, 1 }, .{ 16, 1, 1 }, null, 0);
    try testing.expectEqual(@as(usize, 1), CountingMock.set_kernel_calls);
    try testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);

    CountingMock.resetCounts();
    try qs.custom_kernel.dispatch(
        testing.allocator,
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
    try testing.expectEqual(@as(usize, 1), CountingMock.set_kernel_calls);
    try testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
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
        .math_mode = .precise,
    };

    var graph = qs.ReplayGraph.init(testing.allocator);
    defer graph.deinit();

    var c0 = graph.beginCmd();
    try c0.bindBuffer(0, @ptrFromInt(0x10000), 0);
    try c0.finish(pso_compiled, .{ 2, 1, 1 }, .{ 32, 1, 1 }, true, false);

    var c1 = graph.beginCmd();
    try c1.bindBuffer(0, @ptrFromInt(0x20000), 0);
    try c1.finish(pso_synth, .{ 64, 1, 1 }, .{ 32, 1, 1 }, false, true);

    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    CountingMock.resetCounts();
    try graph.replay(&enc, &.{});
    try testing.expectEqual(@as(usize, 2), CountingMock.set_kernel_calls);
    try testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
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

    var cache = qs.PipelineCache.init(testing.allocator);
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
        .math_mode = .precise,
    };

    CountingMock.resetCounts();
    try testing.expectError(qs.Error.UnvalidatedDispatch, enc.bindPipeline(sdpa_ticket, pso_unlisted));
    try testing.expectError(qs.Error.UnvalidatedDispatch, enc.bindPipeline(sdpa_ticket, pso_other));
    try testing.expectError(qs.Error.UnvalidatedDispatch, enc.bindPipeline(sdpa_ticket, pso_synth));
    try testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
    try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    // 2. End-to-end headless dispatch of `fullSdpaMlxNaxWithOffset` binds and launches all 3 route
    //    variants (`d64`, `d128`, `d256`) under `val.ticket()`.
    CountingMock.resetCounts();
    const dims_cases = [_]struct { d: i32, name: []const u8 }{
        .{ .d = 64, .name = "qs_mlx_attn_nax_bf16_d64" },
        .{ .d = 128, .name = "qs_mlx_attn_nax_bf16_d128" },
        .{ .d = 256, .name = "qs_mlx_attn_nax_dsplit_bf16_d256" },
    };
    for (dims_cases) |cs| {
        const q = makeBufTensor(0x500000, 0, &.{ 1, 16, 32, cs.d }, .bfloat16);
        const k = makeBufTensor(0x600000, 0, &.{ 1, 2, 64, cs.d }, .bfloat16);
        const v = makeBufTensor(0x700000, 0, &.{ 1, 2, 64, cs.d }, .bfloat16);
        const o = makeBufTensor(0x800000, 0, &.{ 1, 16, 32, cs.d }, .bfloat16);
        try qs.mlx_nax_sdpa.fullSdpaMlxNaxWithOffset(dev, &cache, &enc, q, k, v, o, 0.125, true, 32);
    }
    try testing.expectEqual(@as(usize, 3), CountingMock.dispatch_calls);
    const dispatched = CountingMock.dispatchedPipelines();
    try testing.expectEqual(@as(usize, 3), dispatched.len);
    for (dims_cases, 0..) |cs, idx| {
        try testing.expectEqualStrings(cs.name, dispatched[idx]);
    }
}

fn expectAllInKernelList(dispatched: []const []const u8, allowed: []const [:0]const u8) !void {
    try testing.expect(dispatched.len > 0);
    for (dispatched) |name| {
        var found = false;
        for (allowed) |k| {
            if (std.mem.eql(u8, name, k)) {
                found = true;
                break;
            }
        }
        try testing.expect(found);
    }
}

test "op_contract SDPA: denseSdpaSplitKBf16 single-clause, at_least extent, layout, alias, and forward checks" {
    CountingMock.resetAll();
    const vt = CountingMock.makeVTable(.metal);
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };
    var cache = qs.PipelineCache.init(testing.allocator);
    defer cache.deinit();

    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    const n_splits: u32 = 4;
    const q = makeBufTensor(0x10000, 0, &.{ 1, 4, 2, 64 }, .bfloat16);
    const k = makeBufTensor(0x20000, 0, &.{ 1, 2, 64, 64 }, .bfloat16);
    const v = makeBufTensor(0x30000, 0, &.{ 1, 2, 64, 64 }, .bfloat16);
    const pm = makeBufTensor(0x40000, 0, &.{ 4, 2, 4 }, .float32);
    const pl = makeBufTensor(0x50000, 0, &.{ 4, 2, 4 }, .float32);
    const po = makeBufTensor(0x60000, 0, &.{ 4, 2, 4, 64 }, .float32);
    const out = makeBufTensor(0x70000, 0, &.{ 1, 4, 2, 64 }, .bfloat16);

    // Ten single-clause k/v/out shape mismatches -> InvalidShape, 0 dispatches.
    const shape_cases = .{
        .{ makeBufTensor(0x20000, 0, &.{ 2, 2, 64, 64 }, .bfloat16), v, out },
        .{ makeBufTensor(0x20000, 0, &.{ 1, 2, 64, 32 }, .bfloat16), v, out },
        .{ k, makeBufTensor(0x30000, 0, &.{ 2, 2, 64, 64 }, .bfloat16), out },
        .{ k, makeBufTensor(0x30000, 0, &.{ 1, 4, 64, 64 }, .bfloat16), out },
        .{ k, makeBufTensor(0x30000, 0, &.{ 1, 2, 32, 64 }, .bfloat16), out },
        .{ k, makeBufTensor(0x30000, 0, &.{ 1, 2, 64, 32 }, .bfloat16), out },
        .{ k, v, makeBufTensor(0x70000, 0, &.{ 2, 4, 2, 64 }, .bfloat16) },
        .{ k, v, makeBufTensor(0x70000, 0, &.{ 1, 2, 2, 64 }, .bfloat16) },
        .{ k, v, makeBufTensor(0x70000, 0, &.{ 1, 4, 4, 64 }, .bfloat16) },
        .{ k, v, makeBufTensor(0x70000, 0, &.{ 1, 4, 2, 32 }, .bfloat16) },
    };
    inline for (shape_cases) |sc| {
        CountingMock.resetCounts();
        try testing.expectError(Error.InvalidShape, qs.ops.denseSdpaSplitKBf16(dev, &cache, &enc, q, sc[0], sc[1], pm, pl, po, sc[2], 0.125, false, 0, n_splits));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Wrong dtype on each of the 7 arguments -> InvalidDType, 0 dispatches.
    const dtype_cases = .{
        .{ makeBufTensor(0x10000, 0, &.{ 1, 4, 2, 64 }, .float32), k, v, pm, pl, po, out },
        .{ q, makeBufTensor(0x20000, 0, &.{ 1, 2, 64, 64 }, .float32), v, pm, pl, po, out },
        .{ q, k, makeBufTensor(0x30000, 0, &.{ 1, 2, 64, 64 }, .float32), pm, pl, po, out },
        .{ q, k, v, makeBufTensor(0x40000, 0, &.{ 4, 2, 4 }, .bfloat16), pl, po, out },
        .{ q, k, v, pm, makeBufTensor(0x50000, 0, &.{ 4, 2, 4 }, .bfloat16), po, out },
        .{ q, k, v, pm, pl, makeBufTensor(0x60000, 0, &.{ 4, 2, 4, 64 }, .bfloat16), out },
        .{ q, k, v, pm, pl, po, makeBufTensor(0x70000, 0, &.{ 1, 4, 2, 64 }, .float32) },
    };
    inline for (dtype_cases) |dc| {
        CountingMock.resetCounts();
        try testing.expectError(Error.InvalidDType, qs.ops.denseSdpaSplitKBf16(dev, &cache, &enc, dc[0], dc[1], dc[2], dc[3], dc[4], dc[5], dc[6], 0.125, false, 0, n_splits));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Strided refusals on row_contiguous args (q, partial_m, partial_l, partial_o, out) and non-inner-unit k/v -> InvalidShape, 0 dispatches.
    const q_strided = makeStridedTensor(0x10000, 0, &.{ 1, 4, 2, 64 }, &.{ 1024, 256, 128, 1 }, .bfloat16);
    const k_non_unit = makeStridedTensor(0x20000, 0, &.{ 1, 2, 64, 64 }, &.{ 16384, 8192, 128, 2 }, .bfloat16);
    const v_neg = makeStridedTensor(0x30000, 4096, &.{ 1, 2, 64, 64 }, &.{ 8192, 4096, -64, 1 }, .bfloat16);
    const pm_strided = makeStridedTensor(0x40000, 0, &.{ 4, 2, 4 }, &.{ 16, 8, 2 }, .float32);
    const pl_strided = makeStridedTensor(0x50000, 0, &.{ 4, 2, 4 }, &.{ 16, 8, 2 }, .float32);
    const po_strided = makeStridedTensor(0x60000, 0, &.{ 4, 2, 4, 64 }, &.{ 1024, 512, 128, 1 }, .float32);
    const out_strided = makeStridedTensor(0x70000, 0, &.{ 1, 4, 2, 64 }, &.{ 1024, 256, 128, 1 }, .bfloat16);
    const layout_cases = .{
        .{ q_strided, k, v, pm, pl, po, out },
        .{ q, k_non_unit, v, pm, pl, po, out },
        .{ q, k, v_neg, pm, pl, po, out },
        .{ q, k, v, pm_strided, pl, po, out },
        .{ q, k, v, pm, pl_strided, po, out },
        .{ q, k, v, pm, pl, po_strided, out },
        .{ q, k, v, pm, pl, po, out_strided },
    };
    inline for (layout_cases) |lc| {
        CountingMock.resetCounts();
        try testing.expectError(Error.InvalidShape, qs.ops.denseSdpaSplitKBf16(dev, &cache, &enc, lc[0], lc[1], lc[2], lc[3], lc[4], lc[5], lc[6], 0.125, false, 0, n_splits));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // D == 256 stride alignment refusal, D > 256 refusal, HKV does not divide HQ, and forbidden aliases -> InvalidShape, 0 dispatches.
    {
        const q256 = makeBufTensor(0x10000, 0, &.{ 1, 2, 1, 256 }, .bfloat16);
        const k256_unaligned = makeStridedTensor(0x20000, 0, &.{ 1, 1, 4, 256 }, &.{ 1028, 1028, 257, 1 }, .bfloat16);
        const v256 = makeBufTensor(0x30000, 0, &.{ 1, 1, 4, 256 }, .bfloat16);
        const pm256 = makeBufTensor(0x40000, 0, &.{ 2, 1, 4 }, .float32);
        const pl256 = makeBufTensor(0x50000, 0, &.{ 2, 1, 4 }, .float32);
        const po256 = makeBufTensor(0x60000, 0, &.{ 2, 1, 4, 256 }, .float32);
        const o256 = makeBufTensor(0x70000, 0, &.{ 1, 2, 1, 256 }, .bfloat16);
        CountingMock.resetCounts();
        try testing.expectError(Error.InvalidShape, qs.ops.denseSdpaSplitKBf16(dev, &cache, &enc, q256, k256_unaligned, v256, pm256, pl256, po256, o256, 0.0625, false, 0, n_splits));

        // D == 257 (> 256)
        const q257 = makeBufTensor(0x10000, 0, &.{ 1, 2, 1, 257 }, .bfloat16);
        const k257 = makeBufTensor(0x20000, 0, &.{ 1, 1, 4, 257 }, .bfloat16);
        const v257 = makeBufTensor(0x30000, 0, &.{ 1, 1, 4, 257 }, .bfloat16);
        const po257 = makeBufTensor(0x60000, 0, &.{ 2, 1, 4, 257 }, .float32);
        const o257 = makeBufTensor(0x70000, 0, &.{ 1, 2, 1, 257 }, .bfloat16);
        try testing.expectError(Error.InvalidShape, qs.ops.denseSdpaSplitKBf16(dev, &cache, &enc, q257, k257, v257, pm256, pl256, po257, o257, 0.0625, false, 0, n_splits));

        // HKV=3 does not divide HQ=4
        const k_bad_hkv = makeBufTensor(0x20000, 0, &.{ 1, 3, 64, 64 }, .bfloat16);
        const v_bad_hkv = makeBufTensor(0x30000, 0, &.{ 1, 3, 64, 64 }, .bfloat16);
        try testing.expectError(Error.InvalidShape, qs.ops.denseSdpaSplitKBf16(dev, &cache, &enc, q, k_bad_hkv, v_bad_hkv, pm, pl, po, out, 0.125, false, 0, n_splits));

        // Forbidden overlaps: out == q, partial_m == partial_l, partial_o overlaps out
        try testing.expectError(Error.InvalidShape, qs.ops.denseSdpaSplitKBf16(dev, &cache, &enc, q, k, v, pm, pl, po, q, 0.125, false, 0, n_splits));
        try testing.expectError(Error.InvalidShape, qs.ops.denseSdpaSplitKBf16(dev, &cache, &enc, q, k, v, pm, pm, po, out, 0.125, false, 0, n_splits));
        const po_on_out = makeBufTensor(0x70000, 0, &.{ 4, 2, 4, 64 }, .float32);
        try testing.expectError(Error.InvalidShape, qs.ops.denseSdpaSplitKBf16(dev, &cache, &enc, q, k, v, pm, pl, po_on_out, out, 0.125, false, 0, n_splits));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // at_least extent checks (1 element short refused; exact and larger accepted).
    {
        const pm_short = makeBufTensor(0x40000, 0, &.{31}, .float32);
        const pl_short = makeBufTensor(0x50000, 0, &.{31}, .float32);
        const po_short = makeBufTensor(0x60000, 0, &.{ 4 * 2 * 4 * 64 - 1 }, .float32);
        CountingMock.resetCounts();
        try testing.expectError(Error.InvalidShape, qs.ops.denseSdpaSplitKBf16(dev, &cache, &enc, q, k, v, pm_short, pl, po, out, 0.125, false, 0, n_splits));
        try testing.expectError(Error.InvalidShape, qs.ops.denseSdpaSplitKBf16(dev, &cache, &enc, q, k, v, pm, pl_short, po, out, 0.125, false, 0, n_splits));
        try testing.expectError(Error.InvalidShape, qs.ops.denseSdpaSplitKBf16(dev, &cache, &enc, q, k, v, pm, pl, po_short, out, 0.125, false, 0, n_splits));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        const pm_big = makeBufTensor(0x40000, 0, &.{64}, .float32);
        const pl_big = makeBufTensor(0x50000, 0, &.{64}, .float32);
        const po_big = makeBufTensor(0x60000, 0, &.{ 4 * 2 * 4 * 64 + 128 }, .float32);
        const k_inner_unit = makeStridedTensor(0x20000, 0, &.{ 1, 2, 64, 64 }, &.{ 16384, 8192, 64, 1 }, .bfloat16);
        const v_inner_unit = makeStridedTensor(0x30000, 0, &.{ 1, 2, 64, 64 }, &.{ 16384, 8192, 64, 1 }, .bfloat16);
        CountingMock.resetCounts();
        try qs.ops.denseSdpaSplitKBf16(dev, &cache, &enc, q, k_inner_unit, v_inner_unit, pm_big, pl_big, po_big, out, 0.125, false, 0, n_splits);
        try testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        try expectAllInKernelList(CountingMock.dispatchedPipelines(), qs.ops.dense_sdpa_splitk_bf16_contract.kernels.get(.metal));
    }

    // Guarded forward: n_splits <= 1 routes to denseSdpaBf16.
    {
        CountingMock.resetCounts();
        try qs.ops.denseSdpaSplitKBf16(dev, &cache, &enc, q, k, v, pm, pl, po, out, 0.125, false, 0, 1);
        try testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try testing.expectEqualStrings("qs_dense_sdpa_mlx_bf16", CountingMock.dispatchedPipelines()[0]);
    }

    // Unsupported backends refused with 0 compiles and 0 dispatches.
    for ([_]hal.BackendKind{ .cuda, .hip, .rdna4_hsa }) |bk| {
        CountingMock.resetCounts();
        const bvt = CountingMock.makeVTable(bk);
        const bdev: qs.Device = .{ .vt = &bvt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
        try testing.expectError(Error.UnsupportedOperation, qs.ops.denseSdpaSplitKBf16(bdev, &cache, &enc, q, k, v, pm, pl, po, out, 0.125, false, 0, n_splits));
        try testing.expectEqual(@as(usize, 0), CountingMock.compile_calls);
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
}

test "op_contract SDPA: denseSdpaBf16, denseSdpaMlx2PassBf16, flashSdpaPrefillBf16, sdpa, and mlx_nax_sdpa route-to-kernel table" {
    CountingMock.resetAll();
    const vt = CountingMock.makeVTable(.metal);
    const dev_non_nax: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal }, .env = try qs.config.snapshot() };
    const dev_nax: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{ .backend = .metal, .matrix_accel = .apple_nax }, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };
    var cache = qs.PipelineCache.init(testing.allocator);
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
        try testing.expectError(Error.InvalidShape, qs.ops.denseSdpaBf16(dev_non_nax, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 1, 4, 2, 64 }, &.{ 1024, 256, 128, 1 }, .bfloat16), k, v, out, 0.125, false, 0));
        try testing.expectError(Error.InvalidShape, qs.ops.denseSdpaBf16(dev_non_nax, &cache, &enc, q, k, v, q, 0.125, false, 0));
        try testing.expectError(Error.InvalidDType, qs.ops.denseSdpaBf16(dev_non_nax, &cache, &enc, q, k, v, makeBufTensor(0x40000, 0, &.{ 1, 4, 2, 64 }, .float32), 0.125, false, 0));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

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
        try testing.expectError(Error.InvalidShape, qs.ops.denseSdpaMlx2PassBf16(dev_non_nax, &cache, &enc, q, k, v, po, pm, pl, out, 0.125, false, 0, 0));
        try testing.expectError(Error.InvalidDType, qs.ops.denseSdpaMlx2PassBf16(dev_non_nax, &cache, &enc, q, k, v, makeBufTensor(0x40000, 0, &.{ 4, 2, 4, 64 }, .float32), pm, pl, out, 0.125, false, 0, blocks));
        try testing.expectError(Error.InvalidShape, qs.ops.denseSdpaMlx2PassBf16(dev_non_nax, &cache, &enc, q, k, v, makeBufTensor(0x40000, 0, &.{ 4 * 2 * 4 * 64 - 1 }, .bfloat16), pm, pl, out, 0.125, false, 0, blocks));
        try testing.expectError(Error.InvalidShape, qs.ops.denseSdpaMlx2PassBf16(dev_non_nax, &cache, &enc, q, k, v, po, makeBufTensor(0x50000, 0, &.{31}, .float32), pl, out, 0.125, false, 0, blocks));
        try testing.expectError(Error.InvalidShape, qs.ops.denseSdpaMlx2PassBf16(dev_non_nax, &cache, &enc, q, k, v, po, pm, pm, out, 0.125, false, 0, blocks));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // SQ == 0 early return must not divide by zero or dispatch.
        const q_z = makeBufTensor(0x10000, 0, &.{ 1, 4, 0, 64 }, .bfloat16);
        const o_z = makeBufTensor(0x70000, 0, &.{ 1, 4, 0, 64 }, .bfloat16);
        CountingMock.resetCounts();
        try qs.ops.denseSdpaMlx2PassBf16(dev_non_nax, &cache, &enc, q_z, k, v, po, pm, pl, o_z, 0.125, false, 0, blocks);
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // Valid larger partials (at_least) dispatch both stages.
        const po_big = makeBufTensor(0x40000, 0, &.{ 4 * 2 * 4 * 64 + 32 }, .bfloat16);
        CountingMock.resetCounts();
        try qs.ops.denseSdpaMlx2PassBf16(dev_non_nax, &cache, &enc, q, k, v, po_big, pm, pl, out, 0.125, false, 0, blocks);
        try testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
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
        try qs.ops.flashSdpaPrefillBf16(target_dev, &cache, &enc, q, k, v, out, 0.125, true, 16);
        try testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try expectAllInKernelList(CountingMock.dispatchedPipelines(), qs.ops.flash_sdpa_prefill_bf16_contract.kernels.get(route));
    }

    // flashSdpaPrefillBf16 refusals (strided q, overflow causal_offset on metal_nax, alias).
    {
        const q = makeBufTensor(0x10000, 0, &.{ 1, 4, 16, 64 }, .bfloat16);
        const k = makeBufTensor(0x20000, 0, &.{ 1, 2, 32, 64 }, .bfloat16);
        const v = makeBufTensor(0x30000, 0, &.{ 1, 2, 32, 64 }, .bfloat16);
        const out = makeBufTensor(0x40000, 0, &.{ 1, 4, 16, 64 }, .bfloat16);
        CountingMock.resetCounts();
        try testing.expectError(Error.InvalidShape, qs.ops.flashSdpaPrefillBf16(dev_nax, &cache, &enc, q, k, v, out, 0.125, true, std.math.maxInt(u32)));
        try testing.expectError(Error.InvalidShape, qs.ops.flashSdpaPrefillBf16(dev_nax, &cache, &enc, q, k, v, q, 0.125, true, 16));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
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
        try qs.ops.sdpa(target_dev, &cache, &enc, q, k, v, out, 0.125, true, 16);
        try testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try expectAllInKernelList(CountingMock.dispatchedPipelines(), qs.ops.sdpa_contract.kernels.get(route));
    }

    // 5. mlx_nax_sdpa.fullSdpaMlxNax: inner_unit strided q/o accepted, non-unit/alias/non-NAX/unsupported D refused, all D variants match contract.
    {
        const q_iu = makeStridedTensor(0x10000, 0, &.{ 1, 8, 16, 64 }, &.{ 16384, 2048, 128, 1 }, .bfloat16);
        const k_iu = makeStridedTensor(0x20000, 0, &.{ 1, 2, 32, 64 }, &.{ 8192, 4096, 128, 1 }, .bfloat16);
        const v_iu = makeStridedTensor(0x30000, 0, &.{ 1, 2, 32, 64 }, &.{ 8192, 4096, 128, 1 }, .bfloat16);
        const o_iu = makeStridedTensor(0x40000, 0, &.{ 1, 8, 16, 64 }, &.{ 16384, 2048, 128, 1 }, .bfloat16);

        CountingMock.resetCounts();
        try testing.expectError(Error.UnsupportedOperation, qs.mlx_nax_sdpa.fullSdpaMlxNax(dev_non_nax, &cache, &enc, q_iu, k_iu, v_iu, o_iu, 0.125, true));
        try testing.expectError(Error.InvalidShape, qs.mlx_nax_sdpa.fullSdpaMlxNax(dev_nax, &cache, &enc, q_iu, k_iu, v_iu, q_iu, 0.125, true));
        try testing.expectError(Error.InvalidShape, qs.mlx_nax_sdpa.fullSdpaMlxNax(dev_nax, &cache, &enc, makeStridedTensor(0x10000, 0, &.{ 1, 8, 16, 64 }, &.{ 32768, 4096, 256, 2 }, .bfloat16), k_iu, v_iu, o_iu, 0.125, true));
        const q96 = makeBufTensor(0x10000, 0, &.{ 1, 8, 16, 96 }, .bfloat16);
        const k96 = makeBufTensor(0x20000, 0, &.{ 1, 2, 32, 96 }, .bfloat16);
        const v96 = makeBufTensor(0x30000, 0, &.{ 1, 2, 32, 96 }, .bfloat16);
        const o96 = makeBufTensor(0x40000, 0, &.{ 1, 8, 16, 96 }, .bfloat16);
        try testing.expectError(Error.UnsupportedOperation, qs.mlx_nax_sdpa.fullSdpaMlxNax(dev_nax, &cache, &enc, q96, k96, v96, o96, 0.125, true));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try qs.mlx_nax_sdpa.fullSdpaMlxNax(dev_nax, &cache, &enc, q_iu, k_iu, v_iu, o_iu, 0.125, true);
        try testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try expectAllInKernelList(CountingMock.dispatchedPipelines(), qs.mlx_nax_sdpa.full_sdpa_nax_right_aligned_contract.kernels.get(.metal_nax));
    }

    // 6. mlx_nax_sdpa.splitSdpaMlxNax: single-clause, at_least extent, strided partials, alias, non-NAX, and all 3 D variants.
    {
        const sb = qs.mlx_nax_sdpa.splitNaxBlocks(dev_nax, 1, 16, 2, 4, 256);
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
        try testing.expectError(Error.UnsupportedOperation, qs.mlx_nax_sdpa.splitSdpaMlxNax(dev_non_nax, &cache, &enc, q_iu, k, v, partials, sums, maxs, o_iu, 0.125, true));
        try testing.expectError(Error.InvalidShape, qs.mlx_nax_sdpa.splitSdpaMlxNax(dev_nax, &cache, &enc, q_iu, k, v, makeBufTensor(0x40000, 0, &.{p_elems - 1}, .float32), sums, maxs, o_iu, 0.125, true));
        try testing.expectError(Error.InvalidShape, qs.mlx_nax_sdpa.splitSdpaMlxNax(dev_nax, &cache, &enc, q_iu, k, v, partials, makeBufTensor(0x50000, 0, &.{sm_elems - 1}, .float32), maxs, o_iu, 0.125, true));
        try testing.expectError(Error.InvalidShape, qs.mlx_nax_sdpa.splitSdpaMlxNax(dev_nax, &cache, &enc, q_iu, k, v, partials, sums, makeBufTensor(0x60000, 0, &.{sm_elems - 1}, .float32), o_iu, 0.125, true));
        try testing.expectError(Error.InvalidDType, qs.mlx_nax_sdpa.splitSdpaMlxNax(dev_nax, &cache, &enc, q_iu, k, v, makeBufTensor(0x40000, 0, &.{p_elems}, .bfloat16), sums, maxs, o_iu, 0.125, true));
        try testing.expectError(Error.InvalidShape, qs.mlx_nax_sdpa.splitSdpaMlxNax(dev_nax, &cache, &enc, q_iu, k, v, makeStridedTensor(0x40000, 0, &.{p_elems}, &.{2}, .float32), sums, maxs, o_iu, 0.125, true));
        try testing.expectError(Error.InvalidShape, qs.mlx_nax_sdpa.splitSdpaMlxNax(dev_nax, &cache, &enc, q_iu, k, v, partials, sums, sums, o_iu, 0.125, true));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        for ([_]i32{ 64, 128, 256 }) |d| {
            const qd = makeBufTensor(0x10000, 0, &.{ 1, 16, 4, d }, .bfloat16);
            const kd = makeBufTensor(0x20000, 0, &.{ 1, 2, 256, d }, .bfloat16);
            const vd = makeBufTensor(0x30000, 0, &.{ 1, 2, 256, d }, .bfloat16);
            const pd = makeBufTensor(0x40000, 0, &.{ sm_elems * d + 16 }, .float32);
            const sd = makeBufTensor(0x50000, 0, &.{sm_elems + 8}, .float32);
            const md = makeBufTensor(0x60000, 0, &.{sm_elems + 8}, .float32);
            const od = makeBufTensor(0x70000, 0, &.{ 1, 16, 4, d }, .bfloat16);
            CountingMock.resetCounts();
            try qs.mlx_nax_sdpa.splitSdpaMlxNax(dev_nax, &cache, &enc, qd, kd, vd, pd, sd, md, od, 0.125, true);
            try testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
            try expectAllInKernelList(CountingMock.dispatchedPipelines(), qs.mlx_nax_sdpa.split_sdpa_nax_contract.kernels.get(.metal_nax));
        }
    }
}
