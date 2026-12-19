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

    const MAX_SLOTS = 16;
    var bound_bufs: [MAX_SLOTS]?*anyopaque = @splat(null);
    var bound_buf_offsets: [MAX_SLOTS]usize = @splat(0);

    fn resetAll() void {
        compile_calls = 0;
        set_kernel_calls = 0;
        dispatch_calls = 0;
        kernel_count = 0;
        bound_count = 0;
        bound_bufs = @splat(null);
        bound_buf_offsets = @splat(0);
    }

    fn resetCounts() void {
        compile_calls = 0;
        set_kernel_calls = 0;
        dispatch_calls = 0;
        bound_count = 0;
        bound_bufs = @splat(null);
        bound_buf_offsets = @splat(0);
    }

    fn boundPipelines() []const []const u8 {
        return bound_names[0..bound_count];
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
            if (idx < kernel_count and bound_count < MAX_BOUND) {
                bound_names[bound_count] = kernel_names[idx];
                bound_count += 1;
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
        dispatch_calls += 1;
    }
    fn encLaunchThreads(_: *anyopaque, _: [3]u32, _: [3]u32) void {
        dispatch_calls += 1;
    }
    fn encEnd(_: *anyopaque) void {}
    fn cmdCommitAsync(_: *anyopaque) Error!void {}
    fn cmdWait(_: *anyopaque) Error!hal.Timing {
        return .{};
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
            .cmdAddCompletedHandler = null,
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
    _ = try qs.device.latchEagerV2FromEnv();
    CountingMock.resetAll();
    const vt = CountingMock.makeVTable(.metal);
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{} };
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
    _ = try qs.device.latchEagerV2FromEnv();
    CountingMock.resetAll();
    const vt = CountingMock.makeVTable(.metal);
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{} };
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
        const runS4 = struct {
            fn call(e: *qs.Encoder, t: Tensor) Error!void {
                const facts: op_contract.Facts(S4Arg) = .init(.{ .x = t.facts() });
                _ = try op_contract.validate(&s4_contract, .metal, &facts, {});
                try e.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 1, 1, 1 });
            }
        }.call;

        // 1. byte_offset overflow past maxInt(u64)
        CountingMock.resetCounts();
        const t_off_ovf = makeStridedTensor(0x10000, std.math.maxInt(u64) - 2, &.{2}, &.{std.math.maxInt(i64)}, .bfloat16);
        try testing.expectError(Error.InvalidShape, runS4(&enc, t_off_ovf));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // 2. negative-stride span underflow below byte 0
        CountingMock.resetCounts();
        const t_neg_under = makeStridedTensor(0x10000, 4, &.{4}, &.{-1}, .bfloat16);
        try testing.expectError(Error.InvalidShape, runS4(&enc, t_neg_under));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // 3. element count > index_limit (2^32) with dims fn that never calls checkedElemCount
        CountingMock.resetCounts();
        const t_over_lim = makeBufTensor(0x10000, 0, &.{ 65536, 65536 }, .bfloat16);
        try testing.expectError(Error.InvalidShape, runS4(&enc, t_over_lim));
        try testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // Control: valid tensor passes validate and dispatches once.
        CountingMock.resetCounts();
        try runS4(&enc, x);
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
        const bdev: qs.Device = .{ .vt = &bvt, .raw = @ptrFromInt(0x1000), .info = .{} };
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
        _ = try qs.device.latchEagerV2FromEnv();
        const bk: hal.BackendKind = switch (route) {
            .metal => .metal,
        };
        const vt = CountingMock.makeVTable(bk);
        const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{} };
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
    _ = try qs.device.latchEagerV2FromEnv();
    CountingMock.resetAll();
    const vt = CountingMock.makeVTable(.metal);
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{} };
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
