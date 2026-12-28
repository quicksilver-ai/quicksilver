// SPDX-License-Identifier: Apache-2.0
//! Headless contract tests of the fused LLM operations using a
//! counting mock backend that records every compiled and bound pipeline name.

const std = @import("std");
const qs = @import("quicksilver");
const op_contract = @import("op_contract");
const llm = @import("quickgroup_llm_host").llm;

const Error = qs.Error;
const Tensor = qs.Tensor;
const hal = qs.backend;

const counting_mock = @import("qs_test_support").counting_mock;
const CountingMock = counting_mock.CountingMock;
const makeBufTensor = counting_mock.makeBufTensor;
const makeStridedTensor = counting_mock.makeStridedTensor;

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
        try std.testing.expectError(Error.InvalidShape, llm.rmsNormResidual(dev, &cache, &enc, x, residual, w_strided, x_out, normed, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Deliberate alias narrowing: x_out == residual, normed == x, normed == x_out, normed == residual,
    // x_out/normed overlapping weight, and partial overlap with x all refused with 0 dispatches.
    {
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, residual, normed, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out, x, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out, x_out, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out, residual, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        const x_out_on_w = makeBufTensor(0x30000, 0, &.{ 2, 8 }, .bfloat16);
        try std.testing.expectError(Error.InvalidShape, llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out_on_w, normed, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        const normed_on_w = makeBufTensor(0x30000, 0, &.{ 2, 8 }, .bfloat16);
        try std.testing.expectError(Error.InvalidShape, llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out, normed_on_w, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        const x_out_partial = makeBufTensor(0x10000, 2, &.{ 2, 8 }, .bfloat16);
        try std.testing.expectError(Error.InvalidShape, llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out_partial, normed, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Valid in-place x_out == x, read-only alias residual == x, optional weight == null (binds x at slot 2),
    // and disjoint slices of one backing buffer succeed.
    {
        CountingMock.resetCounts();
        try llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x, normed, 1e-5);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    }
    {
        // E01 residual == x: both are buffer_ro, so aliasing is accepted (kills buffer_ro -> buffer_rw mutant).
        CountingMock.resetCounts();
        try llm.rmsNormResidual(dev, &cache, &enc, x, x, weight, x_out, normed, 1e-5);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    }
    {
        // E01 optional weight = null: accepted under real contract and binds x at slot 2.
        CountingMock.resetCounts();
        const x_off = makeBufTensor(0x10000, 128, &.{ 2, 8 }, .bfloat16);
        try llm.rmsNormResidual(dev, &cache, &enc, x_off, residual, null, x_out, normed, 1e-5);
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
        try llm.rmsNormResidual(dev, &cache, &enc, a0, a1, a2, a3, a4, 1e-5);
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
        try std.testing.expectError(Error.InvalidShape, llm.rmsNormResidual(dev, &cache, &enc, x, residual, w_short, x_out, normed, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }
    {
        CountingMock.resetCounts();
        const w_larger = makeBufTensor(0x30000, 0, &.{12}, .bfloat16);
        try llm.rmsNormResidual(dev, &cache, &enc, x, residual, w_larger, x_out, normed, 1e-5);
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
        try std.testing.expectError(Error.InvalidDType, llm.rmsNormResidual(dev, &cache, &enc, c[0], c[1], c[2], c[3], c[4], 1e-5));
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
        try std.testing.expectError(Error.ElementLimitExceeded, runS4(&enc, pso_s4, t_over_lim));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // Control: valid tensor passes validate and dispatches once.
        CountingMock.resetCounts();
        try runS4(&enc, pso_s4, x);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    }

    // Step 4 only (element count > index_limit, valid bf16/rank/layout) -> ElementLimitExceeded, 0 dispatches.
    {
        CountingMock.resetCounts();
        const big_x = makeBufTensor(0x10000, 0, &.{ 65536, 65536 }, .bfloat16);
        const big_res = makeBufTensor(0x20000, 0, &.{ 65536, 65536 }, .bfloat16);
        const big_w = makeBufTensor(0x30000, 0, &.{65536}, .bfloat16);
        const big_xo = makeBufTensor(0x40000, 0, &.{ 65536, 65536 }, .bfloat16);
        const big_n = makeBufTensor(0x50000, 0, &.{ 65536, 65536 }, .bfloat16);
        try std.testing.expectError(Error.ElementLimitExceeded, llm.rmsNormResidual(dev, &cache, &enc, big_x, big_res, big_w, big_xo, big_n, 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Step 1 only on E01 contract (missing required `normed`) -> InvalidShape, 0 dispatches.
    {
        CountingMock.resetCounts();
        const missing_normed: op_contract.Facts(llm.RmsNormResidualArg) = .init(.{
            .x = x.facts(),
            .residual = residual.facts(),
            .weight = weight.facts(),
            .x_out = x_out.facts(),
            .normed = null,
        });
        try std.testing.expectError(Error.InvalidShape, op_contract.validate(&llm.rms_norm_residual_contract, .metal, &missing_normed, {}));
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
        try std.testing.expectError(Error.InvalidShape, llm.rmsNormResidual(dev, &cache, &enc, c[0], c[1], c[2], c[3], c[4], 1e-5));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // M == 0 (empty batch, H > 0) returns OK with 0 dispatches.
    {
        CountingMock.resetCounts();
        const z0 = makeBufTensor(0x10000, 0, &.{ 0, 8 }, .bfloat16);
        const z1 = makeBufTensor(0x20000, 0, &.{ 0, 8 }, .bfloat16);
        const z3 = makeBufTensor(0x40000, 0, &.{ 0, 8 }, .bfloat16);
        const z4 = makeBufTensor(0x50000, 0, &.{ 0, 8 }, .bfloat16);
        try llm.rmsNormResidual(dev, &cache, &enc, z0, z1, weight, z3, z4, 1e-5);
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Unsupported backends return UnsupportedOperation with 0 compiles and 0 dispatches.
    for ([_]hal.BackendKind{ .cuda, .hip, .rdna4_hsa }) |bk| {
        CountingMock.resetCounts();
        const bvt = CountingMock.makeVTable(bk);
        const bdev: qs.Device = .{ .vt = &bvt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
        try std.testing.expectError(Error.UnsupportedOperation, llm.rmsNormResidual(bdev, &cache, &enc, x, residual, weight, x_out, normed, 1e-5));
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

    for (std.enums.values(llm.RmsNormResidualRoute)) |route| {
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
        try llm.rmsNormResidual(dev, &cache, &enc, x, residual, weight, x_out, normed, 1e-5);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);

        const bound = CountingMock.boundPipelines();
        try std.testing.expectEqual(@as(usize, 1), bound.len);
        const allowed = llm.rms_norm_residual_contract.kernels.get(route);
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

test "op_contract: contract-table alignment probe covers every llm and kv contract argument automatically" {
    const kv = @import("quickgroup_llm_host").kv;
    const llm_n = try counting_mock.probeAllModuleContracts(llm);
    const kv_n = try counting_mock.probeAllModuleContracts(kv);
    try std.testing.expectEqual(@as(usize, 10), llm_n);
    try std.testing.expectEqual(@as(usize, 4), kv_n);

    // End-to-end dispatcher check on `fusedGateUp`: odd byte_offset refused with 0 dispatches on Metal.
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

    const gu_ok = makeBufTensor(0x10000, 0, &.{ 2, 16 }, .bfloat16);
    const out_ok = makeBufTensor(0x20000, 0, &.{ 2, 8 }, .bfloat16);
    const gu_odd = makeBufTensor(0x10000, 1, &.{ 2, 16 }, .bfloat16);
    const out_odd = makeBufTensor(0x20000, 1, &.{ 2, 8 }, .bfloat16);

    CountingMock.resetCounts();
    try std.testing.expectError(Error.InvalidShape, llm.fusedGateUp(dev, &cache, &enc, gu_odd, out_ok, .swiglu));
    try std.testing.expectError(Error.InvalidShape, llm.fusedGateUp(dev, &cache, &enc, gu_ok, out_odd, .swiglu));
    try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

    // Aligned non-zero offset succeeds.
    const gu_al2 = makeBufTensor(0x10000, 2, &.{ 2, 16 }, .bfloat16);
    const out_al2 = makeBufTensor(0x20000, 2, &.{ 2, 8 }, .bfloat16);
    try llm.fusedGateUp(dev, &cache, &enc, gu_al2, out_al2, .swiglu);
    try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
}
