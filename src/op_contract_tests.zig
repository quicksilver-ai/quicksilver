// SPDX-License-Identifier: Apache-2.0
//! Headless contract tests for `op_contract` and contracted GPU operations using a
//! counting mock backend that records every compiled and bound pipeline name.

const std = @import("std");
const qs = @import("quicksilver");
const raw_enc = @import("raw_encoder_vtable");
const op_contract = @import("op_contract");

const Error = qs.Error;
const Tensor = qs.Tensor;
const DType = qs.DType;
const hal = qs.backend;
const RawEncVt = raw_enc.Table(Error, hal.ReplayCmd, hal.ReplayBind, hal.ReplayPatchTensor);

const counting_mock = @import("qs_test_support").counting_mock;
const CountingMock = counting_mock.CountingMock;
const makeBufTensor = counting_mock.makeBufTensor;
const makeStridedTensor = counting_mock.makeStridedTensor;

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

    // 1b. Previous ticketed bind followed by a different op's launch without re-binding fails closed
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

    const tt = op_contract.mintTestTicket();
    var c0 = graph.beginCmd();
    try c0.bindTensor(0, t0);
    try c0.finish(tt, pso_compiled, .{ 2, 1, 1 }, .{ 32, 1, 1 }, true, false);

    var c1 = graph.beginCmd();
    try c1.bindTensor(0, t1);
    try c1.finish(tt, pso_synth, .{ 64, 1, 1 }, .{ 32, 1, 1 }, false, true);

    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    CountingMock.resetCounts();
    try graph.replay(&enc, &.{});
    try std.testing.expectEqual(@as(usize, 2), CountingMock.set_kernel_calls);
    try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
}

test "op_contract (#1747): zeroed and mismatched tickets are refused at bind, launch, CmdBuilder.finish, bake, and replay with zero dispatches" {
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

    var enc_vt = CountingMock.default_raw_enc_vt;
    enc_vt.encReplayBatch = BatchSpy.replayBatch;
    const vt = CountingMock.makeVTableWithEnc(.metal, enc_vt.erase());
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };

    const pso_a = try dev.compileKernel(.msl, "", "k1747_allowed", .precise);
    const pso_a2 = try dev.compileKernel(.msl, "", "k1747_allowed_2", .precise);
    const pso_b = try dev.compileKernel(.msl, "", "k1747_other", .precise);
    var pso_fc = pso_a;
    var fc: qs.FnConstants = .{};
    try fc.putUint32(0, 64);
    pso_fc.fn_consts = &fc;
    pso_fc.has_fn_consts = true;

    const Arg = enum(u8) { x = 0 };
    const Route = enum(u8) { r0 = 0 };
    const dimsFn = struct {
        fn f(_: *const op_contract.Facts(Arg), _: void) op_contract.Error!op_contract.Need(Arg, void) {
            return .{ .dims = {}, .elems = .init(.{ .x = 4 }) };
        }
    }.f;
    const contract = comptime op_contract.OpContract(Arg, Route, void, void){
        .args = .init(.{
            .x = .{
                .role = .buffer_ro,
                .required = true,
                .rank = op_contract.Rank.any,
                .dtypes = op_contract.DTypeSet.only(.float32),
                .dtype_as = null,
                .layout = .init(.{ .r0 = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
        }),
        .kernels = .init(.{ .r0 = &.{ "k1747_allowed", "k1747_allowed_2" } }),
        .dims = dimsFn,
    };
    const t0 = try qs.Tensor.initContiguous(@ptrFromInt(0x10000), 0, null, &.{4}, .float32);
    const facts: op_contract.Facts(Arg) = .init(.{ .x = t0.facts() });
    const valid = try op_contract.validate(&contract, .r0, &facts, {});
    const valid_ticket = valid.ticket();
    const zero_ticket = std.mem.zeroes(op_contract.DispatchTicket);
    const zero_validated_ticket = std.mem.zeroes(op_contract.Validated(Route, void)).ticket();
    const evil_ids = [_]u64{op_contract.pipelineKernelId("k1747_other")};
    var swapped_ticket = valid_ticket;
    swapped_ticket.dispatch_ticket_kernels = &evil_ids;
    var nulled_ticket = valid_ticket;
    nulled_ticket.dispatch_ticket_kernels = null;

    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    {
        var enc = try cb.beginCompute();
        defer enc.end();

        // 1. Zeroed, zero-validated, and kernel-swapped tickets are refused at bind and specialized bind.
        CountingMock.resetCounts();
        try std.testing.expectError(Error.UnvalidatedDispatch, enc.bindPipeline(zero_ticket, pso_a));
        try std.testing.expectError(Error.UnvalidatedDispatch, enc.bindPipeline(zero_validated_ticket, pso_a));
        try std.testing.expectError(Error.UnvalidatedDispatch, enc.bindPipeline(swapped_ticket, pso_b));
        try std.testing.expectError(Error.UnvalidatedDispatch, enc.bindPipeline(nulled_ticket, pso_b));
        try std.testing.expectError(Error.UnvalidatedDispatch, enc.bindSpecializedPipeline(zero_ticket, pso_fc, &fc));
        try std.testing.expectError(Error.UnvalidatedDispatch, enc.bindSpecializedPipeline(zero_validated_ticket, pso_fc, &fc));
        try std.testing.expectError(Error.UnvalidatedDispatch, enc.bindSpecializedPipeline(swapped_ticket, pso_fc, &fc));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);

        // 2. Bind legitimately, then refuse zeroed / zero-validated / swapped tickets at launchThreadgroups and launchThreads.
        try enc.bindPipeline(valid_ticket, pso_a);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.set_kernel_calls);
        try std.testing.expectError(Error.UnvalidatedDispatch, enc.launchThreadgroups(zero_ticket, .{ 1, 1, 1 }, .{ 32, 1, 1 }));
        try std.testing.expectError(Error.UnvalidatedDispatch, enc.launchThreadgroups(zero_validated_ticket, .{ 1, 1, 1 }, .{ 32, 1, 1 }));
        try std.testing.expectError(Error.UnvalidatedDispatch, enc.launchThreadgroups(swapped_ticket, .{ 1, 1, 1 }, .{ 32, 1, 1 }));
        try std.testing.expectError(Error.UnvalidatedDispatch, enc.launchThreads(zero_ticket, .{ 32, 1, 1 }, .{ 32, 1, 1 }));
        try std.testing.expectError(Error.UnvalidatedDispatch, enc.launchThreads(zero_validated_ticket, .{ 32, 1, 1 }, .{ 32, 1, 1 }));
        try std.testing.expectError(Error.UnvalidatedDispatch, enc.launchThreads(swapped_ticket, .{ 32, 1, 1 }, .{ 32, 1, 1 }));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // Fresh compute encoder so replay starts with no cached `last_pso_raw` from step 2.
    var enc = try cb.beginCompute();
    defer enc.end();

    // 3. CmdBuilder.finish refuses zeroed, swapped, and wrong-kernel tickets, and accepts valid tickets.
    var graph = qs.ReplayGraph.init(std.testing.allocator);
    defer graph.deinit();
    {
        var c_bad0 = graph.beginCmd();
        try c_bad0.bindTensor(0, t0);
        try std.testing.expectError(Error.UnvalidatedDispatch, c_bad0.finish(zero_ticket, pso_a, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false));
        try std.testing.expectError(Error.UnvalidatedDispatch, c_bad0.finish(zero_validated_ticket, pso_a, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false));
        try std.testing.expectError(Error.UnvalidatedDispatch, c_bad0.finish(swapped_ticket, pso_b, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false));
        try std.testing.expectError(Error.UnvalidatedDispatch, c_bad0.finish(valid_ticket, pso_b, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false));
        try std.testing.expectEqual(@as(usize, 0), graph.cmdCount());

        var c_ok0 = graph.beginCmd();
        try c_ok0.bindTensor(0, t0);
        try c_ok0.finish(valid_ticket, pso_a, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false);
        var c_ok1 = graph.beginCmd();
        try c_ok1.bindTensor(0, t0);
        try c_ok1.finish(valid_ticket, pso_a2, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false);
        try std.testing.expectEqual(@as(usize, 2), graph.cmdCount());
    }
    CountingMock.resetCounts();
    BatchSpy.calls = 0;
    try graph.bakeReplayBatch();
    try std.testing.expect(graph.isBaked());
    try graph.replay(&enc, &.{});
    if (comptime !qs.verify_readonly.VERIFY_READONLY_INPUTS) {
        try std.testing.expectEqual(@as(usize, 1), BatchSpy.calls);
        try std.testing.expectEqual(@as(usize, 0), CountingMock.set_kernel_calls);
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    } else {
        // Under `-Dverify-readonly-inputs=true`, `ReplayGraph.replay` skips `encReplayBatch`
        // and executes every command through the per-command `bindPipeline` + `launch*` path.
        try std.testing.expectEqual(@as(usize, 0), BatchSpy.calls);
        try std.testing.expectEqual(@as(usize, 2), CountingMock.set_kernel_calls);
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
    }

    // 3b. B3 Seal invariant: `baked_cmds` is produced exclusively by `bakeReplayBatch` (no mutable
    //     accessor exists, even in tests) and EVERY writer of `cmds`, `bindings`, or `bytes_pool`
    //     immediately clears `baked_valid` so stale baked batches can never be replayed.
    comptime {
        if (@hasDecl(qs.ReplayGraph, "bakedCmdsMutForTest")) {
            @compileError("ReplayGraph must not expose mutable baked_cmds");
        }
    }
    {
        var sg = qs.ReplayGraph.init(std.testing.allocator);
        defer sg.deinit();
        const cap_raw: *anyopaque = @ptrFromInt(0x10000);
        const reloc_raw: *anyopaque = @ptrFromInt(0x20000);
        const t_cap = try qs.Tensor.initContiguous(cap_raw, 0, null, &.{4}, .float32);

        const seedOne = struct {
            fn run(g: *qs.ReplayGraph, ticket: op_contract.DispatchTicket, pso: qs.Pipeline, t: qs.Tensor) !void {
                var cb_s = g.beginCmd();
                try cb_s.bindTensor(0, t);
                try cb_s.finish(ticket, pso, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false);
                try g.bakeReplayBatch();
                try std.testing.expect(g.isBaked());
            }
        }.run;

        // Writer 1: appendRecordedBytes
        try seedOne(&sg, valid_ticket, pso_a, t_cap);
        _ = try sg.appendRecordedBytes(&.{ 1, 2, 3, 4 });
        try std.testing.expect(!sg.isBaked());

        // Writer 2: appendRecordedCmd
        try sg.bakeReplayBatch();
        try std.testing.expect(sg.isBaked());
        try sg.appendRecordedCmd(valid_ticket, pso_a, &.{}, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, 0, false, true);
        try std.testing.expect(!sg.isBaked());

        // Writer 3: CmdBuilder.bindBytes (even without finish)
        try sg.bakeReplayBatch();
        try std.testing.expect(sg.isBaked());
        {
            var cb_b = sg.beginCmd();
            try cb_b.bindBytes(0, &.{ 5, 6, 7, 8 });
            try std.testing.expect(!sg.isBaked());
            try cb_b.finish(valid_ticket, pso_a, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false);
        }

        // Writer 4: CmdBuilder.bindTensor / bindTensorReadOnly (even without finish)
        try sg.bakeReplayBatch();
        try std.testing.expect(sg.isBaked());
        {
            var cb_t = sg.beginCmd();
            try cb_t.bindTensorReadOnly(0, t_cap);
            try std.testing.expect(!sg.isBaked());
            try cb_t.finish(valid_ticket, pso_a, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false);
        }

        // Writer 5: CmdBuilder.bindPatchSlot / bindPatchSlotOffset (even without finish)
        try sg.bakeReplayBatch();
        try std.testing.expect(sg.isBaked());
        {
            var cb_p = sg.beginCmd();
            try cb_p.bindPatchSlot(0, 0);
            try std.testing.expect(!sg.isBaked());
            try cb_p.finish(valid_ticket, pso_a, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false);
        }

        // Writer 6: CmdBuilder.finish (zero-binding command)
        try sg.bakeReplayBatch();
        try std.testing.expect(sg.isBaked());
        {
            var cb_f = sg.beginCmd();
            try cb_f.finish(valid_ticket, pso_a, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false);
            try std.testing.expect(!sg.isBaked());
        }

        // Writer 7: convertAllocBindingsToPatch
        try sg.bakeReplayBatch();
        try std.testing.expect(sg.isBaked());
        const allocs_patch = [_]qs.replay.ArenaAlloc{.{ .old_off = 0, .size = 256 }};
        sg.convertAllocBindingsToPatch(cap_raw, &allocs_patch, 0, 1, .{ .raw = cap_raw, .host_ptr = null, .off = 0 });
        try std.testing.expect(!sg.isBaked());

        // Writer 8: relocateBufferBindings
        try seedOne(&sg, valid_ticket, pso_a, t_cap);
        sg.relocateBufferBindings(.{ .raw = cap_raw, .host_ptr = null, .off = 0 }, .{ .raw = reloc_raw, .host_ptr = null, .off = 0 });
        try std.testing.expect(!sg.isBaked());

        // Writer 9: scheduleConcurrentGraph
        try sg.bakeReplayBatch();
        try std.testing.expect(sg.isBaked());
        const sched_res = try sg.scheduleConcurrentGraph(&allocs_patch, cap_raw, 2, true);
        defer std.testing.allocator.free(sched_res.cmd_waves);
        try std.testing.expect(!sg.isBaked());

        // Writer 10: compactGraphArena
        var arena_dst: qs.Arena = .{
            .buf = .{
                .vt = dev.vt,
                .raw = reloc_raw,
                .ptr = null,
                .len = 4096,
                .domain = .unified_shared,
            },
        };
        try seedOne(&sg, valid_ticket, pso_a, t_cap);
        var allocs_cmp = [_]qs.replay.ArenaAlloc{.{ .old_off = 0, .size = 256 }};
        const waves = try std.testing.allocator.alloc(u32, sg.cmdCount());
        defer std.testing.allocator.free(waves);
        @memset(waves, 0);
        _ = try sg.compactGraphArena(&.{}, &allocs_cmp, waves, cap_raw, &arena_dst);
        try std.testing.expect(!sg.isBaked());

        // Writer 11: invalidateBaked
        try sg.bakeReplayBatch();
        try std.testing.expect(sg.isBaked());
        sg.invalidateBaked();
        try std.testing.expect(!sg.isBaked());

        // Writer 12: bindingsMutForTest
        try sg.bakeReplayBatch();
        try std.testing.expect(sg.isBaked());
        _ = sg.bindingsMutForTest();
        try std.testing.expect(!sg.isBaked());

        // Writer 13: clear
        try sg.bakeReplayBatch();
        try std.testing.expect(sg.isBaked());
        sg.clear();
        try std.testing.expect(!sg.isBaked());
    }

    // 3c. B2 positive test: `setTestEncoderHooksForTest` installs custom mock encoder hooks
    //     in test builds without exposing `RawEncoderVTable` in the public API.
    {
        const HookProbe = struct {
            var set_kernel_seen: usize = 0;
            var launch_seen: usize = 0;
            fn onSetKernel(_: *anyopaque, _: *anyopaque) void {
                set_kernel_seen += 1;
            }
            fn onLaunch(_: *anyopaque, _: [3]u32, _: [3]u32) void {
                launch_seen += 1;
            }
        };
        HookProbe.set_kernel_seen = 0;
        HookProbe.launch_seen = 0;
        var test_vt = vt;
        hal.setTestEncoderHooksForTest(&test_vt, .{
            .encSetKernel = HookProbe.onSetKernel,
            .encLaunchBlocks = HookProbe.onLaunch,
            .encLaunchThreads = HookProbe.onLaunch,
        });
        const probe_dev = qs.Device{
            .vt = &test_vt,
            .raw = dev.raw,
            .info = dev.info,
            .env = dev.env,
        };
        const probe_pso = try probe_dev.compileKernel(.msl, "", "k1747_allowed", .precise);
        const probe_stream: qs.Stream = .{ .vt = &test_vt, .raw = @ptrFromInt(0x2000) };
        var probe_cb = try qs.CommandBuffer.begin(probe_stream, false);
        defer probe_cb.release();
        var probe_enc = try probe_cb.beginCompute();
        defer probe_enc.end();
        try probe_enc.bindPipeline(valid_ticket, probe_pso);
        try probe_enc.launchThreadgroups(valid_ticket, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        try std.testing.expectEqual(@as(usize, 1), HookProbe.set_kernel_seen);
        try std.testing.expectEqual(@as(usize, 1), HookProbe.launch_seen);

        // `setNoopEncoderHooks` binds static no-op hooks for non-test dry-run mocks (e.g. AOT capture).
        hal.setNoopEncoderHooks(&test_vt);
        try std.testing.expect(!test_vt.hasReplayBatch());
        var noop_cb = try qs.CommandBuffer.begin(probe_stream, false);
        defer noop_cb.release();
        var noop_enc = try noop_cb.beginCompute();
        defer noop_enc.end();
        try noop_enc.bindPipeline(valid_ticket, probe_pso);
        try noop_enc.launchThreadgroups(valid_ticket, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        try std.testing.expectEqual(@as(usize, 1), HookProbe.set_kernel_seen);
        try std.testing.expectEqual(@as(usize, 1), HookProbe.launch_seen);
    }

    // 4. ReplayGraph seals cmds/baked_cmds/baked_valid behind opaque state so external code
    //    cannot append unvalidated commands, read back exempt tickets, or tamper baked commands.
    comptime {
        if (@hasField(qs.ReplayGraph, "cmds") or
            @hasField(qs.ReplayGraph, "baked_cmds") or
            @hasField(qs.ReplayGraph, "baked_valid") or
            @hasField(qs.ReplayGraph, "bindings"))
        {
            @compileError("ReplayGraph must not expose mutable cmds/baked_cmds/baked_valid/bindings");
        }
        if (@hasField(qs.replay.CmdSummary, "ticket")) {
            @compileError("CmdSummary must not expose DispatchTicket");
        }
    }
    try std.testing.expectError(Error.UnvalidatedDispatch, graph.appendRecordedCmd(
        zero_ticket,
        pso_a,
        &.{},
        .{ 1, 1, 1 },
        .{ 32, 1, 1 },
        0,
        0,
        false,
        true,
    ));
    try std.testing.expectError(Error.UnvalidatedDispatch, graph.appendRecordedCmd(
        swapped_ticket,
        pso_b,
        &.{},
        .{ 1, 1, 1 },
        .{ 32, 1, 1 },
        0,
        0,
        false,
        true,
    ));
    try std.testing.expectError(Error.UnvalidatedDispatch, graph.appendRecordedCmd(
        valid_ticket,
        pso_b,
        &.{},
        .{ 1, 1, 1 },
        .{ 32, 1, 1 },
        0,
        0,
        false,
        true,
    ));
    try std.testing.expectEqual(@as(usize, 2), graph.cmdCount());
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

    var enc_vt = CountingMock.default_raw_enc_vt;
    enc_vt.encReplayBatch = BatchSpy.replayBatch;
    const vt = CountingMock.makeVTableWithEnc(.metal, enc_vt.erase());
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };

    const pso_normal = try dev.compileKernel(.msl, "", "replay_k0", .precise);
    const kv_names = [_][:0]const u8{
        "qs_fus__llm_kv_cow_copy_bf16",
        "qs_fus__llm_paged_kv_append_bf16",
        "qs_fus__llm_rope_paged_kv_bf16",
        "qs_fus__llm_paged_gqa_attn_bf16",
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
        const tt = op_contract.mintTestTicket();
        var c0 = graph.beginCmd();
        try c0.bindTensor(0, t0);
        try c0.finish(tt, pso_normal, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false);
        try std.testing.expect(!graph.isKvGraph());

        var c1 = graph.beginCmd();
        try c1.bindTensor(0, t0);
        try c1.finish(tt, pso_kv, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false);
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
        try std.testing.expect(graph.isBaked());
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

        // 4. Appending a KV command via appendRecordedCmd (without kv_capture) is still caught.
        var manual = qs.ReplayGraph.init(std.testing.allocator);
        defer manual.deinit();
        try manual.appendRecordedCmd(tt, pso_kv, &.{}, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, 0, false, true);
        try std.testing.expect(manual.isKvGraph());
        try std.testing.expectError(Error.UnsupportedOperation, manual.replay(&enc, &.{}));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // 5. Recorded via Encoder.attachRecorder: isKvGraph() is set and replay is refused with 0 dispatches.
        var recorded = qs.ReplayGraph.init(std.testing.allocator);
        defer recorded.deinit();
        var cap_enc: qs.Encoder = .{ .vt = &vt, .raw = null };
        try cap_enc.attachRecorder(&recorded);
        const rtick = op_contract.mintTestTicket();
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
        try c2.finish(tt, pso_normal, .{ 1, 1, 1 }, .{ 32, 1, 1 }, true, false);
        try std.testing.expect(!graph.isKvGraph());
        CountingMock.resetCounts();
        try graph.replay(&enc, &.{});
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
    }
}
