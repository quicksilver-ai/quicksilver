// SPDX-License-Identifier: Apache-2.0
//! Headless CPU tests of the MLX layer: custom kernels, the `mlx_*` C API, stock kernel routes, the order window and prewarm.
//! They make no Metal or GPU calls, so they run in headless CI.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const raw_enc = @import("raw_encoder_vtable");
const quickmlx = @import("quickmlx");
const ops_host = @import("quickgroup_ops_host");
const RawEncVt = raw_enc.Table(qs.Error, qs.backend.ReplayCmd, qs.backend.ReplayBind, qs.backend.ReplayPatchTensor);

test {
    _ = @import("op_contract_tests.zig");
}

// The mlx half of the getter mode check in the `metal_units` test of packages/quicksilver-core/tests.zig (#922 PR 1a / #1210 / #919 / #520 MM-2a):
// mlx getElemPso routes through `abi_caller` (`.mlx_stock`).
test "metal_units: mlx elemBundle compiles .mlx_stock and refuses an unknown entry (#520 MM-2a)" {
    try std.testing.expectEqual(
        qs.MathMode.mlx_stock,
        (try quickmlx.mlx.elemBundleForTest("qs_fus__elem_gather_mm_bf16")).math_mode,
    );
    try std.testing.expectEqual(
        qs.MathMode.mlx_stock,
        (try quickmlx.mlx.elemBundleForTest("qs_fus__elem_gather_qmm_affine_bf16")).math_mode,
    );
    try std.testing.expectError(error.FunctionNotFound, quickmlx.mlx.elemBundleForTest("qs_nonexistent_elem_entry"));
}

test "custom_kernel: MLX-compatible signature, shape_infos, attributes, and 31-slot guard" {
    const allocator = std.testing.allocator;
    const x = try qs.Tensor.initContiguous(null, 0, null, &.{ 4, 2048 }, .bfloat16);
    const meta = try qs.Tensor.initContiguous(null, 0, null, &.{4}, .int32);
    const y = try qs.Tensor.initContiguous(null, 0, null, &.{ 4, 2048 }, .bfloat16);

    const desc: quickmlx.custom_kernel.KernelDesc = .{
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

    var gen = try quickmlx.custom_kernel.generateSource(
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

test "mlx_compat: exact mlx-c enum values and optional struct ABI layout" {
    try std.testing.expectEqual(@as(c_int, 11), @backingInt(quickmlx.mlx.mlx_dtype.float64));
    try std.testing.expectEqual(@as(c_int, 12), @backingInt(quickmlx.mlx.mlx_dtype.bfloat16));
    try std.testing.expectEqual(@as(c_int, 13), @backingInt(quickmlx.mlx.mlx_dtype.complex64));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(quickmlx.mlx.mlx_optional_int));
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
            ._raw_enc_vt = (&RawEncVt{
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
            }).erase(),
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
        try std.testing.expect(quickmlx.mlx.slice_a_test.exerciseConstRingForTest(&ctx));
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
        try std.testing.expect(quickmlx.mlx.slice_a_test.exerciseConstRingForTest(&ctx));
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
        try std.testing.expect(quickmlx.mlx.slice_a_test.exerciseConstRingForTest(&ctx));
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
        try std.testing.expect(quickmlx.mlx.slice_a_test.exerciseConstRingForTest(&ctx));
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
        const wired_opt = try quickmlx.mlx.slice_a_test.exerciseRuntimeInitResidencyForTest(ctx);
        const wired = wired_opt orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(vt, wired.vt);
        try std.testing.expectEqual(STREAM_RAW, wired.raw);
    }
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
    var infos: [in_names.len]quickmlx.custom_kernel.ShapeInfo = undefined;
    quickmlx.custom_kernel.computeShapeInfosWithHeader("", src, &in_names, &infos);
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
    quickmlx.custom_kernel.computeShapeInfosWithHeader("", src_with_strides, &in_names, &infos);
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
    var gen = try quickmlx.custom_kernel.generateSource(std.testing.allocator, .{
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
    var minfos: [2]quickmlx.custom_kernel.ShapeInfo = undefined;
    quickmlx.custom_kernel.computeShapeInfosWithHeader("", macro_src, &macro_ins, &minfos);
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
    var einfos: [edge_ins.len]quickmlx.custom_kernel.ShapeInfo = undefined;
    quickmlx.custom_kernel.computeShapeInfosWithHeader(hdr_helper, edge_src, &edge_ins, &einfos);
    try std.testing.expect(einfos[0].has_shape); // A from header `#define` RHS continuation
    try std.testing.expect(einfos[1].has_shape); // B from multi-line `#if`
    try std.testing.expect(einfos[2].has_ndim); // C from `#ifdef MY_OP` (function-like macro)
    try std.testing.expect(einfos[3].has_shape); // D from `#ifdef METAL_FUNC` (PRELUDE_MSL)
    try std.testing.expect(einfos[4].has_strides); // E from `__METAL_VERSION__` (unknown builtin -> conservative)
    try std.testing.expect(einfos[5].has_ndim); // F after string containing `/*`
    try std.testing.expect(!einfos[6].has_shape); // Q in string literal ignored
    try std.testing.expect(!einfos[6].has_strides); // Q_strides in header helper ignored
}

test "#505: mlx.checkBinaryOpDType refuses bitwise and shift ops on float dtypes with InvalidDType" {
    const float_dts = [_]qs.DType{ .float32, .float16, .bfloat16 };
    const int_dts = [_]qs.DType{ .int32, .uint32, .int64, .uint64 };

    for (float_dts) |dt| {
        for (0..10) |op_usize| {
            try quickmlx.mlx.checkBinaryOpDType(@intCast(op_usize), dt);
        }
        for (10..15) |op_usize| {
            try std.testing.expectError(qs.Error.InvalidDType, quickmlx.mlx.checkBinaryOpDType(@intCast(op_usize), dt));
        }
    }
    for (int_dts) |dt| {
        for (0..15) |op_usize| {
            try quickmlx.mlx.checkBinaryOpDType(@intCast(op_usize), dt);
        }
    }
}

// Completeness invariant (#919 / #520 MM-2b): every `mlx_*`-reachable Metal PSO lookup site lives in
// one of six files (`ops.zig`, `mlx_nax_gemm.zig`, `mlx_nax_qmm.zig` and `mlx_nax_sdpa.zig` in `packages/quickgroup-ops-host/src`,
// `mlx_mxfp.zig` and `mlx.zig` in `packages/quickmlx/src`), and each `get*Pso` helper delegates to an
// exported `*Bundle` function that calls the single owner in `packages/quicksilver-core/backend/math_mode.zig`
// (`resolveMode` / `resolvePrimaryMode` / `resolveOrderMode` / `resolveFromOrder`).
// When adding a new `mlx_*`-reachable unit or `get*Pso` helper, add its `.mlx_stock` mode in
// `src/metal_units.zig`, route its `mlx_*` callers through `.mlx_abi`, and add a row to `sites`
// below so both native modes (in `.fast_lossless` and `.mlx`) and `.mlx_abi => .mlx_stock`
// stay pinned by `zig build qs-test`.
test "mlx_* binding sites: every mlx_* AOT binding site resolves via math_mode owner (#919, #520 MM-2b)" {
    const T = qs.types;
    const mu = catalog.metal_units;
    const Site = struct {
        name: []const u8,
        // [0] = (.native, .fast_lossless), [1] = (.native, .mlx),
        // [2] = (.mlx_abi, .fast_lossless), [3] = (.mlx_abi, .mlx)
        bundles: [4]qs.KernelBundle,
        native_fast: T.MathMode,
        native_mlx: T.MathMode,
    };
    var sites: [12]Site = undefined;
    var n: usize = 0;
    // Order-independent ops bundles (same native mode in .fast_lossless and .mlx).
    inline for (.{
        .{ "ops.getGroupOpsCopyPso", ops_host.ops.groupOpsCopyBundle, mu.primaryMode(.kg_ops_copy) },
        .{ "ops.getGroupOpsLayoutPso", ops_host.ops.groupOpsLayoutBundle, mu.primaryMode(.kg_ops_layout) },
        .{ "ops.getGroupOpsMatmulMlxPso", ops_host.ops.groupOpsMatmulMlxBundle, mu.primaryMode(.kg_ops_matmul_mlx) },
        .{ "ops.getGroupOpsSdpaPso", ops_host.ops.groupOpsSdpaBundle, mu.primaryMode(.kg_ops_sdpa) },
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
    // KGDAG-generated `ops_norm_reduce` units: primaryMode (`.mlx_safe`) under native, `.mlx_stock` under `mlx_abi`.
    try std.testing.expectError(qs.Error.FunctionNotFound, ops_host.ops.groupOpsNormReduceBundle("qs_nonexistent_fusion", .native));
    sites[n] = .{
        .name = "ops.getGroupOpsNormReducePso",
        .bundles = .{
            try ops_host.ops.groupOpsNormReduceBundle("qs_fus__ops_rms_norm_bf16", .native),
            try ops_host.ops.groupOpsNormReduceBundle("qs_fus__ops_rms_norm_bf16", .native),
            try ops_host.ops.groupOpsNormReduceBundle("qs_fus__ops_rms_norm_bf16", .mlx_abi),
            try ops_host.ops.groupOpsNormReduceBundle("qs_fus__ops_rms_norm_bf16", .mlx_abi),
        },
        .native_fast = mu.getFusion("qs_fus__ops_rms_norm_bf16").modes[0],
        .native_mlx = mu.getFusion("qs_fus__ops_rms_norm_bf16").modes[0],
    };
    n += 1;
    // MM-2b Site 1 (`ops_matmul`, KGDAG-generated): primaryMode (`.precise`) under both native orders.
    try std.testing.expectError(qs.Error.FunctionNotFound, ops_host.ops.groupOpsMatmulFastBundle("qs_nonexistent_fusion", .fast_lossless, .native));
    try std.testing.expectError(qs.Error.FunctionNotFound, ops_host.ops.naxOpBundle("qs_nonexistent_fusion", .fast_lossless, .native));
    try std.testing.expectError(qs.Error.FunctionNotFound, ops_host.mlx_nax_qmm.naxOpsBundle("qs_nonexistent_fusion", .fast_lossless, .native));
    sites[n] = .{
        .name = "ops.getGroupOpsMatmulFastPso",
        .bundles = .{
            try ops_host.ops.groupOpsMatmulFastBundle("qs_fus__ops_bf16_gemm_nt", .fast_lossless, .native),
            try ops_host.ops.groupOpsMatmulFastBundle("qs_fus__ops_bf16_gemm_nt", .mlx, .native),
            try ops_host.ops.groupOpsMatmulFastBundle("qs_fus__ops_bf16_gemm_nt", .fast_lossless, .mlx_abi),
            try ops_host.ops.groupOpsMatmulFastBundle("qs_fus__ops_bf16_gemm_nt", .mlx, .mlx_abi),
        },
        .native_fast = mu.getFusion("qs_fus__ops_bf16_gemm_nt").modes[0],
        .native_mlx = mu.getFusion("qs_fus__ops_bf16_gemm_nt").modes[0],
    };
    n += 1;
    // MM-2b Sites 2 & 6 (`nax_ops`, KGDAG-generated): primaryMode (`.mlx_safe`) under both native orders.
    sites[n] = .{
        .name = "ops.getNaxOpPso",
        .bundles = .{
            try ops_host.ops.naxOpBundle("qs_fus__nax_bf16_gemm_nt_nax", .fast_lossless, .native),
            try ops_host.ops.naxOpBundle("qs_fus__nax_bf16_gemm_nt_nax", .mlx, .native),
            try ops_host.ops.naxOpBundle("qs_fus__nax_bf16_gemm_nt_nax", .fast_lossless, .mlx_abi),
            try ops_host.ops.naxOpBundle("qs_fus__nax_bf16_gemm_nt_nax", .mlx, .mlx_abi),
        },
        .native_fast = mu.getFusion("qs_fus__nax_bf16_gemm_nt_nax").modes[0],
        .native_mlx = mu.getFusion("qs_fus__nax_bf16_gemm_nt_nax").modes[0],
    };
    n += 1;
    sites[n] = .{
        .name = "mlx_nax_qmm.getNaxOpsPso",
        .bundles = .{
            try ops_host.mlx_nax_qmm.naxOpsBundle("qs_fus__nax_q4_g64_mlx_qmv_nax_bf16", .fast_lossless, .native),
            try ops_host.mlx_nax_qmm.naxOpsBundle("qs_fus__nax_q4_g64_mlx_qmv_nax_bf16", .mlx, .native),
            try ops_host.mlx_nax_qmm.naxOpsBundle("qs_fus__nax_q4_g64_mlx_qmv_nax_bf16", .fast_lossless, .mlx_abi),
            try ops_host.mlx_nax_qmm.naxOpsBundle("qs_fus__nax_q4_g64_mlx_qmv_nax_bf16", .mlx, .mlx_abi),
        },
        .native_fast = mu.getFusion("qs_fus__nax_q4_g64_mlx_qmv_nax_bf16").modes[0],
        .native_mlx = mu.getFusion("qs_fus__nax_q4_g64_mlx_qmv_nax_bf16").modes[0],
    };
    n += 1;
    // MM-2b Site 5 compiles declared primaryMode under both native orders;
    // Site 7 (`qs_mlx_nax_sdpa`) stays `.fast` under native `.fast_lossless` (#520 D5 exception).
    inline for (.{
        .{ "mlx_nax_qmm.getPso", ops_host.mlx_nax_qmm.bundle, mu.primaryMode(.qs_mlx_nax_qmm), mu.primaryMode(.qs_mlx_nax_qmm) },
        .{ "mlx_nax_sdpa.getPso", ops_host.mlx_nax_sdpa.bundle, T.MathMode.fast, mu.primaryMode(.qs_mlx_nax_sdpa) },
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
            ops_host.mlx_nax_gemm.bundle(ops_host.mlx_nax_gemm.THIN_SOURCE, "k", .fast_lossless, .native),
            ops_host.mlx_nax_gemm.bundle(ops_host.mlx_nax_gemm.THIN_SOURCE, "k", .mlx, .native),
            ops_host.mlx_nax_gemm.bundle(ops_host.mlx_nax_gemm.THIN_SOURCE, "k", .fast_lossless, .mlx_abi),
            ops_host.mlx_nax_gemm.bundle(ops_host.mlx_nax_gemm.THIN_SOURCE, "k", .mlx, .mlx_abi),
        },
        .native_fast = mu.primaryMode(.qs_mlx_nax_gemm_thin),
        .native_mlx = mu.primaryMode(.qs_mlx_nax_gemm_thin),
    };
    n += 1;
    // Cover live quickgroup-elem unit (.mlx_safe).
    sites[n] = .{
        .name = "mlx.getElemPso (mlx_safe unit)",
        .bundles = .{
            try quickmlx.mlx.elemBundle("qs_fus__elem_gather_mm_bf16", .fast_lossless, .native),
            try quickmlx.mlx.elemBundle("qs_fus__elem_gather_mm_bf16", .mlx, .native),
            try quickmlx.mlx.elemBundle("qs_fus__elem_gather_mm_bf16", .fast_lossless, .mlx_abi),
            try quickmlx.mlx.elemBundle("qs_fus__elem_gather_mm_bf16", .mlx, .mlx_abi),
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
    try std.testing.expectError(error.FunctionNotFound, quickmlx.mlx.elemBundle("qs_no_such_kernel", .mlx, .mlx_abi));
    try std.testing.expectEqual(T.MathCaller.mlx_abi, quickmlx.mlx.abi_caller);
    try std.testing.expectEqual(T.MathOrder.mlx, quickmlx.mlx.abi_order);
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

    var nax_dev = ctx.dev;
    nax_dev.info.matrix_accel = .apple_nax;

    // 1. Activate process-wide `MathOrder.mlx`: native `ops_host.ops` and `mlx_*` helper calls must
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
    try ops_host.ops.cast(ctx.dev, &ctx.pipelines, &enc, x, y_f32);
    try ops_host.ops.mlx_abi.embedTake(ctx.dev, &ctx.pipelines, &enc, x, ids_i32, y);
    // Site 2: ops.getGroupOpsLayoutPso
    try ops_host.ops.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, x, x, y, .add);
    try ops_host.ops.mlx_abi.elemwiseBf16(ctx.dev, &ctx.pipelines, &enc, x, x, y, .add);
    // Site 3: ops.getGroupOpsNormReducePso
    try ops_host.ops.rmsNorm(ctx.dev, &ctx.pipelines, &enc, x, w, y, 1e-6, active_order);
    try ops_host.ops.mlx_abi.softmaxAxisPrecise(ctx.dev, &ctx.pipelines, &enc, x, y, 1, false, quickmlx.mlx.abi_order);
    // Site 4: ops.getGroupOpsMatmulMlxPso
    try ops_host.ops.bf16DotProductMlx(ctx.dev, &ctx.pipelines, &enc, vec_a, vec_b, dot_out, 64);
    try ops_host.ops.mlx_abi.bf16DotProductMlx(ctx.dev, &ctx.pipelines, &enc, vec_a, vec_b, dot_out, 64);
    // Site 5 (MM-2b Site 1): ops.getGroupOpsMatmulFastPso (both native orders share .precise; mlx_abi -> .mlx_stock)
    const p_mm_fast = try ops_host.ops.getGroupOpsMatmulFastPsoForTest(ctx.dev, &ctx.pipelines, "qs_fus__ops_bf16_gemm_nt", .fast_lossless);
    const p_mm_mlx = try ops_host.ops.getGroupOpsMatmulFastPsoForTest(ctx.dev, &ctx.pipelines, "qs_fus__ops_bf16_gemm_nt", active_order);
    try std.testing.expectEqual(qs.MathMode.precise, p_mm_fast.math_mode);
    try std.testing.expectEqual(p_mm_fast.raw, p_mm_mlx.raw);
    try ops_host.ops.mlx_abi.matmul(ctx.dev, &ctx.pipelines, &enc, mm_a, mm_b, mm_c, true, .fast_lossless);
    // Site 6: ops.getGroupOpsSdpaPso (native) + mlx_sdpa_stock (Stock MLX ABI)
    try ops_host.ops.sdpa(ctx.dev, &ctx.pipelines, &enc, q_dec, k_dec, v_dec, o_dec, 0.125, false, 0, active_order);
    try ops_host.mlx_sdpa_stock.dispatchFused(ctx.dev, &ctx.pipelines, &enc, .{ .vector_1pass = .{ .csl = false } }, q_dec, k_dec, v_dec, o_dec, 0.125, .{});
    // Site 7 (MM-2b Site 2): ops.getNaxOpPso (both native orders share .mlx_safe; mlx_abi -> .mlx_stock)
    const p_nax_fast = try ops_host.ops.getNaxOpPsoForTest(ctx.dev, &ctx.pipelines, "qs_fus__nax_bf16_gemm_nt_nax", .fast_lossless);
    const p_nax_mlx = try ops_host.ops.getNaxOpPsoForTest(ctx.dev, &ctx.pipelines, "qs_fus__nax_bf16_gemm_nt_nax", active_order);
    try std.testing.expectEqual(qs.MathMode.mlx_safe, p_nax_fast.math_mode);
    try std.testing.expectEqual(p_nax_fast.raw, p_nax_mlx.raw);
    _ = try ops_host.ops.mlx_abi.getNaxOpPsoForTest(ctx.dev, &ctx.pipelines, "qs_fus__nax_bf16_gemm_nt_nax", quickmlx.mlx.abi_order);
    // Site 9 (MM-2b Site 4): mlx_nax_gemm.getPsoFrom (both native orders share .precise; mlx_abi -> .mlx_stock)
    const p_gemm_fast = try ops_host.mlx_nax_gemm.getThinPsoForTest(nax_dev, &ctx.pipelines, "qs_mlx_nax_bf16_gemm_nt_thin", .fast_lossless);
    const p_gemm_mlx = try ops_host.mlx_nax_gemm.getThinPsoForTest(nax_dev, &ctx.pipelines, "qs_mlx_nax_bf16_gemm_nt_thin", active_order);
    try std.testing.expectEqual(qs.MathMode.precise, p_gemm_fast.math_mode);
    try std.testing.expectEqual(p_gemm_fast.raw, p_gemm_mlx.raw);
    try ops_host.mlx_nax_gemm.mlx_abi.bf16GemmMlxNax(nax_dev, &ctx.pipelines, &enc, mm_a, mm_b, mm_c, null, true, quickmlx.mlx.abi_order);
    // Site 10 (MM-2b Site 5): mlx_nax_qmm.getPso (both native orders share .precise; mlx_abi -> .mlx_stock)
    const p_qmm_fast = try ops_host.mlx_nax_qmm.getPsoForTest(nax_dev, &ctx.pipelines, "qs_q4_g64_mlx_qmv_general_bf16", .fast_lossless);
    const p_qmm_mlx = try ops_host.mlx_nax_qmm.getPsoForTest(nax_dev, &ctx.pipelines, "qs_q4_g64_mlx_qmv_general_bf16", active_order);
    try std.testing.expectEqual(qs.MathMode.precise, p_qmm_fast.math_mode);
    try std.testing.expectEqual(p_qmm_fast.raw, p_qmm_mlx.raw);
    _ = try ops_host.mlx_nax_qmm.getPsoWithCallerForTest(nax_dev, &ctx.pipelines, "qs_q4_g64_mlx_qmv_general_bf16", quickmlx.mlx.abi_order, .mlx_abi);
    // Site 11 (MM-2b Site 6): mlx_nax_qmm.getNaxOpsPso (both native orders share .mlx_safe; mlx_abi -> .mlx_stock)
    const p_qmm_ops_fast = try ops_host.mlx_nax_qmm.getNaxOpsPsoForTest(nax_dev, &ctx.pipelines, "qs_fus__nax_q4_g64_mlx_qmv_nax_bf16", .fast_lossless);
    const p_qmm_ops_mlx = try ops_host.mlx_nax_qmm.getNaxOpsPsoForTest(nax_dev, &ctx.pipelines, "qs_fus__nax_q4_g64_mlx_qmv_nax_bf16", active_order);
    try std.testing.expectEqual(qs.MathMode.mlx_safe, p_qmm_ops_fast.math_mode);
    try std.testing.expectEqual(p_qmm_ops_fast.raw, p_qmm_ops_mlx.raw);
    _ = try ops_host.mlx_nax_qmm.getNaxOpsPsoWithCallerForTest(nax_dev, &ctx.pipelines, "qs_fus__nax_q4_g64_mlx_qmv_nax_bf16", quickmlx.mlx.abi_order, .mlx_abi);
    // Site 12 (MM-2b Site 7): mlx_nax_sdpa.getPso (stays .fast/.precise per D5 exception)
    _ = try ops_host.mlx_nax_sdpa.getPsoForTest(nax_dev, &ctx.pipelines, "qs_mlx_nax_sdpa_d64_bf16", .fast_lossless);
    _ = try ops_host.mlx_nax_sdpa.getPsoForTest(nax_dev, &ctx.pipelines, "qs_mlx_nax_sdpa_d64_bf16", active_order);
    try ops_host.mlx_nax_sdpa.mlx_abi.fullSdpaMlxNax(nax_dev, &ctx.pipelines, &enc, q_pre, k_pre, v_pre, o_pre, 0.125, false, quickmlx.mlx.abi_order);
    // Site 13: mlx.getElemPso (live quickgroup-elem unit), also checked under .fast_lossless
    qs.setMathOrder(.fast_lossless);
    try std.testing.expectEqual(qs.MathOrder.fast_lossless, try qs.defaultOrder());
    _ = try quickmlx.mlx.getElemPsoForTest(ctx.dev, &ctx.pipelines, "qs_fus__elem_gather_mm_bf16");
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

test "mlx_compat: qs_mlx_set_stream_cb_dispatches pre-init returns default 48 without persisting" {
    // Headless unit test binary has not initialized `g_rt`.
    const prev1 = quickmlx.mlx.setStreamCbDispatches(128);
    const prev2 = quickmlx.mlx.setStreamCbDispatches(256);
    try std.testing.expectEqual(@as(u32, 48), prev1);
    try std.testing.expectEqual(@as(u32, 48), prev2);
    try std.testing.expectError(qs.Error.BackendUnavailable, quickmlx.mlx.qs_mlx_set_stream_cb_dispatches(128));
}

/// Backend stand-in for the order window tests: logs what reaches the encoder.
const WindowLog = struct {
    const wave = qs.wave_engine;
    const Window = quickmlx.mlx.order_window.Window;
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
    enc_vt: RawEncVt = undefined,
    engine: wave.WaveEngine = .{ .enabled = true },
    window: Window = undefined,
    enc: qs.Encoder = undefined,

    fn start(self: *WindowLog, cap: usize) void {
        log = .empty;
        self.enc_vt = .{
            .encSetKernel = setKernel,
            .encSetBuffer = setBuffer,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = setBytes,
            .encSetSharedMem = setSharedMem,
            .encBarrier = barrier,
            .encLaunchBlocks = launch,
            .encLaunchThreads = launch,
            .encEnd = end,
        };
        self.vt._raw_enc_vt = self.enc_vt.erase();
        self.window.init(&self.vt, &self.engine, cap);
        self.enc.raw = &raw;
        self.enc.vt = &self.vt;
        self.window.open(&self.enc);
    }
    fn encOps(self: *const WindowLog) *const RawEncVt {
        return RawEncVt.unwrap(self.enc.vt._raw_enc_vt);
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
        self.encOps().encSetKernel(&raw, @ptrFromInt(id));
        for (bound, 0..) |b, slot| self.encOps().encSetBuffer(&raw, @ptrFromInt(b), 0, @intCast(slot));
        const v: u8 = @truncate(id); // gone after this call: the window must have copied it
        self.encOps().encSetBytes(&raw, &v, 1, 9);
        self.encOps().encLaunchThreads(&raw, .{ 1, 1, 1 }, .{ 1, 1, 1 });
    }
    fn close(self: *WindowLog) void {
        self.encOps().encEnd(&raw);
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
            if (rnd.uintLessThan(u8, 12) == 0) for (0..150) |_| t.encOps().encLaunchThreads(&L.raw, .{ 1, 1, 1 }, .{ 1, 1, 1 });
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
    const ow = quickmlx.mlx.order_window;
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
    const ow = quickmlx.mlx.order_window;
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
    t.encOps().encSetKernel(&L.raw, @ptrFromInt(9));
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
    try std.testing.expect(quickmlx.mlx.order_window.forEncoder(&off.enc) == null);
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
            0 => t.encOps().encLaunchThreads(&L.raw, .{ 1, 1, 1 }, .{ 1, 1, 1 }),
            1 => t.encOps().encSetBytes(&L.raw, &big, big.len, 1),
            else => t.encOps().encSetBuffer(&L.raw, @ptrFromInt(16 * (i + 500)), 0, 1),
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
    t.encOps().encSetSharedMem(&L.raw, 128, 3);
    t.op(2, &.{L.w(32)}, &.{});
    t.window.beginDirect(&t.enc);
    try std.testing.expect(t.enc.vt == &t.vt);
    const want = [_]L.Event{ .{ .kernel = 1 }, .{ .bytes = 1 }, .launch, .{ .tgmem = 128 }, .{ .tgmem = 0 }, .{ .kernel = 2 }, .{ .bytes = 2 }, .launch };
    try std.testing.expectEqualDeep(@as([]const L.Event, &want), L.log.items);
    t.enc.bound_tgmem_mask = 0;
    t.window.endDirect(&t.enc);
    try std.testing.expect(quickmlx.mlx.order_window.forEncoder(&t.enc) == &t.window);
    t.close();
}

test "custom_kernel: CbC reflection encoder invariants (written_slots OR, null refusal, inline refusal) (#875)" {
    const ck = quickmlx.custom_kernel;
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
        try std.testing.expectEqual(@as(usize, 0), graph.cmdCount());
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
        try std.testing.expectEqual(@as(usize, 4), graph.bindingCount());
        try std.testing.expect(graph.bindingAt(0).?.is_write);
        try std.testing.expect(graph.bindingAt(1).?.is_write);
        try std.testing.expect(!graph.bindingAt(2).?.is_write);
        try std.testing.expect(graph.bindingAt(3).?.is_write);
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

test "stock_route.routeMatmul matches stock MLX 0.33.0 NAX and non-NAX rules (#579)" {
    const sr = quickmlx.mlx.stock_route;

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
                            .fused => |p| try std.testing.expectEqual(.metal3_2, catalog.metal_units.get(p.unit).metal_std),
                            .splitk => |p| {
                                try std.testing.expectEqual(.metal3_2, catalog.metal_units.get(p.unit).metal_std);
                                try std.testing.expectEqual(.metal3_2, catalog.metal_units.get(p.accum_unit).metal_std);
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
    const sr = quickmlx.mlx.stock_route;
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
        call.gpu_cores = ops_host.mlx_nax_qmm.gpuCoreCountFromInfo(info);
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
            .stock => |pl| try std.testing.expectEqual(.metal3_2, catalog.metal_units.get(pl.unit).metal_std),
            .unavailable => {},
        }
    };
    try std.testing.expectEqual(.metal3_2, catalog.metal_units.get(sr.SPLITK_ACCUM_UNIT).metal_std);

    // Invalid/unsupported calls fail closed as .unavailable; valid bf16 calls across all group sizes,
    // bit widths, and transpose modes now route through stock_route.zig.
    var calls: [3]sr.QmmCall = @splat(base);
    calls[0].m = 0;
    calls[1].group_size = 16;
    calls[2].bits = 7;
    for (calls) |call| try std.testing.expect(sr.routeQmm(call) == .unavailable);
}

test "stock_route (#1360): bf16 4-bit and 2-bit single-row decode + 1-to-1 MLX decision/mapping split" {
    const sr = quickmlx.mlx.stock_route;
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
        try std.testing.expectEqual(catalog.metal_units.UnitId.kg_gather_quantized_qmv_bf16, p.unit);
        try std.testing.expectEqual(catalog.metal_units.MetalStd.metal3_2, catalog.metal_units.get(p.unit).metal_std);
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
            try std.testing.expectEqual(catalog.metal_units.MetalStd.metal3_2, catalog.metal_units.get(p32.unit).metal_std);

            var c_n96 = base;
            c_n96.bits = bits;
            c_n96.m = 64;
            c_n96.n = 96;
            c_n96.k = 2048;
            const ch96 = sr.chooseQmm(c_n96);
            try std.testing.expectEqual(sr.MlxQmmChoice{ .qmm_t_splitk = .{ .split_k = 32, .aligned_n = true } }, ch96);
            const p96 = sr.mapQmmChoice(c_n96, ch96).stock;
            try std.testing.expectEqual(@as(u32, 32), p96.split_k);
            try std.testing.expectEqual(catalog.metal_units.MetalStd.metal3_2, catalog.metal_units.get(p96.unit).metal_std);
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
        try std.testing.expectEqual(catalog.metal_units.UnitId.kg_ops_mlx_all_quantized_nax, p_int_sk.unit);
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
            try std.testing.expectEqual(catalog.metal_units.UnitId.kg_gather_quantized_qmv_bf16, pt.unit);

            var c_n = base;
            c_n.group_size = gs;
            c_n.bits = bits;
            c_n.transpose = false;
            c_n.m = 8;
            c_n.n = 128;
            c_n.k = 128;
            try std.testing.expectEqual(sr.MlxQmmChoice.qmm_n_nax, sr.chooseQmm(c_n));
            try std.testing.expectEqual(catalog.metal_units.UnitId.kg_gather_quantized_qmm_nax, sr.routeQmm(c_n).stock.unit);

            // Non-transposed qvm_splitk uses external mlx_sum_axis(axis=0) for bf16.
            c_n.m = 2;
            c_n.k = 1024;
            const p_qvm = sr.routeQmm(c_n).stock;
            try std.testing.expectEqual(@as(u32, 8), p_qvm.split_k);
            try std.testing.expect(p_qvm.isQvmSplitK());
            try std.testing.expectEqual(catalog.metal_units.UnitId.kg_gather_quantized_qmm, p_qvm.unit);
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
    const sr = quickmlx.mlx.stock_route;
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
        try std.testing.expectEqual(catalog.metal_units.MetalStd.metal3_2, catalog.metal_units.get(p.unit).metal_std);
        try std.testing.expectEqual(catalog.metal_units.MetalStd.metal3_2, catalog.metal_units.get(p.accum_unit).metal_std);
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
        try std.testing.expectEqual(catalog.metal_units.MetalStd.metal3_2, catalog.metal_units.get(p.unit).metal_std);
        try std.testing.expectEqual(catalog.metal_units.MetalStd.metal3_2, catalog.metal_units.get(p.accum_unit).metal_std);
    }
}

test "stock_route (#579): float16 affine quantized_matmul routes (NAX + non-NAX, transpose + non-transpose)" {
    const sr = quickmlx.mlx.stock_route;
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
        try std.testing.expectEqual(catalog.metal_units.UnitId.kg_gather_quantized_qmv_f16, p.unit);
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
        try std.testing.expectEqual(catalog.metal_units.UnitId.kg_gather_quantized_qmm_f16_nax, nax_b4.unit);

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
        try std.testing.expectEqual(catalog.metal_units.UnitId.kg_gather_quantized_qmm_f16, sk.accum_unit);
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
        try std.testing.expectEqual(catalog.metal_units.MetalStd.metal3_2, catalog.metal_units.get(p.unit).metal_std);
        try std.testing.expectEqual(catalog.metal_units.MetalStd.metal3_2, catalog.metal_units.get(p.accum_unit).metal_std);
    }
}

test "stock_gather_qmm: MLX 0.33.0's path, kernel name and grid for every kind of call" {
    const g = quickmlx.mlx.stock_gather_qmm;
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
        try std.testing.expectEqual(p.use_nax, catalog.metal_units.get(p.unit()).metal_std == .metal4_0);
    }
}

test "stock_route (#579): float32 AddMM routes (gemv_wide, gemv/gemv_t, steel fused/splitk NAX + non-NAX)" {
    const sr = quickmlx.mlx.stock_route;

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
        try std.testing.expectEqual(catalog.metal_units.MetalStd.metal3_2, catalog.metal_units.get(p.unit).metal_std);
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
            try std.testing.expectEqual(catalog.metal_units.MetalStd.metal3_2, catalog.metal_units.get(p.unit).metal_std);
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
                .fused => |p| try std.testing.expectEqual(catalog.metal_units.MetalStd.metal3_2, catalog.metal_units.get(p.unit).metal_std),
                .splitk => |p| {
                    try std.testing.expectEqual(catalog.metal_units.MetalStd.metal3_2, catalog.metal_units.get(p.unit).metal_std);
                    try std.testing.expectEqual(catalog.metal_units.MetalStd.metal3_2, catalog.metal_units.get(p.accum_unit).metal_std);
                },
                else => return error.UnexpectedRoute,
            }
        }
    }
}

test "stock_reduce (#1362): Stock MLX v0.33.0 reduction decision & kernel mapping contract" {
    const sr = quickmlx.mlx.stock_reduce;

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
    const st = quickmlx.mlx.stock_ternary;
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
    const st = quickmlx.mlx.stock_binary_two;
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
    const Case = struct { name: []const u8, dt: qs.DType, a: st.Operand, b: st.Operand, out: quickmlx.mlx.stock_binary.OutputLayoutFrom };
    for ([_]Case{
        .{ .name = "ss_DivModfloat32", .dt = .float32, .a = scalar, .b = scalar, .out = .a },
        .{ .name = "sv_DivModint8", .dt = .int8, .a = scalar, .b = perm, .out = .b },
        .{ .name = "vs_DivModuint16", .dt = .uint16, .a = perm, .b = scalar, .out = .a },
        .{ .name = "vv_DivModbfloat16", .dt = .bfloat16, .a = col, .b = col, .out = .a },
        .{ .name = "g2_DivModint64", .dt = .int64, .a = row, .b = col, .out = .row_contiguous },
    }) |c| {
        const d = st.decideDivMod(c.dt, &sh, c.a, c.b);
        try std.testing.expectEqualStrings(c.name, d.name.sliceZ());
        try std.testing.expectEqual(c.out, quickmlx.mlx.stock_binary.outputLayoutFrom(d.bopt));
    }
    const big = flags(&.{1}, 70001, true, true, true);
    try std.testing.expectEqualStrings("vvn_DivModfloat16", st.decideDivMod(.float16, &.{70001}, big, big).name.sliceZ());
    try std.testing.expectEqualStrings("vv_DivModuint64", st.decideDivMod(.uint64, &.{70001}, big, big).name.sliceZ());

    try std.testing.expectEqualStrings("block_logsumexp_float16", quickmlx.mlx.stock_logsumexp.kernelName(.float16, 4096).sliceZ());
    try std.testing.expectEqualStrings("looped_logsumexp_bfloat16", quickmlx.mlx.stock_logsumexp.kernelName(.bfloat16, 4097).sliceZ());
    try std.testing.expectEqualStrings("searchsorted_bool__right", quickmlx.mlx.stock_searchsorted.kernelName(.bool_, true).sliceZ());
    try std.testing.expectEqualStrings("cross_entropy_float32", quickmlx.mlx.stock_cross_entropy.kernelName(.float32).sliceZ());
    try std.testing.expectEqualStrings("arangeuint8", quickmlx.mlx.stock_arange.kernelName(.uint8).sliceZ());
    try std.testing.expectEqualStrings("rbits", quickmlx.mlx.stock_random.kernelName(false));
}

test "stock_kernel (#1369): collapse, 2-D grids and row slices match MLX 0.33.0" {
    const sk = quickmlx.mlx.stock_kernel;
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

    // Every slice starts at a multiple of 16 rows, so its byte offset keeps the alignment stock gives it.
    for ([_]u32{ 32, 64, 1024 }) |group| {
        const n_rows: u64 = 3 * ((1 << 32) / @as(u64, group)) + 5;
        var slices: sk.RowSlices = .{ .n_rows = n_rows, .group_size = group };
        var next: u64 = 0;
        var n: usize = 0;
        while (slices.next()) |s| : (n += 1) {
            try std.testing.expectEqual(next, s.start);
            try std.testing.expectEqual(@as(u64, 0), s.start % 16);
            try std.testing.expect(@as(u64, s.rows) * group <= std.math.maxInt(u32));
            next += s.rows;
        }
        try std.testing.expectEqual(n_rows, next);
        try std.testing.expectEqual(@as(usize, 4), n);
    }
}

test "stock_binary (#1362): routing contract matches Stock MLX v0.33.0" {
    const sb = quickmlx.mlx.stock_binary;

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
        const g = quickmlx.mlx.computeUnaryV2Grid(&shape, &strides, 1) orelse return error.ExpectedGrid;
        try std.testing.expectEqual(@as(u64, 65537) * 32769, @as(u64, g[0]) * @as(u64, g[1]));
    }
    {
        // total = 65536 * 65537 = 4,295,032,832 (> u32::MAX): factors into (65537, 65536).
        const shape = [_]i32{ 65536, 65537 };
        const strides = [_]i64{ 65537, 1 };
        const g = quickmlx.mlx.computeUnaryV2Grid(&shape, &strides, 1) orelse return error.ExpectedGrid;
        try std.testing.expectEqual(@as(u32, 65537), g[0]);
        try std.testing.expectEqual(@as(u32, 65536), g[1]);
    }
    {
        // Unfactorizable into (u32, u32) -> must refuse cleanly with null.
        const shape = [_]i32{ std.math.maxInt(i32), std.math.maxInt(i32), 3 };
        const strides = [_]i64{ 3 * @as(i64, std.math.maxInt(i32)), 3, 1 };
        try std.testing.expectEqual(@as(?[2]u32, null), quickmlx.mlx.computeUnaryV2Grid(&shape, &strides, 1));
    }
    {
        // N=4 with non-divisible dims (65537 x 65537): unary_v2 bounds-checks N > 1, so grid covers >= total.
        const shape = [_]i32{ 65537, 65537 };
        const strides = [_]i64{ 65537, 1 };
        const g = quickmlx.mlx.computeUnaryV2Grid(&shape, &strides, 4) orelse return error.ExpectedGrid;
        const total: u64 = @as(u64, 65537) * 65537;
        try std.testing.expect(@as(u64, g[0]) * @as(u64, g[1]) * 4 >= total);
    }
}

test "stock_route.routeMatmul follows MLX 0.33.0's rules for float16 and bfloat16 (#1369)" {
    const sr = quickmlx.mlx.stock_route;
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
    const B = quickmlx.mlx.stock_route.BatchDims;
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
    const ss = quickmlx.mlx.stock_sort;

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
    const sc = quickmlx.mlx.stock_copy;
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
        const p67 = try quickmlx.mlx.chooseStockRmsNorm(.float16, 67, 1024);
        try std.testing.expectEqualStrings("rmsfloat16", p67.kernel);
        try std.testing.expectEqual(@as(u32, 32), p67.tg_size);

        const p129 = try quickmlx.mlx.chooseStockRmsNorm(.bfloat16, 129, 1024);
        try std.testing.expectEqualStrings("rmsbfloat16", p129.kernel);
        try std.testing.expectEqual(@as(u32, 64), p129.tg_size);

        const p4096 = try quickmlx.mlx.chooseStockRmsNorm(.float32, 4096, 1024);
        try std.testing.expectEqualStrings("rmsfloat32", p4096.kernel);
        try std.testing.expectEqual(@as(u32, 1024), p4096.tg_size);

        const p4097 = try quickmlx.mlx.chooseStockRmsNorm(.float16, 4097, 1024);
        try std.testing.expectEqualStrings("rms_loopedfloat16", p4097.kernel);
        try std.testing.expectEqual(@as(u32, 1024), p4097.tg_size);

        const p8192 = try quickmlx.mlx.chooseStockRmsNorm(.bfloat16, 8192, 512);
        try std.testing.expectEqualStrings("rms_loopedbfloat16", p8192.kernel);
        try std.testing.expectEqual(@as(u32, 512), p8192.tg_size);

        try std.testing.expectError(qs.Error.InvalidShape, quickmlx.mlx.chooseStockRmsNorm(.float32, 4096, 512));
        try std.testing.expectError(qs.Error.InvalidShape, quickmlx.mlx.chooseStockRmsNorm(.float32, 0, 1024));
        try std.testing.expectError(qs.Error.InvalidDType, quickmlx.mlx.chooseStockRmsNorm(.int32, 64, 1024));
    }

    // LayerNorm: N_READS=8 (single-row), looped_limit=6656, SIMD=32.
    {
        const p37 = try quickmlx.mlx.chooseStockLayerNorm(.float16, 37, 1024);
        try std.testing.expectEqualStrings("layer_normfloat16", p37.kernel);
        try std.testing.expectEqual(@as(u32, 32), p37.tg_size);

        const p257 = try quickmlx.mlx.chooseStockLayerNorm(.bfloat16, 257, 1024);
        try std.testing.expectEqualStrings("layer_normbfloat16", p257.kernel);
        try std.testing.expectEqual(@as(u32, 64), p257.tg_size);

        const p6656 = try quickmlx.mlx.chooseStockLayerNorm(.float32, 6656, 1024);
        try std.testing.expectEqualStrings("layer_normfloat32", p6656.kernel);
        try std.testing.expectEqual(@as(u32, 832), p6656.tg_size);

        const p6657 = try quickmlx.mlx.chooseStockLayerNorm(.float16, 6657, 1024);
        try std.testing.expectEqualStrings("layer_norm_loopedfloat16", p6657.kernel);
        try std.testing.expectEqual(@as(u32, 1024), p6657.tg_size);

        const p8192 = try quickmlx.mlx.chooseStockLayerNorm(.bfloat16, 8192, 512);
        try std.testing.expectEqualStrings("layer_norm_loopedbfloat16", p8192.kernel);
        try std.testing.expectEqual(@as(u32, 512), p8192.tg_size);

        // Stock normalization.cpp:299 throws when single-row tg_size > maxTotalThreadsPerThreadgroup.
        try std.testing.expectError(qs.Error.InvalidShape, quickmlx.mlx.chooseStockLayerNorm(.float32, 6656, 512));
        try std.testing.expectError(qs.Error.InvalidShape, quickmlx.mlx.chooseStockLayerNorm(.float32, 0, 1024));
        try std.testing.expectError(qs.Error.InvalidDType, quickmlx.mlx.chooseStockLayerNorm(.int32, 64, 1024));
    }
}

fn makeStockIndexingTestMeta(dt: qs.DType, dims: []const i32, row_contig: bool) quickmlx.mlx.stock_indexing.ArrayMeta {
    const si = quickmlx.mlx.stock_indexing;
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
    const distinct = quickmlx.mlx.slice_a_test.elementsAreDistinctForTest;
    try std.testing.expect(distinct(&.{ 3, 4 }, &.{ 4, 1 }));
    try std.testing.expect(distinct(&.{ 4, 3 }, &.{ 1, 4 }));
    try std.testing.expect(distinct(&.{ 3, 4 }, &.{ -8, 2 }));
    try std.testing.expect(distinct(&.{ 1, 4 }, &.{ 0, 1 }));
    try std.testing.expect(!distinct(&.{ 3, 4 }, &.{ 0, 1 }));
    try std.testing.expect(!distinct(&.{ 3, 4 }, &.{ 2, 1 }));
}

test "a run-time kernel is logged once per name" {
    try std.testing.expect(quickmlx.mlx.stock_indexing.firstJitTail("qs_test_tail_a"));
    try std.testing.expect(!quickmlx.mlx.stock_indexing.firstJitTail("qs_test_tail_a"));
    try std.testing.expect(quickmlx.mlx.stock_indexing.firstJitTail("qs_test_tail_b"));
}

test "stock_indexing (#1369): decideGather, decideGatherAxis, decideScatterAxis, decideScatter, decideMaskedScatter" {
    const si = quickmlx.mlx.stock_indexing;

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

    // #1666: at most 2^32 index entries, and the refusal keeps the numbers.
    const out_c64 = makeStockIndexingTestMeta(.uint64, &.{ 4, 5 }, true);
    for ([_]i32{ 1 << 30, (1 << 30) + 16 }) |cols| {
        const idx = makeStockIndexingTestMeta(.uint8, &.{ 4, cols }, true);
        const plans = [_]qs.Error!si.ScatterPlan{
            si.decideScatter(out, &.{idx}, makeStockIndexingTestMeta(.float32, &.{ 4, cols, 1, 1 }, true), &.{0}, .none),
            si.decideScatterComplex64(out_c64, &.{idx}, makeStockIndexingTestMeta(.uint64, &.{ 4, cols, 1, 1 }, true), &.{0}, .sum),
        };
        for (plans) |plan| if (cols == 1 << 30) {
            try std.testing.expectEqual(@as(u64, 1 << 32), (try plan).idx_size);
        } else try std.testing.expectError(qs.Error.ElementLimitExceeded, plan);
    }
    try std.testing.expectEqual(qs.op_contract.LimitRefusal{ .count = (1 << 32) + 64, .limit = 1 << 32 }, qs.op_contract.takeLimitRefusal().?);

    // 4. decideMaskedScatter
    const m1 = try si.decideMaskedScatter(.bfloat16, 24, 1, makeStockIndexingTestMeta(.bfloat16, &.{ 1, 6, 4 }, true));
    try std.testing.expectEqualStrings("masked_assign_bfloat16_true", m1.kernel_name.slice());
    try std.testing.expectEqual(@as(i64, 24), m1.src_batch_size);
    const m2 = try si.decideMaskedScatter(.bool_, 12, 1, makeStockIndexingTestMeta(.bool_, &.{ 1, 3, 2 }, false));
    try std.testing.expectEqualStrings("masked_assign_bool__false", m2.kernel_name.slice());
    try std.testing.expectEqual(@as(i64, 6), m2.src_batch_size);
}

test "stock_gated_delta & stock_sdpa_blocked (#1369): Stock MLX v0.33.0 decision and kernel-name contract" {
    const gd = quickmlx.mlx.stock_gated_delta;
    const sb = quickmlx.mlx.stock_sdpa_blocked;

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
    const d16 = quickmlx.mlx_mxfp.stockQuantizeDims(32, 64, 16);
    try std.testing.expectEqual(@as(u32, 1), d16.per_thread);
    try std.testing.expectEqual(@as(u64, 2048), d16.nthreads);
    try std.testing.expect(!d16.use_2d);
    try std.testing.expectEqual(@as(u32, 64), d16.gx_2d);

    const d32 = quickmlx.mlx_mxfp.stockQuantizeDims(8, 512, 32);
    try std.testing.expectEqual(@as(u32, 1), d32.per_thread);
    try std.testing.expectEqual(@as(u64, 4096), d32.nthreads);
    try std.testing.expect(!d32.use_2d);

    const d64 = quickmlx.mlx_mxfp.stockQuantizeDims(8, 512, 64);
    try std.testing.expectEqual(@as(u32, 2), d64.per_thread);
    try std.testing.expectEqual(@as(u64, 2048), d64.nthreads);
    try std.testing.expectEqual(@as(u32, 256), d64.gx_2d);

    const d128 = quickmlx.mlx_mxfp.stockQuantizeDims(8, 512, 128);
    try std.testing.expectEqual(@as(u32, 4), d128.per_thread);
    try std.testing.expectEqual(@as(u64, 1024), d128.nthreads);
    try std.testing.expectEqual(@as(u32, 128), d128.gx_2d);

    // 2D grid boundary when nthreads > maxInt(u32):
    const d_2d = quickmlx.mlx_mxfp.stockQuantizeDims(1_048_577, 4096, 32);
    try std.testing.expect(d_2d.use_2d);
    try std.testing.expectEqual(@as(u32, 4096), d_2d.gx_2d);

    // All 12 stock FP quantize kernel names + invalid dtype refusal:
    try std.testing.expectEqualStrings("mxfp8_quantize_float_gs_32_b_8_hgs_0", try quickmlx.mlx_mxfp.stockFpQuantKernelName(.mxfp8, .float32, false));
    try std.testing.expectEqualStrings("mxfp8_quantize_half_gs_32_b_8_hgs_0", try quickmlx.mlx_mxfp.stockFpQuantKernelName(.mxfp8, .float16, false));
    try std.testing.expectEqualStrings("mxfp8_quantize_bfloat16_t_gs_32_b_8_hgs_0", try quickmlx.mlx_mxfp.stockFpQuantKernelName(.mxfp8, .bfloat16, false));
    try std.testing.expectEqualStrings("mxfp4_quantize_float_gs_32_b_4_hgs_0", try quickmlx.mlx_mxfp.stockFpQuantKernelName(.mxfp4, .float32, false));
    try std.testing.expectEqualStrings("mxfp4_quantize_half_gs_32_b_4_hgs_0", try quickmlx.mlx_mxfp.stockFpQuantKernelName(.mxfp4, .float16, false));
    try std.testing.expectEqualStrings("mxfp4_quantize_bfloat16_t_gs_32_b_4_hgs_0", try quickmlx.mlx_mxfp.stockFpQuantKernelName(.mxfp4, .bfloat16, false));
    try std.testing.expectEqualStrings("nvfp4_quantize_float_gs_16_b_4_hgs_0", try quickmlx.mlx_mxfp.stockFpQuantKernelName(.nvfp4, .float32, false));
    try std.testing.expectEqualStrings("nvfp4_quantize_half_gs_16_b_4_hgs_0", try quickmlx.mlx_mxfp.stockFpQuantKernelName(.nvfp4, .float16, false));
    try std.testing.expectEqualStrings("nvfp4_quantize_bfloat16_t_gs_16_b_4_hgs_0", try quickmlx.mlx_mxfp.stockFpQuantKernelName(.nvfp4, .bfloat16, false));
    try std.testing.expectEqualStrings("nvfp4_quantize_float_gs_16_b_4_hgs_1", try quickmlx.mlx_mxfp.stockFpQuantKernelName(.nvfp4, .float32, true));
    try std.testing.expectEqualStrings("nvfp4_quantize_half_gs_16_b_4_hgs_1", try quickmlx.mlx_mxfp.stockFpQuantKernelName(.nvfp4, .float16, true));
    try std.testing.expectEqualStrings("nvfp4_quantize_bfloat16_t_gs_16_b_4_hgs_1", try quickmlx.mlx_mxfp.stockFpQuantKernelName(.nvfp4, .bfloat16, true));
    try std.testing.expectError(qs.Error.InvalidDType, quickmlx.mlx_mxfp.stockFpQuantKernelName(.mxfp8, .int32, false));
}

test "stock_conv.dispatch_conv_1D matches stock MLX 0.33.0 conv_1D_gpu dispatch rules (#1369)" {
    const sc = quickmlx.mlx.stock_conv;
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
    const sr = quickmlx.mlx.stock_route;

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
        try std.testing.expectEqual(catalog.metal_units.UnitId.kg_ops_mlx_all_fp_quantized, p1.unit);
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
        try std.testing.expectEqual(catalog.metal_units.UnitId.kg_ops_mlx_all_fp_quantized_nax, pn.unit);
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
    const sm = quickmlx.mlx.stock_matmul_ext;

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
        try std.testing.expectEqual(catalog.metal_units.UnitId.kg_ops_mlx_steel_gemm_segmented_nax, p_nax_64.unit);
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
        try std.testing.expectEqual(catalog.metal_units.UnitId.kg_ops_mlx_steel_gemm_segmented, p_non_nax.unit);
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
        try std.testing.expectEqual(catalog.metal_units.UnitId.kg_ops_mlx_steel_gemm_gather_nax, p_rhs_nax_16.unit);
        try std.testing.expectEqual(@as(u32, 16), p_rhs_nax_16.bm);
        try std.testing.expectEqualStrings("steel_gather_mm_rhs_nax_nn_bfloat16_bfloat16_bm16_bn128_bk128_wm1_wn4", p_rhs_nax_16.kernel_name.slice());

        const p_rhs_nax_64 = sm.planGatherMmRhs(.float16, 400, 96, 128, 4, true, true, true);
        try std.testing.expectEqual(@as(u32, 64), p_rhs_nax_64.bm);
        try std.testing.expectEqualStrings("steel_gather_mm_rhs_nax_nt_float16_float16_bm64_bn128_bk128_wm2_wn4", p_rhs_nax_64.kernel_name.slice());

        const p_rhs_non_nax = sm.planGatherMmRhs(.float32, 40, 37, 70, 3, true, false, true);
        try std.testing.expectEqual(catalog.metal_units.UnitId.kg_ops_mlx_steel_gemm_gather, p_rhs_non_nax.unit);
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
    const cf = quickmlx.mlx.compile_fuse;
    const sb = quickmlx.mlx.stock_binary;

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

        // 6. KGDAG fusion catalog & strided planner for fused binary ops (and legacy hand-written ops removed)
        const kc = quickmlx.mlx.kgdag_compiled;
        const shp = [_]i32{ 2, 16 };
        const str_a = [_]i64{ 16, 1 };
        const str_b = [_]i64{ 0, 1 };
        try std.testing.expectEqual(@as(?kc.BinaryKind, .swiglu), kc.BinaryKind.fromChainKind(.swiglu));
        try std.testing.expectEqual(@as(?kc.BinaryKind, .geglu), kc.BinaryKind.fromChainKind(.geglu));
        const sp2 = kc.planBinaryStrided(dt, .General, &shp, &str_a, &str_b, 32) orelse return error.ExpectedPlan;
        try std.testing.expectEqual(@as(u32, 2), sp2.params.ndim);
        try std.testing.expectEqual(@as(u32, 16), sp2.params.dim0);
        try std.testing.expectEqual(@as(u32, 2), sp2.params.dim1);
        try std.testing.expectEqual(@as(i32, 16), sp2.params.a1);
        try std.testing.expectEqual(@as(i32, 0), sp2.params.b1);
        try std.testing.expect(catalog.metal_units.fusionUnitFor("qs_fus__mlx_b2_swiglu_vv_bf16") != null);
        try std.testing.expect(catalog.metal_units.fusionUnitFor("qs_fus__mlx_b2_swiglu_g_bf16") != null);
        try std.testing.expect(catalog.metal_units.fusionUnitFor("qs_fus__mlx_b2_geglu_vv_bf16") != null);
        try std.testing.expect(catalog.metal_units.fusionUnitFor("qs_fus__mlx_b2_geglu_g_bf16") != null);
    }

    // Legacy hand-written compiled fusion units are deleted; only KGDAG units serve them.
    try std.testing.expect(!@hasField(sb.BinaryOp, "fused_swiglu"));
    try std.testing.expect(!@hasField(sb.BinaryOp, "fused_geglu"));
    // Strided planner refuses i32 offset overflow cleanly (falls through to 64-bit compile_kernel).
    const huge_shp = [_]i32{ 1024, 1024 };
    const huge_str = [_]i64{ 4_000_000, 1 };
    try std.testing.expectEqual(@as(?quickmlx.mlx.kgdag_compiled.StridedPlan1, null), quickmlx.mlx.kgdag_compiled.planUnaryStrided(.bfloat16, &huge_shp, &huge_str, 1024 * 1024));
    // Negative-stride flipped 7D view fits in i32 and produces exact negative strides.
    const flip_shp = [_]i32{ 2, 2, 2, 2, 2, 2, 3 };
    const flip_str = [_]i64{ -96, -48, -24, -12, -6, -3, -1 };
    const fp = quickmlx.mlx.kgdag_compiled.planUnaryStrided(.bfloat16, &flip_shp, &flip_str, 192) orelse return error.ExpectedPlan;
    try std.testing.expectEqual(@as(i32, -1), fp.params.a0);
    // Transposed 2D inputs (non-unit innermost stride) select wpt=1; unit/broadcast inputs keep wide wpt.
    const trans_shp = [_]i32{ 2048, 2560 };
    const trans_str = [_]i64{ 1, 2048 };
    const bcast_str = [_]i64{ 0, 1 };
    const tp1 = quickmlx.mlx.kgdag_compiled.planUnaryStrided(.bfloat16, &trans_shp, &trans_str, 2048 * 2560) orelse return error.ExpectedPlan;
    try std.testing.expectEqual(@as(u32, 1), tp1.params.wpt);
    const tp2 = quickmlx.mlx.kgdag_compiled.planBinaryStrided(.bfloat16, .General, &trans_shp, &trans_str, &bcast_str, 2048 * 2560) orelse return error.ExpectedPlan;
    try std.testing.expectEqual(@as(u32, 1), tp2.params.wpt);
    const svp = quickmlx.mlx.kgdag_compiled.planBinaryStrided(.bfloat16, .ScalarVector, &.{ 2048, 9216 }, &.{ 0, 0 }, &.{ 9216, 1 }, 2048 * 9216) orelse return error.ExpectedPlan;
    try std.testing.expectEqual(@as(u32, 4), svp.params.wpt);
    const s4p = quickmlx.mlx.kgdag_compiled.planBinaryStrided(.bfloat16, .General, &.{ 16, 8, 64, 64 }, &.{ 32768, 64, 512, 1 }, &.{ 0, 4096, 64, 1 }, 16 * 8 * 64 * 64) orelse return error.ExpectedPlan;
    try std.testing.expectEqual(@as(u32, 2), s4p.params.wpt);
    try std.testing.expectEqual(@as(?quickmlx.mlx.kgdag_compiled.StridedPlan1, null), quickmlx.mlx.kgdag_compiled.planUnaryStrided(.bfloat16, &.{}, &.{}, @as(u64, quickmlx.mlx.kgdag_compiled.MAX_CONTIG_ELEMS) + 1));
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
    const plugin_export = @import("backend_plugin_export");
    const exported = plugin_export.exportZigVTable(&vt_src, "0.1.0");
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
    try std.testing.expectEqual(@as(c_int, 0), quickmlx.mlx.mlx_metal_set_metallib_path(""));
    try std.testing.expectEqual(@as(c_int, 0), quickmlx.mlx.mlx_metal_set_metallib_path("/tmp/ignored.metallib"));
    try std.testing.expectEqual(@as(c_int, 0), quickmlx.mlx.mlx_metal_set_metallib_path(null));
}

test "compile_fuse (#1351 PR 2): extra activations, hc_act, gdn_g, and gdn_g_beta matcher" {
    const cf = quickmlx.mlx.compile_fuse;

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
            const sb = quickmlx.mlx.stock_binary;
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

            // KGDAG kernel availability & strided planning for swiglu_oai
            const kc = quickmlx.mlx.kgdag_compiled;
            const shp = [_]i32{ 2, 16 };
            const str_a = [_]i64{ 16, 1 };
            const str_b = [_]i64{ 1, 2 };
            try std.testing.expectEqual(@as(?kc.BinaryKind, .swiglu_oai), kc.BinaryKind.fromChainKind(.swiglu_oai));
            try std.testing.expect(kc.planBinaryStrided(dt, .General, &shp, &str_a, &str_b, 32) != null);
            try std.testing.expect(!@hasField(sb.BinaryOp, "fused_swiglu_oai"));
            try std.testing.expect(catalog.metal_units.fusionUnitFor("qs_fus__mlx_b2_swiglu_oai_vv_bf16") != null);
            try std.testing.expect(catalog.metal_units.fusionUnitFor("qs_fus__mlx_b2_swiglu_oai_g_bf16") != null);
        }
    }
}

test "#1231: views made from bufferless tensors are refused where created with op, error, and shape/dtype" {
    const m = quickmlx.mlx;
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
    const m = quickmlx.mlx;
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
    const m = quickmlx.mlx;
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
    var stub_enc_vt = RawEncVt.unwrap(Stub.vt._raw_enc_vt).*;
    stub_enc_vt.encEnd = Stub.noopEnd;
    Stub.vt._raw_enc_vt = stub_enc_vt.erase();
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
    const m = quickmlx.mlx;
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
    const m = quickmlx.mlx;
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
    const m = quickmlx.mlx;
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
    const m = quickmlx.mlx;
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

        // A cause that does not fit is cut, not dropped.
        cap.reset();
        const long_cause: [2000]u8 = @splat('c');
        try std.testing.expectError(error.CommandBufferExecutionFailed, m.slice_a_test.runErrorUnionForTest("waitForEpoch", "gpu timeout " ++ long_cause));
        try std.testing.expect(std.mem.startsWith(u8, cap.msg(), "CommandBufferExecutionFailed: gpu timeout ccc"));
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
    const m = quickmlx.mlx;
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

test "mlx_compat: #1514 kv_alloc scope: take closes the rule until leave" {
    const kv = quickmlx.mlx.kv_alloc;
    const outer = kv.enter(.grow);
    defer kv.leave(outer);
    const got = kv.take();
    try std.testing.expectEqual(kv.Rule.grow, got.?);
    try std.testing.expectEqual(@as(?kv.Rule, null), kv.take());
    kv.leave(got);
    try std.testing.expectEqual(kv.Rule.grow, kv.take().?);
}

test "#1484: CPU float64 x complex64 matmul/addmm (test_eig path) and mlx_load_gguf / mlx_io_gguf" {
    const m = quickmlx.mlx;
    const cpu = m.mlx_default_cpu_stream_new();
    defer _ = m.mlx_stream_free(cpu);
    const gpu = m.mlx_default_gpu_stream_new();
    defer _ = m.mlx_stream_free(gpu);

    // 1. Mixed float64 @ complex64 on CPU (exact test_eig pattern: A_f64 @ eig_vecs_f64 == eig_vals * eig_vecs).
    {
        const a_vals = [_]f64{ 1.0, 1.0, 3.0, 4.0 };
        const a_f64 = m.mlx_array_new_data(&a_vals, &[_]c_int{ 2, 2 }, 2, .float64);
        defer _ = m.mlx_array_free(a_f64);
        var vals = m.mlx_array_new();
        defer _ = m.mlx_array_free(vals);
        var vecs = m.mlx_array_new();
        defer _ = m.mlx_array_free(vecs);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_linalg_eig(&vals, &vecs, a_f64, cpu));
        try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(vals));
        try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(vecs));

        var lhs = m.mlx_array_new();
        defer _ = m.mlx_array_free(lhs);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&lhs, a_f64, vecs, cpu));
        try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(lhs));

        // Verify A_f64 @ vecs == vals[None, :] * vecs (`vecs` is col-major from eig).
        var vecs_c = m.mlx_array_new();
        defer _ = m.mlx_array_free(vecs_c);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_contiguous(&vecs_c, vecs, false, cpu));
        const lhs_p: [*]const f32 = @ptrCast(@alignCast(m.mlx_array_data_uint8(lhs).?));
        const val_p: [*]const f32 = @ptrCast(@alignCast(m.mlx_array_data_uint8(vals).?));
        const vec_p: [*]const f32 = @ptrCast(@alignCast(m.mlx_array_data_uint8(vecs_c).?));
        for (0..2) |r| {
            for (0..2) |c| {
                const vr = vec_p[(r * 2 + c) * 2 + 0];
                const vi = vec_p[(r * 2 + c) * 2 + 1];
                const lr = val_p[c * 2 + 0];
                const li = val_p[c * 2 + 1];
                const want_r = vr * lr - vi * li;
                const want_i = vr * li + vi * lr;
                try std.testing.expectApproxEqAbs(want_r, lhs_p[(r * 2 + c) * 2 + 0], 1e-5);
                try std.testing.expectApproxEqAbs(want_i, lhs_p[(r * 2 + c) * 2 + 1], 1e-5);
            }
        }

        // Mixed complex64 @ float64 on CPU also succeeds; GPU stream refuses float64.
        var rev = m.mlx_array_new();
        defer _ = m.mlx_array_free(rev);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_matmul(&rev, vecs, a_f64, cpu));
        try std.testing.expectEqual(m.mlx_dtype.complex64, m.mlx_array_dtype(rev));

        var bad = m.mlx_array_new();
        defer _ = m.mlx_array_free(bad);
        try std.testing.expect(m.mlx_matmul(&bad, a_f64, vecs, gpu) != 0);
        var ebuf: [256]u8 = undefined;
        _ = m.takeError(&ebuf);

        // addmm with float32 inf c and complex64 a, b keeps real beta*c so im stays 1.0 (not NaN).
        {
            const cv = [_]f32{std.math.inf(f32)};
            const av = [_]f32{ 1.0, 1.0 };
            const bv = [_]f32{ 1.0, 0.0 };
            const c_arr = m.mlx_array_new_data(&cv, &[_]c_int{ 1, 1 }, 2, .float32);
            defer _ = m.mlx_array_free(c_arr);
            const a_arr = m.mlx_array_new_data(&av, &[_]c_int{ 1, 1 }, 2, .complex64);
            defer _ = m.mlx_array_free(a_arr);
            const b_arr = m.mlx_array_new_data(&bv, &[_]c_int{ 1, 1 }, 2, .complex64);
            defer _ = m.mlx_array_free(b_arr);
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(y);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_addmm(&y, c_arr, a_arr, b_arr, 1.0, 1.0, cpu));
            const yp: [*]const f32 = @ptrCast(@alignCast(m.mlx_array_data_uint8(y).?));
            try std.testing.expect(std.math.isPositiveInf(yp[0]));
            try std.testing.expectEqual(@as(f32, 1.0), yp[1]);
        }

        // addmm with float64 c and beta=0.1 computes beta*c in f64 before complex64 promotion.
        {
            const n = 64;
            var cv: [n]f64 = undefined;
            for (0..n) |i| cv[i] = (@as(f64, @floatFromInt(i)) + 1.0) / 7.0 + 1.0e-9 * @as(f64, @floatFromInt(i * i));
            var zv: [2 * n]f32 = @splat(0);
            const c_arr = m.mlx_array_new_data(&cv, &[_]c_int{ 1, n }, 2, .float64);
            defer _ = m.mlx_array_free(c_arr);
            const a_arr = m.mlx_array_new_data(&zv, &[_]c_int{ 1, 1 }, 2, .complex64);
            defer _ = m.mlx_array_free(a_arr);
            const b_arr = m.mlx_array_new_data(&zv, &[_]c_int{ 1, n }, 2, .complex64);
            defer _ = m.mlx_array_free(b_arr);
            var y = m.mlx_array_new();
            defer _ = m.mlx_array_free(y);
            const beta: f32 = 0.1;
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_addmm(&y, c_arr, a_arr, b_arr, 1.0, beta, cpu));
            const yp: [*]const f32 = @ptrCast(@alignCast(m.mlx_array_data_uint8(y).?));
            for (0..n) |i| {
                const want: f32 = @floatCast(@as(f64, beta) * cv[i]);
                try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(yp[2 * i])));
                try std.testing.expectEqual(@as(f32, 0.0), yp[2 * i + 1]);
            }
        }
    }

    // 2. mlx_load_gguf + mlx_io_gguf_* on Q4_0, Q4_1, Q8_0, direct tensors, metadata, and error paths.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();

        const Helper = struct {
            fn putU32(list: *std.ArrayListUnmanaged(u8), a: std.mem.Allocator, v: u32) !void {
                var b: [4]u8 = undefined;
                std.mem.writeInt(u32, &b, v, .little);
                try list.appendSlice(a, &b);
            }
            fn putU64(list: *std.ArrayListUnmanaged(u8), a: std.mem.Allocator, v: u64) !void {
                var b: [8]u8 = undefined;
                std.mem.writeInt(u64, &b, v, .little);
                try list.appendSlice(a, &b);
            }
            fn putStr(list: *std.ArrayListUnmanaged(u8), a: std.mem.Allocator, s: []const u8) !void {
                try putU64(list, a, s.len);
                try list.appendSlice(a, s);
            }
        };

        var file_bytes: std.ArrayListUnmanaged(u8) = .empty;
        defer file_bytes.deinit(std.testing.allocator);
        try file_bytes.appendSlice(std.testing.allocator, "GGUF");
        try Helper.putU32(&file_bytes, std.testing.allocator, 3);
        try Helper.putU64(&file_bytes, std.testing.allocator, 2); // 1 Q4_0 + 1 F32
        try Helper.putU64(&file_bytes, std.testing.allocator, 2); // 1 string + 1 u32

        try Helper.putStr(&file_bytes, std.testing.allocator, "general.architecture");
        try Helper.putU32(&file_bytes, std.testing.allocator, 8);
        try Helper.putStr(&file_bytes, std.testing.allocator, "llama");

        try Helper.putStr(&file_bytes, std.testing.allocator, "llama.block_count");
        try Helper.putU32(&file_bytes, std.testing.allocator, 4);
        try Helper.putU32(&file_bytes, std.testing.allocator, 12);

        // Tensor 0: Q4_0 [cols=32, rows=1] -> MLX [1, 32] -> weights [1, 4] u32, scales/biases [1, 1] f16
        try Helper.putStr(&file_bytes, std.testing.allocator, "layer.weight");
        try Helper.putU32(&file_bytes, std.testing.allocator, 2);
        try Helper.putU64(&file_bytes, std.testing.allocator, 32);
        try Helper.putU64(&file_bytes, std.testing.allocator, 1);
        try Helper.putU32(&file_bytes, std.testing.allocator, 2); // Q4_0
        try Helper.putU64(&file_bytes, std.testing.allocator, 0);

        // Tensor 1: F32 [cols=2, rows=1] -> offset 32
        try Helper.putStr(&file_bytes, std.testing.allocator, "bias");
        try Helper.putU32(&file_bytes, std.testing.allocator, 2);
        try Helper.putU64(&file_bytes, std.testing.allocator, 2);
        try Helper.putU64(&file_bytes, std.testing.allocator, 1);
        try Helper.putU32(&file_bytes, std.testing.allocator, 0); // F32
        try Helper.putU64(&file_bytes, std.testing.allocator, 32);

        while (file_bytes.items.len % 32 != 0) try file_bytes.append(std.testing.allocator, 0);
        // Q4_0 block: scale = 0.5 (0x3800), nibble j = 10 -> lo=10, hi=12
        try file_bytes.appendSlice(std.testing.allocator, &[_]u8{ 0x00, 0x38 });
        for (0..16) |_| try file_bytes.append(std.testing.allocator, 0xCA);
        while (file_bytes.items.len % 32 != 0) try file_bytes.append(std.testing.allocator, 0);
        const bias_vals = [_]f32{ 1.25, -3.5 };
        try file_bytes.appendSlice(std.testing.allocator, std.mem.asBytes(&bias_vals));

        try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "sample.gguf", .data = file_bytes.items });
        const gguf_path = try std.fmt.allocPrintSentinel(std.testing.allocator, ".zig-cache/tmp/{s}/sample.gguf", .{&tmp.sub_path}, 0);
        defer std.testing.allocator.free(gguf_path);

        var g = m.mlx_io_gguf_new();
        defer _ = m.mlx_io_gguf_free(g);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_gguf(&g, gguf_path, cpu));

        var keys = m.mlx_vector_string_new();
        defer _ = m.mlx_vector_string_free(keys);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_io_gguf_get_keys(&keys, g));
        try std.testing.expectEqual(@as(usize, 4), m.mlx_vector_string_size(keys));

        var w = m.mlx_array_new();
        var sc = m.mlx_array_new();
        var bi = m.mlx_array_new();
        var bv = m.mlx_array_new();
        defer _ = m.mlx_array_free(w);
        defer _ = m.mlx_array_free(sc);
        defer _ = m.mlx_array_free(bi);
        defer _ = m.mlx_array_free(bv);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_io_gguf_get_array(&w, g, "layer.weight"));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_io_gguf_get_array(&sc, g, "layer.scales"));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_io_gguf_get_array(&bi, g, "layer.biases"));
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_io_gguf_get_array(&bv, g, "bias"));
        try std.testing.expectEqual(@as(c_int, 2), m.mlx_io_gguf_get_array(&bv, g, "missing"));

        try std.testing.expectEqual(m.mlx_dtype.uint32, m.mlx_array_dtype(w));
        try std.testing.expectEqual(@as(c_int, 4), m.mlx_array_dim(w, 1));
        try std.testing.expectEqual(@as(u16, 0x3800), @as([*]const u16, @ptrCast(@alignCast(m.mlx_array_data_float16(sc).?)))[0]);
        // -8 * 0.5 = -4.0 -> f16 0xC400
        try std.testing.expectEqual(@as(u16, 0xC400), @as([*]const u16, @ptrCast(@alignCast(m.mlx_array_data_float16(bi).?)))[0]);
        try std.testing.expectEqualSlices(f32, &bias_vals, m.mlx_array_data_float32(bv).?[0..2]);

        var has_s = false;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_io_gguf_has_metadata_string(&has_s, g, "general.architecture"));
        try std.testing.expect(has_s);
        var has_wrong = true;
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_io_gguf_has_metadata_array(&has_wrong, g, "general.architecture"));
        try std.testing.expect(!has_wrong);
        try std.testing.expectEqual(@as(c_int, 2), m.mlx_io_gguf_has_metadata_array(&has_wrong, g, "no_such"));

        var arch = m.mlx_string_new();
        defer _ = m.mlx_string_free(arch);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_io_gguf_get_metadata_string(&arch, g, "general.architecture"));
        try std.testing.expectEqualStrings("llama", std.mem.span(m.mlx_string_data(arch)));
        try std.testing.expectEqual(@as(c_int, 3), m.mlx_io_gguf_get_metadata_array(&bv, g, "general.architecture"));

        var bc = m.mlx_array_new();
        defer _ = m.mlx_array_free(bc);
        try std.testing.expectEqual(@as(c_int, 0), m.mlx_io_gguf_get_metadata_array(&bc, g, "llama.block_count"));
        try std.testing.expectEqual(@as(u32, 12), m.mlx_array_data_uint32(bc).?[0]);

        // Missing file fails closed with [load_gguf] Failed to open.
        try std.testing.expect(m.mlx_load_gguf(&g, "/nonexistent/missing.gguf", cpu) != 0);
        var ebuf: [256]u8 = undefined;
        const msg = m.takeError(&ebuf) orelse "";
        try std.testing.expect(std.mem.indexOf(u8, msg, "[load_gguf] Failed to open") != null);

        // Broken GGUF files: sizes, offsets, counts, types, alignment, NUL bytes, duplicates.
        const expectBroken = struct {
            fn run(dir: std.Io.Dir, sub_path: []const u8, name: []const u8, data: []const u8, stream: m.mlx_stream, want_substr: []const u8) !void {
                try dir.writeFile(std.testing.io, .{ .sub_path = name, .data = data });
                const p = try std.fmt.allocPrintSentinel(std.testing.allocator, ".zig-cache/tmp/{s}/{s}", .{ sub_path, name }, 0);
                defer std.testing.allocator.free(p);
                var gg = m.mlx_io_gguf_new();
                defer _ = m.mlx_io_gguf_free(gg);
                try std.testing.expectEqual(m.MLX_ERR, m.mlx_load_gguf(&gg, p, stream));
                var b: [512]u8 = undefined;
                const got = m.takeError(&b) orelse "";
                try std.testing.expect(std.mem.indexOf(u8, got, want_substr) != null);
            }
        }.run;

        // (a) Truncated header (< 24 bytes) & bad magic & unsupported version
        try expectBroken(tmp.dir, &tmp.sub_path, "short.gguf", "GGUF\x03\x00\x00\x00", cpu, "[load_gguf]");
        {
            var bad_magic: [24]u8 = @splat(0);
            @memcpy(bad_magic[0..8], "NOPE\x03\x00\x00\x00");
            try expectBroken(tmp.dir, &tmp.sub_path, "badmagic.gguf", &bad_magic, cpu, "InvalidMagic");

            var bad_ver: [24]u8 = @splat(0);
            @memcpy(bad_ver[0..8], "GGUF\x04\x00\x00\x00");
            try expectBroken(tmp.dir, &tmp.sub_path, "badver.gguf", &bad_ver, cpu, "UnsupportedVersion");
        }

        // (b) Huge kv_count & huge tensor_count (overflow / OOM guard)
        {
            var h: [32]u8 = @splat(0);
            @memcpy(h[0..4], "GGUF");
            std.mem.writeInt(u32, h[4..8], 3, .little);
            std.mem.writeInt(u64, h[8..16], 0, .little);
            std.mem.writeInt(u64, h[16..24], std.math.maxInt(u64), .little);
            try expectBroken(tmp.dir, &tmp.sub_path, "huge_kv.gguf", &h, cpu, "truncated");

            std.mem.writeInt(u64, h[8..16], std.math.maxInt(u64), .little);
            std.mem.writeInt(u64, h[16..24], 0, .little);
            try expectBroken(tmp.dir, &tmp.sub_path, "huge_tc.gguf", &h, cpu, "truncated");
        }

        // (c) Nested array metadata, unknown metadata type, truncated metadata array, bad alignment
        {
            var nested: std.ArrayListUnmanaged(u8) = .empty;
            defer nested.deinit(std.testing.allocator);
            try nested.appendSlice(std.testing.allocator, "GGUF");
            try Helper.putU32(&nested, std.testing.allocator, 3);
            try Helper.putU64(&nested, std.testing.allocator, 0);
            try Helper.putU64(&nested, std.testing.allocator, 1);
            try Helper.putStr(&nested, std.testing.allocator, "bad.nested");
            try Helper.putU32(&nested, std.testing.allocator, 9); // ARRAY
            try Helper.putU32(&nested, std.testing.allocator, 9); // elem_type = ARRAY
            try Helper.putU64(&nested, std.testing.allocator, 1);
            try expectBroken(tmp.dir, &tmp.sub_path, "nested.gguf", nested.items, cpu, "1-layer of nested arrays");

            var unk: std.ArrayListUnmanaged(u8) = .empty;
            defer unk.deinit(std.testing.allocator);
            try unk.appendSlice(std.testing.allocator, "GGUF");
            try Helper.putU32(&unk, std.testing.allocator, 3);
            try Helper.putU64(&unk, std.testing.allocator, 0);
            try Helper.putU64(&unk, std.testing.allocator, 1);
            try Helper.putStr(&unk, std.testing.allocator, "bad.type");
            try Helper.putU32(&unk, std.testing.allocator, 99);
            try expectBroken(tmp.dir, &tmp.sub_path, "unk_meta.gguf", unk.items, cpu, "unexpected type");

            var bad_align: std.ArrayListUnmanaged(u8) = .empty;
            defer bad_align.deinit(std.testing.allocator);
            try bad_align.appendSlice(std.testing.allocator, "GGUF");
            try Helper.putU32(&bad_align, std.testing.allocator, 3);
            try Helper.putU64(&bad_align, std.testing.allocator, 0);
            try Helper.putU64(&bad_align, std.testing.allocator, 1);
            try Helper.putStr(&bad_align, std.testing.allocator, "general.alignment");
            try Helper.putU32(&bad_align, std.testing.allocator, 4); // UINT32
            try Helper.putU32(&bad_align, std.testing.allocator, 3); // not power of two
            try expectBroken(tmp.dir, &tmp.sub_path, "bad_align.gguf", bad_align.items, cpu, "InvalidAlignment");
        }

        // (d) Tensor bounds overflow, truncated payload, unaligned Q4_0 dim, embedded NUL, duplicate name
        {
            var bad_off: std.ArrayListUnmanaged(u8) = .empty;
            defer bad_off.deinit(std.testing.allocator);
            try bad_off.appendSlice(std.testing.allocator, "GGUF");
            try Helper.putU32(&bad_off, std.testing.allocator, 3);
            try Helper.putU64(&bad_off, std.testing.allocator, 1);
            try Helper.putU64(&bad_off, std.testing.allocator, 0);
            try Helper.putStr(&bad_off, std.testing.allocator, "t");
            try Helper.putU32(&bad_off, std.testing.allocator, 1);
            try Helper.putU64(&bad_off, std.testing.allocator, 4);
            try Helper.putU32(&bad_off, std.testing.allocator, 0); // F32
            try Helper.putU64(&bad_off, std.testing.allocator, std.math.maxInt(u64));
            while (bad_off.items.len % 32 != 0) try bad_off.append(std.testing.allocator, 0);
            try expectBroken(tmp.dir, &tmp.sub_path, "bad_off.gguf", bad_off.items, cpu, "truncated");

            var bad_qdim: std.ArrayListUnmanaged(u8) = .empty;
            defer bad_qdim.deinit(std.testing.allocator);
            try bad_qdim.appendSlice(std.testing.allocator, "GGUF");
            try Helper.putU32(&bad_qdim, std.testing.allocator, 3);
            try Helper.putU64(&bad_qdim, std.testing.allocator, 1);
            try Helper.putU64(&bad_qdim, std.testing.allocator, 0);
            try Helper.putStr(&bad_qdim, std.testing.allocator, "bad.weight");
            try Helper.putU32(&bad_qdim, std.testing.allocator, 1);
            try Helper.putU64(&bad_qdim, std.testing.allocator, 33); // not divisible by 32
            try Helper.putU32(&bad_qdim, std.testing.allocator, 2); // Q4_0
            try Helper.putU64(&bad_qdim, std.testing.allocator, 0);
            try expectBroken(tmp.dir, &tmp.sub_path, "bad_qdim.gguf", bad_qdim.items, cpu, "InvalidTensorShape");

            var nul_name: std.ArrayListUnmanaged(u8) = .empty;
            defer nul_name.deinit(std.testing.allocator);
            try nul_name.appendSlice(std.testing.allocator, "GGUF");
            try Helper.putU32(&nul_name, std.testing.allocator, 3);
            try Helper.putU64(&nul_name, std.testing.allocator, 1);
            try Helper.putU64(&nul_name, std.testing.allocator, 0);
            try Helper.putStr(&nul_name, std.testing.allocator, "a\x00b");
            try Helper.putU32(&nul_name, std.testing.allocator, 1);
            try Helper.putU64(&nul_name, std.testing.allocator, 1);
            try Helper.putU32(&nul_name, std.testing.allocator, 0);
            try Helper.putU64(&nul_name, std.testing.allocator, 0);
            try expectBroken(tmp.dir, &tmp.sub_path, "nul_name.gguf", nul_name.items, cpu, "InvalidHeader");

            var dup_t: std.ArrayListUnmanaged(u8) = .empty;
            defer dup_t.deinit(std.testing.allocator);
            try dup_t.appendSlice(std.testing.allocator, "GGUF");
            try Helper.putU32(&dup_t, std.testing.allocator, 3);
            try Helper.putU64(&dup_t, std.testing.allocator, 2);
            try Helper.putU64(&dup_t, std.testing.allocator, 0);
            for (0..2) |_| {
                try Helper.putStr(&dup_t, std.testing.allocator, "dup");
                try Helper.putU32(&dup_t, std.testing.allocator, 1);
                try Helper.putU64(&dup_t, std.testing.allocator, 1);
                try Helper.putU32(&dup_t, std.testing.allocator, 0);
                try Helper.putU64(&dup_t, std.testing.allocator, 0);
            }
            while (dup_t.items.len % 32 != 0) try dup_t.append(std.testing.allocator, 0);
            try Helper.putU32(&dup_t, std.testing.allocator, 0);
            try expectBroken(tmp.dir, &tmp.sub_path, "dup_t.gguf", dup_t.items, cpu, "Duplicate parameter name");
        }

        // (e) Duplicate metadata key in file: last value wins; set_metadata_* stays first-wins.
        {
            var dup_m: std.ArrayListUnmanaged(u8) = .empty;
            defer dup_m.deinit(std.testing.allocator);
            try dup_m.appendSlice(std.testing.allocator, "GGUF");
            try Helper.putU32(&dup_m, std.testing.allocator, 3);
            try Helper.putU64(&dup_m, std.testing.allocator, 0);
            try Helper.putU64(&dup_m, std.testing.allocator, 2);
            try Helper.putStr(&dup_m, std.testing.allocator, "k");
            try Helper.putU32(&dup_m, std.testing.allocator, 4);
            try Helper.putU32(&dup_m, std.testing.allocator, 1);
            try Helper.putStr(&dup_m, std.testing.allocator, "k");
            try Helper.putU32(&dup_m, std.testing.allocator, 4);
            try Helper.putU32(&dup_m, std.testing.allocator, 2);
            try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "dup_meta.gguf", .data = dup_m.items });
            const p = try std.fmt.allocPrintSentinel(std.testing.allocator, ".zig-cache/tmp/{s}/dup_meta.gguf", .{&tmp.sub_path}, 0);
            defer std.testing.allocator.free(p);
            var h = m.mlx_io_gguf_new();
            defer _ = m.mlx_io_gguf_free(h);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_gguf(&h, p, cpu));
            var got = m.mlx_array_new();
            defer _ = m.mlx_array_free(got);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_io_gguf_get_metadata_array(&got, h, "k"));
            try std.testing.expectEqual(@as(u32, 2), m.mlx_array_data_uint32(got).?[0]);

            // set_metadata_array keeps first value.
            const v1 = m.mlx_array_new_int(11);
            defer _ = m.mlx_array_free(v1);
            const v2 = m.mlx_array_new_int(22);
            defer _ = m.mlx_array_free(v2);
            const h2 = m.mlx_io_gguf_new();
            defer _ = m.mlx_io_gguf_free(h2);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_io_gguf_set_metadata_array(h2, "k", v1));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_io_gguf_set_metadata_array(h2, "k", v2));
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_io_gguf_get_metadata_array(&got, h2, "k"));
            try std.testing.expectEqual(@as(i32, 11), m.mlx_array_data_int32(got).?[0]);
        }

        // (f) Q3_K (11) and Q5_K (13) refused like stock; Q2_K/Q4_K/Q6_K/BF16 load as float16; 0-d F32 loads while 0-d Q4_0 refuses.
        {
            const buildOne = struct {
                fn run(a: std.mem.Allocator, dims: []const u64, ty: u32, payload_len: usize) !std.ArrayListUnmanaged(u8) {
                    var b: std.ArrayListUnmanaged(u8) = .empty;
                    errdefer b.deinit(a);
                    try b.appendSlice(a, "GGUF");
                    try Helper.putU32(&b, a, 3);
                    try Helper.putU64(&b, a, 1);
                    try Helper.putU64(&b, a, 0);
                    try Helper.putStr(&b, a, "t");
                    try Helper.putU32(&b, a, @intCast(dims.len));
                    for (dims) |d| try Helper.putU64(&b, a, d);
                    try Helper.putU32(&b, a, ty);
                    try Helper.putU64(&b, a, 0);
                    while (b.items.len % 32 != 0) try b.append(a, 0);
                    try b.appendNTimes(a, 0x11, payload_len);
                    return b;
                }
            }.run;

            var q3 = try buildOne(std.testing.allocator, &.{256}, 11, 110);
            defer q3.deinit(std.testing.allocator);
            try expectBroken(tmp.dir, &tmp.sub_path, "q3k.gguf", q3.items, cpu, "gguf_tensor_to_f16 failed");

            var q5 = try buildOne(std.testing.allocator, &.{256}, 13, 176);
            defer q5.deinit(std.testing.allocator);
            try expectBroken(tmp.dir, &tmp.sub_path, "q5k.gguf", q5.items, cpu, "gguf_tensor_to_f16 failed");

            var q4_0d = try buildOne(std.testing.allocator, &.{}, 2, 18);
            defer q4_0d.deinit(std.testing.allocator);
            try expectBroken(tmp.dir, &tmp.sub_path, "q4_0d.gguf", q4_0d.items, cpu, "InvalidTensorDims");

            inline for (.{
                .{ "q2k.gguf", 10, 84, 256 },
                .{ "q4k.gguf", 12, 144, 256 },
                .{ "q6k.gguf", 14, 210, 256 },
                .{ "bf16.gguf", 30, 8, 4 },
            }) |spec| {
                var kb = try buildOne(std.testing.allocator, &.{spec[3]}, spec[1], spec[2]);
                defer kb.deinit(std.testing.allocator);
                try tmp.dir.writeFile(std.testing.io, .{ .sub_path = spec[0], .data = kb.items });
                const p = try std.fmt.allocPrintSentinel(std.testing.allocator, ".zig-cache/tmp/{s}/{s}", .{ &tmp.sub_path, spec[0] }, 0);
                defer std.testing.allocator.free(p);
                var h = m.mlx_io_gguf_new();
                defer _ = m.mlx_io_gguf_free(h);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_gguf(&h, p, cpu));
                var t = m.mlx_array_new();
                defer _ = m.mlx_array_free(t);
                try std.testing.expectEqual(@as(c_int, 0), m.mlx_io_gguf_get_array(&t, h, "t"));
                try std.testing.expectEqual(m.mlx_dtype.float16, m.mlx_array_dtype(t));
            }

            var scalar = try buildOne(std.testing.allocator, &.{}, 0, 4);
            defer scalar.deinit(std.testing.allocator);
            try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "scalar.gguf", .data = scalar.items });
            const sp = try std.fmt.allocPrintSentinel(std.testing.allocator, ".zig-cache/tmp/{s}/scalar.gguf", .{&tmp.sub_path}, 0);
            defer std.testing.allocator.free(sp);
            var hs = m.mlx_io_gguf_new();
            defer _ = m.mlx_io_gguf_free(hs);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_load_gguf(&hs, sp, cpu));
            var ts = m.mlx_array_new();
            defer _ = m.mlx_array_free(ts);
            try std.testing.expectEqual(@as(c_int, 0), m.mlx_io_gguf_get_array(&ts, hs, "t"));
            try std.testing.expectEqual(@as(usize, 0), m.mlx_array_ndim(ts));
        }
    }
}

test "random keys: one sequence per thread, seeding one leaves the others alone" {
    const RandomSequence = quickmlx.mlx.RandomSequence;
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

test "stock_fft: #1681 planFft refuses a length whose padded length is too long, and ends" {
    const sf = quickmlx.mlx.stock_fft;
    try std.testing.expectEqual(1 << 24, (try sf.planFft((1 << 23) - 1)).bluestein_n);
    for ([_]i32{ (1 << 23) + 1, (1 << 29) + 1, (1 << 30) + 1, std.math.maxInt(i32) }) |n| {
        try std.testing.expectError(qs.Error.UnsupportedOperation, sf.planFft(n));
    }
}

test "stock_fft: planFft covers Stockham, Rader, Bluestein, four-step pow2, and multi-upload Bluestein" {
    const sf = quickmlx.mlx.stock_fft;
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

    // #1681: 2048 rows of 2^20 are the most a four-step transform takes. Bluestein counts the padded row.
    const p1m = try sf.planFft(1 << 20);
    try std.testing.expectEqual(sf.MAX_FOUR_STEP_ELEMENTS, sf.fourStepElements(p1m, &.{ 2048, 1 << 20 }, 1));
    try std.testing.expectEqual(sf.MAX_FOUR_STEP_ELEMENTS, sf.fourStepElements(p1m, &.{ 1 << 20, 2, 1024 }, 0));
    try std.testing.expectEqual(3 * 16384, sf.fourStepElements(p4099, &.{ 3, 4099 }, 1));
}

test "stock_route: #1681 only quantized kernels with 64-bit offsets take a transposed weight of any size" {
    const sr = quickmlx.mlx.stock_route;
    const none = std.math.maxInt(u64);
    const base: sr.QmmCall = .{
        .mode = .affine,
        .dtype = .bfloat16,
        .bits = 4,
        .group_size = 64,
        .transpose = true,
        .m = 1,
        .n = 4096,
        .k = 2048,
        .x_offset = 0,
        .w_offset = 0,
        .supports_nax = true,
        .arch_gen = 17,
        .arch_size = 's',
        .gpu_cores = 40,
    };
    var call = base;
    for ([_]struct { m: u32, k: u32, nax: bool, choice: std.meta.Tag(sr.MlxQmmChoice), limit: u64 }{
        .{ .m = 1, .k = 2048, .nax = true, .choice = .qmv_fast, .limit = 1 << 31 },
        .{ .m = 1, .k = 2112, .nax = true, .choice = .qmv, .limit = 1 << 31 },
        .{ .m = 1, .k = 128, .nax = true, .choice = .qmv_quad, .limit = 1 << 33 },
        .{ .m = 2, .k = 2048, .nax = true, .choice = .qmv_wide, .limit = 1 << 31 },
        .{ .m = 12, .k = 2048, .nax = true, .choice = .qmv_nax, .limit = none },
        .{ .m = 12, .k = 2048, .nax = false, .choice = .qmv_mma, .limit = none },
    }) |c| {
        call.m = c.m;
        call.k = c.k;
        call.supports_nax = c.nax;
        errdefer std.debug.print("{t}\n", .{c.choice});
        try std.testing.expectEqual(c.choice, std.meta.activeTag(sr.chooseQmm(call)));
        try std.testing.expectEqual(c.limit, sr.routeQmm(call).stock.max_weight_bytes);
    }
}

test "stock_fft: complex64 GPU array is refused by uint64/generic GPU ops (never runs uint64 kernel)" {
    // Regression guard per #1369: complex64 uses an 8-byte `.uint64` carrier internally,
    // so every generic/uint64 GPU op MUST refuse a complex64 array rather than silently
    // dispatching a uint64 kernel.
    const vals = [_][2]f32{ .{ 1.0, 2.0 }, .{ 3.0, 4.0 } };
    const dims = [_]c_int{2};
    const c_arr = quickmlx.mlx.mlx_array_new_data(&vals, &dims, 1, .complex64);
    try std.testing.expect(c_arr.ctx != null);
    defer _ = quickmlx.mlx.mlx_array_free(c_arr);

    const s = quickmlx.mlx.mlx_default_gpu_stream_new();
    var out = quickmlx.mlx.mlx_array_new();
    defer _ = quickmlx.mlx.mlx_array_free(out);

    try std.testing.expect(quickmlx.mlx.mlx_bitwise_and(&out, c_arr, c_arr, s) != 0);
    try std.testing.expect(quickmlx.mlx.mlx_bitwise_xor(&out, c_arr, c_arr, s) != 0);
    try std.testing.expect(quickmlx.mlx.mlx_bitwise_invert(&out, c_arr, s) != 0);
    try std.testing.expect(quickmlx.mlx.mlx_left_shift(&out, c_arr, c_arr, s) != 0);
    try std.testing.expect(quickmlx.mlx.mlx_right_shift(&out, c_arr, c_arr, s) != 0);
    try std.testing.expect(quickmlx.mlx.mlx_argmax(&out, c_arr, false, s) != 0);
    try std.testing.expect(quickmlx.mlx.mlx_remainder(&out, c_arr, c_arr, s) != 0);
    try std.testing.expect(quickmlx.mlx.mlx_sigmoid(&out, c_arr, s) != 0);
    try std.testing.expect(quickmlx.mlx.mlx_erf(&out, c_arr, s) != 0);
    try std.testing.expect(quickmlx.mlx.mlx_ceil(&out, c_arr, s) != 0);
    try std.testing.expect(quickmlx.mlx.mlx_floor(&out, c_arr, s) != 0);
    quickmlx.mlx.dropLatchedErrorUnless(false);
}

test "#1369 stock_slicing: normalizeDynamicSliceInputs, validateDynamicSliceSize, computeDynamicSliceUpdateShape, dynamic copy plans" {
    const ss = quickmlx.mlx.stock_slicing;
    const sc = quickmlx.mlx.stock_copy;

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
    const m = quickmlx.mlx;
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
    const m = quickmlx.mlx;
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
    const sr = quickmlx.mlx.stock_route;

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
    const su = quickmlx.mlx.stock_unary;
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
    const sq = quickmlx.mlx.stock_qqmm;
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
    const sr = quickmlx.mlx.stock_route;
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
    const sr = quickmlx.mlx.stock_route;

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
        try std.testing.expectEqual(catalog.metal_units.UnitId.kg_ops_mlx_all_quantized, pq.unit);
        try std.testing.expectEqualStrings("affine_qmv_quad_float16_t_gs_64_b_1_d_128_batch_0", pq.kernel_name.slice());

        c.m = 64;
        c.n = 128;
        c.k = 256;
        const pnax = sr.routeQmm(c).stock;
        try std.testing.expectEqual(catalog.metal_units.UnitId.kg_ops_mlx_all_quantized_nax, pnax.unit);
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
        try std.testing.expectEqual(catalog.metal_units.UnitId.kg_ops_mlx_all_quantized, pb.unit);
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
        try std.testing.expectEqual(catalog.metal_units.UnitId.kg_ops_mlx_all_fp_quantized_nax, pfnax.unit);
        try std.testing.expect(pfnax.batched);
        try std.testing.expectEqualStrings("mxfp8_qmm_t_nax_bfloat16_t_gs_32_b_8_hgs_0_alN_1_batch_1_bm_64_bn_64_wm_4_wn_1", pfnax.kernel_name.slice());

        var cnv_b = cf;
        cnv_b.mode = .nvfp4;
        cnv_b.bits = 4;
        cnv_b.group_size = 16;
        cnv_b.has_global_scale = true;
        const pnvb = sr.routeQmm(cnv_b).stock;
        try std.testing.expectEqual(catalog.metal_units.UnitId.kg_ops_mlx_all_fp_quantized_nax, pnvb.unit);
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
        try std.testing.expectEqual(catalog.metal_units.UnitId.kg_ops_mlx_all_fp_quantized, pnv.unit);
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
    const sr = quickmlx.mlx.stock_route;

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
    try std.testing.expectEqual(catalog.metal_units.UnitId.kg_ops_mlx_all_steel_gemm_fused, r_small.fused.unit);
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
    try std.testing.expectEqual(catalog.metal_units.UnitId.kg_ops_mlx_all_steel_gemm_splitk, r_splitk.splitk.unit);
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
    try std.testing.expectEqual(catalog.metal_units.UnitId.kg_ops_mlx_all_gemv, g.unit);
    try std.testing.expect(std.mem.startsWith(u8, g.kernel_name.slice(), "gemv_t_complex64_"));
}

test "#1477 prewarm: build-generated manifest, SCHEDULE ordering, device filtering, and QS_NO_PREWARM opt-out" {
    const pw = quickmlx.mlx.prewarm;

    // 1. Build-generated prewarm manifest is non-empty and every entry is a precompiled unit
    //    whose prewarm mode is declared in its `.unit` sidecar.
    try std.testing.expect(catalog.metal_units.prewarm_units.len >= 20);
    for (catalog.metal_units.prewarm_units) |entry| {
        const u = catalog.metal_units.get(entry.id);
        try std.testing.expectEqual(catalog.metal_units.AotPolicy.precompiled, u.aot);
        try std.testing.expect(catalog.metal_units.unitSupportsMode(u, entry.mode));
        try std.testing.expect(catalog.metal_units.unitPrewarmsMode(u, entry.mode));
        try std.testing.expectEqual(u.metal_std, entry.metal_std);
    }

    // 2. SCHEDULE places rope_freqs_float16 first for immediate MTLCompilerService XPC wakeup,
    //    covers every build-generated prewarm unit, and filters cleanly by supports_nax.
    try std.testing.expectEqual(catalog.metal_units.UnitId.kg_ops_rope_mlx, pw.SCHEDULE[0].unit_id);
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
    const pw = quickmlx.mlx.prewarm;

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
            while (pw.activeWorkerCount() > 0 and spins < 120_000) : (spins += 1) {
                var ts: std.c.timespec = .{ .sec = 0, .nsec = 1_000_000 };
                _ = std.c.nanosleep(&ts, null);
            }
        }
    };

    const two_items = pw.SCHEDULE[0..2];

    // The count is for the whole process. An earlier test that used the GPU can have a worker left in a
    // Metal compile, which `stop()` does not interrupt. Under Guard Malloc one took more than 30 s.
    pw.stop();
    State.waitIdle();
    try std.testing.expectEqual(@as(u32, 0), pw.activeWorkerCount());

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

fn prewarmKeyMatchesRuntimeChooser(item: quickmlx.mlx.prewarm.PrewarmItem, arch_char: u8) !bool {
    const sdpa = ops_host.mlx_sdpa_stock;
    const sr = quickmlx.mlx.stock_route;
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
                    .qL = quickmlx.mlx.prewarm.SDPA_2PASS_PREWARM_QL,
                    .kL = quickmlx.mlx.prewarm.SDPA_2PASS_PREWARM_KL,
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
    items: []const quickmlx.mlx.prewarm.PrewarmItem,
    arch_char: u8,
    gqa: u32,
    dt: qs.DType,
    d: u32,
) !bool {
    const sdpa = ops_host.mlx_sdpa_stock;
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
            .qL = quickmlx.mlx.prewarm.SDPA_2PASS_PREWARM_QL,
            .kL = quickmlx.mlx.prewarm.SDPA_2PASS_PREWARM_KL,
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
        const item = quickmlx.mlx.prewarm.resolveItemForArch(raw_item, arch_char);
        if (std.mem.eql(u8, item.fn_name, want_name) and fnConstantsEqual(item.fc, want_fc)) {
            return true;
        }
    }
    return false;
}

test "mlx: #1477 prewarm schedule keys match runtime choosers across Apple tiers and reject dead keys" {
    const pw = quickmlx.mlx.prewarm;
    const sdpa = ops_host.mlx_sdpa_stock;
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
    const sr = quickmlx.mlx.stock_reduce;
    const ss = quickmlx.mlx.stock_sort;
    const su = quickmlx.mlx.stock_unary;
    const sb = quickmlx.mlx.stock_binary;
    const sc = quickmlx.mlx.stock_copy;
    const sk = quickmlx.mlx.stock_kernel;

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
