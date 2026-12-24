// SPDX-License-Identifier: Apache-2.0
//! GPU runtime autorelease-pool measurement test for `objc_pool` (`#906`, design.md §6).
//!
//! Runs on a bare `std.Thread` (no Cocoa autorelease pool) with
//! `OBJC_DISABLE_AUTORELEASE_COALESCING=YES` and `OBJC_DISABLE_AUTORELEASE_COALESCING_LRU=YES`,
//! invoked as 4 isolated processes in `build.zig` (`QS_EAGER_V2` in {"0", "1"} × default /
//! `MTL_DEBUG_LAYER=1`).

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const objc_pool = @import("objc_pool");
const gpu_opts = @import("objc_pool_gpu_opts");

test "gpu: objc_pool HOT zero-autorelease measurement (primed bare thread, control, red-first, full coverage)" {
    if (comptime builtin.os.tag != .macos) return;

    const S = struct {
        const metal = qs.backend.metal;
        const C = metal.c.C;
        const CP = metal.c.CP;
        const CP_measure = metal.c.CP_measure;
        const EMPTY_POOL_PLACEHOLDER: usize = 1;

        const TEST_MSL =
            \\#include <metal_stdlib>
            \\using namespace metal;
            \\kernel void qs_objc_pool_noop(
            \\    device float* a [[buffer(0)]],
            \\    device float* b [[buffer(1)]],
            \\    constant uint8_t* inline_bytes [[buffer(2)]],
            \\    threadgroup float* tg [[threadgroup(0)]],
            \\    uint tid [[thread_position_in_grid]],
            \\    uint ltid [[thread_position_in_threadgroup]])
            \\{
            \\    tg[ltid] = a[tid] + float(inline_bytes[ltid & 15]);
            \\    threadgroup_barrier(mem_flags::mem_threadgroup);
            \\    b[tid] = tg[ltid];
            \\}
        ;

        const HotOp = enum {
            qs_encoder_set_pso,
            qs_encoder_set_buffer,
            qs_encoder_set_buffers,
            qs_encoder_set_tgmem,
            qs_encoder_dispatch_threadgroups,
            qs_encoder_dispatch_threads,
        };

        // Comptime proof that every entry of `C.hot_names` (the exact list on the production
        // `Caller`) has an isolated window in this test.
        comptime {
            const tags = std.meta.tags(HotOp);
            if (tags.len != C.hot_names.len) {
                @compileError("objc_pool_runtime_test: HotOp enum length does not match C.hot_names");
            }
            for (C.hot_names) |hot_name| {
                var found = false;
                for (tags) |t| {
                    if (std.mem.eql(u8, @tagName(t), hot_name)) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    @compileError("objc_pool_runtime_test: C.hot_names entry '" ++ hot_name ++ "' missing from HotOp");
                }
            }
        }

        fn measureWindow(comptime bodyFn: anytype, ctx: anytype) !usize {
            const t0 = objc_pool.pushForTest() orelse return error.NullPoolToken;
            defer objc_pool.popForTest(t0);
            const a0 = @intFromPtr(t0);
            if (a0 == EMPTY_POOL_PLACEHOLDER) return error.EmptyPoolPlaceholder;

            bodyFn(ctx);

            const t1 = objc_pool.pushForTest() orelse return error.NullPoolToken;
            defer objc_pool.popForTest(t1);
            const a1 = @intFromPtr(t1);
            if (a1 == EMPTY_POOL_PLACEHOLDER) return error.EmptyPoolPlaceholder;

            if (a1 <= a0) return error.AutoreleasePoolPageCrossed;
            const diff = a1 - a0;
            if (diff % @sizeOf(usize) != 0) return error.UnalignedPoolTokenDelta;
            const slots = diff / @sizeOf(usize);
            if (slots == 0) return error.InvalidPoolTokenDelta;
            return slots - 1;
        }

        const Harness = struct {
            dev: *anyopaque,
            queue: *anyopaque,
            pso: *anyopaque,
            buf_a: *anyopaque,
            buf_b: *anyopaque,
            inline_4k: [4096]u8,

            fn init() !@This() {
                const dev = C.call(.qs_device_default, .{}) orelse return error.NoMetalDevice;
                errdefer C.call(.qs_device_release, .{dev});
                const queue = C.call(.qs_queue_create, .{ dev, @as(c_int, 0) }) orelse return error.QueueCreateFailed;
                errdefer C.call(.qs_queue_release, .{queue});
                var max_tg: u32 = 0;
                var simd_w: u32 = 0;
                const copts = qs.math_mode.metalCompileOptions(.fast, .metal3_2);
                const pso = C.call(.qs_pipeline_compile, .{
                    dev,
                    TEST_MSL.ptr,
                    TEST_MSL.len,
                    "qs_objc_pool_noop",
                    copts.lang_ver,
                    @as(c_int, @intFromEnum(qs.MathMode.fast)),
                    @as(u32, @intFromEnum(copts.metal_api_math_mode)),
                    @as(u32, @intFromEnum(copts.metal_fp_functions)),
                    copts.macro_mask,
                    null,
                    @as(u32, 0),
                    &max_tg,
                    &simd_w,
                    null,
                    null,
                }) orelse return error.PsoCreateFailed;
                errdefer C.call(.qs_pipeline_release, .{pso});
                const buf_a = C.call(.qs_buffer_alloc, .{ dev, @as(usize, 4096) }) orelse return error.BufferAllocFailed;
                errdefer C.call(.qs_buffer_release, .{buf_a});
                const buf_b = C.call(.qs_buffer_alloc, .{ dev, @as(usize, 4096) }) orelse return error.BufferAllocFailed;
                errdefer C.call(.qs_buffer_release, .{buf_b});

                var inline_4k: [4096]u8 = undefined;
                for (&inline_4k, 0..) |*b, i| b.* = @truncate(i);

                return .{
                    .dev = dev,
                    .queue = queue,
                    .pso = pso,
                    .buf_a = buf_a,
                    .buf_b = buf_b,
                    .inline_4k = inline_4k,
                };
            }

            fn deinit(self: *@This()) void {
                C.call(.qs_buffer_release, .{self.buf_b});
                C.call(.qs_buffer_release, .{self.buf_a});
                C.call(.qs_pipeline_release, .{self.pso});
                C.call(.qs_queue_release, .{self.queue});
                C.call(.qs_device_release, .{self.dev});
            }
        };

        const WorkerResult = struct {
            err: ?anyerror = null,
            imp_hits: u64 = 0,
        };

        fn runInterleavedEncoder(h: *const Harness, unretained_cb: bool, concurrent_enc: bool) !void {
            const cb = C.call(.qs_cmdbuf_begin, .{
                h.queue,
                if (unretained_cb) @as(c_int, 1) else @as(c_int, 0),
            }) orelse return error.CmdBufCreateFailed;
            var cb_consumed = false;
            defer if (!cb_consumed) C.call(.qs_cmdbuf_release, .{cb});

            const enc = if (concurrent_enc)
                C.call(.qs_cmdbuf_begin_compute_concurrent, .{cb}) orelse return error.EncoderCreateFailed
            else
                C.call(.qs_cmdbuf_begin_compute, .{cb}) orelse return error.EncoderCreateFailed;

            // Interleaved full-encoder-lifetime window: 64 dispatches x up to 4 KiB set_bytes
            // forces Metal to grow its encoder storage buffer while exercising every HOT call
            // listed in `hot_names` (`packages/quickdevice/src/objc_pool.zig`), plus pooled
            // set_bytes and barrier_buffers, including both divisible and non-uniform
            // dispatch_threads branches.
            const InterleavedCtx = struct {
                h: *const Harness,
                enc: *anyopaque,
            };
            const count = try measureWindow(struct {
                fn body(c: InterleavedCtx) void {
                    const bufs = [_]*anyopaque{ c.h.buf_a, c.h.buf_b };
                    const offs = [_]usize{ 0, 0 };
                    C.hot(.qs_encoder_set_pso, .{ c.enc, c.h.pso });
                    C.hot(.qs_encoder_set_tgmem, .{ c.enc, @as(usize, 256), @as(u32, 0) });

                    for (0..64) |i| {
                        const byte_len: usize = if (i % 4 == 0) 4096 else if (i % 4 == 1) 1024 else if (i % 4 == 2) 256 else 16;
                        if ((i & 1) == 0) {
                            _ = C.hot(.qs_encoder_set_buffers, .{ c.enc, &bufs, &offs, @as(u32, 0), @as(u32, 2) });
                        } else {
                            C.hot(.qs_encoder_set_buffer, .{ c.enc, c.h.buf_a, @as(usize, 0), @as(u32, 0) });
                            C.hot(.qs_encoder_set_buffer, .{ c.enc, c.h.buf_b, @as(usize, 0), @as(u32, 1) });
                        }
                        C.call(.qs_encoder_set_bytes, .{ c.enc, @as(*const anyopaque, @ptrCast(&c.h.inline_4k)), byte_len, @as(u32, 2) });

                        switch (i % 3) {
                            0 => C.hot(.qs_encoder_dispatch_threadgroups, .{ c.enc, @as(u32, 2), @as(u32, 1), @as(u32, 1), @as(u32, 32), @as(u32, 1), @as(u32, 1) }),
                            // Divisible branch of qs_encoder_dispatch_threads (64 % 32 == 0).
                            1 => C.hot(.qs_encoder_dispatch_threads, .{ c.enc, @as(u32, 64), @as(u32, 1), @as(u32, 1), @as(u32, 32), @as(u32, 1), @as(u32, 1) }),
                            // Non-uniform branch of qs_encoder_dispatch_threads (37 % 32 != 0).
                            else => C.hot(.qs_encoder_dispatch_threads, .{ c.enc, @as(u32, 37), @as(u32, 1), @as(u32, 1), @as(u32, 32), @as(u32, 1), @as(u32, 1) }),
                        }
                        if ((i & 3) == 3) {
                            C.call(.qs_encoder_barrier_buffers, .{c.enc});
                        }
                    }
                }
            }.body, InterleavedCtx{ .h = h, .enc = enc });

            C.call(.qs_encoder_end, .{enc});
            cb_consumed = true;
            _ = C.call(.qs_cmdbuf_commit_and_wait, .{ cb, 0, null, null });

            if (count != 0) {
                std.debug.print(
                    "[objc-pool-gpu] FAIL interleaved window (unretained_cb={}, concurrent_enc={}): autoreleased {d} object(s)\n",
                    .{ unretained_cb, concurrent_enc, count },
                );
                return error.HotFunctionAutoreleased;
            }
        }

        fn runIsolatedHotOp(h: *const Harness, op: HotOp) !void {
            const cb = C.call(.qs_cmdbuf_begin, .{ h.queue, @as(c_int, 0) }) orelse return error.CmdBufCreateFailed;
            var cb_consumed = false;
            defer if (!cb_consumed) C.call(.qs_cmdbuf_release, .{cb});
            const enc = C.call(.qs_cmdbuf_begin_compute, .{cb}) orelse return error.EncoderCreateFailed;

            const OpCtx = struct {
                h: *const Harness,
                enc: *anyopaque,
                op: HotOp,
            };

            if (op == .qs_encoder_dispatch_threadgroups or op == .qs_encoder_dispatch_threads) {
                const setup_n = try measureWindow(struct {
                    fn body(c: OpCtx) void {
                        const bufs = [_]*anyopaque{ c.h.buf_a, c.h.buf_b };
                        const offs = [_]usize{ 0, 0 };
                        C.hot(.qs_encoder_set_pso, .{ c.enc, c.h.pso });
                        _ = C.hot(.qs_encoder_set_buffers, .{ c.enc, &bufs, &offs, @as(u32, 0), @as(u32, 2) });
                        C.call(.qs_encoder_set_bytes, .{ c.enc, @as(*const anyopaque, @ptrCast(&c.h.inline_4k)), @as(usize, 64), @as(u32, 2) });
                        C.hot(.qs_encoder_set_tgmem, .{ c.enc, @as(usize, 256), @as(u32, 0) });
                    }
                }.body, OpCtx{ .h = h, .enc = enc, .op = op });
                if (setup_n != 0) {
                    std.debug.print("[objc-pool-gpu] FAIL setup before '{s}': autoreleased {d} object(s)\n", .{ @tagName(op), setup_n });
                    return error.HotFunctionAutoreleased;
                }
            }

            const count = try measureWindow(struct {
                fn body(c: OpCtx) void {
                    const bufs = [_]*anyopaque{ c.h.buf_a, c.h.buf_b };
                    const offs = [_]usize{ 0, 0 };
                    switch (c.op) {
                        .qs_encoder_set_pso => C.hot(.qs_encoder_set_pso, .{ c.enc, c.h.pso }),
                        .qs_encoder_set_buffer => C.hot(.qs_encoder_set_buffer, .{ c.enc, c.h.buf_a, @as(usize, 0), @as(u32, 0) }),
                        .qs_encoder_set_buffers => _ = C.hot(.qs_encoder_set_buffers, .{ c.enc, &bufs, &offs, @as(u32, 0), @as(u32, 2) }),
                        .qs_encoder_set_tgmem => C.hot(.qs_encoder_set_tgmem, .{ c.enc, @as(usize, 256), @as(u32, 0) }),
                        .qs_encoder_dispatch_threadgroups => C.hot(.qs_encoder_dispatch_threadgroups, .{ c.enc, @as(u32, 1), @as(u32, 1), @as(u32, 1), @as(u32, 32), @as(u32, 1), @as(u32, 1) }),
                        .qs_encoder_dispatch_threads => {
                            C.hot(.qs_encoder_dispatch_threads, .{ c.enc, @as(u32, 64), @as(u32, 1), @as(u32, 1), @as(u32, 32), @as(u32, 1), @as(u32, 1) });
                            C.hot(.qs_encoder_dispatch_threads, .{ c.enc, @as(u32, 37), @as(u32, 1), @as(u32, 1), @as(u32, 32), @as(u32, 1), @as(u32, 1) });
                        },
                    }
                }
            }.body, OpCtx{ .h = h, .enc = enc, .op = op });

            C.call(.qs_encoder_end, .{enc});
            cb_consumed = true;
            _ = C.call(.qs_cmdbuf_commit_and_wait, .{ cb, 0, null, null });

            if (count != 0) {
                std.debug.print("[objc-pool-gpu] FAIL isolated op '{s}': autoreleased {d} object(s)\n", .{ @tagName(op), count });
                return error.HotFunctionAutoreleased;
            }
        }

        fn workerMain(res: *WorkerResult) void {
            workerMainImpl(res) catch |err| {
                res.err = err;
            };
        }

        fn workerMainImpl(res: *WorkerResult) !void {
            // 1. Prime this bare std.Thread's autorelease pool against EMPTY_POOL_PLACEHOLDER.
            const outer = objc_pool.pushForTest() orelse return error.NullOuterPoolToken;
            defer objc_pool.popForTest(outer);
            CP_measure.hot(.qs_metal_test_autorelease_cfdata, .{@as(u32, 0xCAFEBABE)});

            const check_tok = objc_pool.pushForTest() orelse return error.NullPoolToken;
            defer objc_pool.popForTest(check_tok);
            if (@intFromPtr(check_tok) == EMPTY_POOL_PLACEHOLDER) return error.ThreadNotPrimed;

            // 2. Control (run first): 64 distinct heap CFData autoreleases MUST measure exactly 64.
            const control_n = try measureWindow(struct {
                fn body(_: void) void {
                    for (0..64) |i| {
                        CP_measure.hot(.qs_metal_test_autorelease_cfdata, .{@as(u32, @intCast(i + 1))});
                    }
                }
            }.body, {});
            if (control_n != 64) {
                std.debug.print("[objc-pool-gpu] FAIL 64-object CFData control: got {d}, expected 64\n", .{control_n});
                return error.ControlMeasurementMismatch;
            }

            // Latch QS_EAGER_V2 from process environment via single-owner config path.
            var dev_obj = try qs.Device.initDefault();
            defer dev_obj.deinit();
            const eager_on = qs.device.isEagerV2Enabled();

            var h = try Harness.init();
            defer h.deinit();

            // 3. Red-first harness proof: unpooled -[MTLBuffer contents] MUST measure > 0; pooled MUST measure 0.
            const unpooled_n = try measureWindow(struct {
                fn body(buf: *anyopaque) void {
                    _ = CP_measure.hot(.qs_metal_test_unpooled_buffer_contents, .{buf});
                }
            }.body, h.buf_a);
            if (unpooled_n == 0) {
                std.debug.print("[objc-pool-gpu] FAIL red-first: unpooled -[MTLBuffer contents] measured 0\n", .{});
                return error.RedFirstFailedToDetectAutorelease;
            }

            const pooled_n = try measureWindow(struct {
                fn body(buf: *anyopaque) void {
                    _ = CP.call(.qs_metal_test_unpooled_buffer_contents, .{buf});
                }
            }.body, h.buf_a);
            if (pooled_n != 0) {
                std.debug.print("[objc-pool-gpu] FAIL pooled shim: expected 0, got {d}\n", .{pooled_n});
                return error.PooledCallLeakedAutorelease;
            }

            // 3b. Verify MTL_DEBUG_LAYER state matches the harness process configuration by
            //     inspecting the runtime ObjC class of `h.dev` (`MTLDebugDevice` vs AGX device).
            const is_dbg = CP.call(.qs_metal_test_is_debug_device, .{h.dev}) != 0;
            if (comptime gpu_opts.expect_debug_layer) {
                if (!is_dbg) {
                    std.debug.print("[objc-pool-gpu] FAIL: MTL_DEBUG_LAYER=1 requested but device is not an MTLDebugDevice\n", .{});
                    return error.MetalDebugLayerNotActive;
                }
            } else {
                if (is_dbg) {
                    std.debug.print("[objc-pool-gpu] FAIL: default process unexpectedly has MTLDebugDevice active\n", .{});
                    return error.UnexpectedMetalDebugLayer;
                }
            }

            // 4. Reset IMP hit probe, run one isolated window per HOT function first (so any
            //    per-op autorelease is named explicitly), then all 4 interleaved windows.
            metal.resetEagerImpHitsForTest();
            var any_hot_failed = false;
            inline for (std.meta.tags(HotOp)) |op| {
                runIsolatedHotOp(&h, op) catch {
                    any_hot_failed = true;
                };
            }
            for ([_]bool{ false, true }) |unret| {
                for ([_]bool{ false, true }) |conc| {
                    runInterleavedEncoder(&h, unret, conc) catch {
                        any_hot_failed = true;
                    };
                }
            }
            if (any_hot_failed) return error.HotFunctionAutoreleased;

            const hits = metal.eagerImpHitsForTest() orelse 0;
            res.imp_hits = hits;
            if (eager_on and hits == 0) {
                std.debug.print("[objc-pool-gpu] FAIL: QS_EAGER_V2=1 recorded 0 IMP hits\n", .{});
                return error.EagerImpPathNotExercised;
            }
            if (!eager_on and hits != 0) {
                std.debug.print("[objc-pool-gpu] FAIL: QS_EAGER_V2=0 recorded {d} IMP hits\n", .{hits});
                return error.UnexpectedEagerImpHits;
            }
        }
    };

    var res: S.WorkerResult = .{};
    const th = try std.Thread.spawn(.{}, S.workerMain, .{&res});
    th.join();
    if (res.err) |e| {
        std.debug.print("[objc-pool-gpu] workerMainImpl failed with error.{s} (last_err={s})\n", .{
            @errorName(e),
            if (S.C.call(.qs_metal_last_error, .{})) |p| std.mem.span(p) else "<none>",
        });
        return e;
    }
}
