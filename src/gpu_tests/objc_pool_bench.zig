// SPDX-License-Identifier: Apache-2.0
//! ReleaseFast microbenchmark for `objc_pool` (`#906`): measures `qs_encoder_set_bytes`
//! (64 B and 4096 B) and `qs_encoder_barrier_buffers`, pooled (`C.call`) vs unpooled
//! (`C_bench.hot`), reporting ns/call and us per 1000-dispatch command buffer under both
//! `QS_EAGER_V2=0` and `QS_EAGER_V2=1`.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const objc_pool = @import("objc_pool");

test "bench: objc_pool set_bytes and barrier_buffers pooled vs unpooled" {
    if (comptime builtin.os.tag != .macos) return;

    const S = struct {
        const metal = qs.backend.metal;
        const C = metal.c.C;
        const CB = metal.c.C_bench;

        const CALLS_PER_CB: usize = 1000;
        const WARMUP_CBS: usize = 5;
        const MEASURED_CBS: usize = 50;

        fn monoNs() i128 {
            return std.Io.Clock.awake.now(std.testing.io).nanoseconds;
        }

        fn benchOp(
            queue: *anyopaque,
            concurrent: bool,
            comptime op_kind: enum { set_bytes_64, set_bytes_4096, barrier },
            comptime pooled: bool,
            payload: *const [4096]u8,
        ) !f64 {
            // Prime thread outer pool so unpooled arm runs on a realistic primed thread.
            const outer = objc_pool.pushForTest();
            defer if (outer) |o| objc_pool.popForTest(o);

            var total_ns: i128 = 0;
            for (0..(WARMUP_CBS + MEASURED_CBS)) |iter| {
                const cb = C.call(.qs_cmdbuf_begin, .{ queue, @as(c_int, 1) }) orelse return error.CmdBufCreateFailed;
                defer C.call(.qs_cmdbuf_release, .{cb});
                const enc = if (concurrent)
                    C.call(.qs_cmdbuf_begin_compute_concurrent, .{cb}) orelse return error.EncoderCreateFailed
                else
                    C.call(.qs_cmdbuf_begin_compute, .{cb}) orelse return error.EncoderCreateFailed;

                const t0 = monoNs();
                for (0..CALLS_PER_CB) |_| {
                    switch (op_kind) {
                        .set_bytes_64 => {
                            if (pooled)
                                C.call(.qs_encoder_set_bytes, .{ enc, @as(*const anyopaque, @ptrCast(payload)), @as(usize, 64), @as(u32, 0) })
                            else
                                CB.hot(.qs_encoder_set_bytes, .{ enc, @as(*const anyopaque, @ptrCast(payload)), @as(usize, 64), @as(u32, 0) });
                        },
                        .set_bytes_4096 => {
                            if (pooled)
                                C.call(.qs_encoder_set_bytes, .{ enc, @as(*const anyopaque, @ptrCast(payload)), @as(usize, 4096), @as(u32, 0) })
                            else
                                CB.hot(.qs_encoder_set_bytes, .{ enc, @as(*const anyopaque, @ptrCast(payload)), @as(usize, 4096), @as(u32, 0) });
                        },
                        .barrier => {
                            if (pooled)
                                C.call(.qs_encoder_barrier_buffers, .{enc})
                            else
                                CB.hot(.qs_encoder_barrier_buffers, .{enc});
                        },
                    }
                }
                const t1 = monoNs();
                C.call(.qs_encoder_end, .{enc});
                if (iter >= WARMUP_CBS) {
                    total_ns += (t1 - t0);
                }
            }
            const total_calls: f64 = @floatFromInt(MEASURED_CBS * CALLS_PER_CB);
            return @as(f64, @floatFromInt(total_ns)) / total_calls;
        }
    };

    var dev_obj = try qs.Device.initDefault();
    defer dev_obj.deinit();
    const eager = qs.device.isEagerV2Enabled();

    const dev = S.C.call(.qs_device_default, .{}) orelse return error.NoMetalDevice;
    defer S.C.call(.qs_device_release, .{dev});
    const queue = S.C.call(.qs_queue_create, .{ dev, @as(c_int, 0) }) orelse return error.QueueCreateFailed;
    defer S.C.call(.qs_queue_release, .{queue});

    var payload: [4096]u8 = undefined;
    for (&payload, 0..) |*b, i| b.* = @truncate(i);

    // Interleaved A/B/B/A per op to cancel frequency drift.
    const sb64_u1 = try S.benchOp(queue, true, .set_bytes_64, false, &payload);
    const sb64_p1 = try S.benchOp(queue, true, .set_bytes_64, true, &payload);
    const sb64_p2 = try S.benchOp(queue, true, .set_bytes_64, true, &payload);
    const sb64_u2 = try S.benchOp(queue, true, .set_bytes_64, false, &payload);
    const sb64_u = (sb64_u1 + sb64_u2) * 0.5;
    const sb64_p = (sb64_p1 + sb64_p2) * 0.5;

    const sb4k_u1 = try S.benchOp(queue, true, .set_bytes_4096, false, &payload);
    const sb4k_p1 = try S.benchOp(queue, true, .set_bytes_4096, true, &payload);
    const sb4k_p2 = try S.benchOp(queue, true, .set_bytes_4096, true, &payload);
    const sb4k_u2 = try S.benchOp(queue, true, .set_bytes_4096, false, &payload);
    const sb4k_u = (sb4k_u1 + sb4k_u2) * 0.5;
    const sb4k_p = (sb4k_p1 + sb4k_p2) * 0.5;

    const bar_u1 = try S.benchOp(queue, true, .barrier, false, &payload);
    const bar_p1 = try S.benchOp(queue, true, .barrier, true, &payload);
    const bar_p2 = try S.benchOp(queue, true, .barrier, true, &payload);
    const bar_u2 = try S.benchOp(queue, true, .barrier, false, &payload);
    const bar_u = (bar_u1 + bar_u2) * 0.5;
    const bar_p = (bar_p1 + bar_p2) * 0.5;

    std.debug.print(
        \\[objc-pool-bench] QS_EAGER_V2={d} (ReleaseFast, 1000-dispatch concurrent CB, ABBA x 50 CBs):
        \\  qs_encoder_set_bytes(64B)    : unpooled={d:.1} ns/call  pooled={d:.1} ns/call  delta={d:.1} ns/call  ({d:.1} us / 1000-dispatch CB)
        \\  qs_encoder_set_bytes(4096B)  : unpooled={d:.1} ns/call  pooled={d:.1} ns/call  delta={d:.1} ns/call  ({d:.1} us / 1000-dispatch CB)
        \\  qs_encoder_barrier_buffers   : unpooled={d:.1} ns/call  pooled={d:.1} ns/call  delta={d:.1} ns/call  ({d:.1} us / 1000-dispatch CB)
        \\
    , .{
        @as(u8, if (eager) 1 else 0),
        sb64_u, sb64_p, sb64_p - sb64_u, (sb64_p - sb64_u),
        sb4k_u, sb4k_p, sb4k_p - sb4k_u, (sb4k_p - sb4k_u),
        bar_u,  bar_p,  bar_p - bar_u,   (bar_p - bar_u),
    });
}
