// SPDX-License-Identifier: Apache-2.0
//! Isolated fresh-process tests for the single-owner write-once `QS_EAGER_V2` process toggle
//! (T-TOGGLE-1 and T-TOGGLE-2; zero `fork()`, each test runs in its own `exec()`ed process).

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");

const MockHooks = struct {
    var fake_dev: u8 = 0;
    var fake_stream: u8 = 0;
    var fake_cb: u8 = 0;
    var fake_enc: u8 = 0;
    var dev_init_calls: usize = 0;
    var pso_calls: usize = 0;
    var tgmem_zeros: usize = 0;
    var last_tgmem_len: usize = 999;
    var last_tgmem_idx: u32 = 999;
    var fail_dev_init: bool = false;
    var fail_stream_create: bool = false;

    fn reset() void {
        dev_init_calls = 0;
        pso_calls = 0;
        tgmem_zeros = 0;
        last_tgmem_len = 999;
        last_tgmem_idx = 999;
        fail_dev_init = false;
        fail_stream_create = false;
    }

    fn devInit(_: *qs.DeviceInfo) qs.Error!*anyopaque {
        dev_init_calls += 1;
        if (fail_dev_init) return qs.Error.NoMetalDevice;
        return @ptrCast(&fake_dev);
    }
    fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
        if (fail_stream_create) return qs.Error.QueueCreateFailed;
        return @ptrCast(&fake_stream);
    }
    fn noopRel(_: *anyopaque) void {}
    fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
        return @ptrCast(&fake_cb);
    }
    fn cmdBeginCompute(_: *anyopaque) qs.Error!*anyopaque {
        return @ptrCast(&fake_enc);
    }
    fn cmdCommitAsync(_: *anyopaque) qs.Error!void {}
    fn cmdWait(_: *anyopaque) qs.Error!qs.GpuTiming {
        return .{};
    }
    fn encSetPso(_: *anyopaque, _: *anyopaque) void {
        pso_calls += 1;
    }
    fn encSetBuffer(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
    fn encSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
    fn encSetSharedMem(_: *anyopaque, len: usize, idx: u32) void {
        last_tgmem_len = len;
        last_tgmem_idx = idx;
        if (len == 0) tgmem_zeros += 1;
    }
    fn encBarrier(_: *anyopaque) void {}
    fn encDispatchTG(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
    fn encDispatchT(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
    fn encEnd(_: *anyopaque) void {}
    fn lastErr() []const u8 {
        return "mock-backend-err";
    }
};

fn makeMockVTable() qs.backend.VTable {
    var vt = qs.backend.metal.vtable;
    vt.kind = .cuda; // headless mock
    vt.deviceInitDefault = MockHooks.devInit;
    vt.deviceRelease = MockHooks.noopRel;
    vt.streamCreate = MockHooks.streamCreate;
    vt.streamRelease = MockHooks.noopRel;
    vt.cmdBegin = MockHooks.cmdBegin;
    vt.cmdBeginCompute = MockHooks.cmdBeginCompute;
    vt.cmdBeginComputeConcurrent = null;
    vt.cmdCommitAsync = MockHooks.cmdCommitAsync;
    vt.cmdWait = MockHooks.cmdWait;
    vt.cmdCommitAndWait = MockHooks.cmdWait;
    vt.cmdRelease = MockHooks.noopRel;
    vt.encSetKernel = MockHooks.encSetPso;
    vt.encSetBuffer = MockHooks.encSetBuffer;
    vt.encSetBytes = MockHooks.encSetBytes;
    vt.encSetSharedMem = MockHooks.encSetSharedMem;
    vt.encBarrier = MockHooks.encBarrier;
    vt.encLaunchBlocks = MockHooks.encDispatchTG;
    vt.encLaunchThreads = MockHooks.encDispatchT;
    vt.encEnd = MockHooks.encEnd;
    vt.lastError = MockHooks.lastErr;
    return vt;
}

test "T-TOGGLE-1 latch-off" {
    MockHooks.reset();
    var vt = makeMockVTable();

    // 1. First Device init reads process env (QS_EAGER_V2=0) and latches `false`.
    var dev1 = try qs.Device.initWithVTable(&vt);
    defer dev1.deinit();
    try std.testing.expectEqual(@as(usize, 1), MockHooks.dev_init_calls);
    try std.testing.expect(!qs.device.isEagerV2Enabled());

    // 2. Matching repeat succeeds (idempotent).
    var dev2 = try qs.Device.initWithVTable(&vt);
    defer dev2.deinit();
    try std.testing.expectEqual(@as(usize, 2), MockHooks.dev_init_calls);

    // 3. Opposite value is refused by `latchEagerV2` as a returned error only (no second stored error slot).
    try std.testing.expectError(qs.Error.InvalidEnvValue, qs.device.latchEagerV2(true));
    try std.testing.expect(!qs.device.isEagerV2Enabled());
    try std.testing.expectEqualStrings("", qs.lastEnvError());

    // 4. Subsequent unrelated backend failure is never shadowed by a stale conflict error.
    MockHooks.fail_stream_create = true;
    try std.testing.expectError(qs.Error.QueueCreateFailed, dev1.createStream());
    try std.testing.expectEqualStrings("", qs.lastEnvError());
    try std.testing.expectEqualStrings("mock-backend-err", qs.device.lastErrorFor(&vt));
    MockHooks.fail_stream_create = false;

    // 5. Encoder baseline path: locked `verifyLive`, NO PSO dedup, always-on sticky tgmem reset + K05 + tgmem OOB.
    var pso_a_raw: u8 = 0;
    var pso_b_raw: u8 = 0;
    const pso_a: qs.Pipeline = .{ .vt = &vt, .raw = @ptrCast(&pso_a_raw), .max_tg_threads = 256, .simd_width = 32, .math_mode = .fast };
    const pso_b: qs.Pipeline = .{ .vt = &vt, .raw = @ptrCast(&pso_b_raw), .max_tg_threads = 256, .simd_width = 32, .math_mode = .fast };
    var stream = try dev1.createStream();
    defer stream.deinit();

    qs.encoder.resetVerifyLiveStatsForTest();
    var cb = try qs.CommandBuffer.begin(stream, false);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();
    try std.testing.expectError(qs.Error.FunctionNotFound, enc.dispatchThreads(.{ 1, 1, 1 }, .{ 1, 1, 1 }));
    try std.testing.expectError(qs.Error.BufferSlotOverflow, enc.setThreadgroupMemory(256, qs.types.MAX_METAL_BUFFERS));
    enc.setPipeline(pso_a);
    enc.setPipeline(pso_a); // NOT deduped when off
    try std.testing.expectEqual(@as(usize, 2), MockHooks.pso_calls);
    try enc.setThreadgroupMemory(16384, 0);
    try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 32, 1, 1 });
    enc.setPipeline(pso_b);
    try std.testing.expectEqual(@as(usize, 3), MockHooks.pso_calls);
    try std.testing.expectEqual(@as(usize, 1), MockHooks.tgmem_zeros);
    try std.testing.expectEqual(@as(u32, 0), MockHooks.last_tgmem_idx);

    const vstats = qs.encoder.verifyLiveStatsForTest();
    try std.testing.expectEqual(@as(u64, 0), vstats.fast_hits);
    try std.testing.expect(vstats.locked_hits > 0);
}

test "T-TOGGLE-1 latch-on" {
    MockHooks.reset();
    var vt = makeMockVTable();

    // 1. First Device init reads process env (QS_EAGER_V2=1) and latches `true`.
    var dev1 = try qs.Device.initWithVTable(&vt);
    defer dev1.deinit();
    try std.testing.expectEqual(@as(usize, 1), MockHooks.dev_init_calls);
    try std.testing.expect(qs.device.isEagerV2Enabled());

    // 2. Matching repeat succeeds.
    var dev2 = try qs.Device.initWithVTable(&vt);
    defer dev2.deinit();
    try std.testing.expectEqual(@as(usize, 2), MockHooks.dev_init_calls);

    // 3. Opposite value refused as a returned error only (no second stored error slot).
    try std.testing.expectError(qs.Error.InvalidEnvValue, qs.device.latchEagerV2(false));
    try std.testing.expect(qs.device.isEagerV2Enabled());
    try std.testing.expectEqualStrings("", qs.lastEnvError());

    // 4. Encoder eager path: lock-free `verifyLive`, PSO dedup, sticky tgmem reset, fresh cache on enc2.
    var pso_a_raw: u8 = 0;
    var pso_b_raw: u8 = 0;
    const pso_a: qs.Pipeline = .{ .vt = &vt, .raw = @ptrCast(&pso_a_raw), .max_tg_threads = 256, .simd_width = 32, .math_mode = .fast };
    const pso_b: qs.Pipeline = .{ .vt = &vt, .raw = @ptrCast(&pso_b_raw), .max_tg_threads = 256, .simd_width = 32, .math_mode = .fast };
    var stream = try dev1.createStream();
    defer stream.deinit();

    qs.encoder.resetVerifyLiveStatsForTest();
    var cb = try qs.CommandBuffer.begin(stream, false);
    defer cb.release();
    {
        var enc = try cb.beginCompute();
        defer enc.end();
        try std.testing.expectError(qs.Error.FunctionNotFound, enc.dispatchThreads(.{ 1, 1, 1 }, .{ 1, 1, 1 }));
        try std.testing.expectError(qs.Error.BufferSlotOverflow, enc.setThreadgroupMemory(256, qs.types.MAX_METAL_BUFFERS));

        enc.setPipeline(pso_a);
        enc.setPipeline(pso_a); // deduped!
        try std.testing.expectEqual(@as(usize, 1), MockHooks.pso_calls);

        try enc.setThreadgroupMemory(16384, 0);
        try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 32, 1, 1 });
        try std.testing.expectEqual(@as(usize, 0), MockHooks.tgmem_zeros);

        // Same-PSO 2nd dispatch preserves slot 0.
        try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 32, 1, 1 });
        try std.testing.expectEqual(@as(usize, 0), MockHooks.tgmem_zeros);

        // Switch to pso_b resets stale slot 0.
        enc.setPipeline(pso_b);
        try std.testing.expectEqual(@as(usize, 2), MockHooks.pso_calls);
        try std.testing.expectEqual(@as(usize, 1), MockHooks.tgmem_zeros);
        try std.testing.expectEqual(@as(usize, 0), MockHooks.last_tgmem_len);
        try std.testing.expectEqual(@as(u32, 0), MockHooks.last_tgmem_idx);

        // Bind slot 1 on pso_b, dispatch, bind slot 2 before switching back to pso_a: only slot 1 resets.
        try enc.setThreadgroupMemory(8192, 1);
        try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 32, 1, 1 });
        try enc.setThreadgroupMemory(4096, 2);
        enc.setPipeline(pso_a);
        try std.testing.expectEqual(@as(usize, 3), MockHooks.pso_calls);
        try std.testing.expectEqual(@as(usize, 2), MockHooks.tgmem_zeros);
        try std.testing.expectEqual(@as(u32, 1), MockHooks.last_tgmem_idx);
    }

    // Encoder 2 on same CB starts with fresh last_pso cache.
    {
        var enc2 = try cb.beginCompute();
        defer enc2.end();
        enc2.setPipeline(pso_a);
        try std.testing.expectEqual(@as(usize, 4), MockHooks.pso_calls);
        try enc2.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 32, 1, 1 });
    }

    const vstats = qs.encoder.verifyLiveStatsForTest();
    try std.testing.expect(vstats.fast_hits > 0);
    try std.testing.expectEqual(@as(u64, 0), vstats.locked_hits);
}

test "T-TOGGLE-1 failed-init-no-latch" {
    MockHooks.reset();
    var vt = makeMockVTable();

    // Failing `deviceInitDefault` under process env `QS_EAGER_V2=1` MUST NOT latch the toggle.
    MockHooks.fail_dev_init = true;
    try std.testing.expectError(qs.Error.NoMetalDevice, qs.Device.initWithVTable(&vt));
    try std.testing.expectEqual(@as(usize, 1), MockHooks.dev_init_calls);
    try std.testing.expect(!qs.device.isEagerV2Enabled());

    // Because failed init did not latch, latching the opposite value (`false`) succeeds.
    try qs.device.latchEagerV2(false);
    try std.testing.expect(!qs.device.isEagerV2Enabled());

    // Now latched to `false`, so `Device.initWithVTable` (reading process env `QS_EAGER_V2=1`)
    // is refused with `InvalidEnvValue` WITHOUT calling `vt.deviceInitDefault`, and stores no
    // stale conflict message in `lastEnvError()`.
    MockHooks.fail_dev_init = false;
    try std.testing.expectError(qs.Error.InvalidEnvValue, qs.Device.initWithVTable(&vt));
    try std.testing.expectEqual(@as(usize, 1), MockHooks.dev_init_calls);
    try std.testing.expectEqualStrings("", qs.lastEnvError());
}

test "T-TOGGLE-2 c-latch-off" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    // Latch Metal C mirror directly to `false`.
    try std.testing.expect(qs.backend.metal.latchEagerV2(false));
    try std.testing.expect(qs.backend.metal.latchEagerV2(false));
    try std.testing.expect(!qs.backend.metal.latchEagerV2(true));

    // C-first ordering: attempting to latch Zig `true` fails closed WITHOUT corrupting Zig state!
    try std.testing.expectError(qs.Error.InvalidEnvValue, qs.device.latchEagerV2(true));
    try std.testing.expect(!qs.device.isEagerV2Enabled());
    // Matching `false` still succeeds cleanly.
    try qs.device.latchEagerV2(false);
    try std.testing.expect(!qs.device.isEagerV2Enabled());
}

test "T-TOGGLE-2 c-latch-on" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    // Latch Metal C mirror directly to `true`.
    try std.testing.expect(qs.backend.metal.latchEagerV2(true));
    try std.testing.expect(qs.backend.metal.latchEagerV2(true));
    try std.testing.expect(!qs.backend.metal.latchEagerV2(false));

    // C-first ordering: attempting to latch Zig `false` fails closed WITHOUT corrupting Zig state!
    try std.testing.expectError(qs.Error.InvalidEnvValue, qs.device.latchEagerV2(false));
    try std.testing.expect(!qs.device.isEagerV2Enabled());
    // Matching `true` still succeeds cleanly and brings Zig into lockstep with C.
    try qs.device.latchEagerV2(true);
    try std.testing.expect(qs.device.isEagerV2Enabled());
}
