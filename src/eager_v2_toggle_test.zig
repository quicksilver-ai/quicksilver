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
    var last_cfg_flags: u32 = 0xffff_ffff;

    fn reset() void {
        dev_init_calls = 0;
        pso_calls = 0;
        tgmem_zeros = 0;
        last_tgmem_len = 999;
        last_tgmem_idx = 999;
        fail_dev_init = false;
        fail_stream_create = false;
        last_cfg_flags = 0xffff_ffff;
    }

    fn devInit(cfg: qs.backend.BackendConfig, _: *qs.DeviceInfo) qs.Error!*anyopaque {
        dev_init_calls += 1;
        last_cfg_flags = cfg.flags;
        if ((cfg.flags & ~qs.backend.BACKEND_CONFIG_FLAG_EAGER_V2) != 0) return qs.Error.InvalidEnvValue;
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
    fn cmdWait(_: *anyopaque, _: u64) qs.Error!qs.GpuTiming {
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

fn makeTestFacts() !*qs.DeviceFacts {
    var prof: qs.quickdevice.DeviceProfile = .{};
    defer prof.deinit(std.testing.allocator);
    try prof.setField(std.testing.allocator, .page_size, 16384, .host);
    try prof.setField(std.testing.allocator, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(std.testing.allocator, .recommended_working_set_bytes, 128 * 1024 * 1024, .host);
    return qs.device_facts.initForTest(&prof);
}

test "T-TOGGLE-1 latch-off" {
    MockHooks.reset();
    var vt = makeMockVTable();
    const facts = try makeTestFacts();
    defer qs.device_facts.deinitForTest(facts);

    // 1. First Device init reads process env (QS_EAGER_V2=0) and latches `false`.
    var dev1 = try qs.Device.initForTest(&vt, facts);
    defer dev1.deinit();
    try std.testing.expectEqual(@as(usize, 1), MockHooks.dev_init_calls);
    try std.testing.expectEqual(@as(u32, 0), MockHooks.last_cfg_flags);
    try std.testing.expect(!qs.device.isEagerV2Enabled());

    // 2. Matching repeat succeeds (idempotent).
    var dev2 = try qs.Device.initForTest(&vt, facts);
    defer dev2.deinit();
    try std.testing.expectEqual(@as(usize, 2), MockHooks.dev_init_calls);

    // 3. Opposite value is refused by `Device.initForTest` (via `config.setForTest`) as a returned error only (no second stored error slot).
    try qs.config.setForTest((qs.EnvConfig{}).withOverride(.eager_v2, true));
    try std.testing.expectError(qs.Error.InvalidEnvValue, qs.Device.initForTest(&vt, facts));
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
    const pso_a: qs.Pipeline = .{ .vt = &vt, .raw = @ptrCast(&pso_a_raw), .max_tg_threads = 256, .simd_width = 32, .static_tg_memory_bytes = null, .math_mode = .fast };
    const pso_b: qs.Pipeline = .{ .vt = &vt, .raw = @ptrCast(&pso_b_raw), .max_tg_threads = 256, .simd_width = 32, .static_tg_memory_bytes = null, .math_mode = .fast };
    var stream = try dev1.createStream();
    defer stream.deinit();

    qs.encoder.resetVerifyLiveStatsForTest();
    const tt = qs.op_contract.mintTestTicket();
    var cb = try qs.CommandBuffer.begin(stream, false);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();
    try std.testing.expectError(qs.Error.FunctionNotFound, enc.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
    try std.testing.expectError(qs.Error.BufferSlotOverflow, enc.setThreadgroupMemory(256, qs.types.MAX_METAL_BUFFERS));
    try enc.bindPipeline(tt, pso_a);
    try enc.bindPipeline(tt, pso_a); // NOT deduped when off
    try std.testing.expectEqual(@as(usize, 2), MockHooks.pso_calls);
    try enc.setThreadgroupMemory(16384, 0);
    try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
    try enc.bindPipeline(tt, pso_b);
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
    const facts = try makeTestFacts();
    defer qs.device_facts.deinitForTest(facts);

    // 1. First Device init reads process env (QS_EAGER_V2=1) and latches `true`.
    var dev1 = try qs.Device.initForTest(&vt, facts);
    defer dev1.deinit();
    try std.testing.expectEqual(@as(usize, 1), MockHooks.dev_init_calls);
    try std.testing.expectEqual(qs.backend.BACKEND_CONFIG_FLAG_EAGER_V2, MockHooks.last_cfg_flags);
    try std.testing.expect(qs.device.isEagerV2Enabled());

    // 2. Matching repeat succeeds.
    var dev2 = try qs.Device.initForTest(&vt, facts);
    defer dev2.deinit();
    try std.testing.expectEqual(@as(usize, 2), MockHooks.dev_init_calls);

    // 3. Opposite value refused as a returned error only (no second stored error slot).
    try qs.config.setForTest((qs.EnvConfig{}).withOverride(.eager_v2, false));
    try std.testing.expectError(qs.Error.InvalidEnvValue, qs.Device.initForTest(&vt, facts));
    try std.testing.expect(qs.device.isEagerV2Enabled());
    try std.testing.expectEqualStrings("", qs.lastEnvError());

    // 4. Encoder eager path: lock-free `verifyLive`, PSO dedup, sticky tgmem reset, fresh cache on enc2.
    var pso_a_raw: u8 = 0;
    var pso_b_raw: u8 = 0;
    const pso_a: qs.Pipeline = .{ .vt = &vt, .raw = @ptrCast(&pso_a_raw), .max_tg_threads = 256, .simd_width = 32, .static_tg_memory_bytes = null, .math_mode = .fast };
    const pso_b: qs.Pipeline = .{ .vt = &vt, .raw = @ptrCast(&pso_b_raw), .max_tg_threads = 256, .simd_width = 32, .static_tg_memory_bytes = null, .math_mode = .fast };
    var stream = try dev1.createStream();
    defer stream.deinit();

    qs.encoder.resetVerifyLiveStatsForTest();
    const tt = qs.op_contract.mintTestTicket();
    var cb = try qs.CommandBuffer.begin(stream, false);
    defer cb.release();
    {
        var enc = try cb.beginCompute();
        defer enc.end();
        try std.testing.expectError(qs.Error.FunctionNotFound, enc.launchThreads(tt, .{ 1, 1, 1 }, .{ 1, 1, 1 }));
        try std.testing.expectError(qs.Error.BufferSlotOverflow, enc.setThreadgroupMemory(256, qs.types.MAX_METAL_BUFFERS));

        try enc.bindPipeline(tt, pso_a);
        try enc.bindPipeline(tt, pso_a); // deduped!
        try std.testing.expectEqual(@as(usize, 1), MockHooks.pso_calls);

        try enc.setThreadgroupMemory(16384, 0);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        try std.testing.expectEqual(@as(usize, 0), MockHooks.tgmem_zeros);

        // Same-PSO 2nd dispatch preserves slot 0.
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        try std.testing.expectEqual(@as(usize, 0), MockHooks.tgmem_zeros);

        // Switch to pso_b resets stale slot 0.
        try enc.bindPipeline(tt, pso_b);
        try std.testing.expectEqual(@as(usize, 2), MockHooks.pso_calls);
        try std.testing.expectEqual(@as(usize, 1), MockHooks.tgmem_zeros);
        try std.testing.expectEqual(@as(usize, 0), MockHooks.last_tgmem_len);
        try std.testing.expectEqual(@as(u32, 0), MockHooks.last_tgmem_idx);

        // Bind slot 1 on pso_b, dispatch, bind slot 2 before switching back to pso_a: only slot 1 resets.
        try enc.setThreadgroupMemory(8192, 1);
        try enc.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
        try enc.setThreadgroupMemory(4096, 2);
        try enc.bindPipeline(tt, pso_a);
        try std.testing.expectEqual(@as(usize, 3), MockHooks.pso_calls);
        try std.testing.expectEqual(@as(usize, 2), MockHooks.tgmem_zeros);
        try std.testing.expectEqual(@as(u32, 1), MockHooks.last_tgmem_idx);
    }

    // Encoder 2 on same CB starts with fresh last_pso cache.
    {
        var enc2 = try cb.beginCompute();
        defer enc2.end();
        try enc2.bindPipeline(tt, pso_a);
        try std.testing.expectEqual(@as(usize, 4), MockHooks.pso_calls);
        try enc2.launchThreadgroups(tt, .{ 1, 1, 1 }, .{ 32, 1, 1 });
    }

    const vstats = qs.encoder.verifyLiveStatsForTest();
    try std.testing.expect(vstats.fast_hits > 0);
    try std.testing.expectEqual(@as(u64, 0), vstats.locked_hits);
}

test "T-TOGGLE-1 failed-init-no-latch" {
    MockHooks.reset();
    var vt = makeMockVTable();
    const facts = try makeTestFacts();
    defer qs.device_facts.deinitForTest(facts);

    // Failing `deviceInitDefault` under process env `QS_EAGER_V2=1` MUST NOT latch the toggle.
    MockHooks.fail_dev_init = true;
    try std.testing.expectError(qs.Error.NoMetalDevice, qs.Device.initForTest(&vt, facts));
    try std.testing.expectEqual(@as(usize, 1), MockHooks.dev_init_calls);
    try std.testing.expectEqual(qs.backend.BACKEND_CONFIG_FLAG_EAGER_V2, MockHooks.last_cfg_flags);
    try std.testing.expect(!qs.device.isEagerV2Enabled());

    // Because failed init did not latch, latching the opposite value (`false`) via a clean init succeeds.
    MockHooks.fail_dev_init = false;
    try qs.config.setForTest((qs.EnvConfig{}).withOverride(.eager_v2, false));
    var dev_off = try qs.Device.initForTest(&vt, facts);
    defer dev_off.deinit();
    try std.testing.expect(!qs.device.isEagerV2Enabled());
    try std.testing.expectEqual(@as(usize, 2), MockHooks.dev_init_calls);

    // Now latched to `false`, so a subsequent `Device.initForTest` with `eager_v2 = true`
    // is refused with `InvalidEnvValue` WITHOUT calling `vt.deviceInitDefault`, and stores no
    // stale conflict message in `lastEnvError()`.
    try qs.config.setForTest((qs.EnvConfig{}).withOverride(.eager_v2, true));
    try std.testing.expectError(qs.Error.InvalidEnvValue, qs.Device.initForTest(&vt, facts));
    try std.testing.expectEqual(@as(usize, 2), MockHooks.dev_init_calls);
    try std.testing.expectEqualStrings("", qs.lastEnvError());
}

fn makeHeadlessCLatchVTable(calls_out: *usize) qs.backend.VTable {
    const H = struct {
        var calls_ptr: ?*usize = null;
        var fake_dev: u8 = 0;
        fn devInit(cfg: qs.backend.BackendConfig, out_info: *qs.DeviceInfo) qs.Error!*anyopaque {
            if (calls_ptr) |p| p.* += 1;
            const eager_v2 = try qs.backend.backendConfigEagerV2(cfg);
            if (!qs.backend.metal.latchEagerV2ForTest(eager_v2)) return qs.Error.InvalidEnvValue;
            out_info.* = .{ .backend = .metal };
            return @ptrCast(&fake_dev);
        }
    };
    H.calls_ptr = calls_out;
    var vt = makeMockVTable();
    vt.kind = .metal;
    vt.deviceInitDefault = H.devInit;
    return vt;
}

test "T-TOGGLE-2 c-latch-off" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    // Verify the test environment parsed QS_EAGER_V2=1 cleanly before probing C-mirror conflict.
    const snap = try qs.config.snapshot();
    try std.testing.expect(snap.eager_v2);
    try std.testing.expectEqualStrings("", qs.lastEnvError());

    // Latch Metal C mirror directly to `false` (100% headless, zero Metal GPU open).
    try std.testing.expect(qs.backend.metal.latchEagerV2ForTest(false));
    try std.testing.expect(qs.backend.metal.latchEagerV2ForTest(false));
    try std.testing.expect(!qs.backend.metal.latchEagerV2ForTest(true));

    // Headless vtable whose deviceInitDefault latches the Metal C mirror (under QS_EAGER_V2=1)
    // must fail closed with `InvalidEnvValue` WITHOUT latching host state.
    const facts = try makeTestFacts();
    defer qs.device_facts.deinitForTest(facts);
    var init_calls: usize = 0;
    const vt = makeHeadlessCLatchVTable(&init_calls);
    try std.testing.expectError(qs.Error.InvalidEnvValue, qs.Device.initForTest(&vt, facts));
    try std.testing.expectEqual(@as(usize, 1), init_calls);
    try std.testing.expectEqualStrings("", qs.lastEnvError());
    try std.testing.expect(!qs.device.isEagerV2Enabled());
    // Host remained unlatched, so latching matching `false` via Device.initForTest succeeds cleanly.
    try qs.config.setForTest((qs.EnvConfig{}).withOverride(.eager_v2, false));
    var ok_dev = try qs.Device.initForTest(&vt, facts);
    defer ok_dev.deinit();
    try std.testing.expect(!qs.device.isEagerV2Enabled());
}

test "T-TOGGLE-2 c-latch-on" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    // Verify the test environment parsed QS_EAGER_V2=0 cleanly before probing C-mirror conflict.
    const snap = try qs.config.snapshot();
    try std.testing.expect(!snap.eager_v2);
    try std.testing.expectEqualStrings("", qs.lastEnvError());

    // Latch Metal C mirror directly to `true` (100% headless, zero Metal GPU open).
    try std.testing.expect(qs.backend.metal.latchEagerV2ForTest(true));
    try std.testing.expect(qs.backend.metal.latchEagerV2ForTest(true));
    try std.testing.expect(!qs.backend.metal.latchEagerV2ForTest(false));

    // Headless vtable whose deviceInitDefault latches the Metal C mirror (under QS_EAGER_V2=0)
    // must fail closed with `InvalidEnvValue` WITHOUT latching host state.
    const facts = try makeTestFacts();
    defer qs.device_facts.deinitForTest(facts);
    var init_calls: usize = 0;
    const vt = makeHeadlessCLatchVTable(&init_calls);
    try std.testing.expectError(qs.Error.InvalidEnvValue, qs.Device.initForTest(&vt, facts));
    try std.testing.expectEqual(@as(usize, 1), init_calls);
    try std.testing.expectEqualStrings("", qs.lastEnvError());
    try std.testing.expect(!qs.device.isEagerV2Enabled());
    // Host remained unlatched, so latching matching `true` via Device.initForTest succeeds cleanly.
    try qs.config.setForTest((qs.EnvConfig{}).withOverride(.eager_v2, true));
    var ok_dev = try qs.Device.initForTest(&vt, facts);
    defer ok_dev.deinit();
    try std.testing.expect(qs.device.isEagerV2Enabled());
}

test "ENV-O #740 fresh-process Device.initBackend scans QUICKSILVER_BACKEND_PATH" {
    // First runtime call in a fresh OS process (zero prior config load or discoverBackends()):
    // Device.initBackend(.cuda) reads QUICKSILVER_BACKEND_PATH directly from config.zig during
    // resolveVTable() discovery, surfacing PluginLoadFailed naming the bogus libquickcuda.
    try std.testing.expectError(qs.Error.PluginLoadFailed, qs.Device.initBackend(.cuda));
    try std.testing.expect(std.mem.indexOf(u8, qs.BackendRegistry.lastDiscoveryError(), "libquickcuda") != null);
}

test "PG-V2a: host latchEagerV2 does not touch Metal C mirror" {
    if (comptime builtin.os.tag != .macos) return error.SkipZigTest;
    // Latch host state to `true` first via a headless mock vtable; PG-V2a removed the host->C
    // metal.latchEagerV2 call, so the C mirror must still be unlatched and accept `false`.
    MockHooks.reset();
    var vt = makeMockVTable();
    const facts = try makeTestFacts();
    defer qs.device_facts.deinitForTest(facts);
    var dev = try qs.Device.initForTest(&vt, facts);
    defer dev.deinit();
    try std.testing.expect(qs.device.isEagerV2Enabled());

    // Fails on main (where device.latchEagerV2 latched the Metal C mirror to `true`).
    try std.testing.expect(qs.backend.metal.latchEagerV2ForTest(false));
    try std.testing.expect(qs.backend.metal.latchEagerV2ForTest(false));
    try std.testing.expect(!qs.backend.metal.latchEagerV2ForTest(true));
}

test "PG-V1 T4: host latches eager_v2 ON and fake C plugin receives bit 0 through QsBackendConfig" {
    const reg = qs.BackendRegistry;
    const FakeC = struct {
        var seen_calls: usize = 0;
        var seen_flags: u32 = 0xffff_ffff;
        var fake_dev: u8 = 0;
        fn devInit(cfg: ?*const reg.QsBackendConfig, out_info_opt: ?*reg.QsBackendDeviceInfo, out_dev_opt: ?*?*anyopaque) callconv(.c) c_int {
            seen_calls += 1;
            const c = cfg orelse return reg.QS_BACKEND_INIT_ERR_CONFIG;
            const out_info = out_info_opt orelse return reg.QS_BACKEND_INIT_ERR_CONFIG;
            const out_dev = out_dev_opt orelse return reg.QS_BACKEND_INIT_ERR_CONFIG;
            seen_flags = c.flags;
            if ((c.flags & ~reg.QS_BACKEND_CONFIG_FLAG_EAGER_V2) != 0) return reg.QS_BACKEND_INIT_ERR_CONFIG;
            out_info.backend = @backingInt(qs.BackendKind.cuda);
            out_dev.* = @ptrCast(&fake_dev);
            return reg.QS_BACKEND_INIT_OK;
        }
        fn devRel(_: ?*anyopaque) callconv(.c) void {}
    };
    var c_vt = reg.exportZigVTable(&qs.backend.cuda.vtable, "0.1.0");
    c_vt.device_init_default = FakeC.devInit;
    c_vt.device_release = FakeC.devRel;
    reg.registerCBridgeForTest(.cuda, &c_vt);
    defer reg.registerCBridgeForTest(.cuda, null);

    const facts = try makeTestFacts();
    defer qs.device_facts.deinitForTest(facts);
    const vt = try qs.backend.getVTable(.cuda);
    var dev = try qs.Device.initForTest(vt, facts);
    defer dev.deinit();
    try std.testing.expectEqual(@as(usize, 1), FakeC.seen_calls);
    try std.testing.expectEqual(reg.QS_BACKEND_CONFIG_FLAG_EAGER_V2, FakeC.seen_flags);
    try std.testing.expect(qs.device.isEagerV2Enabled());

    // Unknown config bit is refused with `Error.InvalidEnvValue` via `QS_BACKEND_INIT_ERR_CONFIG`.
    var bad_info: qs.DeviceInfo = .{};
    try std.testing.expectError(qs.Error.InvalidEnvValue, vt.deviceInitDefault(.{ .flags = 1 << 7 }, &bad_info));
}

test "PG-V1 T4: fake C plugin config conflict returns InvalidEnvValue without latching host" {
    const reg = qs.BackendRegistry;
    const ConflictC = struct {
        var seen_calls: usize = 0;
        var seen_flags: u32 = 0xffff_ffff;
        fn devInit(cfg: ?*const reg.QsBackendConfig, _: ?*reg.QsBackendDeviceInfo, _: ?*?*anyopaque) callconv(.c) c_int {
            seen_calls += 1;
            const c = cfg orelse return reg.QS_BACKEND_INIT_ERR_CONFIG;
            seen_flags = c.flags;
            return reg.QS_BACKEND_INIT_ERR_CONFIG;
        }
    };
    var c_vt = reg.exportZigVTable(&qs.backend.cuda.vtable, "0.1.0");
    c_vt.device_init_default = ConflictC.devInit;
    reg.registerCBridgeForTest(.cuda, &c_vt);
    defer reg.registerCBridgeForTest(.cuda, null);

    // Host has QS_EAGER_V2=1, plugin refuses with QS_BACKEND_INIT_ERR_CONFIG -> InvalidEnvValue.
    try std.testing.expectError(qs.Error.InvalidEnvValue, qs.Device.initBackend(.cuda));
    try std.testing.expectEqual(@as(usize, 1), ConflictC.seen_calls);
    try std.testing.expectEqual(reg.QS_BACKEND_CONFIG_FLAG_EAGER_V2, ConflictC.seen_flags);
    // Host MUST remain unlatched (so latching `false` afterwards via a clean mock vtable succeeds).
    try std.testing.expect(!qs.device.isEagerV2Enabled());
    MockHooks.reset();
    var ok_vt = makeMockVTable();
    const facts = try makeTestFacts();
    defer qs.device_facts.deinitForTest(facts);
    try qs.config.setForTest((qs.EnvConfig{}).withOverride(.eager_v2, false));
    var ok_dev = try qs.Device.initForTest(&ok_vt, facts);
    defer ok_dev.deinit();
    try std.testing.expect(!qs.device.isEagerV2Enabled());
}
