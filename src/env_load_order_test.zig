// SPDX-License-Identifier: Apache-2.0
//! Fresh-process environment load-order verification suite (Option E, #494 / #740).
//!
//! Each test runs in its own fresh OS process via `zig build env-load-order-test` (wired into
//! `zig build test`) with explicit environment variables and built backend plugin directories,
//! proving that every pre-object path loads `src/config.zig` on first use without leaving sticky
//! discovery failures or panicking after an invalid environment.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");

test "ENV-O L1+L7: lastError then Context.init then discoverBackendsChecked loads plugin with zero failures" {
    // 1. Pre-object `lastError()` runs first in a fresh process with a real plugin on
    //    `QUICKSILVER_BACKEND_PATH`. It must load the env memo cleanly (no error, no stale
    //    registry discovery failure).
    try std.testing.expectEqualStrings("", qs.lastError());

    // 2. `Context.init` runs next. On headless CI without a GPU, accept missing-device errors
    //    but NEVER `InvalidEnvValue` or `PluginLoadFailed`.
    var ctx_opt: ?qs.Context = qs.Context.init(std.testing.allocator) catch |err| switch (err) {
        qs.Error.NoMetalDevice, qs.Error.BackendUnavailable, qs.Error.UnsupportedOperation => null,
        else => return err,
    };
    defer if (ctx_opt) |*c| c.deinit();

    // 3. `discoverBackendsChecked()` must succeed with zero failures, and the plugin from
    //    `QUICKSILVER_BACKEND_PATH` must be loaded and registered (L7: zero discovery failures).
    _ = try qs.discoverBackendsChecked();
    const vt = (try qs.BackendRegistry.lookupRegistered(.cuda)) orelse return error.TestExpectedEqual;
    try std.testing.expectEqual(qs.BackendKind.cuda, vt.kind);
    try std.testing.expect(qs.BackendRegistry.loadedBackendName(.cuda) != null);
    try std.testing.expectEqual(@as(usize, 0), qs.BackendRegistry.discoveryFailureCount());
    try std.testing.expectEqualStrings("", qs.lastEnvError());
}

test "ENV-O L2: getVTableChecked(.cuda) loads plugin on QUICKSILVER_BACKEND_PATH first call" {
    const vt = try qs.backend.getVTableChecked(.cuda);
    try std.testing.expectEqual(qs.BackendKind.cuda, vt.kind);
    try std.testing.expect(qs.BackendRegistry.loadedBackendName(.cuda) != null);
    try std.testing.expectEqual(@as(usize, 0), qs.BackendRegistry.discoveryFailureCount());
}

test "ENV-O L3: lookupRegistered(.hip) loads plugin on QUICKSILVER_BACKEND_PATH first call" {
    const vt = (try qs.BackendRegistry.lookupRegistered(.hip)) orelse return error.TestExpectedEqual;
    try std.testing.expectEqual(qs.BackendKind.hip, vt.kind);
    try std.testing.expect(qs.BackendRegistry.loadedBackendName(.hip) != null);
    try std.testing.expectEqual(@as(usize, 0), qs.BackendRegistry.discoveryFailureCount());
}

test "ENV-O L3-invalid: lookupRegistered(.hip) returns InvalidEnvValue on invalid env" {
    try std.testing.expectError(qs.Error.InvalidEnvValue, qs.BackendRegistry.lookupRegistered(.hip));
    try std.testing.expectEqual(@as(usize, 0), qs.BackendRegistry.discoveryFailureCount());
    try std.testing.expect(std.mem.indexOf(u8, qs.lastEnvError(), qs.config.envName(.eager_v2)) != null);
}

test "ENV-O L4: getMathOrder first call honors QUICKSILVER_MATH_ORDER=mlx" {
    try std.testing.expectEqual(qs.MathOrder.mlx, try qs.getMathOrder());
    try std.testing.expect(try qs.isMlxMathOrder());
}

test "ENV-O L5: invalid env fails Context.init then getMathOrder returns InvalidEnvValue without panic" {
    try std.testing.expectError(qs.Error.InvalidEnvValue, qs.Context.init(std.testing.allocator));
    try std.testing.expectError(qs.Error.InvalidEnvValue, qs.getMathOrder());
    try std.testing.expectError(qs.Error.InvalidEnvValue, qs.isMlxMathOrder());
    try std.testing.expect(std.mem.indexOf(u8, qs.lastEnvError(), qs.config.envName(.eager_v2)) != null);
    if (comptime builtin.os.tag.isDarwin()) {
        var avail: bool = true;
        try std.testing.expectEqual(@as(c_int, -1), qs.mlx.mlx_metal_is_available(&avail));
        try std.testing.expect(!avail);
    }
}

test "ENV-O L6: Device.initDefault twice with QS_EAGER_V2=1 succeeds with eager-v2 on" {
    const reg = qs.BackendRegistry;
    const default_kind: qs.BackendKind = if (comptime builtin.os.tag == .macos) .metal else .cuda;
    const MockC = struct {
        var init_calls: usize = 0;
        var last_flags: u32 = 0;
        var fake_dev: u8 = 0;
        fn devInit(cfg: ?*const reg.QsBackendConfig, out_info: ?*reg.QsBackendDeviceInfo, out_dev: ?*?*anyopaque) callconv(.c) c_int {
            init_calls += 1;
            const c = cfg orelse return reg.QS_BACKEND_INIT_ERR_CONFIG;
            last_flags = c.flags;
            if (out_info) |info| {
                info.backend = @intFromEnum(default_kind);
                if (c.metal_language_version >= ((4 << 16) | 1)) {
                    info.os_at_least_macos_27 = 1;
                    info.os_at_least_macos_26 = 1;
                    info.os_at_least_macos_15 = 1;
                } else if (c.metal_language_version >= (4 << 16)) {
                    info.os_at_least_macos_26 = 1;
                    info.os_at_least_macos_15 = 1;
                } else if (c.metal_language_version >= ((3 << 16) | 2)) {
                    info.os_at_least_macos_15 = 1;
                }
            }
            if (out_dev) |dp| dp.* = @ptrCast(&fake_dev);
            return reg.QS_BACKEND_INIT_OK;
        }
        fn devRel(_: ?*anyopaque) callconv(.c) void {}
    };
    const base_vt = if (comptime builtin.os.tag == .macos) &qs.backend.metal.vtable else &qs.backend.cuda.vtable;
    var c_vt = reg.exportZigVTable(base_vt, "0.1.0");
    c_vt.device_init_default = MockC.devInit;
    c_vt.device_release = MockC.devRel;
    reg.registerCBridgeForTest(default_kind, &c_vt);
    defer reg.registerCBridgeForTest(default_kind, null);

    var d1 = try qs.Device.initDefault();
    defer d1.deinit();
    var d2 = try qs.Device.initDefault();
    defer d2.deinit();

    try std.testing.expectEqual(@as(usize, 2), MockC.init_calls);
    try std.testing.expectEqual(reg.QS_BACKEND_CONFIG_FLAG_EAGER_V2, MockC.last_flags);
    try std.testing.expect(qs.device.isEagerV2Enabled());
    try std.testing.expect(d1.env.eager_v2);
    try std.testing.expect(d2.env.eager_v2);
}
