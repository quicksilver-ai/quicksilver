//! `mlx_device_info` against the device observation and the system's own values.
//! New tests go in the matching packages/quickmlx/test/gpu/<area>.zig file. gpu_tests.zig imports each of them.

const std = @import("std");
const qs = @import("quicksilver");
const quickmlx = @import("quickmlx");
const handleMissingDevice = @import("qs_test_support").gpu_common.handleMissingDevice;

test "gpu: mlx_device_info matches quickdevice observation and raw OS sysctls (#296/#303)" {
    const builtin = @import("builtin");
    if (comptime !builtin.os.tag.isDarwin()) return error.SkipZigTest;

    var ctx = qs.Context.init(std.testing.allocator) catch |err| return handleMissingDevice(err);
    defer ctx.deinit();

    const m = quickmlx.mlx;
    const dev_gpu = m.mlx_device_new_type(.gpu, 0);
    defer _ = m.mlx_device_free(dev_gpu);
    var dev_info = m.mlx_device_info_new();
    try std.testing.expect(dev_info.ctx != null);
    defer _ = m.mlx_device_info_free(dev_info);
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_device_info_get(&dev_info, dev_gpu));

    // 1. Architecture string: mlx_device_info == Context.deviceArchName == Metal's own `MTLDevice.architecture.name`
    var arch_ptr: [*:0]const u8 = undefined;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_device_info_get_string(&arch_ptr, dev_info, "architecture"));
    const got_arch = std.mem.span(arch_ptr);
    var ctx_arch_buf: [64]u8 = @splat(0);
    const ctx_arch = ctx.deviceArchName(&ctx_arch_buf);
    const cap_arch = ctx.dev.info.observation.archNameSlice();
    try std.testing.expectEqualStrings(cap_arch, ctx_arch);
    try std.testing.expectEqualStrings(cap_arch, got_arch);
    try std.testing.expect(got_arch.len > 0);

    // 2. Device name: mlx_device_info == DeviceInfo.name()
    var name_ptr: [*:0]const u8 = undefined;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_device_info_get_string(&name_ptr, dev_info, "device_name"));
    try std.testing.expectEqualStrings(ctx.dev.info.name(), std.mem.span(name_ptr));

    // 3. Memory size: mlx_device_info == DeviceInfo.memory_size_bytes == raw sysctl("hw.memsize")
    var got_mem: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_device_info_get_size(&got_mem, dev_info, "memory_size"));
    var raw_mem: u64 = 0;
    var raw_mem_len: usize = @sizeOf(u64);
    try std.testing.expectEqual(@as(c_int, 0), std.c.sysctlbyname("hw.memsize", &raw_mem, &raw_mem_len, null, 0));
    try std.testing.expect(raw_mem > 0);
    try std.testing.expectEqual(raw_mem, ctx.dev.info.memory_size_bytes);
    try std.testing.expectEqual(@as(usize, @intCast(raw_mem)), got_mem);

    // 4. Resource limit: mlx_device_info == DeviceInfo.resource_limit == capability.resourceLimit(obs) == raw sysctl("iogpu.rsrc_limit") / 499000
    var got_rsrc: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_device_info_get_size(&got_rsrc, dev_info, "resource_limit"));
    var raw_rsrc: u64 = 0;
    var raw_rsrc_len: usize = @sizeOf(u64);
    const rsrc_rc = std.c.sysctlbyname("iogpu.rsrc_limit", &raw_rsrc, &raw_rsrc_len, null, 0);
    const want_rsrc: usize = if (rsrc_rc == 0 and raw_rsrc > 0) @intCast(raw_rsrc) else qs.capability.DEFAULT_RESOURCE_LIMIT;
    try std.testing.expectEqual(@as(u32, @intCast(want_rsrc)), ctx.dev.info.resource_limit);
    try std.testing.expectEqual(want_rsrc, got_rsrc);

    // 5. Max buffer length & threadgroup memory length match DeviceInfo
    var got_max_buf: usize = 0;
    var got_tg_mem: usize = 0;
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_device_info_get_size(&got_max_buf, dev_info, "max_buffer_length"));
    try std.testing.expectEqual(@as(c_int, 0), m.mlx_device_info_get_size(&got_tg_mem, dev_info, "max_threadgroup_memory_length"));
    try std.testing.expectEqual(@as(usize, @intCast(ctx.dev.info.max_buffer_bytes)), got_max_buf);
    try std.testing.expectEqual(@as(usize, ctx.dev.info.shared_mem_per_block_bytes), got_tg_mem);
}
