// SPDX-License-Identifier: Apache-2.0
//! Single-owner live ROCr HSA (`libhsa-runtime64.so`) loader via `plugin_boundary` (PLG-DLOPEN).
//!
//! Shared by `qs-rdna-hsa-parity` and `qs-rdna-transcendental-sweep` (zero HIP / `libamdhip64`,
//! zero ROCm SDK compile-time headers).

const builtin = @import("builtin");
const plugin_boundary = @import("quicksilver").plugin_boundary;
const hsa = @import("quickgroup_common").hsa_loader;

const DEFAULT_HSA_LIB_PATHS = [_][:0]const u8{
    "/opt/rocm/lib/libhsa-runtime64.so.1",
    "/opt/rocm/lib/libhsa-runtime64.so",
    "/usr/lib/x86_64-linux-gnu/libhsa-runtime64.so.1",
    "/usr/lib64/libhsa-runtime64.so.1",
    "/usr/lib/libhsa-runtime64.so.1",
};

pub const OpenedHsaLib = struct {
    image: plugin_boundary.Image,
    rt: hsa.HsaRuntime,

    pub fn close(self: OpenedHsaLib) void {
        plugin_boundary.closeUnused(self.image);
    }
};

fn lookupFn(comptime FnPtr: type, img: plugin_boundary.Image, name_z: [:0]const u8) hsa.HsaError!FnPtr {
    const sym = plugin_boundary.lookupSymbol(img, name_z) orelse return hsa.HsaError.HsaRuntimeUnavailable;
    return @ptrCast(@alignCast(sym));
}

fn bindHsaRuntimeFromImage(img: plugin_boundary.Image) hsa.HsaError!hsa.HsaRuntime {
    return .{
        .hsa_init = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_init), img, "hsa_init"),
        .hsa_shut_down = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_shut_down), img, "hsa_shut_down"),
        .hsa_iterate_agents = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_iterate_agents), img, "hsa_iterate_agents"),
        .hsa_agent_get_info = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_agent_get_info), img, "hsa_agent_get_info"),
        .hsa_agent_iterate_regions = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_agent_iterate_regions), img, "hsa_agent_iterate_regions"),
        .hsa_region_get_info = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_region_get_info), img, "hsa_region_get_info"),
        .hsa_memory_allocate = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_memory_allocate), img, "hsa_memory_allocate"),
        .hsa_memory_free = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_memory_free), img, "hsa_memory_free"),
        .hsa_amd_agent_iterate_memory_pools = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_amd_agent_iterate_memory_pools), img, "hsa_amd_agent_iterate_memory_pools"),
        .hsa_amd_memory_pool_get_info = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_amd_memory_pool_get_info), img, "hsa_amd_memory_pool_get_info"),
        .hsa_amd_memory_pool_allocate = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_amd_memory_pool_allocate), img, "hsa_amd_memory_pool_allocate"),
        .hsa_amd_memory_pool_free = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_amd_memory_pool_free), img, "hsa_amd_memory_pool_free"),
        .hsa_amd_agents_allow_access = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_amd_agents_allow_access), img, "hsa_amd_agents_allow_access"),
        .hsa_code_object_reader_create_from_memory = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_code_object_reader_create_from_memory), img, "hsa_code_object_reader_create_from_memory"),
        .hsa_code_object_reader_destroy = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_code_object_reader_destroy), img, "hsa_code_object_reader_destroy"),
        .hsa_executable_create_alt = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_executable_create_alt), img, "hsa_executable_create_alt"),
        .hsa_executable_destroy = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_executable_destroy), img, "hsa_executable_destroy"),
        .hsa_executable_load_agent_code_object = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_executable_load_agent_code_object), img, "hsa_executable_load_agent_code_object"),
        .hsa_executable_freeze = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_executable_freeze), img, "hsa_executable_freeze"),
        .hsa_executable_get_symbol_by_name = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_executable_get_symbol_by_name), img, "hsa_executable_get_symbol_by_name"),
        .hsa_executable_symbol_get_info = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_executable_symbol_get_info), img, "hsa_executable_symbol_get_info"),
        .hsa_queue_create = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_queue_create), img, "hsa_queue_create"),
        .hsa_queue_destroy = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_queue_destroy), img, "hsa_queue_destroy"),
        .hsa_queue_add_write_index_relaxed = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_queue_add_write_index_relaxed), img, "hsa_queue_add_write_index_relaxed"),
        .hsa_signal_create = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_signal_create), img, "hsa_signal_create"),
        .hsa_signal_destroy = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_signal_destroy), img, "hsa_signal_destroy"),
        .hsa_signal_store_relaxed = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_signal_store_relaxed), img, "hsa_signal_store_relaxed"),
        .hsa_signal_store_screlease = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_signal_store_screlease), img, "hsa_signal_store_screlease"),
        .hsa_signal_wait_scacquire = try lookupFn(@TypeOf(@as(hsa.HsaRuntime, undefined).hsa_signal_wait_scacquire), img, "hsa_signal_wait_scacquire"),
    };
}

pub fn openLiveHsaRuntime(explicit_path_z: ?[:0]const u8) hsa.HsaError!OpenedHsaLib {
    if (comptime builtin.os.tag != .linux) return hsa.HsaError.HsaRuntimeUnavailable;
    if (explicit_path_z) |p| {
        const img = plugin_boundary.open(p) catch return hsa.HsaError.HsaRuntimeUnavailable;
        errdefer plugin_boundary.closeUnused(img);
        const rt = try bindHsaRuntimeFromImage(img);
        return .{ .image = img, .rt = rt };
    }
    for (DEFAULT_HSA_LIB_PATHS) |cand| {
        const img = plugin_boundary.open(cand) catch continue;
        const rt = bindHsaRuntimeFromImage(img) catch {
            plugin_boundary.closeUnused(img);
            continue;
        };
        return .{ .image = img, .rt = rt };
    }
    return hsa.HsaError.HsaRuntimeUnavailable;
}
