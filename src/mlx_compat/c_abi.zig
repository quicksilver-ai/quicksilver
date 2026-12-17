//! Exportable C ABI for `libquicksilver.a` / `libquicksilver.dylib`.
//! Always exports `qs_ext_*` symbols; exports drop-in `mlx_*` symbols when compiled with
//! `-Dexport-mlx-abi=true` (so plugins linking host `libmlxc` never hit duplicate symbols).

const std = @import("std");
const qs = @import("quicksilver");
const mlx = qs.mlx;
const ext = qs.ext;
const build_opts = @import("build_options");

// ── Versioned C ABI Metadata ─────────────────────────────────────────────────

pub const QUICKSILVER_ABI_VERSION: u32 = 2;
pub const QUICKSILVER_VERSION_STRING: [:0]const u8 = "0.1.0";

export fn qs_abi_version() callconv(.c) u32 {
    return QUICKSILVER_ABI_VERSION;
}

export fn qs_version_string() callconv(.c) [*:0]const u8 {
    return QUICKSILVER_VERSION_STRING.ptr;
}

// ── Always-Exported `qs_ext_*` C ABI ─────────────────────────────────────────

export fn qs_ext_init_backend(backend_kind: c_int) callconv(.c) c_int {
    ext.clearLastRegistryError();
    const kind: ext.BackendKind = switch (backend_kind) {
        0 => .metal,
        1 => .cuda,
        2 => .hip,
        3 => .rdna4_hsa,
        else => return -1,
    };
    mlx.initBackend(kind) catch return -1;
    return 0;
}

export fn qs_backend_load(path_z: ?[*:0]const u8) callconv(.c) c_int {
    ext.clearLastRegistryError();
    return qs.BackendRegistry.cBackendLoad(path_z);
}

export fn qs_backend_discover() callconv(.c) c_int {
    ext.clearLastRegistryError();
    return qs.BackendRegistry.cBackendDiscover();
}

export fn qs_backend_is_loaded(kind_u: u8) callconv(.c) c_int {
    return qs.BackendRegistry.cBackendIsLoaded(kind_u);
}

export fn qs_backend_name(kind_u: u8) callconv(.c) ?[*:0]const u8 {
    return qs.BackendRegistry.cBackendName(kind_u);
}

export fn qs_ext_shutdown() callconv(.c) c_int {
    // mlx goes down first so no stream pin survives into registry shutdown; on Busy mlx stays down
    // and the registry stays frozen, so the caller may retry.
    mlx.shutdown();
    ext.shutdownGlobalRegistry() catch return -1;
    return 0;
}

export fn qs_ext_last_error() callconv(.c) [*:0]const u8 {
    const reg_err = ext.lastRegistryError();
    const s = ext.lastError();
    if (reg_err.len > 0) {
        if (s.len > 0 and std.hash.Wyhash.hash(0, s) != ext.lastRegistryErrorBackendHash()) {
            ext.clearLastRegistryError();
            return @ptrCast(s.ptr);
        }
        return reg_err.ptr;
    }
    if (s.len == 0) return "";
    return @ptrCast(s.ptr);
}

export fn qs_ext_set_math_order(math_order: c_int) callconv(.c) c_int {
    ext.clearLastRegistryError();
    switch (math_order) {
        -1 => qs.types.setMathOrder(null),
        0 => qs.types.setMathOrder(.fast_lossless),
        1 => qs.types.setMathOrder(.mlx),
        else => return -1,
    }
    return 0;
}

export fn qs_ext_get_math_order() callconv(.c) c_int {
    return @intCast(@intFromEnum(qs.types.getMathOrder()));
}

export fn qs_ext_arena_create(capacity_bytes: usize) callconv(.c) ?*anyopaque {
    ext.clearLastRegistryError();
    const ctx = mlx.getContext() catch return null;
    const a = std.heap.c_allocator.create(ext.Arena) catch return null;
    a.* = ctx.createArena(capacity_bytes) catch {
        std.heap.c_allocator.destroy(a);
        return null;
    };
    return @ptrCast(a);
}

export fn qs_ext_arena_destroy(raw: ?*anyopaque) callconv(.c) void {
    const a: *ext.Arena = @ptrCast(@alignCast(raw orelse return));
    a.deinit();
    std.heap.c_allocator.destroy(a);
}

export fn qs_ext_arena_reset(raw: ?*anyopaque) callconv(.c) void {
    const a: *ext.Arena = @ptrCast(@alignCast(raw orelse return));
    a.reset();
}

export fn qs_ext_arena_used(raw: ?*anyopaque) callconv(.c) usize {
    const a: *ext.Arena = @ptrCast(@alignCast(raw orelse return 0));
    return a.used();
}

export fn qs_ext_arena_high_water(raw: ?*anyopaque) callconv(.c) usize {
    const a: *ext.Arena = @ptrCast(@alignCast(raw orelse return 0));
    return a.high_water;
}

export fn qs_ext_graph_create() callconv(.c) ?*anyopaque {
    ext.clearLastRegistryError();
    const g = std.heap.c_allocator.create(ext.ReplayGraph) catch return null;
    g.* = ext.ReplayGraph.init(std.heap.c_allocator);
    return @ptrCast(g);
}

export fn qs_ext_graph_destroy(raw: ?*anyopaque) callconv(.c) void {
    const g: *ext.ReplayGraph = @ptrCast(@alignCast(raw orelse return));
    g.deinit();
    std.heap.c_allocator.destroy(g);
}

export fn qs_ext_graph_cmd_count(raw: ?*anyopaque) callconv(.c) usize {
    const g: *ext.ReplayGraph = @ptrCast(@alignCast(raw orelse return 0));
    return g.cmdCount();
}

// ── Dynamic Plugin & Custom Op Registry C ABI ────────────────────────────────

export fn qs_ext_register_op(desc: ?*const ext.QsOpDesc) callconv(.c) c_int {
    const d = desc orelse {
        ext.setLastRegistryErrorMsg("qs_ext_register_op: null descriptor");
        return -1;
    };
    ext.globalRegistry().registerOp(d.*) catch return -1;
    return 0;
}

export fn qs_ext_freeze() callconv(.c) c_int {
    ext.globalRegistry().freeze() catch return -1;
    return 0;
}

export fn qs_ext_has_op(name: ?[*:0]const u8) callconv(.c) bool {
    const nm = name orelse return false;
    return ext.globalRegistry().hasOp(std.mem.span(nm));
}

export fn qs_ext_invoke_op(name: ?[*:0]const u8, ctx: ?*ext.QsOpContext) callconv(.c) c_int {
    const nm = name orelse {
        ext.setLastRegistryErrorMsg("qs_ext_invoke_op: null op name");
        return -1;
    };
    const c = ctx orelse {
        ext.setLastRegistryErrorMsg("qs_ext_invoke_op: null context");
        return -1;
    };
    ext.globalRegistry().invokeOp(std.mem.span(nm), c) catch return -1;
    return 0;
}

export fn qs_ext_list_ops(
    out_buf: ?[*]u8,
    buf_cap: usize,
    out_count: ?*usize,
    out_required_bytes: ?*usize,
) callconv(.c) c_int {
    const reg = ext.globalRegistry();
    const buf: []u8 = if (out_buf == null or buf_cap == 0) &.{} else out_buf.?[0..buf_cap];
    const req = reg.listOpNames(buf, out_count) catch {
        if (out_count) |cnt| cnt.* = 0;
        if (out_required_bytes) |r| r.* = 0;
        return -1;
    };
    if (out_required_bytes) |r| r.* = req;
    return 0;
}

export fn qs_ext_op_count() callconv(.c) usize {
    return ext.globalRegistry().opCount();
}

export fn qs_ext_load_plugin(path: ?[*:0]const u8) callconv(.c) c_int {
    const p = path orelse {
        ext.setLastRegistryErrorMsg("qs_ext_load_plugin: null path");
        return -1;
    };
    ext.globalRegistry().loadPlugin(std.mem.span(p)) catch return -1;
    return 0;
}

export fn qs_ext_load_plugin_entrypoint(
    path: ?[*:0]const u8,
    init_symbol: ?[*:0]const u8,
    shutdown_symbol: ?[*:0]const u8,
) callconv(.c) c_int {
    const p = path orelse {
        ext.setLastRegistryErrorMsg("qs_ext_load_plugin_entrypoint: null path");
        return -1;
    };
    const init_sym = init_symbol orelse {
        ext.setLastRegistryErrorMsg("qs_ext_load_plugin_entrypoint: null init_symbol");
        return -1;
    };
    const shut_sym: ?[:0]const u8 = if (shutdown_symbol) |s| std.mem.span(s) else null;
    ext.globalRegistry().loadPluginWithEntrypoint(
        std.mem.span(p),
        std.mem.span(init_sym),
        shut_sym,
    ) catch return -1;
    return 0;
}

export fn qs_ext_load_plugin_for_backend(
    path: ?[*:0]const u8,
    backend_kind: c_int,
) callconv(.c) c_int {
    const p = path orelse {
        ext.setLastRegistryErrorMsg("qs_ext_load_plugin_for_backend: null path");
        return -1;
    };
    const kind: ext.BackendKind = switch (backend_kind) {
        0 => .metal,
        1 => .cuda,
        2 => .hip,
        3 => .rdna4_hsa,
        else => {
            ext.setLastRegistryErrorMsg("qs_ext_load_plugin_for_backend: invalid backend kind");
            return -1;
        },
    };
    ext.globalRegistry().loadPluginForBackend(std.mem.span(p), kind) catch return -1;
    return 0;
}

export fn qs_ext_load_plugin_for_endpoint(
    path: ?[*:0]const u8,
    endpoint: ?[*:0]const u8,
) callconv(.c) c_int {
    const p = path orelse {
        ext.setLastRegistryErrorMsg("qs_ext_load_plugin_for_endpoint: null path");
        return -1;
    };
    const ep = endpoint orelse {
        ext.setLastRegistryErrorMsg("qs_ext_load_plugin_for_endpoint: null endpoint");
        return -1;
    };
    ext.globalRegistry().loadPluginForEndpoint(std.mem.span(p), std.mem.span(ep)) catch return -1;
    return 0;
}

export fn qs_ext_load_plugins_dir(dir_path: ?[*:0]const u8, out_loaded: ?*usize) callconv(.c) c_int {
    const dp = dir_path orelse {
        ext.setLastRegistryErrorMsg("qs_ext_load_plugins_dir: null directory path");
        if (out_loaded) |cnt| cnt.* = 0;
        return -1;
    };
    const n = ext.globalRegistry().loadPluginsFromDir(std.mem.span(dp)) catch {
        if (out_loaded) |cnt| cnt.* = 0;
        return -1;
    };
    if (out_loaded) |cnt| cnt.* = n;
    return 0;
}

export fn qs_ext_load_plugins_env(out_loaded: ?*usize) callconv(.c) c_int {
    const n = ext.globalRegistry().loadFromEnv() catch {
        if (out_loaded) |cnt| cnt.* = 0;
        return -1;
    };
    if (out_loaded) |cnt| cnt.* = n;
    return 0;
}

export fn qs_ext_plugin_count() callconv(.c) usize {
    return ext.globalRegistry().pluginCount();
}

// ── Optional Drop-In `mlx-c` C ABI Exports (`-Dexport-mlx-abi=true`) ─────────

comptime {
    // Always retain public `qs_mlx_*` C-ABI helpers (`pub export fn` in `quicksilver.mlx`) in `libquicksilver`.
    _ = &mlx.qs_mlx_prewarm_pool;
    _ = &mlx.qs_mlx_commit_residency;
    _ = &mlx.qs_mlx_set_stream_cb_dispatches;
    if (build_opts.export_mlx_abi) {
        @setEvalBranchQuota(50000);
        for (@import("exports.zig").names) |name| {
            const implementation = if (std.mem.eql(u8, name, "mlx_fast_scaled_dot_product_attention"))
                "mlx_fast_scaled_dot_product_attention_window"
            else if (std.mem.eql(u8, name, "mlx_fast_metal_kernel_free"))
                "mlx_fast_metal_kernel_free_c"
            else if (std.mem.eql(u8, name, "mlx_fast_metal_kernel_config_free"))
                "mlx_fast_metal_kernel_config_free_c"
            else
                name;
            @export(&@field(mlx, implementation), .{ .name = name });
        }
        @export(&mlx.mlx_slice_update_inplace, .{ .name = "mlx_slice_update_inplace" });
        @export(&mlx.mlx_empty, .{ .name = "mlx_empty" });
    }
}

test "c_abi: qs_ext_arena_create rejects align-up overflow and returns null" {
    const Mock = struct {
        var alloc_calls: usize = 0;
        var last_len: usize = 0;

        fn bufAlloc(_: *anyopaque, len: usize, domain: qs.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            alloc_calls += 1;
            last_len = len;
            return .{ .raw = @ptrFromInt(0x2000), .host_ptr = null, .len = len, .domain = domain };
        }
    };

    var vt = qs.backend.hip.vtable;
    vt.bufferAlloc = Mock.bufAlloc;
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{} };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x1100) };
    var ctx: qs.Context = .{
        .allocator = std.testing.allocator,
        .dev = dev,
        .queue = stream,
        .pipelines = .{ .allocator = std.testing.allocator },
        .wraps = qs.WrapCache.initWithVTable(std.testing.allocator, &vt),
    };
    defer ctx.deinit();
    var enc: qs.Encoder = .{ .vt = &vt, .raw = null };
    var sess: mlx.ActiveSession = .{ .ctx = &ctx, .enc = &enc };
    const prev_sess = mlx.beginSession(&sess);
    defer mlx.endSession(prev_sess);

    const max_usize = std.math.maxInt(usize);
    // capacity > maxInt(usize) - (APPLE_PAGE_SIZE - 1) overflows alignUp(val, APPLE_PAGE_SIZE).
    Mock.alloc_calls = 0;
    try std.testing.expect(qs_ext_arena_create(max_usize) == null);
    try std.testing.expect(qs_ext_arena_create(max_usize - 16382) == null);
    try std.testing.expectEqual(@as(usize, 0), Mock.alloc_calls);

    // Largest non-overflowing capacity (2^64 - 16384) is accepted and aligned through untouched.
    const boundary = qs_ext_arena_create(max_usize - 16383) orelse return error.TestUnexpectedResult;
    defer qs_ext_arena_destroy(boundary);
    try std.testing.expectEqual(@as(usize, 1), Mock.alloc_calls);
    try std.testing.expectEqual(max_usize - 16383, Mock.last_len);

    // Normal arena creation still works.
    Mock.last_len = 0;
    const handle = qs_ext_arena_create(16384) orelse return error.TestUnexpectedResult;
    defer qs_ext_arena_destroy(handle);
    try std.testing.expectEqual(@as(usize, 16384), Mock.last_len);
}
