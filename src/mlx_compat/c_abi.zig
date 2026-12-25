//! Exportable C ABI for `libquicksilver.a` / `libquicksilver.dylib` / `libquicksilver.so`.
//! Always exports `qs_*` (`qs_abi_version`, `qs_version_string`, `qs_backend_*`, `qs_ext_*`)
//! symbols; exports drop-in `mlx_*` symbols when compiled with `-Dexport-mlx-abi=true` (so plugins
//! linking host `libmlxc` never hit duplicate symbols).
//!
//! Every exported C function (except `qs_ext_last_error`) enters through the shared
//! `cabi_error.Slot` wrapper so the calling thread's last error is cleared on entry and
//! guaranteed non-empty on every failing return.

const std = @import("std");
const cabi_error = @import("cabi_error");
const qs = @import("quicksilver");
const mlx = qs.mlx;
const ext = qs.ext;
const build_opts = @import("build_options");

/// Shared thread-local last-error slot for the `ext` C ABI (identical generic type to `ext.Err`).
pub const Err = cabi_error.Slot(ext.ExtCabiErrorTag, 1024);

comptime {
    if (Err != ext.Err) {
        @compileError("c_abi.Err must be the exact same Slot type as ext.Err");
    }
}

// ── Versioned C ABI Metadata ─────────────────────────────────────────────────

pub const QUICKSILVER_ABI_VERSION: u32 = 2;
pub const QUICKSILVER_VERSION_STRING: [:0]const u8 = qs.version.VERSION;

const AbiError = error{
    InvalidArg,
    Failed,
    OutOfMemory,
};

fn mapStatus(_: AbiError) c_int {
    return -1;
}

// ── Inner Implementations ────────────────────────────────────────────────────

fn implAbiVersion() u32 {
    return QUICKSILVER_ABI_VERSION;
}

fn implVersionString() [*:0]const u8 {
    return QUICKSILVER_VERSION_STRING.ptr;
}

fn implInitBackend(backend_kind: c_int) AbiError!c_int {
    const kind = std.enums.fromInt(ext.BackendKind, backend_kind) orelse {
        Err.setFmt("qs_ext_init_backend: invalid backend kind {d}", .{backend_kind});
        return error.InvalidArg;
    };
    mlx.initBackend(kind) catch |err| {
        if (err == ext.Error.InvalidEnvValue) {
            const diag = qs.lastEnvError();
            if (diag.len > 0) {
                Err.setFmtIfEmpty("qs_ext_init_backend({s}): {s}", .{ @tagName(kind), diag });
                return error.Failed;
            }
        }
        Err.setFmtIfEmpty("qs_ext_init_backend({s}): {s}", .{ @tagName(kind), @errorName(err) });
        return error.Failed;
    };
    return 0;
}

fn implBackendLoad(path_z: ?[*:0]const u8) AbiError!c_int {
    const p = path_z orelse {
        Err.set("qs_backend_load: null path");
        return error.InvalidArg;
    };
    const path_slice = std.mem.span(p);
    _ = qs.BackendRegistry.loadBackendPluginRecorded(path_slice) catch |err| {
        const detail = qs.BackendRegistry.lastLoadError();
        if (detail.len > 0) {
            Err.setIfEmpty(detail);
        } else {
            var diag_buf: [qs.BackendRegistry.MAX_DISCOVERY_DIAG_BYTES]u8 = undefined;
            const diag = qs.BackendRegistry.formatLoadFailureDiag(&diag_buf, err, path_slice);
            Err.setIfEmpty(diag);
        }
        return error.Failed;
    };
    return 0;
}

fn implBackendDiscover() AbiError!c_int {
    _ = qs.config.backendSearchPath() catch {
        const msg = qs.config.lastEnvError();
        if (msg.len > 0) Err.set(msg) else Err.set("qs_backend_discover: InvalidEnvValue");
        return error.Failed;
    };
    return @intCast(qs.discoverBackends());
}

fn implBackendIsLoaded(kind_u: u8) AbiError!c_int {
    const kind = std.enums.fromInt(ext.BackendKind, kind_u) orelse {
        Err.setFmt("qs_backend_is_loaded: invalid backend kind {d}", .{kind_u});
        return error.InvalidArg;
    };
    return if (qs.BackendRegistry.isDynamicallyLoaded(kind)) 1 else 0;
}

fn implBackendName(kind_u: u8) AbiError![*:0]const u8 {
    const kind = std.enums.fromInt(ext.BackendKind, kind_u) orelse {
        Err.setFmt("qs_backend_name: invalid backend kind {d}", .{kind_u});
        return error.InvalidArg;
    };
    return qs.BackendRegistry.cBackendName(@backingInt(kind)) orelse {
        Err.setFmt("qs_backend_name: backend {d} is not dynamically loaded", .{kind_u});
        return error.Failed;
    };
}

fn implShutdown() AbiError!c_int {
    // T01 unified shutdown sequence under `RuntimeOwner`: registry CAS (`Busy` leaves everything
    // untouched) -> drain active RuntimeLease readers -> Runtime stream/handler quiesce -> plugin
    // `deinit_fn` content teardown -> Runtime destroy.
    mlx.shutdownWithGlobalRegistry() catch |err| {
        Err.setFmtIfEmpty("qs_ext_shutdown: {s}", .{@errorName(err)});
        return error.Failed;
    };
    return 0;
}

fn implSetMathOrder(order: c_int) AbiError!c_int {
    if (order == -1) {
        qs.types.setMathOrder(null);
        return 0;
    }
    const mo = std.enums.fromInt(qs.MathOrder, order) orelse {
        Err.setFmt("qs_ext_set_math_order: invalid math order {d}", .{order});
        return error.InvalidArg;
    };
    qs.types.setMathOrder(mo);
    return 0;
}

fn implGetMathOrder() AbiError!c_int {
    const mo = qs.types.defaultOrder() catch {
        const msg = qs.config.lastEnvError();
        if (msg.len > 0) Err.set(msg) else Err.set("qs_ext_get_math_order: InvalidEnvValue");
        return error.Failed;
    };
    return @intCast(@backingInt(mo));
}

fn implArenaCreate(capacity_bytes: usize) AbiError!*anyopaque {
    if (capacity_bytes == 0) {
        Err.set("qs_ext_arena_create: capacity_bytes must be > 0");
        return error.InvalidArg;
    }
    const a = std.heap.c_allocator.create(ext.Arena) catch {
        Err.set("qs_ext_arena_create: out of memory");
        return error.OutOfMemory;
    };
    a.* = mlx.createArenaInActiveContext(capacity_bytes) catch |err| {
        std.heap.c_allocator.destroy(a);
        Err.setFmtIfEmpty("qs_ext_arena_create: {s}", .{@errorName(err)});
        return error.Failed;
    };
    return @ptrCast(a);
}

fn implArenaDestroy(raw: ?*anyopaque) void {
    const a: *ext.Arena = @ptrCast(@alignCast(raw orelse return));
    a.deinit();
    std.heap.c_allocator.destroy(a);
}

fn implArenaReset(raw: ?*anyopaque) AbiError!void {
    const a: *ext.Arena = @ptrCast(@alignCast(raw orelse return));
    a.reset() catch |err| {
        switch (err) {
            error.Busy => Err.set("qs_ext_arena_reset: arena is held by an uncommitted command buffer"),
            error.CommandBufferExecutionFailed => Err.set("qs_ext_arena_reset: command buffer execution failed (context lost)"),
            else => Err.setFmtIfEmpty("qs_ext_arena_reset: {s}", .{@errorName(err)}),
        }
        return error.Failed;
    };
}

fn implArenaUsed(raw: ?*anyopaque) AbiError!usize {
    const ptr = raw orelse {
        Err.set("qs_ext_arena_used: null arena handle");
        return error.InvalidArg;
    };
    const a: *ext.Arena = @ptrCast(@alignCast(ptr));
    return a.used();
}

fn implArenaHighWater(raw: ?*anyopaque) AbiError!usize {
    const ptr = raw orelse {
        Err.set("qs_ext_arena_high_water: null arena handle");
        return error.InvalidArg;
    };
    const a: *ext.Arena = @ptrCast(@alignCast(ptr));
    return a.high_water;
}

fn implGraphCreate() AbiError!*anyopaque {
    const g = std.heap.c_allocator.create(ext.ReplayGraph) catch {
        Err.set("qs_ext_graph_create: out of memory");
        return error.OutOfMemory;
    };
    g.* = ext.ReplayGraph.init(std.heap.c_allocator);
    return @ptrCast(g);
}

fn implGraphDestroy(raw: ?*anyopaque) void {
    const g: *ext.ReplayGraph = @ptrCast(@alignCast(raw orelse return));
    g.deinit();
    std.heap.c_allocator.destroy(g);
}

fn implGraphCmdCount(raw: ?*anyopaque) AbiError!usize {
    const ptr = raw orelse {
        Err.set("qs_ext_graph_cmd_count: null graph handle");
        return error.InvalidArg;
    };
    const g: *ext.ReplayGraph = @ptrCast(@alignCast(ptr));
    return g.cmdCount();
}

fn implRegisterOp(desc: ?*const ext.QsOpDesc) AbiError!c_int {
    if (desc == null) {
        Err.set("qs_ext_register_op: null descriptor");
        return error.InvalidArg;
    }
    ext.globalRegistry().registerOpPtr(desc) catch |err| {
        Err.setFmtIfEmpty("qs_ext_register_op: {s}", .{@errorName(err)});
        return error.Failed;
    };
    return 0;
}

fn implFreeze() AbiError!c_int {
    ext.globalRegistry().freeze() catch |err| {
        Err.setFmtIfEmpty("qs_ext_freeze: {s}", .{@errorName(err)});
        return error.Failed;
    };
    return 0;
}

fn implHasOp(name: ?[*:0]const u8) AbiError!c_int {
    const nm = name orelse {
        Err.set("qs_ext_has_op: null op name");
        return error.InvalidArg;
    };
    const found = ext.globalRegistry().hasOp(std.mem.span(nm)) catch |err| {
        Err.setFmtIfEmpty("qs_ext_has_op: {s}", .{@errorName(err)});
        return error.Failed;
    };
    return if (found) 1 else 0;
}

fn implInvokeOp(name: ?[*:0]const u8, ctx: ?*ext.QsOpContext) AbiError!c_int {
    const nm = name orelse {
        Err.set("qs_ext_invoke_op: null op name");
        return error.InvalidArg;
    };
    const c = ctx orelse {
        Err.set("qs_ext_invoke_op: null context");
        return error.InvalidArg;
    };
    ext.globalRegistry().invokeOp(std.mem.span(nm), c) catch |err| {
        Err.setFmtIfEmpty("qs_ext_invoke_op: {s}", .{@errorName(err)});
        return error.Failed;
    };
    return 0;
}

fn implListOps(
    out_buf: ?[*]u8,
    buf_cap: usize,
    out_count: ?*usize,
    out_required_bytes: ?*usize,
) AbiError!c_int {
    const reg = ext.globalRegistry();
    const buf: []u8 = if (out_buf == null or buf_cap == 0) &.{} else out_buf.?[0..buf_cap];
    const req = reg.listOpNames(buf, out_count) catch |err| {
        if (out_count) |cnt| cnt.* = 0;
        if (out_required_bytes) |r| r.* = 0;
        Err.setFmtIfEmpty("qs_ext_list_ops: {s}", .{@errorName(err)});
        return error.Failed;
    };
    if (out_required_bytes) |r| r.* = req;
    return 0;
}

fn implOpCount(out_count: ?*usize) AbiError!c_int {
    const out = out_count orelse {
        Err.set("qs_ext_op_count: null out_count");
        return error.InvalidArg;
    };
    const n = ext.globalRegistry().opCount() catch |err| {
        out.* = 0;
        Err.setFmtIfEmpty("qs_ext_op_count: {s}", .{@errorName(err)});
        return error.Failed;
    };
    out.* = n;
    return 0;
}

fn implPrewarmPool(budget_bytes: usize) AbiError!usize {
    return mlx.qs_mlx_prewarm_pool(budget_bytes) catch |err| {
        Err.setFmtIfEmpty("qs_mlx_prewarm_pool: {s}", .{@errorName(err)});
        return error.Failed;
    };
}

fn implCommitResidency() void {
    mlx.qs_mlx_commit_residency();
}

fn implSetStreamCbDispatches(max_dispatches: u32) AbiError!u32 {
    return mlx.qs_mlx_set_stream_cb_dispatches(max_dispatches) catch |err| {
        Err.setFmtIfEmpty(
            "qs_mlx_set_stream_cb_dispatches: runtime not initialized (default {d} returned without persisting; {s})",
            .{ qs.FlushPolicy.defaults.decode_dispatches, @errorName(err) },
        );
        return error.Failed;
    };
}

fn implSetFastMetalKernelWriteMask(kernel_ctx: ?*anyopaque, write_in_mask: u32) AbiError!c_int {
    if (kernel_ctx == null) {
        Err.set("qs_mlx_fast_metal_kernel_set_write_mask: null kernel_ctx");
        return error.InvalidArg;
    }
    mlx.setFastMetalKernelWriteMask(kernel_ctx, write_in_mask) catch |err| {
        Err.setFmt(
            "qs_mlx_fast_metal_kernel_set_write_mask: invalid write_in_mask 0x{x} ({s})",
            .{ write_in_mask, @errorName(err) },
        );
        return error.InvalidArg;
    };
    return 0;
}

fn implSetFastMetalKernelMathMode(kernel_ctx: ?*anyopaque, math_mode: c_int) AbiError!c_int {
    if (kernel_ctx == null) {
        Err.set("qs_mlx_fast_metal_kernel_set_math_mode: null kernel_ctx");
        return error.InvalidArg;
    }
    mlx.setFastMetalKernelMathMode(kernel_ctx, math_mode) catch |err| {
        Err.setFmt(
            "qs_mlx_fast_metal_kernel_set_math_mode: invalid math_mode {d} ({s})",
            .{ math_mode, @errorName(err) },
        );
        return error.InvalidArg;
    };
    return 0;
}

fn implFastGatedDeltaUpdateStates(
    out_vec_ctx: ?*?*anyopaque,
    q_ctx: ?*anyopaque,
    k_ctx: ?*anyopaque,
    v_ctx: ?*anyopaque,
    gates_ctx: ?*anyopaque,
    beta_ctx: ?*anyopaque,
    initial_ctx: ?*anyopaque,
    mask_ctx: ?*anyopaque,
    has_state_at: bool,
    state_at: c_int,
    intermediate_states: bool,
    stream_ctx: ?*anyopaque,
) AbiError!c_int {
    const out_slot = out_vec_ctx orelse {
        Err.set("qs_mlx_fast_gated_delta_update_states: null out_vec_ctx");
        return error.InvalidArg;
    };
    var out_vec: mlx.mlx_vector_array = .{ .ctx = out_slot.* };
    const rc = mlx.mlx_fast_gated_delta_update_states(
        &out_vec,
        .{ .ctx = q_ctx },
        .{ .ctx = k_ctx },
        .{ .ctx = v_ctx },
        .{ .ctx = gates_ctx },
        .{ .ctx = beta_ctx },
        .{ .ctx = initial_ctx },
        .{ .ctx = mask_ctx },
        has_state_at,
        state_at,
        intermediate_states,
        .{ .ctx = stream_ctx },
    );
    out_slot.* = out_vec.ctx;
    if (rc != 0) {
        var msg_buf: [512]u8 = undefined;
        if (mlx.takeError(&msg_buf)) |msg| {
            if (msg.len > 0) Err.set(msg) else Err.set("qs_mlx_fast_gated_delta_update_states: failed");
        } else {
            Err.set("qs_mlx_fast_gated_delta_update_states: failed");
        }
        return error.Failed;
    }
    return 0;
}

fn implSetEnableTf32(enable: c_int) AbiError!c_int {
    switch (enable) {
        -1 => mlx.setEnableTf32Override(null),
        0 => mlx.setEnableTf32Override(false),
        1 => mlx.setEnableTf32Override(true),
        else => {
            Err.setFmt("qs_mlx_set_enable_tf32: invalid value {d} (expected -1, 0, or 1)", .{enable});
            return error.InvalidArg;
        },
    }
    return 0;
}

fn implGetEnableTf32() AbiError!c_int {
    const enabled = mlx.effectiveEnableTf32() catch {
        const msg = qs.config.lastEnvError();
        if (msg.len > 0) Err.set(msg) else Err.set("qs_mlx_get_enable_tf32: InvalidEnvValue");
        return error.Failed;
    };
    return if (enabled) 1 else 0;
}

fn implSetEnableInt8Qmm(enable: c_int) AbiError!c_int {
    switch (enable) {
        -1 => mlx.setEnableInt8QmmOverride(null),
        0 => mlx.setEnableInt8QmmOverride(false),
        1 => mlx.setEnableInt8QmmOverride(true),
        else => {
            Err.setFmt("qs_mlx_set_enable_int8_qmm: invalid value {d} (expected -1, 0, or 1)", .{enable});
            return error.InvalidArg;
        },
    }
    return 0;
}

fn implGetEnableInt8Qmm() AbiError!c_int {
    const enabled = mlx.effectiveEnableInt8Qmm() catch {
        const msg = qs.config.lastEnvError();
        if (msg.len > 0) Err.set(msg) else Err.set("qs_mlx_get_enable_int8_qmm: InvalidEnvValue");
        return error.Failed;
    };
    return if (enabled) 1 else 0;
}

fn implKvAllocStats(out: ?*mlx.KvAllocStats) AbiError!c_int {
    const p = out orelse {
        Err.set("qs_mlx_kv_alloc_stats: null out");
        return error.InvalidArg;
    };
    p.* = mlx.kvAllocStats();
    return 0;
}

fn implArrayWritableData(out: ?*?*anyopaque, array_ctx: ?*anyopaque) AbiError!c_int {
    const slot = out orelse {
        Err.set("qs_mlx_array_writable_data: null out");
        return error.InvalidArg;
    };
    slot.* = null;
    const arr: mlx.mlx_array = .{ .ctx = array_ctx orelse {
        Err.set("qs_mlx_array_writable_data: null array");
        return error.InvalidArg;
    } };
    slot.* = mlx.arrayDataRaw(arr, true);
    if (slot.* == null and mlx.mlx_array_size(arr) != 0) {
        Err.set("qs_mlx_array_writable_data: the array has no writable host memory");
        return error.Failed;
    }
    return 0;
}

fn implArrayInfo(ndim: ?*usize, shape: ?*[*]const c_int, dtype: ?*c_int, size: ?*usize, array_ctx: ?*anyopaque) AbiError!c_int {
    if (ndim == null or shape == null or dtype == null or size == null) {
        Err.set("qs_mlx_array_info: null output");
        return error.InvalidArg;
    }
    const arr: mlx.mlx_array = .{ .ctx = array_ctx orelse {
        Err.set("qs_mlx_array_info: the array handle is empty");
        return error.InvalidArg;
    } };
    ndim.?.* = mlx.mlx_array_ndim(arr);
    shape.?.* = mlx.mlx_array_shape(arr);
    dtype.?.* = @intFromEnum(mlx.mlx_array_dtype(arr));
    size.?.* = mlx.mlx_array_size(arr);
    return 0;
}

fn implEmptyExact(
    out_array_ctx: ?*?*anyopaque,
    shape: ?[*]const c_int,
    shape_num: usize,
    dtype: c_int,
) AbiError!c_int {
    const out_slot = out_array_ctx orelse {
        Err.set("qs_mlx_empty_exact: null out_array_ctx");
        return error.InvalidArg;
    };
    const dt = std.enums.fromInt(mlx.mlx_dtype, dtype) orelse {
        Err.setFmt("qs_mlx_empty_exact: invalid dtype {d}", .{dtype});
        return error.InvalidArg;
    };
    var out_arr: mlx.mlx_array = .{ .ctx = out_slot.* };
    const rc = mlx.qs_mlx_empty_exact(&out_arr, shape, shape_num, dt);
    out_slot.* = out_arr.ctx;
    if (rc != 0) {
        var msg_buf: [512]u8 = undefined;
        if (mlx.takeError(&msg_buf)) |msg| {
            if (msg.len > 0) Err.set(msg) else Err.set("qs_mlx_empty_exact: failed");
        } else {
            Err.set("qs_mlx_empty_exact: failed");
        }
        return error.Failed;
    }
    return 0;
}

fn implGgufMetadataKeys(keys_ctx: ?*?*anyopaque, gguf_ctx: ?*anyopaque) AbiError!c_int {
    const out_slot = keys_ctx orelse {
        Err.set("qs_mlx_io_gguf_get_metadata_keys: null keys_ctx");
        return error.InvalidArg;
    };
    const gguf_ptr = gguf_ctx orelse {
        Err.set("qs_mlx_io_gguf_get_metadata_keys: null gguf");
        return error.InvalidArg;
    };
    var keys_vec: mlx.mlx_vector_string = .{ .ctx = out_slot.* };
    const rc = mlx.ggufMetadataKeys(&keys_vec, .{ .ctx = gguf_ptr });
    out_slot.* = keys_vec.ctx;
    if (rc != 0) {
        var msg_buf: [512]u8 = undefined;
        if (mlx.takeError(&msg_buf)) |msg| {
            if (msg.len > 0) Err.set(msg) else Err.set("qs_mlx_io_gguf_get_metadata_keys: failed");
        } else {
            Err.set("qs_mlx_io_gguf_get_metadata_keys: failed");
        }
        return error.Failed;
    }
    return 0;
}

fn implQuantizedMatmulGlobalScale(
    res_ctx: ?*?*anyopaque,
    x_ctx: ?*anyopaque,
    w_ctx: ?*anyopaque,
    scales_ctx: ?*anyopaque,
    biases_ctx: ?*anyopaque,
    transpose: bool,
    has_group_size: bool,
    group_size: c_int,
    has_bits: bool,
    bits: c_int,
    mode: ?[*:0]const u8,
    global_scale_ctx: ?*anyopaque,
    stream_ctx: ?*anyopaque,
) AbiError!c_int {
    const out_slot = res_ctx orelse {
        Err.set("qs_mlx_quantized_matmul_global_scale: null res_ctx");
        return error.InvalidArg;
    };
    var out_arr: mlx.mlx_array = .{ .ctx = out_slot.* };
    const rc = mlx.mlx_quantized_matmul_global_scale(
        &out_arr,
        .{ .ctx = x_ctx },
        .{ .ctx = w_ctx },
        .{ .ctx = scales_ctx },
        .{ .ctx = biases_ctx },
        transpose,
        .{ .value = group_size, .has_value = has_group_size },
        .{ .value = bits, .has_value = has_bits },
        mode,
        .{ .ctx = global_scale_ctx },
        .{ .ctx = stream_ctx },
    );
    out_slot.* = out_arr.ctx;
    if (rc != 0) {
        var msg_buf: [512]u8 = undefined;
        if (mlx.takeError(&msg_buf)) |msg| {
            if (msg.len > 0) Err.set(msg) else Err.set("qs_mlx_quantized_matmul_global_scale: failed");
        } else {
            Err.set("qs_mlx_quantized_matmul_global_scale: failed");
        }
        return error.Failed;
    }
    return 0;
}

fn implSetMemoryBudget(budget_bytes: u64) u64 {
    return qs.device_facts.setProcessExternalBudget(budget_bytes);
}

// ── Always-Exported C ABI (`qs_*`, `qs_backend_*`, `qs_ext_*`) ───────────────

pub export fn qs_abi_version() callconv(.c) u32 {
    return Err.callValue(u32, implAbiVersion, .{});
}

pub export fn qs_version_string() callconv(.c) [*:0]const u8 {
    return Err.callValue([*:0]const u8, implVersionString, .{});
}

pub export fn qs_ext_init_backend(backend_kind: c_int) callconv(.c) c_int {
    return Err.callStatus("qs_ext_init_backend", mapStatus, implInitBackend, .{backend_kind});
}

pub export fn qs_backend_load(path_z: ?[*:0]const u8) callconv(.c) c_int {
    return Err.callStatus("qs_backend_load", mapStatus, implBackendLoad, .{path_z});
}

pub export fn qs_backend_discover() callconv(.c) c_int {
    return Err.callOrDefault(c_int, "qs_backend_discover", 0, implBackendDiscover, .{});
}

pub export fn qs_backend_is_loaded(kind_u: u8) callconv(.c) c_int {
    return Err.callOrDefault(c_int, "qs_backend_is_loaded", 0, implBackendIsLoaded, .{kind_u});
}

pub export fn qs_backend_name(kind_u: u8) callconv(.c) ?[*:0]const u8 {
    return Err.callPtr([*:0]const u8, "qs_backend_name", implBackendName, .{kind_u});
}

pub export fn qs_ext_shutdown() callconv(.c) c_int {
    return Err.callStatus("qs_ext_shutdown", mapStatus, implShutdown, .{});
}

pub export fn qs_ext_last_error() callconv(.c) [*:0]const u8 {
    return Err.getCString();
}

pub export fn qs_ext_set_math_order(order: c_int) callconv(.c) c_int {
    return Err.callStatus("qs_ext_set_math_order", mapStatus, implSetMathOrder, .{order});
}

pub export fn qs_ext_set_memory_budget(budget_bytes: u64) callconv(.c) u64 {
    return Err.callValue(u64, implSetMemoryBudget, .{budget_bytes});
}

pub export fn qs_ext_get_math_order() callconv(.c) c_int {
    return Err.callOrDefault(c_int, "qs_ext_get_math_order", -1, implGetMathOrder, .{});
}

pub export fn qs_ext_arena_create(capacity_bytes: usize) callconv(.c) ?*anyopaque {
    return Err.callPtr(*anyopaque, "qs_ext_arena_create", implArenaCreate, .{capacity_bytes});
}

pub export fn qs_ext_arena_destroy(raw: ?*anyopaque) callconv(.c) void {
    Err.callValue(void, implArenaDestroy, .{raw});
}

pub export fn qs_ext_arena_reset(raw: ?*anyopaque) callconv(.c) void {
    return Err.callOrDefault(void, "qs_ext_arena_reset", {}, implArenaReset, .{raw});
}

pub export fn qs_ext_arena_used(raw: ?*anyopaque) callconv(.c) usize {
    return Err.callOrDefault(usize, "qs_ext_arena_used", 0, implArenaUsed, .{raw});
}

pub export fn qs_ext_arena_high_water(raw: ?*anyopaque) callconv(.c) usize {
    return Err.callOrDefault(usize, "qs_ext_arena_high_water", 0, implArenaHighWater, .{raw});
}

pub export fn qs_ext_graph_create() callconv(.c) ?*anyopaque {
    return Err.callPtr(*anyopaque, "qs_ext_graph_create", implGraphCreate, .{});
}

pub export fn qs_ext_graph_destroy(raw: ?*anyopaque) callconv(.c) void {
    Err.callValue(void, implGraphDestroy, .{raw});
}

pub export fn qs_ext_graph_cmd_count(raw: ?*anyopaque) callconv(.c) usize {
    return Err.callOrDefault(usize, "qs_ext_graph_cmd_count", 0, implGraphCmdCount, .{raw});
}

pub export fn qs_ext_register_op(desc: ?*const ext.QsOpDesc) callconv(.c) c_int {
    return Err.callStatus("qs_ext_register_op", mapStatus, implRegisterOp, .{desc});
}

pub export fn qs_ext_freeze() callconv(.c) c_int {
    return Err.callStatus("qs_ext_freeze", mapStatus, implFreeze, .{});
}

pub export fn qs_ext_has_op(name: ?[*:0]const u8) callconv(.c) c_int {
    return Err.callStatus("qs_ext_has_op", mapStatus, implHasOp, .{name});
}

pub export fn qs_ext_invoke_op(name: ?[*:0]const u8, ctx: ?*ext.QsOpContext) callconv(.c) c_int {
    return Err.callStatus("qs_ext_invoke_op", mapStatus, implInvokeOp, .{ name, ctx });
}

pub export fn qs_ext_list_ops(
    out_buf: ?[*]u8,
    buf_cap: usize,
    out_count: ?*usize,
    out_required_bytes: ?*usize,
) callconv(.c) c_int {
    return Err.callStatus("qs_ext_list_ops", mapStatus, implListOps, .{ out_buf, buf_cap, out_count, out_required_bytes });
}

pub export fn qs_ext_op_count(out_count: ?*usize) callconv(.c) c_int {
    return Err.callStatus("qs_ext_op_count", mapStatus, implOpCount, .{out_count});
}

pub export fn qs_mlx_prewarm_pool(budget_bytes: usize) callconv(.c) usize {
    return Err.callOrDefault(usize, "qs_mlx_prewarm_pool", 0, implPrewarmPool, .{budget_bytes});
}

pub export fn qs_mlx_commit_residency() callconv(.c) void {
    Err.callValue(void, implCommitResidency, .{});
}

pub export fn qs_mlx_set_stream_cb_dispatches(max_dispatches: u32) callconv(.c) u32 {
    return Err.callOrDefault(
        u32,
        "qs_mlx_set_stream_cb_dispatches",
        qs.FlushPolicy.defaults.decode_dispatches,
        implSetStreamCbDispatches,
        .{max_dispatches},
    );
}

pub export fn qs_mlx_fast_metal_kernel_set_write_mask(kernel_ctx: ?*anyopaque, write_in_mask: u32) callconv(.c) c_int {
    return Err.callStatus(
        "qs_mlx_fast_metal_kernel_set_write_mask",
        mapStatus,
        implSetFastMetalKernelWriteMask,
        .{ kernel_ctx, write_in_mask },
    );
}

pub export fn qs_mlx_fast_metal_kernel_set_math_mode(kernel_ctx: ?*anyopaque, math_mode: c_int) callconv(.c) c_int {
    return Err.callStatus(
        "qs_mlx_fast_metal_kernel_set_math_mode",
        mapStatus,
        implSetFastMetalKernelMathMode,
        .{ kernel_ctx, math_mode },
    );
}

pub export fn qs_mlx_fast_gated_delta_update_states(
    out_vec_ctx: ?*?*anyopaque,
    q_ctx: ?*anyopaque,
    k_ctx: ?*anyopaque,
    v_ctx: ?*anyopaque,
    gates_ctx: ?*anyopaque,
    beta_ctx: ?*anyopaque,
    initial_ctx: ?*anyopaque,
    mask_ctx: ?*anyopaque,
    has_state_at: bool,
    state_at: c_int,
    intermediate_states: bool,
    stream_ctx: ?*anyopaque,
) callconv(.c) c_int {
    return Err.callStatus(
        "qs_mlx_fast_gated_delta_update_states",
        mapStatus,
        implFastGatedDeltaUpdateStates,
        .{ out_vec_ctx, q_ctx, k_ctx, v_ctx, gates_ctx, beta_ctx, initial_ctx, mask_ctx, has_state_at, state_at, intermediate_states, stream_ctx },
    );
}

pub export fn qs_mlx_set_enable_tf32(enable: c_int) callconv(.c) c_int {
    return Err.callStatus("qs_mlx_set_enable_tf32", mapStatus, implSetEnableTf32, .{enable});
}

pub export fn qs_mlx_kv_alloc_stats(out: ?*mlx.KvAllocStats) callconv(.c) c_int {
    return Err.callOrDefault(c_int, "qs_mlx_kv_alloc_stats", -1, implKvAllocStats, .{out});
}

pub export fn qs_mlx_get_enable_tf32() callconv(.c) c_int {
    return Err.callOrDefault(c_int, "qs_mlx_get_enable_tf32", -1, implGetEnableTf32, .{});
}

pub export fn qs_mlx_set_enable_int8_qmm(enable: c_int) callconv(.c) c_int {
    return Err.callStatus("qs_mlx_set_enable_int8_qmm", mapStatus, implSetEnableInt8Qmm, .{enable});
}

pub export fn qs_mlx_get_enable_int8_qmm() callconv(.c) c_int {
    return Err.callOrDefault(c_int, "qs_mlx_get_enable_int8_qmm", -1, implGetEnableInt8Qmm, .{});
}

pub export fn qs_mlx_array_writable_data(out: ?*?*anyopaque, array_ctx: ?*anyopaque) callconv(.c) c_int {
    return Err.callStatus("qs_mlx_array_writable_data", mapStatus, implArrayWritableData, .{ out, array_ctx });
}

pub export fn qs_mlx_array_info(
    ndim: ?*usize,
    shape: ?*[*]const c_int,
    dtype: ?*c_int,
    size: ?*usize,
    array_ctx: ?*anyopaque,
) callconv(.c) c_int {
    return Err.callStatus("qs_mlx_array_info", mapStatus, implArrayInfo, .{ ndim, shape, dtype, size, array_ctx });
}

pub export fn qs_mlx_empty_exact(
    out_array_ctx: ?*?*anyopaque,
    shape: ?[*]const c_int,
    shape_num: usize,
    dtype: c_int,
) callconv(.c) c_int {
    return Err.callStatus("qs_mlx_empty_exact", mapStatus, implEmptyExact, .{ out_array_ctx, shape, shape_num, dtype });
}

pub export fn qs_mlx_io_gguf_get_metadata_keys(
    keys_ctx: ?*?*anyopaque,
    gguf_ctx: ?*anyopaque,
) callconv(.c) c_int {
    return Err.callStatus("qs_mlx_io_gguf_get_metadata_keys", mapStatus, implGgufMetadataKeys, .{ keys_ctx, gguf_ctx });
}

pub export fn qs_mlx_quantized_matmul_global_scale(
    res_ctx: ?*?*anyopaque,
    x_ctx: ?*anyopaque,
    w_ctx: ?*anyopaque,
    scales_ctx: ?*anyopaque,
    biases_ctx: ?*anyopaque,
    transpose: bool,
    has_group_size: bool,
    group_size: c_int,
    has_bits: bool,
    bits: c_int,
    mode: ?[*:0]const u8,
    global_scale_ctx: ?*anyopaque,
    stream_ctx: ?*anyopaque,
) callconv(.c) c_int {
    return Err.callStatus(
        "qs_mlx_quantized_matmul_global_scale",
        mapStatus,
        implQuantizedMatmulGlobalScale,
        .{ res_ctx, x_ctx, w_ctx, scales_ctx, biases_ctx, transpose, has_group_size, group_size, has_bits, bits, mode, global_scale_ctx, stream_ctx },
    );
}

/// Exhaustive list of always-exported C-ABI functions enforced by `cabi_error.auditExports`
/// and the build-time `ext-cabi-audit` binary symbol check.
pub const exported_symbols = [_][]const u8{
    "qs_abi_version",
    "qs_version_string",
    "qs_ext_init_backend",
    "qs_backend_load",
    "qs_backend_discover",
    "qs_backend_is_loaded",
    "qs_backend_name",
    "qs_ext_shutdown",
    "qs_ext_last_error",
    "qs_ext_set_math_order",
    "qs_ext_get_math_order",
    "qs_ext_set_memory_budget",
    "qs_mlx_prewarm_pool",
    "qs_mlx_commit_residency",
    "qs_mlx_set_stream_cb_dispatches",
    "qs_ext_arena_create",
    "qs_ext_arena_destroy",
    "qs_ext_arena_reset",
    "qs_ext_arena_used",
    "qs_ext_arena_high_water",
    "qs_ext_graph_create",
    "qs_ext_graph_destroy",
    "qs_ext_graph_cmd_count",
    "qs_ext_register_op",
    "qs_ext_freeze",
    "qs_ext_has_op",
    "qs_ext_invoke_op",
    "qs_ext_list_ops",
    "qs_ext_op_count",
    "qs_mlx_fast_metal_kernel_set_write_mask",
    "qs_mlx_fast_metal_kernel_set_math_mode",
    "qs_mlx_fast_gated_delta_update_states",
    "qs_mlx_set_enable_tf32",
    "qs_mlx_get_enable_tf32",
    "qs_mlx_set_enable_int8_qmm",
    "qs_mlx_get_enable_int8_qmm",
    "qs_mlx_kv_alloc_stats",
    "qs_mlx_quantized_matmul_global_scale",
    "qs_mlx_array_writable_data",
    "qs_mlx_array_info",
    "qs_mlx_empty_exact",
    "qs_mlx_io_gguf_get_metadata_keys",
};

/// Exhaustive list of `qs_*` prototypes declared in `include/quicksilver_ext.h`
/// (all `qs_ext_*` exports plus the 4 `qs_mlx_*` helpers). Verified 1-to-1 both ways
/// against `exported_symbols` below and by `ext-cabi-audit`.
pub const ext_header_symbols = [_][]const u8{
    "qs_ext_init_backend",
    "qs_ext_shutdown",
    "qs_ext_last_error",
    "qs_ext_set_math_order",
    "qs_ext_get_math_order",
    "qs_ext_set_memory_budget",
    "qs_mlx_prewarm_pool",
    "qs_mlx_commit_residency",
    "qs_mlx_set_stream_cb_dispatches",
    "qs_mlx_fast_metal_kernel_set_write_mask",
    "qs_mlx_fast_metal_kernel_set_math_mode",
    "qs_mlx_fast_gated_delta_update_states",
    "qs_mlx_set_enable_tf32",
    "qs_mlx_get_enable_tf32",
    "qs_mlx_set_enable_int8_qmm",
    "qs_mlx_get_enable_int8_qmm",
    "qs_mlx_kv_alloc_stats",
    "qs_mlx_quantized_matmul_global_scale",
    "qs_mlx_array_writable_data",
    "qs_mlx_array_info",
    "qs_mlx_empty_exact",
    "qs_mlx_io_gguf_get_metadata_keys",
    "qs_ext_arena_create",
    "qs_ext_arena_destroy",
    "qs_ext_arena_reset",
    "qs_ext_arena_used",
    "qs_ext_arena_high_water",
    "qs_ext_graph_create",
    "qs_ext_graph_destroy",
    "qs_ext_graph_cmd_count",
    "qs_ext_register_op",
    "qs_ext_freeze",
    "qs_ext_has_op",
    "qs_ext_invoke_op",
    "qs_ext_list_ops",
    "qs_ext_op_count",
};

comptime {
    @setEvalBranchQuota(50_000);
    const contains = struct {
        fn has(list: []const []const u8, target: []const u8) bool {
            for (list) |s| {
                if (std.mem.eql(u8, s, target)) return true;
            }
            return false;
        }
    }.has;

    // Every `ext_header_symbols` entry must belong to `exported_symbols`, with no duplicates.
    for (ext_header_symbols, 0..) |sym, i| {
        for (ext_header_symbols[0..i]) |prev| {
            if (std.mem.eql(u8, prev, sym)) {
                @compileError("duplicate entry in ext_header_symbols: " ++ sym);
            }
        }
        if (!contains(&exported_symbols, sym)) {
            @compileError("ext_header_symbols entry not in exported_symbols: " ++ sym);
        }
    }
    // Every `qs_ext_*` / `qs_mlx_*` symbol in `exported_symbols` must be declared in
    // `ext_header_symbols`.
    for (exported_symbols) |sym| {
        if (std.mem.startsWith(u8, sym, "qs_ext_") or std.mem.startsWith(u8, sym, "qs_mlx_")) {
            if (!contains(&ext_header_symbols, sym)) {
                @compileError("exported symbol missing from ext_header_symbols: " ++ sym);
            }
        }
    }
}

/// Subset of `exported_symbols` declared with prefix `qs_backend_` in `include/quicksilver_backend.h`.
pub const backend_header_symbols = [_][]const u8{
    "qs_backend_load",
    "qs_backend_discover",
    "qs_backend_is_loaded",
    "qs_backend_name",
};

/// Explicit allowlist of strictly infallible / void exports permitted to use `Err.callValue`.
pub const infallible_symbols = [_][]const u8{
    "qs_abi_version",
    "qs_version_string",
    "qs_mlx_commit_residency",
    "qs_ext_set_memory_budget",
    "qs_ext_arena_destroy",
    "qs_ext_graph_destroy",
};

// ── Optional Drop-In `mlx-c` C ABI Exports (`-Dexport-mlx-abi=true`) ─────────
//
// Audit and MLX-parity contract (#396):
// - Every `mlx_*` symbol exported when `-Dexport-mlx-abi=true` preserves upstream `mlx-c`
//   ABI signatures and error-reporting semantics (`mlx_set_error_handler` + integer/NULL
//   returns); it intentionally does NOT route through `cabi_error.Slot` / `qs_ext_last_error()`.
// - `ext-cabi-audit` permits `@export` in `c_abi.zig` (`forbid_at_export = false`) solely for
//   this conditional `build_opts.export_mlx_abi` block while auditing all `pub export fn`
//   definitions strictly against `exported_symbols` and `infallible_symbols`.
// - On the compiled shared library (`nm` step 4):
//   * Default build (`-Dexport-mlx-abi=false`): defined globals must match `exported_symbols`
//     exactly (`allowed_extra_symbols = &.{}`, `allowed_prefixes = &.{}`).
//   * Drop-in build (`-Dexport-mlx-abi=true`, `--mlx-abi`): defined globals (text and data)
//     must belong to `exported_symbols` or carry prefix `mlx_` (with required sentinels
//     `mlx_empty`, `mlx_slice_update_inplace`, `mlx_add`); zero extra symbols are allowlisted.
comptime {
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
