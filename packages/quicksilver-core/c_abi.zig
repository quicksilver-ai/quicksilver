//! Core C ABI of `libquicksilver`: `qs_abi_version`, `qs_version_string`, `qs_backend_*` and
//! `qs_ext_*`. This file does not know the MLX runtime. The library root passes the process
//! runtime at comptime (`RuntimeExports`).
//!
//! Every exported C function (except `qs_ext_last_error`) enters through the shared
//! `cabi_error.Slot` wrapper so the calling thread's last error is cleared on entry and
//! guaranteed non-empty on every failing return.

const std = @import("std");
const cabi_error = @import("cabi_error");
const qs = @import("quicksilver");
const ext = qs.ext;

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

pub const AbiError = error{
    InvalidArg,
    Failed,
    OutOfMemory,
};

pub fn mapStatus(_: AbiError) c_int {
    return -1;
}

// ── Inner Implementations ────────────────────────────────────────────────────

fn implAbiVersion() u32 {
    return QUICKSILVER_ABI_VERSION;
}

fn implVersionString() [*:0]const u8 {
    return QUICKSILVER_VERSION_STRING.ptr;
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

// ── Process Runtime Port ─────────────────────────────────────────────────────

/// The process-wide runtime behind `qs_ext_init_backend`, `qs_ext_shutdown` and
/// `qs_ext_arena_create`. The library root supplies it.
pub const ProcessRuntime = struct {
    init_backend: *const fn (kind: ext.BackendKind) ext.Error!void,
    shutdown_with_registry: *const fn () ext.Error!void,
    create_arena: *const fn (capacity_bytes: usize) ext.Error!ext.Arena,
};

/// The three exports that need a runtime. Instantiate once per library: a second instance with
/// another runtime exports the same symbol names again.
pub fn RuntimeExports(comptime runtime: ProcessRuntime) type {
    return struct {
        fn implInitBackend(backend_kind: c_int) AbiError!c_int {
            const kind = std.enums.fromInt(ext.BackendKind, backend_kind) orelse {
                Err.setFmt("qs_ext_init_backend: invalid backend kind {d}", .{backend_kind});
                return error.InvalidArg;
            };
            runtime.init_backend(kind) catch |err| {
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

        fn implShutdown() AbiError!c_int {
            // T01 unified shutdown sequence under `RuntimeOwner`: registry CAS (`Busy` leaves everything
            // untouched) -> drain active RuntimeLease readers -> Runtime stream/handler quiesce -> plugin
            // `deinit_fn` content teardown -> Runtime destroy.
            runtime.shutdown_with_registry() catch |err| {
                Err.setFmtIfEmpty("qs_ext_shutdown: {s}", .{@errorName(err)});
                return error.Failed;
            };
            return 0;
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
            a.* = runtime.create_arena(capacity_bytes) catch |err| {
                std.heap.c_allocator.destroy(a);
                Err.setFmtIfEmpty("qs_ext_arena_create: {s}", .{@errorName(err)});
                return error.Failed;
            };
            return @ptrCast(a);
        }

        pub export fn qs_ext_init_backend(backend_kind: c_int) callconv(.c) c_int {
            return Err.callStatus("qs_ext_init_backend", mapStatus, implInitBackend, .{backend_kind});
        }

        pub export fn qs_ext_shutdown() callconv(.c) c_int {
            return Err.callStatus("qs_ext_shutdown", mapStatus, implShutdown, .{});
        }

        pub export fn qs_ext_arena_create(capacity_bytes: usize) callconv(.c) ?*anyopaque {
            return Err.callPtr(*anyopaque, "qs_ext_arena_create", implArenaCreate, .{capacity_bytes});
        }
    };
}

// ── Symbol Lists ─────────────────────────────────────────────────────────────

/// Exhaustive list of the C-ABI functions exported by this file, enforced by
/// `cabi_error.auditExports`. The library root adds its own names for the binary symbol check.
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

/// The `qs_ext_*` prototypes declared in `include/quicksilver_ext.h`.
pub const ext_header_symbols = [_][]const u8{
    "qs_ext_init_backend",
    "qs_ext_shutdown",
    "qs_ext_last_error",
    "qs_ext_set_math_order",
    "qs_ext_get_math_order",
    "qs_ext_set_memory_budget",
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

/// Subset of `exported_symbols` declared with prefix `qs_backend_` in `packages/quicksilver-core/include/quicksilver_backend.h`.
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
    "qs_ext_set_memory_budget",
    "qs_ext_arena_destroy",
    "qs_ext_graph_destroy",
};
