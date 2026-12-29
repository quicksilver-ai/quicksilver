//! Exportable C ABI for `libquicksilver.a` / `libquicksilver.dylib` / `libquicksilver.so`.
//! This is the library root. It exports the `qs_mlx_*` symbols, passes the MLX process runtime to
//! the core C ABI (`src/c_abi.zig`: `qs_abi_version`, `qs_version_string`, `qs_backend_*`,
//! `qs_ext_*`), and exports drop-in `mlx_*` symbols when compiled with `-Dexport-mlx-abi=true` (so
//! plugins linking host `libmlxc` never hit duplicate symbols).
//!
//! Every exported `qs_mlx_*` function enters through the shared `cabi_error.Slot` wrapper so the
//! calling thread's last error is cleared on entry and guaranteed non-empty on every failing return.

const std = @import("std");
const cabi_error = @import("cabi_error");
const qs = @import("quicksilver");
const core = @import("core_c_abi");
const mlx = @import("quickmlx").mlx;
const ext = qs.ext;
const build_opts = @import("build_options");

/// The core C ABI's last-error slot, spelled out here because the export audit reads each file alone.
const Err = cabi_error.Slot(ext.ExtCabiErrorTag, 1024);

comptime {
    if (Err != core.Err) {
        @compileError("the qs_mlx_* exports must use the same Slot type as the core C ABI");
    }
}

const AbiError = core.AbiError;
const mapStatus = core.mapStatus;

/// `qs_ext_init_backend`, `qs_ext_shutdown` and `qs_ext_arena_create` on the MLX process runtime.
pub const runtime_exports = core.RuntimeExports(.{
    .init_backend = mlx.initBackend,
    .shutdown_with_registry = mlx.shutdownWithGlobalRegistry,
    .create_arena = mlx.createArenaInActiveContext,
});

comptime {
    _ = runtime_exports;
}

// ── Inner Implementations ────────────────────────────────────────────────────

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

// ── Always-Exported C ABI (`qs_mlx_*`) ───────────────────────────────────────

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

/// Exhaustive list of the C-ABI functions exported by this file, enforced by
/// `cabi_error.auditExports`.
pub const mlx_exported_symbols = [_][]const u8{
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
    "qs_mlx_empty_exact",
    "qs_mlx_io_gguf_get_metadata_keys",
};

/// Every always-exported symbol of the library, enforced by the build-time `ext-cabi-audit`
/// binary symbol check.
pub const exported_symbols = core.exported_symbols ++ mlx_exported_symbols;

/// Exhaustive list of `qs_*` prototypes declared in `include/quicksilver_ext.h`
/// (all `qs_ext_*` and `qs_mlx_*` exports). Verified 1-to-1 both ways
/// against `exported_symbols` below and by `ext-cabi-audit`.
pub const ext_header_symbols = core.ext_header_symbols ++ [_][]const u8{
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
    "qs_mlx_empty_exact",
    "qs_mlx_io_gguf_get_metadata_keys",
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

/// Explicit allowlist of the infallible / void exports of this file permitted to use `Err.callValue`.
pub const mlx_infallible_symbols = [_][]const u8{
    "qs_mlx_commit_residency",
};

// ── Optional Drop-In `mlx-c` C ABI Exports (`-Dexport-mlx-abi=true`) ─────────
//
// Audit and MLX-parity contract (#396):
// - Every `mlx_*` symbol exported when `-Dexport-mlx-abi=true` preserves upstream `mlx-c`
//   ABI signatures and error-reporting semantics (`mlx_set_error_handler` + integer/NULL
//   returns); it intentionally does NOT route through `cabi_error.Slot` / `qs_ext_last_error()`.
// - `ext-cabi-audit` permits `@export` in `c_abi.zig` (`forbid_at_export = false`) solely for
//   this conditional `build_opts.export_mlx_abi` block while auditing all `pub export fn`
//   definitions strictly against `mlx_exported_symbols` and `mlx_infallible_symbols`.
// - On the compiled shared library (`nm` step 4):
//   * Default build (`-Dexport-mlx-abi=false`): defined globals must match `exported_symbols`
//     exactly (`allowed_extra_symbols = &.{}`, `allowed_prefixes = &.{}`).
//   * Drop-in build (`-Dexport-mlx-abi=true`, `--mlx-abi`): defined globals (text and data)
//     must belong to `exported_symbols` or carry prefix `mlx_` (with required sentinels
//     `mlx_empty`, `mlx_slice_update_inplace`, `mlx_add`); zero extra symbols are allowlisted.
comptime {
    if (build_opts.export_mlx_abi) {
        @setEvalBranchQuota(50000);
        for (mlx_c_names) |name| {
            @export(&@field(mlx, implementationOf(name)), .{ .name = name });
        }
        @export(&mlx.mlx_slice_update_inplace, .{ .name = "mlx_slice_update_inplace" });
        @export(&mlx.mlx_empty, .{ .name = "mlx_empty" });
    }
}

const mlx_c_names = @import("exports.zig").names;

/// The function in `mlx` that has the C signature of the `mlx-c` function `name`.
fn implementationOf(name: []const u8) []const u8 {
    if (std.mem.eql(u8, name, "mlx_fast_scaled_dot_product_attention")) return "mlx_fast_scaled_dot_product_attention_window";
    if (std.mem.eql(u8, name, "mlx_fast_metal_kernel_free")) return "mlx_fast_metal_kernel_free_c";
    if (std.mem.eql(u8, name, "mlx_fast_metal_kernel_config_free")) return "mlx_fast_metal_kernel_config_free_c";
    return name;
}

/// Spells a Zig type as C does, without `const` and spaces.
fn cType(comptime T: type) []const u8 {
    return switch (T) {
        void, anyopaque => "void",
        bool => "bool",
        c_int => "int",
        usize => "size_t",
        isize => "intptr_t",
        f16 => "float16_t",
        f32 => "float",
        f64 => "double",
        u8 => "uint8_t",
        u16 => "uint16_t",
        u32 => "uint32_t",
        u64 => "uint64_t",
        i8 => "int8_t",
        i16 => "int16_t",
        i32 => "int32_t",
        i64 => "int64_t",
        else => switch (@typeInfo(T)) {
            .optional => |o| cType(o.child),
            .pointer => |p| if (p.sentinel_ptr != null) "char*" else switch (@typeInfo(p.child)) {
                .@"fn" => |f| cSignature(f, "(*)"),
                else => cType(p.child) ++ "*",
            },
            .@"struct", .@"enum" => @typeName(T)[std.mem.lastIndexOfScalar(u8, @typeName(T), '.').? + 1 ..],
            else => @compileError("no C spelling for " ++ @typeName(T)),
        },
    };
}

fn cSignature(comptime f: std.builtin.Type.Fn, comptime declarator: []const u8) []const u8 {
    var args: []const u8 = "";
    for (f.param_types, 0..) |P, i| args = args ++ (if (i == 0) "" else ",") ++ cType(P.?);
    return cType(f.return_type.?) ++ declarator ++ "(" ++ (if (args.len == 0) "void" else args) ++ ")";
}

const CFunction = struct { name: []const u8, signature: []const u8 };

/// Every `mlx_*` function in `mlx` with the C calling convention.
fn cFunctions() []const CFunction {
    @setEvalBranchQuota(5_000_000);
    const c_convention = std.meta.activeTag(std.builtin.CallingConvention.c);
    var list: []const CFunction = &.{};
    for (@typeInfo(mlx).@"struct".decl_names) |name| {
        if (!std.mem.startsWith(u8, name, "mlx_")) continue;
        switch (@typeInfo(@TypeOf(@field(mlx, name)))) {
            .@"fn" => |f| if (std.meta.activeTag(f.attrs.@"callconv") == c_convention) {
                list = list ++ .{CFunction{ .name = name, .signature = cSignature(f, "") }};
            },
            else => {},
        }
    }
    return list;
}

test "mlx-c exports: every mlx_* function of the pinned headers is exported, with the C signature" {
    const functions = comptime cFunctions();
    const a = std.testing.allocator;
    var exported: usize = 0;
    var bad: usize = 0;
    var rows = std.mem.tokenizeScalar(u8, @embedFile("mlx-c.tsv"), '\n');
    while (rows.next()) |row| {
        const tab = std.mem.indexOfScalar(u8, row, '\t') orelse return error.InvalidManifestRow;
        const name = row[0..tab];
        const listed = for (mlx_c_names) |n| {
            if (std.mem.eql(u8, n, name)) break true;
        } else false;
        if (listed) exported += 1;
        const function = for (functions) |f| {
            if (std.mem.eql(u8, f.name, implementationOf(name))) break f;
        } else {
            if (listed) {
                bad += 1;
                std.debug.print("{s}: listed in exports.zig, but quickmlx has no such function\n", .{name});
            }
            continue;
        };
        if (!listed) {
            bad += 1;
            std.debug.print("{s}: implemented, but not listed in exports.zig\n", .{name});
        }

        var signature = try a.dupe(u8, row[tab + 1 ..]);
        defer a.free(signature);
        for ([_][2][]const u8{
            .{ "const ", "" },
            .{ " ", "" },
            .{ "bfloat16_t", "uint16_t" },
            .{ "uintptr_t", "size_t" },
            .{ "mlx_error_handler_func", "void(*)(char*,void*)" },
        }) |r| {
            const next = try std.mem.replaceOwned(u8, a, signature, r[0], r[1]);
            a.free(signature);
            signature = next;
        }
        if (!std.mem.eql(u8, signature, function.signature)) {
            bad += 1;
            std.debug.print("{s}: C has {s}, quickmlx has {s}\n", .{ name, signature, function.signature });
        }
    }
    if (exported != mlx_c_names.len) {
        bad += 1;
        std.debug.print("exports.zig lists {d} names, but only {d} functions of the headers: it has a duplicate or an unknown name\n", .{ mlx_c_names.len, exported });
    }
    try std.testing.expectEqual(0, bad);
}
