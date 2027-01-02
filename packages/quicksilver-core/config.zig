// SPDX-License-Identifier: Apache-2.0
//! Single process-wide environment configuration owner for the Quicksilver host runtime (`libquicksilver`).
//!
//! Three-rule ownership invariant (#494):
//! 1. Pre-object paths (backend discovery/lookup, `qs.defaultOrder()`, `qs.lastError()`) ask
//!    `config.zig`, which loads the single private memo (`g_memo`) on first use and returns
//!    `types.Error.InvalidEnvValue` with a sticky diagnostic on any malformed value.
//! 2. Objects (`Device`) capture an immutable `Snapshot` at init (`config.snapshot()`) and hot
//!    paths read `dev.env` infallibly with zero environment access.
//! 3. Backend plugin libraries compile with `qs_image_opts.is_plugin = true`, turning any
//!    environment load into a compile-time error (`@compileError`). Plugin-needed values flow
//!    from the host via `BackendConfig`.

const std = @import("std");
const qsenv = @import("qsenv");
const quickdevice = @import("quickdevice");
const qs_image_opts = @import("qs_image_opts");
const types = @import("types.zig");

// `qsenv.MathOrder` and `types.MathOrder` are kept as separate enums so `types.zig` stays
// free of `qsenv` imports (`ENV-2`); this comptime check pins their integer representation.
comptime {
    if (@backingInt(qsenv.MathOrder.fast_lossless) != @backingInt(types.MathOrder.fast_lossless) or
        @backingInt(qsenv.MathOrder.mlx) != @backingInt(types.MathOrder.mlx))
    {
        @compileError("qsenv.MathOrder must match types.MathOrder");
    }
}

/// Re-export single-owner `qsenv` name and grammar helpers for core tests and callers.
pub const envName = qsenv.name;
pub const envGrammarExpected = qsenv.grammarExpected;

fn toTypesMathOrder(m: qsenv.MathOrder) types.MathOrder {
    return switch (m) {
        .fast_lossless => .fast_lossless,
        .mlx => .mlx,
    };
}

/// Immutable per-`Device` snapshot of all `libquicksilver` environment values captured at
/// `Device` creation from the single process memo. Hot paths read `dev.env` infallibly.
pub const Snapshot = struct {
    math_order: types.MathOrder,
    warm_pool_bytes: usize,
    cuda_rms_formula: qsenv.RmsFormula,
    trace_cuda: bool,
    strict_cow: bool,
    no_prewarm: bool,
    mlx_enable_tf32: bool,
    mlx_enable_int8_qmm: bool,
    mlx_disable_compile: bool,
    kv_trace: bool,
    kv_exact: bool,
};

/// `qsenv.Memo(.libquicksilver)` in the types of the core. Exported for deterministic
/// lookup-callback unit tests.
pub const Memo = struct {
    inner: qsenv.Memo(.libquicksilver) = .{},
    runtime_err_buf: [256]u8 = undefined,
    runtime_err_len: usize = 0,

    pub fn loadFromLookup(
        self: *Memo,
        ctx: anytype,
        comptime lookupFn: fn (@TypeOf(ctx), [:0]const u8) ?[]const u8,
    ) types.Error!qsenv.Config {
        return self.inner.loadFromLookup(ctx, lookupFn) catch return types.Error.InvalidEnvValue;
    }

    pub fn loadFromEnv(self: *Memo) types.Error!qsenv.Config {
        return self.loadFromLookup({}, qsenv.Config.lookupProcessEnv);
    }

    pub fn loaded(self: *const Memo) types.Error!qsenv.Config {
        return self.inner.loaded() catch return types.Error.InvalidEnvValue;
    }

    pub fn loadedRmsFormula(self: *const Memo) types.Error!qsenv.RmsFormula {
        const cfg = try self.loaded();
        return qsenv.RmsFormula.parse(cfg.get(.cuda_rms_threads)) catch return types.Error.InvalidEnvValue;
    }

    pub fn makeSnapshot(self: *const Memo) types.Error!Snapshot {
        const cfg = try self.loaded();
        return .{
            .math_order = toTypesMathOrder(cfg.get(.math_order)),
            .warm_pool_bytes = @as(usize, @intCast(cfg.get(.warm_pool_mb))) * 1024 * 1024,
            .cuda_rms_formula = try self.loadedRmsFormula(),
            .trace_cuda = cfg.get(.trace_cuda),
            .strict_cow = cfg.get(.strict_cow),
            .no_prewarm = cfg.get(.no_prewarm),
            .mlx_enable_tf32 = cfg.get(.mlx_enable_tf32),
            .mlx_enable_int8_qmm = cfg.get(.mlx_enable_int8_qmm),
            .mlx_disable_compile = cfg.get(.mlx_disable_compile),
            .kv_trace = cfg.get(.kv_trace),
            .kv_exact = cfg.get(.kv_exact),
        };
    }

    pub fn setRuntimeError(self: *Memo, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.runtime_err_buf, fmt, args) catch |err| switch (err) {
            error.NoSpaceLeft => self.runtime_err_buf[0..],
        };
        self.runtime_err_len = s.len;
    }

    pub fn clearRuntimeError(self: *Memo) void {
        self.runtime_err_len = 0;
    }

    pub fn lastError(self: *const Memo) []const u8 {
        const memo_err = self.inner.lastError();
        if (memo_err.len > 0) return memo_err;
        return self.runtime_err_buf[0..self.runtime_err_len];
    }

    pub fn setForTest(self: *Memo, cfg: qsenv.Config) types.Error!void {
        if (comptime !@import("builtin").is_test) @compileError("config.Memo.setForTest is test-only");
        self.runtime_err_len = 0;
        self.inner.setForTest(cfg);
        _ = try self.loadedRmsFormula();
    }

    pub fn resetForTest(self: *Memo) void {
        if (comptime !@import("builtin").is_test) @compileError("config.Memo.resetForTest is test-only");
        self.runtime_err_len = 0;
        self.inner.resetForTest();
    }
};

var g_memo: Memo = .{};

/// Private host-only process environment loader.
/// Backend plugin libraries (`qs_image_opts.is_plugin == true`) refuse compilation here.
fn loadProcessEnv() types.Error!*const Memo {
    if (comptime qs_image_opts.is_plugin) {
        @compileError("quicksilver: backend plugin images must never load process environment variables; pass values from host via BackendConfig");
    }
    _ = try g_memo.loadFromEnv();
    return &g_memo;
}

/// Captures an immutable `Snapshot` for a newly initialized `Device`, loading the process memo on first use.
pub fn snapshot() types.Error!Snapshot {
    const memo = try loadProcessEnv();
    return memo.makeSnapshot();
}

/// Pre-object getter for backend plugin discovery (`QUICKSILVER_BACKEND_PATH`), loading the memo on first use.
pub fn backendSearchPath() types.Error!?[]const u8 {
    const memo = try loadProcessEnv();
    return memo.inner.cfg.get(.backend_path);
}

/// Pre-object getter for `QUICKSILVER_ENDPOINT`, loading the memo on first use.
pub fn endpoint() types.Error!?[]const u8 {
    const memo = try loadProcessEnv();
    return memo.inner.cfg.get(.endpoint);
}

/// Pre-object getter for `QUICKSILVER_MATH_ORDER`, loading the memo on first use.
pub fn mathOrder() types.Error!types.MathOrder {
    const memo = try loadProcessEnv();
    return toTypesMathOrder(memo.inner.cfg.get(.math_order));
}

/// Pre-object getter for `QUICKSILVER_STRICT_COW`, loading the memo on first use.
pub fn strictCowCustomWrites() types.Error!bool {
    const memo = try loadProcessEnv();
    return memo.inner.cfg.get(.strict_cow);
}

/// Pre-object getter for `MLX_ENABLE_TF32`, loading the memo on first use.
pub fn mlxEnableTf32() types.Error!bool {
    const memo = try loadProcessEnv();
    return memo.inner.cfg.get(.mlx_enable_tf32);
}

/// Pre-object getter for `MLX_ENABLE_INT8_QMM`, loading the memo on first use.
pub fn mlxEnableInt8Qmm() types.Error!bool {
    const memo = try loadProcessEnv();
    return memo.inner.cfg.get(.mlx_enable_int8_qmm);
}

/// Pre-object getter for `MLX_DISABLE_COMPILE`, loading the memo on first use.
pub fn mlxDisableCompile() types.Error!bool {
    const memo = try loadProcessEnv();
    return memo.inner.cfg.get(.mlx_disable_compile);
}

/// Pre-object getter for `QUICKSILVER_CAPACITY_SPIN_US`, loading the memo on first use.
pub fn capacitySpinUs() types.Error!u64 {
    const memo = try loadProcessEnv();
    return memo.inner.cfg.get(.capacity_spin_us);
}

/// Pre-object getter for `QUICKSILVER_RDNA_BACKEND`, loading the memo on first use.
pub fn rdnaBackend() types.Error!?[]const u8 {
    const memo = try loadProcessEnv();
    return memo.inner.cfg.get(.rdna_backend);
}

pub fn rocrVisibleDevices() types.Error!?[]const u8 {
    const memo = try loadProcessEnv();
    return memo.inner.cfg.get(.rocr_visible_devices);
}

pub fn hipVisibleDevices() types.Error!?[]const u8 {
    const memo = try loadProcessEnv();
    return memo.inner.cfg.get(.hip_visible_devices);
}

pub fn cudaVisibleDevices() types.Error!?[]const u8 {
    const memo = try loadProcessEnv();
    return memo.inner.cfg.get(.cuda_visible_devices);
}

pub fn cudaDeviceOrder() types.Error!?[]const u8 {
    const memo = try loadProcessEnv();
    return memo.inner.cfg.get(.cuda_device_order);
}

/// Pre-object getter for vendor GPU visibility variables (#2439), loading the memo on first use.
pub fn visibleDevices() types.Error!quickdevice.VisibleDevices {
    const memo = try loadProcessEnv();
    return .{
        .rocr = memo.inner.cfg.get(.rocr_visible_devices),
        .hip = memo.inner.cfg.get(.hip_visible_devices),
        .cuda = memo.inner.cfg.get(.cuda_visible_devices),
        .cuda_device_order = memo.inner.cfg.get(.cuda_device_order),
    };
}

/// Pre-object getter for the device files of the user (`HOME`, `QUICKDEVICE_FILE`), loading the memo on first use.
pub fn overlaySources() types.Error!quickdevice.OverlaySources {
    const memo = try loadProcessEnv();
    return .{ .home = memo.inner.cfg.get(.home), .env_file = memo.inner.cfg.get(.quickdevice_file) };
}

/// Records a runtime environment validation error (for example an empty or out-of-range GPU
/// visibility variable) so `lastEnvError()` and `qs.lastError()` name the offending variable.
pub fn setRuntimeEnvError(comptime fmt: []const u8, args: anytype) void {
    g_memo.setRuntimeError(fmt, args);
}

pub fn clearRuntimeEnvError() void {
    g_memo.clearRuntimeError();
}

/// Returns the sticky environment diagnostic after ensuring the process memo has been loaded,
/// or `""` when the process environment is valid.
pub fn lastEnvError() []const u8 {
    _ = loadProcessEnv() catch {};
    return g_memo.lastError();
}

/// Test-only seam: installs an explicit `qsenv.Config` into the process memo without touching OS env.
pub fn setForTest(cfg: qsenv.Config) types.Error!void {
    if (comptime !@import("builtin").is_test) @compileError("config.setForTest is test-only");
    try g_memo.setForTest(cfg);
}

/// Test-only seam: sets RDNA backend/visible-device overrides into the process memo without
/// naming `qsenv` outside `config.zig`.
pub fn setRdnaForTest(rdna_backend: ?[]const u8, rocr_visible_devices: ?[]const u8) types.Error!void {
    return setRdnaWithHipForTest(rdna_backend, rocr_visible_devices, null);
}

pub fn setRdnaWithHipForTest(
    rdna_backend: ?[]const u8,
    rocr_visible_devices: ?[]const u8,
    hip_visible_devices: ?[]const u8,
) types.Error!void {
    return setVisibleDevicesForTest(rdna_backend, rocr_visible_devices, hip_visible_devices, null);
}

pub fn setVisibleDevicesForTest(
    rdna_backend: ?[]const u8,
    rocr_visible_devices: ?[]const u8,
    hip_visible_devices: ?[]const u8,
    cuda_visible_devices: ?[]const u8,
) types.Error!void {
    if (comptime !@import("builtin").is_test) @compileError("config.setVisibleDevicesForTest is test-only");
    var cfg = qsenv.Config.defaults;
    cfg.rdna_backend = rdna_backend;
    cfg.rocr_visible_devices = rocr_visible_devices;
    cfg.hip_visible_devices = hip_visible_devices;
    cfg.cuda_visible_devices = cuda_visible_devices;
    try g_memo.setForTest(cfg);
}

/// Test-only seam: resets the process memo back to `.uninit`.
pub fn resetForTest() void {
    if (comptime !@import("builtin").is_test) @compileError("config.resetForTest is test-only");
    g_memo.resetForTest();
}
