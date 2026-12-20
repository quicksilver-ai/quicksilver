// SPDX-License-Identifier: Apache-2.0
//! Single process-wide environment configuration owner for the Quicksilver runtime (`libquicksilver`).
//!
//! Under the single-process rule (caller-serialized C ABI), `Memo` is a plain single-owner
//! struct with no atomics and no locks: the first top-level entry point (`Context.init*`,
//! `Device.initDefault`, `Device.initBackend`, `Device.initWithVTable`, `discoverBackends*`)
//! calls `envConfig()` once and memoizes the immutable `qsenv.Config` (plus the pre-parsed
//! `cuda/tuning.RmsFormula`) or a sticky `Error.InvalidEnvValue` diagnostic.
//!
//! Zero global override setters exist; tests run each env value in an isolated OS process or
//! exercise `Memo.loadFromLookup` with an explicit lookup callback.

const std = @import("std");
const qsenv = @import("qsenv");
const types = @import("types.zig");
const cuda_tuning = @import("cuda/tuning.zig");
const registry = @import("backend/registry.zig");

const InitState = enum(u8) {
    uninit = 0,
    ok = 1,
    err = 2,
};

// `qsenv.MathOrder` and `types.MathOrder` are kept as separate enums so `types.zig` stays
// free of `qsenv` imports (`ENV-2`); this comptime check pins their integer representation.
comptime {
    if (@intFromEnum(qsenv.MathOrder.fast_lossless) != @intFromEnum(types.MathOrder.fast_lossless) or
        @intFromEnum(qsenv.MathOrder.mlx) != @intFromEnum(types.MathOrder.mlx))
    {
        @compileError("qsenv.MathOrder must match types.MathOrder");
    }
}

pub const Memo = struct {
    state: InitState = .uninit,
    cfg: qsenv.Config = qsenv.Config.defaults,
    rms_formula: cuda_tuning.RmsFormula = cuda_tuning.RmsFormula.default,
    err_buf: [256]u8 = @splat(0),
    err_len: usize = 0,

    pub fn loadFromLookup(
        self: *Memo,
        ctx: anytype,
        comptime lookupFn: fn (@TypeOf(ctx), [:0]const u8) ?[]const u8,
    ) types.Error!qsenv.Config {
        switch (self.state) {
            .ok => return self.cfg,
            .err => return types.Error.InvalidEnvValue,
            .uninit => {},
        }
        var diag: qsenv.ParseDiagnostic = .{};
        if (qsenv.Config.initForImageFromLookup(.libquicksilver, ctx, lookupFn, &diag)) |cfg| {
            return self.finalizeLoaded(cfg);
        } else |_| {
            self.recordDiag(diag);
            self.state = .err;
            return types.Error.InvalidEnvValue;
        }
    }

    pub fn loadFromEnv(self: *Memo) types.Error!qsenv.Config {
        switch (self.state) {
            .ok => return self.cfg,
            .err => return types.Error.InvalidEnvValue,
            .uninit => {},
        }
        var diag: qsenv.ParseDiagnostic = .{};
        if (qsenv.Config.initForImageFromEnv(.libquicksilver, &diag)) |cfg| {
            return self.finalizeLoaded(cfg);
        } else |_| {
            self.recordDiag(diag);
            self.state = .err;
            return types.Error.InvalidEnvValue;
        }
    }

    fn finalizeLoaded(self: *Memo, cfg: qsenv.Config) types.Error!qsenv.Config {
        const formula_raw = cfg.get(.cuda_rms_threads);
        const parsed_formula = cuda_tuning.RmsFormula.parse(formula_raw) catch {
            self.recordDiag(.{
                .var_name = "QPK_SETTING_CUDA_RMS_THREADS",
                .raw_value = formula_raw,
                .expected = "<limit>:<threads>,...,max:<threads> (threads in 32..=256, multiple of 32)",
            });
            self.state = .err;
            return types.Error.InvalidEnvValue;
        };
        self.cfg = cfg;
        self.rms_formula = parsed_formula;
        self.err_len = 0;
        self.state = .ok;
        return self.cfg;
    }

    /// Reads an already-loaded `Config` without reading the process environment or falling back.
    /// Fails closed with `Error.InvalidEnvValue` if no entry point loaded the memo or if loading failed.
    pub fn loaded(self: *const Memo) types.Error!qsenv.Config {
        return switch (self.state) {
            .ok => self.cfg,
            .err, .uninit => types.Error.InvalidEnvValue,
        };
    }

    /// Reads the pre-parsed CUDA RMS formula from an already-loaded memo (fails closed if unloaded/failed).
    pub fn loadedRmsFormula(self: *const Memo) types.Error!*const cuda_tuning.RmsFormula {
        return switch (self.state) {
            .ok => &self.rms_formula,
            .err, .uninit => types.Error.InvalidEnvValue,
        };
    }

    pub fn lastError(self: *const Memo) []const u8 {
        if (self.state != .err) return "";
        return self.err_buf[0..self.err_len];
    }

    fn recordDiag(self: *Memo, diag: qsenv.ParseDiagnostic) void {
        const max_raw: usize = 96;
        const truncated = diag.raw_value.len > max_raw;
        const shown = diag.raw_value[0..@min(diag.raw_value.len, max_raw)];
        const suffix = if (truncated) "..." else "";
        const exp = if (diag.expected.len > 0) diag.expected else "valid value";
        const msg = std.fmt.bufPrint(
            &self.err_buf,
            "invalid environment variable {s}=\"{s}{s}\" (expected {s})",
            .{ diag.var_name, shown, suffix, exp },
        ) catch "invalid environment variable (InvalidEnvValue)";
        self.err_len = msg.len;
    }
};

var g_memo: Memo = .{};

/// Returns the immutable process-wide `qsenv.Config` (read once per image),
/// or sticky `types.Error.InvalidEnvValue` if any `libquicksilver` env var had a malformed value.
pub fn envConfig() types.Error!qsenv.Config {
    const was_uninit = (g_memo.state == .uninit);
    const cfg = try g_memo.loadFromEnv();
    if (was_uninit) {
        registry.setBackendSearchPath(cfg.get(.backend_path));
    }
    return cfg;
}

/// Side-effect-free diagnostic naming the offending variable and accepted values when
/// `envConfig()` returned `types.Error.InvalidEnvValue`, or empty string otherwise.
pub fn lastEnvError() []const u8 {
    return g_memo.lastError();
}

/// Reads the already-loaded `MathOrder` from the process memo without reading the environment.
/// Never falls back on `.err` (panics if called after a failed `envConfig()`; debug-asserts if unloaded).
pub fn loadedMathOrder() types.MathOrder {
    return switch (g_memo.state) {
        .ok => switch (g_memo.cfg.get(.math_order)) {
            .fast_lossless => .fast_lossless,
            .mlx => .mlx,
        },
        .err => @panic("quicksilver: config.loadedMathOrder called after failed envConfig()"),
        .uninit => {
            // Only pure unit code before any entry point can reach this state; never read env lazily.
            return switch (qsenv.defaultValue(.math_order)) {
                .fast_lossless => .fast_lossless,
                .mlx => .mlx,
            };
        },
    };
}

/// Resolved startup warmbuffer byte budget from the already-loaded process memo (fails closed if unloaded/failed).
pub fn loadedWarmPoolBytes() types.Error!usize {
    const cfg = try g_memo.loaded();
    return @as(usize, @intCast(cfg.get(.warm_pool_mb))) * 1024 * 1024;
}

/// Pre-parsed CUDA RMSNorm thread-count formula from the already-loaded process memo (fails closed if unloaded/failed).
pub fn loadedCudaRmsFormula() types.Error!*const cuda_tuning.RmsFormula {
    return g_memo.loadedRmsFormula();
}

/// Resolved `QS_TRACE_CUDA` boolean from the already-loaded process memo (fails closed if unloaded/failed).
pub fn loadedCudaTraceEnabled() types.Error!bool {
    const cfg = try g_memo.loaded();
    return cfg.get(.trace_cuda);
}

/// Resolved `QUICKSILVER_UNRETAINED_CB` boolean from the already-loaded process memo (fails closed if unloaded/failed).
pub fn loadedUnretainedCbEnabled() types.Error!bool {
    const cfg = try g_memo.loaded();
    return cfg.get(.unretained_cb);
}
