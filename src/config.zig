// SPDX-License-Identifier: Apache-2.0
//! Single process-wide environment configuration owner for the Quicksilver host runtime (`libquicksilver`).
//!
//! Three-rule ownership invariant (#494):
//! 1. Pre-object paths (backend discovery/lookup, `qs.getMathOrder()`, `qs.lastError()`) ask
//!    `config.zig`, which loads the single private memo (`g_memo`) on first use and returns
//!    `types.Error.InvalidEnvValue` with a sticky diagnostic on any malformed value.
//! 2. Objects (`Device`) capture an immutable `Snapshot` at init (`config.snapshot()`) and hot
//!    paths read `dev.env` infallibly with zero environment access.
//! 3. Backend plugin libraries compile with `qs_image_opts.is_plugin = true`, turning any
//!    environment load into a compile-time error (`@compileError`). Plugin-needed values flow
//!    from the host via `BackendConfig`.

const std = @import("std");
const qsenv = @import("qsenv");
const backend_catalog = @import("backend_catalog");
const qs_image_opts = @import("qs_image_opts");
const types = @import("types.zig");
const cuda_tuning = @import("cuda/tuning.zig");

// `qsenv.MathOrder` and `types.MathOrder` are kept as separate enums so `types.zig` stays
// free of `qsenv` imports (`ENV-2`); this comptime check pins their integer representation.
// Similarly, `qsenv.Endpoint` is pinned against `backend_catalog.ENTRIES` shorthands + `"cpu"`
// so `qsenv` (zero package dependencies) can never drift from `backend_catalog` (#826).
comptime {
    if (@intFromEnum(qsenv.MathOrder.fast_lossless) != @intFromEnum(types.MathOrder.fast_lossless) or
        @intFromEnum(qsenv.MathOrder.mlx) != @intFromEnum(types.MathOrder.mlx))
    {
        @compileError("qsenv.MathOrder must match types.MathOrder");
    }
    const ep_fields = @typeInfo(qsenv.Endpoint).@"enum".field_names;
    if (ep_fields.len != backend_catalog.ENTRIES.len + 1) {
        @compileError("qsenv.Endpoint must match backend_catalog.ENTRIES shorthands plus cpu");
    }
    for (backend_catalog.ENTRIES) |entry| {
        const ep = qsenv.parseEndpoint(entry.shorthand) catch
            @compileError("backend_catalog shorthand missing from qsenv.Endpoint: " ++ entry.shorthand);
        if (!std.mem.eql(u8, ep.asString(), entry.shorthand)) {
            @compileError("qsenv.Endpoint.asString mismatch for " ++ entry.shorthand);
        }
    }
    const cpu_ep = qsenv.parseEndpoint("cpu") catch @compileError("qsenv.Endpoint missing cpu");
    if (!std.mem.eql(u8, cpu_ep.asString(), "cpu")) {
        @compileError("qsenv.Endpoint.cpu mismatch");
    }
}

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
    cuda_rms_formula: cuda_tuning.RmsFormula,
    trace_cuda: bool,
    eager_v2: bool,
    unretained_cb: bool,
};

/// Single load-once state machine wrapping `qsenv.Memo(.libquicksilver)` plus the validated
/// `cuda/tuning.RmsFormula`. Exported for deterministic lookup-callback unit tests.
pub const Memo = struct {
    inner: qsenv.Memo(.libquicksilver) = .{},
    rms_formula: cuda_tuning.RmsFormula = cuda_tuning.RmsFormula.default,

    pub fn loadFromLookup(
        self: *Memo,
        ctx: anytype,
        comptime lookupFn: fn (@TypeOf(ctx), [:0]const u8) ?[]const u8,
    ) types.Error!qsenv.Config {
        switch (self.inner.state) {
            .ok => return self.inner.cfg,
            .err => return types.Error.InvalidEnvValue,
            .uninit => {},
        }
        const cfg = self.inner.loadFromLookup(ctx, lookupFn) catch return types.Error.InvalidEnvValue;
        return self.validateAndCommit(cfg);
    }

    pub fn loadFromEnv(self: *Memo) types.Error!qsenv.Config {
        return self.loadFromLookup({}, qsenv.Config.lookupProcessEnv);
    }

    fn validateAndCommit(self: *Memo, cfg: qsenv.Config) types.Error!qsenv.Config {
        const formula_raw = cfg.get(.cuda_rms_threads);
        const parsed_formula = cuda_tuning.RmsFormula.parse(formula_raw) catch {
            self.inner.fail(.{
                .var_name = "QPK_SETTING_CUDA_RMS_THREADS",
                .raw_value = formula_raw,
                .expected = "<limit>:<threads>,...,max:<threads> (threads in 32..=256, multiple of 32)",
            });
            return types.Error.InvalidEnvValue;
        };
        self.rms_formula = parsed_formula;
        return cfg;
    }

    pub fn loaded(self: *const Memo) types.Error!qsenv.Config {
        return self.inner.loaded() catch return types.Error.InvalidEnvValue;
    }

    pub fn loadedRmsFormula(self: *const Memo) types.Error!*const cuda_tuning.RmsFormula {
        _ = self.inner.loaded() catch return types.Error.InvalidEnvValue;
        return &self.rms_formula;
    }

    pub fn makeSnapshot(self: *const Memo) types.Error!Snapshot {
        const cfg = try self.loaded();
        return .{
            .math_order = toTypesMathOrder(cfg.get(.math_order)),
            .warm_pool_bytes = @as(usize, @intCast(cfg.get(.warm_pool_mb))) * 1024 * 1024,
            .cuda_rms_formula = self.rms_formula,
            .trace_cuda = cfg.get(.trace_cuda),
            .eager_v2 = cfg.get(.eager_v2),
            .unretained_cb = cfg.get(.unretained_cb),
        };
    }

    pub fn lastError(self: *const Memo) []const u8 {
        return self.inner.lastError();
    }

    pub fn setForTest(self: *Memo, cfg: qsenv.Config) types.Error!void {
        if (comptime !@import("builtin").is_test) @compileError("config.Memo.setForTest is test-only");
        self.inner.setForTest(cfg);
        _ = try self.validateAndCommit(cfg);
    }

    pub fn resetForTest(self: *Memo) void {
        if (comptime !@import("builtin").is_test) @compileError("config.Memo.resetForTest is test-only");
        self.inner.resetForTest();
        self.rms_formula = cuda_tuning.RmsFormula.default;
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

/// Pre-object getter for `QUICKSILVER_MATH_ORDER`, loading the memo on first use.
pub fn mathOrder() types.Error!types.MathOrder {
    const memo = try loadProcessEnv();
    return toTypesMathOrder(memo.inner.cfg.get(.math_order));
}

/// Pre-object getter for `QUICKSILVER_ENDPOINT`, loading the memo on first use.
pub fn endpoint() types.Error!?qsenv.Endpoint {
    const memo = try loadProcessEnv();
    return memo.inner.cfg.get(.endpoint);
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

/// Test-only seam: resets the process memo back to `.uninit`.
pub fn resetForTest() void {
    if (comptime !@import("builtin").is_test) @compileError("config.resetForTest is test-only");
    g_memo.resetForTest();
}
