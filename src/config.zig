// SPDX-License-Identifier: Apache-2.0
//! Single process-wide environment configuration owner for the Quicksilver runtime.
//!
//! Under the single-process rule (caller-serialized C ABI), `Memo` is a plain single-owner
//! struct with no atomics and no locks: the first top-level entry point (`Context.init*`,
//! `Device.initDefault`, `Device.initBackend`, `Device.initWithVTable`) calls `envConfig()` once
//! and memoizes the immutable `qsenv.Config` or sticky `Error.InvalidEnvValue` diagnostic.
//! `Device.initWithVTable` latches the single process-wide toggle in `device.zig` once; Zig
//! `Encoder` reads it through `device.isEagerV2Enabled()` with zero struct copies.
//!
//! Zero global override setters exist; tests run each env value in an isolated OS process or
//! exercise `Memo.loadFromLookup` with an explicit lookup callback.

const std = @import("std");
const qsenv = @import("qsenv");
const types = @import("types.zig");

const InitState = enum(u8) {
    uninit = 0,
    ok = 1,
    err = 2,
};

pub const Memo = struct {
    state: InitState = .uninit,
    cfg: qsenv.Config = qsenv.Config.defaults,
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
        if (qsenv.Config.initFromLookup(ctx, lookupFn, &diag)) |cfg| {
            self.cfg = cfg;
            self.err_len = 0;
            self.state = .ok;
            return self.cfg;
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
        if (qsenv.Config.initFromEnv(&diag)) |cfg| {
            self.cfg = cfg;
            self.err_len = 0;
            self.state = .ok;
            return self.cfg;
        } else |_| {
            self.recordDiag(diag);
            self.state = .err;
            return types.Error.InvalidEnvValue;
        }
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
        const msg = std.fmt.bufPrint(
            &self.err_buf,
            "invalid environment variable {s}=\"{s}{s}\" (expected \"0\" or \"1\")",
            .{ diag.var_name, shown, suffix },
        ) catch "invalid environment variable QS_EAGER_V2 (expected \"0\" or \"1\")";
        self.err_len = msg.len;
    }
};

var g_memo: Memo = .{};

/// Returns the immutable process-wide `qsenv.Config` (read once per image),
/// or sticky `types.Error.InvalidEnvValue` if any `qsenv` variable had a malformed value.
pub fn envConfig() types.Error!qsenv.Config {
    return g_memo.loadFromEnv();
}

/// Side-effect-free diagnostic naming the offending variable and accepted values when
/// `envConfig()` returned `types.Error.InvalidEnvValue`, or empty string otherwise.
pub fn lastEnvError() []const u8 {
    return g_memo.lastError();
}
