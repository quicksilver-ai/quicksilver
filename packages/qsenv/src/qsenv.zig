// SPDX-License-Identifier: Apache-2.0
//! Single-owner runtime environment reader and comptime lookup table (`qsenv`).
//!
//! Pure std + libc; zero dependencies on other Quicksilver packages.
//! Architecture (single-owner env class):
//! - ONE reader (`Config.initFromEnv`), called once at library init into an immutable `Config`.
//! - ONE comptime lookup table (`TABLE`) keyed by `VarId`: name, kind, and default.
//!   Defaults live ONLY in `TABLE`, never at call sites.
//! - Empty value (`""`) is treated as unset (`${X:-}` shell convention).
//! - Fail-closed parsing: unrecognized non-empty values return `Error.InvalidEnvValue`
//!   and populate `ParseDiagnostic.var_name` with the offending variable name.
//! - Zero lazy globals; tests construct overrides via `Config.withOverride`.
//!
//! Owns `QS_EAGER_V2` (removal expiry tracked in #464) and stock MLX's `MLX_ENABLE_TF32`.
//! Additional KEEP variables and `VarKind` variants land as rows in #494.

const std = @import("std");

pub const Error = error{
    InvalidEnvValue,
};

pub const VarKind = enum {
    /// Strict boolean toggle: unset or "" -> table default, "0" -> false, "1" -> true,
    /// any other non-empty string -> `Error.InvalidEnvValue`.
    bool_01,
};

pub const VarId = enum(usize) {
    eager_v2 = 0,
    mlx_enable_tf32 = 1,
};

pub const VarSpec = struct {
    id: VarId,
    name: [:0]const u8,
    kind: VarKind,
    default_bool: bool = false,
    consumer: []const u8,
    doc: []const u8,
};

/// Diagnostic populated when `Config.initFromEnv` / `initFromLookup` fails closed.
pub const ParseDiagnostic = struct {
    var_name: []const u8 = "",
    raw_value: []const u8 = "",
};

/// Single source of truth for all `qsenv`-owned environment variables.
pub const TABLE = [_]VarSpec{
    .{
        .id = .eager_v2,
        .name = "QS_EAGER_V2",
        .kind = .bool_01,
        .default_bool = false,
        .consumer = "src/config.zig (Encoder + Metal hot path)",
        .doc = "Enable eager runtime v2 hot-path optimizations (lock-free encoder resolve, PSO dedup, cached IMP dispatch). Temporary rollout toggle tracked for removal in #464.",
    },
    .{
        .id = .mlx_enable_tf32,
        .name = "MLX_ENABLE_TF32",
        .kind = .bool_01,
        .default_bool = true,
        .consumer = "src/mlx_compat/gather.zig (gather_mm and gather_qmm rhs NAX choice)",
        .doc = "Stock MLX's tf32 switch (MLX 0.33.0 `env::enable_tf32`, default on): `0` keeps float32 gather matmuls off the NAX rhs kernels, as stock does.",
    },
};

comptime {
    const field_count = @typeInfo(VarId).@"enum".field_names.len;
    if (TABLE.len != field_count) {
        @compileError("qsenv.TABLE length must match VarId enum field count");
    }
    for (TABLE, 0..) |row, i| {
        if (@backingInt(row.id) != i) {
            @compileError("qsenv.TABLE rows must be ordered by @intFromEnum(VarId)");
        }
        if (row.consumer.len == 0) {
            @compileError("qsenv.TABLE rows must declare a non-empty consumer");
        }
        if (row.doc.len == 0) {
            @compileError("qsenv.TABLE rows must declare a non-empty doc description");
        }
        for (TABLE[0..i]) |prev| {
            if (std.mem.eql(u8, row.name, prev.name)) {
                @compileError("duplicate variable name in qsenv.TABLE");
            }
        }
    }
}

pub fn specFor(comptime id: VarId) VarSpec {
    return TABLE[@backingInt(id)];
}

pub fn ValueType(comptime id: VarId) type {
    return switch (specFor(id).kind) {
        .bool_01 => bool,
    };
}

pub fn defaultValue(comptime id: VarId) ValueType(id) {
    const row = comptime specFor(id);
    return switch (row.kind) {
        .bool_01 => row.default_bool,
    };
}

/// Strict fail-closed `"0"` / `"1"` parser for non-empty `.bool_01` values.
/// Rejects whitespace-padded values, `"true"`, `"ture"`, `"false"`, `"2"`, `"01"`, etc.
pub fn parseBool01(raw: []const u8) Error!bool {
    if (std.mem.eql(u8, raw, "0")) return false;
    if (std.mem.eql(u8, raw, "1")) return true;
    return Error.InvalidEnvValue;
}

/// Immutable runtime configuration resolved once at init from `TABLE`.
pub const Config = struct {
    eager_v2: bool = defaultValue(.eager_v2),
    mlx_enable_tf32: bool = defaultValue(.mlx_enable_tf32),

    /// Compile-time default config (equivalent to every variable unset or empty).
    pub const defaults: Config = .{};

    /// Parse all rows in `TABLE` once from the current process environment.
    /// Empty values (`""`) are treated as unset (`${X:-}` convention).
    /// Fails closed with `Error.InvalidEnvValue` and fills `diag` on any malformed value.
    pub fn initFromEnv(diag: ?*ParseDiagnostic) Error!Config {
        const ProcessEnv = struct {
            fn lookup(_: @This(), name: [:0]const u8) ?[]const u8 {
                const ptr = std.c.getenv(name.ptr) orelse return null;
                return std.mem.span(ptr);
            }
        };
        return initFromLookup(ProcessEnv{}, ProcessEnv.lookup, diag);
    }

    /// Pure deterministic parser over a caller-provided lookup function.
    pub fn initFromLookup(
        ctx: anytype,
        comptime lookupFn: fn (@TypeOf(ctx), [:0]const u8) ?[]const u8,
        diag: ?*ParseDiagnostic,
    ) Error!Config {
        if (diag) |d| d.* = .{};
        var cfg: Config = defaults;
        inline for (TABLE) |row| {
            if (lookupFn(ctx, row.name)) |raw| {
                // Empty string is equivalent to unset (`${X:-}` convention).
                if (raw.len != 0) {
                    const val = parseBool01(raw) catch |err| {
                        if (diag) |d| {
                            d.* = .{ .var_name = row.name, .raw_value = raw };
                        }
                        return err;
                    };
                    switch (row.id) {
                        .eager_v2 => cfg.eager_v2 = val,
                        .mlx_enable_tf32 => cfg.mlx_enable_tf32 = val,
                    }
                }
            }
        }
        return cfg;
    }

    /// Type-safe table getter. Callers never pass variable names or fallback defaults.
    pub fn get(self: Config, comptime id: VarId) ValueType(id) {
        return switch (id) {
            .eager_v2 => self.eager_v2,
            .mlx_enable_tf32 => self.mlx_enable_tf32,
        };
    }

    /// Returns a new immutable `Config` with one variable overridden (for tests and scoped harnesses).
    pub fn withOverride(self: Config, comptime id: VarId, val: ValueType(id)) Config {
        var next = self;
        switch (id) {
            .eager_v2 => next.eager_v2 = val,
            .mlx_enable_tf32 => next.mlx_enable_tf32 = val,
        }
        return next;
    }
};

/// Render the `TABLE` into a deterministic Markdown reference table for `docs/ENVIRONMENT.md`.
pub fn formatDocs(allocator: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, "| Variable | Grammar | Default | Consumer | Description |\n");
    try out.appendSlice(allocator, "|---|---|---|---|---|\n");
    inline for (TABLE) |row| {
        const grammar_str = switch (row.kind) {
            .bool_01 => "`0` \\| `1`",
        };
        const default_str = switch (row.kind) {
            .bool_01 => if (row.default_bool) "`1`" else "`0`",
        };
        try out.print(
            allocator,
            "| `{s}` | {s} | {s} | `{s}` | {s} |\n",
            .{ row.name, grammar_str, default_str, row.consumer, row.doc },
        );
    }
    return out.toOwnedSlice(allocator);
}
