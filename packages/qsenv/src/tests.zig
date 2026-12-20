// SPDX-License-Identifier: Apache-2.0
const std = @import("std");
const qsenv = @import("qsenv");

const SingleVarLookup = struct {
    key: []const u8,
    val: ?[]const u8,

    fn lookup(self: @This(), name: [:0]const u8) ?[]const u8 {
        if (std.mem.eql(u8, name, self.key)) return self.val;
        return null;
    }
};

test "qsenv.parseBool01 accepts strictly 0 and 1 and refuses all malformed spellings" {
    try std.testing.expectEqual(false, try qsenv.parseBool01("0"));
    try std.testing.expectEqual(true, try qsenv.parseBool01("1"));

    const bads = [_][]const u8{
        "",
        " ",
        "true",
        "TRUE",
        "ture",
        "false",
        "on",
        "off",
        "yes",
        "no",
        "2",
        "-1",
        "01",
        "00",
        "1 ",
        " 1",
        "1\r",
        "1\n",
        "1x",
        "0 ",
    };
    for (bads) |raw| {
        try std.testing.expectError(qsenv.Error.InvalidEnvValue, qsenv.parseBool01(raw));
    }
}

test "qsenv.Config.initFromLookup treats unset and empty as default and fails closed with variable name" {
    var diag: qsenv.ParseDiagnostic = .{};

    // Unset -> table default (false).
    const unset_cfg = try qsenv.Config.initFromLookup(
        SingleVarLookup{ .key = "QS_EAGER_V2", .val = null },
        SingleVarLookup.lookup,
        &diag,
    );
    try std.testing.expectEqual(false, unset_cfg.get(.eager_v2));

    // Empty string ("") -> treated as unset (${X:-} convention).
    const empty_cfg = try qsenv.Config.initFromLookup(
        SingleVarLookup{ .key = "QS_EAGER_V2", .val = "" },
        SingleVarLookup.lookup,
        &diag,
    );
    try std.testing.expectEqual(false, empty_cfg.get(.eager_v2));

    // Explicit "0" and "1".
    const off_cfg = try qsenv.Config.initFromLookup(
        SingleVarLookup{ .key = "QS_EAGER_V2", .val = "0" },
        SingleVarLookup.lookup,
        &diag,
    );
    try std.testing.expectEqual(false, off_cfg.get(.eager_v2));

    const on_cfg = try qsenv.Config.initFromLookup(
        SingleVarLookup{ .key = "QS_EAGER_V2", .val = "1" },
        SingleVarLookup.lookup,
        &diag,
    );
    try std.testing.expectEqual(true, on_cfg.get(.eager_v2));

    // Non-empty malformed values MUST fail closed at init and name the offending variable.
    const malformed = [_][]const u8{ " ", "true", "ture", "2", "1 ", "1\r", "01", "1x" };
    for (malformed) |bad| {
        diag = .{};
        try std.testing.expectError(
            qsenv.Error.InvalidEnvValue,
            qsenv.Config.initFromLookup(
                SingleVarLookup{ .key = "QS_EAGER_V2", .val = bad },
                SingleVarLookup.lookup,
                &diag,
            ),
        );
        try std.testing.expectEqualStrings("QS_EAGER_V2", diag.var_name);
        try std.testing.expectEqualStrings(bad, diag.raw_value);
    }
}

test "qsenv MLX_ENABLE_TF32 defaults on as stock MLX does and reads 0 as off" {
    var diag: qsenv.ParseDiagnostic = .{};
    const unset_cfg = try qsenv.Config.initFromLookup(SingleVarLookup{ .key = "MLX_ENABLE_TF32", .val = null }, SingleVarLookup.lookup, &diag);
    try std.testing.expectEqual(true, unset_cfg.get(.mlx_enable_tf32));
    const off_cfg = try qsenv.Config.initFromLookup(SingleVarLookup{ .key = "MLX_ENABLE_TF32", .val = "0" }, SingleVarLookup.lookup, &diag);
    try std.testing.expectEqual(false, off_cfg.get(.mlx_enable_tf32));
    try std.testing.expectEqual(false, off_cfg.get(.eager_v2));
    try std.testing.expectError(
        qsenv.Error.InvalidEnvValue,
        qsenv.Config.initFromLookup(SingleVarLookup{ .key = "MLX_ENABLE_TF32", .val = "2" }, SingleVarLookup.lookup, &diag),
    );
    try std.testing.expectEqualStrings("MLX_ENABLE_TF32", diag.var_name);
}

test "qsenv.Config.withOverride returns an immutable copy without global mutable state" {
    const base = qsenv.Config.defaults;
    try std.testing.expectEqual(false, base.get(.eager_v2));

    const enabled = base.withOverride(.eager_v2, true);
    try std.testing.expectEqual(true, enabled.get(.eager_v2));
    try std.testing.expectEqual(false, base.get(.eager_v2));

    const disabled = enabled.withOverride(.eager_v2, false);
    try std.testing.expectEqual(false, disabled.get(.eager_v2));
}

test "qsenv.Config.initFromEnv resolves current process environment once" {
    var diag: qsenv.ParseDiagnostic = .{};
    const cfg = try qsenv.Config.initFromEnv(&diag);
    // Repeated reads of the same unchanged process env must return identical values.
    const cfg2 = try qsenv.Config.initFromEnv(&diag);
    try std.testing.expectEqual(cfg.get(.eager_v2), cfg2.get(.eager_v2));
    try std.testing.expectEqualStrings("", diag.var_name);
}

test "qsenv.formatDocs renders every TABLE entry deterministically" {
    const md = try qsenv.formatDocs(std.testing.allocator);
    defer std.testing.allocator.free(md);

    for (qsenv.TABLE) |row| {
        try std.testing.expect(std.mem.indexOf(u8, md, row.name) != null);
        try std.testing.expect(std.mem.indexOf(u8, md, row.consumer) != null);
        try std.testing.expect(std.mem.indexOf(u8, md, row.doc) != null);
    }
}
