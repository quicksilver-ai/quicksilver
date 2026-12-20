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

const CountingLookup = struct {
    counts: [qsenv.TABLE.len]usize = @splat(0),
    total: usize = 0,
    values: [qsenv.TABLE.len]?[]const u8 = @splat(null),

    fn set(self: *CountingLookup, comptime id: qsenv.VarId, val: ?[]const u8) void {
        self.values[@backingInt(id)] = val;
    }

    fn lookup(self: *CountingLookup, name: [:0]const u8) ?[]const u8 {
        self.total += 1;
        inline for (qsenv.TABLE, 0..) |row, i| {
            if (std.mem.eql(u8, name, row.name)) {
                self.counts[i] += 1;
                return self.values[i];
            }
        }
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

test "qsenv V2: uint and enum parsers refuse whitespace, suffixes, aliases, bounds overflow, and huge ints" {
    // uint: valid boundary values
    try std.testing.expectEqual(@as(u64, 0), try qsenv.parseUintRange("0", 0, qsenv.MAX_WARM_POOL_MB));
    try std.testing.expectEqual(@as(u64, 64), try qsenv.parseUintRange("64", 0, qsenv.MAX_WARM_POOL_MB));
    try std.testing.expectEqual(qsenv.MAX_WARM_POOL_MB, try qsenv.parseUintRange("4294967295", 0, qsenv.MAX_WARM_POOL_MB));

    // V2 bad uints: suffix, leading/trailing space, sign, float, max+1, u64 overflow
    const bad_uints = [_][]const u8{
        "",
        "250ms",
        " 64",
        "64 ",
        "64\n",
        "+64",
        "-1",
        "12.5",
        "64_000",
        "4294967296", // max+1 for u32 MiB
        "99999999999999999999",
    };
    for (bad_uints) |raw| {
        try std.testing.expectError(qsenv.Error.InvalidEnvValue, qsenv.parseUintRange(raw, 0, qsenv.MAX_WARM_POOL_MB));
    }

    // V1/V2 math_order enum: strictly exact lowercase "fast_lossless" | "mlx"
    try std.testing.expectEqual(qsenv.MathOrder.fast_lossless, try qsenv.parseMathOrder("fast_lossless"));
    try std.testing.expectEqual(qsenv.MathOrder.mlx, try qsenv.parseMathOrder("mlx"));

    const bad_orders = [_][]const u8{
        "",
        "precise",
        "fast",
        "MLX",
        "FAST_LOSSLESS",
        " mlx",
        "mlx ",
        "0",
        "1",
    };
    for (bad_orders) |raw| {
        try std.testing.expectError(qsenv.Error.InvalidEnvValue, qsenv.parseMathOrder(raw));
    }
}

test "qsenv V1+V2+V3: initFromLookup treats unset and empty as default and fails closed with variable name" {
    var diag: qsenv.ParseDiagnostic = .{};

    // V3: empty value ("") for EVERY row yields the exact table default across all images.
    inline for (.{ qsenv.Image.libquicksilver, qsenv.Image.quickdevice, qsenv.Image.qpk }) |img| {
        const EmptyLookup = struct {
            fn lookup(_: @This(), _: [:0]const u8) ?[]const u8 {
                return "";
            }
        };
        const cfg = try qsenv.Config.initForImageFromLookup(img, EmptyLookup{}, EmptyLookup.lookup, &diag);
        try std.testing.expectEqual(qsenv.Config.defaults.get(.math_order), cfg.get(.math_order));
        try std.testing.expectEqual(qsenv.Config.defaults.get(.warm_pool_mb), cfg.get(.warm_pool_mb));
        try std.testing.expectEqual(qsenv.Config.defaults.get(.eager_v2), cfg.get(.eager_v2));
        try std.testing.expectEqual(qsenv.Config.defaults.get(.trace_cuda), cfg.get(.trace_cuda));
        try std.testing.expectEqual(qsenv.Config.defaults.get(.unretained_cb), cfg.get(.unretained_cb));
        try std.testing.expect(cfg.get(.backend_path) == null);
        try std.testing.expectEqualStrings("max:256", cfg.get(.cuda_rms_threads));
        try std.testing.expectEqualStrings("/usr/bin:/bin", cfg.get(.path));
        try std.testing.expect(cfg.get(.home) == null);
        try std.testing.expect(cfg.get(.quickdevice_file) == null);
        try std.testing.expect(cfg.get(.quickpack_home) == null);
    }

    // V1: QUICKSILVER_MATH_ORDER=precise fails closed naming QUICKSILVER_MATH_ORDER.
    try std.testing.expectError(
        qsenv.Error.InvalidEnvValue,
        qsenv.Config.initFromLookup(
            SingleVarLookup{ .key = "QUICKSILVER_MATH_ORDER", .val = "precise" },
            SingleVarLookup.lookup,
            &diag,
        ),
    );
    try std.testing.expectEqualStrings("QUICKSILVER_MATH_ORDER", diag.var_name);
    try std.testing.expectEqualStrings("precise", diag.raw_value);

    // V2: QUICKSILVER_WARM_POOL_MB malformed values fail closed naming QUICKSILVER_WARM_POOL_MB.
    for ([_][]const u8{ "250ms", " 64", "4294967296", "99999999999999999999" }) |bad| {
        diag = .{};
        try std.testing.expectError(
            qsenv.Error.InvalidEnvValue,
            qsenv.Config.initFromLookup(
                SingleVarLookup{ .key = "QUICKSILVER_WARM_POOL_MB", .val = bad },
                SingleVarLookup.lookup,
                &diag,
            ),
        );
        try std.testing.expectEqualStrings("QUICKSILVER_WARM_POOL_MB", diag.var_name);
        try std.testing.expectEqualStrings(bad, diag.raw_value);
    }

    // V2: bool_01 rows (QS_EAGER_V2, QS_TRACE_CUDA, QUICKSILVER_UNRETAINED_CB) reject "true", " 1", "2".
    for ([_][]const u8{ "QS_EAGER_V2", "QS_TRACE_CUDA", "QUICKSILVER_UNRETAINED_CB" }) |key| {
        for ([_][]const u8{ "true", " 1", "2", "1 ", "1\r", "01", "1x" }) |bad| {
            diag = .{};
            try std.testing.expectError(
                qsenv.Error.InvalidEnvValue,
                qsenv.Config.initFromLookup(
                    SingleVarLookup{ .key = key, .val = bad },
                    SingleVarLookup.lookup,
                    &diag,
                ),
            );
            try std.testing.expectEqualStrings(key, diag.var_name);
            try std.testing.expectEqualStrings(bad, diag.raw_value);
        }
    }
}

test "qsenv image scoping: each image looks up only its owned rows, once per row" {
    var diag: qsenv.ParseDiagnostic = .{};
    var cl: CountingLookup = .{};
    cl.set(.math_order, "mlx");
    cl.set(.warm_pool_mb, "128");
    cl.set(.trace_cuda, "1");
    cl.set(.eager_v2, "1");
    cl.set(.unretained_cb, "1");
    cl.set(.backend_path, "/tmp/b1:/tmp/b2");
    cl.set(.cuda_rms_threads, "128:64,max:256");

    const cfg = try qsenv.Config.initForImageFromLookup(.libquicksilver, &cl, CountingLookup.lookup, &diag);
    try std.testing.expectEqual(qsenv.MathOrder.mlx, cfg.get(.math_order));
    try std.testing.expectEqual(@as(u64, 128), cfg.get(.warm_pool_mb));
    try std.testing.expectEqual(true, cfg.get(.trace_cuda));
    try std.testing.expectEqual(true, cfg.get(.eager_v2));
    try std.testing.expectEqual(true, cfg.get(.unretained_cb));
    try std.testing.expectEqualStrings("/tmp/b1:/tmp/b2", cfg.get(.backend_path).?);
    // Non-qpk / deleted names (such as QPK_ENDPOINT or QUICKSILVER_BACKEND) are never read by `.qpk`.
    const QpkOnlyLookup = struct {
        fn get(_: @This(), name: [:0]const u8) ?[]const u8 {
            if (std.mem.eql(u8, name, "QPK_ENDPOINT")) return "metal";
            if (std.mem.eql(u8, name, "QUICKSILVER_BACKEND")) return "rdna4";
            if (std.mem.eql(u8, name, "QUICKSILVER_ENDPOINT")) return "cuda";
            return null;
        }
    };
    const qpk_v8 = try qsenv.Config.initForImageFromLookup(.qpk, QpkOnlyLookup{}, QpkOnlyLookup.get, null);
    try std.testing.expectEqual(@as(?qsenv.Endpoint, .cuda), qpk_v8.get(.endpoint));

    try std.testing.expectEqualStrings("128:64,max:256", cfg.get(.cuda_rms_threads));

    inline for (qsenv.TABLE, 0..) |row, i| {
        const expected_calls: usize = if (row.images.libquicksilver) 1 else 0;
        try std.testing.expectEqual(expected_calls, cl.counts[i]);
    }
}

test "qsenv.Config.withOverride returns an immutable copy without global mutable state" {
    const base = qsenv.Config.defaults;
    try std.testing.expectEqual(false, base.get(.eager_v2));
    try std.testing.expectEqual(qsenv.MathOrder.fast_lossless, base.get(.math_order));
    try std.testing.expectEqual(@as(u64, 64), base.get(.warm_pool_mb));

    const updated = base.withOverride(.eager_v2, true).withOverride(.math_order, .mlx).withOverride(.warm_pool_mb, 256);
    try std.testing.expectEqual(true, updated.get(.eager_v2));
    try std.testing.expectEqual(qsenv.MathOrder.mlx, updated.get(.math_order));
    try std.testing.expectEqual(@as(u64, 256), updated.get(.warm_pool_mb));
    try std.testing.expectEqual(false, base.get(.eager_v2));
    try std.testing.expectEqual(qsenv.MathOrder.fast_lossless, base.get(.math_order));
    try std.testing.expectEqual(@as(u64, 64), base.get(.warm_pool_mb));
}

test "qsenv.Config.initFromEnv resolves current process environment once" {
    var diag: qsenv.ParseDiagnostic = .{};
    const cfg = try qsenv.Config.initFromEnv(&diag);
    const cfg2 = try qsenv.Config.initFromEnv(&diag);
    try std.testing.expectEqual(cfg.get(.eager_v2), cfg2.get(.eager_v2));
    try std.testing.expectEqual(cfg.get(.math_order), cfg2.get(.math_order));
    try std.testing.expectEqual(cfg.get(.warm_pool_mb), cfg2.get(.warm_pool_mb));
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

test "qsenv.parseEndpoint accepts canonical endpoints and refuses malformed/unknown values" {
    try std.testing.expectEqual(qsenv.Endpoint.metal, try qsenv.parseEndpoint("metal"));
    try std.testing.expectEqual(qsenv.Endpoint.metal, try qsenv.parseEndpoint("METAL"));
    try std.testing.expectEqual(qsenv.Endpoint.cuda, try qsenv.parseEndpoint("cuda"));
    try std.testing.expectEqual(qsenv.Endpoint.hip, try qsenv.parseEndpoint("hip"));
    try std.testing.expectEqual(qsenv.Endpoint.rdna4, try qsenv.parseEndpoint("rdna4"));
    try std.testing.expectEqual(qsenv.Endpoint.rdna4, try qsenv.parseEndpoint("rdna4_hsa"));
    try std.testing.expectEqual(qsenv.Endpoint.cpu, try qsenv.parseEndpoint("cpu"));
    try std.testing.expectEqualStrings("rdna4", qsenv.Endpoint.rdna4.asString());

    const bads = [_][]const u8{ "", " ", "rdna", "rdna3", "rocm", "vulkan", " metal", "metal ", "metal\n" };
    for (bads) |raw| {
        try std.testing.expectError(qsenv.Error.InvalidEnvValue, qsenv.parseEndpoint(raw));
    }
}

test "qsenv.Config QUICKSILVER_ENDPOINT resolves unset/empty to null, parses valid, fails closed on bad" {
    var diag: qsenv.ParseDiagnostic = .{};

    const unset_cfg = try qsenv.Config.initFromLookup(
        SingleVarLookup{ .key = "QUICKSILVER_ENDPOINT", .val = null },
        SingleVarLookup.lookup,
        &diag,
    );
    try std.testing.expectEqual(@as(?qsenv.Endpoint, null), unset_cfg.get(.endpoint));

    const empty_cfg = try qsenv.Config.initFromLookup(
        SingleVarLookup{ .key = "QUICKSILVER_ENDPOINT", .val = "" },
        SingleVarLookup.lookup,
        &diag,
    );
    try std.testing.expectEqual(@as(?qsenv.Endpoint, null), empty_cfg.get(.endpoint));

    const rdna_cfg = try qsenv.Config.initFromLookup(
        SingleVarLookup{ .key = "QUICKSILVER_ENDPOINT", .val = "rdna4_hsa" },
        SingleVarLookup.lookup,
        &diag,
    );
    try std.testing.expectEqual(@as(?qsenv.Endpoint, .rdna4), rdna_cfg.get(.endpoint));

    const ov = unset_cfg.withOverride(.endpoint, .cuda);
    try std.testing.expectEqual(@as(?qsenv.Endpoint, .cuda), ov.get(.endpoint));

    diag = .{};
    try std.testing.expectError(
        qsenv.Error.InvalidEnvValue,
        qsenv.Config.initFromLookup(
            SingleVarLookup{ .key = "QUICKSILVER_ENDPOINT", .val = "rdna3" },
            SingleVarLookup.lookup,
            &diag,
        ),
    );
    try std.testing.expectEqualStrings("QUICKSILVER_ENDPOINT", diag.var_name);
    try std.testing.expectEqualStrings("rdna3", diag.raw_value);
    try std.testing.expect(diag.expected.len > 0);
}
