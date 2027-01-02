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

    // V3: empty value ("") for EVERY readable row owned by each image yields the exact table default,
    // and rows not owned by that image are marked unowned (#1821).
    inline for (.{ qsenv.Image.libquicksilver, qsenv.Image.quickdevice, qsenv.Image.qpk, qsenv.Image.qsrv }) |img| {
        const EmptyLookup = struct {
            fn lookup(_: @This(), _: [:0]const u8) ?[]const u8 {
                return "";
            }
        };
        const cfg = try qsenv.Config.initForImageFromLookup(img, EmptyLookup{}, EmptyLookup.lookup, &diag);
        inline for (qsenv.TABLE) |row| {
            if (comptime row.direction.isReadable()) {
                if (comptime row.images.contains(img)) {
                    try std.testing.expect(cfg.isOwnedByLoadedImage(row.id));
                    if (comptime row.preserve_empty) {
                        try std.testing.expectEqualStrings("", cfg.get(row.id).?);
                    } else {
                        try std.testing.expectEqualDeep(qsenv.Config.defaults.get(row.id), cfg.get(row.id));
                    }
                } else {
                    try std.testing.expect(!cfg.isOwnedByLoadedImage(row.id));
                }
            }
        }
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

    // V2 (#1452): QUICKSILVER_CAPACITY_SPIN_US bounds (0..=10000, default 2000) fail closed on malformed values.
    {
        try std.testing.expectEqual(@as(u64, 2000), qsenv.Config.defaults.get(.capacity_spin_us));
        const cfg_zero = try qsenv.Config.initFromLookup(
            SingleVarLookup{ .key = "QUICKSILVER_CAPACITY_SPIN_US", .val = "0" },
            SingleVarLookup.lookup,
            &diag,
        );
        try std.testing.expectEqual(@as(u64, 0), cfg_zero.get(.capacity_spin_us));
        const cfg_max = try qsenv.Config.initFromLookup(
            SingleVarLookup{ .key = "QUICKSILVER_CAPACITY_SPIN_US", .val = "10000" },
            SingleVarLookup.lookup,
            &diag,
        );
        try std.testing.expectEqual(@as(u64, 10000), cfg_max.get(.capacity_spin_us));
        for ([_][]const u8{ "10001", "-1", "2ms", " 2000" }) |bad| {
            diag = .{};
            try std.testing.expectError(
                qsenv.Error.InvalidEnvValue,
                qsenv.Config.initFromLookup(
                    SingleVarLookup{ .key = "QUICKSILVER_CAPACITY_SPIN_US", .val = bad },
                    SingleVarLookup.lookup,
                    &diag,
                ),
            );
            try std.testing.expectEqualStrings("QUICKSILVER_CAPACITY_SPIN_US", diag.var_name);
            try std.testing.expectEqualStrings(bad, diag.raw_value);
        }
    }

    // V2: bool_01 rows reject "true", " 1", "2".
    for ([_][]const u8{
        "QS_TRACE_CUDA",
        "QUICKSILVER_STRICT_COW",
        "MLX_ENABLE_TF32",
        "MLX_ENABLE_INT8_QMM",
        "MLX_DISABLE_COMPILE",
        "QUICKSILVER_KV_TRACE",
        "QUICKSILVER_KV_EXACT",
    }) |key| {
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
    cl.set(.strict_cow, "1");
    cl.set(.mlx_enable_tf32, "0");
    cl.set(.mlx_enable_int8_qmm, "1");
    cl.set(.mlx_disable_compile, "1");
    cl.set(.backend_path, "/tmp/b1:/tmp/b2");
    cl.set(.cuda_rms_threads, "128:64,max:256");

    const cfg = try qsenv.Config.initForImageFromLookup(.libquicksilver, &cl, CountingLookup.lookup, &diag);
    try std.testing.expectEqual(qsenv.MathOrder.mlx, cfg.get(.math_order));
    try std.testing.expectEqual(@as(u64, 128), cfg.get(.warm_pool_mb));
    try std.testing.expectEqual(true, cfg.get(.trace_cuda));
    try std.testing.expectEqual(true, cfg.get(.strict_cow));
    try std.testing.expectEqual(false, cfg.get(.mlx_enable_tf32));
    try std.testing.expectEqual(true, cfg.get(.mlx_enable_int8_qmm));
    try std.testing.expectEqual(true, cfg.get(.mlx_disable_compile));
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
    try std.testing.expectEqualStrings("cuda", qpk_v8.get(.endpoint).?);

    try std.testing.expectEqualStrings("128:64,max:256", cfg.get(.cuda_rms_threads));

    inline for (qsenv.TABLE, 0..) |row, i| {
        const expected_calls: usize = if (row.images.libquicksilver) 1 else 0;
        try std.testing.expectEqual(expected_calls, cl.counts[i]);
    }
}

test "qsenv.RmsFormula parses the thread rules and refuses malformed formulas" {
    const f = try qsenv.RmsFormula.parse("128:32,max:256");
    try std.testing.expectEqual(@as(usize, 2), f.len);
    try std.testing.expectEqual(qsenv.RmsFormula.Rule{ .limit = 128, .threads = 32 }, f.rules[0]);
    try std.testing.expectEqual(qsenv.RmsFormula.Rule{ .limit = std.math.maxInt(u32), .threads = 256 }, f.rules[1]);
    try std.testing.expectEqual(@as(usize, 0), (try qsenv.RmsFormula.parse(null)).len);
    try std.testing.expectEqual(@as(usize, 0), (try qsenv.RmsFormula.parse("")).len);
    for ([_][]const u8{ "max:33", "max:0", "max:512", "8:32", "max:32,4:64", "4:32,3:64,max:128" }) |bad| {
        try std.testing.expectError(error.InvalidShape, qsenv.RmsFormula.parse(bad));
    }
}

test "qsenv.Config.withOverride returns an immutable copy without global mutable state" {
    const base = qsenv.Config.defaults;
    try std.testing.expectEqual(false, base.get(.trace_cuda));
    try std.testing.expectEqual(qsenv.MathOrder.fast_lossless, base.get(.math_order));
    try std.testing.expectEqual(@as(u64, 64), base.get(.warm_pool_mb));

    const updated = base.withOverride(.trace_cuda, true).withOverride(.math_order, .mlx).withOverride(.warm_pool_mb, 256);
    try std.testing.expectEqual(true, updated.get(.trace_cuda));
    try std.testing.expectEqual(qsenv.MathOrder.mlx, updated.get(.math_order));
    try std.testing.expectEqual(@as(u64, 256), updated.get(.warm_pool_mb));
    try std.testing.expectEqual(false, base.get(.trace_cuda));
    try std.testing.expectEqual(qsenv.MathOrder.fast_lossless, base.get(.math_order));
    try std.testing.expectEqual(@as(u64, 64), base.get(.warm_pool_mb));
}

test "qsenv.Config.initFromEnv resolves current process environment once" {
    var diag: qsenv.ParseDiagnostic = .{};
    const cfg = try qsenv.Config.initFromEnv(&diag);
    const cfg2 = try qsenv.Config.initFromEnv(&diag);
    try std.testing.expectEqual(cfg.get(.trace_cuda), cfg2.get(.trace_cuda));
    try std.testing.expectEqual(cfg.get(.math_order), cfg2.get(.math_order));
    try std.testing.expectEqual(cfg.get(.warm_pool_mb), cfg2.get(.warm_pool_mb));
    try std.testing.expectEqualStrings("", diag.var_name);
}

test "qsenv.formatDocs renders every TABLE entry deterministically with direction and bounds" {
    const md = try qsenv.formatDocs(std.testing.allocator);
    defer std.testing.allocator.free(md);

    for (qsenv.TABLE) |row| {
        try std.testing.expect(std.mem.indexOf(u8, md, row.name) != null);
        try std.testing.expect(std.mem.indexOf(u8, md, row.consumer) != null);
        try std.testing.expect(std.mem.indexOf(u8, md, row.doc) != null);
        try std.testing.expect(std.mem.indexOf(u8, md, row.direction.label()) != null);
    }
    try std.testing.expect(std.mem.indexOf(u8, md, "`32`..=`256`, multiple of `32`") != null);
}

test "qsenv.formatEnvError (item 36): CLI full value and C ABI 96-char cut share one formatter" {
    const alloc = std.testing.allocator;
    const long_val: [120]u8 = @splat('x');
    const short_val: [96]u8 = @splat('x');
    const diag: qsenv.ParseDiagnostic = .{
        .var_name = qsenv.name(.cuda_rms_threads),
        .raw_value = &long_val,
        .expected = qsenv.grammarExpected(.cuda_rms_threads),
    };

    var cli_aw: std.Io.Writer.Allocating = .init(alloc);
    defer cli_aw.deinit();
    try qsenv.formatEnvError(&cli_aw.writer, diag, null);

    var cabi_aw: std.Io.Writer.Allocating = .init(alloc);
    defer cabi_aw.deinit();
    try qsenv.formatEnvError(&cabi_aw.writer, diag, 96);

    var memo: qsenv.Memo(.libquicksilver) = .{};
    const bad: SingleVarLookup = .{ .key = qsenv.name(.cuda_rms_threads), .val = &long_val };
    try std.testing.expectError(error.InvalidEnvValue, memo.loadFromLookup(bad, SingleVarLookup.lookup));
    try std.testing.expectEqualStrings(cabi_aw.written(), memo.lastError());

    const expected_cli = try std.fmt.allocPrint(
        alloc,
        "invalid environment variable {s}=\"{s}\" (expected {s})",
        .{ qsenv.name(.cuda_rms_threads), long_val[0..], qsenv.grammarExpected(.cuda_rms_threads) },
    );
    defer alloc.free(expected_cli);
    const expected_cabi = try std.fmt.allocPrint(
        alloc,
        "invalid environment variable {s}=\"{s}...\" (expected {s})",
        .{ qsenv.name(.cuda_rms_threads), short_val[0..], qsenv.grammarExpected(.cuda_rms_threads) },
    );
    defer alloc.free(expected_cabi);
    try std.testing.expectEqualStrings(expected_cli, cli_aw.written());
    try std.testing.expectEqualStrings(expected_cabi, cabi_aw.written());
}

test "qsenv.formatNames emits every TABLE row name one per line" {
    const names = try qsenv.formatNames(std.testing.allocator);
    defer std.testing.allocator.free(names);
    var count: usize = 0;
    var it = std.mem.splitScalar(u8, names, '\n');
    while (it.next()) |line| {
        if (line.len == 0) continue;
        try std.testing.expectEqualStrings(qsenv.TABLE[count].name, line);
        count += 1;
    }
    try std.testing.expectEqual(qsenv.TABLE.len, count);
}

test "qsenv.Config QUICKSILVER_ENDPOINT is owned across libquicksilver, quickdevice, and qpk (#826)" {
    var diag: qsenv.ParseDiagnostic = .{};

    inline for (.{ qsenv.Image.libquicksilver, qsenv.Image.quickdevice, qsenv.Image.qpk, qsenv.Image.qsrv }) |img| {
        const unset_cfg = try qsenv.Config.initForImageFromLookup(
            img,
            SingleVarLookup{ .key = "QUICKSILVER_ENDPOINT", .val = null },
            SingleVarLookup.lookup,
            &diag,
        );
        try std.testing.expectEqual(@as(?[]const u8, null), unset_cfg.get(.endpoint));

        const empty_cfg = try qsenv.Config.initForImageFromLookup(
            img,
            SingleVarLookup{ .key = "QUICKSILVER_ENDPOINT", .val = "" },
            SingleVarLookup.lookup,
            &diag,
        );
        try std.testing.expectEqual(@as(?[]const u8, null), empty_cfg.get(.endpoint));

        const set_cfg = try qsenv.Config.initForImageFromLookup(
            img,
            SingleVarLookup{ .key = "QUICKSILVER_ENDPOINT", .val = "rdna4" },
            SingleVarLookup.lookup,
            &diag,
        );
        try std.testing.expectEqualStrings("rdna4", set_cfg.get(.endpoint).?);
    }
}

test "qsenv.Config.initForImageFromLookup(.qpk) looks up every readable row and zero export-only rows" {
    const Counter = struct {
        total: usize = 0,
        export_only_hits: usize = 0,
        fn lookup(self: *@This(), key: [:0]const u8) ?[]const u8 {
            self.total += 1;
            for (qsenv.TABLE) |row| {
                if (std.mem.eql(u8, row.name, key) and row.direction == .@"export") {
                    self.export_only_hits += 1;
                }
            }
            return null;
        }
    };
    var expected_readable: usize = 0;
    for (qsenv.TABLE) |row| {
        if (row.images.qpk and row.direction.isReadable()) expected_readable += 1;
    }
    var counter: Counter = .{};
    var diag: qsenv.ParseDiagnostic = .{};
    _ = try qsenv.Config.initForImageFromLookup(.qpk, &counter, Counter.lookup, &diag);
    try std.testing.expectEqual(expected_readable, counter.total);
    try std.testing.expectEqual(@as(usize, 0), counter.export_only_hits);
}

test "qsenv: QSRV_RECIPE owned by qsrv image treats empty as unset and passes non-empty through" {
    var diag: qsenv.ParseDiagnostic = .{};
    const unset_cfg = try qsenv.Config.initForImageFromLookup(
        .qsrv,
        SingleVarLookup{ .key = "QSRV_RECIPE", .val = null },
        SingleVarLookup.lookup,
        &diag,
    );
    try std.testing.expectEqual(@as(?[]const u8, null), unset_cfg.get(.qsrv_recipe));

    const empty_cfg = try qsenv.Config.initForImageFromLookup(
        .qsrv,
        SingleVarLookup{ .key = "QSRV_RECIPE", .val = "" },
        SingleVarLookup.lookup,
        &diag,
    );
    try std.testing.expectEqual(@as(?[]const u8, null), empty_cfg.get(.qsrv_recipe));

    const set_cfg = try qsenv.Config.initForImageFromLookup(
        .qsrv,
        SingleVarLookup{ .key = "QSRV_RECIPE", .val = "metal/apple10" },
        SingleVarLookup.lookup,
        &diag,
    );
    try std.testing.expectEqualStrings("metal/apple10", set_cfg.get(.qsrv_recipe).?);
}

test "qsenv: QSRV_MEMORY_BUDGET_MB owned by qsrv image parses uint MiB and fails closed on invalid" {
    var diag: qsenv.ParseDiagnostic = .{};
    const unset_cfg = try qsenv.Config.initForImageFromLookup(
        .qsrv,
        SingleVarLookup{ .key = "QSRV_MEMORY_BUDGET_MB", .val = null },
        SingleVarLookup.lookup,
        &diag,
    );
    try std.testing.expectEqual(@as(u64, 0), unset_cfg.get(.qsrv_memory_budget_mb));

    const empty_cfg = try qsenv.Config.initForImageFromLookup(
        .qsrv,
        SingleVarLookup{ .key = "QSRV_MEMORY_BUDGET_MB", .val = "" },
        SingleVarLookup.lookup,
        &diag,
    );
    try std.testing.expectEqual(@as(u64, 0), empty_cfg.get(.qsrv_memory_budget_mb));

    const set_cfg = try qsenv.Config.initForImageFromLookup(
        .qsrv,
        SingleVarLookup{ .key = "QSRV_MEMORY_BUDGET_MB", .val = "32768" },
        SingleVarLookup.lookup,
        &diag,
    );
    try std.testing.expectEqual(@as(u64, 32768), set_cfg.get(.qsrv_memory_budget_mb));

    try std.testing.expectError(
        qsenv.Error.InvalidEnvValue,
        qsenv.Config.initForImageFromLookup(
            .qsrv,
            SingleVarLookup{ .key = "QSRV_MEMORY_BUDGET_MB", .val = "32GiB" },
            SingleVarLookup.lookup,
            &diag,
        ),
    );
    try std.testing.expectEqualStrings("QSRV_MEMORY_BUDGET_MB", diag.var_name);
}

test "qsenv (#1821): Config tracks loaded_image so unowned rows cannot be silently read" {
    const EmptyLookup = struct {
        fn lookup(_: @This(), _: [:0]const u8) ?[]const u8 {
            return null;
        }
    };
    const qsrv_cfg = try qsenv.Config.initForImageFromLookup(.qsrv, EmptyLookup{}, EmptyLookup.lookup, null);
    try std.testing.expectEqual(@as(?qsenv.Image, .qsrv), qsrv_cfg.loaded_image);
    try std.testing.expect(!qsrv_cfg.isOwnedByLoadedImage(.path));
    try std.testing.expect(qsrv_cfg.isOwnedByLoadedImage(.endpoint));
    try std.testing.expect(qsrv_cfg.isOwnedByLoadedImage(.qsrv_recipe));

    const qpk_cfg = try qsenv.Config.initForImageFromLookup(.qpk, EmptyLookup{}, EmptyLookup.lookup, null);
    try std.testing.expectEqual(@as(?qsenv.Image, .qpk), qpk_cfg.loaded_image);
    try std.testing.expect(qpk_cfg.isOwnedByLoadedImage(.path));
    try std.testing.expectEqualStrings("/usr/bin:/bin", qpk_cfg.get(.path));
}
