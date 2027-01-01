// SPDX-License-Identifier: Apache-2.0
//! Row family `mem` (MEM-2, MEM-P1, MEM-P1a, MEM-P1b, MEM-P2, MEM-P2a, MEM-P2b, MEM-P3, MEM-P3a, MEM-P3b) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "MEM-2",
        .added_by = "memory-budget-owner-1056",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quickdevice/src/probe.zig" },
            .{ .path = "packages/quickdevice/src/profile.zig" },
            .{ .path = "packages/quickdevice/src/yaml.zig" },
            .{ .path = "packages/quickpack/src/recipe.zig" },
            .{ .path = "packages/quicksilver-core/backend/backend.zig" },
            .{ .path = "packages/quicksilver-core/backend/registry.zig" },
            .{ .path = "packages/quicksilver-core/backend/plugin_export.zig" },
            .{ .path = "packages/quicksilver-core/device.zig", .decl = "Device.initWithVTable" },
            .{ .path = "packages/quicksilver-core/device_facts.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickweights/test/memory_budget_owner_tests.zig", .decl = "makeUnifiedProfile" },
                .name = "recommended_working_set_bytes",
                .count = 1,
                .reason = "headless test profile fixture helper",
                .remover = "none: test harness fixture",
            },
            .{
                .site = .{ .path = "packages/quickweights/test/pagesize_slice_b_tests.zig", .decl = "makeProfile" },
                .name = "recommended_working_set_bytes",
                .count = 1,
                .reason = "headless test profile fixture helper",
                .remover = "none: test harness fixture",
            },
            .{
                .site = .{ .path = "packages/qs_test_support/src/fake_backend.zig", .decl = "sharedFakeFacts" },
                .name = "recommended_working_set_bytes",
                .count = 1,
                .reason = "headless test profile fixture helper",
                .remover = "none: test harness fixture",
            },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "recommended_working_set_bytes" },
                },
            },
        },
    },
    .{
        // Retired Phase 1 GPU memory names (#1121 P1): `BufferHold`/`WrapEntry` unified into
        // `GpuHold`, `BufferCharge` unified into `Lease`, un-gated `markResident` deleted.
        .id = "MEM-P1",
        .added_by = "gpu-memory-class-1121-p1",
        .scope = &.{""},
        .owners = &.{},
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "BufferHold" },
                    .{ .exact = "WrapEntry" },
                    .{ .exact = "BufferCharge" },
                    .{ .exact = "markResident" },
                },
            },
        },
    },
    .{
        // Retired Phase 1 `Reservation` token (#1121 P1), scoped to the GPU memory/buffer/weights/
        // mlx modules (excluding `packages/quickcache/` so unrelated KV lease terminology stays unblocked).
        .id = "MEM-P1a",
        .added_by = "gpu-memory-class-1121-p1",
        .scope = &.{
            "packages/quicksilver-core/device_facts.zig",
            "packages/quicksilver-core/buffer.zig",
            "packages/quickweights/src/weights.zig",
            "packages/quicksilver-core/root.zig",
            "packages/quicksilver-core/ext/",
            "packages/quickgroup-llm/",
            "packages/quickgroup-llm-host/",
            "packages/quicksilver-core/pool.zig",
            "packages/quicksilver-core/arena.zig",
            "packages/quickmlx/",
        },
        .owners = &.{},
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "Reservation" },
                },
            },
        },
    },
    .{
        // Retired Phase 1 teardown verb on weight loaders (#1121 D4): forbids re-declaring
        // `fn close` (`SafetensorsFile.close`, `ShardedSafetensors.close`) in `packages/quickweights/src/weights.zig`.
        // Only that file: `close` is a normal name elsewhere.
        .id = "MEM-P1b",
        .added_by = "gpu-memory-class-1121-p1",
        .scope = &.{"packages/quickweights/src/weights.zig"},
        .owners = &.{},
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "close" },
                },
                .fn_decls_only = true,
            },
        },
    },
    .{
        // Retired Phase 2 GPU memory names (#1121 P2): `Buffer.allocCovered` replaced by
        // `Context.allocBufferWithPolicy`, `AlignedWeightArena` auto-commits & drops
        // `takeResidencyDirty`/`evictFromResidency`, `makeResident`/`makeAllShardsResident`
        // renamed to `wire`/`wireAll`, `wrapExternalResident` replaced by `wrapAndWire`.
        .id = "MEM-P2",
        .added_by = "gpu-memory-class-1121-p2",
        .scope = &.{""},
        .owners = &.{},
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "allocCovered" },
                    .{ .exact = "takeResidencyDirty" },
                    .{ .exact = "evictFromResidency" },
                    .{ .exact = "makeResident" },
                    .{ .exact = "makeAllShardsResident" },
                    .{ .exact = "wrapExternalResident" },
                },
            },
        },
    },
    .{
        // Phase 2 `fallbackContext` ban (#1121 P2): only the `builtin.is_test`-gated definition
        // in `packages/quicksilver-core/lifecycle/hold.zig` may name `fallbackContext` outside test blocks.
        .id = "MEM-P2a",
        .added_by = "gpu-memory-class-1121-p2",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quicksilver-core/lifecycle/hold.zig", .decl = "fallbackContext" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "fallbackContext" },
                },
            },
        },
    },
    .{
        // Phase 2 bare fallback-binding constructor ban (#1121 P2): forbids re-declaring
        // `Buffer.alloc`, `Buffer.allocDomain`, `WrapCache.init`, `WrapCache.initWithVTable`,
        // `Arena.init`, `AlignedWeightArena.init`, and `DoubleBufferedScheduler.init`.
        // Only the files of these types: `init` and `alloc` are normal names elsewhere.
        .id = "MEM-P2b",
        .added_by = "gpu-memory-class-1121-p2",
        .scope = &.{
            "packages/quicksilver-core/buffer.zig",
            "packages/quicksilver-core/arena.zig",
            "packages/quickweights/src/weights.zig",
            "packages/quicksilver-core/ext/scheduler.zig",
        },
        .owners = &.{},
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "alloc" },
                    .{ .exact = "allocDomain" },
                    .{ .exact = "init" },
                    .{ .exact = "initWithVTable" },
                },
                .fn_decls_only = true,
            },
        },
    },
    .{
        // Retired Phase 3 GPU memory names (#1121 P3): compat shims `tryMakeResident`,
        // `evictResidency`, `clearResident`, `admitSlot`, `keep_tracked_on_deny`, and
        // `closeAndRelease` / `closeAndReleaseReportingWideFreed` retired onto canonical
        // `wire()`, `evict()`, `evictAtOwnerTeardown()`, `wireSlot()`, and `deinit()`.
        .id = "MEM-P3",
        .added_by = "gpu-memory-class-1121-p3",
        .scope = &.{""},
        .owners = &.{},
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "tryMakeResident" },
                    .{ .exact = "evictResidency" },
                    .{ .exact = "clearResident" },
                    .{ .exact = "admitSlot" },
                    .{ .exact = "keep_tracked_on_deny" },
                    .{ .exact = "closeAndRelease" },
                    .{ .exact = "closeAndReleaseReportingWideFreed" },
                },
            },
        },
    },
    .{
        // Phase 3 `Hold.initFallback` ban (#1121 P3): only the `builtin.is_test`-gated
        // definition in `packages/quicksilver-core/lifecycle/hold.zig` may name `initFallback` outside test blocks.
        .id = "MEM-P3a",
        .added_by = "gpu-memory-class-1121-p3",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quicksilver-core/lifecycle/hold.zig", .decl = "Hold.initFallback" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "initFallback" },
                },
            },
        },
    },
    .{
        // Phase 3 structural accounting & slot state ban (#1121 P3): forbids reintroducing
        // raw `charged` bool flags or the `ResidencySlot.resident` compat mirror in GPU
        // memory/lifecycle owners (use `ResidencyAccounting` and `ResidencySlot.isWired()`).
        .id = "MEM-P3b",
        .added_by = "gpu-memory-class-1121-p3",
        .scope = &.{
            "packages/quicksilver-core/device_facts.zig",
            "packages/quicksilver-core/lifecycle/hold.zig",
            "packages/quicksilver-core/buffer.zig",
            "packages/quicksilver-core/pool.zig",
            "packages/quickweights/src/weights.zig",
            "packages/quickmlx/src/mlx.zig",
        },
        .owners = &.{},
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "charged" },
                    .{ .exact = "resident" },
                },
            },
        },
    },
};

test "MEM-P1 / MEM-P1a / MEM-P1b / MEM-P2 / MEM-P2a / MEM-P2b: bans retired P1/P2 memory names (#1121)" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectSingleFinding = th.expectSingleFinding;
    const expectCleanParse = th.expectCleanParse;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    const mem_p1 = findLiveRow("MEM-P1") orelse return error.MissingMemP1Row;
    const mem_p1a = findLiveRow("MEM-P1a") orelse return error.MissingMemP1aRow;
    const mem_p1b = findLiveRow("MEM-P1b") orelse return error.MissingMemP1bRow;
    // 1. MEM-P1 refuses BufferHold, WrapEntry, BufferCharge, and markResident everywhere, the core included.
    const p1_rows = [_]zc.Row{mem_p1};
    const p1_reds = [_][]const u8{
        "pub const BufferHold = struct {};\n",
        "pub const WrapEntry = struct {};\n",
        "pub const BufferCharge = struct {};\n",
        "pub fn markResident() void {}\n",
    };
    for (p1_reds) |src| {
        try expectCleanParse(a, src);
        var rep = try zc.checkSource(a, "packages/quicksilver-core/buffer.zig", src, &p1_rows, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("MEM-P1", rep.findings.items[0].row_id);
    }

    // 2. MEM-P1a refuses Reservation in memory/buffer/weights/root/ext/pool/arena/mlx, while
    //    leaving packages/quickcache/ free for unrelated KV reservation types.
    const p1a_rows = [_]zc.Row{mem_p1a};
    {
        const bad_res = "pub const Reservation = struct { bytes: u64 };\n";
        try expectCleanParse(a, bad_res);
        var rep = try zc.checkSource(a, "packages/quicksilver-core/device_facts.zig", bad_res, &p1a_rows, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("MEM-P1a", rep.findings.items[0].row_id);

        var st = try zc.rules.RunState.init(a, &p1a_rows, NO_ALLOW);
        defer st.deinit(a);
        var rep_kv: zc.Report = .{};
        defer rep_kv.deinit(a);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/device_facts.zig", "pub const Lease = struct {};\n", &p1a_rows, NO_ALLOW, &st, &rep_kv);
        try zc.rules.checkBytes(a, "packages/quickcache/src/ledger.zig", bad_res, &p1a_rows, NO_ALLOW, &st, &rep_kv);
        try st.finalize(a, &p1a_rows, NO_ALLOW, &rep_kv);
        try std.testing.expectEqual(@as(usize, 0), rep_kv.findings.items.len);
    }

    // 3. MEM-P1b forbids declaring `fn close` in packages/quickweights/src/weights.zig while allowing `file.close()` calls.
    const p1b_rows = [_]zc.Row{mem_p1b};
    {
        const bad_close = "pub const SafetensorsFile = struct { pub fn close(_: *@This()) void {} };\n";
        try expectCleanParse(a, bad_close);
        var rep = try zc.checkSource(a, "packages/quickweights/src/weights.zig", bad_close, &p1b_rows, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("MEM-P1b", rep.findings.items[0].row_id);

        const ok_call = "pub fn helper(file: anytype) void { file.close(); }\n";
        try expectCleanParse(a, ok_call);
        var rep_ok = try zc.checkSource(a, "packages/quickweights/src/weights.zig", ok_call, &p1b_rows, NO_ALLOW);
        defer rep_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep_ok.findings.items.len);
    }

    // 5. MEM-P2 forbids retired Phase 2 GPU memory names outside tests.
    const mem_p2 = findLiveRow("MEM-P2") orelse return error.MissingRow;
    const p2_rows = [_]zc.Row{mem_p2};
    for ([_][]const u8{
        "pub fn f(b: anytype) void { _ = b.allocCovered; }\n",
        "pub fn f(a: anytype) bool { return a.takeResidencyDirty(); }\n",
        "pub fn f(a: anytype) bool { return a.evictFromResidency(); }\n",
        "pub fn f(s: anytype) void { _ = s.makeResident(); }\n",
        "pub fn f(s: anytype) void { _ = s.makeAllShardsResident(); }\n",
        "pub fn f(w: anytype) void { _ = w.wrapExternalResident; }\n",
    }) |bad_src| {
        try expectCleanParse(a, bad_src);
        var rep = try zc.checkSource(a, "src/foo.zig", bad_src, &p2_rows, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("MEM-P2", rep.findings.items[0].row_id);
    }

    // 6. MEM-P2a forbids `fallbackContext` outside its test-gated owner in packages/quicksilver-core/lifecycle/hold.zig.
    const mem_p2a = findLiveRow("MEM-P2a") orelse return error.MissingRow;
    const p2a_rows = [_]zc.Row{mem_p2a};
    {
        var st = try zc.rules.RunState.init(a, &p2a_rows, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/lifecycle/hold.zig", "pub fn fallbackContext() usize { return 0; }\n", &p2a_rows, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quicksilver-core/arena.zig", "pub fn f(h: anytype) usize { return h.fallbackContext(); }\n", &p2a_rows, NO_ALLOW, &st, &rep);
        try st.finalize(a, &p2a_rows, NO_ALLOW, &rep);
        try expectSingleFinding(&rep, "MEM-P2a", 1, 39, "f");
    }

    // 7. MEM-P2b forbids re-declaring bare fallback constructors in buffer/arena/weights/scheduler.zig.
    const mem_p2b = findLiveRow("MEM-P2b") orelse return error.MissingRow;
    const p2b_rows = [_]zc.Row{mem_p2b};
    for ([_]struct { path: []const u8, src: []const u8 }{
        .{ .path = "packages/quicksilver-core/buffer.zig", .src = "pub const Buffer = struct { pub fn alloc() void {} };\n" },
        .{ .path = "packages/quicksilver-core/buffer.zig", .src = "pub const Buffer = struct { pub fn allocDomain() void {} };\n" },
        .{ .path = "packages/quicksilver-core/buffer.zig", .src = "pub const WrapCache = struct { pub fn initWithVTable() void {} };\n" },
        .{ .path = "packages/quicksilver-core/arena.zig", .src = "pub const Arena = struct { pub fn init() void {} };\n" },
        .{ .path = "packages/quickweights/src/weights.zig", .src = "pub const AlignedWeightArena = struct { pub fn init() void {} };\n" },
        .{ .path = "packages/quicksilver-core/ext/scheduler.zig", .src = "pub const DoubleBufferedScheduler = struct { pub fn init() void {} };\n" },
    }) |tc| {
        try expectCleanParse(a, tc.src);
        var rep = try zc.checkSource(a, tc.path, tc.src, &p2b_rows, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("MEM-P2b", rep.findings.items[0].row_id);
    }
}

test "MEM-P3/P3a/P3b (#1121 P3): retired compat shims, initFallback, charged, and ResidencySlot.resident rejected" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;

    // 1. MEM-P3: retired Phase 3 compat names forbidden outside tests in every package.
    {
        const row = findLiveRow("MEM-P3") orelse return error.MissingMemP3Row;
        try std.testing.expect(!row.include_tests);
        const single = [_]zc.Row{row};
        const bad_cases = [_][]const u8{
            "pub fn f(b: anytype) void { _ = b.tryMakeResident(); }\n",
            "pub fn f(b: anytype) void { _ = b.evictResidency(); }\n",
            "pub fn f(b: anytype) void { b.clearResident(); }\n",
            "pub fn f(hc: anytype) void { _ = hc.admitSlot(); }\n",
            "pub fn f(keep_tracked_on_deny: bool) void { _ = keep_tracked_on_deny; }\n",
            "pub fn f(p: anytype) void { p.closeAndRelease(); }\n",
            "pub fn f(p: anytype) void { _ = p.closeAndReleaseReportingWideFreed(); }\n",
        };
        for (bad_cases) |src| {
            try expectCleanParse(a, src);
            var rep = try zc.checkSource(a, "packages/quickmlx/src/mlx.zig", src, &single, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "MEM-P3"));
        }
        const ok_src =
            \\pub fn f(b: anytype, p: anytype, hc: anytype) void {
            \\    _ = b.wire();
            \\    _ = b.evict();
            \\    b.evictAtOwnerTeardown();
            \\    _ = hc.wireSlot();
            \\    p.deinit();
            \\}
            \\
        ;
        try expectCleanParse(a, ok_src);
        var rep_ok = try zc.checkSource(a, "packages/quickmlx/src/mlx.zig", ok_src, &single, NO_ALLOW);
        defer rep_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep_ok.findings.items.len);
    }

    // 2. MEM-P3a: Hold.initFallback forbidden outside Hold.initFallback definition in packages/quicksilver-core/lifecycle/hold.zig (and tests).
    {
        const row = findLiveRow("MEM-P3a") orelse return error.MissingMemP3aRow;
        try std.testing.expect(!row.include_tests);
        const single = [_]zc.Row{row};

        const bad = "pub fn f(h: anytype) void { _ = h.initFallback(); }\n";
        try expectCleanParse(a, bad);
        var rep_bad = try zc.checkSource(a, "packages/quickmlx/src/mlx.zig", bad, &single, NO_ALLOW);
        defer rep_bad.deinit(a);
        try std.testing.expect(hasFindingId(&rep_bad, "MEM-P3a"));

        const ok_owner =
            \\pub const Hold = struct {
            \\    pub fn initFallback() void {}
            \\};
            \\
        ;
        try expectCleanParse(a, ok_owner);
        var rep_ok = try zc.checkSource(a, "packages/quicksilver-core/lifecycle/hold.zig", ok_owner, &single, NO_ALLOW);
        defer rep_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep_ok.findings.items.len);
    }

    // 3. MEM-P3b: `charged` and `resident` forbidden in GPU memory/lifecycle owners.
    {
        const row = findLiveRow("MEM-P3b") orelse return error.MissingMemP3bRow;
        try std.testing.expect(!row.include_tests);
        const single = [_]zc.Row{row};

        const bad_charged = "pub fn tryReserveWired(charged: bool) bool { return charged; }\n";
        try expectCleanParse(a, bad_charged);
        var rep_c = try zc.checkSource(a, "packages/quicksilver-core/device_facts.zig", bad_charged, &single, NO_ALLOW);
        defer rep_c.deinit(a);
        try std.testing.expect(hasFindingId(&rep_c, "MEM-P3b"));

        const bad_res = "pub fn f(slot: anytype) bool { return slot.resident; }\n";
        try expectCleanParse(a, bad_res);
        var rep_r = try zc.checkSource(a, "packages/quickmlx/src/mlx.zig", bad_res, &single, NO_ALLOW);
        defer rep_r.deinit(a);
        try std.testing.expect(hasFindingId(&rep_r, "MEM-P3b"));

        const ok = "pub fn f(slot: anytype, reserved_backed: bool) bool { _ = reserved_backed; return slot.isWired(); }\n";
        try expectCleanParse(a, ok);
        var rep_ok = try zc.checkSource(a, "packages/quicksilver-core/lifecycle/hold.zig", ok, &single, NO_ALLOW);
        defer rep_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep_ok.findings.items.len);
    }
}
