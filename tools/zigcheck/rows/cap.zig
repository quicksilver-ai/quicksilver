// SPDX-License-Identifier: Apache-2.0
//! Row family `cap` (CAP-1, CAP-3, CAP-2) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "CAP-1",
        .added_by = "nax-eligibility-pr1",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quickdevice/src/capability.zig" },
            .{ .path = "packages/quickdevice/src/probe.zig" },
            .{ .path = "packages/quicksilver-core/backend/backend.zig" },
            .{ .path = "packages/quicksilver-core/backend/metal.zig" },
            .{ .path = "packages/quicksilver-core/backend/registry.zig" },
            .{ .path = "packages/quickgroup-ops-host/src/mlx_nax_qmm.zig" },
            .{ .path = "packages/quickgroup-ops-host/src/mlx_nax_gemm.zig" },
            .{ .path = "packages/quickgroup-ops-host/src/mlx_sdpa_stock.zig" },
            .{ .path = "packages/quickmlx/src/mlx.zig" },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "naxEligible" },
                    .{ .exact = "metalLanguageVersion" },
                    .{ .exact = "appleFamily" },
                    .{ .exact = "simdgroupMatrix" },
                    .{ .exact = "skuTier" },
                    .{ .exact = "resourceLimit" },
                    .{ .exact = "archGen" },
                    .{ .exact = "archSuffix" },
                },
            },
        },
    },
    .{
        .id = "CAP-3",
        .added_by = "nax-eligibility-pr3",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quickdevice/src/capability.zig" },
            .{ .path = "packages/quickdevice/src/probe.zig", .decl = "CATALOG" },
            .{ .path = "tools/zigcheck/rows/cap.zig", .decl = "rows" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .strings_only_in_owners = &.{
                "Ultra",
                "Max",
                "Pro",
                "NVIDIA GeForce RTX 3090",
            },
        },
    },
    .{
        .id = "CAP-4",
        .added_by = "device-detection-304",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quickdevice/src/probe.zig" },
            .{ .path = "packages/fsopen/src/plugin_boundary.zig", .decl = "hostMacosVersion" },
            .{ .path = "tools/zigcheck/rows/cap.zig", .decl = "rows" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "sysctlbyname" },
                },
            },
        },
    },
    .{
        .id = "CAP-4b",
        .added_by = "device-detection-304",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quickdevice/src/probe.zig" },
            .{ .path = "packages/fsopen/src/plugin_boundary.zig", .decl = "hostMacosVersion" },
            .{ .path = "tools/zigcheck/rows/cap.zig", .decl = "rows" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .strings_only_in_owners = &.{
                "hw.memsize",
                "hw.ncpu",
                "iogpu.rsrc_limit",
                "kern.osproductversion",
            },
        },
    },
    .{
        .id = "CAP-5a",
        .added_by = "device-detection-304",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quickdevice/src/probe.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quicksilver-core/backend/cuda.zig", .decl = "attribute" },
                .name = "cuDeviceGetAttribute",
                .count = 1,
                .reason = "deferred CUDA backend device query",
                .remover = "issue #295 (CUDA/RDNA track)",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/backend/cuda.zig", .decl = "init" },
                .name = "cuDriverGetVersion",
                .count = 1,
                .reason = "deferred CUDA backend device query",
                .remover = "issue #295 (CUDA/RDNA track)",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/backend/cuda.zig", .decl = "init" },
                .name = "cuDeviceTotalMem_v2",
                .count = 1,
                .reason = "deferred CUDA backend device query",
                .remover = "issue #295 (CUDA/RDNA track)",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/backend/cuda.zig", .decl = "init" },
                .name = "cuDeviceGetName",
                .count = 1,
                .reason = "deferred CUDA backend device query",
                .remover = "issue #295 (CUDA/RDNA track)",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/backend/cuda_api.zig", .decl = "Driver" },
                .name = "cuDriverGetVersion",
                .count = 1,
                .reason = "deferred CUDA backend FFI struct field",
                .remover = "issue #295 (CUDA/RDNA track)",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/backend/cuda_api.zig", .decl = "Driver" },
                .name = "cuDeviceGetName",
                .count = 1,
                .reason = "deferred CUDA backend FFI struct field",
                .remover = "issue #295 (CUDA/RDNA track)",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/backend/cuda_api.zig", .decl = "Driver" },
                .name = "cuDeviceGetAttribute",
                .count = 1,
                .reason = "deferred CUDA backend FFI struct field",
                .remover = "issue #295 (CUDA/RDNA track)",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/backend/cuda_api.zig", .decl = "Driver" },
                .name = "cuDeviceTotalMem_v2",
                .count = 1,
                .reason = "deferred CUDA backend FFI struct field",
                .remover = "issue #295 (CUDA/RDNA track)",
            },
            .{
                .site = .{ .path = "packages/quicksilver-core/backend/rdna4_hsa.zig", .decl = "isSupportedRdna4Isa" },
                .name = "isSupportedRdna4Isa",
                .count = 1,
                .reason = "deferred RDNA4 backend ISA gate",
                .remover = "issue #295 (CUDA/RDNA track)",
            },
            .{
                .site = .{ .path = "packages/backends/quickrdna4/src/plugin.zig", .decl = "isSupportedRdna4Isa" },
                .name = "isSupportedRdna4Isa",
                .count = 2,
                .reason = "deferred RDNA4 plugin re-export",
                .remover = "issue #295 (CUDA/RDNA track)",
            },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "cuDeviceGetAttribute" },
                    .{ .exact = "cuDeviceTotalMem" },
                    .{ .exact = "cuDeviceTotalMem_v2" },
                    .{ .exact = "cuDeviceGetName" },
                    .{ .exact = "cuDriverGetVersion" },
                    .{ .exact = "isSupportedRdna4Isa" },
                },
            },
        },
    },
    .{
        .id = "CAP-5b",
        .added_by = "device-detection-304",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quickdevice/src/probe.zig" },
            .{ .path = "tools/zigcheck/rows/cap.zig", .decl = "rows" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .strings_match_only_in_owners = .{
                .prefixes = &.{
                    "/sys/class/kfd",
                    "/sys/class/drm",
                    "/proc/driver/nvidia",
                },
            },
        },
    },
    .{
        .id = "CAP-2",
        .added_by = "nax-eligibility-pr1",
        .scope = &.{""},
        .except = &.{
            .{ .path = "build.zig", .names = &.{"qd_observe"}, .reason = root.Except.build_program },
        },
        .owners = &.{
            .{ .path = "packages/quickdevice/src/observe.zig" },
            .{ .path = "packages/quickdevice/src/capability.zig" },
            .{ .path = "packages/quickdevice/src/probe.zig" },
            .{ .path = "packages/quickdevice/src/root.zig" },
            .{ .path = "packages/quicksilver-core/backend/metal.zig" },
            .{ .path = "packages/quicksilver-core/backend/registry.zig" },
            .{ .path = "packages/quicksilver-core/root.zig" },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "qd_observe" },
                    .{ .exact = "qd_observe_device" },
                    .{ .exact = "observeDefault" },
                    .{ .exact = "observeDevice" },
                },
            },
        },
    },
};

test "live rows CAP-1 and CAP-2: confine capability rules and qd_observe to declared owners (runner.zig excluded)" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    const cap1 = findLiveRow("CAP-1") orelse return error.MissingCap1Row;
    const cap2 = findLiveRow("CAP-2") orelse return error.MissingCap2Row;

    // CAP-1: packages/quickpack/src/runner.zig is NOT an owner (avoids clash with QD-PROBE-1).
    {
        const single = [_]zc.Row{cap1};
        var r_bad = try zc.checkSource(
            a,
            "packages/quickpack/src/runner.zig",
            "pub fn bad(c: anytype, o: anytype) bool { return c.naxEligible(o); }\n",
            &single,
            NO_ALLOW,
        );
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "CAP-1"));

        var r_ok = try zc.checkSource(
            a,
            "packages/quickdevice/src/probe.zig",
            "pub fn ok(c: anytype, o: anytype) bool { return c.naxEligible(o); }\n",
            &single,
            NO_ALLOW,
        );
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "CAP-1"));
    }

    // CAP-2: random core files cannot call qd_observe / observeDevice directly.
    {
        const single = [_]zc.Row{cap2};
        var r_bad = try zc.checkSource(
            a,
            "packages/quicksilver-core/device.zig",
            "pub fn bad(o: anytype, d: *anyopaque) void { _ = o.observeDevice(d); }\n",
            &single,
            NO_ALLOW,
        );
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "CAP-2"));

        var r_ok = try zc.checkSource(
            a,
            "packages/quicksilver-core/backend/metal.zig",
            "pub fn ok(o: anytype, d: *anyopaque) void { _ = o.observeDevice(d); }\n",
            &single,
            NO_ALLOW,
        );
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "CAP-2"));
    }
}

test "CAP-3 (#858 PR 3): Apple Silicon SKU substring literal 'Ultra' is confined to capability.zig" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    var cap3 = findLiveRow("CAP-3") orelse return error.MissingCap3Row;
    cap3.owners = &.{.{ .path = "packages/quickdevice/src/capability.zig" }};
    const single = [_]zc.Row{cap3};

    const bad = "const std = @import(\"std\");\npub fn tier(nm: []const u8) bool { return std.mem.indexOf(u8, nm, \"Ultra\") != null; }\n";
    try expectCleanParse(a, bad);
    var r_bad = try zc.checkSource(a, "packages/quickgroup-ops-host/src/mlx_nax_gemm.zig", bad, &single, NO_ALLOW);
    defer r_bad.deinit(a);
    try std.testing.expect(hasFindingId(&r_bad, "CAP-3"));

    var r_ok = try zc.checkSource(a, "packages/quickdevice/src/capability.zig", bad, &single, NO_ALLOW);
    defer r_ok.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
}

test "CAP-3/4/5 (#304): device capability queries, sysctls, SKU heuristics, and sysfs/CUDA probes fail outside quickdevice" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;

    var cap3 = findLiveRow("CAP-3") orelse return error.MissingCap3Row;
    var cap4 = findLiveRow("CAP-4") orelse return error.MissingCap4Row;
    var cap4b = findLiveRow("CAP-4b") orelse return error.MissingCap4bRow;
    var cap5a = findLiveRow("CAP-5a") orelse return error.MissingCap5aRow;
    var cap5b = findLiveRow("CAP-5b") orelse return error.MissingCap5bRow;
    cap3.owners = &.{.{ .path = "packages/quickdevice/src/capability.zig" }};
    cap4.owners = &.{.{ .path = "packages/quickdevice/src/probe.zig" }};
    cap4.allow = &.{};
    cap4b.owners = &.{.{ .path = "packages/quickdevice/src/probe.zig" }};
    cap4b.allow = &.{};
    cap5a.owners = &.{.{ .path = "packages/quickdevice/src/probe.zig" }};
    cap5a.allow = &.{};
    cap5b.owners = &.{.{ .path = "packages/quickdevice/src/probe.zig" }};
    cap5b.allow = &.{};

    // CAP-3 rejects Max, Pro, and hardcoded RTX 3090 chip checks outside quickdevice.
    for ([_][]const u8{
        "const std = @import(\"std\");\npub fn f(s: []const u8) bool { return std.mem.indexOf(u8, s, \"Max\") != null; }\n",
        "const std = @import(\"std\");\npub fn f(s: []const u8) bool { return std.mem.indexOf(u8, s, \"Pro\") != null; }\n",
        "const std = @import(\"std\");\npub fn f(s: []const u8) bool { return std.mem.eql(u8, s, \"NVIDIA GeForce RTX 3090\"); }\n",
    }) |bad| {
        try expectCleanParse(a, bad);
        const single = [_]zc.Row{cap3};
        var r = try zc.checkSource(a, "packages/quickgroup-ops-host/src/ops.zig", bad, &single, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "CAP-3"));
    }

    // CAP-4 / CAP-4b reject sysctlbyname and hw.memsize / hw.ncpu / iogpu.rsrc_limit / kern.osproductversion.
    {
        const bad = "const std = @import(\"std\");\npub fn f() c_int { var v: u64 = 0; var l: usize = 8; return std.c.sysctlbyname(\"hw.memsize\", &v, &l, null, 0); }\n";
        try expectCleanParse(a, bad);
        const rows_4 = [_]zc.Row{ cap4, cap4b };
        var r_bad = try zc.checkSource(a, "packages/quicksilver-core/device.zig", bad, &rows_4, NO_ALLOW);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "CAP-4"));
        try std.testing.expect(hasFindingId(&r_bad, "CAP-4b"));

        var r_ok = try zc.checkSource(a, "packages/quickdevice/src/probe.zig", bad, &rows_4, NO_ALLOW);
        defer r_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
    }
    for ([_][]const u8{ "hw.ncpu", "iogpu.rsrc_limit", "kern.osproductversion" }) |key| {
        const bad = try std.fmt.allocPrint(a, "pub const k = \"{s}\";\n", .{key});
        defer a.free(bad);
        const single = [_]zc.Row{cap4b};
        var r = try zc.checkSource(a, "packages/quicksilver-core/device.zig", bad, &single, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "CAP-4b"));
    }

    // CAP-5a / CAP-5b reject CUDA/RDNA driver probes and /sys/class/{kfd,drm} / /proc/driver/nvidia.
    {
        const bad_cu = "pub fn f(cu: anytype) c_int { var v: c_int = 0; return cu.cuDeviceGetAttribute(&v, 1, 0); }\n";
        const single = [_]zc.Row{cap5a};
        var r = try zc.checkSource(a, "packages/quickgroup-ops-host/src/ops.zig", bad_cu, &single, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "CAP-5a"));
    }
    for ([_][]const u8{ "/sys/class/kfd/kfd/topology", "/sys/class/drm/card0", "/proc/driver/nvidia/version" }) |p| {
        const bad = try std.fmt.allocPrint(a, "pub const p = \"{s}\";\n", .{p});
        defer a.free(bad);
        const single = [_]zc.Row{cap5b};
        var r = try zc.checkSource(a, "packages/quickgroup-ops-host/src/ops.zig", bad, &single, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "CAP-5b"));
    }
}
