// SPDX-License-Identifier: Apache-2.0
//! Row family `to` (TO-1: single owner for GPU kernel test operands and RNGs, #856) and its tests.

const std = @import("std");
const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        .id = "TO-1",
        .added_by = "#856",
        .scope = &.{
            "gpu_tests.zig",
            "src/gpu_tests/",
            "packages/quickmlx/test/gpu/",
            "packages/groups/common/test/gpu/",
            "packages/groups/formats/test/gpu/",
            "packages/groups/fusion/test/gpu/",
            "packages/groups/llm/test/gpu/",
            "packages/groups/nax/test/gpu/",
            "packages/groups/nax_bf16/test/gpu/",
            "packages/groups/nax_int8/test/gpu/",
            "packages/groups/ops/test/gpu/",
            "packages/qs_test_support/src/gpu_common.zig",
            "src/metal_plugin_e2e_test.zig",
        },
        .owners = &.{
            .{ .path = "packages/qs_test_support/src/test_operands.zig" },
            // Permitted owner for raw buffer/pool/residency/mmap/refcount lifecycle tests.
            .{ .path = "src/gpu_tests/residency.zig" },
            .{ .path = "packages/quickmlx/test/gpu/residency.zig" },
        },
        .allow = &.{
            // The bounds check came from `src/kv/kernels.zig`, which this row does not cover (#1644).
            .{
                .site = .{ .path = "packages/groups/llm/test/gpu/kv_bounds.zig", .decl = "verifyBoundsGuardsOnGpuForTest" },
                .name = "allocBuffer",
                .count = 17,
                .reason = "moved unchanged with the KV kernels' host code (#1644)",
                .remover = "a rewrite of the check on test_operands",
            },
            .{
                .site = .{ .path = "packages/groups/llm/test/gpu/kv_bounds.zig", .decl = "verifyBoundsGuardsOnGpuForTest" },
                .name = "DefaultPrng",
                .count = 1,
                .reason = "moved unchanged with the KV kernels' host code (#1644)",
                .remover = "a rewrite of the check on test_operands",
            },
            // Low-level runtime/command-buffer/ring/WrapCache/CbC lifecycle tests in runtime.zig
            // that require raw buffers, arenas, or TinyConstRing/MedConstRing slot allocations.
            .{
                .site = .{ .path = "packages/quickmlx/test/gpu/runtime.zig", .decl = "test:gpu: CustomKernel (MLX-compatible body + template + shape_infos) & ReplayGraph + SharedEvent" },
                .name = "createArena",
                .count = 1,
                .reason = "ReplayGraph + SharedEvent arena/patch-slot lifecycle test",
                .remover = "none: low-level ReplayGraph/SharedEvent runtime test",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/gpu/runtime.zig", .decl = "test:gpu: CustomKernel (MLX-compatible body + template + shape_infos) & ReplayGraph + SharedEvent" },
                .name = "allocTensor",
                .count = 4,
                .reason = "ReplayGraph + SharedEvent arena/patch-slot lifecycle test",
                .remover = "none: low-level ReplayGraph/SharedEvent runtime test",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/gpu/runtime.zig", .decl = "test:gpu: Lane D1 (16-entry epoch ring, NativeDirectSession, NativeGraph, mlx_slice_update_inplace, TinyConstRing, takeAxisVec16Bf16)" },
                .name = "mlx_array_new_data",
                .count = 2,
                .reason = "directly exercises TinyConstRing slot persistence across >512 ephemeral allocations",
                .remover = "none: TinyConstRing lifecycle test",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/gpu/runtime.zig", .decl = "test:gpu: Wave 3B NativeGraph multi-round output lifetime & self-feedback 0-ULP vs PG=0" },
                .name = "mlx_array_new_float",
                .count = 2,
                .reason = "directly exercises TinyConstRing scalar retention and 64-slot churn across NativeGraph capture",
                .remover = "none: TinyConstRing capture-retention lifecycle test",
            },
            .{
                .site = .{ .path = "src/gpu_tests/runtime.zig", .decl = "test:gpu: T-P0-TGMEM (#481) sticky setThreadgroupMemoryLength resets across dispatches and encoders" },
                .name = "allocBuffer",
                .count = 1,
                .reason = "low-level threadgroup-memory encoder state probe",
                .remover = "none: Metal encoder state probe",
            },
            .{
                .site = .{ .path = "src/gpu_tests/runtime.zig", .decl = "test:gpu: T-P0-TGMEM (#481) sticky setThreadgroupMemoryLength resets across dispatches and encoders" },
                .name = "initContiguous",
                .count = 1,
                .reason = "low-level threadgroup-memory encoder state probe",
                .remover = "none: Metal encoder state probe",
            },
            .{
                .site = .{ .path = "src/gpu_tests/runtime.zig", .decl = "test:gpu: T-P0-RSET-LOCK (#481 / #392 R01) residency refcount survives queue release and concurrent commits" },
                .name = "allocBuffer",
                .count = 1,
                .reason = "low-level residency-set lock & queue release probe",
                .remover = "none: Metal residency refcount probe",
            },
            .{
                .site = .{ .path = "src/gpu_tests/runtime.zig", .decl = "test:gpu: T-P0-DEBUG-IMP (#481) primary stream uses lock-free encoder and cached IMP dispatch" },
                .name = "allocBuffer",
                .count = 1,
                .reason = "low-level Metal IMP dispatch probe",
                .remover = "none: Metal IMP dispatch probe",
            },
            .{
                .site = .{ .path = "src/gpu_tests/runtime.zig", .decl = "test:gpu: #1022 WrapCache overlapping unequal spans (whole<->slice, reverse convergence, raw dual-handle refusal)" },
                .name = "initContiguous",
                .count = 6,
                .reason = "directly constructs overlapping whole/slice views over one WrapCache backing buffer",
                .remover = "none: WrapCache overlapping-span lifecycle test",
            },
            .{
                .site = .{ .path = "src/gpu_tests/runtime.zig", .decl = "test:gpu: #1022 WrapCache overlapping unequal spans (whole<->slice, reverse convergence, raw dual-handle refusal)" },
                .name = "createArena",
                .count = 2,
                .reason = "explicit capture/exec arenas for WrapCache replay test",
                .remover = "none: WrapCache overlapping-span lifecycle test",
            },
            .{
                .site = .{ .path = "src/gpu_tests/runtime.zig", .decl = "test:gpu: #1022 WrapCache overlapping unequal spans (whole<->slice, reverse convergence, raw dual-handle refusal)" },
                .name = "allocTensor",
                .count = 4,
                .reason = "explicit capture/exec arena outputs for WrapCache replay test",
                .remover = "none: WrapCache overlapping-span lifecycle test",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/gpu/runtime.zig", .decl = "test:gpu: #875 CbC Metal reflection, compiler const refusal, and verify-readonly-inputs" },
                .name = "createArena",
                .count = 1,
                .reason = "CbC read-only reflection & verify-mode arena test",
                .remover = "none: CbC reflection/verify-mode test",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/gpu/runtime.zig", .decl = "test:gpu: #875 CbC Metal reflection, compiler const refusal, and verify-readonly-inputs" },
                .name = "allocTensor",
                .count = 5,
                .reason = "CbC read-only reflection & verify-mode arena test",
                .remover = "none: CbC reflection/verify-mode test",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/gpu/runtime.zig", .decl = "test:gpu: #875 live encoder qs_ck dispatch refused under verify mode" },
                .name = "createArena",
                .count = 1,
                .reason = "CbC verify-mode live encoder refusal test",
                .remover = "none: CbC verify-mode refusal test",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/gpu/runtime.zig", .decl = "test:gpu: #875 live encoder qs_ck dispatch refused under verify mode" },
                .name = "allocTensor",
                .count = 2,
                .reason = "CbC verify-mode live encoder refusal test",
                .remover = "none: CbC verify-mode refusal test",
            },
            .{
                .site = .{ .path = "packages/quickmlx/test/gpu/runtime.zig", .decl = "test:gpu: TinyConstRing and MedConstRing boundary payloads and >64 consecutive pinned slots" },
                .name = "mlx_array_new_data",
                .count = 2,
                .reason = "directly exercises TinyConstRing/MedConstRing/HostBox byte-tier thresholds",
                .remover = "none: const-ring tier lifecycle test",
            },
            .{
                .site = .{ .path = "src/gpu_tests/runtime.zig", .decl = "test:gpu: #1155 encReplayBatch mutant-killing non-zero patch+rel offset readback and SIZE_MAX overflow parity" },
                .name = "allocBuffer",
                .count = 2,
                .reason = "directly pins exact 0/16/32/48-byte sub-offsets inside a 64-byte raw Metal buffer",
                .remover = "none: encReplayBatch offset-arithmetic unit probe",
            },
        },
        .include_tests = true,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "allocTensor" },
                    .{ .exact = "initContiguous" },
                    .{ .exact = "allocBuffer" },
                    .{ .exact = "createArena" },
                    .{ .exact = "lcgNext" },
                    .{ .exact = "randUniform" },
                    .{ .exact = "DefaultPrng" },
                    .{ .exact = "mlx_array_new_data" },
                    .{ .exact = "mlx_array_new_data_managed" },
                    .{ .exact = "mlx_array_new_data_managed_payload" },
                    .{ .exact = "mlx_array_new_float" },
                    .{ .exact = "mlx_array_new_float32" },
                    .{ .exact = "mlx_array_new_int" },
                    .{ .exact = "mlx_array_new_bool" },
                    .{ .exact = "mlx_array_set_data" },
                    .{ .exact = "mlx_array_set_float" },
                    .{ .exact = "mlx_array_set_float32" },
                    .{ .exact = "mlx_array_set_int" },
                    .{ .exact = "mlx_array_set_bool" },
                },
            },
        },
    },
};

test "live row TO-1: bans raw operand constructors, aliases, and ad-hoc RNGs in kernel data tests" {
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;
    const to = findLiveRow("TO-1") orelse return error.MissingToRow;
    const to_rows = [_]zc.Row{to};

    const bad_cases = [_]struct { path: []const u8, name: []const u8, src: []const u8 }{
        .{ .path = "src/gpu_tests/sample.zig", .name = "allocTensor", .src = "test \"k\" { _ = arena.allocTensor(); }\n" },
        .{ .path = "src/gpu_tests/sample.zig", .name = "initContiguous", .src = "test \"k\" { _ = Tensor.initContiguous(); }\n" },
        .{ .path = "src/gpu_tests/sample.zig", .name = "allocBuffer", .src = "test \"k\" { _ = ctx.allocBuffer(16); }\n" },
        .{ .path = "src/gpu_tests/sample.zig", .name = "createArena", .src = "test \"k\" { _ = ctx.createArena(16); }\n" },
        .{ .path = "src/gpu_tests/sample.zig", .name = "lcgNext", .src = "test \"k\" { _ = lcgNext(&s); }\n" },
        .{ .path = "src/gpu_tests/sample.zig", .name = "randUniform", .src = "test \"k\" { _ = randUniform(&s); }\n" },
        .{ .path = "src/gpu_tests/sample.zig", .name = "DefaultPrng", .src = "test \"k\" { _ = std.Random.DefaultPrng.init(1); }\n" },
        .{ .path = "src/gpu_tests/runtime.zig", .name = "mlx_array_new_data", .src = "test \"unallowlisted new runtime test\" { _ = m.mlx_array_new_data(); }\n" },
        .{ .path = "src/gpu_tests/sample.zig", .name = "mlx_array_new_data_managed", .src = "test \"k\" { _ = m.mlx_array_new_data_managed(); }\n" },
        .{ .path = "src/gpu_tests/sample.zig", .name = "mlx_array_new_data_managed_payload", .src = "test \"k\" { _ = m.mlx_array_new_data_managed_payload(); }\n" },
        .{ .path = "src/gpu_tests/sample.zig", .name = "mlx_array_new_float", .src = "test \"k\" { _ = m.mlx_array_new_float(1.0); }\n" },
        .{ .path = "packages/groups/ops/test/gpu/sdpa.zig", .name = "mlx_array_new_float32", .src = "test \"k\" { _ = m.mlx_array_new_float32(1.0); }\n" },
        .{ .path = "src/metal_plugin_e2e_test.zig", .name = "mlx_array_new_int", .src = "test \"k\" { _ = m.mlx_array_new_int(1); }\n" },
        .{ .path = "packages/quickmlx/test/gpu/mlx_compat.zig", .name = "mlx_array_new_bool", .src = "test \"k\" { _ = m.mlx_array_new_bool(true); }\n" },
        .{ .path = "src/gpu_tests/sample.zig", .name = "mlx_array_set_data", .src = "test \"k\" { _ = m.mlx_array_set_data(); }\n" },
        .{ .path = "src/gpu_tests/sample.zig", .name = "mlx_array_set_float", .src = "test \"k\" { _ = m.mlx_array_set_float(); }\n" },
        .{ .path = "src/gpu_tests/sample.zig", .name = "mlx_array_set_float32", .src = "test \"k\" { _ = m.mlx_array_set_float32(); }\n" },
        .{ .path = "src/gpu_tests/sample.zig", .name = "mlx_array_set_int", .src = "test \"k\" { _ = m.mlx_array_set_int(); }\n" },
        .{ .path = "gpu_tests.zig", .name = "mlx_array_set_bool", .src = "test \"k\" { _ = m.mlx_array_set_bool(); }\n" },
    };
    try std.testing.expectEqual(to.rule.names_only_in_owners.names.len, bad_cases.len);

    for (bad_cases) |bc| {
        var state = try zc.rules.RunState.init(a, &to_rows, NO_ALLOW);
        defer state.deinit(a);
        var report: zc.Report = .{};
        defer report.deinit(a);
        try zc.rules.checkBytes(a, bc.path, bc.src, &to_rows, NO_ALLOW, &state, &report);
        try std.testing.expectEqual(@as(usize, 1), report.findings.items.len);
        try std.testing.expectEqualStrings("TO-1", report.findings.items[0].row_id);
        try std.testing.expect(std.mem.indexOf(u8, report.findings.items[0].message, bc.name) != null);
    }

    // Passing controls: owners (test_operands, residency) and explicitly unbanned ops.
    const ok_cases = [_]struct { path: []const u8, src: []const u8 }{
        .{ .path = "packages/qs_test_support/src/test_operands.zig", .src = "pub fn f() void { _ = ctx.allocBuffer(16); _ = m.mlx_array_new_data(); _ = m.mlx_array_new_float32(1.0); }\n" },
        .{ .path = "src/gpu_tests/residency.zig", .src = "test \"r\" { _ = ctx.allocBuffer(16); _ = ctx.createArena(64); _ = m.mlx_array_new_data_managed_payload(); }\n" },
        .{ .path = "src/gpu_tests/sample.zig", .src = "test \"ok\" { _ = mlx.asTensor(x); _ = m.mlx_full(); _ = m.mlx_ones(); _ = m.mlx_zeros(); _ = case.mlxInput(); _ = case.mlxScalar(); _ = test_operands.Rng.init(1); }\n" },
    };
    for (ok_cases) |oc| {
        var state = try zc.rules.RunState.init(a, &to_rows, NO_ALLOW);
        defer state.deinit(a);
        var report: zc.Report = .{};
        defer report.deinit(a);
        try zc.rules.checkBytes(a, oc.path, oc.src, &to_rows, NO_ALLOW, &state, &report);
        try std.testing.expectEqual(@as(usize, 0), report.findings.items.len);
    }
}
