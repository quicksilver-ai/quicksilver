// SPDX-License-Identifier: Apache-2.0
//! Row family `mo` (MO-1, MO-2: math-order pin, #562) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    // #562: ops take the math order as a parameter. Only the native entry points read the process
    // default, so no op and nothing the `mlx_*` ABI reaches can read it.
    .{
        .id = "MO-1",
        .added_by = "mlx-order-pin",
        .scope = &.{"src/"},
        .owners = &.{
            .{ .path = "src/types.zig" },
            .{ .path = "src/config.zig" },
            .{ .path = "src/device.zig", .decl = "Device.defaultOrder" },
            .{ .path = "src/llm.zig", .decl = "Step.begin" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "src/root.zig" },
                .name = "defaultOrder",
                .count = 2,
                .reason = "public Zig API re-export of types.defaultOrder",
                .remover = "none: public API",
            },
            .{
                .site = .{ .path = "src/root.zig" },
                .name = "setMathOrder",
                .count = 2,
                .reason = "public Zig API re-export of types.setMathOrder",
                .remover = "none: public API",
            },
            .{
                .site = .{ .path = "src/mlx_compat/c_abi.zig", .decl = "implSetMathOrder" },
                .name = "setMathOrder",
                .count = 2,
                .reason = "qs_ext_set_math_order, the C knob for the native default",
                .remover = "none: public C API",
            },
            .{
                .site = .{ .path = "src/mlx_compat/c_abi.zig", .decl = "implGetMathOrder" },
                .name = "defaultOrder",
                .count = 1,
                .reason = "qs_ext_get_math_order reports the native default",
                .remover = "none: public C API",
            },
        },
        .include_tests = false,
        .rule = .{ .names_only_in_owners = .{
            .names = &.{
                .{ .exact = "defaultOrder" },
                .{ .exact = "mathOrder" },
                .{ .exact = "resolveMathOrder" },
                .{ .exact = "setMathOrder" },
                .{ .exact = "getMathOrder" },
                .{ .exact = "isMlxMathOrder" },
                .{ .exact = "g_math_order_override" },
                .{ .exact = "math_order" },
            },
        } },
    },
    // #562: the `mlx_*` ABI runs one order, `abi_order = .mlx`; mlx.zig cannot name another one or
    // pick the fast compile mode.
    .{
        .id = "MO-2",
        .added_by = "mlx-order-pin",
        .scope = &.{"src/mlx_compat/mlx.zig"},
        .include_tests = false,
        .rule = .{ .names_only_in_owners = .{
            .names = &.{
                .{ .exact = "fast_lossless" },
                .{ .exact = "fast" },
            },
        } },
    },
    // #1293 follow-up: never hardcode literal 1024 as a threadgroup launch size; compute via
    // ops.mlxThreadgroupThreads or ops.mlxRequiredThreadgroupThreads against the pipeline limit.
    .{
        .id = "TG-1",
        .added_by = "mlx-tg-owner",
        .scope = &.{"src/"},
        .owners = &.{
            .{ .path = "src/ops.zig", .decl = "mlxThreadgroupThreads" },
            .{ .path = "src/ops.zig", .decl = "mlxRequiredThreadgroupThreads" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "src/ops.zig", .decl = "stockMlxReducePlan" },
                .name = "tg_x",
                .count = 3,
                .reason = "pending #1284 merge before migrating stockMlxReducePlan to mlxThreadgroupThreads",
                .remover = "follow-up right after #1284 merges",
            },
            .{
                .site = .{ .path = "src/ops.zig", .decl = "stockMlxReducePlan" },
                .name = "tg2",
                .count = 1,
                .reason = "pending #1284 merge before migrating stockMlxReducePlan to mlxThreadgroupThreads",
                .remover = "follow-up right after #1284 merges",
            },
            .{
                .site = .{ .path = "src/mlx_compat/mlx.zig", .decl = "runCumAxis" },
                .name = "tg_x",
                .count = 2,
                .reason = "pre-existing cumprod launch cap clamped via pso.max_tg_threads in Runner.run; keep mlx.zig untouched here",
                .remover = "mlx.zig threadgroup-owner follow-up",
            },
            .{
                .site = .{ .path = "src/mlx_compat/mlx.zig", .decl = "mlx_fast_scaled_dot_product_attention_window.RunnerMasked2P2.run" },
                .name = "dispatchThreadgroups",
                .count = 1,
                .reason = "pre-existing masked SDPA BN=32 launch in mlx.zig; keep mlx.zig untouched here",
                .remover = "mlx.zig threadgroup-owner follow-up",
            },
            .{
                .site = .{ .path = "src/mlx_compat/mlx.zig", .decl = "mlx_fast_scaled_dot_product_attention_window" },
                .name = "tg_x",
                .count = 1,
                .reason = "pre-existing masked SDPA BN=32 launch in mlx.zig; keep mlx.zig untouched here",
                .remover = "mlx.zig threadgroup-owner follow-up",
            },
        },
        .include_tests = false,
        .rule = .{ .no_literal_launch_size = .{ .forbidden_value = 1024 } },
    },
};

test "live rows MO-1 and MO-2 (#562): ops and mlx_* cannot read the default order or pick fast" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;

    var row1 = findLiveRow("MO-1") orelse return error.MissingMo1Row;
    var row2 = findLiveRow("MO-2") orelse return error.MissingMo2Row;
    row1.allow = &.{};
    row2.allow = &.{};
    const single1 = [_]zc.Row{row1};
    const single2 = [_]zc.Row{row2};

    // MO-1: one red case per name, in an op file, in mlx.zig and in a NAX helper.
    const bad_reads = [_][]const u8{
        "pub fn f(dev: Device) bool { return dev.defaultOrder() == .mlx; }\n",
        "pub fn f() !bool { return (try config.mathOrder()) == .mlx; }\n",
        "pub fn f(dev: Device) bool { return types.resolveMathOrder(dev.env.math_order) == .mlx; }\n",
        "pub fn f() void { types.setMathOrder(.mlx); }\n",
        "pub fn f() !bool { return (try types.getMathOrder()) == .mlx; }\n",
        "pub fn f(dev: Device) bool { return dev.isMlxMathOrder(); }\n",
        "pub fn f() i8 { return types.g_math_order_override.load(.acquire); }\n",
        "fn sigmoidRoute(dev: *const Device) bool { return dev.env.math_order == .mlx; }\n",
    };
    try std.testing.expectEqual(row1.rule.names_only_in_owners.names.len, bad_reads.len);
    for ([_][]const u8{ "src/ops.zig", "src/mlx_compat/mlx.zig", "src/mlx_nax_qmm.zig" }) |path| {
        for (bad_reads) |src| {
            try expectCleanParse(a, src);
            var rep = try zc.checkSource(a, path, src, &single1, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "MO-1"));
        }
    }
    // MO-1 owners: Step.begin reads the default; any other Step method may not.
    {
        const begin =
            \\pub const Step = struct {
            \\    order: MathOrder,
            \\    pub fn begin(ctx: *Context) Step {
            \\        return .{ .order = ctx.dev.defaultOrder() };
            \\    }
            \\};
            \\
        ;
        var r_ok = try zc.checkSource(a, "src/llm.zig", begin, &single1, NO_ALLOW);
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "MO-1"));
        const per_op =
            \\pub const Step = struct {
            \\    pub fn rmsNorm(self: *Step) bool {
            \\        return self.ctx.dev.defaultOrder() == .mlx;
            \\    }
            \\};
            \\
        ;
        var r_bad = try zc.checkSource(a, "src/llm.zig", per_op, &single1, NO_ALLOW);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "MO-1"));
    }

    // MO-2: mlx.zig may not name the fast order or the fast compile mode; ops.zig may.
    {
        const bad_pin = [_][]const u8{
            "const abi_order: MathOrder = .fast_lossless;\n",
            "const desc: KernelDesc = .{ .math_mode = .fast };\n",
        };
        try std.testing.expectEqual(row2.rule.names_only_in_owners.names.len, bad_pin.len);
        for (bad_pin) |src| {
            try expectCleanParse(a, src);
            var rep = try zc.checkSource(a, "src/mlx_compat/mlx.zig", src, &single2, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "MO-2"));
            var r_scope = try zc.checkSource(a, "src/ops.zig", src, &single2, NO_ALLOW);
            defer r_scope.deinit(a);
            try std.testing.expect(!hasFindingId(&r_scope, "MO-2"));
        }
        const pinned = "const abi_order: MathOrder = .mlx;\nconst desc: KernelDesc = .{ .math_mode = .precise };\n";
        var r_ok = try zc.checkSource(a, "src/mlx_compat/mlx.zig", pinned, &single2, NO_ALLOW);
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "MO-2"));
    }

    // TG-1: literal 1024 as a launch size or tg_x/tg2 binding is refused; comparisons and
    // mlxThreadgroupThreads calls are allowed.
    {
        var row_tg = findLiveRow("TG-1") orelse return error.MissingTg1Row;
        row_tg.allow = &.{};
        const single_tg = [_]zc.Row{row_tg};
        const bad_launches = [_][]const u8{
            "pub fn f(enc: anytype, t: anytype) !void { try enc.launchThreadgroups(t, .{ 1, 1, 1 }, .{ 1024, 1, 1 }); }\n",
            "pub fn f(enc: anytype, t: anytype) !void { try enc.launchThreads(t, .{ 64, 1, 1 }, .{ 1024, 1, 1 }); }\n",
            "pub fn f(enc: anytype) !void { try enc.dispatchThreadgroups(.{ 1, 1, 1 }, .{ 1024, 1, 1 }); }\n",
            "pub fn f(n: u32) u32 { const tg_x: u32 = @min(n, 1024); return tg_x; }\n",
            "pub fn f() struct { tg_x: u32 } { return .{ .tg_x = 1024 }; }\n",
            "pub fn f(b: bool) struct { tg2: u32 } { return .{ .tg2 = if (b) 32 else 1024 }; }\n",
        };
        for (bad_launches) |src| {
            try expectCleanParse(a, src);
            var rep = try zc.checkSource(a, "src/ops.zig", src, &single_tg, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "TG-1"));
        }
        const ok_launches = [_][]const u8{
            "pub fn f(enc: anytype, t: anytype, pso: anytype) !void { const tg_x = mlxThreadgroupThreads(pso, 4096, 4, 4096, 32, MLX_LOCAL_REDUCE_MAX_THREADS); try enc.launchThreadgroups(t, .{ 1, 1, 1 }, .{ tg_x, 1, 1 }); }\n",
            "pub fn f(r: u32) u32 { const tg_x: u32 = if (r <= 1024) 128 else 256; return tg_x; }\n",
            "pub fn f(n: u32) bool { return n <= 1024; }\n",
        };
        for (ok_launches) |src| {
            try expectCleanParse(a, src);
            var rep = try zc.checkSource(a, "src/ops.zig", src, &single_tg, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(!hasFindingId(&rep, "TG-1"));
        }
    }
}
