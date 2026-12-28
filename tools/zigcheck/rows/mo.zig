// SPDX-License-Identifier: Apache-2.0
//! Row family `mo` (MO-1, MO-2, MO-3: math-order pin & mlx_abi twin guard, #562 / #919) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    // #562: ops take the math order as a parameter. Only the native entry points read the process
    // default, so no op and nothing the `mlx_*` ABI reaches can read it.
    .{
        .id = "MO-1",
        .added_by = "mlx-order-pin",
        .scope = &.{ "src/", "packages/quickgroup-catalog/", "packages/quickllm/", "packages/quickmlx/", "packages/groups/llm/src/", "packages/groups/ops/src/", "packages/qs_test_support/", "tools/zigcheck/", "tests/abi_facts_tests.zig" },
        .owners = &.{
            .{ .path = "src/types.zig" },
            .{ .path = "src/config.zig" },
            .{ .path = "src/device.zig", .decl = "Device.defaultOrder" },
            .{ .path = "packages/quickllm/src/llm.zig", .decl = "Step.begin" },
            .{ .path = "packages/quickllm/src/llm.zig", .decl = "Step.beginWithWait" },
            .{ .path = "packages/quickllm/src/llm.zig", .decl = "Step.beginCapture" },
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
                .site = .{ .path = "src/c_abi.zig", .decl = "implSetMathOrder" },
                .name = "setMathOrder",
                .count = 2,
                .reason = "qs_ext_set_math_order, the C knob for the native default",
                .remover = "none: public C API",
            },
            .{
                .site = .{ .path = "src/c_abi.zig", .decl = "implGetMathOrder" },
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
        .scope = &.{"packages/quickmlx/src/mlx.zig"},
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
        .scope = &.{ "src/", "packages/quickgroup-catalog/", "packages/quickllm/", "packages/quickmlx/", "packages/groups/", "packages/qs_test_support/", "tools/zigcheck/", "tests/abi_facts_tests.zig" },
        .owners = &.{
            .{ .path = "packages/groups/ops/src/ops.zig", .decl = "mlxThreadgroupThreads" },
            .{ .path = "packages/groups/ops/src/ops.zig", .decl = "mlxThreadgroupThreadsWithMax" },
            .{ .path = "packages/groups/ops/src/ops.zig", .decl = "mlxRequiredThreadgroupThreads" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{ .no_literal_launch_size = .{ .forbidden_value = 1024 } },
    },
    // #919: inside `mlx.zig`, any call/reference to a function in `ops`, `mlx_mxfp`, `mlx_nax_gemm`,
    // or `mlx_nax_sdpa` that has a twin in `pub const mlx_abi = struct { ... }` must go through
    // `.mlx_abi.<fn>` so no `mlx_*` export silently falls back to native math modes.
    .{
        .id = "MO-3",
        .added_by = "mlx-stock",
        .scope = &.{"packages/quickmlx/src/mlx.zig"},
        .include_tests = false,
        .rule = .{ .require_twin_namespace = .{
            .twin_namespace = "mlx_abi",
            .modules = &.{
                .{ .path = "packages/groups/ops/src/ops.zig", .receivers = &.{"ops"} },
                .{ .path = "packages/quickmlx/src/mlx_mxfp.zig", .receivers = &.{"mlx_mxfp"} },
                .{ .path = "packages/groups/ops/src/mlx_nax_gemm.zig", .receivers = &.{"mlx_nax_gemm"} },
                .{ .path = "packages/groups/ops/src/mlx_nax_sdpa.zig", .receivers = &.{"mlx_nax_sdpa"} },
            },
        } },
    },
    // #520 MM-3: math-mode compiler flags and preprocessor macros belong exclusively to
    // `src/backend/math_mode.zig` (scripts and standalone packages consume the byte-checked
    // `packages/groups/common/math-mode-args.tsv` table).
    .{
        .id = "MM-3",
        .added_by = "math-mode-mm3",
        .scope = &.{ "src/", "packages/", "scripts/", "build.zig", "tools/zigcheck/", "tests/abi_facts_tests.zig" },
        .owners = &.{
            .{ .path = "src/backend/math_mode.zig" },
            .{ .path = "tools/zigcheck/rows/mo.zig", .decl = "rows" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{ .strings_match_only_in_owners = .{
            .prefixes = &.{
                "-fmetal-math-mode",
                "-fmetal-math-fp32-functions",
                "-fmath-mode",
                "-fno-fast-math",
                "-ffast-math",
                "-ffp-contract",
                "-fdenormal-fp-math",
                "--use_fast_math",
                "--fmad=false",
                "--prec-div=true",
                "--prec-sqrt=true",
                "--ftz=false",
                "-DQS_REQUIRE_PRECISE",
                "-DQS_FAST_MATH",
                "-DQS_FP_CONTRACT_ON",
            },
        } },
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
    for ([_][]const u8{ "packages/groups/ops/src/ops.zig", "packages/quickmlx/src/mlx.zig", "packages/groups/ops/src/mlx_nax_qmm.zig" }) |path| {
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
        var r_ok = try zc.checkSource(a, "packages/quickllm/src/llm.zig", begin, &single1, NO_ALLOW);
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
        var r_bad = try zc.checkSource(a, "packages/quickllm/src/llm.zig", per_op, &single1, NO_ALLOW);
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
            var rep = try zc.checkSource(a, "packages/quickmlx/src/mlx.zig", src, &single2, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "MO-2"));
            var r_scope = try zc.checkSource(a, "packages/groups/ops/src/ops.zig", src, &single2, NO_ALLOW);
            defer r_scope.deinit(a);
            try std.testing.expect(!hasFindingId(&r_scope, "MO-2"));
        }
        const pinned = "const abi_order: MathOrder = .mlx;\nconst desc: KernelDesc = .{ .math_mode = .precise };\n";
        var r_ok = try zc.checkSource(a, "packages/quickmlx/src/mlx.zig", pinned, &single2, NO_ALLOW);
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
            var rep = try zc.checkSource(a, "packages/groups/ops/src/ops.zig", src, &single_tg, NO_ALLOW);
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
            var rep = try zc.checkSource(a, "packages/groups/ops/src/ops.zig", src, &single_tg, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(!hasFindingId(&rep, "TG-1"));
        }
    }
}

test "live row MO-3 (#919): mlx.zig must call .mlx_abi twins instead of native ops/mlx_* functions" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;

    const row3 = findLiveRow("MO-3") orelse return error.MissingMo3Row;
    const single3 = [_]zc.Row{row3};

    const ops_stub =
        \\pub fn sigmoid() void {}
        \\pub fn reduceAxisScratchElems() usize { return 0; }
        \\pub const mlx_abi = struct {
        \\    pub fn sigmoid() void {}
        \\};
        \\
    ;
    const mxfp_stub =
        \\pub const Mode = enum { mxfp8 };
        \\pub fn quant() void {}
        \\pub const mlx_abi = struct {
        \\    pub fn quant() void {}
        \\};
        \\
    ;
    const gemm_stub =
        \\pub fn bf16GemmMlxNax() void {}
        \\pub const mlx_abi = struct {
        \\    pub fn bf16GemmMlxNax() void {}
        \\};
        \\
    ;
    const sdpa_stub =
        \\pub fn fullSdpaMlxNax() void {}
        \\pub const mlx_abi = struct {
        \\    pub fn fullSdpaMlxNax() void {}
        \\};
        \\
    ;

    const runCase = struct {
        fn run(alloc: std.mem.Allocator, rows_in: []const zc.Row, mlx_src: []const u8) !zc.Report {
            var rep: zc.Report = .{};
            errdefer rep.deinit(alloc);
            var st = try zc.rules.RunState.init(alloc, rows_in, NO_ALLOW);
            defer st.deinit(alloc);
            try zc.rules.checkBytes(alloc, "packages/groups/ops/src/ops.zig", ops_stub, rows_in, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(alloc, "packages/quickmlx/src/mlx_mxfp.zig", mxfp_stub, rows_in, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(alloc, "packages/groups/ops/src/mlx_nax_gemm.zig", gemm_stub, rows_in, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(alloc, "packages/groups/ops/src/mlx_nax_sdpa.zig", sdpa_stub, rows_in, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(alloc, "packages/quickmlx/src/mlx.zig", mlx_src, rows_in, NO_ALLOW, &st, &rep);
            try st.finalize(alloc, rows_in, NO_ALLOW, &rep);
            return rep;
        }
    }.run;

    // Positive: .mlx_abi calls, non-twin helpers/types, and test blocks pass cleanly.
    {
        const ok_src =
            \\fn ok() void {
            \\    ops_host.ops.mlx_abi.sigmoid();
            \\    _ = ops_host.ops.reduceAxisScratchElems();
            \\    root.mlx_mxfp.mlx_abi.quant();
            \\    _ = root.mlx_mxfp.Mode.mxfp8;
            \\    ops_host.mlx_nax_gemm.mlx_abi.bf16GemmMlxNax();
            \\    ops_host.mlx_nax_sdpa.mlx_abi.fullSdpaMlxNax();
            \\}
            \\test "test block exempt" {
            \\    ops_host.ops.sigmoid();
            \\}
            \\
        ;
        var rep = try runCase(a, &single3, ok_src);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // Negative: direct native call or @field bypass on each of the 4 modules is refused by MO-3.
    const bad_cases = [_][]const u8{
        "fn bad() void { ops_host.ops.sigmoid(); }\n",
        "fn bad() void { root.mlx_mxfp.quant(); }\n",
        "fn bad() void { ops_host.mlx_nax_gemm.bf16GemmMlxNax(); }\n",
        "fn bad() void { ops_host.mlx_nax_sdpa.fullSdpaMlxNax(); }\n",
        "fn bad() void { @field(ops_host.ops, \"sigmoid\")(); }\n",
    };
    for (bad_cases) |bad_src| {
        var rep = try runCase(a, &single3, bad_src);
        defer rep.deinit(a);
        try std.testing.expect(hasFindingId(&rep, "MO-3"));
    }

    // Fail-closed: missing twin module triggers ZC-SCOPE.
    {
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        var st = try zc.rules.RunState.init(a, &single3, NO_ALLOW);
        defer st.deinit(a);
        try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", "fn ok() void {}\n", &single3, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single3, NO_ALLOW, &rep);
        try std.testing.expect(hasFindingId(&rep, "ZC-SCOPE"));
    }
}

test "live row MM-3 (#520): math-mode compiler flag literals are confined to src/backend/math_mode.zig" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;
    const a = std.testing.allocator;

    const row = findLiveRow("MM-3") orelse return error.MissingMm3Row;
    const single = [_]zc.Row{row};

    const bad_flags = [_][]const u8{
        "pub const f = \"-fmetal-math-mode=safe\";\n",
        "pub const f = \"-fmetal-math-fp32-functions=precise\";\n",
        "pub const f = \"-fmath-mode=safe\";\n",
        "pub const f = \"-fno-fast-math\";\n",
        "pub const f = \"-ffast-math\";\n",
        "pub const f = \"-ffp-contract=off\";\n",
        "pub const f = \"-fdenormal-fp-math=ieee\";\n",
        "pub const f = \"--use_fast_math\";\n",
        "pub const f = \"--fmad=false\";\n",
        "pub const f = \"--prec-div=true\";\n",
        "pub const f = \"--prec-sqrt=true\";\n",
        "pub const f = \"--ftz=false\";\n",
        "pub const f = \"-DQS_REQUIRE_PRECISE=1\";\n",
        "pub const f = \"-DQS_FAST_MATH=1\";\n",
        "pub const f = \"-DQS_FP_CONTRACT_ON=1\";\n",
    };
    for ([_][]const u8{ "build.zig", "scripts/qs_aot.zig", "packages/groups/common/src/validators.zig", "src/backend/metal.zig" }) |path| {
        for (bad_flags) |src| {
            try expectCleanParse(a, src);
            var rep = try zc.checkSource(a, path, src, &single, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "MM-3"));
        }
    }

    // Owner `src/backend/math_mode.zig` is permitted; test blocks outside owner are exempt.
    {
        const owner_src = "pub const f = \"-fmetal-math-mode=safe\";\n";
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "src/backend/math_mode.zig", owner_src, &single, NO_ALLOW, &st, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }
    {
        const test_src = "test \"t\" { const f = \"-DQS_FAST_MATH=1\"; _ = f; }\n";
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "src/tests.zig", test_src, &single, NO_ALLOW, &st, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }
}
