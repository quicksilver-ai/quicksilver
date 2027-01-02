// SPDX-License-Identifier: Apache-2.0
//! Row family `tns` (TNS-LOC-1) and its tests.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        // Tensor location single owner (#1155): only `packages/quicksilver-core/types.zig` may name `TensorLoc`
        // or access `tensor_loc` outside test blocks. Every caller goes through `Tensor`
        // read accessors and checked owner mutators (`advanceBytes`, `advanceForReplay`,
        // `rebindBuffer`, `withInline`, `withHost`, `clearBacking`, `withPatch`, `clearPatch`,
        // `resolvePatchView`, `reinterpretDType`, `fromExternalView`, `reconcileExternalOp`).
        .id = "TNS-LOC-1",
        .added_by = "tensor-loc-owner-1155",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quicksilver-core/types.zig" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "TensorLoc" },
                    .{ .exact = "tensor_loc" },
                },
            },
        },
    },
    .{
        // ArrayBox raw-backing & handle boundary (#547, #1342): confine `_tensor_raw`, `viewBaseTensor`,
        // `rawBoxFromArr`, and `LogicalBox.raw()`/`rawConst()` strictly to their named box/lifecycle/
        // container/test owner decls inside `packages/quickmlx/src/mlx.zig` (with shrink-only allow entries for
        // existing non-dtype-reading `.raw()`/`.rawConst()` sites). Every compute op must enter through
        // `deviceBoxFromArr` (refusing non-device dtypes at entry) or `logicalBoxFromArr` (comptime-gated
        // by `host_f64_ops.tsv`).
        .id = "MLX-BOX-1",
        .added_by = "host-float64-box-boundary-547",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ArrayBox" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "LogicalBox" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "appendArrSummary" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "failDeviceBox" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "requireViewableBacking" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "rawBoxFromArr" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "deviceBoxFromArr" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "logicalBoxFromArr" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "optionalDeviceBox" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ensureHostReadableRaw" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "ensureHostWritableRaw" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "wrapPooledBox" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "allocBoxWithPolicy" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "recordCapturedExternalBoxes" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "makeViewBoxWithOffset" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "makeLogicalViewWithOffset" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "makeLazyInitBox" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "allocHostF64BoxWithLayout" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "allocHostComplex64BoxWithLayout" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "assignResult" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "assignRetained" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "assignLogicalResult" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "assignLogicalRetained" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "NativeGraph.bindDynamic" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "arrayWriteEpoch" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "vecWriteEpochs" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "makeArrayResident" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "mlx_array_free" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "mlx_array_set" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "mlx_array_new_data" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "mlx_array_new_data_managed_payload" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "qsArrayFromHostMmap" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "qsArrayAllocUninitialized" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "fromArenaTensor" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "mlx_vector_array_new_data" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "mlx_vector_array_append_value" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "mlx_map_string_to_array_insert" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "isDynamicInRecordOnlySession" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "mlx_view" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "gatherIndexOrDefault" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "gatherBroadcastIndices" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "arrayWritesTerminalForTest" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "arrayTensorForTest" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "arrayIsResidentForTest" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "tinyConstSlotIdxForTest" },
            .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "validateCustomWriteInputsForTest" },
        },
        .allow = &.{
            .{ .site = .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "mlx_eval" }, .name = "raw", .count = 1, .reason = "materializeIfLazy on logical box without reading dtype", .remover = "#1342" },
            .{ .site = .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "mlx_async_eval" }, .name = "raw", .count = 1, .reason = "materializeIfLazy on logical box without reading dtype", .remover = "#1342" },
            .{ .site = .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "mlx_array_eval" }, .name = "raw", .count = 4, .reason = "materialize/write-epoch sync on logical box without reading dtype", .remover = "#1342" },
            .{ .site = .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "_mlx_array_is_available" }, .name = "raw", .count = 1, .reason = "snapshotWriteEpochs on logical box without reading dtype", .remover = "#1342" },
            .{ .site = .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "boxBufferBytes" }, .name = "rawConst", .count = 1, .reason = "rootBoxConst backing byte size without reading dtype", .remover = "#1342" },
            .{ .site = .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "mlx_full" }, .name = "raw", .count = 1, .reason = "isDynamicInRecordOnlySession check on logical scalar box", .remover = "#1342" },
            .{ .site = .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "runStrideTwoTransposeConv" }, .name = "raw", .count = 1, .reason = "device-dtype weight view created from ArrayBox.toLogical", .remover = "#1342" },
            .{ .site = .{ .path = "packages/quickmlx/src/mlx.zig", .decl = "runConv3D" }, .name = "raw", .count = 1, .reason = "device-dtype output view created from ArrayBox.toLogical", .remover = "#1342" },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "_tensor_raw" },
                    .{ .exact = "viewBaseTensor" },
                    .{ .exact = "rawBoxFromArr" },
                },
                .method_calls = &.{
                    "raw",
                    "rawConst",
                },
            },
        },
    },
    .{
        // No silent fallback routes in MLX compat (#1484 item 3): stock routers must fail closed
        // naming the missing stock kernel rather than returning a silent "use our own path"
        // `*_fallback` variant/helper or routing SDPA through legacy non-stock wrappers.
        // Zero allowlist entries: every MLX compat router (SDPA, quantized_matmul, gather_qmm)
        // routes strictly to Stock MLX kernels or fails closed naming the missing kernel.
        .id = "MLX-FALLBACK-1",
        .added_by = "no-silent-fallback-1484",
        .scope = &.{ "packages/quickmlx/", "packages/quickgroup-ops-host/src/mlx_abi.zig", "packages/quickgroup-ops-host/src/mlx_sdpa_stock.zig", "packages/quickgroup-ops-host/src/ops.zig" },
        .owners = &.{
            .{ .path = "packages/quickgroup-ops-host/src/ops.zig", .decl = "Bf16GemmNtRoute" },
            .{ .path = "packages/quickgroup-ops-host/src/ops.zig", .decl = "bf16_gemm_nt_contract" },
            .{ .path = "packages/quickgroup-ops-host/src/ops.zig", .decl = "bf16GemmNtRoute" },
            .{ .path = "packages/quickgroup-ops-host/src/ops.zig", .decl = "bf16GemmNtWithCaller" },
            .{ .path = "packages/quickgroup-ops-host/src/ops.zig", .decl = "dispatchBf16GemmNtDirect" },
            .{ .path = "packages/quickgroup-ops-host/src/ops.zig", .decl = "Bf16GemmNnRoute" },
            .{ .path = "packages/quickgroup-ops-host/src/ops.zig", .decl = "bf16_gemm_nn_contract" },
            .{ .path = "packages/quickgroup-ops-host/src/ops.zig", .decl = "bf16GemmNnRoute" },
            .{ .path = "packages/quickgroup-ops-host/src/ops.zig", .decl = "bf16GemmNnWithCaller" },
            .{ .path = "packages/quickgroup-ops-host/src/ops.zig", .decl = "dispatchBf16GemmNnDirect" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .suffix = "_fallback" },
                    .{ .exact = "gatherDequantizeSelected" },
                    .{ .exact = "sdpaMlxBf16" },
                    .{ .exact = "sdpaMlxBf16Masked" },
                    .{ .exact = "sdpaMlxBf16Kernel" },
                    .{ .exact = "sdpaMlxBf16KernelWithOpts" },
                    .{ .exact = "sdpaMlxBf16Map" },
                    .{ .exact = "sdpaMlxBf16MapWithOpts" },
                    .{ .exact = "sdpaMlxMap" },
                    .{ .exact = "sdpaMlxMapWithOpts" },
                    .{ .exact = "sdpaMlxKernel" },
                    .{ .exact = "SdpaMlxBf16Kernel" },
                },
                .exclude = &.{
                    .{ .exact = "use_fallback" },
                    .{ .exact = "env_fallback" },
                },
            },
        },
    },
    .{
        // Single Stock MLX SDPA chooser owner (#1302): only `packages/quickgroup-ops-host/src/mlx_sdpa_stock.zig` may define
        // or reference Stock MLX SDPA routing/decision predicates outside tests. Both
        // `mlx_fast_scaled_dot_product_attention` and stand-in hooks call `mlx_sdpa_stock.plan`,
        // `mlx_sdpa_stock.scratch`, and `mlx_sdpa_stock.dispatchFused`.
        .id = "SDPA-CHOOSER-1",
        .added_by = "sdpa-single-chooser-1302",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quickgroup-ops-host/src/mlx_sdpa_stock.zig" },
        },
        .allow = &.{
            .{
                .site = .{ .path = "packages/quickgroup-ops-host/src/mlx_nax_sdpa.zig", .decl = "splitSdpaNaxDims" },
                .name = "planSplitNax",
                .count = 1,
                .reason = "native splitSdpaMlxNax reuses single-owner split-NAX block calculation",
                .remover = "none: native split-NAX shares block math with mlx_sdpa_stock",
            },
            .{
                .site = .{ .path = "packages/quickmlx/src/stock_gated_delta.zig", .decl = "use_fallback" },
                .name = "use_fallback",
                .count = 1,
                .reason = "GatedDeltaUpdate::use_fallback is a separate Stock MLX op, not SDPA",
                .remover = "none: separate Stock MLX op",
            },
            .{
                .site = .{ .path = "packages/quickmlx/src/stock_gated_delta.zig", .decl = "planGatedDelta" },
                .name = "use_fallback",
                .count = 1,
                .reason = "GatedDeltaUpdate::use_fallback is a separate Stock MLX op, not SDPA",
                .remover = "none: separate Stock MLX op",
            },
        },
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{
                    .{ .exact = "use_blocked_d512" },
                    .{ .exact = "use_nax_split" },
                    .{ .exact = "use_split" },
                    .{ .exact = "forceFusedRefusalReason" },
                    .{ .exact = "has_fused_kernel" },
                    .{ .exact = "use_fallback" },
                    .{ .exact = "stockSdpaChoice" },
                    .{ .exact = "stockShouldUseSdpa2Pass" },
                    .{ .exact = "stockSdpa2PassBlocks" },
                    .{ .exact = "stockVisibleKeys" },
                    .{ .exact = "planSplitNax" },
                    .{ .exact = "planSplitSteel" },
                    .{ .exact = "planFullSteel" },
                    .{ .exact = "planStockSdpaF16F32" },
                    .{ .exact = "shouldUseSplitNax" },
                    .{ .exact = "shouldUseSplitNaxForInfo" },
                    .{ .exact = "shouldUseMlxSdpa2Pass" },
                },
            },
        },
    },
    .{
        // Single host libSystem math owner (#1484): forbid Zig transcendental builtins in
        // `packages/quickmlx/src/` outside `packages/quickmlx/src/host_libm.zig` so CPU paths never silently
        // bind to Zig's compiler_rt math instead of Apple libSystem.
        .id = "MLX-MATH-1",
        .added_by = "host-libm-owner-1484",
        .scope = &.{"packages/quickmlx/"},
        .except = &.{
            .{
                .path = "packages/quickmlx/test/gpu/sdpa.zig",
                .names = &.{"@exp"},
                .reason = "an f64 test reference: it must not use the code under test",
            },
        },
        .owners = &.{
            .{ .path = "packages/quickmlx/src/host_libm.zig" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .no_builtin = &.{
                "@sin",  "@cos",  "@tan",
                "@exp",  "@exp2",
                "@log",  "@log2", "@log10",
            },
        },
    },
    .{
        // Single host libSystem math owner (#1484): forbid `std.math` transcendental calls
        // anywhere in `packages/quickmlx/src/` outside `packages/quickmlx/src/host_libm.zig`.
        .id = "MLX-MATH-2",
        .added_by = "host-libm-owner-1484",
        .scope = &.{"packages/quickmlx/"},
        .owners = &.{
            .{ .path = "packages/quickmlx/src/host_libm.zig" },
        },
        .allow = &.{},
        .include_tests = false,
        .rule = .{
            .names_only_in_owners = .{
                .names = &.{},
                .method_calls = &.{
                    "sin",   "cos",   "tan",   "asin",  "acos",   "atan",  "atan2",
                    "sinh",  "cosh",  "tanh",  "asinh", "acosh",  "atanh",
                    "exp",   "exp2",  "expm1",
                    "log",   "log2",  "log10", "log1p",
                    "pow",   "hypot", "erf",   "erfc",  "cbrt",   "gamma", "lgamma",
                },
            },
        },
    },
};

test "MLX-MATH-1 and MLX-MATH-2 forbid transcendental builtins and std.math calls outside host_libm.zig" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;

    const a = std.testing.allocator;
    const r1 = findLiveRow("MLX-MATH-1") orelse return error.MissingMlxMath1Row;
    const r2 = findLiveRow("MLX-MATH-2") orelse return error.MissingMlxMath2Row;
    try std.testing.expectEqual(@as(usize, 0), r1.allow.len);
    try std.testing.expectEqual(@as(usize, 0), r2.allow.len);
    const pair = [_]zc.Row{ r1, r2 };

    const bad_builtins = [_][]const u8{
        "pub fn f(x: f32) f32 { return @sin(x); }\n",
        "pub fn f(x: f32) f32 { return @cos(x); }\n",
        "pub fn f(x: f32) f32 { return @exp(x); }\n",
        "pub fn f(x: f32) f32 { return @log(x); }\n",
        "pub fn f(x: f32) f32 { return @log2(x); }\n",
    };
    for (bad_builtins) |src| {
        try expectCleanParse(a, src);
        var rep = try zc.checkSource(a, "packages/quickmlx/src/linalg.zig", src, &pair, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expect(hasFindingId(&rep, "MLX-MATH-1"));
    }

    const bad_std_math = [_][]const u8{
        "const std = @import(\"std\"); pub fn f(x: f64) f64 { return std.math.pow(f64, 10.0, x); }\n",
        "const std = @import(\"std\"); pub fn f(x: f32) f32 { return std.math.tanh(x); }\n",
        "const std = @import(\"std\"); pub fn f(x: f32, y: f32) f32 { return std.math.hypot(x, y); }\n",
        "const std = @import(\"std\"); pub fn f(x: f32, y: f32) f32 { return std.math.atan2(y, x); }\n",
        "const std = @import(\"std\"); pub fn f(x: f32) f32 { return std.math.log1p(x); }\n",
    };
    for (bad_std_math) |src| {
        try expectCleanParse(a, src);
        var rep = try zc.checkSource(a, "packages/quickmlx/src/linalg.zig", src, &pair, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expect(hasFindingId(&rep, "MLX-MATH-2"));
    }

    // Owner `host_libm.zig` and `std.log.warn` in non-owner files pass cleanly.
    const green_owner =
        \\const std = @import("std");
        \\pub fn f(x: f32) f32 { return @exp(x) + std.math.tanh(x); }
        \\
    ;
    const green_caller =
        \\const std = @import("std");
        \\const host_libm = @import("host_libm.zig");
        \\pub fn f(x: f32) f32 {
        \\    std.log.warn("ok {d}", .{x});
        \\    return host_libm.expF32(x) + host_libm.sinhF32(x);
        \\}
        \\
    ;
    try expectCleanParse(a, green_owner);
    try expectCleanParse(a, green_caller);
    var rep: zc.Report = .{};
    defer rep.deinit(a);
    var st = try zc.rules.RunState.init(a, &pair, NO_ALLOW);
    defer st.deinit(a);
    try zc.rules.checkBytes(a, "packages/quickmlx/src/host_libm.zig", green_owner, &pair, NO_ALLOW, &st, &rep);
    try zc.rules.checkBytes(a, "packages/quickmlx/src/linalg.zig", green_caller, &pair, NO_ALLOW, &st, &rep);
    try st.finalize(a, &pair, NO_ALLOW, &rep);
    try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
}

test "TNS-LOC-1 confines TensorLoc and tensor_loc to packages/quicksilver-core/types.zig outside test blocks" {

    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;

    const a = std.testing.allocator;
    const row = findLiveRow("TNS-LOC-1") orelse return error.MissingTnsLoc1Row;
    try std.testing.expect(!row.include_tests);
    try std.testing.expectEqual(@as(usize, 0), row.allow.len);
    const single = [_]zc.Row{row};

    // Negative fixtures: non-owner files touching TensorLoc or tensor_loc must be rejected.
    const reds = [_]struct { path: []const u8, src: []const u8 }{
        .{ .path = "packages/quicksilver-core/replay.zig", .src = "pub fn bad(t: anytype) void { t.tensor_loc = .none; }\n" },
        .{ .path = "packages/quickmlx/src/mlx.zig", .src = "pub fn bad(loc: TensorLoc) void { _ = loc; }\n" },
        .{ .path = "packages/quickgroup-qwen4/src/controls.zig", .src = "pub fn bad(t: anytype) bool { return t.tensor_loc == .none; }\n" },
    };
    for (reds) |c| {
        try expectCleanParse(a, c.src);
        var rep = try zc.checkSource(a, c.path, c.src, &single, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expect(hasFindingId(&rep, "TNS-LOC-1"));
    }

    // Positive fixtures: packages/quicksilver-core/types.zig and test blocks in other files are allowed.
    const green_owner =
        \\pub const TensorLoc = union(enum) { none };
        \\pub fn ok(t: anytype) TensorLoc { return t.tensor_loc; }
        \\
    ;
    const green_test = "test \"ok\" { var x: TensorLoc = .none; _ = x.tensor_loc; }\n";
    try expectCleanParse(a, green_owner);
    try expectCleanParse(a, green_test);
    var rep: zc.Report = .{};
    defer rep.deinit(a);
    var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
    defer st.deinit(a);
    try zc.rules.checkBytes(a, "packages/quicksilver-core/types.zig", green_owner, &single, NO_ALLOW, &st, &rep);
    try zc.rules.checkBytes(a, "packages/quicksilver-core/replay.zig", green_test, &single, NO_ALLOW, &st, &rep);
    try st.finalize(a, &single, NO_ALLOW, &rep);
    try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
}

test "MLX-BOX-1 confines _tensor_raw, viewBaseTensor, rawBoxFromArr, and raw()/rawConst() to owner decls" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;

    const a = std.testing.allocator;
    const row = findLiveRow("MLX-BOX-1") orelse return error.MissingMlxBox1Row;
    try std.testing.expect(!row.include_tests);
    for (row.allow) |al| {
        const nm = al.name orelse return error.MissingAllowName;
        try std.testing.expect(std.mem.eql(u8, nm, "raw") or std.mem.eql(u8, nm, "rawConst"));
    }
    const single = [_]zc.Row{row};

    // Negative fixtures: non-owner compute ops inside mlx.zig and other files must be rejected.
    const reds = [_]struct { path: []const u8, src: []const u8 }{
        .{ .path = "packages/quickmlx/src/mlx.zig", .src = "pub fn mlx_bad(b: anytype) void { _ = b._tensor_raw; }\n" },
        .{ .path = "packages/quickmlx/src/mlx.zig", .src = "pub fn mlx_bad(b: anytype) void { _ = b.viewBaseTensor(); }\n" },
        .{ .path = "packages/quickmlx/src/mlx.zig", .src = "pub fn mlx_bad(arr: anytype) void { _ = rawBoxFromArr(arr); }\n" },
        .{ .path = "packages/quickmlx/src/mlx.zig", .src = "pub fn mlx_bad(b: anytype) void { _ = b.raw(); }\n" },
        .{ .path = "packages/quickmlx/src/mlx.zig", .src = "pub fn mlx_bad(b: anytype) void { _ = b.rawConst(); }\n" },
        .{ .path = "packages/quickmlx/src/mlx.zig", .src = "pub fn mlx_bad(b: anytype) void { _ = @field(b, \"raw\")(); }\n" },
        .{ .path = "packages/quickmlx/src/mlx.zig", .src = "pub fn mlx_bad(b: anytype) void { _ = @field(b, \"rawConst\")(); }\n" },
        .{ .path = "packages/quicksilver-core/replay.zig", .src = "pub fn bad(b: anytype) void { _ = b._tensor_raw; }\n" },
        .{ .path = "packages/quicksilver-core/replay.zig", .src = "pub fn bad(b: anytype) void { _ = b.raw(); }\n" },
    };
    for (reds) |c| {
        try expectCleanParse(a, c.src);
        var rep = try zc.checkSource(a, c.path, c.src, &single, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expect(hasFindingId(&rep, "MLX-BOX-1"));
    }

    // Positive fixtures: named owner decls in mlx.zig, unrelated `.raw` field/local uses, and test blocks are allowed.
    const green_owner =
        \\pub const ArrayBox = struct {
        \\    _tensor_raw: u8 = 0,
        \\    fn viewBaseTensor(self: *const ArrayBox) u8 { return self._tensor_raw; }
        \\};
        \\pub const LogicalBox = struct {
        \\    inline fn raw(self: *LogicalBox) *LogicalBox { return self; }
        \\    inline fn rawConst(self: *const LogicalBox) *const LogicalBox { return self; }
        \\    fn use(self: *LogicalBox) *const LogicalBox { return self.raw().rawConst(); }
        \\};
        \\fn rawBoxFromArr(x: anytype) @TypeOf(x) { return x; }
        \\fn deviceBoxFromArr(x: anytype) @TypeOf(x) { return rawBoxFromArr(x); }
        \\pub fn mlx_ok_field(buf: anytype) @TypeOf(buf.raw) {
        \\    const raw = buf.raw;
        \\    return raw;
        \\}
        \\
    ;
    const green_test = "test \"ok\" { _ = rawBoxFromArr(0); _ = b.raw(); }\n";
    try expectCleanParse(a, green_owner);
    try expectCleanParse(a, green_test);
    var rep: zc.Report = .{};
    defer rep.deinit(a);
    var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
    defer st.deinit(a);
    try zc.rules.checkBytes(a, "packages/quickmlx/src/mlx.zig", green_owner, &single, NO_ALLOW, &st, &rep);
    try zc.rules.checkBytes(a, "packages/quicksilver-core/replay.zig", green_test, &single, NO_ALLOW, &st, &rep);
    try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
}

test "MLX-FALLBACK-1 rejects silent *_fallback routes and legacy SDPA wrappers in MLX compat" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;

    const a = std.testing.allocator;
    const row = findLiveRow("MLX-FALLBACK-1") orelse return error.MissingMlxFallback1Row;
    try std.testing.expect(!row.include_tests);
    try std.testing.expectEqual(@as(usize, 0), row.allow.len);
    const single = [_]zc.Row{row};

    // Negative fixtures: any new *_fallback route variant/helper or legacy SDPA wrapper in MLX compat must fail.
    const reds = [_]struct { path: []const u8, src: []const u8 }{
        .{ .path = "packages/quickmlx/src/stock_route.zig", .src = "pub const R = enum { fused, custom_fallback };\n" },
        .{ .path = "packages/quickgroup-ops-host/src/mlx_sdpa_stock.zig", .src = "pub const Plan = enum { full_nax, portable_fallback };\n" },
        .{ .path = "packages/quickgroup-ops-host/src/ops.zig", .src = "pub fn sdpaMlxMapWithOpts() u8 { const wide_fallback: u8 = 1; return wide_fallback; }\n" },
        .{ .path = "packages/quickmlx/src/mlx.zig", .src = "fn sdpa() void { _ = sdpaMlxBf16KernelWithOpts(); }\n" },
        .{ .path = "packages/quickmlx/src/mlx.zig", .src = "fn qmm() void { _ = gatherDequantizeSelected(); }\n" },
    };
    for (reds) |c| {
        try expectCleanParse(a, c.src);
        var rep = try zc.checkSource(a, c.path, c.src, &single, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expect(hasFindingId(&rep, "MLX-FALLBACK-1"));
    }

    // Positive fixtures: Stock's own `use_fallback` / `env_fallback` predicates and test blocks pass.
    const green_stock =
        \\pub fn use_fallback() bool { return false; }
        \\pub fn plan(env_fallback: bool) bool { return env_fallback or use_fallback(); }
        \\
    ;
    const green_test = "test \"ok\" { const x = .legacy_fallback; _ = x; }\n";
    try expectCleanParse(a, green_stock);
    try expectCleanParse(a, green_test);
    var rep: zc.Report = .{};
    defer rep.deinit(a);
    var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
    defer st.deinit(a);
    try zc.rules.checkBytes(a, "packages/quickgroup-ops-host/src/mlx_sdpa_stock.zig", green_stock, &single, NO_ALLOW, &st, &rep);
    try zc.rules.checkBytes(a, "packages/quickmlx/src/stock_route.zig", green_test, &single, NO_ALLOW, &st, &rep);
    try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
}

test "live row SDPA-CHOOSER-1 (#1302): only mlx_sdpa_stock.zig owns Stock MLX SDPA routing" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const expectCleanParse = th.expectCleanParse;
    const hasFindingId = th.hasFindingId;
    const findLiveRow = th.findLiveRow;

    const a = std.testing.allocator;
    const row = findLiveRow("SDPA-CHOOSER-1") orelse return error.MissingSdpaChooser1Row;
    try std.testing.expect(!row.include_tests);
    const single = [_]zc.Row{row};

    const reds = [_]struct { path: []const u8, src: []const u8 }{
        .{ .path = "packages/quickgroup-ops-host/src/ops.zig", .src = "pub fn pick() bool { return use_split(); }\n" },
        .{ .path = "packages/quickmlx/src/mlx.zig", .src = "fn pick() u8 { return stockSdpaChoice(); }\n" },
        .{ .path = "packages/quickgroup-ops-host/src/mlx_nax_sdpa.zig", .src = "pub fn pick() bool { return shouldUseSplitNax(); }\n" },
    };
    for (reds) |c| {
        try expectCleanParse(a, c.src);
        var rep = try zc.checkSource(a, c.path, c.src, &single, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expect(hasFindingId(&rep, "SDPA-CHOOSER-1"));
    }

    const green_owner = "pub fn stockSdpaChoice() u8 { return if (use_split()) 1 else 0; }\n";
    try expectCleanParse(a, green_owner);
    var rep: zc.Report = .{};
    defer rep.deinit(a);
    var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
    defer st.deinit(a);
    try zc.rules.checkBytes(a, "packages/quickgroup-ops-host/src/mlx_sdpa_stock.zig", green_owner, &single, NO_ALLOW, &st, &rep);
    try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
}
