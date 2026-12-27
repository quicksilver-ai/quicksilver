// SPDX-License-Identifier: Apache-2.0
//! Host & portable device kernel generator executable (`qs-fusion-gen`) for `quickgroup-fusion`.
//!
//! Usage:
//!   qs-fusion-gen --all <output_dir>
//!   qs-fusion-gen --device-msl <output_dir> <kernel.qkh.hpp...>
//!   qs-fusion-gen <graph_id> <backend> <output_header_path>
//!
//! `--all <output_dir>` walks `ALL_PHASE1_AOT_MATRIX` (joining `fusion`, `nax_int8`, and
//! `nax_bf16` matrices), emits `<root_id>_<endpoint>.hpp` for every root (using
//! `backend.endpointName()`, plus `<horizontal_id>_<endpoint>.hpp` for horizontal graphs),
//! and emits `all_matrix_headers.hpp` plus `QS_FUSION_VERIFY_ALL_MATRIX_ROWS()`.
//! `--device-msl <output_dir> <kernel.qkh.hpp...>` walks `ALL_DEVICE_SMOKE_GRAPHS` and emits
//! self-contained portable device `.metal` sources via `quickgroup_common.assemblePortableUnits`
//! plus build-time `fusion_metal_units.zig`, `fusion_kernels.zig`, and `manifest.tsv`
//! (never committed to git).

const std = @import("std");
const kg_common = @import("quickgroup_common_header");
const fusion = @import("quickgroup_fusion");
const c = fusion.contract;
const tree = fusion.tree;
const params = fusion.params;
const codegen = fusion.codegen;
const graphs = fusion.graphs;
const gen_table = fusion.gen_table;
const nax_int8_graphs = @import("nax_int8_graphs");
const nax_bf16_graphs = @import("nax_bf16_graphs");
const nax_graphs = @import("nax_graphs");
const ops_graphs = @import("ops_graphs");
const kg_ops = @import("quickgroup_ops");
const elem_graphs = @import("elem_graphs");
const llm_graphs = @import("llm_graphs");

const ALL_PHASE1_AOT_MATRIX =
    graphs.PHASE1_AOT_MATRIX ++
    nax_int8_graphs.PHASE1_AOT_MATRIX ++
    nax_bf16_graphs.PHASE1_AOT_MATRIX ++
    nax_graphs.PHASE1_AOT_MATRIX ++
    ops_graphs.PHASE1_AOT_MATRIX ++
    elem_graphs.PHASE1_AOT_MATRIX ++
    llm_graphs.PHASE1_AOT_MATRIX;

const ALL_DEVICE_SMOKE_GRAPHS =
    graphs.DEVICE_SMOKE_GRAPHS ++
    nax_int8_graphs.DEVICE_SMOKE_GRAPHS ++
    nax_bf16_graphs.DEVICE_SMOKE_GRAPHS ++
    nax_graphs.DEVICE_SMOKE_GRAPHS ++
    ops_graphs.DEVICE_SMOKE_GRAPHS ++
    elem_graphs.DEVICE_SMOKE_GRAPHS ++
    llm_graphs.DEVICE_SMOKE_GRAPHS;

/// Comptime-validated static tables walked at runtime by single non-monomorphized emitters.
const AOT_MATRIX_SPECS: []const gen_table.EntrySpec = gen_table.buildEntryTable(&ALL_PHASE1_AOT_MATRIX);
const DEVICE_GRAPH_SPECS: []const gen_table.EntrySpec = gen_table.buildEntryTable(&ALL_DEVICE_SMOKE_GRAPHS);

const FUSION_INC_PREFIX = "fusion/";
const EMBEDDED_MLX_COMPILED_PRELUDE: []const u8 = @embedFile("mlx_compiled_prelude");
const EMBEDDED_MLX_PRELUDE_QUANTIZED: []const u8 = @embedFile("mlx_prelude_quantized");
const EMBEDDED_MLX_PRELUDE_QUANTIZED_NAX: []const u8 = @embedFile("mlx_prelude_quantized_nax");

fn embeddedMlxPrelude(prelude: fusion.mlx_references.Prelude) kg_common.PortableUnit {
    return .{
        .name = prelude.unitName(),
        .source = switch (prelude) {
            .compiled => EMBEDDED_MLX_COMPILED_PRELUDE,
            .quantized => EMBEDDED_MLX_PRELUDE_QUANTIZED,
            .quantized_nax => EMBEDDED_MLX_PRELUDE_QUANTIZED_NAX,
        },
    };
}

fn emitHeaderForRoot(
    allocator: std.mem.Allocator,
    io: std.Io,
    cwd: std.Io.Dir,
    out_dir_path: []const u8,
    uw: *std.Io.Writer,
    root: tree.Root,
    abi: params.RootAbiLayout,
    order: c.MathOrder,
    backend: c.BackendKind,
) !void {
    const hdr = try codegen.emitRootHeader(allocator, root, abi, order, backend);
    defer allocator.free(hdr);

    const fname = try std.fmt.allocPrint(allocator, "{s}_{s}.hpp", .{
        root.id(),
        backend.endpointName(),
    });
    defer allocator.free(fname);

    const full_path = try std.fs.path.join(allocator, &.{ out_dir_path, fname });
    defer allocator.free(full_path);

    try cwd.writeFile(io, .{ .sub_path = full_path, .data = hdr });
    try uw.print("#include \"{s}\"\n", .{fname});
}

fn emitVerifyExprForRoot(
    uw: *std.Io.Writer,
    root: tree.Root,
    backend: c.BackendKind,
    first: *bool,
) !void {
    const be_name = backend.endpointName();
    if (!first.*) try uw.writeAll(" && \\\n");
    first.* = false;
    try uw.print("    (qs_gen__{s}__{s}::Binding::VerifyHooks<void>::ok && ((void)&qs_gen__{s}__{s}::verify_row_abi, true))", .{
        root.id(),
        be_name,
        root.id(),
        be_name,
    });
}

fn emitByIdAndBackend(
    allocator: std.mem.Allocator,
    graph_id: []const u8,
    backend: c.BackendKind,
) ![]u8 {
    for (AOT_MATRIX_SPECS) |spec| {
        switch (spec) {
            .root => |rs| {
                if (rs.backend == backend and std.mem.eql(u8, graph_id, rs.root.id())) {
                    return codegen.emitRootHeader(allocator, rs.root, rs.abi, rs.order, rs.backend);
                }
            },
            .horizontal => |hs| {
                if (hs.backend != backend) continue;
                if (std.mem.eql(u8, graph_id, hs.horizontal.id)) {
                    return codegen.emitHorizontalHeaderBody(allocator, hs.horizontal, hs.abi, hs.order, hs.backend, true);
                }
                for (hs.horizontal.branches, hs.branch_abis) |br, br_abi| {
                    if (std.mem.eql(u8, graph_id, br.root.id())) {
                        return codegen.emitRootHeader(allocator, br.root, br_abi, hs.order, hs.backend);
                    }
                }
            },
        }
    }
    return error.UnknownGraphBackendPair;
}

fn emitAllMatrixHeaders(
    allocator: std.mem.Allocator,
    io: std.Io,
    out_dir_path: []const u8,
) !void {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, out_dir_path);

    var umbrella: std.Io.Writer.Allocating = .init(allocator);
    defer umbrella.deinit();
    const uw = &umbrella.writer;

    try uw.writeAll("// SPDX-License-Identifier: Apache-2.0\n");
    try uw.writeAll("// AUTO-GENERATED umbrella header for EVERY row of ALL_PHASE1_AOT_MATRIX.\n");
    try uw.writeAll("#pragma once\n");
    try uw.writeAll("#ifndef QS_HOST_ABI_CHECK\n#error \"Generated fusion ABI umbrella header is host-check only; define QS_HOST_ABI_CHECK\"\n#endif\n");
    try uw.writeAll("#include \"qs_kernel.h\"\n");
    try uw.writeAll("#include \"qs_rope_math.h\"\n");
    try uw.writeAll(kg_ops.ops_abi.OPS_CONSTS_HEADER);
    try uw.writeAll("\n");

    for (AOT_MATRIX_SPECS) |spec| {
        switch (spec) {
            .root => |rs| try emitHeaderForRoot(allocator, io, cwd, out_dir_path, uw, rs.root, rs.abi, rs.order, rs.backend),
            .horizontal => |hs| {
                for (hs.horizontal.branches, hs.branch_abis) |br, br_abi| {
                    try emitHeaderForRoot(allocator, io, cwd, out_dir_path, uw, br.root, br_abi, hs.order, hs.backend);
                }
                const hhdr = try codegen.emitHorizontalHeaderBody(allocator, hs.horizontal, hs.abi, hs.order, hs.backend, true);
                defer allocator.free(hhdr);
                const hfname = try std.fmt.allocPrint(allocator, "{s}_{s}.hpp", .{ hs.horizontal.id, hs.backend.endpointName() });
                defer allocator.free(hfname);
                const hfull = try std.fs.path.join(allocator, &.{ out_dir_path, hfname });
                defer allocator.free(hfull);
                try cwd.writeFile(io, .{ .sub_path = hfull, .data = hhdr });
                try uw.print("#include \"{s}\"\n", .{hfname});
            },
        }
    }

    try uw.writeAll("\n// Instantiates CheckSig AND per-row ABI/const/slot/scalar verifiers for EVERY matrix row.\n");
    try uw.writeAll("#define QS_FUSION_VERIFY_ALL_MATRIX_ROWS() ( \\\n");
    var first = true;
    for (AOT_MATRIX_SPECS) |spec| {
        switch (spec) {
            .root => |rs| try emitVerifyExprForRoot(uw, rs.root, rs.backend, &first),
            .horizontal => |hs| {
                for (hs.horizontal.branches) |br| {
                    try emitVerifyExprForRoot(uw, br.root, hs.backend, &first);
                }
            },
        }
    }
    try uw.writeAll(" \\\n)\n");

    const umbrella_path = try std.fs.path.join(allocator, &.{ out_dir_path, "all_matrix_headers.hpp" });
    defer allocator.free(umbrella_path);
    try cwd.writeFile(io, .{ .sub_path = umbrella_path, .data = umbrella.written() });
}

const GeneratedFile = struct {
    fname: []u8,
    data: []u8,
};

const KernelModuleEntry = struct {
    rid: []const u8,
    be_name: []const u8,
    flat_fname: []const u8,
    math_order: c.MathOrder,
    group: c.KernelGroup,
    math_modes: MathModeMask,
    has_params: bool,
    is_metal4: bool,
    buffers: []const params.BufferBinding = &.{},
    param_fields: []const params.ParamFieldLayout = &.{},
    params_buffer_index: ?u32 = null,
};

/// Single-owner fail-closed allowlist of `mlx_*`-reachable native graph IDs permitted to
/// precompile in `.mlx_stock` mode. Arbitrary fused graphs requesting `.mlx_stock` fail closed.
const MLX_STOCK_ALLOWLIST = [_][]const u8{
    "ops_bf16_gemm_nt",
    "ops_bf16_gemm_nt_bm8",
    "ops_bf16_gemm_nt_small_n_bm8",
    "ops_bf16_gemm_nn",
    "ops_bf16_gemm_nn_bm8",
    "ops_bf16_gemm_nn_small_n_bm8",
    "ops_bf16_gemv_n1",
    "ops_q4_g64_gemm_bf16",
    "ops_q4_g64_gemm_bm4_bf16",
    "ops_q4_g64_gemm_bm8_bf16",
    "ops_q2_g64_gemm_bm4_bf16",
    "ops_q2_g64_gemm_bm8_bf16",
    "ops_bf16_gemm_nn_tiled",
    "nax_bf16_gemm_nt_nax",
    "nax_bf16_gemm_nn_nax",
    "nax_q4_g64_gemm_nax_bf16",
    "nax_q4_g64_gemm_nax_smallm_bf16",
    "nax_q4_g64_mlx_qmv_nax_bf16",
    "nax_q4_g64_mlx_qmv_nax_m8_bf16",
    "ops_rms_norm_bf16",
    "ops_rms_norm_mlx_bf16",
    "ops_rms_norm_f16",
    "ops_rms_norm_mlx_f16",
    "ops_rms_norm_f32",
    "ops_rms_norm_mlx_f32",
    "ops_rope_bf16",
    "ops_rope_f32",
    "ops_rope_dynamic_bf16",
    "ops_rope_dynamic_f32",
    "ops_rope_mlx_bf16",
    "ops_rope_mlx_f32",
    "ops_rope_dynamic_mlx_bf16",
    "ops_rope_dynamic_mlx_f32",
    "ops_reduce_axis_small_bf16",
    "ops_reduce_axis_small_minmax_bf16",
    "ops_reduce_axis_small_bf16_to_f32",
    "ops_reduce_axis_small_f32",
    "ops_reduce_axis_small_i32",
    "ops_reduce_axis_bf16",
    "ops_reduce_axis_minmax_bf16",
    "ops_reduce_axis_bf16_to_f32",
    "ops_reduce_axis_f32",
    "ops_reduce_axis_i32",
    "ops_softmax_axis_small_bf16",
    "ops_softmax_axis_small_bf16_to_f32",
    "ops_softmax_axis_small_f32",
    "ops_softmax_axis_bf16",
    "ops_softmax_axis_bf16_to_f32",
    "ops_softmax_axis_f32",
    "elem_gather_mm_bf16",
    "elem_gather_qmm_affine_bf16",
};

const ROPE_MATH_REQUIRE_MARKER = "// QS_REQUIRES: qs_rope_math.h";
const OPS_ABI_CONSTS_REQUIRE_MARKER = "// QS_REQUIRES: qs_ops_abi.h";

fn isMlxStockAllowlisted(rid: []const u8, allowlist: []const []const u8) bool {
    for (allowlist) |allowed| {
        if (std.mem.eql(u8, allowed, rid)) return true;
    }
    return false;
}

fn zigTypeForScalarRole(role: c.OperandRole) ![]const u8 {
    return switch (role) {
        .scalar_u32 => "u32",
        .scalar_i32 => "i32",
        .scalar_f32 => "f32",
        else => error.UnsupportedScalarOperandRole,
    };
}

const ManifestUnitEntry = struct {
    path: []const u8,
    rid: []const u8,
    backends: c.BackendMask,
    metal_std: []const u8,
    math_modes: MathModeMask,
};

const ManifestHeaderEntry = struct {
    path: []u8,
    graphs: std.ArrayList([]const u8) = .empty,
    backends: c.BackendMask,
    is_metal4: bool,
    math_modes: MathModeMask,

    fn deinit(self: *ManifestHeaderEntry, allocator: std.mem.Allocator) void {
        allocator.free(self.path);
        self.graphs.deinit(allocator);
    }
};

const MathModeMask = struct {
    fast: bool = false,
    precise: bool = false,
    mlx_safe: bool = false,
    mlx_stock: bool = false,

    const ModeResolveError = error{
        UnsupportedFusionMathMode,
        EmptyMathModeMask,
        DuplicateMathMode,
    };

    fn fromMode(mode: c.MathMode, unit_name: []const u8) ModeResolveError!MathModeMask {
        return fromModesWithAllowlist(&.{mode}, unit_name, &MLX_STOCK_ALLOWLIST);
    }

    fn fromModesWithAllowlist(
        modes: []const c.MathMode,
        unit_name: []const u8,
        allowlist: []const []const u8,
    ) ModeResolveError!MathModeMask {
        if (modes.len == 0) return error.EmptyMathModeMask;
        var mask: MathModeMask = .{};
        for (modes) |mode| {
            switch (mode) {
                .fast => {
                    if (mask.fast) return error.DuplicateMathMode;
                    mask.fast = true;
                },
                .precise => {
                    if (mask.precise) return error.DuplicateMathMode;
                    mask.precise = true;
                },
                .mlx_safe => {
                    if (mask.mlx_safe) return error.DuplicateMathMode;
                    mask.mlx_safe = true;
                },
                .mlx_stock => {
                    if (!isMlxStockAllowlisted(unit_name, allowlist)) {
                        std.debug.print("fusion-gen: unsupported math mode '{s}' (not allowlisted) for unit '{s}'\n", .{ mode.name(), unit_name });
                        return error.UnsupportedFusionMathMode;
                    }
                    if (mask.mlx_stock) return error.DuplicateMathMode;
                    mask.mlx_stock = true;
                },
            }
        }
        return mask;
    }

    fn resolveForUnit(
        rid: []const u8,
        order: c.MathOrder,
        group: c.KernelGroup,
        explicit_modes: ?[]const c.MathMode,
        allowlist: []const []const u8,
    ) ModeResolveError!MathModeMask {
        if (explicit_modes) |modes| {
            return fromModesWithAllowlist(modes, rid, allowlist);
        }
        const default_mode = c.pipelineMathMode(order, group);
        return fromModesWithAllowlist(&.{default_mode}, rid, allowlist);
    }

    fn unionWith(a: MathModeMask, b: MathModeMask) MathModeMask {
        return .{
            .fast = a.fast or b.fast,
            .precise = a.precise or b.precise,
            .mlx_safe = a.mlx_safe or b.mlx_safe,
            .mlx_stock = a.mlx_stock or b.mlx_stock,
        };
    }
};

fn graphBackendMask(comptime graph: tree.Graph) c.BackendMask {
    return gen_table.graphBackendMask(graph);
}

fn unionBackendMask(a: c.BackendMask, b: c.BackendMask) c.BackendMask {
    return .{
        .metal = a.metal or b.metal,
        .cuda = a.cuda or b.cuda,
        .hip = a.hip or b.hip,
        .rdna4_hsa = a.rdna4_hsa or b.rdna4_hsa,
    };
}

fn writeBackendList(w: *std.Io.Writer, mask: c.BackendMask) !void {
    var first = true;
    inline for (.{
        .{ .ok = mask.metal, .name = "metal" },
        .{ .ok = mask.cuda, .name = "cuda" },
        .{ .ok = mask.hip, .name = "hip" },
        .{ .ok = mask.rdna4_hsa, .name = "rdna4_hsa" },
    }) |item| {
        if (item.ok) {
            if (!first) try w.writeByte(',');
            try w.writeAll(item.name);
            first = false;
        }
    }
}

fn writeMathModeList(w: *std.Io.Writer, mask: MathModeMask) !void {
    var first = true;
    inline for (.{
        .{ .ok = mask.fast, .name = "fast" },
        .{ .ok = mask.precise, .name = "precise" },
        .{ .ok = mask.mlx_safe, .name = "mlx_safe" },
        .{ .ok = mask.mlx_stock, .name = "mlx_stock" },
    }) |item| {
        if (item.ok) {
            if (!first) try w.writeByte(',');
            try w.writeAll(item.name);
            first = false;
        }
    }
    if (first) return error.EmptyMathModeMask;
}

fn writeZigMathModeSlice(w: *std.Io.Writer, mask: MathModeMask) !void {
    try w.writeAll("&.{");
    var first = true;
    inline for (.{
        .{ .ok = mask.fast, .name = ".fast" },
        .{ .ok = mask.precise, .name = ".precise" },
        .{ .ok = mask.mlx_safe, .name = ".mlx_safe" },
        .{ .ok = mask.mlx_stock, .name = ".mlx_stock" },
    }) |item| {
        if (item.ok) {
            if (!first) try w.writeAll(", ");
            try w.writeAll(item.name);
            first = false;
        }
    }
    if (first) return error.EmptyMathModeMask;
    try w.writeByte('}');
}

fn recordHeaderManifest(
    allocator: std.mem.Allocator,
    headers: *std.ArrayList(ManifestHeaderEntry),
    hdr_name: []const u8,
    rid: []const u8,
    backends: c.BackendMask,
    is_metal4: bool,
    math_modes: MathModeMask,
) !void {
    const rel = if (std.mem.startsWith(u8, hdr_name, FUSION_INC_PREFIX))
        hdr_name[FUSION_INC_PREFIX.len..]
    else
        hdr_name;
    for (headers.items) |*existing| {
        if (std.mem.eql(u8, existing.path, rel)) {
            existing.backends = unionBackendMask(existing.backends, backends);
            existing.is_metal4 = existing.is_metal4 or is_metal4;
            existing.math_modes = existing.math_modes.unionWith(math_modes);
            for (existing.graphs.items) |g| {
                if (std.mem.eql(u8, g, rid)) return;
            }
            try existing.graphs.append(allocator, rid);
            return;
        }
    }
    var entry: ManifestHeaderEntry = .{
        .path = try allocator.dupe(u8, rel),
        .backends = backends,
        .is_metal4 = is_metal4,
        .math_modes = math_modes,
    };
    errdefer entry.deinit(allocator);
    try entry.graphs.append(allocator, rid);
    try headers.append(allocator, entry);
}

fn emitManifestTsv(
    allocator: std.mem.Allocator,
    units: []const ManifestUnitEntry,
    headers: []const ManifestHeaderEntry,
) ![]u8 {
    var buf: std.Io.Writer.Allocating = .init(allocator);
    defer buf.deinit();
    const w = &buf.writer;
    try w.writeAll("kind\tpath\tgraphs\tbackends\tmetal_std\tmath_modes\n");
    for (units) |u| {
        try w.print("unit\t{s}\t{s}\t", .{ u.path, u.rid });
        try writeBackendList(w, u.backends);
        try w.print("\t{s}\t", .{u.metal_std});
        try writeMathModeList(w, u.math_modes);
        try w.writeByte('\n');
    }
    for (headers) |h| {
        try w.print("header\t{s}\t", .{h.path});
        for (h.graphs.items, 0..) |g, gi| {
            if (gi > 0) try w.writeByte(',');
            try w.writeAll(g);
        }
        try w.writeByte('\t');
        try writeBackendList(w, h.backends);
        try w.print("\t{s}\t", .{if (h.is_metal4) "metal4.0" else "metal3.2"});
        try writeMathModeList(w, h.math_modes);
        try w.writeByte('\n');
    }
    return allocator.dupe(u8, buf.written());
}

fn writeHostParamsStruct(
    w: *std.Io.Writer,
    comptime name: []const u8,
    comptime root: tree.Root,
) !void {
    const HostT = params.HostParamsType(root);
    const info = @typeInfo(HostT).@"struct";
    try w.print("pub const {s} = extern struct {{\n", .{name});
    try w.writeAll("    pub const qs_kernel_abi: op_contract.ParamsTag = .generated;\n");
    inline for (info.field_names, info.field_types) |fname, ftype| {
        try w.print("    {s}: {s},\n", .{ fname, @typeName(ftype) });
    }
    try w.writeAll("};\n\n");
}

fn emitFusionMetalUnitsModule(
    allocator: std.mem.Allocator,
    entries: []const KernelModuleEntry,
) ![]u8 {
    var zig_mod: std.Io.Writer.Allocating = .init(allocator);
    defer zig_mod.deinit();
    const zw = &zig_mod.writer;
    try zw.writeAll("// SPDX-License-Identifier: Apache-2.0\n");
    try zw.writeAll("// AUTO-GENERATED build-time table of generated Metal fusion units (never committed).\n");
    try zw.writeAll("// Consumed by `src/metal_units.zig` so AOT precompilation and runtime use one single list (#851).\n\n");
    var has_any_params = false;
    for (entries) |entry| {
        if (std.mem.eql(u8, entry.be_name, "metal") and entry.params_buffer_index != null) {
            has_any_params = true;
            break;
        }
    }
    try zw.writeAll("const op_contract = @import(\"op_contract\");\n\n");
    try zw.writeAll("pub const MathMode = enum { fast, precise, mlx_safe, mlx_stock };\n");
    try zw.writeAll("pub const MetalStd = enum { metal3_2, metal4_0 };\n");
    try zw.writeAll("pub const BufferSlot = struct {\n");
    try zw.writeAll("    name: []const u8,\n");
    try zw.writeAll("    index: u32,\n");
    try zw.writeAll("};\n\n");
    // Build-generated launch parameter structs derived from single-owner KGDAG HostParamsType (#519).
    const mc = fusion.mlx_compiled_graphs;
    const mg = fusion.mlx_graphs;
    try writeHostParamsStruct(zw, "MlxElemContigParams", mc.graph_mlx_u1_silu_v_bf16.single);
    try writeHostParamsStruct(zw, "MlxSwigluOaiContigParams", mc.graph_mlx_b2_swiglu_oai_vv_bf16.single);
    try writeHostParamsStruct(zw, "MlxGdnGParams", mc.graph_mlx_gdn_g_bf16_bf16.single);
    try writeHostParamsStruct(zw, "MlxStrided1Params", mc.graph_mlx_u1_silu_g_bf16.single);
    try writeHostParamsStruct(zw, "MlxStrided2Params", mc.graph_mlx_b2_swiglu_g_bf16.single);
    try writeHostParamsStruct(zw, "MlxSwigluOaiStridedParams", mc.graph_mlx_b2_swiglu_oai_g_bf16.single);
    try writeHostParamsStruct(zw, "OpsMatmulParams", ops_graphs.graph_ops_bf16_gemm_nt.single);
    try writeHostParamsStruct(zw, "MlxQ4SwigluNaxParams", mg.graph_q4_swiglu_nax_bf16.single);
    try writeHostParamsStruct(zw, "MlxQ4SwigluQmvParams", mg.graph_q4_swiglu_qmv_bf16.single);
    try writeHostParamsStruct(zw, "OpsRmsNormParams", ops_graphs.graph_ops_rms_norm_bf16.single);
    try writeHostParamsStruct(zw, "OpsRopeStaticParams", ops_graphs.graph_ops_rope_bf16.single);
    try writeHostParamsStruct(zw, "OpsRopeDynamicParams", ops_graphs.graph_ops_rope_dynamic_bf16.single);
    try writeHostParamsStruct(zw, "OpsReduceParams", ops_graphs.graph_ops_reduce_axis_small_bf16.single);
    try writeHostParamsStruct(zw, "ElemGatherMmParams", elem_graphs.graph_elem_gather_mm_bf16.single);
    try writeHostParamsStruct(zw, "ElemGatherQmmAffineParams", elem_graphs.graph_elem_gather_qmm_affine_bf16.single);
    try writeHostParamsStruct(zw, "LlmArgmaxParams", llm_graphs.graph_llm_greedy_argmax_bf16.single);
    try writeHostParamsStruct(zw, "LlmGdnStepParams", llm_graphs.graph_llm_gdn_step_bf16.single);
    try writeHostParamsStruct(zw, "LlmCombineParams", llm_graphs.graph_llm_combine_bf16.single);
    try writeHostParamsStruct(zw, "LlmPagedAppendParams", llm_graphs.graph_llm_paged_kv_append_bf16.single);
    try writeHostParamsStruct(zw, "LlmKvCowCopyParams", llm_graphs.graph_llm_kv_cow_copy_bf16.single);
    try writeHostParamsStruct(zw, "LlmGateUpParams", llm_graphs.graph_llm_fused_gate_up_bf16.single);
    try writeHostParamsStruct(zw, "LlmMoeRouteF32Params", llm_graphs.graph_llm_moe_route_topk_bf16.single);
    try writeHostParamsStruct(zw, "LlmMoeRouteBf16Params", llm_graphs.graph_llm_moe_route_topk_bf16_out_bf16.single);
    try writeHostParamsStruct(zw, "LlmRopePagedKvParams", llm_graphs.graph_llm_rope_paged_kv_bf16.single);
    try writeHostParamsStruct(zw, "LlmRopePositionsParams", llm_graphs.graph_llm_rope_positions_bf16.single);
    try writeHostParamsStruct(zw, "LlmPagedGqaAttnParams", llm_graphs.graph_llm_paged_gqa_attn_bf16.single);
    try writeHostParamsStruct(zw, "LlmDenseGqaAttnParams", llm_graphs.graph_llm_dense_gqa_attn_bf16.single);
    try writeHostParamsStruct(zw, "LlmRmsNormResidualParams", llm_graphs.graph_llm_rmsnorm_residual_bf16.single);
    try zw.writeAll("pub const UnitSpec = struct {\n");
    try zw.writeAll("    name: []const u8,\n");
    try zw.writeAll("    fn_name: [:0]const u8,\n");
    try zw.writeAll("    source: []const u8,\n");
    try zw.writeAll("    modes: []const MathMode,\n");
    try zw.writeAll("    metal_std: MetalStd,\n");
    try zw.writeAll("    buffers: []const BufferSlot = &.{},\n");
    try zw.writeAll("    params_buffer_index: ?u32 = null,\n");
    try zw.writeAll("};\n\n");
    try zw.writeAll("pub const units = [_]UnitSpec{\n");
    for (entries) |entry| {
        if (!std.mem.eql(u8, entry.be_name, "metal")) continue;
        const std_tag: []const u8 = if (entry.is_metal4) "metal4_0" else "metal3_2";
        try zw.print(
            "    .{{\n" ++
                "        .name = \"{s}\",\n" ++
                "        .fn_name = \"qs_fus__{s}\",\n" ++
                "        .source = @embedFile(\"{s}\"),\n" ++
                "        .modes = ",
            .{ entry.flat_fname, entry.rid, entry.flat_fname },
        );
        try writeZigMathModeSlice(zw, entry.math_modes);
        try zw.print(
            ",\n" ++
                "        .metal_std = .{s},\n",
            .{std_tag},
        );
        if (entry.buffers.len > 0) {
            try zw.writeAll("        .buffers = &.{\n");
            for (entry.buffers) |bs| {
                try zw.print("            .{{ .name = \"{s}\", .index = {d} }},\n", .{ bs.name, bs.index });
            }
            try zw.writeAll("        },\n");
        }
        if (entry.params_buffer_index) |pi| {
            try zw.print("        .params_buffer_index = {d},\n", .{pi});
        }
        try zw.writeAll("    },\n");
    }
    try zw.writeAll("};\n\n");
    if (has_any_params) {
        try zw.writeAll("fn strEql(comptime a: []const u8, comptime b: []const u8) bool {\n");
        try zw.writeAll("    if (a.len != b.len) return false;\n");
        try zw.writeAll("    for (a, b) |ca, cb| {\n");
        try zw.writeAll("        if (ca != cb) return false;\n");
        try zw.writeAll("    }\n");
        try zw.writeAll("    return true;\n");
        try zw.writeAll("}\n\n");
    }
    try zw.writeAll("pub fn ParamsType(comptime unit_name: []const u8) type {\n");
    for (entries) |entry| {
        if (!std.mem.eql(u8, entry.be_name, "metal")) continue;
        if (entry.params_buffer_index == null) continue;
        try zw.print("    if (comptime strEql(unit_name, \"{s}\")) return extern struct {{\n", .{entry.flat_fname});
        try zw.writeAll("        pub const qs_kernel_abi: op_contract.ParamsTag = .generated;\n");
        if (entry.param_fields.len == 0) {
            try zw.writeAll("        qs__empty: u32,\n");
        } else {
            for (entry.param_fields) |pf| {
                try zw.print("        {s}: {s},\n", .{ pf.name, try zigTypeForScalarRole(pf.role) });
            }
        }
        try zw.writeAll("    };\n");
    }
    try zw.writeAll("    @compileError(\"no generated fusion Params struct for unit '\" ++ unit_name ++ \"'\");\n");
    try zw.writeAll("}\n");
    return allocator.dupe(u8, zig_mod.written());
}

fn emitFusionKernelsModule(
    allocator: std.mem.Allocator,
    entries: []const KernelModuleEntry,
) ![]u8 {
    var zig_mod: std.Io.Writer.Allocating = .init(allocator);
    defer zig_mod.deinit();
    const zw = &zig_mod.writer;
    try zw.writeAll("// SPDX-License-Identifier: Apache-2.0\n");
    try zw.writeAll("// AUTO-GENERATED build-time module of assembled portable fusion kernels (never committed).\n\n");
    try zw.writeAll("const fusion = @import(\"quickgroup_fusion\");\n");
    try zw.writeAll("const fusion_metal_units = @import(\"quickgroup_fusion_msl\");\n\n");
    try zw.writeAll("pub const metal_units = fusion_metal_units.units;\n\n");
    var metal_idx: usize = 0;
    for (entries) |entry| {
        if (std.mem.eql(u8, entry.be_name, "metal")) {
            try zw.print("pub const {s}_{s}_msl: []const u8 = fusion_metal_units.units[{d}].source;\n", .{ entry.rid, entry.be_name, metal_idx });
            metal_idx += 1;
        } else {
            try zw.print("pub const {s}_{s}_msl: []const u8 = @embedFile(\"{s}\");\n", .{ entry.rid, entry.be_name, entry.flat_fname });
        }
        try zw.print("pub const {s}_{s}_fn: [:0]const u8 = \"qs_fus__{s}\";\n", .{ entry.rid, entry.be_name, entry.rid });
        try zw.print("pub const {s}_{s}_math_order: fusion.contract.MathOrder = .{s};\n", .{ entry.rid, entry.be_name, @tagName(entry.math_order) });
        try zw.print("pub const {s}_{s}_group: fusion.contract.KernelGroup = .{s};\n", .{ entry.rid, entry.be_name, @tagName(entry.group) });
        try zw.print("pub const {s}_{s}_math_mode: fusion.contract.MathMode = fusion.contract.pipelineMathMode(.{s}, .{s});\n", .{ entry.rid, entry.be_name, @tagName(entry.math_order), @tagName(entry.group) });
        try zw.print("pub const {s}_{s}_has_params: bool = {};\n", .{ entry.rid, entry.be_name, entry.has_params });
    }
    return allocator.dupe(u8, zig_mod.written());
}

/// Derive the `<pkg>/<rel_under_kernels>` include name from a disk path such as
/// `packages/groups/<pkg>/kernels/<file>.qkh.hpp` or
/// `packages/groups/<pkg>/kernels/<sublane>/<file>.qkh.hpp`, falling back to
/// `fusion/<basename>` when no `packages/groups/<pkg>/` prefix is present.
/// In AOT `manifest.tsv`, `<pkg>/<rel>` resolves under `packages/groups/<pkg>/kernels/`.
pub fn unitIncludeName(allocator: std.mem.Allocator, full_path: []const u8) ![]u8 {
    const base = std.fs.path.basename(full_path);
    const marker = "packages/groups/";
    if (std.mem.lastIndexOf(u8, full_path, marker)) |pos| {
        const rest = full_path[pos + marker.len ..];
        if (std.mem.indexOfScalar(u8, rest, '/')) |slash| {
            const pkg = rest[0..slash];
            if (pkg.len > 0) {
                const after_pkg = rest[slash + 1 ..];
                if (std.mem.startsWith(u8, after_pkg, "kernels/")) {
                    const rel = after_pkg["kernels/".len..];
                    if (rel.len > 0) {
                        return std.fmt.allocPrint(allocator, "{s}/{s}", .{ pkg, rel });
                    }
                }
                return std.fmt.allocPrint(allocator, "{s}/{s}", .{ pkg, base });
            }
        }
    }
    return std.fmt.allocPrint(allocator, "{s}{s}", .{ FUSION_INC_PREFIX, base });
}

fn loadFusionKernelFiles(
    allocator: std.mem.Allocator,
    io: std.Io,
    kernel_paths: []const []const u8,
) ![]kg_common.PortableUnit {
    var list: std.ArrayList(kg_common.PortableUnit) = .empty;
    errdefer {
        for (list.items) |unit| {
            allocator.free(unit.name);
            allocator.free(unit.source);
        }
        list.deinit(allocator);
    }

    for (kernel_paths) |full| {
        const unit_name = try unitIncludeName(allocator, full);
        errdefer allocator.free(unit_name);
        for (list.items) |prev| {
            if (std.mem.eql(u8, prev.name, unit_name)) return error.DuplicateKernelFile;
        }
        const src = try std.Io.Dir.cwd().readFileAlloc(io, full, allocator, .limited(4 * 1024 * 1024));
        errdefer allocator.free(src);
        try list.append(allocator, .{ .name = unit_name, .source = src });
    }
    return list.toOwnedSlice(allocator);
}

fn lookupDiskUnit(disk_units: []const kg_common.PortableUnit, name: []const u8) ?kg_common.PortableUnit {
    for (disk_units) |unit| {
        if (std.mem.eql(u8, unit.name, name)) return unit;
    }
    return null;
}

fn emitDeviceRootMsl(
    allocator: std.mem.Allocator,
    disk_units: []const kg_common.PortableUnit,
    outputs: *std.ArrayList(GeneratedFile),
    mod_entries: *std.ArrayList(KernelModuleEntry),
    manifest_units: *std.ArrayList(ManifestUnitEntry),
    manifest_headers: *std.ArrayList(ManifestHeaderEntry),
    spec: gen_table.RootSpec,
) !void {
    const root = spec.root;
    const avail_backends = spec.avail_backends;
    const order = spec.order;
    const backend = spec.backend;
    const group = spec.group;
    const abi = spec.abi;
    const is_metal4 = spec.is_metal4;
    const rid = root.id();
    const be_name = backend.endpointName();
    const metal_std: []const u8 = if (is_metal4) "metal4.0" else "metal3.2";
    const math_modes = try MathModeMask.resolveForUnit(rid, order, group, spec.modes, &MLX_STOCK_ALLOWLIST);

    const abi_hdr_name = try std.fmt.allocPrint(allocator, "{s}_{s}.hpp", .{ rid, be_name });
    defer allocator.free(abi_hdr_name);

    const dev_qk_name = try std.fmt.allocPrint(allocator, "{s}_{s}.qk.hpp", .{ rid, be_name });
    defer allocator.free(dev_qk_name);

    const abi_body = try codegen.emitRootHeaderBody(allocator, root, abi, order, backend);
    defer allocator.free(abi_body);

    const req_headers = try codegen.collectUniqueHeaders(allocator, root);
    defer allocator.free(req_headers);

    const dev_body = try codegen.emitDeviceKernelBody(allocator, root, abi, order, backend);
    defer allocator.free(dev_body);

    var needs_rope_math = false;
    var needs_ops_abi_consts = false;
    for (req_headers) |hdr_name| {
        const disk_unit = lookupDiskUnit(disk_units, hdr_name) orelse return error.MissingKernelHeader;
        if (std.mem.indexOf(u8, disk_unit.source, ROPE_MATH_REQUIRE_MARKER) != null) {
            needs_rope_math = true;
        }
        if (std.mem.indexOf(u8, disk_unit.source, OPS_ABI_CONSTS_REQUIRE_MARKER) != null) {
            needs_ops_abi_consts = true;
        }
    }

    var units: std.ArrayList(kg_common.PortableUnit) = .empty;
    defer units.deinit(allocator);
    if (fusion.mlx_references.find(rid)) |ref| {
        try units.append(allocator, lookupDiskUnit(disk_units, ref.prelude.unitName()) orelse embeddedMlxPrelude(ref.prelude));
    }
    try units.append(allocator, .{ .name = "qs_kernel.h", .source = kg_common.QS_KERNEL_HEADER });
    if (needs_rope_math) {
        try units.append(allocator, .{ .name = "qs_rope_math.h", .source = kg_common.QS_ROPE_MATH_HEADER });
    }
    if (needs_ops_abi_consts) {
        try units.append(allocator, .{ .name = "qs_ops_abi_consts.h", .source = kg_ops.ops_abi.OPS_CONSTS_HEADER });
    }
    try units.append(allocator, .{ .name = abi_hdr_name, .source = abi_body });
    for (req_headers) |hdr_name| {
        const disk_unit = lookupDiskUnit(disk_units, hdr_name) orelse return error.MissingKernelHeader;
        try units.append(allocator, disk_unit);
        try recordHeaderManifest(allocator, manifest_headers, hdr_name, rid, avail_backends, is_metal4, math_modes);
    }
    try units.append(allocator, .{ .name = dev_qk_name, .source = dev_body });

    const flat_src = try kg_common.assemblePortableUnits(allocator, units.items);
    errdefer allocator.free(flat_src);

    const flat_fname = try std.fmt.allocPrint(allocator, "{s}_{s}.metal", .{ rid, be_name });
    errdefer allocator.free(flat_fname);

    try outputs.ensureUnusedCapacity(allocator, 1);
    try mod_entries.ensureUnusedCapacity(allocator, 1);
    try manifest_units.ensureUnusedCapacity(allocator, 1);

    outputs.appendAssumeCapacity(.{ .fname = flat_fname, .data = flat_src });
    mod_entries.appendAssumeCapacity(.{
        .rid = rid,
        .be_name = be_name,
        .flat_fname = flat_fname,
        .math_order = order,
        .group = group,
        .math_modes = math_modes,
        .has_params = abi.hasParamsBinding(),
        .is_metal4 = is_metal4,
        .buffers = abi.buffers,
        .param_fields = abi.param_fields,
        .params_buffer_index = if (abi.hasParamsBinding()) abi.params_buffer_index else null,
    });
    manifest_units.appendAssumeCapacity(.{
        .path = flat_fname,
        .rid = rid,
        .backends = avail_backends,
        .metal_std = metal_std,
        .math_modes = math_modes,
    });
}

fn emitDeviceHorizontalMsl(
    allocator: std.mem.Allocator,
    disk_units: []const kg_common.PortableUnit,
    outputs: *std.ArrayList(GeneratedFile),
    mod_entries: *std.ArrayList(KernelModuleEntry),
    manifest_units: *std.ArrayList(ManifestUnitEntry),
    manifest_headers: *std.ArrayList(ManifestHeaderEntry),
    spec: gen_table.HorizontalSpec,
) !void {
    const h = spec.horizontal;
    const avail_backends = spec.avail_backends;
    const order = spec.order;
    const backend = spec.backend;
    const group = spec.group;
    const habi = spec.abi;
    const is_metal4 = spec.is_metal4;
    const hid = h.id;
    const be_name = backend.endpointName();

    var units: std.ArrayList(kg_common.PortableUnit) = .empty;
    defer units.deinit(allocator);
    var br_bufs: std.ArrayList([]u8) = .empty;
    defer {
        for (br_bufs.items) |buf| allocator.free(buf);
        br_bufs.deinit(allocator);
    }

    const req_headers = try codegen.collectUniqueHeadersForHorizontal(allocator, h);
    defer allocator.free(req_headers);

    var needs_rope_math = false;
    var needs_ops_abi_consts = false;
    for (req_headers) |hdr_name| {
        const disk_unit = lookupDiskUnit(disk_units, hdr_name) orelse return error.MissingKernelHeader;
        if (std.mem.indexOf(u8, disk_unit.source, ROPE_MATH_REQUIRE_MARKER) != null) {
            needs_rope_math = true;
        }
        if (std.mem.indexOf(u8, disk_unit.source, OPS_ABI_CONSTS_REQUIRE_MARKER) != null) {
            needs_ops_abi_consts = true;
        }
    }

    try units.append(allocator, .{ .name = "qs_kernel.h", .source = kg_common.QS_KERNEL_HEADER });
    if (needs_rope_math) {
        try units.append(allocator, .{ .name = "qs_rope_math.h", .source = kg_common.QS_ROPE_MATH_HEADER });
    }
    if (needs_ops_abi_consts) {
        try units.append(allocator, .{ .name = "qs_ops_abi_consts.h", .source = kg_ops.ops_abi.OPS_CONSTS_HEADER });
    }

    for (h.branches, spec.branch_abis) |br, br_abi| {
        try br_bufs.ensureUnusedCapacity(allocator, 2);
        const br_hdr_name = try std.fmt.allocPrint(allocator, "{s}_{s}.hpp", .{ br.root.id(), be_name });
        br_bufs.appendAssumeCapacity(br_hdr_name);
        const br_hdr_body = try codegen.emitRootHeaderBody(allocator, br.root, br_abi, order, backend);
        br_bufs.appendAssumeCapacity(br_hdr_body);
        try units.append(allocator, .{ .name = br_hdr_name, .source = br_hdr_body });
    }

    const h_hdr_name = try std.fmt.allocPrint(allocator, "{s}_{s}.hpp", .{ hid, be_name });
    defer allocator.free(h_hdr_name);
    const h_hdr_body = try codegen.emitHorizontalHeaderBody(allocator, h, habi, order, backend, false);
    defer allocator.free(h_hdr_body);
    try units.append(allocator, .{ .name = h_hdr_name, .source = h_hdr_body });

    const metal_std: []const u8 = if (is_metal4) "metal4.0" else "metal3.2";
    const h_math_modes = try MathModeMask.resolveForUnit(hid, order, group, spec.modes, &MLX_STOCK_ALLOWLIST);

    for (req_headers) |hdr_name| {
        const disk_unit = lookupDiskUnit(disk_units, hdr_name) orelse return error.MissingKernelHeader;
        try units.append(allocator, disk_unit);
        try recordHeaderManifest(allocator, manifest_headers, hdr_name, hid, avail_backends, is_metal4, h_math_modes);
    }

    const dev_qk_name = try std.fmt.allocPrint(allocator, "{s}_{s}.qk.hpp", .{ hid, be_name });
    defer allocator.free(dev_qk_name);
    const dev_body = try codegen.emitHorizontalDeviceKernelBody(allocator, h, habi, spec.branch_abis, order, backend);
    defer allocator.free(dev_body);
    try units.append(allocator, .{ .name = dev_qk_name, .source = dev_body });

    const flat_src = try kg_common.assemblePortableUnits(allocator, units.items);
    errdefer allocator.free(flat_src);
    const flat_fname = try std.fmt.allocPrint(allocator, "{s}_{s}.metal", .{ hid, be_name });
    errdefer allocator.free(flat_fname);

    try outputs.ensureUnusedCapacity(allocator, 1);
    try mod_entries.ensureUnusedCapacity(allocator, 1);
    try manifest_units.ensureUnusedCapacity(allocator, 1);

    outputs.appendAssumeCapacity(.{ .fname = flat_fname, .data = flat_src });
    mod_entries.appendAssumeCapacity(.{
        .rid = hid,
        .be_name = be_name,
        .flat_fname = flat_fname,
        .math_order = order,
        .group = group,
        .math_modes = h_math_modes,
        .has_params = habi.hasParamsBinding(),
        .is_metal4 = is_metal4,
    });
    manifest_units.appendAssumeCapacity(.{
        .path = flat_fname,
        .rid = hid,
        .backends = avail_backends,
        .metal_std = metal_std,
        .math_modes = h_math_modes,
    });
}

fn appendMetalUnitsOutput(
    allocator: std.mem.Allocator,
    outputs: *std.ArrayList(GeneratedFile),
    mod_entries: []const KernelModuleEntry,
) !void {
    const metal_units_src = try emitFusionMetalUnitsModule(allocator, mod_entries);
    errdefer allocator.free(metal_units_src);
    const metal_units_fname = try allocator.dupe(u8, "fusion_metal_units.zig");
    errdefer allocator.free(metal_units_fname);
    try outputs.append(allocator, .{ .fname = metal_units_fname, .data = metal_units_src });
}

const ExternalConsumerHeader = struct {
    hdr_name: []const u8,
    owner_tag: []const u8,
    reason: []const u8,
    backends: c.BackendMask,
    is_metal4: bool,
    math_modes: MathModeMask,
};

/// Shared `.qkh.hpp` headers kept in `packages/groups/fusion/kernels/` for external
/// downstream consumers after all in-repo prototype graphs emitting them were removed
/// (#1644). A header row with no emitted unit compiles nothing in this repo's Linux AOT
/// job (`turbonax`'s own build compiles these headers via its graphs); registering them
/// here accounts for every on-disk `.qkh.hpp` in `manifest.tsv` while failing closed
/// (`error.ExternalHeaderAlreadyInManifest`) if an in-repo graph emits one again.
const EXTERNAL_CONSUMER_HEADERS = [_]ExternalConsumerHeader{
    .{
        .hdr_name = "fusion/drf04_hooks.qkh.hpp",
        .owner_tag = "external_consumer",
        .reason = "turbonax groups/dflash2 via fusion.graphs.graph_drf04_swiglu and fusion.graphs.node_store_bf16_hw_elem",
        .backends = .{ .metal = true, .cuda = false, .hip = false, .rdna4_hsa = false },
        .is_metal4 = false,
        .math_modes = .{ .mlx_safe = true },
    },
    .{
        .hdr_name = "fusion/head_norm_rope_core.qkh.hpp",
        .owner_tag = "external_consumer",
        .reason = "turbonax groups/dflash2 via fusion.graphs.graph_drf05_qkv_norm_rope",
        .backends = .{ .metal = true, .cuda = false, .hip = false, .rdna4_hsa = false },
        .is_metal4 = false,
        .math_modes = .{ .mlx_safe = true },
    },
};

fn appendExternalConsumerHeaders(
    allocator: std.mem.Allocator,
    disk_units: []const kg_common.PortableUnit,
    manifest_headers: *std.ArrayList(ManifestHeaderEntry),
    entries: []const ExternalConsumerHeader,
) !void {
    for (entries) |ext| {
        if (ext.reason.len == 0) return error.MissingExternalHeaderReason;
        if (lookupDiskUnit(disk_units, ext.hdr_name) == null) return error.MissingKernelHeader;
        const rel = if (std.mem.startsWith(u8, ext.hdr_name, FUSION_INC_PREFIX))
            ext.hdr_name[FUSION_INC_PREFIX.len..]
        else
            ext.hdr_name;
        for (manifest_headers.items) |existing| {
            if (std.mem.eql(u8, existing.path, rel)) {
                return error.ExternalHeaderAlreadyInManifest;
            }
        }
        try recordHeaderManifest(allocator, manifest_headers, ext.hdr_name, ext.owner_tag, ext.backends, ext.is_metal4, ext.math_modes);
    }
}

const DeviceEmitFilter = struct {
    /// Optional path to `--only-file` list read inside `emitDeviceMslBundle`.
    only_file_path: ?[]const u8 = null,
    /// Optional map of requested graph root IDs (`qs_fus__` stripped) -> matched flag.
    /// Every requested ID MUST match at least one emitted spec (fail-closed `UnknownRequestedGraph`).
    only_ids: ?std.StringHashMapUnmanaged(bool) = null,
    /// Optional backend filter mask; when non-null, only specs whose backend is set are emitted.
    backends: ?c.BackendMask = null,
    /// Populated on `error.UnknownRequestedGraph` with the first unmatched ID (borrowed from `only_ids`).
    missing_graph: ?[]const u8 = null,

    fn deinit(self: *DeviceEmitFilter, allocator: std.mem.Allocator) void {
        if (self.only_ids) |*m| {
            var it = m.keyIterator();
            while (it.next()) |k| allocator.free(k.*);
            m.deinit(allocator);
        }
    }

    fn backendAllowed(self: *const DeviceEmitFilter, be: c.BackendKind) bool {
        const mask = self.backends orelse return true;
        return switch (be) {
            .metal => mask.metal,
            .cuda => mask.cuda,
            .hip => mask.hip,
            .rdna4_hsa => mask.rdna4_hsa,
        };
    }

    fn wantsGraph(self: *DeviceEmitFilter, rid: []const u8, be: c.BackendKind) bool {
        if (!self.backendAllowed(be)) return false;
        if (self.only_ids) |*m| {
            if (m.getPtr(rid)) |matched| {
                matched.* = true;
                return true;
            }
            return false;
        }
        return true;
    }

    fn verifyAllRequestedMatched(self: *DeviceEmitFilter) !void {
        self.missing_graph = null;
        if (self.only_ids) |m| {
            var it = m.iterator();
            while (it.next()) |kv| {
                if (!kv.value_ptr.*) {
                    self.missing_graph = kv.key_ptr.*;
                    return error.UnknownRequestedGraph;
                }
            }
        }
    }
};

fn parseOnlyList(allocator: std.mem.Allocator, text: []const u8) !std.StringHashMapUnmanaged(bool) {
    var map: std.StringHashMapUnmanaged(bool) = .empty;
    errdefer {
        var it = map.keyIterator();
        while (it.next()) |k| allocator.free(k.*);
        map.deinit(allocator);
    }
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const trimmed = std.mem.trim(u8, raw_line, " \t\r");
        if (trimmed.len == 0 or trimmed[0] == '#') continue;
        const rid = if (std.mem.startsWith(u8, trimmed, "qs_fus__"))
            trimmed["qs_fus__".len..]
        else
            trimmed;
        if (rid.len == 0) continue;
        if (map.contains(rid)) continue;
        const duped = try allocator.dupe(u8, rid);
        errdefer allocator.free(duped);
        try map.put(allocator, duped, false);
    }
    return map;
}
fn emitDeviceMslBundle(
    allocator: std.mem.Allocator,
    io: std.Io,
    out_dir_path: []const u8,
    kernel_paths: []const []const u8,
    filter: *DeviceEmitFilter,
) !void {
    @setEvalBranchQuota(20_000_000);
    const cwd = std.Io.Dir.cwd();

    if (filter.only_file_path) |only_path| {
        if (filter.only_ids != null) return error.DuplicateOnlyFile;
        const list_bytes = try cwd.readFileAlloc(io, only_path, allocator, .limited(4 * 1024 * 1024));
        defer allocator.free(list_bytes);
        filter.only_ids = try parseOnlyList(allocator, list_bytes);
    }

    // Load and validate all inputs and assemble all device units in memory BEFORE creating
    // out_dir_path, so any missing/malformed kernel leaves neither an empty directory nor partial files.
    const disk_units = try loadFusionKernelFiles(allocator, io, kernel_paths);
    defer {
        for (disk_units) |unit| {
            allocator.free(unit.name);
            allocator.free(unit.source);
        }
        allocator.free(disk_units);
    }

    var outputs: std.ArrayList(GeneratedFile) = .empty;
    defer {
        for (outputs.items) |f| {
            allocator.free(f.fname);
            allocator.free(f.data);
        }
        outputs.deinit(allocator);
    }

    var mod_entries: std.ArrayList(KernelModuleEntry) = .empty;
    defer mod_entries.deinit(allocator);

    var manifest_units: std.ArrayList(ManifestUnitEntry) = .empty;
    defer manifest_units.deinit(allocator);

    var manifest_headers: std.ArrayList(ManifestHeaderEntry) = .empty;
    defer {
        for (manifest_headers.items) |*mh| mh.deinit(allocator);
        manifest_headers.deinit(allocator);
    }

    for (DEVICE_GRAPH_SPECS) |spec| {
        switch (spec) {
            .root => |rs| {
                if (!filter.wantsGraph(rs.root.id(), rs.backend)) continue;
                try emitDeviceRootMsl(allocator, disk_units, &outputs, &mod_entries, &manifest_units, &manifest_headers, rs);
            },
            .horizontal => |hs| {
                if (!filter.wantsGraph(hs.horizontal.id, hs.backend)) continue;
                try emitDeviceHorizontalMsl(allocator, disk_units, &outputs, &mod_entries, &manifest_units, &manifest_headers, hs);
            },
        }
    }

    try filter.verifyAllRequestedMatched();

    if (filter.only_ids == null and filter.backendAllowed(.metal)) {
        try appendExternalConsumerHeaders(allocator, disk_units, &manifest_headers, &EXTERNAL_CONSUMER_HEADERS);
    }

    try appendMetalUnitsOutput(allocator, &outputs, mod_entries.items);

    // Emit the single-owner flattened `qs_kernel.h` alongside the generated units so AOT
    // scripts (`scripts/check-kernel-groups-aot.sh`) consume the spliced artifact directly.
    {
        const flat_hdr_fname = try allocator.dupe(u8, "qs_kernel.h");
        errdefer allocator.free(flat_hdr_fname);
        const flat_hdr_data = try allocator.dupe(u8, kg_common.QS_KERNEL_HEADER);
        errdefer allocator.free(flat_hdr_data);
        try outputs.append(allocator, .{ .fname = flat_hdr_fname, .data = flat_hdr_data });
    }

    const zig_mod_src = try emitFusionKernelsModule(allocator, mod_entries.items);
    defer allocator.free(zig_mod_src);

    const manifest_tsv = try emitManifestTsv(allocator, manifest_units.items, manifest_headers.items);
    defer allocator.free(manifest_tsv);

    try cwd.createDirPath(io, out_dir_path);
    for (outputs.items) |f| {
        const flat_full = try std.fs.path.join(allocator, &.{ out_dir_path, f.fname });
        defer allocator.free(flat_full);
        try cwd.writeFile(io, .{ .sub_path = flat_full, .data = f.data });
    }

    const zig_path = try std.fs.path.join(allocator, &.{ out_dir_path, "fusion_kernels.zig" });
    defer allocator.free(zig_path);
    try cwd.writeFile(io, .{ .sub_path = zig_path, .data = zig_mod_src });

    const manifest_path = try std.fs.path.join(allocator, &.{ out_dir_path, "manifest.tsv" });
    defer allocator.free(manifest_path);
    try cwd.writeFile(io, .{ .sub_path = manifest_path, .data = manifest_tsv });
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len >= 2 and std.mem.eql(u8, args[1], "--all")) {
        if (args.len != 3) {
            std.debug.print(
                "usage:\n  qs-fusion-gen --all <output_dir>\n  qs-fusion-gen --device-msl <output_dir> <kernel.qkh.hpp...>\n  qs-fusion-gen <graph_id> <backend> <output_header_path>\n",
                .{},
            );
            std.process.exit(2);
        }
        emitAllMatrixHeaders(allocator, init.io, args[2]) catch |err| {
            std.debug.print("[qs-fusion-gen] --all failed dir={s} error={s}\n", .{ args[2], @errorName(err) });
            std.process.exit(1);
        };
        return;
    }

    if (args.len >= 2 and std.mem.eql(u8, args[1], "--device-msl")) {
        if (args.len < 4) {
            std.debug.print(
                "usage:\n  qs-fusion-gen --device-msl <output_dir> [--only-file <list>] [--backend <be>] <kernel.qkh.hpp...>\n",
                .{},
            );
            std.process.exit(2);
        }
        var filter: DeviceEmitFilter = .{};
        defer filter.deinit(allocator);
        var arg_idx: usize = 3;
        while (arg_idx < args.len) {
            if (std.mem.eql(u8, args[arg_idx], "--only-file")) {
                if (arg_idx + 1 >= args.len) {
                    std.debug.print("[qs-fusion-gen] --only-file requires a path argument\n", .{});
                    std.process.exit(2);
                }
                if (filter.only_file_path != null) {
                    std.debug.print("[qs-fusion-gen] duplicate --only-file flag\n", .{});
                    std.process.exit(2);
                }
                filter.only_file_path = args[arg_idx + 1];
                arg_idx += 2;
            } else if (std.mem.eql(u8, args[arg_idx], "--backend")) {
                if (arg_idx + 1 >= args.len) {
                    std.debug.print("[qs-fusion-gen] --backend requires a backend argument\n", .{});
                    std.process.exit(2);
                }
                const be = c.BackendKind.fromEndpointName(args[arg_idx + 1]) orelse {
                    std.debug.print("[qs-fusion-gen] unknown --backend={s}\n", .{args[arg_idx + 1]});
                    std.process.exit(2);
                };
                var mask = filter.backends orelse c.BackendMask{ .metal = false, .cuda = false, .hip = false, .rdna4_hsa = false };
                switch (be) {
                    .metal => mask.metal = true,
                    .cuda => mask.cuda = true,
                    .hip => mask.hip = true,
                    .rdna4_hsa => mask.rdna4_hsa = true,
                }
                filter.backends = mask;
                arg_idx += 2;
            } else {
                break;
            }
        }
        if (arg_idx >= args.len) {
            std.debug.print("[qs-fusion-gen] --device-msl requires at least one kernel header path\n", .{});
            std.process.exit(2);
        }
        emitDeviceMslBundle(allocator, init.io, args[2], args[arg_idx..], &filter) catch |err| {
            if (filter.missing_graph) |missing| {
                std.debug.print("[qs-fusion-gen] requested graph not found in DEVICE_GRAPH_SPECS: {s}\n", .{missing});
            }
            std.debug.print("[qs-fusion-gen] --device-msl failed dir={s} error={s}\n", .{
                args[2],
                @errorName(err),
            });
            std.process.exit(1);
        };
        return;
    }

    if (args.len != 4) {
        std.debug.print(
            "usage:\n  qs-fusion-gen --all <output_dir>\n  qs-fusion-gen --device-msl <output_dir> <kernel.qkh.hpp...>\n  qs-fusion-gen <graph_id> <backend> <output_header_path>\n",
            .{},
        );
        std.process.exit(2);
    }

    const graph_id = args[1];
    const backend_arg = args[2];
    const out_path = args[3];

    const backend = c.BackendKind.fromEndpointName(backend_arg) orelse {
        std.debug.print("[qs-fusion-gen] unknown backend={s}\n", .{backend_arg});
        std.process.exit(2);
    };

    const header = emitByIdAndBackend(allocator, graph_id, backend) catch |err| {
        std.debug.print("[qs-fusion-gen] failed graph={s} backend={s} error={s}\n", .{
            graph_id,
            backend_arg,
            @errorName(err),
        });
        std.process.exit(1);
    };
    defer allocator.free(header);

    const cwd = std.Io.Dir.cwd();
    try cwd.writeFile(init.io, .{ .sub_path = out_path, .data = header });
}

test "gen_main: emitFusionKernelsModule preserves per-row MathOrder (.mlx and .fast_lossless)" {
    const a = std.testing.allocator;
    const entries = [_]KernelModuleEntry{
        .{
            .rid = "synthetic_mlx",
            .be_name = "metal",
            .flat_fname = "synthetic_mlx_metal.metal",
            .math_order = .mlx,
            .group = .smoke,
            .math_modes = .{ .precise = true },
            .has_params = true,
            .is_metal4 = false,
        },
        .{
            .rid = "synthetic_fast",
            .be_name = "metal",
            .flat_fname = "synthetic_fast_metal.metal",
            .math_order = .fast_lossless,
            .group = .smoke,
            .math_modes = .{ .fast = true },
            .has_params = true,
            .is_metal4 = false,
        },
        .{
            .rid = "synthetic_qwen4_d4",
            .be_name = "metal",
            .flat_fname = "synthetic_qwen4_d4_metal.metal",
            .math_order = .fast_lossless,
            .group = .qwen4,
            .math_modes = .{ .mlx_safe = true },
            .has_params = false,
            .is_metal4 = true,
        },
    };
    const emitted = try emitFusionKernelsModule(a, &entries);
    defer a.free(emitted);
    const mu_emitted = try emitFusionMetalUnitsModule(a, &entries);
    defer a.free(mu_emitted);

    try std.testing.expect(std.mem.indexOf(u8, emitted, "pub const synthetic_mlx_metal_msl: []const u8 = fusion_metal_units.units[0].source;\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, emitted, "pub const synthetic_qwen4_d4_metal_msl: []const u8 = fusion_metal_units.units[2].source;\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, mu_emitted, ".name = \"synthetic_mlx_metal.metal\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, mu_emitted, ".modes = &.{.precise}") != null);
    try std.testing.expect(std.mem.indexOf(u8, mu_emitted, ".modes = &.{.fast}") != null);
    try std.testing.expect(std.mem.indexOf(u8, mu_emitted, ".modes = &.{.mlx_safe}") != null);
    try std.testing.expect(std.mem.indexOf(u8, mu_emitted, ".metal_std = .metal4_0") != null);
    try std.testing.expect(std.mem.indexOf(u8, mu_emitted, "pub const MlxStrided2Params = extern struct {\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, mu_emitted, "pub const qs_kernel_abi: op_contract.ParamsTag = .generated;\n") != null);

    try std.testing.expect(std.mem.indexOf(
        u8,
        emitted,
        "pub const synthetic_mlx_metal_math_order: fusion.contract.MathOrder = .mlx;\n",
    ) != null);
    try std.testing.expect(std.mem.indexOf(
        u8,
        emitted,
        "pub const synthetic_mlx_metal_math_mode: fusion.contract.MathMode = fusion.contract.pipelineMathMode(.mlx, .smoke);\n",
    ) != null);
    try std.testing.expect(std.mem.indexOf(
        u8,
        emitted,
        "pub const synthetic_mlx_metal_has_params: bool = true;\n",
    ) != null);
    try std.testing.expect(std.mem.indexOf(
        u8,
        emitted,
        "pub const synthetic_fast_metal_math_order: fusion.contract.MathOrder = .fast_lossless;\n",
    ) != null);
    try std.testing.expect(std.mem.indexOf(
        u8,
        emitted,
        "pub const synthetic_fast_metal_group: fusion.contract.KernelGroup = .smoke;\n",
    ) != null);
    try std.testing.expect(std.mem.indexOf(
        u8,
        emitted,
        "pub const synthetic_fast_metal_math_mode: fusion.contract.MathMode = fusion.contract.pipelineMathMode(.fast_lossless, .smoke);\n",
    ) != null);
    try std.testing.expect(std.mem.indexOf(
        u8,
        emitted,
        "pub const synthetic_qwen4_d4_metal_group: fusion.contract.KernelGroup = .qwen4;\n",
    ) != null);
    try std.testing.expect(std.mem.indexOf(
        u8,
        emitted,
        "pub const synthetic_qwen4_d4_metal_math_mode: fusion.contract.MathMode = fusion.contract.pipelineMathMode(.fast_lossless, .qwen4);\n",
    ) != null);
    try std.testing.expect(std.mem.indexOf(
        u8,
        emitted,
        "pub const synthetic_qwen4_d4_metal_has_params: bool = false;\n",
    ) != null);
}

test "gen_main: emitDeviceMslBundle leaves no output dir on missing kernel, duplicate basename, or missing header" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    // 1. Missing kernel file -> FileNotFound and out_missing directory is not created.
    const out_missing = try std.fs.path.join(a, &.{ tmp_abs, "out_missing" });
    defer a.free(out_missing);
    const missing_kernel = try std.fs.path.join(a, &.{ tmp_abs, "does_not_exist.qkh.hpp" });
    defer a.free(missing_kernel);
    var no_filter: DeviceEmitFilter = .{};
    try std.testing.expectError(
        error.FileNotFound,
        emitDeviceMslBundle(a, io, out_missing, &.{missing_kernel}, &no_filter),
    );
    try std.testing.expectError(error.FileNotFound, tmp.dir.openDir(io, "out_missing", .{}));

    // 2. Duplicate basename -> DuplicateKernelFile and out_dup directory is not created.
    try tmp.dir.createDirPath(io, "a");
    try tmp.dir.createDirPath(io, "b");
    try tmp.dir.writeFile(io, .{ .sub_path = "a/map_core.qkh.hpp", .data = "// a\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "b/map_core.qkh.hpp", .data = "// b\n" });
    const k_a = try std.fs.path.join(a, &.{ tmp_abs, "a/map_core.qkh.hpp" });
    defer a.free(k_a);
    const k_b = try std.fs.path.join(a, &.{ tmp_abs, "b/map_core.qkh.hpp" });
    defer a.free(k_b);
    const out_dup = try std.fs.path.join(a, &.{ tmp_abs, "out_dup" });
    defer a.free(out_dup);
    try std.testing.expectError(
        error.DuplicateKernelFile,
        emitDeviceMslBundle(a, io, out_dup, &.{ k_a, k_b }, &no_filter),
    );
    try std.testing.expectError(error.FileNotFound, tmp.dir.openDir(io, "out_dup", .{}));

    // 3. Missing referenced header -> MissingKernelHeader and out_missing_hdr directory is not created.
    const out_missing_hdr = try std.fs.path.join(a, &.{ tmp_abs, "out_missing_hdr" });
    defer a.free(out_missing_hdr);
    try std.testing.expectError(
        error.MissingKernelHeader,
        emitDeviceMslBundle(a, io, out_missing_hdr, &.{k_a}, &no_filter),
    );
    try std.testing.expectError(error.FileNotFound, tmp.dir.openDir(io, "out_missing_hdr", .{}));
}

test "gen_main: emitManifestTsv derives backends, metal_std, and runtime math_modes from declared graph contracts" {
    const a = std.testing.allocator;
    const smoke_mask = comptime graphBackendMask(graphs.graph_smoke_map_identity);
    try std.testing.expect(smoke_mask.metal and smoke_mask.cuda and smoke_mask.hip and smoke_mask.rdna4_hsa);

    const nax_mask = comptime graphBackendMask(nax_int8_graphs.graph_nax_gemm_i8_b256f_bf16);
    try std.testing.expect(nax_mask.metal and !nax_mask.cuda and !nax_mask.hip and !nax_mask.rdna4_hsa);

    const smoke_mm = try MathModeMask.fromMode(comptime c.pipelineMathMode(.fast_lossless, .smoke), "smoke_map_identity");
    const qwen4_mm = try MathModeMask.fromMode(comptime c.pipelineMathMode(.fast_lossless, .qwen4), "qwen4_d4_row");
    const nax_mm = try MathModeMask.fromMode(comptime c.pipelineMathMode(.mlx, .nax_bf16), "nax_gemm_i8_b256f_bf16");
    try std.testing.expectError(error.UnsupportedFusionMathMode, MathModeMask.fromMode(.mlx_stock, "bad_fusion_unit"));

    var hdrs: std.ArrayList(ManifestHeaderEntry) = .empty;
    defer {
        for (hdrs.items) |*h| h.deinit(a);
        hdrs.deinit(a);
    }
    // Shared header included by both a fast smoke graph and an mlx_safe qwen4 graph unions both modes.
    try recordHeaderManifest(a, &hdrs, "fusion/map_core.qkh.hpp", "smoke_map_identity", smoke_mask, false, smoke_mm);
    try recordHeaderManifest(a, &hdrs, "fusion/map_core.qkh.hpp", "qwen4_d4_row", .{ .metal = true, .cuda = false, .hip = false, .rdna4_hsa = false }, false, qwen4_mm);
    try recordHeaderManifest(a, &hdrs, "nax_int8/nax_int8_matmul_core.qkh.hpp", "nax_gemm_i8_b256f_bf16", nax_mask, true, nax_mm);

    const units = [_]ManifestUnitEntry{
        .{ .path = "smoke_map_identity_metal.metal", .rid = "smoke_map_identity", .backends = smoke_mask, .metal_std = "metal3.2", .math_modes = smoke_mm },
        .{ .path = "qwen4_d4_row_metal.metal", .rid = "qwen4_d4_row", .backends = .{ .metal = true, .cuda = false, .hip = false, .rdna4_hsa = false }, .metal_std = "metal3.2", .math_modes = qwen4_mm },
        .{ .path = "nax_gemm_i8_b256f_bf16_metal.metal", .rid = "nax_gemm_i8_b256f_bf16", .backends = nax_mask, .metal_std = "metal4.0", .math_modes = nax_mm },
    };
    const tsv = try emitManifestTsv(a, &units, hdrs.items);
    defer a.free(tsv);

    try std.testing.expect(std.mem.indexOf(u8, tsv, "kind\tpath\tgraphs\tbackends\tmetal_std\tmath_modes\n") == 0);
    try std.testing.expect(std.mem.indexOf(u8, tsv, "unit\tsmoke_map_identity_metal.metal\tsmoke_map_identity\tmetal,cuda,hip,rdna4_hsa\tmetal3.2\tfast\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, tsv, "unit\tqwen4_d4_row_metal.metal\tqwen4_d4_row\tmetal\tmetal3.2\tmlx_safe\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, tsv, "unit\tnax_gemm_i8_b256f_bf16_metal.metal\tnax_gemm_i8_b256f_bf16\tmetal\tmetal4.0\tprecise\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, tsv, "header\tmap_core.qkh.hpp\tsmoke_map_identity,qwen4_d4_row\tmetal,cuda,hip,rdna4_hsa\tmetal3.2\tfast,mlx_safe\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, tsv, "header\tnax_int8/nax_int8_matmul_core.qkh.hpp\tnax_gemm_i8_b256f_bf16\tmetal\tmetal4.0\tprecise\n") != null);

    // Empty math_modes mask fails closed.
    const empty_unit = [_]ManifestUnitEntry{
        .{ .path = "bad_metal.metal", .rid = "bad", .backends = smoke_mask, .metal_std = "metal3.2", .math_modes = .{} },
    };
    try std.testing.expectError(error.EmptyMathModeMask, emitManifestTsv(a, &empty_unit, &.{}));
}

test "gen_main: unitIncludeName resolves multi-package kernel group prefixes cleanly" {
    const a = std.testing.allocator;
    const cases = [_]struct { path: []const u8, want: []const u8 }{
        .{ .path = "packages/groups/ops/kernels/ops_matmul_core.qkh.hpp", .want = "ops/ops_matmul_core.qkh.hpp" },
        .{ .path = "packages/groups/fusion/kernels/map_core.qkh.hpp", .want = "fusion/map_core.qkh.hpp" },
        .{ .path = "packages/groups/nax_bf16/kernels/nax_bf16_matmul_core.qkh.hpp", .want = "nax_bf16/nax_bf16_matmul_core.qkh.hpp" },
        .{ .path = "packages/groups/nax_int8/kernels/nax_int8_matmul_core.qkh.hpp", .want = "nax_int8/nax_int8_matmul_core.qkh.hpp" },
        .{ .path = "packages/groups/formats/kernels/qs_formats_primitives.qkh.hpp", .want = "formats/qs_formats_primitives.qkh.hpp" },
        .{ .path = "/work/packages/groups/checkout/packages/groups/nax_bf16/kernels/core.qkh.hpp", .want = "nax_bf16/core.qkh.hpp" },
        .{ .path = "/tmp/local/map_core.qkh.hpp", .want = "fusion/map_core.qkh.hpp" },
    };
    for (cases) |tc| {
        const got = try unitIncludeName(a, tc.path);
        defer a.free(got);
        try std.testing.expectEqualStrings(tc.want, got);
    }

    // Verify recordHeaderManifest preserves non-fusion `<pkg>/<basename>` paths while stripping `fusion/`.
    var hdrs: std.ArrayList(ManifestHeaderEntry) = .empty;
    defer {
        for (hdrs.items) |*e| e.deinit(a);
        hdrs.deinit(a);
    }
    try recordHeaderManifest(a, &hdrs, "fusion/map_core.qkh.hpp", "smoke_map_identity", .{ .metal = true, .cuda = false, .hip = false, .rdna4_hsa = false }, false, try MathModeMask.fromMode(.fast, "smoke_map_identity"));
    try recordHeaderManifest(a, &hdrs, "nax_bf16/nax_bf16_matmul_core.qkh.hpp", "nax_bf16_gemm_nt", .{ .metal = true, .cuda = false, .hip = false, .rdna4_hsa = false }, true, try MathModeMask.fromMode(.precise, "nax_bf16_gemm_nt"));
    try std.testing.expectEqual(@as(usize, 2), hdrs.items.len);
    try std.testing.expectEqualStrings("map_core.qkh.hpp", hdrs.items[0].path);
    try std.testing.expectEqualStrings("nax_bf16/nax_bf16_matmul_core.qkh.hpp", hdrs.items[1].path);
    try std.testing.expect(hdrs.items[1].is_metal4);
}

test "gen_main: two-stage split-K stage 2 unit row and nax_int8_epilogues header row list metal only" {
    @setEvalBranchQuota(400_000);
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    // Collect every unique header referenced by DEVICE_SMOKE_GRAPHS and write minimal stub files
    // under `<tmp_abs>/packages/groups/<pkg>/kernels/<base>` so emitDeviceMslBundle runs end-to-end.
    var seen_names: std.ArrayList([]const u8) = .empty;
    defer seen_names.deinit(a);
    var stub_paths: std.ArrayList([]u8) = .empty;
    defer {
        for (stub_paths.items) |p| a.free(p);
        stub_paths.deinit(a);
    }

    const addHeader = struct {
        fn run(
            alloc: std.mem.Allocator,
            io_ctx: std.Io,
            dir: std.Io.Dir,
            base_abs: []const u8,
            seen: *std.ArrayList([]const u8),
            paths: *std.ArrayList([]u8),
            hdr: []const u8,
        ) !void {
            for (seen.items) |prev| {
                if (std.mem.eql(u8, prev, hdr)) return;
            }
            try seen.append(alloc, hdr);
            const slash = std.mem.indexOfScalar(u8, hdr, '/') orelse return error.InvalidHeaderName;
            const pkg = hdr[0..slash];
            const fname = hdr[slash + 1 ..];
            const rel_file = try std.fmt.allocPrint(alloc, "packages/groups/{s}/kernels/{s}", .{ pkg, fname });
            defer alloc.free(rel_file);
            if (std.fs.path.dirname(rel_file)) |parent| {
                try dir.createDirPath(io_ctx, parent);
            }
            try dir.writeFile(io_ctx, .{ .sub_path = rel_file, .data = "// stub\n" });
            const abs_file = try std.fs.path.join(alloc, &.{ base_abs, rel_file });
            errdefer alloc.free(abs_file);
            try paths.append(alloc, abs_file);
        }
    }.run;

    for (DEVICE_GRAPH_SPECS) |spec| {
        switch (spec) {
            .root => |rs| {
                const hdrs = try codegen.collectUniqueHeaders(a, rs.root);
                defer a.free(hdrs);
                for (hdrs) |h| try addHeader(a, io, tmp.dir, tmp_abs, &seen_names, &stub_paths, h);
            },
            .horizontal => |hs| {
                const hh = try codegen.collectUniqueHeadersForHorizontal(a, hs.horizontal);
                defer a.free(hh);
                for (hh) |hdr| try addHeader(a, io, tmp.dir, tmp_abs, &seen_names, &stub_paths, hdr);
            },
        }
    }

    for (EXTERNAL_CONSUMER_HEADERS) |ext| {
        try addHeader(a, io, tmp.dir, tmp_abs, &seen_names, &stub_paths, ext.hdr_name);
    }

    const out_dir = try std.fs.path.join(a, &.{ tmp_abs, "out_dev" });
    defer a.free(out_dir);
    var no_filter: DeviceEmitFilter = .{};
    try emitDeviceMslBundle(a, io, out_dir, stub_paths.items, &no_filter);

    const manifest_bytes = try tmp.dir.readFileAlloc(io, "out_dev/manifest.tsv", a, .limited(4 * 1024 * 1024));
    defer a.free(manifest_bytes);

    var found_splitk2_s2 = false;
    var found_epilogues_hdr = false;
    var found_mlx_silu_unit = false;
    var found_mlx_hooks_hdr = false;
    var found_drf04_hdr = false;
    var found_head_norm_rope_hdr = false;
    var lines = std.mem.splitScalar(u8, manifest_bytes, '\n');
    _ = lines.next(); // header
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        var cols = std.mem.splitScalar(u8, line, '\t');
        const kind = cols.next() orelse continue;
        const path = cols.next() orelse continue;
        _ = cols.next() orelse continue; // graphs
        const backends = cols.next() orelse continue;
        const metal_std = cols.next() orelse continue;
        const math_modes = cols.next() orelse continue;

        if (std.mem.eql(u8, kind, "unit") and std.mem.eql(u8, path, "nax_gemm_i8_b256f_bf16_metal.metal")) {
            found_splitk2_s2 = true;
            try std.testing.expectEqualStrings("metal", backends);
        }
        if (std.mem.eql(u8, kind, "header") and std.mem.eql(u8, path, "nax_int8/nax_int8_epilogues.qkh.hpp")) {
            found_epilogues_hdr = true;
            try std.testing.expectEqualStrings("metal", backends);
        }
        if (std.mem.eql(u8, kind, "unit") and std.mem.eql(u8, path, "mlx_u1_silu_v_bf16_metal.metal")) {
            found_mlx_silu_unit = true;
            try std.testing.expectEqualStrings("metal", backends);
            try std.testing.expectEqualStrings("metal3.2", metal_std);
            try std.testing.expectEqualStrings("mlx_safe", math_modes);
        }
        if (std.mem.eql(u8, kind, "header") and std.mem.eql(u8, path, "mlx_compiled_hooks.qkh.hpp")) {
            found_mlx_hooks_hdr = true;
            try std.testing.expectEqualStrings("metal", backends);
            try std.testing.expectEqualStrings("metal3.2", metal_std);
            try std.testing.expectEqualStrings("mlx_safe", math_modes);
        }
        if (std.mem.eql(u8, kind, "header") and std.mem.eql(u8, path, "drf04_hooks.qkh.hpp")) {
            found_drf04_hdr = true;
            try std.testing.expectEqualStrings("metal", backends);
            try std.testing.expectEqualStrings("metal3.2", metal_std);
            try std.testing.expectEqualStrings("mlx_safe", math_modes);
        }
        if (std.mem.eql(u8, kind, "header") and std.mem.eql(u8, path, "head_norm_rope_core.qkh.hpp")) {
            found_head_norm_rope_hdr = true;
            try std.testing.expectEqualStrings("metal", backends);
            try std.testing.expectEqualStrings("metal3.2", metal_std);
            try std.testing.expectEqualStrings("mlx_safe", math_modes);
        }
    }
    try std.testing.expect(found_splitk2_s2);
    try std.testing.expect(found_epilogues_hdr);
    try std.testing.expect(found_mlx_silu_unit);
    try std.testing.expect(found_mlx_hooks_hdr);
    try std.testing.expect(found_drf04_hdr);
    try std.testing.expect(found_head_norm_rope_hdr);

    // Embedded MLX prelude is prepended automatically when only `.qkh.hpp` headers are passed on CLI.
    const mlx_silu_src = try tmp.dir.readFileAlloc(io, "out_dev/mlx_u1_silu_v_bf16_metal.metal", a, .limited(4 * 1024 * 1024));
    defer a.free(mlx_silu_src);
    try std.testing.expect(std.mem.indexOf(u8, mlx_silu_src, "struct Sigmoid") != null);
    try std.testing.expect(std.mem.indexOf(u8, mlx_silu_src, "MTL_CONST") != null);
}

test "gen_main: aggregate AOT and device matrices preserve exact per-group counts" {
    var dev_qwen4: usize = 0;
    var dev_smoke: usize = 0;
    var dev_nax_bf16: usize = 0;
    var dev_nax_int8: usize = 0;
    var dev_attn: usize = 0;
    var dev_attn_precise: usize = 0;
    var dev_native_precise: usize = 0;
    var dev_mlx_abi: usize = 0;
    for (ALL_DEVICE_SMOKE_GRAPHS) |entry| {
        switch (entry.group) {
            .qwen4 => dev_qwen4 += 1,
            .smoke => dev_smoke += 1,
            .nax_bf16 => dev_nax_bf16 += 1,
            .nax_int8 => dev_nax_int8 += 1,
            .attn => dev_attn += 1,
            .attn_precise => dev_attn_precise += 1,
            .native_precise => dev_native_precise += 1,
            .mlx_abi => dev_mlx_abi += 1,
        }
    }
    try std.testing.expectEqual(@as(usize, 11), dev_qwen4);
    try std.testing.expectEqual(@as(usize, 18), dev_smoke);
    try std.testing.expectEqual(nax_bf16_graphs.DEVICE_SMOKE_GRAPHS.len + nax_graphs.DEVICE_SMOKE_GRAPHS.len, dev_nax_bf16);
    try std.testing.expectEqual(@as(usize, 7), dev_nax_int8);
    try std.testing.expectEqual(@as(usize, 0), dev_attn);
    try std.testing.expectEqual(@as(usize, 0), dev_attn_precise);
    var ops_dev_native_precise: usize = 0;
    var ops_dev_mlx_abi: usize = 0;
    for (ops_graphs.DEVICE_SMOKE_GRAPHS) |entry| {
        switch (entry.group) {
            .native_precise => ops_dev_native_precise += 1,
            .mlx_abi => ops_dev_mlx_abi += 1,
            else => {},
        }
    }
    try std.testing.expectEqual(ops_dev_native_precise + 6, dev_native_precise);
    try std.testing.expectEqual(fusion.mlx_references.TABLE.len + ops_dev_mlx_abi, dev_mlx_abi);
    try std.testing.expectEqual(
        ALL_DEVICE_SMOKE_GRAPHS.len,
        dev_qwen4 + dev_smoke + dev_nax_bf16 + dev_nax_int8 + dev_attn + dev_attn_precise + dev_native_precise + dev_mlx_abi,
    );

    var aot_qwen4: usize = 0;
    var aot_smoke: usize = 0;
    var aot_nax_bf16: usize = 0;
    var aot_nax_int8: usize = 0;
    var aot_attn: usize = 0;
    var aot_attn_precise: usize = 0;
    var aot_native_precise: usize = 0;
    var aot_mlx_abi: usize = 0;
    for (ALL_PHASE1_AOT_MATRIX) |entry| {
        switch (entry.group) {
            .qwen4 => aot_qwen4 += 1,
            .smoke => aot_smoke += 1,
            .nax_bf16 => aot_nax_bf16 += 1,
            .nax_int8 => aot_nax_int8 += 1,
            .attn => aot_attn += 1,
            .attn_precise => aot_attn_precise += 1,
            .native_precise => aot_native_precise += 1,
            .mlx_abi => aot_mlx_abi += 1,
        }
    }
    try std.testing.expectEqual(@as(usize, 11), aot_qwen4);
    try std.testing.expectEqual(@as(usize, 40), aot_smoke);
    try std.testing.expectEqual(nax_bf16_graphs.PHASE1_AOT_MATRIX.len + nax_graphs.PHASE1_AOT_MATRIX.len, aot_nax_bf16);
    try std.testing.expectEqual(@as(usize, 7), aot_nax_int8);
    try std.testing.expectEqual(@as(usize, 0), aot_attn);
    try std.testing.expectEqual(@as(usize, 0), aot_attn_precise);
    var ops_aot_native_precise: usize = 0;
    var ops_aot_mlx_abi: usize = 0;
    for (ops_graphs.PHASE1_AOT_MATRIX) |entry| {
        switch (entry.group) {
            .native_precise => ops_aot_native_precise += 1,
            .mlx_abi => ops_aot_mlx_abi += 1,
            else => {},
        }
    }
    try std.testing.expectEqual(ops_aot_native_precise + 6, aot_native_precise);
    try std.testing.expectEqual(fusion.mlx_references.TABLE.len + ops_aot_mlx_abi, aot_mlx_abi);
    try std.testing.expectEqual(
        ALL_PHASE1_AOT_MATRIX.len,
        aot_qwen4 + aot_smoke + aot_nax_bf16 + aot_nax_int8 + aot_attn + aot_attn_precise + aot_native_precise + aot_mlx_abi,
    );
}

test "gen_main (#962): emitDeviceRootMsl failing allocator has no double-free or leak" {
    const a = std.testing.allocator;
    const graph = graphs.graph_smoke_map_identity;
    const req_hdrs = try codegen.collectUniqueHeaders(a, graph.single);
    defer a.free(req_hdrs);

    const disk_units = try a.alloc(kg_common.PortableUnit, req_hdrs.len);
    defer a.free(disk_units);
    for (req_hdrs, 0..) |hdr, idx| {
        disk_units[idx] = .{ .name = hdr, .source = "// stub\n" };
    }

    const Scenario = struct {
        fn run(alloc: std.mem.Allocator, units: []const kg_common.PortableUnit, pre_reserve_mod: bool) !void {
            var outputs: std.ArrayList(GeneratedFile) = .empty;
            defer {
                for (outputs.items) |f| {
                    alloc.free(f.fname);
                    alloc.free(f.data);
                }
                outputs.deinit(alloc);
            }
            var mod_entries: std.ArrayList(KernelModuleEntry) = .empty;
            defer mod_entries.deinit(alloc);
            var manifest_units: std.ArrayList(ManifestUnitEntry) = .empty;
            defer manifest_units.deinit(alloc);
            var manifest_headers: std.ArrayList(ManifestHeaderEntry) = .empty;
            defer {
                for (manifest_headers.items) |*mh| mh.deinit(alloc);
                manifest_headers.deinit(alloc);
            }

            if (pre_reserve_mod) {
                try outputs.ensureTotalCapacityPrecise(alloc, 1);
                try mod_entries.ensureTotalCapacityPrecise(alloc, 1);
            }

            const root_spec = comptime gen_table.makeRootSpec(
                graph.single,
                graphBackendMask(graph),
                .fast_lossless,
                .metal,
                .smoke,
                null,
            );
            emitDeviceRootMsl(
                alloc,
                units,
                &outputs,
                &mod_entries,
                &manifest_units,
                &manifest_headers,
                root_spec,
            ) catch |err| switch (err) {
                // std.Io.Writer.Allocating maps allocator OOM to error.WriteFailed.
                error.WriteFailed => return error.OutOfMemory,
                else => return err,
            };
        }
    };

    try std.testing.checkAllAllocationFailures(a, Scenario.run, .{ disk_units, false });
    try std.testing.checkAllAllocationFailures(a, Scenario.run, .{ disk_units, true });
}

test "gen_main (#962): emitDeviceHorizontalMsl failing allocator has no double-free or leak" {
    const a = std.testing.allocator;
    const graph = graphs.graph_x3_horizontal_sibling;
    const req_hdrs = try codegen.collectUniqueHeadersForHorizontal(a, graph.horizontal);
    defer a.free(req_hdrs);

    const disk_units = try a.alloc(kg_common.PortableUnit, req_hdrs.len);
    defer a.free(disk_units);
    for (req_hdrs, 0..) |hdr, idx| {
        disk_units[idx] = .{ .name = hdr, .source = "// stub\n" };
    }

    const Scenario = struct {
        fn run(alloc: std.mem.Allocator, units: []const kg_common.PortableUnit, pre_reserve_mod: bool) !void {
            var outputs: std.ArrayList(GeneratedFile) = .empty;
            defer {
                for (outputs.items) |f| {
                    alloc.free(f.fname);
                    alloc.free(f.data);
                }
                outputs.deinit(alloc);
            }
            var mod_entries: std.ArrayList(KernelModuleEntry) = .empty;
            defer mod_entries.deinit(alloc);
            var manifest_units: std.ArrayList(ManifestUnitEntry) = .empty;
            defer manifest_units.deinit(alloc);
            var manifest_headers: std.ArrayList(ManifestHeaderEntry) = .empty;
            defer {
                for (manifest_headers.items) |*mh| mh.deinit(alloc);
                manifest_headers.deinit(alloc);
            }

            if (pre_reserve_mod) {
                try outputs.ensureTotalCapacityPrecise(alloc, 1);
                try mod_entries.ensureTotalCapacityPrecise(alloc, 1);
            }

            const horiz_spec = comptime gen_table.makeHorizontalSpec(
                graph.horizontal,
                graphBackendMask(graph),
                .fast_lossless,
                .metal,
                .smoke,
                null,
            );
            emitDeviceHorizontalMsl(
                alloc,
                units,
                &outputs,
                &mod_entries,
                &manifest_units,
                &manifest_headers,
                horiz_spec,
            ) catch |err| switch (err) {
                // std.Io.Writer.Allocating maps allocator OOM to error.WriteFailed.
                error.WriteFailed => return error.OutOfMemory,
                else => return err,
            };
        }
    };

    try std.testing.checkAllAllocationFailures(a, Scenario.run, .{ disk_units, false });
    try std.testing.checkAllAllocationFailures(a, Scenario.run, .{ disk_units, true });
}

test "gen_main (#962): emitDeviceMslBundle createDirPath failure has no double-free or leak" {
    @setEvalBranchQuota(400_000);
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    var seen_names: std.ArrayList([]const u8) = .empty;
    defer seen_names.deinit(a);
    var stub_paths: std.ArrayList([]u8) = .empty;
    defer {
        for (stub_paths.items) |p| a.free(p);
        stub_paths.deinit(a);
    }

    const addHeader = struct {
        fn run(
            alloc: std.mem.Allocator,
            io_ctx: std.Io,
            dir: std.Io.Dir,
            base_abs: []const u8,
            seen: *std.ArrayList([]const u8),
            paths: *std.ArrayList([]u8),
            hdr: []const u8,
        ) !void {
            for (seen.items) |prev| {
                if (std.mem.eql(u8, prev, hdr)) return;
            }
            try seen.append(alloc, hdr);
            const slash = std.mem.indexOfScalar(u8, hdr, '/') orelse return error.InvalidHeaderName;
            const pkg = hdr[0..slash];
            const fname = hdr[slash + 1 ..];
            const rel_file = try std.fmt.allocPrint(alloc, "packages/groups/{s}/kernels/{s}", .{ pkg, fname });
            defer alloc.free(rel_file);
            if (std.fs.path.dirname(rel_file)) |parent| {
                try dir.createDirPath(io_ctx, parent);
            }
            try dir.writeFile(io_ctx, .{ .sub_path = rel_file, .data = "// stub\n" });
            const abs_file = try std.fs.path.join(alloc, &.{ base_abs, rel_file });
            errdefer alloc.free(abs_file);
            try paths.append(alloc, abs_file);
        }
    }.run;

    for (DEVICE_GRAPH_SPECS) |spec| {
        switch (spec) {
            .root => |rs| {
                const hdrs = try codegen.collectUniqueHeaders(a, rs.root);
                defer a.free(hdrs);
                for (hdrs) |h| try addHeader(a, io, tmp.dir, tmp_abs, &seen_names, &stub_paths, h);
            },
            .horizontal => |hs| {
                const hh = try codegen.collectUniqueHeadersForHorizontal(a, hs.horizontal);
                defer a.free(hh);
                for (hh) |hdr| try addHeader(a, io, tmp.dir, tmp_abs, &seen_names, &stub_paths, hdr);
            },
        }
    }

    for (EXTERNAL_CONSUMER_HEADERS) |ext| {
        try addHeader(a, io, tmp.dir, tmp_abs, &seen_names, &stub_paths, ext.hdr_name);
    }

    // Create a regular file at `not_a_dir` so createDirPath fails after metal_units_* are appended to outputs.
    try tmp.dir.writeFile(io, .{ .sub_path = "not_a_dir", .data = "blocker\n" });
    const bad_out_dir = try std.fs.path.join(a, &.{ tmp_abs, "not_a_dir", "out_dev" });
    defer a.free(bad_out_dir);

    var no_filter: DeviceEmitFilter = .{};
    try std.testing.expectError(
        error.NotDir,
        emitDeviceMslBundle(a, io, bad_out_dir, stub_paths.items, &no_filter),
    );
}

test "gen_main (#962): appendMetalUnitsOutput failing allocator has no double-free or leak" {
    const a = std.testing.allocator;
    const mod_entries = [_]KernelModuleEntry{
        .{
            .rid = "synthetic",
            .be_name = "metal",
            .flat_fname = "synthetic_metal.metal",
            .math_order = .fast_lossless,
            .group = .smoke,
            .math_modes = .{ .fast = true },
            .has_params = false,
            .is_metal4 = false,
        },
    };

    const Scenario = struct {
        fn run(alloc: std.mem.Allocator, mods: []const KernelModuleEntry) !void {
            var outputs: std.ArrayList(GeneratedFile) = .empty;
            defer {
                for (outputs.items) |f| {
                    alloc.free(f.fname);
                    alloc.free(f.data);
                }
                outputs.deinit(alloc);
            }
            appendMetalUnitsOutput(alloc, &outputs, mods) catch |err| switch (err) {
                // std.Io.Writer.Allocating maps allocator OOM to error.WriteFailed.
                error.WriteFailed => return error.OutOfMemory,
                else => return err,
            };
            try std.testing.expectEqual(@as(usize, 1), outputs.items.len);
            try std.testing.expectEqualStrings("fusion_metal_units.zig", outputs.items[0].fname);
        }
    };

    try std.testing.checkAllAllocationFailures(a, Scenario.run, .{&mod_entries});
}

test "gen_main: multi-mode resolution enforces fail-closed mlx_stock allowlist and emits all modes" {
    const a = std.testing.allocator;
    const allowlist = [_][]const u8{"allowed_native_unit"};
    // Allowlisted unit admits both `.precise` and `.mlx_stock`.
    const ok_mask = try MathModeMask.resolveForUnit("allowed_native_unit", .fast_lossless, .native_precise, &.{ .precise, .mlx_stock }, &allowlist);
    try std.testing.expect(ok_mask.precise);
    try std.testing.expect(ok_mask.mlx_stock);
    try std.testing.expect(!ok_mask.fast);
    try std.testing.expect(!ok_mask.mlx_safe);

    // Non-allowlisted unit requesting `.mlx_stock` fails closed.
    try std.testing.expectError(
        error.UnsupportedFusionMathMode,
        MathModeMask.resolveForUnit("blocked_unit", .fast_lossless, .qwen4, &.{ .mlx_safe, .mlx_stock }, &allowlist),
    );
    // Duplicate and empty mode lists fail closed.
    try std.testing.expectError(
        error.DuplicateMathMode,
        MathModeMask.resolveForUnit("dup_unit", .fast_lossless, .native_precise, &.{ .precise, .precise }, &allowlist),
    );
    try std.testing.expectError(
        error.EmptyMathModeMask,
        MathModeMask.resolveForUnit("empty_unit", .fast_lossless, .native_precise, &.{}, &allowlist),
    );

    // Default resolution for `.native_precise` yields `.precise` without explicit modes.
    const def_mask = try MathModeMask.resolveForUnit("plain_native_unit", .fast_lossless, .native_precise, null, &allowlist);
    try std.testing.expect(def_mask.precise and !def_mask.fast and !def_mask.mlx_safe and !def_mask.mlx_stock);

    // Emitted `fusion_metal_units.zig` contains both `.precise` and `.mlx_stock` in `.modes`.
    const entries = [_]KernelModuleEntry{
        .{
            .rid = "allowed_native_unit",
            .be_name = "metal",
            .flat_fname = "allowed_native_unit_metal.metal",
            .math_order = .fast_lossless,
            .group = .native_precise,
            .math_modes = ok_mask,
            .has_params = true,
            .is_metal4 = false,
        },
    };
    const mod_src = try emitFusionMetalUnitsModule(a, &entries);
    defer a.free(mod_src);
    try std.testing.expect(std.mem.indexOf(u8, mod_src, ".modes = &.{.precise, .mlx_stock},") != null);

    try std.testing.expectEqualStrings("u32", try zigTypeForScalarRole(.scalar_u32));
    try std.testing.expectEqualStrings("i32", try zigTypeForScalarRole(.scalar_i32));
    try std.testing.expectEqualStrings("f32", try zigTypeForScalarRole(.scalar_f32));
    try std.testing.expectError(error.UnsupportedScalarOperandRole, zigTypeForScalarRole(.buffer_ro));
}

test "error-path: parseOnlyList" {
    const a = std.testing.allocator;
    const list_src =
        \\# declared subset
        \\qs_fus__ops_bf16_gemm_nt
        \\  nax_bf16_gemm_nt_nax  
        \\qs_fus__ops_bf16_gemm_nt
        \\
    ;
    var filter: DeviceEmitFilter = .{
        .only_ids = try parseOnlyList(a, list_src),
        .backends = .{ .metal = true, .cuda = false, .hip = false, .rdna4_hsa = false },
    };
    defer filter.deinit(a);

    try std.testing.expect(!filter.wantsGraph("ops_bf16_gemm_nt", .cuda));
    try std.testing.expect(filter.wantsGraph("ops_bf16_gemm_nt", .metal));
    try std.testing.expect(!filter.wantsGraph("unrelated_graph", .metal));
    // Missing second requested graph fails closed.
    try std.testing.expectError(error.UnknownRequestedGraph, filter.verifyAllRequestedMatched());
    try std.testing.expectEqualStrings("nax_bf16_gemm_nt_nax", filter.missing_graph.?);
    try std.testing.expect(filter.wantsGraph("nax_bf16_gemm_nt_nax", .metal));
    try filter.verifyAllRequestedMatched();

    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn run(alloc: std.mem.Allocator, txt: []const u8) !void {
            var m = try parseOnlyList(alloc, txt);
            var it = m.keyIterator();
            while (it.next()) |k| alloc.free(k.*);
            m.deinit(alloc);
        }
    }.run, .{list_src});
    try std.testing.expect(runs >= 2);
}

test "error-path: appendExternalConsumerHeaders" {
    const a = std.testing.allocator;
    const disk_units = [_]kg_common.PortableUnit{
        .{ .name = "fusion/drf04_hooks.qkh.hpp", .source = "// stub\n" },
        .{ .name = "fusion/head_norm_rope_core.qkh.hpp", .source = "// stub\n" },
    };

    for (EXTERNAL_CONSUMER_HEADERS) |ext| {
        try std.testing.expect(ext.reason.len > 0);
    }

    // Plant an in-repo graph row for drf04_hooks.qkh.hpp; appendExternalConsumerHeaders MUST fail closed.
    var manifest_headers: std.ArrayList(ManifestHeaderEntry) = .empty;
    defer {
        for (manifest_headers.items) |*mh| mh.deinit(a);
        manifest_headers.deinit(a);
    }
    try recordHeaderManifest(
        a,
        &manifest_headers,
        "fusion/drf04_hooks.qkh.hpp",
        "planted_in_repo_graph",
        .{ .metal = true, .cuda = false, .hip = false, .rdna4_hsa = false },
        false,
        .{ .mlx_safe = true },
    );
    try std.testing.expectError(
        error.ExternalHeaderAlreadyInManifest,
        appendExternalConsumerHeaders(a, &disk_units, &manifest_headers, &EXTERNAL_CONSUMER_HEADERS),
    );

    // Missing file on disk fails closed with MissingKernelHeader.
    var empty_headers: std.ArrayList(ManifestHeaderEntry) = .empty;
    defer {
        for (empty_headers.items) |*mh| mh.deinit(a);
        empty_headers.deinit(a);
    }
    try std.testing.expectError(
        error.MissingKernelHeader,
        appendExternalConsumerHeaders(a, disk_units[0..1], &empty_headers, &EXTERNAL_CONSUMER_HEADERS),
    );

    // OOM fault injection via qsgate (EP-1-groups).
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn run(alloc: std.mem.Allocator, units: []const kg_common.PortableUnit) !void {
            var hdrs: std.ArrayList(ManifestHeaderEntry) = .empty;
            defer {
                for (hdrs.items) |*mh| mh.deinit(alloc);
                hdrs.deinit(alloc);
            }
            try appendExternalConsumerHeaders(alloc, units, &hdrs, &EXTERNAL_CONSUMER_HEADERS);
            try std.testing.expectEqual(EXTERNAL_CONSUMER_HEADERS.len, hdrs.items.len);
        }
    }.run, .{&disk_units});
    try std.testing.expect(runs >= 2);
}
