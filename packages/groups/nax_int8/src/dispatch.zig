// SPDX-License-Identifier: Apache-2.0
//! Single-owner typed runtime dispatch and Metal PSO occupancy-floor gate for
//! composable Apple Metal 4.0 NAX INT8 graphs (`quickgroup-nax-int8`).
//!
//! Covers all 7 composable Step.linear NAX INT8 graphs across 2 cores:
//! - Dense `NaxMatmulCore` (5 graphs): W8A8 B256f (+ bias_add), W8A16 B256f,
//!   and HINT4L_G16 (+ residual_add).
//! - Wave-31B Decode GEMV `NaxInt8GemvCore` (2 graphs): M=1 BF16 decode
//!   for HINT4L_G16 (+ residual_add).

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("qs_fusion_generated");

const op_contract = qs.op_contract;
const graphs = @import("graphs.zig");

pub const NaxInt8GemmParams = graphs.NaxInt8GemmHint4lG16Bf16Params;
pub const NaxInt8GemvParams = graphs.NaxInt8GemvParams;

pub const SIMD_WIDTH: u32 = 32;
pub const MAX_STATIC_TG_SRAM_BYTES: u32 = 16384;

pub const CoreKind = enum(u8) {
    dense_gemm,
    decode_gemv,
};

pub const ActivationKind = enum(u8) {
    int8_b256f,
    bf16,
};

pub const WeightFormat = enum(u8) {
    b256f,
    w8a16_b256f,
    hint4l_g16_h256,
};

pub const EpilogueKind = enum(u8) {
    none,
    residual_add,
    bias_add,
};

pub const GemvBatchTile = enum(u8) {
    m1,

    pub fn bm(self: GemvBatchTile) u32 {
        return switch (self) {
            .m1 => 1,
        };
    }
};

pub const GraphId = enum(u8) {
    // Dense NaxMatmulCore (5)
    gemm_i8_b256f_bf16,
    w8a16_b256f_bf16,
    gemm_hint4l_g16_bf16,
    gemm_hint4l_g16_residual_bf16,
    gemm_b256f_bias_bf16,
    // Wave-31B Decode GEMV NaxInt8GemvCore (2)
    gemv_hint4l_g16_m1_bf16,
    gemv_hint4l_g16_m1_residual_bf16,
};

pub const Int8BlockActivation = struct {
    q: qs.Tensor,
    scales: qs.Tensor,
};

pub const Bf16Activation = struct {
    data: qs.Tensor,
};

pub const ActivationSpec = union(ActivationKind) {
    int8_b256f: Int8BlockActivation,
    bf16: Bf16Activation,

    pub fn kind(self: ActivationSpec) ActivationKind {
        return std.meta.activeTag(self);
    }
};

pub const B256fWeight = struct {
    qweight: qs.Tensor,
    scales: qs.Tensor,
};

pub const Hint4lG16Weight = struct {
    packed_nibbles: qs.Tensor,
    mscales: qs.Tensor,
    scales: qs.Tensor,
};

pub const WeightSpec = union(WeightFormat) {
    b256f: B256fWeight,
    w8a16_b256f: B256fWeight,
    hint4l_g16_h256: Hint4lG16Weight,

    pub fn format(self: WeightSpec) WeightFormat {
        return std.meta.activeTag(self);
    }
};

pub const ResidualEpilogue = struct {
    residual: qs.Tensor,
};

pub const BiasEpilogue = struct {
    bias: qs.Tensor,
};

pub const EpilogueSpec = union(EpilogueKind) {
    none: void,
    residual_add: ResidualEpilogue,
    bias_add: BiasEpilogue,

    pub fn kind(self: EpilogueSpec) EpilogueKind {
        return std.meta.activeTag(self);
    }
};

pub const TileSpec = struct {
    bm: u32,
    bn: u32,
    fg: u32,
    nsg: u32,
    swz: u32,
    k_quantum: u32,
};

pub const OccupancyContract = struct {
    required_tg_threads: u32,
    required_simdgroups: u32,
    max_static_tg_sram_bytes: u32,
};

pub const PsoMetrics = struct {
    max_total_threads_per_threadgroup: u32,
    thread_execution_width: u32,
    static_tg_memory_bytes: ?u32,
};

pub const GraphSelection = struct {
    graph_id: GraphId,
    core_kind: CoreKind,
    activation_kind: ActivationKind,
    weight_format: WeightFormat,
    epilogue: EpilogueKind,
    gemv_batch_tile: ?GemvBatchTile,
    kernel_symbol: [:0]const u8,
    tile: TileSpec,
    occupancy: OccupancyContract,
    uses_tgp_staging: bool,
};

pub const DispatchPlan = struct {
    selection: GraphSelection,
    params: NaxInt8GemmParams,
    grid: [3]u32,
    tg: [3]u32,
};

pub const CompiledPipeline = struct {
    pso: qs.Pipeline,
    metrics: PsoMetrics,
};

pub const DispatchResult = struct {
    plan: DispatchPlan,
    metrics: PsoMetrics,
};

pub const SelectError = error{
    UnsupportedComposition,
};

pub const OccupancyError = error{
    OccupancyFloorFailed,
    ThreadgroupSramExceeded,
};

pub const PlanError = SelectError || error{
    InvalidShape,
};

pub const DispatchError = qs.Error || SelectError || OccupancyError;

pub const OCCUPANCY_CONTRACT_NSG4: OccupancyContract = .{
    .required_tg_threads = 4 * SIMD_WIDTH,
    .required_simdgroups = 4,
    .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES,
};

pub const OCCUPANCY_CONTRACT_NSG8: OccupancyContract = .{
    .required_tg_threads = 8 * SIMD_WIDTH,
    .required_simdgroups = 8,
    .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES,
};

fn tileFromGraph(comptime g: fusion.tree.Graph, comptime bm_override: ?u32, comptime k_quantum: u32) TileSpec {
    const tc = g.single.matmul.tile_config;
    return .{
        .bm = bm_override orelse @as(u32, tc.bm),
        .bn = @as(u32, tc.bn),
        .fg = @as(u32, tc.fg),
        .nsg = @as(u32, tc.nsg),
        .swz = @as(u32, tc.swz),
        .k_quantum = k_quantum,
    };
}

fn makeDenseSelection(
    comptime graph_id: GraphId,
    comptime activation_kind: ActivationKind,
    comptime weight_format: WeightFormat,
    comptime epilogue: EpilogueKind,
    comptime kernel_symbol: [:0]const u8,
    comptime g: fusion.tree.Graph,
    comptime k_quantum: u32,
    comptime uses_tgp_staging: bool,
) GraphSelection {
    const tile = tileFromGraph(g, null, k_quantum);
    return .{
        .graph_id = graph_id,
        .core_kind = .dense_gemm,
        .activation_kind = activation_kind,
        .weight_format = weight_format,
        .epilogue = epilogue,
        .gemv_batch_tile = null,
        .kernel_symbol = kernel_symbol,
        .tile = tile,
        .occupancy = .{
            .required_tg_threads = tile.nsg * SIMD_WIDTH,
            .required_simdgroups = tile.nsg,
            .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES,
        },
        .uses_tgp_staging = uses_tgp_staging,
    };
}

fn makeGemvSelection(
    comptime graph_id: GraphId,
    comptime weight_format: WeightFormat,
    comptime batch_tile: GemvBatchTile,
    comptime epilogue: EpilogueKind,
    comptime kernel_symbol: [:0]const u8,
    comptime g: fusion.tree.Graph,
    comptime k_quantum: u32,
) GraphSelection {
    const tile = tileFromGraph(g, batch_tile.bm(), k_quantum);
    return .{
        .graph_id = graph_id,
        .core_kind = .decode_gemv,
        .activation_kind = .bf16,
        .weight_format = weight_format,
        .epilogue = epilogue,
        .gemv_batch_tile = batch_tile,
        .kernel_symbol = kernel_symbol,
        .tile = tile,
        .occupancy = .{
            .required_tg_threads = tile.nsg * SIMD_WIDTH,
            .required_simdgroups = tile.nsg,
            .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES,
        },
        .uses_tgp_staging = true,
    };
}

pub const SUPPORTED_COMPOSITIONS = [_]GraphSelection{
    makeDenseSelection(
        .gemm_i8_b256f_bf16,
        .int8_b256f,
        .b256f,
        .none,
        fusion_gen.nax_gemm_i8_b256f_bf16_metal_fn,
        graphs.graph_nax_gemm_i8_b256f_bf16,
        256,
        false,
    ),
    makeDenseSelection(
        .w8a16_b256f_bf16,
        .bf16,
        .w8a16_b256f,
        .none,
        fusion_gen.nax_w8a16_b256f_bf16_metal_fn,
        graphs.graph_nax_w8a16_b256f_bf16,
        256,
        false,
    ),
    makeDenseSelection(
        .gemm_hint4l_g16_bf16,
        .int8_b256f,
        .hint4l_g16_h256,
        .none,
        fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_fn,
        graphs.graph_nax_int8_gemm_hint4l_g16_bf16,
        256,
        true,
    ),
    makeDenseSelection(
        .gemm_hint4l_g16_residual_bf16,
        .int8_b256f,
        .hint4l_g16_h256,
        .residual_add,
        fusion_gen.nax_int8_gemm_hint4l_g16_residual_bf16_metal_fn,
        graphs.graph_nax_int8_gemm_hint4l_g16_residual_bf16,
        256,
        true,
    ),
    makeDenseSelection(
        .gemm_b256f_bias_bf16,
        .int8_b256f,
        .b256f,
        .bias_add,
        fusion_gen.nax_int8_gemm_b256f_bias_bf16_metal_fn,
        graphs.graph_nax_int8_gemm_b256f_bias_bf16,
        256,
        false,
    ),
    makeGemvSelection(
        .gemv_hint4l_g16_m1_bf16,
        .hint4l_g16_h256,
        .m1,
        .none,
        fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_fn,
        graphs.graph_nax_int8_gemv_hint4l_g16_m1_bf16,
        256,
    ),
    makeGemvSelection(
        .gemv_hint4l_g16_m1_residual_bf16,
        .hint4l_g16_h256,
        .m1,
        .residual_add,
        fusion_gen.nax_int8_gemv_hint4l_g16_m1_residual_bf16_metal_fn,
        graphs.graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16,
        256,
    ),
};

fn graphForId(comptime graph_id: GraphId) fusion.tree.Graph {
    return switch (graph_id) {
        .gemm_i8_b256f_bf16 => graphs.graph_nax_gemm_i8_b256f_bf16,
        .w8a16_b256f_bf16 => graphs.graph_nax_w8a16_b256f_bf16,
        .gemm_hint4l_g16_bf16 => graphs.graph_nax_int8_gemm_hint4l_g16_bf16,
        .gemm_hint4l_g16_residual_bf16 => graphs.graph_nax_int8_gemm_hint4l_g16_residual_bf16,
        .gemm_b256f_bias_bf16 => graphs.graph_nax_int8_gemm_b256f_bias_bf16,
        .gemv_hint4l_g16_m1_bf16 => graphs.graph_nax_int8_gemv_hint4l_g16_m1_bf16,
        .gemv_hint4l_g16_m1_residual_bf16 => graphs.graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16,
    };
}

comptime {
    @setEvalBranchQuota(200_000);
    if (SUPPORTED_COMPOSITIONS.len != 7) {
        @compileError("SUPPORTED_COMPOSITIONS must cover all 7 composable nax_int8 graphs");
    }
    for (SUPPORTED_COMPOSITIONS, 0..) |entry, idx| {
        if (@intFromEnum(entry.graph_id) != idx) {
            @compileError("SUPPORTED_COMPOSITIONS index must match GraphId enum tag");
        }
        if (entry.occupancy.required_tg_threads != entry.tile.nsg * SIMD_WIDTH or
            entry.occupancy.required_simdgroups != entry.tile.nsg or
            entry.occupancy.max_static_tg_sram_bytes != MAX_STATIC_TG_SRAM_BYTES)
        {
            @compileError("nax_int8 graph occupancy contract drifted from nsg * 32 / 16384 B");
        }
        if (entry.tile.k_quantum != entry.tile.fg) {
            @compileError("nax_int8 graph k_quantum drifted from tile FG");
        }
    }
    // Every graph in `nax_int8/graphs.zig` carries `KernelGroup.nax_int8` (#520 MM-1), and every
    // composable `nax_int8_*` entry (all 5) must be covered in `SUPPORTED_COMPOSITIONS`.
    var nax_int8_smoke_count: usize = 0;
    for (graphs.DEVICE_SMOKE_GRAPHS) |smoke_entry| {
        if (smoke_entry.group != .nax_int8) {
            @compileError("every graph in nax_int8/graphs.zig must carry KernelGroup.nax_int8");
        }
        switch (smoke_entry.graph) {
            .single => |root_node| {
                const entry_id = root_node.matmul.id;
                if (!std.mem.startsWith(u8, entry_id, "nax_int8_")) continue;
                nax_int8_smoke_count += 1;
                const want_sym = "qs_fus__" ++ entry_id;
                var found = false;
                for (SUPPORTED_COMPOSITIONS) |sel| {
                    if (std.mem.eql(u8, sel.kernel_symbol, want_sym)) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    @compileError("missing composable nax_int8 graph in SUPPORTED_COMPOSITIONS: " ++ entry_id);
                }
            },
            else => {},
        }
    }
    if (nax_int8_smoke_count != 5) {
        @compileError("expected 5 composable nax_int8_* graphs in DEVICE_SMOKE_GRAPHS");
    }
    // Verify HostParamsType ABI layouts for all 7 graphs.
    for (std.enums.values(GraphId)) |gid| {
        const sel = SUPPORTED_COMPOSITIONS[@intFromEnum(gid)];
        const P = fusion.params.HostParamsType(graphForId(gid).single);
        switch (sel.core_kind) {
            .dense_gemm, .decode_gemv => {
                if (@sizeOf(P) != 12 or
                    @offsetOf(P, "m_dim") != 0 or
                    @offsetOf(P, "n_dim") != 4 or
                    @offsetOf(P, "k_dim") != 8)
                {
                    @compileError("nax_int8 GEMM/GEMV HostParamsType ABI layout drifted from (m_dim, n_dim, k_dim)");
                }
            },
        }
    }
}

pub fn selectGraph(weight_format: WeightFormat, epilogue: EpilogueKind) SelectError!GraphSelection {
    return switch (weight_format) {
        .b256f => switch (epilogue) {
            .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_i8_b256f_bf16)],
            .bias_add => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_b256f_bias_bf16)],
            .residual_add => error.UnsupportedComposition,
        },
        .w8a16_b256f => switch (epilogue) {
            .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.w8a16_b256f_bf16)],
            .residual_add, .bias_add => error.UnsupportedComposition,
        },
        .hint4l_g16_h256 => switch (epilogue) {
            .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_hint4l_g16_bf16)],
            .residual_add => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_hint4l_g16_residual_bf16)],
            .bias_add => error.UnsupportedComposition,
        },
    };
}

pub fn selectGemvGraph(
    weight_format: WeightFormat,
    batch_tile: GemvBatchTile,
    epilogue: EpilogueKind,
) SelectError!GraphSelection {
    return switch (weight_format) {
        .hint4l_g16_h256 => switch (batch_tile) {
            .m1 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemv_hint4l_g16_m1_bf16)],
                .residual_add => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemv_hint4l_g16_m1_residual_bf16)],
                .bias_add => error.UnsupportedComposition,
            },
        },
        .b256f, .w8a16_b256f => error.UnsupportedComposition,
    };
}

pub fn validatePsoOccupancy(metrics: PsoMetrics, contract: OccupancyContract) OccupancyError!void {
    if (contract.required_tg_threads == 0 or contract.required_simdgroups == 0) {
        return error.OccupancyFloorFailed;
    }
    if (metrics.thread_execution_width == 0) {
        return error.OccupancyFloorFailed;
    }
    if ((contract.required_tg_threads % metrics.thread_execution_width) != 0) {
        return error.OccupancyFloorFailed;
    }
    if ((contract.required_tg_threads / metrics.thread_execution_width) != contract.required_simdgroups) {
        return error.OccupancyFloorFailed;
    }
    if (metrics.max_total_threads_per_threadgroup < contract.required_tg_threads) {
        return error.OccupancyFloorFailed;
    }
    const static_tg_bytes = metrics.static_tg_memory_bytes orelse return error.OccupancyFloorFailed;
    if (static_tg_bytes > contract.max_static_tg_sram_bytes) {
        return error.ThreadgroupSramExceeded;
    }
}

pub fn psoMetrics(pso: qs.Pipeline) PsoMetrics {
    return .{
        .max_total_threads_per_threadgroup = pso.maxTotalThreadsPerThreadgroup(),
        .thread_execution_width = pso.threadExecutionWidth(),
        .static_tg_memory_bytes = pso.staticThreadgroupMemoryLength(),
    };
}

fn ceilDivPos(a: u32, b: u32) u32 {
    return ((a - 1) / b) + 1;
}

pub fn planDispatch(
    weight_format: WeightFormat,
    epilogue: EpilogueKind,
    m: u32,
    n: u32,
    k: u32,
) PlanError!DispatchPlan {
    const sel = try selectGraph(weight_format, epilogue);
    if (m == 0 or n == 0 or k == 0) {
        return error.InvalidShape;
    }
    if ((k % sel.tile.k_quantum) != 0) {
        return error.InvalidShape;
    }
    const tm = ceilDivPos(m, sel.tile.bm);
    const tn = ceilDivPos(n, sel.tile.bn);
    const grid: [3]u32 = if (sel.tile.swz > 0) blk: {
        const flat_tiles = std.math.mul(u32, tm, tn) catch return error.InvalidShape;
        break :blk .{ flat_tiles, 1, 1 };
    } else .{ tn, tm, 1 };
    return .{
        .selection = sel,
        .params = .{
            .m_dim = m,
            .n_dim = n,
            .k_dim = k,
        },
        .grid = grid,
        .tg = .{
            sel.tile.nsg * SIMD_WIDTH,
            1,
            1,
        },
    };
}

pub fn planGemvDispatch(
    weight_format: WeightFormat,
    batch_tile: GemvBatchTile,
    epilogue: EpilogueKind,
    m: u32,
    n: u32,
    k: u32,
) PlanError!DispatchPlan {
    const sel = try selectGemvGraph(weight_format, batch_tile, epilogue);
    if (m == 0 or n == 0 or k == 0) {
        return error.InvalidShape;
    }
    if ((k % sel.tile.k_quantum) != 0) {
        return error.InvalidShape;
    }
    const tn = ceilDivPos(n, sel.tile.bn);
    const tm = ceilDivPos(m, sel.tile.bm);
    return .{
        .selection = sel,
        .params = .{
            .m_dim = m,
            .n_dim = n,
            .k_dim = k,
        },
        .grid = .{ tn, tm, 1 },
        .tg = .{ sel.tile.nsg * SIMD_WIDTH, 1, 1 },
    };
}

pub fn kernelBundle(graph_id: GraphId) qs.KernelBundle {
    return switch (graph_id) {
        .gemm_i8_b256f_bf16 => .{
            .fn_name_z = fusion_gen.nax_gemm_i8_b256f_bf16_metal_fn,
            .msl_source = fusion_gen.nax_gemm_i8_b256f_bf16_metal_msl,
            .math_mode = fusion_gen.nax_gemm_i8_b256f_bf16_metal_math_mode,
        },
        .w8a16_b256f_bf16 => .{
            .fn_name_z = fusion_gen.nax_w8a16_b256f_bf16_metal_fn,
            .msl_source = fusion_gen.nax_w8a16_b256f_bf16_metal_msl,
            .math_mode = fusion_gen.nax_w8a16_b256f_bf16_metal_math_mode,
        },
        .gemm_hint4l_g16_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemm_hint4l_g16_bf16_metal_math_mode,
        },
        .gemm_hint4l_g16_residual_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_gemm_hint4l_g16_residual_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemm_hint4l_g16_residual_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemm_hint4l_g16_residual_bf16_metal_math_mode,
        },
        .gemm_b256f_bias_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_gemm_b256f_bias_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemm_b256f_bias_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemm_b256f_bias_bf16_metal_math_mode,
        },
        .gemv_hint4l_g16_m1_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_math_mode,
        },
        .gemv_hint4l_g16_m1_residual_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_hint4l_g16_m1_residual_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_hint4l_g16_m1_residual_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_hint4l_g16_m1_residual_bf16_metal_math_mode,
        },
    };
}

pub fn compileAndValidatePipeline(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    selection: GraphSelection,
) (qs.Error || OccupancyError)!CompiledPipeline {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) {
        return error.UnsupportedOperation;
    }
    const pso = try qs.precompiled_catalog.compileUnitBundle(cache, dev, kernelBundle(selection.graph_id));
    const metrics = psoMetrics(pso);
    try validatePsoOccupancy(metrics, selection.occupancy);
    return .{
        .pso = pso,
        .metrics = metrics,
    };
}

pub const NaxInt8Arg = enum(u8) {
    x_main = 0,
    x_scales = 1,
    w0 = 2,
    w1 = 3,
    w2 = 4,
    epilogue_buf = 5,
    y_out = 6,
};

pub const NaxInt8Route = enum(u8) {
    metal = 0,
};

pub const NaxInt8ContractScalars = struct {
    core_kind: CoreKind,
    activation_kind: ActivationKind,
    weight_format: WeightFormat,
    epilogue: EpilogueKind,
};

pub const NaxInt8Dims = struct {
    m: u32,
    n: u32,
    k: u32,
};

fn expectedDenseActivationKind(weight_format: WeightFormat) ActivationKind {
    return switch (weight_format) {
        .b256f, .hint4l_g16_h256 => .int8_b256f,
        .w8a16_b256f => .bf16,
    };
}

fn validatePackedByteMatrix(
    wf: op_contract.ArgFacts,
    rows: u64,
    row_bytes: u64,
) op_contract.Error!u64 {
    if (wf.dtype != .uint8) return error.InvalidDType;
    const total = try op_contract.checkedMulU64(rows, row_bytes);
    if (wf.ndim == 2) {
        const d0 = try op_contract.checkedPosDimU32(wf.shape[0]);
        const d1 = try op_contract.checkedPosDimU32(wf.shape[1]);
        if (@as(u64, d0) != rows or @as(u64, d1) != row_bytes) return error.InvalidShape;
        return total;
    }
    if (wf.ndim == 1) {
        const d0 = try op_contract.checkedPosDimU32(wf.shape[0]);
        if (@as(u64, d0) != total) return error.InvalidShape;
        return total;
    }
    return error.InvalidShape;
}

fn naxInt8Dims(
    facts: *const op_contract.Facts(NaxInt8Arg),
    scalars: NaxInt8ContractScalars,
) op_contract.Error!op_contract.Need(NaxInt8Arg, NaxInt8Dims) {
    const want_act: ActivationKind = switch (scalars.core_kind) {
        .dense_gemm => expectedDenseActivationKind(scalars.weight_format),
        .decode_gemv => .bf16,
    };
    if (scalars.activation_kind != want_act) {
        return error.InvalidDType;
    }

    const xf = facts.get(.x_main) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;
    const w0f = facts.get(.w0) orelse return error.InvalidShape;
    if (xf.ndim != 2 or yf.ndim != 2) return error.InvalidShape;

    const m = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const ym = try op_contract.checkedPosDimU32(yf.shape[0]);
    const n = try op_contract.checkedPosDimU32(yf.shape[1]);
    if (ym != m) return error.InvalidShape;

    const m64: u64 = m;
    const n64: u64 = n;
    const k64: u64 = k;
    const x_elems = try op_contract.checkedMulU64(m64, k64);
    const y_elems = try op_contract.checkedMulU64(m64, n64);

    var xs_elems: u64 = 0;
    switch (scalars.activation_kind) {
        .int8_b256f => {
            if (xf.dtype != .int8) return error.InvalidDType;
            if ((k % 256) != 0) return error.InvalidShape;
            const nb: u32 = k / 256;
            const xsf = facts.get(.x_scales) orelse return error.InvalidShape;
            if (xsf.dtype != .float32) return error.InvalidDType;
            if (xsf.ndim != 2) return error.InvalidShape;
            if (try op_contract.checkedPosDimU32(xsf.shape[0]) != nb or
                try op_contract.checkedPosDimU32(xsf.shape[1]) != m)
            {
                return error.InvalidShape;
            }
            xs_elems = try op_contract.checkedMulU64(nb, m64);
        },
        .bf16 => {
            if (xf.dtype != .bfloat16) return error.InvalidDType;
            if (facts.get(.x_scales) != null) return error.InvalidShape;
            if ((k % 256) != 0) return error.InvalidShape;
        },
    }

    var w0_elems: u64 = 0;
    var w1_elems: u64 = 0;
    var w2_elems: u64 = 0;

    switch (scalars.weight_format) {
        .b256f, .w8a16_b256f => {
            if ((k % 256) != 0) return error.InvalidShape;
            if (facts.get(.w2) != null) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            if (w0f.dtype != .int8 or w1f.dtype != .float32) return error.InvalidDType;
            if (w0f.ndim != 2 or w1f.ndim != 2) return error.InvalidShape;
            const nb: u32 = k / 256;
            if (try op_contract.checkedPosDimU32(w0f.shape[0]) != n or
                try op_contract.checkedPosDimU32(w0f.shape[1]) != k)
            {
                return error.InvalidShape;
            }
            if (try op_contract.checkedPosDimU32(w1f.shape[0]) != nb or
                try op_contract.checkedPosDimU32(w1f.shape[1]) != n)
            {
                return error.InvalidShape;
            }
            w0_elems = try op_contract.checkedMulU64(n64, k64);
            w1_elems = try op_contract.checkedMulU64(nb, n64);
        },
        .hint4l_g16_h256 => {
            if ((k % 256) != 0) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            const w2f = facts.get(.w2) orelse return error.InvalidShape;
            if (w1f.dtype != .uint64 or w2f.dtype != .float32) return error.InvalidDType;
            if (w1f.ndim != 2 or w2f.ndim != 2) return error.InvalidShape;
            const nb: u32 = k / 256;
            w0_elems = try validatePackedByteMatrix(w0f, n64, k64 / 2);
            if (try op_contract.checkedPosDimU32(w1f.shape[0]) != n or
                try op_contract.checkedPosDimU32(w1f.shape[1]) != nb)
            {
                return error.InvalidShape;
            }
            if (try op_contract.checkedPosDimU32(w2f.shape[0]) != nb or
                try op_contract.checkedPosDimU32(w2f.shape[1]) != n)
            {
                return error.InvalidShape;
            }
            w1_elems = try op_contract.checkedMulU64(n64, nb);
            w2_elems = try op_contract.checkedMulU64(nb, n64);
        },
    }

    var epi_elems: u64 = 0;
    switch (scalars.epilogue) {
        .none => {
            if (facts.get(.epilogue_buf) != null) return error.InvalidShape;
        },
        .residual_add => {
            const ef = facts.get(.epilogue_buf) orelse return error.InvalidShape;
            if (ef.dtype != .bfloat16) return error.InvalidDType;
            if (ef.ndim != 2 or
                try op_contract.checkedPosDimU32(ef.shape[0]) != m or
                try op_contract.checkedPosDimU32(ef.shape[1]) != n)
            {
                return error.InvalidShape;
            }
            epi_elems = y_elems;
        },
        .bias_add => {
            const ef = facts.get(.epilogue_buf) orelse return error.InvalidShape;
            if (ef.dtype != .bfloat16) return error.InvalidDType;
            if (ef.ndim != 1 or try op_contract.checkedPosDimU32(ef.shape[0]) != n) {
                return error.InvalidShape;
            }
            epi_elems = n64;
        },
    }

    return .{
        .dims = .{ .m = m, .n = n, .k = k },
        .elems = .init(.{
            .x_main = x_elems,
            .x_scales = xs_elems,
            .w0 = w0_elems,
            .w1 = w1_elems,
            .w2 = w2_elems,
            .epilogue_buf = epi_elems,
            .y_out = y_elems,
        }),
    };
}

const SHARED_CONTRACT_ARGS: std.enums.EnumArray(NaxInt8Arg, op_contract.ArgContract(NaxInt8Route)) = .init(.{
    .x_main = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.fromSlice(&.{ .int8, .bfloat16 }),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .x_scales = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.only(.float32),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .w0 = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.range(1, 2),
        .dtypes = op_contract.DTypeSet.fromSlice(&.{ .int8, .uint8, .uint32 }),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .w1 = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.range(1, 2),
        .dtypes = op_contract.DTypeSet.fromSlice(&.{ .float32, .uint8, .uint32, .uint64 }),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .w2 = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.only(.float32),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .epilogue_buf = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.range(1, 2),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .y_out = .{
        .role = .buffer_wo,
        .required = true,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
});

pub fn graphContract(comptime graph_id: GraphId) op_contract.OpContract(
    NaxInt8Arg,
    NaxInt8Route,
    NaxInt8ContractScalars,
    NaxInt8Dims,
) {
    const sel = SUPPORTED_COMPOSITIONS[@intFromEnum(graph_id)];
    return .{
        .args = SHARED_CONTRACT_ARGS,
        .kernels = .init(.{
            .metal = &.{sel.kernel_symbol},
        }),
        .dims = naxInt8Dims,
    };
}

comptime {
    @setEvalBranchQuota(100_000);
    for (std.enums.values(GraphId)) |gid| {
        const c = graphContract(gid);
        op_contract.assertValidDecl(&c);
    }
}

fn validateForDenseOrGemv(
    graph_id: GraphId,
    facts: *const op_contract.Facts(NaxInt8Arg),
    scalars: NaxInt8ContractScalars,
) op_contract.Error!op_contract.Validated(NaxInt8Route, NaxInt8Dims) {
    comptime {
        @setEvalBranchQuota(100_000);
    }
    return switch (graph_id) {
        inline else => |gid| blk: {
            const c = comptime graphContract(gid);
            break :blk op_contract.validate(&c, .metal, facts, scalars);
        },
    };
}

fn bufSlot(comptime root: fusion.tree.Root, comptime name: []const u8) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        for (abi.buffers) |b| {
            if (std.mem.eql(u8, b.name, name)) break :blk b.index;
        }
        @compileError("unknown nax_int8 buffer operand: " ++ name);
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        break :blk abi.params_buffer_index;
    };
}

fn setGemmOrGemvParams(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    params: NaxInt8GemmParams,
) qs.Error!void {
    const RootParams = fusion.params.HostParamsType(root);
    const p: RootParams = .{
        .m_dim = params.m_dim,
        .n_dim = params.n_dim,
        .k_dim = params.k_dim,
    };
    try enc.setValue(RootParams, &p, comptime paramsSlot(root));
}

fn weightFacts(weight: WeightSpec) struct {
    w0: op_contract.ArgFacts,
    w1: ?op_contract.ArgFacts,
    w2: ?op_contract.ArgFacts,
} {
    return switch (weight) {
        .b256f => |w| .{ .w0 = w.qweight.facts(), .w1 = w.scales.facts(), .w2 = null },
        .w8a16_b256f => |w| .{ .w0 = w.qweight.facts(), .w1 = w.scales.facts(), .w2 = null },
        .hint4l_g16_h256 => |w| .{ .w0 = w.packed_nibbles.facts(), .w1 = w.mscales.facts(), .w2 = w.scales.facts() },
    };
}

fn encodeDirectInt8(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxInt8Route, NaxInt8Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    act: Int8BlockActivation,
    w_q: qs.Tensor,
    w_s: qs.Tensor,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(act.q, comptime bufSlot(root, "x_q"));
    try enc.setTensorReadOnly(w_q, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(act.scales, comptime bufSlot(root, "x_s"));
    try enc.setTensorReadOnly(w_s, comptime bufSlot(root, "w_s"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try setGemmOrGemvParams(root, enc, plan.params);
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeDirectB256fBias(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxInt8Route, NaxInt8Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    act: Int8BlockActivation,
    w: B256fWeight,
    bias: qs.Tensor,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(act.q, comptime bufSlot(root, "x_q"));
    try enc.setTensorReadOnly(w.qweight, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(act.scales, comptime bufSlot(root, "x_s"));
    try enc.setTensorReadOnly(w.scales, comptime bufSlot(root, "w_s"));
    try enc.setTensorReadOnly(bias, comptime bufSlot(root, "bias"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try setGemmOrGemvParams(root, enc, plan.params);
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeW8a16(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxInt8Route, NaxInt8Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    act: Bf16Activation,
    w: B256fWeight,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(act.data, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(w.qweight, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(w.scales, comptime bufSlot(root, "w_s"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try setGemmOrGemvParams(root, enc, plan.params);
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeHint4Dense(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxInt8Route, NaxInt8Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    act: Int8BlockActivation,
    packed_nibbles: qs.Tensor,
    mscales: qs.Tensor,
    scales: qs.Tensor,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(act.q, comptime bufSlot(root, "x_q"));
    try enc.setTensorReadOnly(packed_nibbles, comptime bufSlot(root, "w_packed"));
    try enc.setTensorReadOnly(mscales, comptime bufSlot(root, "mscales"));
    try enc.setTensorReadOnly(act.scales, comptime bufSlot(root, "x_s"));
    try enc.setTensorReadOnly(scales, comptime bufSlot(root, "w_s"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try setGemmOrGemvParams(root, enc, plan.params);
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeHint4lG16Residual(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxInt8Route, NaxInt8Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    act: Int8BlockActivation,
    w: Hint4lG16Weight,
    residual: qs.Tensor,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(act.q, comptime bufSlot(root, "x_q"));
    try enc.setTensorReadOnly(w.packed_nibbles, comptime bufSlot(root, "w_packed"));
    try enc.setTensorReadOnly(w.mscales, comptime bufSlot(root, "mscales"));
    try enc.setTensorReadOnly(act.scales, comptime bufSlot(root, "x_s"));
    try enc.setTensorReadOnly(w.scales, comptime bufSlot(root, "w_s"));
    try enc.setTensorReadOnly(residual, comptime bufSlot(root, "residual"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try setGemmOrGemvParams(root, enc, plan.params);
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeGemvHint4(
    comptime root: fusion.tree.Root,
    comptime has_residual: bool,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxInt8Route, NaxInt8Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    act: Bf16Activation,
    packed_nibbles: qs.Tensor,
    mscales: qs.Tensor,
    scales: qs.Tensor,
    residual: ?qs.Tensor,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(act.data, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(packed_nibbles, comptime bufSlot(root, "w_packed"));
    try enc.setTensorReadOnly(mscales, comptime bufSlot(root, "mscales"));
    try enc.setTensorReadOnly(scales, comptime bufSlot(root, "w_s"));
    if (has_residual) {
        try enc.setTensorReadOnly(residual.?, comptime bufSlot(root, "residual"));
    }
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try setGemmOrGemvParams(root, enc, plan.params);
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

pub fn encode(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    activation: ActivationSpec,
    weight: WeightSpec,
    epilogue: EpilogueSpec,
    y_out: qs.Tensor,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) {
        return error.UnsupportedOperation;
    }

    const selection = try selectGraph(weight.format(), epilogue.kind());

    const x_main_facts: op_contract.ArgFacts = switch (activation) {
        .int8_b256f => |a| a.q.facts(),
        .bf16 => |a| a.data.facts(),
    };
    const x_scales_facts: ?op_contract.ArgFacts = switch (activation) {
        .int8_b256f => |a| a.scales.facts(),
        .bf16 => null,
    };
    const wf = weightFacts(weight);
    const epi_facts: ?op_contract.ArgFacts = switch (epilogue) {
        .none => null,
        .residual_add => |e| e.residual.facts(),
        .bias_add => |e| e.bias.facts(),
    };

    const facts: op_contract.Facts(NaxInt8Arg) = .init(.{
        .x_main = x_main_facts,
        .x_scales = x_scales_facts,
        .w0 = wf.w0,
        .w1 = wf.w1,
        .w2 = wf.w2,
        .epilogue_buf = epi_facts,
        .y_out = y_out.facts(),
    });
    const v = try validateForDenseOrGemv(selection.graph_id, &facts, .{
        .core_kind = .dense_gemm,
        .activation_kind = activation.kind(),
        .weight_format = weight.format(),
        .epilogue = epilogue.kind(),
    });

    const plan = try planDispatch(weight.format(), epilogue.kind(), v.dims.m, v.dims.n, v.dims.k);
    const compiled = try compileAndValidatePipeline(dev, cache, selection);

    switch (selection.graph_id) {
        .gemm_i8_b256f_bf16 => try encodeDirectInt8(
            graphs.graph_nax_gemm_i8_b256f_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            activation.int8_b256f,
            weight.b256f.qweight,
            weight.b256f.scales,
            y_out,
        ),
        .w8a16_b256f_bf16 => try encodeW8a16(
            graphs.graph_nax_w8a16_b256f_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            activation.bf16,
            weight.w8a16_b256f,
            y_out,
        ),
        .gemm_hint4l_g16_bf16 => try encodeHint4Dense(
            graphs.graph_nax_int8_gemm_hint4l_g16_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            activation.int8_b256f,
            weight.hint4l_g16_h256.packed_nibbles,
            weight.hint4l_g16_h256.mscales,
            weight.hint4l_g16_h256.scales,
            y_out,
        ),
        .gemm_hint4l_g16_residual_bf16 => try encodeHint4lG16Residual(
            graphs.graph_nax_int8_gemm_hint4l_g16_residual_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            activation.int8_b256f,
            weight.hint4l_g16_h256,
            epilogue.residual_add.residual,
            y_out,
        ),
        .gemm_b256f_bias_bf16 => try encodeDirectB256fBias(
            graphs.graph_nax_int8_gemm_b256f_bias_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            activation.int8_b256f,
            weight.b256f,
            epilogue.bias_add.bias,
            y_out,
        ),
        .gemv_hint4l_g16_m1_bf16, .gemv_hint4l_g16_m1_residual_bf16 => return error.UnsupportedComposition,
    }

    return .{
        .plan = plan,
        .metrics = compiled.metrics,
    };
}

pub fn encodeGemv(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    batch_tile: GemvBatchTile,
    activation: Bf16Activation,
    weight: WeightSpec,
    epilogue: EpilogueSpec,
    y_out: qs.Tensor,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) {
        return error.UnsupportedOperation;
    }

    const selection = try selectGemvGraph(weight.format(), batch_tile, epilogue.kind());
    const wf = weightFacts(weight);
    const epi_facts: ?op_contract.ArgFacts = switch (epilogue) {
        .none => null,
        .residual_add => |e| e.residual.facts(),
        .bias_add => |e| e.bias.facts(),
    };

    const facts: op_contract.Facts(NaxInt8Arg) = .init(.{
        .x_main = activation.data.facts(),
        .x_scales = null,
        .w0 = wf.w0,
        .w1 = wf.w1,
        .w2 = wf.w2,
        .epilogue_buf = epi_facts,
        .y_out = y_out.facts(),
    });
    const v = try validateForDenseOrGemv(selection.graph_id, &facts, .{
        .core_kind = .decode_gemv,
        .activation_kind = .bf16,
        .weight_format = weight.format(),
        .epilogue = epilogue.kind(),
    });

    const plan = try planGemvDispatch(weight.format(), batch_tile, epilogue.kind(), v.dims.m, v.dims.n, v.dims.k);
    const compiled = try compileAndValidatePipeline(dev, cache, selection);

    switch (selection.graph_id) {
        .gemv_hint4l_g16_m1_bf16 => try encodeGemvHint4(
            graphs.graph_nax_int8_gemv_hint4l_g16_m1_bf16.single,
            false,
            enc,
            v,
            compiled.pso,
            plan,
            activation,
            weight.hint4l_g16_h256.packed_nibbles,
            weight.hint4l_g16_h256.mscales,
            weight.hint4l_g16_h256.scales,
            null,
            y_out,
        ),
        .gemv_hint4l_g16_m1_residual_bf16 => try encodeGemvHint4(
            graphs.graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16.single,
            true,
            enc,
            v,
            compiled.pso,
            plan,
            activation,
            weight.hint4l_g16_h256.packed_nibbles,
            weight.hint4l_g16_h256.mscales,
            weight.hint4l_g16_h256.scales,
            epilogue.residual_add.residual,
            y_out,
        ),
        else => return error.UnsupportedComposition,
    }

    return .{
        .plan = plan,
        .metrics = compiled.metrics,
    };
}

// ── Host Unit Tests ──────────────────────────────────────────────────────────

test "nax_int8 dispatch: zero defaults on all public descriptor and contract structs" {
    inline for (.{
        Int8BlockActivation,
        Bf16Activation,
        B256fWeight,
        Hint4lG16Weight,
        ResidualEpilogue,
        BiasEpilogue,
        TileSpec,
        OccupancyContract,
        PsoMetrics,
        GraphSelection,
        DispatchPlan,
        CompiledPipeline,
        DispatchResult,
        NaxInt8ContractScalars,
        NaxInt8Dims,
    }) |T| {
        const si = @typeInfo(T).@"struct";
        inline for (si.field_attrs) |fa| {
            try std.testing.expect(fa.default_value_ptr == null);
        }
    }
}

test "nax_int8 dispatch: selectGraph and selectGemvGraph cover all 7 Step.linear compositions" {
    try std.testing.expectEqual(GraphId.gemm_i8_b256f_bf16, (try selectGraph(.b256f, .none)).graph_id);
    try std.testing.expectEqual(GraphId.gemm_b256f_bias_bf16, (try selectGraph(.b256f, .bias_add)).graph_id);
    try std.testing.expectEqual(GraphId.w8a16_b256f_bf16, (try selectGraph(.w8a16_b256f, .none)).graph_id);
    try std.testing.expectEqual(GraphId.gemm_hint4l_g16_bf16, (try selectGraph(.hint4l_g16_h256, .none)).graph_id);
    try std.testing.expectEqual(GraphId.gemm_hint4l_g16_residual_bf16, (try selectGraph(.hint4l_g16_h256, .residual_add)).graph_id);
    try std.testing.expectEqual(GraphId.gemv_hint4l_g16_m1_bf16, (try selectGemvGraph(.hint4l_g16_h256, .m1, .none)).graph_id);
    try std.testing.expectEqual(GraphId.gemv_hint4l_g16_m1_residual_bf16, (try selectGemvGraph(.hint4l_g16_h256, .m1, .residual_add)).graph_id);

    try std.testing.expectError(error.UnsupportedComposition, selectGraph(.b256f, .residual_add));
    try std.testing.expectError(error.UnsupportedComposition, selectGraph(.w8a16_b256f, .bias_add));
    try std.testing.expectError(error.UnsupportedComposition, selectGraph(.hint4l_g16_h256, .bias_add));
    try std.testing.expectError(error.UnsupportedComposition, selectGemvGraph(.b256f, .m1, .none));
    try std.testing.expectError(error.UnsupportedComposition, selectGemvGraph(.hint4l_g16_h256, .m1, .bias_add));

    for (SUPPORTED_COMPOSITIONS) |sel| {
        const b = kernelBundle(sel.graph_id);
        try std.testing.expectEqualStrings(sel.kernel_symbol, b.fn_name_z);
        try std.testing.expect(b.msl_source != null and b.msl_source.?.len > 0);
    }
}

test "nax_int8 dispatch: planDispatch and planGemvDispatch grid math and refusals" {
    const p_dense = try planDispatch(.b256f, .none, 64, 256, 256);
    try std.testing.expectEqual([3]u32{ 2, 1, 1 }, p_dense.grid);
    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, p_dense.tg);

    const p_gemv = try planGemvDispatch(.hint4l_g16_h256, .m1, .residual_add, 3, 64, 512);
    try std.testing.expectEqual([3]u32{ 8, 3, 1 }, p_gemv.grid);
    try std.testing.expectEqual([3]u32{ 128, 1, 1 }, p_gemv.tg);

    try std.testing.expectError(error.InvalidShape, planDispatch(.b256f, .none, 0, 128, 256));
    try std.testing.expectError(error.InvalidShape, planDispatch(.b256f, .none, 64, 128, 128));
    try std.testing.expectError(error.InvalidShape, planGemvDispatch(.hint4l_g16_h256, .m1, .none, 1, 64, 128));
}

test "nax_int8 dispatch: validatePsoOccupancy positive and negative boundary cases" {
    try validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 128,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = 16384,
    }, OCCUPANCY_CONTRACT_NSG4);
    try validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 256,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = 16384,
    }, OCCUPANCY_CONTRACT_NSG8);
    try validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 1024,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = 14336,
    }, OCCUPANCY_CONTRACT_NSG4);

    try std.testing.expectError(error.OccupancyFloorFailed, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 127,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = 14336,
    }, OCCUPANCY_CONTRACT_NSG4));
    try std.testing.expectError(error.OccupancyFloorFailed, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 255,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = 6144,
    }, OCCUPANCY_CONTRACT_NSG8));
    try std.testing.expectError(error.ThreadgroupSramExceeded, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 1024,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = 16385,
    }, OCCUPANCY_CONTRACT_NSG4));
    try std.testing.expectError(error.OccupancyFloorFailed, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 1024,
        .thread_execution_width = 0,
        .static_tg_memory_bytes = 1024,
    }, OCCUPANCY_CONTRACT_NSG4));
    try std.testing.expectError(error.OccupancyFloorFailed, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 1024,
        .thread_execution_width = 64,
        .static_tg_memory_bytes = 1024,
    }, OCCUPANCY_CONTRACT_NSG4));
    // Fail-closed on unavailable static_tg_memory_bytes (`null`, e.g., ABI v2 plugin boundary).
    try std.testing.expectError(error.OccupancyFloorFailed, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 1024,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = null,
    }, OCCUPANCY_CONTRACT_NSG4));
    try std.testing.expectError(error.OccupancyFloorFailed, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 1024,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = null,
    }, OCCUPANCY_CONTRACT_NSG8));
    {
        // Synthetic qs.Pipeline without static_tg_memory_bytes (mirroring ABI v2 plugin) must fail closed.
        const dummy_vt: qs.backend.VTable = undefined;
        const plugin_pso: qs.Pipeline = .{
            .vt = &dummy_vt,
            .raw = @ptrFromInt(0x1000),
            .max_tg_threads = 1024,
            .simd_width = 32,
            .static_tg_memory_bytes = null,
            .math_mode = .precise,
        };
        const m = psoMetrics(plugin_pso);
        try std.testing.expectEqual(@as(?u32, null), m.static_tg_memory_bytes);
        try std.testing.expectError(error.OccupancyFloorFailed, validatePsoOccupancy(m, OCCUPANCY_CONTRACT_NSG4));
    }

    try std.testing.expectError(error.OccupancyFloorFailed, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 1024,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = 0,
    }, .{
        .required_tg_threads = 0,
        .required_simdgroups = 4,
        .max_static_tg_sram_bytes = 16384,
    }));
}

test "nax_int8 dispatch: op_contract validates dense and GEMV shapes, dtypes, aliasing, and ticket scope" {
    // 1. Dense HINT4L_G16 + Residual
    const xq_t = try qs.Tensor.initContiguous(@ptrFromInt(0x10000), 0, null, &.{ 37, 512 }, .int8);
    const xs_t = try qs.Tensor.initContiguous(@ptrFromInt(0x20000), 0, null, &.{ 2, 37 }, .float32);
    const wp_t = try qs.Tensor.initContiguous(@ptrFromInt(0x30000), 0, null, &.{ 71, 256 }, .uint8);
    const ms_t = try qs.Tensor.initContiguous(@ptrFromInt(0x40000), 0, null, &.{ 71, 2 }, .uint64);
    const ws_t = try qs.Tensor.initContiguous(@ptrFromInt(0x50000), 0, null, &.{ 2, 71 }, .float32);
    const res_t = try qs.Tensor.initContiguous(@ptrFromInt(0x60000), 0, null, &.{ 37, 71 }, .bfloat16);
    const y_t = try qs.Tensor.initContiguous(@ptrFromInt(0x70000), 0, null, &.{ 37, 71 }, .bfloat16);

    const ok_facts: op_contract.Facts(NaxInt8Arg) = .init(.{
        .x_main = xq_t.facts(),
        .x_scales = xs_t.facts(),
        .w0 = wp_t.facts(),
        .w1 = ms_t.facts(),
        .w2 = ws_t.facts(),
        .epilogue_buf = res_t.facts(),
        .y_out = y_t.facts(),
    });
    const h4_res_contract = comptime graphContract(.gemm_hint4l_g16_residual_bf16);
    const v = try op_contract.validate(&h4_res_contract, .metal, &ok_facts, .{
        .core_kind = .dense_gemm,
        .activation_kind = .int8_b256f,
        .weight_format = .hint4l_g16_h256,
        .epilogue = .residual_add,
    });
    try std.testing.expectEqual(@as(u32, 37), v.dims.m);
    try std.testing.expectEqual(@as(u32, 71), v.dims.n);
    try std.testing.expectEqual(@as(u32, 512), v.dims.k);
    try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.nax_int8_gemm_hint4l_g16_residual_bf16_metal_fn));
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.nax_gemm_i8_b256f_bf16_metal_fn)),
    );

    // Refuses non-contiguous input and aliased residual/y_out
    var bad_x = xq_t;
    bad_x.strides[0] = 1024;
    const strided_facts: op_contract.Facts(NaxInt8Arg) = .init(.{
        .x_main = bad_x.facts(),
        .x_scales = xs_t.facts(),
        .w0 = wp_t.facts(),
        .w1 = ms_t.facts(),
        .w2 = ws_t.facts(),
        .epilogue_buf = res_t.facts(),
        .y_out = y_t.facts(),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&h4_res_contract, .metal, &strided_facts, .{
        .core_kind = .dense_gemm,
        .activation_kind = .int8_b256f,
        .weight_format = .hint4l_g16_h256,
        .epilogue = .residual_add,
    }));

    const aliased_facts: op_contract.Facts(NaxInt8Arg) = .init(.{
        .x_main = xq_t.facts(),
        .x_scales = xs_t.facts(),
        .w0 = wp_t.facts(),
        .w1 = ms_t.facts(),
        .w2 = ws_t.facts(),
        .epilogue_buf = y_t.facts(),
        .y_out = y_t.facts(),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&h4_res_contract, .metal, &aliased_facts, .{
        .core_kind = .dense_gemm,
        .activation_kind = .int8_b256f,
        .weight_format = .hint4l_g16_h256,
        .epilogue = .residual_add,
    }));

    // 2. Wave-31B GEMV M=1 HINT4L_G16 contract
    const gx_t = try qs.Tensor.initContiguous(@ptrFromInt(0x210000), 0, null, &.{ 1, 512 }, .bfloat16);
    const gy_t = try qs.Tensor.initContiguous(@ptrFromInt(0x240000), 0, null, &.{ 1, 71 }, .bfloat16);
    const gemv_facts: op_contract.Facts(NaxInt8Arg) = .init(.{
        .x_main = gx_t.facts(),
        .x_scales = null,
        .w0 = wp_t.facts(),
        .w1 = ms_t.facts(),
        .w2 = ws_t.facts(),
        .epilogue_buf = null,
        .y_out = gy_t.facts(),
    });
    const gemv_c = comptime graphContract(.gemv_hint4l_g16_m1_bf16);
    const gv = try op_contract.validate(&gemv_c, .metal, &gemv_facts, .{
        .core_kind = .decode_gemv,
        .activation_kind = .bf16,
        .weight_format = .hint4l_g16_h256,
        .epilogue = .none,
    });
    try std.testing.expectEqual(@as(u32, 1), gv.dims.m);
    try std.testing.expectEqual(@as(u32, 71), gv.dims.n);
    try std.testing.expectEqual(@as(u32, 512), gv.dims.k);
    try op_contract.checkBind(gv.ticket(), op_contract.pipelineKernelId(fusion_gen.nax_int8_gemv_hint4l_g16_m1_bf16_metal_fn));

    // 3. Every multi-byte argument on every GraphId contract rejects odd byte_offset (1) before dims.
    comptime @setEvalBranchQuota(2_000_000);
    inline for (std.enums.values(GraphId)) |gid| {
        const gc = comptime graphContract(gid);
        const ProbeC = op_contract.OpContract(NaxInt8Arg, NaxInt8Route, *bool, void);
        const probeDims = struct {
            fn call(f: *const op_contract.Facts(NaxInt8Arg), called: *bool) op_contract.Error!op_contract.Need(NaxInt8Arg, void) {
                called.* = true;
                var elems: std.enums.EnumArray(NaxInt8Arg, u64) = undefined;
                inline for (std.enums.values(NaxInt8Arg)) |a| {
                    elems.set(a, if (f.get(a)) |af| try op_contract.checkedElemCount(af) else 0);
                }
                return .{ .dims = {}, .elems = elems };
            }
        }.call;
        const pc: ProbeC = comptime .{
            .args = gc.args,
            .index = gc.index,
            .kernels = gc.kernels,
            .dims = probeDims,
        };
        var base: op_contract.Facts(NaxInt8Arg) = undefined;
        const ones: [op_contract.MAX_DIMS]i32 = @splat(1);
        inline for (std.enums.values(NaxInt8Arg), 0..) |a, idx| {
            const sp = comptime gc.args.get(a);
            const dt = comptime blk: {
                var best: ?qs.DType = null;
                for (std.enums.values(qs.DType)) |d| {
                    if (sp.dtypes.contains(d) and (best == null or d.byteSize() > best.?.byteSize())) best = d;
                }
                break :blk best.?;
            };
            const t = try qs.Tensor.initContiguous(@ptrFromInt(0x300000 + (idx + 1) * 0x10000), 0, null, ones[0..sp.rank.min], dt);
            base.set(a, t.facts());
        }
        var called = false;
        _ = try op_contract.validate(&pc, .metal, &base, &called);
        try std.testing.expect(called);
        inline for (std.enums.values(NaxInt8Arg), 0..) |a, idx| {
            const sp = comptime gc.args.get(a);
            const f = base.get(a).?;
            const req = op_contract.requiredAlignBytes(sp.dtypes, sp.align_bytes, f.dtype);
            if (req > 1) {
                var bad = base;
                const bt = try qs.Tensor.initContiguous(@ptrFromInt(0x300000 + (idx + 1) * 0x10000), 1, null, ones[0..sp.rank.min], f.dtype);
                bad.set(a, bt.facts());
                called = false;
                try std.testing.expectError(error.InvalidShape, op_contract.validate(&pc, .metal, &bad, &called));
                try std.testing.expect(!called);
            }
        }
    }

    _ = .{ &compileAndValidatePipeline, &encode, &encodeGemv };
}
