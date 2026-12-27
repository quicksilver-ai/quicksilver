// SPDX-License-Identifier: Apache-2.0
//! Single-owner typed runtime dispatch and Metal PSO occupancy-floor gate for
//! composable Apple Metal 4.0 NAX BF16 graphs (`quickgroup-nax-bf16`).
//!
//! Design invariants:
//! - Zero default field values on all public descriptor and contract structs.
//! - Exhaustive `(CoreKind, WeightFormat, EpilogueKind)` selection table covering
//!   all 6 generated Step.linear graphs (4 BM=64 matmul, 2 BM=16 narrow in-TG
//!   Split-K=2 decode); unsupported compositions fail closed with
//!   `error.UnsupportedComposition` (zero silent fallback).
//! - Live Metal PSO occupancy-floor gate validates `maxTotalThreadsPerThreadgroup`,
//!   `threadExecutionWidth`, and a reported (`non-null`)
//!   `staticThreadgroupMemoryLength <= 16384` before encoding any dispatch.
//! - Buffer binding slots and `NaxBf16GemmParams` layout come directly from
//!   `quickgroup_fusion` ABI derivation and `qs_fusion_generated`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("qs_fusion_generated");

const op_contract = qs.op_contract;
const graphs = @import("graphs.zig");

pub const NaxBf16GemmParams = graphs.NaxBf16GemmParams;

pub const SIMD_WIDTH: u32 = 32;
pub const REQUIRED_SIMDGROUPS: u32 = 4;
pub const REQUIRED_TG_THREADS: u32 = REQUIRED_SIMDGROUPS * SIMD_WIDTH;
pub const MAX_STATIC_TG_SRAM_BYTES: u32 = 16384;

pub const CoreKind = enum(u8) {
    /// Standard BM=64, BN=64, BK=32, NSG=4, SPLIT_K=1 (`NaxBf16MatmulCore`).
    matmul_bm64,
    /// Narrow small-M / in-TG Split-K=2 BM=16, BN=64, BK=32, NSG=4 (`NaxBf16NarrowDecodeCore`).
    narrow_bm16,
};

pub const WeightFormat = enum(u8) {
    dense_bf16_nt,
    mlx_q4_g64,
};

pub const EpilogueKind = enum(u8) {
    residual_add,
    bias_add,
    silu,
};

pub const GraphId = enum(u8) {
    // Standard MatmulCore (BM=64, BN=64, BK=32, NSG=4, SPLIT_K=1) — 4 graphs
    gemm_nt_residual_bf16,
    gemm_nt_bias_bf16,
    gemm_q4_g64_residual_bf16,
    gemm_q4_g64_silu_bf16,
    // Narrow Small-M Decode Core (BM=16, BN=64, BK=32, NSG=4, SPLIT_K=2) — 2 graphs
    narrow_nt_residual_bf16,
    narrow_q4_g64_silu_bf16,
};

pub const DenseWeight = struct {
    weight: qs.Tensor,
};

pub const MlxAffineWeight = struct {
    qweight: qs.Tensor,
    scales: qs.Tensor,
    biases: qs.Tensor,
};

pub const WeightSpec = union(WeightFormat) {
    dense_bf16_nt: DenseWeight,
    mlx_q4_g64: MlxAffineWeight,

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
    residual_add: ResidualEpilogue,
    bias_add: BiasEpilogue,
    silu: void,

    pub fn kind(self: EpilogueSpec) EpilogueKind {
        return std.meta.activeTag(self);
    }
};

pub const TileSpec = struct {
    bm: u32,
    bn: u32,
    bk: u32,
    nsg: u32,
    split_k: u32,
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
    weight_format: WeightFormat,
    epilogue: EpilogueKind,
    kernel_symbol: [:0]const u8,
    tile: TileSpec,
    occupancy: OccupancyContract,
    uses_tgp_staging: bool,
};

pub const DispatchPlan = struct {
    selection: GraphSelection,
    params: NaxBf16GemmParams,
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
    StaticTgMemoryUnknown,
    ThreadgroupSramExceeded,
};

pub const PlanError = SelectError || error{
    InvalidShape,
};

pub const DispatchError = qs.Error || SelectError || OccupancyError;

pub const DEFAULT_OCCUPANCY_CONTRACT: OccupancyContract = .{
    .required_tg_threads = REQUIRED_TG_THREADS,
    .required_simdgroups = REQUIRED_SIMDGROUPS,
    .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES,
};

fn tileFromGraph(comptime g: fusion.tree.Graph, comptime k_quantum: u32) TileSpec {
    const tc = g.single.matmul.tile_config;
    return .{
        .bm = @as(u32, tc.bm),
        .bn = @as(u32, tc.bn),
        .bk = @as(u32, tc.fg),
        .nsg = @as(u32, tc.nsg),
        .split_k = @as(u32, tc.split_k),
        .k_quantum = k_quantum,
    };
}

fn makeSelection(
    comptime graph_id: GraphId,
    comptime core_kind: CoreKind,
    comptime weight_format: WeightFormat,
    comptime epilogue: EpilogueKind,
    comptime kernel_symbol: [:0]const u8,
    comptime g: fusion.tree.Graph,
    comptime k_quantum: u32,
    comptime uses_tgp_staging: bool,
) GraphSelection {
    const tile = tileFromGraph(g, k_quantum);
    return .{
        .graph_id = graph_id,
        .core_kind = core_kind,
        .weight_format = weight_format,
        .epilogue = epilogue,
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

/// Complete static table of all 6 supported composable NAX BF16 Step.linear graphs.
pub const SUPPORTED_COMPOSITIONS = [_]GraphSelection{
    makeSelection(.gemm_nt_residual_bf16, .matmul_bm64, .dense_bf16_nt, .residual_add, fusion_gen.nax_bf16_gemm_nt_residual_bf16_metal_fn, graphs.graph_nax_bf16_gemm_nt_residual_bf16, 1, false),
    makeSelection(.gemm_nt_bias_bf16, .matmul_bm64, .dense_bf16_nt, .bias_add, fusion_gen.nax_bf16_gemm_nt_bias_bf16_metal_fn, graphs.graph_nax_bf16_gemm_nt_bias_bf16, 1, false),
    makeSelection(.gemm_q4_g64_residual_bf16, .matmul_bm64, .mlx_q4_g64, .residual_add, fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_fn, graphs.graph_nax_bf16_gemm_q4_g64_residual_bf16, 64, true),
    makeSelection(.gemm_q4_g64_silu_bf16, .matmul_bm64, .mlx_q4_g64, .silu, fusion_gen.nax_bf16_gemm_q4_g64_silu_bf16_metal_fn, graphs.graph_nax_bf16_gemm_q4_g64_silu_bf16, 64, true),
    makeSelection(.narrow_nt_residual_bf16, .narrow_bm16, .dense_bf16_nt, .residual_add, fusion_gen.nax_bf16_narrow_nt_residual_bf16_metal_fn, graphs.graph_nax_bf16_narrow_nt_residual_bf16, 1, false),
    makeSelection(.narrow_q4_g64_silu_bf16, .narrow_bm16, .mlx_q4_g64, .silu, fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_fn, graphs.graph_nax_bf16_narrow_q4_g64_silu_bf16, 64, true),
};

comptime {
    if (SUPPORTED_COMPOSITIONS.len != 6) {
        @compileError("SUPPORTED_COMPOSITIONS must cover all 6 nax_bf16 graphs");
    }
    if (std.enums.values(GraphId).len != SUPPORTED_COMPOSITIONS.len) {
        @compileError("GraphId enum and SUPPORTED_COMPOSITIONS length mismatch");
    }
    for (SUPPORTED_COMPOSITIONS, 0..) |entry, idx| {
        if (@intFromEnum(entry.graph_id) != idx) {
            @compileError("SUPPORTED_COMPOSITIONS index must match @intFromEnum(entry.graph_id)");
        }
        const expected_bm: u32 = switch (entry.core_kind) {
            .matmul_bm64 => 64,
            .narrow_bm16 => 16,
        };
        const expected_split_k: u32 = switch (entry.core_kind) {
            .matmul_bm64 => 1,
            .narrow_bm16 => 2,
        };
        if (entry.tile.bm != expected_bm or
            entry.tile.bn != 64 or
            entry.tile.bk != 32 or
            entry.tile.nsg != 4 or
            entry.tile.split_k != expected_split_k)
        {
            @compileError("nax_bf16 graph tile geometry drifted from contract");
        }
        if (entry.occupancy.required_tg_threads != 128 or
            entry.occupancy.required_simdgroups != 4 or
            entry.occupancy.max_static_tg_sram_bytes != 16384)
        {
            @compileError("nax_bf16 graph occupancy contract drifted from 128 threads / 4 simdgroups / 16384 B");
        }
    }
    var fusion_nax_bf16_count: usize = 0;
    for (graphs.DEVICE_SMOKE_GRAPHS) |g| {
        if (g.group == .nax_bf16) fusion_nax_bf16_count += 1;
    }
    if (fusion_nax_bf16_count != SUPPORTED_COMPOSITIONS.len) {
        @compileError("SUPPORTED_COMPOSITIONS drifted from nax_bf16/src/graphs.zig DEVICE_SMOKE_GRAPHS nax_bf16 count");
    }
}

/// Exhaustively select the generated `nax_bf16` kernel and occupancy contract for
/// `(core_kind, weight_format, epilogue)`. Fails closed with
/// `error.UnsupportedComposition` for any unsupported triple (zero silent fallback).
pub fn selectGraph(
    core_kind: CoreKind,
    weight_format: WeightFormat,
    epilogue: EpilogueKind,
) SelectError!GraphSelection {
    return switch (core_kind) {
        .matmul_bm64 => switch (weight_format) {
            .dense_bf16_nt => switch (epilogue) {
                .residual_add => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_nt_residual_bf16)],
                .bias_add => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_nt_bias_bf16)],
                .silu => error.UnsupportedComposition,
            },
            .mlx_q4_g64 => switch (epilogue) {
                .residual_add => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_q4_g64_residual_bf16)],
                .silu => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_q4_g64_silu_bf16)],
                .bias_add => error.UnsupportedComposition,
            },
        },
        .narrow_bm16 => switch (weight_format) {
            .dense_bf16_nt => switch (epilogue) {
                .residual_add => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.narrow_nt_residual_bf16)],
                .bias_add, .silu => error.UnsupportedComposition,
            },
            .mlx_q4_g64 => switch (epilogue) {
                .silu => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.narrow_q4_g64_silu_bf16)],
                .residual_add, .bias_add => error.UnsupportedComposition,
            },
        },
    };
}

fn ceilDivPos(a: u32, b: u32) u32 {
    return ((a - 1) / b) + 1;
}

/// Explicit Metal PSO occupancy-floor gate.
/// Refuses pipelines that cannot sustain the required threadgroup size, violate SIMD
/// width alignment/count, fail to report static threadgroup memory length (`null`),
/// or exceed the static threadgroup SRAM ceiling.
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
    const static_tg_bytes = metrics.static_tg_memory_bytes orelse return error.StaticTgMemoryUnknown;
    if (static_tg_bytes > contract.max_static_tg_sram_bytes) {
        return error.ThreadgroupSramExceeded;
    }
}

/// Extract live occupancy metrics from a compiled `qs.Pipeline`.
pub fn psoMetrics(pso: qs.Pipeline) PsoMetrics {
    return .{
        .max_total_threads_per_threadgroup = pso.maxTotalThreadsPerThreadgroup(),
        .thread_execution_width = pso.threadExecutionWidth(),
        .static_tg_memory_bytes = pso.staticThreadgroupMemoryLength(),
    };
}

pub fn planDispatch(
    core_kind: CoreKind,
    weight_format: WeightFormat,
    epilogue: EpilogueKind,
    m: u32,
    n: u32,
    k: u32,
) PlanError!DispatchPlan {
    const sel = try selectGraph(core_kind, weight_format, epilogue);
    if (m == 0 or n == 0 or k == 0) {
        return error.InvalidShape;
    }
    if ((k % sel.tile.k_quantum) != 0) {
        return error.InvalidShape;
    }
    return .{
        .selection = sel,
        .params = .{
            .m_dim = m,
            .n_dim = n,
            .k_dim = k,
        },
        .grid = .{
            ceilDivPos(n, sel.tile.bn),
            ceilDivPos(m, sel.tile.bm),
            1,
        },
        .tg = .{
            SIMD_WIDTH,
            sel.tile.nsg,
            1,
        },
    };
}

/// Look up the generated Metal `KernelBundle` for any selected `GraphId`.
pub fn kernelBundle(graph_id: GraphId) qs.KernelBundle {
    return switch (graph_id) {
        .gemm_nt_residual_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_nt_residual_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_nt_residual_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_nt_residual_bf16_metal_math_mode,
        },
        .gemm_nt_bias_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_nt_bias_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_nt_bias_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_nt_bias_bf16_metal_math_mode,
        },
        .gemm_q4_g64_residual_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_math_mode,
        },
        .gemm_q4_g64_silu_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_q4_g64_silu_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_q4_g64_silu_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_q4_g64_silu_bf16_metal_math_mode,
        },
        .narrow_nt_residual_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_narrow_nt_residual_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_narrow_nt_residual_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_narrow_nt_residual_bf16_metal_math_mode,
        },
        .narrow_q4_g64_silu_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_math_mode,
        },
    };
}

/// Compile (or fetch from cache) the Metal PSO for `selection` and run the live
/// occupancy-floor gate against `selection.occupancy`.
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

pub const NaxBf16Arg = enum(u8) {
    x_in = 0,
    w0 = 1,
    w1 = 2,
    w2 = 3,
    epilogue_buf = 4,
    y_out = 5,
};

pub const NaxBf16Route = enum(u8) {
    metal = 0,
};

pub const NaxBf16ContractScalars = struct {
    weight_format: WeightFormat,
    epilogue: EpilogueKind,
};

pub const NaxBf16Dims = struct {
    m: u32,
    n: u32,
    k: u32,
};

fn naxBf16Dims(
    facts: *const op_contract.Facts(NaxBf16Arg),
    scalars: NaxBf16ContractScalars,
) op_contract.Error!op_contract.Need(NaxBf16Arg, NaxBf16Dims) {
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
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

    var w0_elems: u64 = 0;
    var w1_elems: u64 = 0;
    var w2_elems: u64 = 0;

    switch (scalars.weight_format) {
        .dense_bf16_nt => {
            if (facts.get(.w1) != null or facts.get(.w2) != null) return error.InvalidShape;
            if (w0f.dtype != .bfloat16) return error.InvalidDType;
            if (w0f.ndim != 2) return error.InvalidShape;
            const wn = try op_contract.checkedPosDimU32(w0f.shape[0]);
            const wk = try op_contract.checkedPosDimU32(w0f.shape[1]);
            if (wn != n or wk != k) return error.InvalidShape;
            w0_elems = try op_contract.checkedMulU64(n64, k64);
        },
        .mlx_q4_g64 => {
            if ((k % 64) != 0) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            const w2f = facts.get(.w2) orelse return error.InvalidShape;
            if (w0f.dtype != .uint32 or w1f.dtype != .bfloat16 or w2f.dtype != .bfloat16) {
                return error.InvalidDType;
            }
            if (w0f.ndim != 2 or w1f.ndim != 2 or w2f.ndim != 2) return error.InvalidShape;

            const words_per_row: u32 = k / 8;
            const ng64: u32 = k / 64;

            if (try op_contract.checkedPosDimU32(w0f.shape[0]) != n or
                try op_contract.checkedPosDimU32(w0f.shape[1]) != words_per_row)
            {
                return error.InvalidShape;
            }
            if (try op_contract.checkedPosDimU32(w1f.shape[0]) != n or
                try op_contract.checkedPosDimU32(w1f.shape[1]) != ng64)
            {
                return error.InvalidShape;
            }
            if (try op_contract.checkedPosDimU32(w2f.shape[0]) != n or
                try op_contract.checkedPosDimU32(w2f.shape[1]) != ng64)
            {
                return error.InvalidShape;
            }
            w0_elems = try op_contract.checkedMulU64(n64, words_per_row);
            w1_elems = try op_contract.checkedMulU64(n64, ng64);
            w2_elems = w1_elems;
        },
    }

    var epi_elems: u64 = 0;
    switch (scalars.epilogue) {
        .silu => {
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
            .x_in = x_elems,
            .w0 = w0_elems,
            .w1 = w1_elems,
            .w2 = w2_elems,
            .epilogue_buf = epi_elems,
            .y_out = y_elems,
        }),
    };
}

const SHARED_CONTRACT_ARGS: std.enums.EnumArray(NaxBf16Arg, op_contract.ArgContract(NaxBf16Route)) = .init(.{
    .x_in = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .w0 = .{
        .role = .buffer_ro,
        .required = true,
        .rank = op_contract.Rank.range(1, 2),
        .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .uint32, .uint8 }),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .w1 = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.range(1, 2),
        .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32, .uint8 }),
        .dtype_as = null,
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
    .w2 = .{
        .role = .buffer_ro,
        .required = false,
        .rank = op_contract.Rank.exact(2),
        .dtypes = op_contract.DTypeSet.only(.bfloat16),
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
        .dtype_as = @intFromEnum(NaxBf16Arg.x_in),
        .layout = .init(.{ .metal = .row_contiguous }),
        .extent = .exact,
        .in_place_with = null,
    },
});

/// Build a single-kernel `op_contract` for one dense or narrow NAX BF16 Metal graph.
/// Each graph's ticket authorizes exclusively its own generated kernel symbol.
pub fn graphContract(comptime graph_id: GraphId) op_contract.OpContract(
    NaxBf16Arg,
    NaxBf16Route,
    NaxBf16ContractScalars,
    NaxBf16Dims,
) {
    const sel = SUPPORTED_COMPOSITIONS[@intFromEnum(graph_id)];
    return .{
        .args = SHARED_CONTRACT_ARGS,
        .kernels = .init(.{
            .metal = &.{sel.kernel_symbol},
        }),
        .dims = naxBf16Dims,
    };
}

comptime {
    @setEvalBranchQuota(50_000);
    for (std.enums.values(GraphId)) |gid| {
        const c = graphContract(gid);
        op_contract.assertValidDecl(&c);
    }
}

fn validateForGraph(
    graph_id: GraphId,
    facts: *const op_contract.Facts(NaxBf16Arg),
    scalars: NaxBf16ContractScalars,
) op_contract.Error!op_contract.Validated(NaxBf16Route, NaxBf16Dims) {
    comptime {
        @setEvalBranchQuota(50_000);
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
        @compileError("unknown nax_bf16 buffer operand: " ++ name);
    };
}

fn paramsSlot(comptime root: fusion.tree.Root) u32 {
    return comptime blk: {
        const abi = fusion.params.deriveRootAbiLayout(root, .metal);
        break :blk abi.params_buffer_index;
    };
}

fn encodeDenseWithEpilogue(
    comptime root: fusion.tree.Root,
    comptime epi_slot_name: []const u8,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxBf16Route, NaxBf16Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    x: qs.Tensor,
    w: DenseWeight,
    epi_tensor: qs.Tensor,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(w.weight, comptime bufSlot(root, "w_in"));
    try enc.setTensorReadOnly(epi_tensor, comptime bufSlot(root, epi_slot_name));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxBf16GemmParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeMlxAffine(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxBf16Route, NaxBf16Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    x: qs.Tensor,
    w: MlxAffineWeight,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(w.qweight, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(w.scales, comptime bufSlot(root, "w_scales"));
    try enc.setTensorReadOnly(w.biases, comptime bufSlot(root, "w_biases"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxBf16GemmParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeMlxAffineResidual(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxBf16Route, NaxBf16Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    x: qs.Tensor,
    w: MlxAffineWeight,
    residual: qs.Tensor,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(w.qweight, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(w.scales, comptime bufSlot(root, "w_scales"));
    try enc.setTensorReadOnly(w.biases, comptime bufSlot(root, "w_biases"));
    try enc.setTensorReadOnly(residual, comptime bufSlot(root, "residual"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxBf16GemmParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn weightFacts0(weight: WeightSpec) op_contract.ArgFacts {
    return switch (weight) {
        .dense_bf16_nt => |w| w.weight.facts(),
        .mlx_q4_g64 => |w| w.qweight.facts(),
    };
}

fn weightFacts1(weight: WeightSpec) ?op_contract.ArgFacts {
    return switch (weight) {
        .mlx_q4_g64 => |w| w.scales.facts(),
        .dense_bf16_nt => null,
    };
}

fn weightFacts2(weight: WeightSpec) ?op_contract.ArgFacts {
    return switch (weight) {
        .mlx_q4_g64 => |w| w.biases.facts(),
        .dense_bf16_nt => null,
    };
}

/// Validate tensor shapes/dtypes/contiguity/aliasing, compile and occupancy-gate the
/// live Metal PSO, pack `NaxBf16GemmParams`, and encode any dense (BM=64) or narrow
/// (BM=16 Split-K=2) NAX BF16 dispatch.
pub fn encode(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    core_kind: CoreKind,
    x: qs.Tensor,
    weight: WeightSpec,
    epilogue: EpilogueSpec,
    y_out: qs.Tensor,
) DispatchError!DispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) {
        return error.UnsupportedOperation;
    }

    const selection = try selectGraph(core_kind, weight.format(), epilogue.kind());

    const epi_facts: ?op_contract.ArgFacts = switch (epilogue) {
        .silu => null,
        .residual_add => |e| e.residual.facts(),
        .bias_add => |e| e.bias.facts(),
    };

    const facts: op_contract.Facts(NaxBf16Arg) = .init(.{
        .x_in = x.facts(),
        .w0 = weightFacts0(weight),
        .w1 = weightFacts1(weight),
        .w2 = weightFacts2(weight),
        .epilogue_buf = epi_facts,
        .y_out = y_out.facts(),
    });
    const v = try validateForGraph(selection.graph_id, &facts, .{
        .weight_format = weight.format(),
        .epilogue = epilogue.kind(),
    });

    const plan = try planDispatch(core_kind, weight.format(), epilogue.kind(), v.dims.m, v.dims.n, v.dims.k);
    const compiled = try compileAndValidatePipeline(dev, cache, selection);

    switch (selection.graph_id) {
        .gemm_nt_residual_bf16 => try encodeDenseWithEpilogue(graphs.graph_nax_bf16_gemm_nt_residual_bf16.single, "residual", enc, v, compiled.pso, plan, x, weight.dense_bf16_nt, epilogue.residual_add.residual, y_out),
        .gemm_nt_bias_bf16 => try encodeDenseWithEpilogue(graphs.graph_nax_bf16_gemm_nt_bias_bf16.single, "bias", enc, v, compiled.pso, plan, x, weight.dense_bf16_nt, epilogue.bias_add.bias, y_out),
        .gemm_q4_g64_residual_bf16 => try encodeMlxAffineResidual(graphs.graph_nax_bf16_gemm_q4_g64_residual_bf16.single, enc, v, compiled.pso, plan, x, weight.mlx_q4_g64, epilogue.residual_add.residual, y_out),
        .gemm_q4_g64_silu_bf16 => try encodeMlxAffine(graphs.graph_nax_bf16_gemm_q4_g64_silu_bf16.single, enc, v, compiled.pso, plan, x, weight.mlx_q4_g64, y_out),
        .narrow_nt_residual_bf16 => try encodeDenseWithEpilogue(graphs.graph_nax_bf16_narrow_nt_residual_bf16.single, "residual", enc, v, compiled.pso, plan, x, weight.dense_bf16_nt, epilogue.residual_add.residual, y_out),
        .narrow_q4_g64_silu_bf16 => try encodeMlxAffine(graphs.graph_nax_bf16_narrow_q4_g64_silu_bf16.single, enc, v, compiled.pso, plan, x, weight.mlx_q4_g64, y_out),
    }

    return .{
        .plan = plan,
        .metrics = compiled.metrics,
    };
}

// ── Host Unit Tests ──────────────────────────────────────────────────────────

test "nax_bf16 dispatch: zero defaults on all public descriptor and contract structs" {
    inline for (.{
        DenseWeight,
        MlxAffineWeight,
        ResidualEpilogue,
        BiasEpilogue,
        TileSpec,
        OccupancyContract,
        PsoMetrics,
        GraphSelection,
        DispatchPlan,
        CompiledPipeline,
        DispatchResult,
        NaxBf16ContractScalars,
        NaxBf16Dims,
    }) |T| {
        const si = @typeInfo(T).@"struct";
        inline for (si.field_attrs) |fa| {
            try std.testing.expect(fa.default_value_ptr == null);
        }
    }
    inline for (.{ qs.backend.CompiledKernel, qs.Pipeline }) |CoreT| {
        const idx = std.meta.fieldIndex(CoreT, "static_tg_memory_bytes").?;
        try std.testing.expect(@typeInfo(CoreT).@"struct".field_attrs[idx].default_value_ptr == null);
    }
}

test "nax_bf16 dispatch: selectGraph covers all 6 supported Step.linear compositions" {
    const Expected = struct {
        ck: CoreKind,
        wf: WeightFormat,
        ep: EpilogueKind,
        id: GraphId,
        sym: [:0]const u8,
        bm: u32,
        split_k: u32,
        k_quantum: u32,
        tgp: bool,
    };
    const expected = [_]Expected{
        .{ .ck = .matmul_bm64, .wf = .dense_bf16_nt, .ep = .residual_add, .id = .gemm_nt_residual_bf16, .sym = "qs_fus__nax_bf16_gemm_nt_residual_bf16", .bm = 64, .split_k = 1, .k_quantum = 1, .tgp = false },
        .{ .ck = .matmul_bm64, .wf = .dense_bf16_nt, .ep = .bias_add, .id = .gemm_nt_bias_bf16, .sym = "qs_fus__nax_bf16_gemm_nt_bias_bf16", .bm = 64, .split_k = 1, .k_quantum = 1, .tgp = false },
        .{ .ck = .matmul_bm64, .wf = .mlx_q4_g64, .ep = .residual_add, .id = .gemm_q4_g64_residual_bf16, .sym = "qs_fus__nax_bf16_gemm_q4_g64_residual_bf16", .bm = 64, .split_k = 1, .k_quantum = 64, .tgp = true },
        .{ .ck = .matmul_bm64, .wf = .mlx_q4_g64, .ep = .silu, .id = .gemm_q4_g64_silu_bf16, .sym = "qs_fus__nax_bf16_gemm_q4_g64_silu_bf16", .bm = 64, .split_k = 1, .k_quantum = 64, .tgp = true },
        .{ .ck = .narrow_bm16, .wf = .dense_bf16_nt, .ep = .residual_add, .id = .narrow_nt_residual_bf16, .sym = "qs_fus__nax_bf16_narrow_nt_residual_bf16", .bm = 16, .split_k = 2, .k_quantum = 1, .tgp = false },
        .{ .ck = .narrow_bm16, .wf = .mlx_q4_g64, .ep = .silu, .id = .narrow_q4_g64_silu_bf16, .sym = "qs_fus__nax_bf16_narrow_q4_g64_silu_bf16", .bm = 16, .split_k = 2, .k_quantum = 64, .tgp = true },
    };

    try std.testing.expectEqual(@as(usize, 6), expected.len);
    for (expected) |exp| {
        const sel = try selectGraph(exp.ck, exp.wf, exp.ep);
        try std.testing.expectEqual(exp.id, sel.graph_id);
        try std.testing.expectEqual(exp.ck, sel.core_kind);
        try std.testing.expectEqual(exp.wf, sel.weight_format);
        try std.testing.expectEqual(exp.ep, sel.epilogue);
        try std.testing.expectEqualStrings(exp.sym, sel.kernel_symbol);
        try std.testing.expectEqual(exp.bm, sel.tile.bm);
        try std.testing.expectEqual(@as(u32, 64), sel.tile.bn);
        try std.testing.expectEqual(@as(u32, 32), sel.tile.bk);
        try std.testing.expectEqual(@as(u32, 4), sel.tile.nsg);
        try std.testing.expectEqual(exp.split_k, sel.tile.split_k);
        try std.testing.expectEqual(exp.k_quantum, sel.tile.k_quantum);
        try std.testing.expectEqual(@as(u32, 128), sel.occupancy.required_tg_threads);
        try std.testing.expectEqual(@as(u32, 4), sel.occupancy.required_simdgroups);
        try std.testing.expectEqual(@as(u32, 16384), sel.occupancy.max_static_tg_sram_bytes);
        try std.testing.expectEqual(exp.tgp, sel.uses_tgp_staging);

        const bundle = kernelBundle(sel.graph_id);
        try std.testing.expectEqualStrings(exp.sym, bundle.fn_name_z);
        try std.testing.expect(bundle.msl_source != null and bundle.msl_source.?.len > 0);
    }
}

test "nax_bf16 dispatch: unsupported (CoreKind, WeightFormat, EpilogueKind) triples fail closed" {
    var supported_count: usize = 0;
    var unsupported_count: usize = 0;
    for (std.enums.values(CoreKind)) |ck| {
        for (std.enums.values(WeightFormat)) |wf| {
            for (std.enums.values(EpilogueKind)) |ep| {
                if (selectGraph(ck, wf, ep)) |_| {
                    supported_count += 1;
                } else |err| {
                    try std.testing.expectEqual(error.UnsupportedComposition, err);
                    unsupported_count += 1;
                }
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 6), supported_count);
    try std.testing.expectEqual(@as(usize, 2 * 2 * 3 - 6), unsupported_count);

    try std.testing.expectError(error.UnsupportedComposition, selectGraph(.matmul_bm64, .dense_bf16_nt, .silu));
    try std.testing.expectError(error.UnsupportedComposition, selectGraph(.narrow_bm16, .mlx_q4_g64, .residual_add));
}

test "nax_bf16 dispatch: planDispatch grid math edge cases and refusals" {
    const p_aligned = try planDispatch(.matmul_bm64, .dense_bf16_nt, .residual_add, 128, 256, 64);
    try std.testing.expectEqual([3]u32{ 4, 2, 1 }, p_aligned.grid);
    try std.testing.expectEqual([3]u32{ 32, 4, 1 }, p_aligned.tg);
    try std.testing.expectEqual(@as(u32, 128), p_aligned.params.m_dim);
    try std.testing.expectEqual(@as(u32, 256), p_aligned.params.n_dim);
    try std.testing.expectEqual(@as(u32, 64), p_aligned.params.k_dim);

    const p_odd = try planDispatch(.matmul_bm64, .dense_bf16_nt, .bias_add, 37, 71, 33);
    try std.testing.expectEqual([3]u32{ 2, 1, 1 }, p_odd.grid);

    const p_narrow_1 = try planDispatch(.narrow_bm16, .mlx_q4_g64, .silu, 1, 135, 192);
    try std.testing.expectEqual([3]u32{ 3, 1, 1 }, p_narrow_1.grid);
    try std.testing.expectEqual([3]u32{ 32, 4, 1 }, p_narrow_1.tg);

    try std.testing.expectError(error.InvalidShape, planDispatch(.matmul_bm64, .dense_bf16_nt, .residual_add, 0, 64, 64));
    try std.testing.expectError(error.InvalidShape, planDispatch(.narrow_bm16, .dense_bf16_nt, .residual_add, 16, 0, 64));
    try std.testing.expectError(error.InvalidShape, planDispatch(.narrow_bm16, .dense_bf16_nt, .residual_add, 16, 64, 0));
    try std.testing.expectError(error.InvalidShape, planDispatch(.matmul_bm64, .mlx_q4_g64, .silu, 64, 64, 32));
    try std.testing.expectError(error.UnsupportedComposition, planDispatch(.matmul_bm64, .mlx_q4_g64, .bias_add, 64, 64, 64));
}

test "nax_bf16 dispatch: validatePsoOccupancy positive and negative boundary cases" {
    const contract = DEFAULT_OCCUPANCY_CONTRACT;

    // Explicitly reported 0 B (e.g. dense direct graphs) passes.
    try validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 1024,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = 0,
    }, contract);

    try validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 128,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = 16384,
    }, contract);

    try validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 1024,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = 15360,
    }, contract);

    // Missing/unreported static TG memory (`null`, e.g. C ABI v2 plugin) must fail closed.
    try std.testing.expectError(error.StaticTgMemoryUnknown, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 1024,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = null,
    }, contract));

    try std.testing.expectError(error.OccupancyFloorFailed, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 127,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = 10240,
    }, contract));
    try std.testing.expectError(error.ThreadgroupSramExceeded, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 1024,
        .thread_execution_width = 32,
        .static_tg_memory_bytes = 16385,
    }, contract));
    try std.testing.expectError(error.OccupancyFloorFailed, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 1024,
        .thread_execution_width = 0,
        .static_tg_memory_bytes = 10240,
    }, contract));
    try std.testing.expectError(error.OccupancyFloorFailed, validatePsoOccupancy(.{
        .max_total_threads_per_threadgroup = 1024,
        .thread_execution_width = 64,
        .static_tg_memory_bytes = 10240,
    }, contract));
}

test "nax_bf16 dispatch: C-plugin compile with unreported static TG memory fails closed at occupancy gate" {
    const reg = qs.BackendRegistry;
    const Mock = struct {
        var compile_calls: usize = 0;
        var reported_static_tg: ?u32 = 20480;

        fn deviceInitDefault(cfg: qs.backend.BackendConfig, out_info: *qs.DeviceInfo) qs.Error!*anyopaque {
            var obs: qs.qd_observe.QdObservation = .{
                .max_threadgroup_memory_length = 32768,
                .max_threads_per_threadgroup = 1024,
                .has_unified_memory = 1,
                .supports_apple10 = 1,
                .os_at_least_macos_26_2 = 1,
            };
            const arch = "applegpu_g17s";
            @memcpy(obs.arch_name[0..arch.len], arch);
            if (cfg.metal_language_version >= ((4 << 16) | 1)) {
                obs.os_at_least_macos_27 = 1;
                obs.os_at_least_macos_26 = 1;
                obs.os_at_least_macos_15 = 1;
            } else if (cfg.metal_language_version >= (4 << 16)) {
                obs.os_at_least_macos_26 = 1;
                obs.os_at_least_macos_15 = 1;
            } else if (cfg.metal_language_version >= ((3 << 16) | 2)) {
                obs.os_at_least_macos_15 = 1;
            }
            out_info.* = qs.DeviceInfo.fromMetalObservation(obs);
            return @ptrFromInt(0x1000);
        }
        fn deviceRelease(_: *anyopaque) void {}
        fn streamCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x2000);
        }
        fn streamRelease(_: *anyopaque) void {}
        fn bufferAlloc(_: *anyopaque, _: usize, _: qs.backend.MemoryDomain) qs.Error!qs.backend.RawBuffer {
            return qs.Error.UnsupportedOperation;
        }
        fn bufferWrapHostNoCopy(_: *anyopaque, _: *anyopaque, _: usize) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn bufferRetain(b: *anyopaque) ?*anyopaque {
            return b;
        }
        fn bufferRelease(_: *anyopaque) void {}
        fn copyH2D(_: *anyopaque, _: *anyopaque, _: ?[*]u8, _: usize, _: usize, _: []const u8) qs.Error!void {}
        fn copyD2H(_: *anyopaque, _: []u8, _: *anyopaque, _: ?[*]const u8, _: usize, _: usize) qs.Error!void {}
        fn kernelCompile(_: *anyopaque, _: qs.KernelLanguage, _: []const u8, _: [:0]const u8, _: qs.MathMode) qs.Error!qs.backend.CompiledKernel {
            compile_calls += 1;
            return .{
                .raw = @ptrFromInt(0x3000 + compile_calls * 0x10),
                .max_threads_per_block = 1024,
                .warp_size = 32,
                .static_tg_memory_bytes = reported_static_tg,
            };
        }
        fn kernelRelease(_: *anyopaque) void {}
        fn eventCreate(_: *anyopaque) qs.Error!*anyopaque {
            return @ptrFromInt(0x4000);
        }
        fn eventRelease(_: *anyopaque) void {}
        fn eventValue(_: *anyopaque) u64 {
            return 0;
        }
        fn eventSignalCpu(_: *anyopaque, _: u64) void {}
        fn cmdBegin(_: *anyopaque, _: bool) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdWaitEvent(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdSignalEvent(_: *anyopaque, _: *anyopaque, _: u64) qs.Error!void {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdBeginCompute(_: *anyopaque) qs.Error!*anyopaque {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdAddCompletedHandler(_: *anyopaque, _: qs.backend.CmdCompletedFn, _: ?*anyopaque) qs.Error!void {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdCommitAsync(_: *anyopaque) qs.Error!void {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdWait(_: *anyopaque, _: u64) qs.Error!qs.GpuTiming {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdCommitAndWait(_: *anyopaque, _: u64) qs.Error!qs.GpuTiming {
            return qs.Error.UnsupportedOperation;
        }
        fn cmdRelease(_: *anyopaque) void {}
        fn lastError() []const u8 {
            return "";
        }

        const vtable: qs.backend.VTable = .{
            .kind = .metal,
            .deviceInitDefault = deviceInitDefault,
            .deviceRelease = deviceRelease,
            .deviceArchName = null,
            .captureStart = null,
            .captureStop = null,
            .streamCreate = streamCreate,
            .streamRelease = streamRelease,
            .residencyAdd = null,
            .residencyRemove = null,
            .residencyCommit = null,
            .bufferAlloc = bufferAlloc,
            .bufferWrapHostNoCopy = bufferWrapHostNoCopy,
            .bufferRetain = bufferRetain,
            .bufferRelease = bufferRelease,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .kernelCompile = kernelCompile,
            .kernelCompileFc = null,
            .kernelRegisterPrecompiled = null,
            .kernelRuntimeCompileEntry = null,
            .kernelRelease = kernelRelease,
            .eventCreate = eventCreate,
            .eventRelease = eventRelease,
            .eventValue = eventValue,
            .eventSignalCpu = eventSignalCpu,
            .cmdBegin = cmdBegin,
            .cmdWaitEvent = cmdWaitEvent,
            .cmdSignalEvent = cmdSignalEvent,
            .cmdBeginCompute = cmdBeginCompute,
            .cmdBeginComputeConcurrent = null,
            ._raw_enc_vt = qs.backend.stubVTable(.metal)._raw_enc_vt,
            .cmdAddCompletedHandler = cmdAddCompletedHandler,
            .cmdCommitAsync = cmdCommitAsync,
            .cmdWait = cmdWait,
            .cmdCommitAndWait = cmdCommitAndWait,
            .cmdRelease = cmdRelease,
            .lastError = lastError,
        };
    };

    const sel = try selectGraph(.matmul_bm64, .mlx_q4_g64, .silu);

    Mock.compile_calls = 0;
    Mock.reported_static_tg = 20480;
    const plugin_export = @import("backend_plugin_export");
    const c_vt = plugin_export.exportZigVTable(&Mock.vtable, "0.1.0");
    reg.registerCBridgeForTest(.metal, &c_vt);
    defer reg.registerCBridgeForTest(.metal, null);

    const bridged_vt = try qs.backend.getVTable(.metal);
    var c_info: qs.DeviceInfo = .{};
    const c_raw = try bridged_vt.deviceInitDefault(.{}, &c_info);
    const c_dev: qs.Device = .{
        .vt = bridged_vt,
        .raw = c_raw,
        .info = c_info,
        .env = try qs.config.snapshot(),
    };
    var c_cache = qs.PipelineCache.init(std.testing.allocator);
    defer c_cache.deinit();

    try std.testing.expectError(
        error.StaticTgMemoryUnknown,
        compileAndValidatePipeline(c_dev, &c_cache, sel),
    );
    try std.testing.expectEqual(@as(usize, 1), Mock.compile_calls);

    var native_info: qs.DeviceInfo = .{};
    const native_raw = try Mock.vtable.deviceInitDefault(.{}, &native_info);
    const native_dev: qs.Device = .{
        .vt = &Mock.vtable,
        .raw = native_raw,
        .info = native_info,
        .env = try qs.config.snapshot(),
    };
    {
        var cache_hi = qs.PipelineCache.init(std.testing.allocator);
        defer cache_hi.deinit();
        Mock.reported_static_tg = 20480;
        try std.testing.expectError(
            error.ThreadgroupSramExceeded,
            compileAndValidatePipeline(native_dev, &cache_hi, sel),
        );
    }
    {
        var cache_null = qs.PipelineCache.init(std.testing.allocator);
        defer cache_null.deinit();
        Mock.reported_static_tg = null;
        try std.testing.expectError(
            error.StaticTgMemoryUnknown,
            compileAndValidatePipeline(native_dev, &cache_null, sel),
        );
    }
    {
        var cache_zero = qs.PipelineCache.init(std.testing.allocator);
        defer cache_zero.deinit();
        Mock.reported_static_tg = 0;
        const compiled = try compileAndValidatePipeline(native_dev, &cache_zero, try selectGraph(.matmul_bm64, .dense_bf16_nt, .residual_add));
        try std.testing.expectEqual(@as(?u32, 0), compiled.metrics.static_tg_memory_bytes);
    }
}

test "nax_bf16 dispatch: op_contract validates dense and narrow contracts headlessly" {
    const x_t = try qs.Tensor.initContiguous(@ptrFromInt(0x1000), 0, null, &.{ 37, 128 }, .bfloat16);
    const wq_t = try qs.Tensor.initContiguous(@ptrFromInt(0x2000), 0, null, &.{ 71, 16 }, .uint32);
    const ws_t = try qs.Tensor.initContiguous(@ptrFromInt(0x3000), 0, null, &.{ 71, 2 }, .bfloat16);
    const wb_t = try qs.Tensor.initContiguous(@ptrFromInt(0x4000), 0, null, &.{ 71, 2 }, .bfloat16);
    const res_t = try qs.Tensor.initContiguous(@ptrFromInt(0x5000), 0, null, &.{ 37, 71 }, .bfloat16);
    const y_t = try qs.Tensor.initContiguous(@ptrFromInt(0x6000), 0, null, &.{ 37, 71 }, .bfloat16);

    const ok_facts: op_contract.Facts(NaxBf16Arg) = .init(.{
        .x_in = x_t.facts(),
        .w0 = wq_t.facts(),
        .w1 = ws_t.facts(),
        .w2 = wb_t.facts(),
        .epilogue_buf = res_t.facts(),
        .y_out = y_t.facts(),
    });
    const q4_res_contract = comptime graphContract(.gemm_q4_g64_residual_bf16);
    const v = try op_contract.validate(&q4_res_contract, .metal, &ok_facts, .{
        .weight_format = .mlx_q4_g64,
        .epilogue = .residual_add,
    });
    try std.testing.expectEqual(@as(u32, 37), v.dims.m);
    try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_fn));
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_fn)),
    );

    var bad_x = x_t;
    bad_x.strides[0] = 256;
    const strided_facts: op_contract.Facts(NaxBf16Arg) = .init(.{
        .x_in = bad_x.facts(),
        .w0 = wq_t.facts(),
        .w1 = ws_t.facts(),
        .w2 = wb_t.facts(),
        .epilogue_buf = res_t.facts(),
        .y_out = y_t.facts(),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&q4_res_contract, .metal, &strided_facts, .{
        .weight_format = .mlx_q4_g64,
        .epilogue = .residual_add,
    }));

    const alias_facts: op_contract.Facts(NaxBf16Arg) = .init(.{
        .x_in = x_t.facts(),
        .w0 = wq_t.facts(),
        .w1 = ws_t.facts(),
        .w2 = wb_t.facts(),
        .epilogue_buf = res_t.facts(),
        .y_out = res_t.facts(),
    });
    try std.testing.expectError(error.InvalidShape, op_contract.validate(&q4_res_contract, .metal, &alias_facts, .{
        .weight_format = .mlx_q4_g64,
        .epilogue = .residual_add,
    }));

    // Every multi-byte argument on every GraphId contract rejects odd byte_offset (1) before dims.
    comptime @setEvalBranchQuota(2_000_000);
    inline for (std.enums.values(GraphId)) |gid| {
        const gc = comptime graphContract(gid);
        const ProbeC = op_contract.OpContract(NaxBf16Arg, NaxBf16Route, *bool, void);
        const probeDims = struct {
            fn call(f: *const op_contract.Facts(NaxBf16Arg), called: *bool) op_contract.Error!op_contract.Need(NaxBf16Arg, void) {
                called.* = true;
                var elems: std.enums.EnumArray(NaxBf16Arg, u64) = undefined;
                inline for (std.enums.values(NaxBf16Arg)) |a| {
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
        var base: op_contract.Facts(NaxBf16Arg) = undefined;
        const ones: [op_contract.MAX_DIMS]i32 = @splat(1);
        inline for (std.enums.values(NaxBf16Arg), 0..) |a, idx| {
            const sp = comptime gc.args.get(a);
            const dt = comptime blk: {
                var best: ?qs.DType = null;
                for (std.enums.values(qs.DType)) |d| {
                    if (sp.dtypes.contains(d) and (best == null or d.byteSize() > best.?.byteSize())) best = d;
                }
                break :blk best.?;
            };
            const t = try qs.Tensor.initContiguous(@ptrFromInt(0x400000 + (idx + 1) * 0x10000), 0, null, ones[0..sp.rank.min], dt);
            base.set(a, t.facts());
        }
        var called = false;
        _ = try op_contract.validate(&pc, .metal, &base, &called);
        try std.testing.expect(called);
        inline for (std.enums.values(NaxBf16Arg), 0..) |a, idx| {
            const sp = comptime gc.args.get(a);
            const f = base.get(a).?;
            const req = op_contract.requiredAlignBytes(sp.dtypes, sp.align_bytes, f.dtype);
            if (req > 1) {
                var bad = base;
                const bt = try qs.Tensor.initContiguous(@ptrFromInt(0x400000 + (idx + 1) * 0x10000), 1, null, ones[0..sp.rank.min], f.dtype);
                bad.set(a, bt.facts());
                called = false;
                try std.testing.expectError(error.InvalidShape, op_contract.validate(&pc, .metal, &bad, &called));
                try std.testing.expect(!called);
            }
        }
    }
}
