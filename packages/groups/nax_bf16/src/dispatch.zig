// SPDX-License-Identifier: Apache-2.0
//! Single-owner typed runtime dispatch and Metal PSO occupancy-floor gate for
//! composable Apple Metal 4.0 NAX BF16 graphs (`quickgroup-nax-bf16`).
//!
//! Design invariants:
//! - Zero default field values on all public descriptor and contract structs.
//! - Exhaustive `(CoreKind, WeightFormat, EpilogueKind)` selection table covering
//!   all 31 generated graphs (15 BM=64 matmul, 7 BM=16 narrow in-TG Split-K=2
//!   decode, 9 BM=32 MoE grouped-GEMM & scatter-add); unsupported compositions
//!   fail closed with `error.UnsupportedComposition` (zero silent fallback).
//! - Live Metal PSO occupancy-floor gate validates `maxTotalThreadsPerThreadgroup`,
//!   `threadExecutionWidth`, and a reported (`non-null`)
//!   `staticThreadgroupMemoryLength <= 16384` before encoding any dispatch.
//! - Buffer binding slots, `NaxBf16GemmParams`, and `NaxBf16MoeParams` layouts
//!   come directly from `quickgroup_fusion` ABI derivation and `qs_fusion_generated`.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("qs_fusion_generated");

const op_contract = qs.op_contract;
const graphs = @import("graphs.zig");

pub const NaxBf16GemmParams = graphs.NaxBf16GemmParams;
pub const NaxBf16MoeParams = graphs.NaxBf16MoeParams;

pub const SIMD_WIDTH: u32 = 32;
pub const REQUIRED_SIMDGROUPS: u32 = 4;
pub const REQUIRED_TG_THREADS: u32 = REQUIRED_SIMDGROUPS * SIMD_WIDTH;
pub const MAX_STATIC_TG_SRAM_BYTES: u32 = 16384;

pub const CoreKind = enum(u8) {
    /// Standard BM=64, BN=64, BK=32, NSG=4, SPLIT_K=1 (`NaxBf16MatmulCore`).
    matmul_bm64,
    /// Narrow small-M / in-TG Split-K=2 BM=16, BN=64, BK=32, NSG=4 (`NaxBf16NarrowDecodeCore`).
    narrow_bm16,
    /// MoE grouped-GEMM BM=32, BN=64, BK=32, NSG=4, SPLIT_K=1 (`NaxBf16MoeCore`).
    moe_bm32,
};

pub const WeightFormat = enum(u8) {
    dense_bf16_nt,
    dense_bf16_nn,
    mlx_q4_g64,
    mlx_q8_g64,
    mlx_q2_g64,
    fp8_e4m3,
    gguf_q4_0,
    gguf_q8_0,
    mxfp4,
    mxfp4_split,
    fp8_block128,
};

pub const EpilogueKind = enum(u8) {
    none,
    residual_add,
    bias_add,
    silu,
    moe_weighted_scatter_f32,
};

pub const GraphId = enum(u8) {
    // Standard MatmulCore (BM=64, BN=64, BK=32, NSG=4, SPLIT_K=1) — 14 graphs
    gemm_nt_bf16,
    gemm_nn_bf16,
    gemm_q4_g64_bf16,
    gemm_q8_g64_bf16,
    gemm_q2_g64_bf16,
    gemm_nt_residual_bf16,
    gemm_nt_bias_bf16,
    gemm_q4_g64_residual_bf16,
    gemm_q4_g64_silu_bf16,
    gemm_fp8_e4m3_bf16,
    gemm_q4_0_bf16,
    gemm_q8_0_bf16,
    gemm_mxfp4_bf16,
    gemm_mxfp4_split_bf16,
    gemm_fp8_b128_bf16,
    // Narrow Small-M Decode Core (BM=16, BN=64, BK=32, NSG=4, SPLIT_K=2) — 7 graphs
    narrow_nt_bf16,
    narrow_nt_residual_bf16,
    narrow_q4_g64_bf16,
    narrow_q4_g64_silu_bf16,
    narrow_fp8_b128_bf16,
    narrow_mxfp4_bf16,
    narrow_mxfp4_split_bf16,
    // MoE Grouped-GEMM Core (BM=32, BN=64, BK=32, NSG=4, SPLIT_K=1) — 9 graphs
    moe_nt_bf16,
    moe_nt_scatter_f32,
    moe_q4_g64_bf16,
    moe_q4_g64_scatter_f32,
    moe_fp8_b128_bf16,
    moe_mxfp4_bf16,
    moe_mxfp4_scatter_f32,
    moe_mxfp4_split_bf16,
    moe_mxfp4_split_scatter_f32,
};

pub const DenseWeight = struct {
    weight: qs.Tensor,
};

pub const MlxAffineWeight = struct {
    qweight: qs.Tensor,
    scales: qs.Tensor,
    biases: qs.Tensor,
};

pub const Fp8E4m3Weight = struct {
    qweight: qs.Tensor,
    scales: qs.Tensor,
};

pub const Fp8Block128Weight = struct {
    qweight: qs.Tensor,
    scales: qs.Tensor,
};

pub const BlockQuantWeight = struct {
    blocks: qs.Tensor,
};

pub const Mxfp4SplitWeight = struct {
    nibbles: qs.Tensor,
    scales: qs.Tensor,
};

pub const WeightSpec = union(WeightFormat) {
    dense_bf16_nt: DenseWeight,
    dense_bf16_nn: DenseWeight,
    mlx_q4_g64: MlxAffineWeight,
    mlx_q8_g64: MlxAffineWeight,
    mlx_q2_g64: MlxAffineWeight,
    fp8_e4m3: Fp8E4m3Weight,
    gguf_q4_0: BlockQuantWeight,
    gguf_q8_0: BlockQuantWeight,
    mxfp4: BlockQuantWeight,
    mxfp4_split: Mxfp4SplitWeight,
    fp8_block128: Fp8Block128Weight,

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

pub const MoeWeightedScatterEpilogue = struct {
    scatter_indices: qs.Tensor,
    route_weights: qs.Tensor,
};

pub const EpilogueSpec = union(EpilogueKind) {
    none: void,
    residual_add: ResidualEpilogue,
    bias_add: BiasEpilogue,
    silu: void,
    moe_weighted_scatter_f32: MoeWeightedScatterEpilogue,

    pub fn kind(self: EpilogueSpec) EpilogueKind {
        return std.meta.activeTag(self);
    }
};

pub const MoeRoutingSpec = struct {
    expert_offsets: qs.Tensor,
    token_indices: qs.Tensor,
    num_experts: u32,
    total_assignments: u32,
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

pub const MoeDispatchPlan = struct {
    selection: GraphSelection,
    params: NaxBf16MoeParams,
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

pub const MoeDispatchResult = struct {
    plan: MoeDispatchPlan,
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

/// Complete static table of all 31 supported composable NAX BF16 graphs.
pub const SUPPORTED_COMPOSITIONS = [_]GraphSelection{
    // Standard BM=64 MatmulCore (15 graphs)
    makeSelection(.gemm_nt_bf16, .matmul_bm64, .dense_bf16_nt, .none, fusion_gen.nax_bf16_gemm_nt_bf16_metal_fn, graphs.graph_nax_bf16_gemm_nt_bf16, 1, false),
    makeSelection(.gemm_nn_bf16, .matmul_bm64, .dense_bf16_nn, .none, fusion_gen.nax_bf16_gemm_nn_bf16_metal_fn, graphs.graph_nax_bf16_gemm_nn_bf16, 1, false),
    makeSelection(.gemm_q4_g64_bf16, .matmul_bm64, .mlx_q4_g64, .none, fusion_gen.nax_bf16_gemm_q4_g64_bf16_metal_fn, graphs.graph_nax_bf16_gemm_q4_g64_bf16, 64, true),
    makeSelection(.gemm_q8_g64_bf16, .matmul_bm64, .mlx_q8_g64, .none, fusion_gen.nax_bf16_gemm_q8_g64_bf16_metal_fn, graphs.graph_nax_bf16_gemm_q8_g64_bf16, 64, true),
    makeSelection(.gemm_q2_g64_bf16, .matmul_bm64, .mlx_q2_g64, .none, fusion_gen.nax_bf16_gemm_q2_g64_bf16_metal_fn, graphs.graph_nax_bf16_gemm_q2_g64_bf16, 64, true),
    makeSelection(.gemm_nt_residual_bf16, .matmul_bm64, .dense_bf16_nt, .residual_add, fusion_gen.nax_bf16_gemm_nt_residual_bf16_metal_fn, graphs.graph_nax_bf16_gemm_nt_residual_bf16, 1, false),
    makeSelection(.gemm_nt_bias_bf16, .matmul_bm64, .dense_bf16_nt, .bias_add, fusion_gen.nax_bf16_gemm_nt_bias_bf16_metal_fn, graphs.graph_nax_bf16_gemm_nt_bias_bf16, 1, false),
    makeSelection(.gemm_q4_g64_residual_bf16, .matmul_bm64, .mlx_q4_g64, .residual_add, fusion_gen.nax_bf16_gemm_q4_g64_residual_bf16_metal_fn, graphs.graph_nax_bf16_gemm_q4_g64_residual_bf16, 64, true),
    makeSelection(.gemm_q4_g64_silu_bf16, .matmul_bm64, .mlx_q4_g64, .silu, fusion_gen.nax_bf16_gemm_q4_g64_silu_bf16_metal_fn, graphs.graph_nax_bf16_gemm_q4_g64_silu_bf16, 64, true),
    makeSelection(.gemm_fp8_e4m3_bf16, .matmul_bm64, .fp8_e4m3, .none, fusion_gen.nax_bf16_gemm_fp8_e4m3_bf16_metal_fn, graphs.graph_nax_bf16_gemm_fp8_e4m3_bf16, 32, true),
    makeSelection(.gemm_q4_0_bf16, .matmul_bm64, .gguf_q4_0, .none, fusion_gen.nax_bf16_gemm_q4_0_bf16_metal_fn, graphs.graph_nax_bf16_gemm_q4_0_bf16, 32, true),
    makeSelection(.gemm_q8_0_bf16, .matmul_bm64, .gguf_q8_0, .none, fusion_gen.nax_bf16_gemm_q8_0_bf16_metal_fn, graphs.graph_nax_bf16_gemm_q8_0_bf16, 32, true),
    makeSelection(.gemm_mxfp4_bf16, .matmul_bm64, .mxfp4, .none, fusion_gen.nax_bf16_gemm_mxfp4_bf16_metal_fn, graphs.graph_nax_bf16_gemm_mxfp4_bf16, 32, true),
    makeSelection(.gemm_mxfp4_split_bf16, .matmul_bm64, .mxfp4_split, .none, fusion_gen.nax_bf16_gemm_mxfp4_split_bf16_metal_fn, graphs.graph_nax_bf16_gemm_mxfp4_split_bf16, 32, true),
    makeSelection(.gemm_fp8_b128_bf16, .matmul_bm64, .fp8_block128, .none, fusion_gen.nax_bf16_gemm_fp8_b128_bf16_metal_fn, graphs.graph_nax_bf16_gemm_fp8_b128_bf16, 32, true),
    // Narrow BM=16 in-TG Split-K=2 Decode Core (7 graphs)
    makeSelection(.narrow_nt_bf16, .narrow_bm16, .dense_bf16_nt, .none, fusion_gen.nax_bf16_narrow_nt_bf16_metal_fn, graphs.graph_nax_bf16_narrow_nt_bf16, 1, false),
    makeSelection(.narrow_nt_residual_bf16, .narrow_bm16, .dense_bf16_nt, .residual_add, fusion_gen.nax_bf16_narrow_nt_residual_bf16_metal_fn, graphs.graph_nax_bf16_narrow_nt_residual_bf16, 1, false),
    makeSelection(.narrow_q4_g64_bf16, .narrow_bm16, .mlx_q4_g64, .none, fusion_gen.nax_bf16_narrow_q4_g64_bf16_metal_fn, graphs.graph_nax_bf16_narrow_q4_g64_bf16, 64, true),
    makeSelection(.narrow_q4_g64_silu_bf16, .narrow_bm16, .mlx_q4_g64, .silu, fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_fn, graphs.graph_nax_bf16_narrow_q4_g64_silu_bf16, 64, true),
    makeSelection(.narrow_fp8_b128_bf16, .narrow_bm16, .fp8_block128, .none, fusion_gen.nax_bf16_narrow_fp8_b128_bf16_metal_fn, graphs.graph_nax_bf16_narrow_fp8_b128_bf16, 32, true),
    makeSelection(.narrow_mxfp4_bf16, .narrow_bm16, .mxfp4, .none, fusion_gen.nax_bf16_narrow_mxfp4_bf16_metal_fn, graphs.graph_nax_bf16_narrow_mxfp4_bf16, 32, true),
    makeSelection(.narrow_mxfp4_split_bf16, .narrow_bm16, .mxfp4_split, .none, fusion_gen.nax_bf16_narrow_mxfp4_split_bf16_metal_fn, graphs.graph_nax_bf16_narrow_mxfp4_split_bf16, 32, true),
    // MoE BM=32 Grouped-GEMM Core (9 graphs)
    makeSelection(.moe_nt_bf16, .moe_bm32, .dense_bf16_nt, .none, fusion_gen.nax_bf16_moe_nt_bf16_metal_fn, graphs.graph_nax_bf16_moe_nt_bf16, 1, false),
    makeSelection(.moe_nt_scatter_f32, .moe_bm32, .dense_bf16_nt, .moe_weighted_scatter_f32, fusion_gen.nax_bf16_moe_nt_scatter_f32_metal_fn, graphs.graph_nax_bf16_moe_nt_scatter_f32, 1, false),
    makeSelection(.moe_q4_g64_bf16, .moe_bm32, .mlx_q4_g64, .none, fusion_gen.nax_bf16_moe_q4_g64_bf16_metal_fn, graphs.graph_nax_bf16_moe_q4_g64_bf16, 64, true),
    makeSelection(.moe_q4_g64_scatter_f32, .moe_bm32, .mlx_q4_g64, .moe_weighted_scatter_f32, fusion_gen.nax_bf16_moe_q4_g64_scatter_f32_metal_fn, graphs.graph_nax_bf16_moe_q4_g64_scatter_f32, 64, true),
    makeSelection(.moe_fp8_b128_bf16, .moe_bm32, .fp8_block128, .none, fusion_gen.nax_bf16_moe_fp8_b128_bf16_metal_fn, graphs.graph_nax_bf16_moe_fp8_b128_bf16, 32, true),
    makeSelection(.moe_mxfp4_bf16, .moe_bm32, .mxfp4, .none, fusion_gen.nax_bf16_moe_mxfp4_bf16_metal_fn, graphs.graph_nax_bf16_moe_mxfp4_bf16, 32, true),
    makeSelection(.moe_mxfp4_scatter_f32, .moe_bm32, .mxfp4, .moe_weighted_scatter_f32, fusion_gen.nax_bf16_moe_mxfp4_scatter_f32_metal_fn, graphs.graph_nax_bf16_moe_mxfp4_scatter_f32, 32, true),
    makeSelection(.moe_mxfp4_split_bf16, .moe_bm32, .mxfp4_split, .none, fusion_gen.nax_bf16_moe_mxfp4_split_bf16_metal_fn, graphs.graph_nax_bf16_moe_mxfp4_split_bf16, 32, true),
    makeSelection(.moe_mxfp4_split_scatter_f32, .moe_bm32, .mxfp4_split, .moe_weighted_scatter_f32, fusion_gen.nax_bf16_moe_mxfp4_split_scatter_f32_metal_fn, graphs.graph_nax_bf16_moe_mxfp4_split_scatter_f32, 32, true),
};

comptime {
    if (SUPPORTED_COMPOSITIONS.len != 31) {
        @compileError("SUPPORTED_COMPOSITIONS must cover all 31 nax_bf16 graphs");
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
            .moe_bm32 => 32,
        };
        const expected_split_k: u32 = switch (entry.core_kind) {
            .matmul_bm64, .moe_bm32 => 1,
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
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_nt_bf16)],
                .residual_add => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_nt_residual_bf16)],
                .bias_add => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_nt_bias_bf16)],
                .silu, .moe_weighted_scatter_f32 => error.UnsupportedComposition,
            },
            .dense_bf16_nn => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_nn_bf16)],
                .residual_add, .bias_add, .silu, .moe_weighted_scatter_f32 => error.UnsupportedComposition,
            },
            .mlx_q4_g64 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_q4_g64_bf16)],
                .residual_add => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_q4_g64_residual_bf16)],
                .silu => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_q4_g64_silu_bf16)],
                .bias_add, .moe_weighted_scatter_f32 => error.UnsupportedComposition,
            },
            .mlx_q8_g64 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_q8_g64_bf16)],
                .residual_add, .bias_add, .silu, .moe_weighted_scatter_f32 => error.UnsupportedComposition,
            },
            .mlx_q2_g64 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_q2_g64_bf16)],
                .residual_add, .bias_add, .silu, .moe_weighted_scatter_f32 => error.UnsupportedComposition,
            },
            .fp8_e4m3 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_fp8_e4m3_bf16)],
                .residual_add, .bias_add, .silu, .moe_weighted_scatter_f32 => error.UnsupportedComposition,
            },
            .gguf_q4_0 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_q4_0_bf16)],
                .residual_add, .bias_add, .silu, .moe_weighted_scatter_f32 => error.UnsupportedComposition,
            },
            .gguf_q8_0 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_q8_0_bf16)],
                .residual_add, .bias_add, .silu, .moe_weighted_scatter_f32 => error.UnsupportedComposition,
            },
            .mxfp4 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_mxfp4_bf16)],
                .residual_add, .bias_add, .silu, .moe_weighted_scatter_f32 => error.UnsupportedComposition,
            },
            .mxfp4_split => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_mxfp4_split_bf16)],
                .residual_add, .bias_add, .silu, .moe_weighted_scatter_f32 => error.UnsupportedComposition,
            },
            .fp8_block128 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_fp8_b128_bf16)],
                .residual_add, .bias_add, .silu, .moe_weighted_scatter_f32 => error.UnsupportedComposition,
            },
        },
        .narrow_bm16 => switch (weight_format) {
            .dense_bf16_nt => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.narrow_nt_bf16)],
                .residual_add => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.narrow_nt_residual_bf16)],
                .bias_add, .silu, .moe_weighted_scatter_f32 => error.UnsupportedComposition,
            },
            .mlx_q4_g64 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.narrow_q4_g64_bf16)],
                .silu => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.narrow_q4_g64_silu_bf16)],
                .residual_add, .bias_add, .moe_weighted_scatter_f32 => error.UnsupportedComposition,
            },
            .fp8_block128 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.narrow_fp8_b128_bf16)],
                .residual_add, .bias_add, .silu, .moe_weighted_scatter_f32 => error.UnsupportedComposition,
            },
            .mxfp4 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.narrow_mxfp4_bf16)],
                .residual_add, .bias_add, .silu, .moe_weighted_scatter_f32 => error.UnsupportedComposition,
            },
            .mxfp4_split => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.narrow_mxfp4_split_bf16)],
                .residual_add, .bias_add, .silu, .moe_weighted_scatter_f32 => error.UnsupportedComposition,
            },
            .dense_bf16_nn, .mlx_q8_g64, .mlx_q2_g64, .fp8_e4m3, .gguf_q4_0, .gguf_q8_0 => error.UnsupportedComposition,
        },
        .moe_bm32 => switch (weight_format) {
            .dense_bf16_nt => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.moe_nt_bf16)],
                .moe_weighted_scatter_f32 => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.moe_nt_scatter_f32)],
                .residual_add, .bias_add, .silu => error.UnsupportedComposition,
            },
            .mlx_q4_g64 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.moe_q4_g64_bf16)],
                .moe_weighted_scatter_f32 => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.moe_q4_g64_scatter_f32)],
                .residual_add, .bias_add, .silu => error.UnsupportedComposition,
            },
            .fp8_block128 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.moe_fp8_b128_bf16)],
                .residual_add, .bias_add, .silu, .moe_weighted_scatter_f32 => error.UnsupportedComposition,
            },
            .mxfp4 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.moe_mxfp4_bf16)],
                .moe_weighted_scatter_f32 => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.moe_mxfp4_scatter_f32)],
                .residual_add, .bias_add, .silu => error.UnsupportedComposition,
            },
            .mxfp4_split => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.moe_mxfp4_split_bf16)],
                .moe_weighted_scatter_f32 => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.moe_mxfp4_split_scatter_f32)],
                .residual_add, .bias_add, .silu => error.UnsupportedComposition,
            },
            .dense_bf16_nn, .mlx_q8_g64, .mlx_q2_g64, .fp8_e4m3, .gguf_q4_0, .gguf_q8_0 => error.UnsupportedComposition,
        },
    };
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

fn ceilDivPos(a: u32, b: u32) u32 {
    return ((a - 1) / b) + 1;
}

/// Plan a typed NAX BF16 dense or narrow GEMM dispatch: selects the exact graph,
/// refuses `.moe_bm32` and zero/misaligned dimensions, computes 2D/3D grid
/// `(ceil(N/BN), ceil(M/BM), 1)` and TG `(32, 4, 1)`, and packs `NaxBf16GemmParams`.
pub fn planDispatch(
    core_kind: CoreKind,
    weight_format: WeightFormat,
    epilogue: EpilogueKind,
    m: u32,
    n: u32,
    k: u32,
) PlanError!DispatchPlan {
    if (core_kind == .moe_bm32) {
        return error.UnsupportedComposition;
    }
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

/// Plan a typed NAX BF16 MoE grouped-GEMM dispatch: selects the exact MoE graph,
/// refuses zero or misaligned dimensions, computes 3D grid
/// `(ceil(N/64), ceil(total_assignments/32), num_experts)` and TG `(32, 4, 1)`
/// (deriving `grid_y` directly from `total_assignments` so no caller-supplied tile
/// bound can silently drop expert rows; spare tiles early-exit in the kernel),
/// and packs `NaxBf16MoeParams`.
pub fn planMoeDispatch(
    weight_format: WeightFormat,
    epilogue: EpilogueKind,
    num_experts: u32,
    total_assignments: u32,
    n: u32,
    k: u32,
) PlanError!MoeDispatchPlan {
    const sel = try selectGraph(.moe_bm32, weight_format, epilogue);
    if (num_experts == 0 or total_assignments == 0 or n == 0 or k == 0) {
        return error.InvalidShape;
    }
    if ((k % sel.tile.k_quantum) != 0) {
        return error.InvalidShape;
    }
    return .{
        .selection = sel,
        .params = .{
            .num_experts = num_experts,
            .total_assignments = total_assignments,
            .n_dim = n,
            .k_dim = k,
        },
        .grid = .{
            ceilDivPos(n, sel.tile.bn),
            ceilDivPos(total_assignments, sel.tile.bm),
            num_experts,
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
        .gemm_nt_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_nt_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_nt_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_nt_bf16_metal_math_mode,
        },
        .gemm_nn_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_nn_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_nn_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_nn_bf16_metal_math_mode,
        },
        .gemm_q4_g64_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_q4_g64_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_q4_g64_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_q4_g64_bf16_metal_math_mode,
        },
        .gemm_q8_g64_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_q8_g64_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_q8_g64_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_q8_g64_bf16_metal_math_mode,
        },
        .gemm_q2_g64_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_q2_g64_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_q2_g64_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_q2_g64_bf16_metal_math_mode,
        },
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
        .gemm_fp8_e4m3_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_fp8_e4m3_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_fp8_e4m3_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_fp8_e4m3_bf16_metal_math_mode,
        },
        .gemm_q4_0_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_q4_0_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_q4_0_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_q4_0_bf16_metal_math_mode,
        },
        .gemm_q8_0_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_q8_0_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_q8_0_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_q8_0_bf16_metal_math_mode,
        },
        .gemm_mxfp4_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_mxfp4_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_mxfp4_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_mxfp4_bf16_metal_math_mode,
        },
        .gemm_mxfp4_split_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_mxfp4_split_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_mxfp4_split_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_mxfp4_split_bf16_metal_math_mode,
        },
        .gemm_fp8_b128_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_gemm_fp8_b128_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_gemm_fp8_b128_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_gemm_fp8_b128_bf16_metal_math_mode,
        },
        .narrow_nt_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_narrow_nt_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_narrow_nt_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_narrow_nt_bf16_metal_math_mode,
        },
        .narrow_nt_residual_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_narrow_nt_residual_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_narrow_nt_residual_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_narrow_nt_residual_bf16_metal_math_mode,
        },
        .narrow_q4_g64_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_narrow_q4_g64_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_narrow_q4_g64_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_narrow_q4_g64_bf16_metal_math_mode,
        },
        .narrow_q4_g64_silu_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_narrow_q4_g64_silu_bf16_metal_math_mode,
        },
        .narrow_fp8_b128_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_narrow_fp8_b128_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_narrow_fp8_b128_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_narrow_fp8_b128_bf16_metal_math_mode,
        },
        .narrow_mxfp4_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_narrow_mxfp4_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_narrow_mxfp4_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_narrow_mxfp4_bf16_metal_math_mode,
        },
        .narrow_mxfp4_split_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_narrow_mxfp4_split_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_narrow_mxfp4_split_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_narrow_mxfp4_split_bf16_metal_math_mode,
        },
        .moe_nt_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_moe_nt_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_moe_nt_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_moe_nt_bf16_metal_math_mode,
        },
        .moe_nt_scatter_f32 => .{
            .fn_name_z = fusion_gen.nax_bf16_moe_nt_scatter_f32_metal_fn,
            .msl_source = fusion_gen.nax_bf16_moe_nt_scatter_f32_metal_msl,
            .math_mode = fusion_gen.nax_bf16_moe_nt_scatter_f32_metal_math_mode,
        },
        .moe_q4_g64_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_moe_q4_g64_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_moe_q4_g64_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_moe_q4_g64_bf16_metal_math_mode,
        },
        .moe_q4_g64_scatter_f32 => .{
            .fn_name_z = fusion_gen.nax_bf16_moe_q4_g64_scatter_f32_metal_fn,
            .msl_source = fusion_gen.nax_bf16_moe_q4_g64_scatter_f32_metal_msl,
            .math_mode = fusion_gen.nax_bf16_moe_q4_g64_scatter_f32_metal_math_mode,
        },
        .moe_fp8_b128_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_moe_fp8_b128_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_moe_fp8_b128_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_moe_fp8_b128_bf16_metal_math_mode,
        },
        .moe_mxfp4_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_moe_mxfp4_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_moe_mxfp4_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_moe_mxfp4_bf16_metal_math_mode,
        },
        .moe_mxfp4_scatter_f32 => .{
            .fn_name_z = fusion_gen.nax_bf16_moe_mxfp4_scatter_f32_metal_fn,
            .msl_source = fusion_gen.nax_bf16_moe_mxfp4_scatter_f32_metal_msl,
            .math_mode = fusion_gen.nax_bf16_moe_mxfp4_scatter_f32_metal_math_mode,
        },
        .moe_mxfp4_split_bf16 => .{
            .fn_name_z = fusion_gen.nax_bf16_moe_mxfp4_split_bf16_metal_fn,
            .msl_source = fusion_gen.nax_bf16_moe_mxfp4_split_bf16_metal_msl,
            .math_mode = fusion_gen.nax_bf16_moe_mxfp4_split_bf16_metal_math_mode,
        },
        .moe_mxfp4_split_scatter_f32 => .{
            .fn_name_z = fusion_gen.nax_bf16_moe_mxfp4_split_scatter_f32_metal_fn,
            .msl_source = fusion_gen.nax_bf16_moe_mxfp4_split_scatter_f32_metal_msl,
            .math_mode = fusion_gen.nax_bf16_moe_mxfp4_split_scatter_f32_metal_math_mode,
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
    const pso = try cache.getOrCompileBundle(dev, kernelBundle(selection.graph_id));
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

pub const NaxBf16MoeArg = enum(u8) {
    expert_offsets = 0,
    token_indices = 1,
    x_in = 2,
    w0 = 3,
    w1 = 4,
    w2 = 5,
    scatter_indices = 6,
    route_weights = 7,
    y_out = 8,
};

pub const NaxBf16Route = enum(u8) {
    metal = 0,
};

pub const NaxBf16ContractScalars = struct {
    weight_format: WeightFormat,
    epilogue: EpilogueKind,
};

pub const NaxBf16MoeContractScalars = struct {
    weight_format: WeightFormat,
    epilogue: EpilogueKind,
    num_experts: u32,
    total_assignments: u32,
};

pub const NaxBf16Dims = struct {
    m: u32,
    n: u32,
    k: u32,
};

pub const NaxBf16MoeDims = struct {
    num_experts: u32,
    total_assignments: u32,
    num_tokens: u32,
    n: u32,
    k: u32,
};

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

fn validateBlockScales2D(
    sf: op_contract.ArgFacts,
    rows: u64,
    cols: u64,
) op_contract.Error!u64 {
    if (sf.dtype != .float32) return error.InvalidDType;
    const total = try op_contract.checkedMulU64(rows, cols);
    if (sf.ndim == 2) {
        const d0 = try op_contract.checkedPosDimU32(sf.shape[0]);
        const d1 = try op_contract.checkedPosDimU32(sf.shape[1]);
        if (@as(u64, d0) != rows or @as(u64, d1) != cols) return error.InvalidShape;
        return total;
    }
    if (sf.ndim == 1) {
        const d0 = try op_contract.checkedPosDimU32(sf.shape[0]);
        if (@as(u64, d0) != total) return error.InvalidShape;
        return total;
    }
    return error.InvalidShape;
}

fn validateMoeStackedMatrix(
    wf: op_contract.ArgFacts,
    expected_dtype: qs.DType,
    num_experts: u64,
    rows_per_expert: u64,
    cols: u64,
    allow_flat_1d: bool,
) op_contract.Error!u64 {
    if (wf.dtype != expected_dtype) return error.InvalidDType;
    const stacked_rows = try op_contract.checkedMulU64(num_experts, rows_per_expert);
    const total = try op_contract.checkedMulU64(stacked_rows, cols);
    if (wf.ndim == 3) {
        const d0 = try op_contract.checkedPosDimU32(wf.shape[0]);
        const d1 = try op_contract.checkedPosDimU32(wf.shape[1]);
        const d2 = try op_contract.checkedPosDimU32(wf.shape[2]);
        if (@as(u64, d0) != num_experts or @as(u64, d1) != rows_per_expert or @as(u64, d2) != cols) {
            return error.InvalidShape;
        }
        return total;
    }
    if (wf.ndim == 2) {
        const d0 = try op_contract.checkedPosDimU32(wf.shape[0]);
        const d1 = try op_contract.checkedPosDimU32(wf.shape[1]);
        if (@as(u64, d0) != stacked_rows or @as(u64, d1) != cols) return error.InvalidShape;
        return total;
    }
    if (allow_flat_1d and wf.ndim == 1) {
        const d0 = try op_contract.checkedPosDimU32(wf.shape[0]);
        if (@as(u64, d0) != total) return error.InvalidShape;
        return total;
    }
    return error.InvalidShape;
}

fn validateMxfp4SplitNibbles(
    wf: op_contract.ArgFacts,
    rows: u64,
    k64: u64,
) op_contract.Error!u64 {
    const row_elems: u64 = switch (wf.dtype) {
        .uint8 => k64 / 2,
        .uint32 => k64 / 8,
        else => return error.InvalidDType,
    };
    const total = try op_contract.checkedMulU64(rows, row_elems);
    if (wf.ndim == 2) {
        const d0 = try op_contract.checkedPosDimU32(wf.shape[0]);
        const d1 = try op_contract.checkedPosDimU32(wf.shape[1]);
        if (@as(u64, d0) != rows or @as(u64, d1) != row_elems) return error.InvalidShape;
        return total;
    }
    if (wf.ndim == 1) {
        const d0 = try op_contract.checkedPosDimU32(wf.shape[0]);
        if (@as(u64, d0) != total) return error.InvalidShape;
        return total;
    }
    return error.InvalidShape;
}

fn validateMoeMxfp4SplitNibbles(
    wf: op_contract.ArgFacts,
    num_experts: u64,
    rows_per_expert: u64,
    k64: u64,
) op_contract.Error!u64 {
    return switch (wf.dtype) {
        .uint8 => validateMoeStackedMatrix(wf, .uint8, num_experts, rows_per_expert, k64 / 2, true),
        .uint32 => validateMoeStackedMatrix(wf, .uint32, num_experts, rows_per_expert, k64 / 8, true),
        else => error.InvalidDType,
    };
}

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
        .dense_bf16_nn => {
            if (facts.get(.w1) != null or facts.get(.w2) != null) return error.InvalidShape;
            if (w0f.dtype != .bfloat16) return error.InvalidDType;
            if (w0f.ndim != 2) return error.InvalidShape;
            const wk = try op_contract.checkedPosDimU32(w0f.shape[0]);
            const wn = try op_contract.checkedPosDimU32(w0f.shape[1]);
            if (wk != k or wn != n) return error.InvalidShape;
            w0_elems = try op_contract.checkedMulU64(k64, n64);
        },
        .mlx_q4_g64, .mlx_q8_g64, .mlx_q2_g64 => {
            if ((k % 64) != 0) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            const w2f = facts.get(.w2) orelse return error.InvalidShape;
            if (w0f.dtype != .uint32 or w1f.dtype != .bfloat16 or w2f.dtype != .bfloat16) {
                return error.InvalidDType;
            }
            if (w0f.ndim != 2 or w1f.ndim != 2 or w2f.ndim != 2) return error.InvalidShape;

            const pack: u32 = switch (scalars.weight_format) {
                .mlx_q4_g64 => 8,
                .mlx_q8_g64 => 4,
                .mlx_q2_g64 => 16,
                else => unreachable,
            };
            const words_per_row: u32 = k / pack;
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
        .fp8_e4m3 => {
            if ((k % 32) != 0) return error.InvalidShape;
            if (facts.get(.w2) != null) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            if (w1f.dtype != .float32) return error.InvalidDType;
            if (w1f.ndim != 1 or try op_contract.checkedPosDimU32(w1f.shape[0]) != n) {
                return error.InvalidShape;
            }
            w0_elems = try validatePackedByteMatrix(w0f, n64, k64);
            w1_elems = n64;
        },
        .fp8_block128 => {
            if ((k % 32) != 0) return error.InvalidShape;
            if (facts.get(.w2) != null) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            const nb_n: u64 = ceilDivPos(n, 128);
            const nb_k: u64 = ceilDivPos(k, 128);
            w0_elems = try validatePackedByteMatrix(w0f, n64, k64);
            w1_elems = try validateBlockScales2D(w1f, nb_n, nb_k);
        },
        .gguf_q4_0, .gguf_q8_0, .mxfp4 => {
            if ((k % 32) != 0) return error.InvalidShape;
            if (facts.get(.w1) != null or facts.get(.w2) != null) return error.InvalidShape;
            const block_bytes: u64 = switch (scalars.weight_format) {
                .gguf_q4_0 => 18,
                .gguf_q8_0 => 34,
                .mxfp4 => 17,
                else => unreachable,
            };
            const row_bytes = try op_contract.checkedMulU64(k64 / 32, block_bytes);
            w0_elems = try validatePackedByteMatrix(w0f, n64, row_bytes);
        },
        .mxfp4_split => {
            if ((k % 32) != 0) return error.InvalidShape;
            if (facts.get(.w2) != null) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            w0_elems = try validateMxfp4SplitNibbles(w0f, n64, k64);
            w1_elems = try validatePackedByteMatrix(w1f, n64, k64 / 32);
        },
    }

    var epi_elems: u64 = 0;
    switch (scalars.epilogue) {
        .none, .silu => {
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
        .moe_weighted_scatter_f32 => return error.InvalidShape,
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

fn naxBf16MoeDims(
    facts: *const op_contract.Facts(NaxBf16MoeArg),
    scalars: NaxBf16MoeContractScalars,
) op_contract.Error!op_contract.Need(NaxBf16MoeArg, NaxBf16MoeDims) {
    if (scalars.num_experts == 0 or scalars.total_assignments == 0) return error.InvalidShape;

    const off_f = facts.get(.expert_offsets) orelse return error.InvalidShape;
    const tok_f = facts.get(.token_indices) orelse return error.InvalidShape;
    const xf = facts.get(.x_in) orelse return error.InvalidShape;
    const w0f = facts.get(.w0) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;
    if (off_f.ndim != 1 or tok_f.ndim != 1 or xf.ndim != 2 or yf.ndim != 2) return error.InvalidShape;

    const e_plus_1: u64 = @as(u64, scalars.num_experts) + 1;
    if (@as(u64, try op_contract.checkedPosDimU32(off_f.shape[0])) != e_plus_1) return error.InvalidShape;
    if (try op_contract.checkedPosDimU32(tok_f.shape[0]) != scalars.total_assignments) return error.InvalidShape;

    const num_tokens = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const y_rows = try op_contract.checkedPosDimU32(yf.shape[0]);
    const n = try op_contract.checkedPosDimU32(yf.shape[1]);

    const e64: u64 = scalars.num_experts;
    const assign64: u64 = scalars.total_assignments;
    const tok64: u64 = num_tokens;
    const n64: u64 = n;
    const k64: u64 = k;

    var scatter_elems: u64 = 0;
    var rw_elems: u64 = 0;
    var y_elems: u64 = 0;

    switch (scalars.epilogue) {
        .none => {
            if (facts.get(.scatter_indices) != null or facts.get(.route_weights) != null) {
                return error.InvalidShape;
            }
            if (yf.dtype != .bfloat16) return error.InvalidDType;
            if (y_rows != scalars.total_assignments) return error.InvalidShape;
            y_elems = try op_contract.checkedMulU64(assign64, n64);
        },
        .moe_weighted_scatter_f32 => {
            const sc_f = facts.get(.scatter_indices) orelse return error.InvalidShape;
            const rw_f = facts.get(.route_weights) orelse return error.InvalidShape;
            if (sc_f.ndim != 1 or rw_f.ndim != 1) return error.InvalidShape;
            if (try op_contract.checkedPosDimU32(sc_f.shape[0]) != scalars.total_assignments) return error.InvalidShape;
            if (try op_contract.checkedPosDimU32(rw_f.shape[0]) != scalars.total_assignments) return error.InvalidShape;
            if (yf.dtype != .float32) return error.InvalidDType;
            if (y_rows != num_tokens) return error.InvalidShape;
            scatter_elems = assign64;
            rw_elems = assign64;
            y_elems = try op_contract.checkedMulU64(tok64, n64);
        },
        .residual_add, .bias_add, .silu => return error.InvalidShape,
    }

    var w0_elems: u64 = 0;
    var w1_elems: u64 = 0;
    var w2_elems: u64 = 0;

    switch (scalars.weight_format) {
        .dense_bf16_nt => {
            if (facts.get(.w1) != null or facts.get(.w2) != null) return error.InvalidShape;
            w0_elems = try validateMoeStackedMatrix(w0f, .bfloat16, e64, n64, k64, false);
        },
        .mlx_q4_g64 => {
            if ((k % 64) != 0) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            const w2f = facts.get(.w2) orelse return error.InvalidShape;
            const words_per_row: u64 = k64 / 8;
            const ng64: u64 = k64 / 64;
            w0_elems = try validateMoeStackedMatrix(w0f, .uint32, e64, n64, words_per_row, false);
            w1_elems = try validateMoeStackedMatrix(w1f, .bfloat16, e64, n64, ng64, false);
            w2_elems = try validateMoeStackedMatrix(w2f, .bfloat16, e64, n64, ng64, false);
        },
        .fp8_block128 => {
            if ((k % 32) != 0) return error.InvalidShape;
            if (facts.get(.w2) != null) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            const nb_n: u64 = ceilDivPos(n, 128);
            const nb_k: u64 = ceilDivPos(k, 128);
            w0_elems = try validateMoeStackedMatrix(w0f, .uint8, e64, n64, k64, true);
            w1_elems = try validateMoeStackedMatrix(w1f, .float32, e64, nb_n, nb_k, true);
        },
        .mxfp4 => {
            if ((k % 32) != 0) return error.InvalidShape;
            if (facts.get(.w1) != null or facts.get(.w2) != null) return error.InvalidShape;
            const row_bytes = try op_contract.checkedMulU64(k64 / 32, 17);
            w0_elems = try validateMoeStackedMatrix(w0f, .uint8, e64, n64, row_bytes, true);
        },
        .mxfp4_split => {
            if ((k % 32) != 0) return error.InvalidShape;
            if (facts.get(.w2) != null) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            w0_elems = try validateMoeMxfp4SplitNibbles(w0f, e64, n64, k64);
            w1_elems = try validateMoeStackedMatrix(w1f, .uint8, e64, n64, k64 / 32, true);
        },
        .dense_bf16_nn, .mlx_q8_g64, .mlx_q2_g64, .fp8_e4m3, .gguf_q4_0, .gguf_q8_0 => return error.InvalidShape,
    }

    const x_elems = try op_contract.checkedMulU64(tok64, k64);
    return .{
        .dims = .{
            .num_experts = scalars.num_experts,
            .total_assignments = scalars.total_assignments,
            .num_tokens = num_tokens,
            .n = n,
            .k = k,
        },
        .elems = .init(.{
            .expert_offsets = e_plus_1,
            .token_indices = assign64,
            .x_in = x_elems,
            .w0 = w0_elems,
            .w1 = w1_elems,
            .w2 = w2_elems,
            .scatter_indices = scatter_elems,
            .route_weights = rw_elems,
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

fn moeContractArgs(comptime is_scatter: bool) std.enums.EnumArray(NaxBf16MoeArg, op_contract.ArgContract(NaxBf16Route)) {
    return .init(.{
        .expert_offsets = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(1),
            .dtypes = op_contract.DTypeSet.only(.uint32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .token_indices = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(1),
            .dtypes = op_contract.DTypeSet.only(.uint32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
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
            .rank = op_contract.Rank.range(1, 3),
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .uint32, .uint8 }),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .w1 = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.range(1, 3),
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .bfloat16, .float32, .uint8 }),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .w2 = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.range(2, 3),
            .dtypes = op_contract.DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .scatter_indices = .{
            .role = .buffer_ro,
            .required = is_scatter,
            .rank = op_contract.Rank.exact(1),
            .dtypes = op_contract.DTypeSet.only(.uint32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .route_weights = .{
            .role = .buffer_ro,
            .required = is_scatter,
            .rank = op_contract.Rank.exact(1),
            .dtypes = op_contract.DTypeSet.only(.float32),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .y_out = .{
            .role = if (is_scatter) .buffer_rw else .buffer_wo,
            .required = true,
            .rank = op_contract.Rank.exact(2),
            .dtypes = op_contract.DTypeSet.only(if (is_scatter) .float32 else .bfloat16),
            .dtype_as = if (is_scatter) null else @intFromEnum(NaxBf16MoeArg.x_in),
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    });
}

/// Build a single-kernel `op_contract` for one dense or narrow NAX BF16 Metal graph.
/// Each graph's ticket authorizes exclusively its own generated kernel symbol.
pub fn graphContract(comptime graph_id: GraphId) op_contract.OpContract(
    NaxBf16Arg,
    NaxBf16Route,
    NaxBf16ContractScalars,
    NaxBf16Dims,
) {
    const sel = SUPPORTED_COMPOSITIONS[@intFromEnum(graph_id)];
    if (sel.core_kind == .moe_bm32) {
        @compileError("use moeGraphContract for MoE graphs");
    }
    return .{
        .args = SHARED_CONTRACT_ARGS,
        .index = .initFill(.unread),
        .kernels = .init(.{
            .metal = &.{sel.kernel_symbol},
        }),
        .dims = naxBf16Dims,
    };
}

/// Build a single-kernel `op_contract` for one MoE grouped-GEMM NAX BF16 Metal graph.
/// Each graph's ticket authorizes exclusively its own generated kernel symbol.
pub fn moeGraphContract(comptime graph_id: GraphId) op_contract.OpContract(
    NaxBf16MoeArg,
    NaxBf16Route,
    NaxBf16MoeContractScalars,
    NaxBf16MoeDims,
) {
    const sel = SUPPORTED_COMPOSITIONS[@intFromEnum(graph_id)];
    if (sel.core_kind != .moe_bm32) {
        @compileError("use graphContract for dense/narrow graphs");
    }
    const is_scatter = sel.epilogue == .moe_weighted_scatter_f32;
    return .{
        .args = moeContractArgs(is_scatter),
        .index = .initFill(.unread),
        .kernels = .init(.{
            .metal = &.{sel.kernel_symbol},
        }),
        .dims = naxBf16MoeDims,
    };
}

comptime {
    @setEvalBranchQuota(50_000);
    for (std.enums.values(GraphId)) |gid| {
        if (SUPPORTED_COMPOSITIONS[@intFromEnum(gid)].core_kind == .moe_bm32) {
            const c = moeGraphContract(gid);
            op_contract.assertValidDecl(&c);
        } else {
            const c = graphContract(gid);
            op_contract.assertValidDecl(&c);
        }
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
        .moe_nt_bf16,
        .moe_nt_scatter_f32,
        .moe_q4_g64_bf16,
        .moe_q4_g64_scatter_f32,
        .moe_fp8_b128_bf16,
        .moe_mxfp4_bf16,
        .moe_mxfp4_scatter_f32,
        .moe_mxfp4_split_bf16,
        .moe_mxfp4_split_scatter_f32,
        => error.InvalidShape,
        inline else => |gid| blk: {
            const c = comptime graphContract(gid);
            break :blk op_contract.validate(&c, .metal, facts, scalars);
        },
    };
}

fn validateForMoeGraph(
    graph_id: GraphId,
    facts: *const op_contract.Facts(NaxBf16MoeArg),
    scalars: NaxBf16MoeContractScalars,
) op_contract.Error!op_contract.Validated(NaxBf16Route, NaxBf16MoeDims) {
    comptime {
        @setEvalBranchQuota(50_000);
    }
    return switch (graph_id) {
        inline .moe_nt_bf16,
        .moe_nt_scatter_f32,
        .moe_q4_g64_bf16,
        .moe_q4_g64_scatter_f32,
        .moe_fp8_b128_bf16,
        .moe_mxfp4_bf16,
        .moe_mxfp4_scatter_f32,
        .moe_mxfp4_split_bf16,
        .moe_mxfp4_split_scatter_f32,
        => |gid| blk: {
            const c = comptime moeGraphContract(gid);
            break :blk op_contract.validate(&c, .metal, facts, scalars);
        },
        else => error.InvalidShape,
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

fn encodeDense(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxBf16Route, NaxBf16Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    x: qs.Tensor,
    w: DenseWeight,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(w.weight, comptime bufSlot(root, "w_in"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxBf16GemmParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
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

fn encodeFp8(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxBf16Route, NaxBf16Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    x: qs.Tensor,
    qweight: qs.Tensor,
    scales: qs.Tensor,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(qweight, comptime bufSlot(root, "w_fp8"));
    try enc.setTensorReadOnly(scales, comptime bufSlot(root, "w_scales"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxBf16GemmParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeBlockQuant(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxBf16Route, NaxBf16Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    x: qs.Tensor,
    w: BlockQuantWeight,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(w.blocks, comptime bufSlot(root, "w_blocks"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxBf16GemmParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeMxfp4Split(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxBf16Route, NaxBf16Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    x: qs.Tensor,
    w: Mxfp4SplitWeight,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(w.nibbles, comptime bufSlot(root, "w_nibbles"));
    try enc.setTensorReadOnly(w.scales, comptime bufSlot(root, "w_scales"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxBf16GemmParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeMoeDense(
    comptime root: fusion.tree.Root,
    comptime is_scatter: bool,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxBf16Route, NaxBf16MoeDims),
    pso: qs.Pipeline,
    plan: MoeDispatchPlan,
    routing: MoeRoutingSpec,
    x: qs.Tensor,
    w: DenseWeight,
    epilogue: EpilogueSpec,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(routing.expert_offsets, comptime bufSlot(root, "expert_offsets"));
    try enc.setTensorReadOnly(routing.token_indices, comptime bufSlot(root, "token_indices"));
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(w.weight, comptime bufSlot(root, "w_in"));
    if (is_scatter) {
        const sc = epilogue.moe_weighted_scatter_f32;
        try enc.setTensorReadOnly(sc.scatter_indices, comptime bufSlot(root, "scatter_indices"));
        try enc.setTensorReadOnly(sc.route_weights, comptime bufSlot(root, "route_weights"));
    }
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxBf16MoeParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeMoeMlxAffine(
    comptime root: fusion.tree.Root,
    comptime is_scatter: bool,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxBf16Route, NaxBf16MoeDims),
    pso: qs.Pipeline,
    plan: MoeDispatchPlan,
    routing: MoeRoutingSpec,
    x: qs.Tensor,
    w: MlxAffineWeight,
    epilogue: EpilogueSpec,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(routing.expert_offsets, comptime bufSlot(root, "expert_offsets"));
    try enc.setTensorReadOnly(routing.token_indices, comptime bufSlot(root, "token_indices"));
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(w.qweight, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(w.scales, comptime bufSlot(root, "w_scales"));
    try enc.setTensorReadOnly(w.biases, comptime bufSlot(root, "w_biases"));
    if (is_scatter) {
        const sc = epilogue.moe_weighted_scatter_f32;
        try enc.setTensorReadOnly(sc.scatter_indices, comptime bufSlot(root, "scatter_indices"));
        try enc.setTensorReadOnly(sc.route_weights, comptime bufSlot(root, "route_weights"));
    }
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxBf16MoeParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeMoeFp8Block128(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxBf16Route, NaxBf16MoeDims),
    pso: qs.Pipeline,
    plan: MoeDispatchPlan,
    routing: MoeRoutingSpec,
    x: qs.Tensor,
    w: Fp8Block128Weight,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(routing.expert_offsets, comptime bufSlot(root, "expert_offsets"));
    try enc.setTensorReadOnly(routing.token_indices, comptime bufSlot(root, "token_indices"));
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(w.qweight, comptime bufSlot(root, "w_fp8"));
    try enc.setTensorReadOnly(w.scales, comptime bufSlot(root, "w_scales"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxBf16MoeParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeMoeBlockQuant(
    comptime root: fusion.tree.Root,
    comptime is_scatter: bool,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxBf16Route, NaxBf16MoeDims),
    pso: qs.Pipeline,
    plan: MoeDispatchPlan,
    routing: MoeRoutingSpec,
    x: qs.Tensor,
    w: BlockQuantWeight,
    epilogue: EpilogueSpec,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(routing.expert_offsets, comptime bufSlot(root, "expert_offsets"));
    try enc.setTensorReadOnly(routing.token_indices, comptime bufSlot(root, "token_indices"));
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(w.blocks, comptime bufSlot(root, "w_blocks"));
    if (is_scatter) {
        const sc = epilogue.moe_weighted_scatter_f32;
        try enc.setTensorReadOnly(sc.scatter_indices, comptime bufSlot(root, "scatter_indices"));
        try enc.setTensorReadOnly(sc.route_weights, comptime bufSlot(root, "route_weights"));
    }
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxBf16MoeParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeMoeMxfp4Split(
    comptime root: fusion.tree.Root,
    comptime is_scatter: bool,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxBf16Route, NaxBf16MoeDims),
    pso: qs.Pipeline,
    plan: MoeDispatchPlan,
    routing: MoeRoutingSpec,
    x: qs.Tensor,
    w: Mxfp4SplitWeight,
    epilogue: EpilogueSpec,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(routing.expert_offsets, comptime bufSlot(root, "expert_offsets"));
    try enc.setTensorReadOnly(routing.token_indices, comptime bufSlot(root, "token_indices"));
    try enc.setTensorReadOnly(x, comptime bufSlot(root, "x_in"));
    try enc.setTensorReadOnly(w.nibbles, comptime bufSlot(root, "w_nibbles"));
    try enc.setTensorReadOnly(w.scales, comptime bufSlot(root, "w_scales"));
    if (is_scatter) {
        const sc = epilogue.moe_weighted_scatter_f32;
        try enc.setTensorReadOnly(sc.scatter_indices, comptime bufSlot(root, "scatter_indices"));
        try enc.setTensorReadOnly(sc.route_weights, comptime bufSlot(root, "route_weights"));
    }
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try enc.setValue(NaxBf16MoeParams, &plan.params, comptime paramsSlot(root));
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn weightFacts0(weight: WeightSpec) op_contract.ArgFacts {
    return switch (weight) {
        .dense_bf16_nt => |w| w.weight.facts(),
        .dense_bf16_nn => |w| w.weight.facts(),
        .mlx_q4_g64 => |w| w.qweight.facts(),
        .mlx_q8_g64 => |w| w.qweight.facts(),
        .mlx_q2_g64 => |w| w.qweight.facts(),
        .fp8_e4m3 => |w| w.qweight.facts(),
        .fp8_block128 => |w| w.qweight.facts(),
        .gguf_q4_0 => |w| w.blocks.facts(),
        .gguf_q8_0 => |w| w.blocks.facts(),
        .mxfp4 => |w| w.blocks.facts(),
        .mxfp4_split => |w| w.nibbles.facts(),
    };
}

fn weightFacts1(weight: WeightSpec) ?op_contract.ArgFacts {
    return switch (weight) {
        .mlx_q4_g64 => |w| w.scales.facts(),
        .mlx_q8_g64 => |w| w.scales.facts(),
        .mlx_q2_g64 => |w| w.scales.facts(),
        .fp8_e4m3 => |w| w.scales.facts(),
        .fp8_block128 => |w| w.scales.facts(),
        .mxfp4_split => |w| w.scales.facts(),
        .dense_bf16_nt, .dense_bf16_nn, .gguf_q4_0, .gguf_q8_0, .mxfp4 => null,
    };
}

fn weightFacts2(weight: WeightSpec) ?op_contract.ArgFacts {
    return switch (weight) {
        .mlx_q4_g64 => |w| w.biases.facts(),
        .mlx_q8_g64 => |w| w.biases.facts(),
        .mlx_q2_g64 => |w| w.biases.facts(),
        .dense_bf16_nt, .dense_bf16_nn, .fp8_e4m3, .fp8_block128, .gguf_q4_0, .gguf_q8_0, .mxfp4, .mxfp4_split => null,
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
    if (core_kind == .moe_bm32) {
        return error.UnsupportedComposition;
    }

    const selection = try selectGraph(core_kind, weight.format(), epilogue.kind());

    const epi_facts: ?op_contract.ArgFacts = switch (epilogue) {
        .none, .silu => null,
        .residual_add => |e| e.residual.facts(),
        .bias_add => |e| e.bias.facts(),
        .moe_weighted_scatter_f32 => unreachable,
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
        .gemm_nt_bf16 => try encodeDense(graphs.graph_nax_bf16_gemm_nt_bf16.single, enc, v, compiled.pso, plan, x, weight.dense_bf16_nt, y_out),
        .gemm_nn_bf16 => try encodeDense(graphs.graph_nax_bf16_gemm_nn_bf16.single, enc, v, compiled.pso, plan, x, weight.dense_bf16_nn, y_out),
        .gemm_q4_g64_bf16 => try encodeMlxAffine(graphs.graph_nax_bf16_gemm_q4_g64_bf16.single, enc, v, compiled.pso, plan, x, weight.mlx_q4_g64, y_out),
        .gemm_q8_g64_bf16 => try encodeMlxAffine(graphs.graph_nax_bf16_gemm_q8_g64_bf16.single, enc, v, compiled.pso, plan, x, weight.mlx_q8_g64, y_out),
        .gemm_q2_g64_bf16 => try encodeMlxAffine(graphs.graph_nax_bf16_gemm_q2_g64_bf16.single, enc, v, compiled.pso, plan, x, weight.mlx_q2_g64, y_out),
        .gemm_nt_residual_bf16 => try encodeDenseWithEpilogue(graphs.graph_nax_bf16_gemm_nt_residual_bf16.single, "residual", enc, v, compiled.pso, plan, x, weight.dense_bf16_nt, epilogue.residual_add.residual, y_out),
        .gemm_nt_bias_bf16 => try encodeDenseWithEpilogue(graphs.graph_nax_bf16_gemm_nt_bias_bf16.single, "bias", enc, v, compiled.pso, plan, x, weight.dense_bf16_nt, epilogue.bias_add.bias, y_out),
        .gemm_q4_g64_residual_bf16 => try encodeMlxAffineResidual(graphs.graph_nax_bf16_gemm_q4_g64_residual_bf16.single, enc, v, compiled.pso, plan, x, weight.mlx_q4_g64, epilogue.residual_add.residual, y_out),
        .gemm_q4_g64_silu_bf16 => try encodeMlxAffine(graphs.graph_nax_bf16_gemm_q4_g64_silu_bf16.single, enc, v, compiled.pso, plan, x, weight.mlx_q4_g64, y_out),
        .gemm_fp8_e4m3_bf16 => try encodeFp8(graphs.graph_nax_bf16_gemm_fp8_e4m3_bf16.single, enc, v, compiled.pso, plan, x, weight.fp8_e4m3.qweight, weight.fp8_e4m3.scales, y_out),
        .gemm_q4_0_bf16 => try encodeBlockQuant(graphs.graph_nax_bf16_gemm_q4_0_bf16.single, enc, v, compiled.pso, plan, x, weight.gguf_q4_0, y_out),
        .gemm_q8_0_bf16 => try encodeBlockQuant(graphs.graph_nax_bf16_gemm_q8_0_bf16.single, enc, v, compiled.pso, plan, x, weight.gguf_q8_0, y_out),
        .gemm_mxfp4_bf16 => try encodeBlockQuant(graphs.graph_nax_bf16_gemm_mxfp4_bf16.single, enc, v, compiled.pso, plan, x, weight.mxfp4, y_out),
        .gemm_mxfp4_split_bf16 => try encodeMxfp4Split(graphs.graph_nax_bf16_gemm_mxfp4_split_bf16.single, enc, v, compiled.pso, plan, x, weight.mxfp4_split, y_out),
        .gemm_fp8_b128_bf16 => try encodeFp8(graphs.graph_nax_bf16_gemm_fp8_b128_bf16.single, enc, v, compiled.pso, plan, x, weight.fp8_block128.qweight, weight.fp8_block128.scales, y_out),
        .narrow_nt_bf16 => try encodeDense(graphs.graph_nax_bf16_narrow_nt_bf16.single, enc, v, compiled.pso, plan, x, weight.dense_bf16_nt, y_out),
        .narrow_nt_residual_bf16 => try encodeDenseWithEpilogue(graphs.graph_nax_bf16_narrow_nt_residual_bf16.single, "residual", enc, v, compiled.pso, plan, x, weight.dense_bf16_nt, epilogue.residual_add.residual, y_out),
        .narrow_q4_g64_bf16 => try encodeMlxAffine(graphs.graph_nax_bf16_narrow_q4_g64_bf16.single, enc, v, compiled.pso, plan, x, weight.mlx_q4_g64, y_out),
        .narrow_q4_g64_silu_bf16 => try encodeMlxAffine(graphs.graph_nax_bf16_narrow_q4_g64_silu_bf16.single, enc, v, compiled.pso, plan, x, weight.mlx_q4_g64, y_out),
        .narrow_fp8_b128_bf16 => try encodeFp8(graphs.graph_nax_bf16_narrow_fp8_b128_bf16.single, enc, v, compiled.pso, plan, x, weight.fp8_block128.qweight, weight.fp8_block128.scales, y_out),
        .narrow_mxfp4_bf16 => try encodeBlockQuant(graphs.graph_nax_bf16_narrow_mxfp4_bf16.single, enc, v, compiled.pso, plan, x, weight.mxfp4, y_out),
        .narrow_mxfp4_split_bf16 => try encodeMxfp4Split(graphs.graph_nax_bf16_narrow_mxfp4_split_bf16.single, enc, v, compiled.pso, plan, x, weight.mxfp4_split, y_out),
        .moe_nt_bf16,
        .moe_nt_scatter_f32,
        .moe_q4_g64_bf16,
        .moe_q4_g64_scatter_f32,
        .moe_fp8_b128_bf16,
        .moe_mxfp4_bf16,
        .moe_mxfp4_scatter_f32,
        .moe_mxfp4_split_bf16,
        .moe_mxfp4_split_scatter_f32,
        => unreachable,
    }

    return .{
        .plan = plan,
        .metrics = compiled.metrics,
    };
}

/// Validate MoE routing/weight/epilogue tensors, compile and occupancy-gate the live
/// Metal PSO, pack `NaxBf16MoeParams`, and encode any MoE grouped-GEMM or weighted
/// scatter-add NAX BF16 dispatch.
pub fn encodeMoe(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    routing: MoeRoutingSpec,
    x: qs.Tensor,
    weight: WeightSpec,
    epilogue: EpilogueSpec,
    y_out: qs.Tensor,
) DispatchError!MoeDispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) {
        return error.UnsupportedOperation;
    }

    const selection = try selectGraph(.moe_bm32, weight.format(), epilogue.kind());

    const scatter_facts: ?op_contract.ArgFacts = switch (epilogue) {
        .moe_weighted_scatter_f32 => |e| e.scatter_indices.facts(),
        .none => null,
        .residual_add, .bias_add, .silu => unreachable,
    };
    const rw_facts: ?op_contract.ArgFacts = switch (epilogue) {
        .moe_weighted_scatter_f32 => |e| e.route_weights.facts(),
        .none => null,
        .residual_add, .bias_add, .silu => unreachable,
    };

    const facts: op_contract.Facts(NaxBf16MoeArg) = .init(.{
        .expert_offsets = routing.expert_offsets.facts(),
        .token_indices = routing.token_indices.facts(),
        .x_in = x.facts(),
        .w0 = weightFacts0(weight),
        .w1 = weightFacts1(weight),
        .w2 = weightFacts2(weight),
        .scatter_indices = scatter_facts,
        .route_weights = rw_facts,
        .y_out = y_out.facts(),
    });
    const v = try validateForMoeGraph(selection.graph_id, &facts, .{
        .weight_format = weight.format(),
        .epilogue = epilogue.kind(),
        .num_experts = routing.num_experts,
        .total_assignments = routing.total_assignments,
    });

    const plan = try planMoeDispatch(
        weight.format(),
        epilogue.kind(),
        routing.num_experts,
        routing.total_assignments,
        v.dims.n,
        v.dims.k,
    );
    const compiled = try compileAndValidatePipeline(dev, cache, selection);

    switch (selection.graph_id) {
        .moe_nt_bf16 => try encodeMoeDense(graphs.graph_nax_bf16_moe_nt_bf16.single, false, enc, v, compiled.pso, plan, routing, x, weight.dense_bf16_nt, epilogue, y_out),
        .moe_nt_scatter_f32 => try encodeMoeDense(graphs.graph_nax_bf16_moe_nt_scatter_f32.single, true, enc, v, compiled.pso, plan, routing, x, weight.dense_bf16_nt, epilogue, y_out),
        .moe_q4_g64_bf16 => try encodeMoeMlxAffine(graphs.graph_nax_bf16_moe_q4_g64_bf16.single, false, enc, v, compiled.pso, plan, routing, x, weight.mlx_q4_g64, epilogue, y_out),
        .moe_q4_g64_scatter_f32 => try encodeMoeMlxAffine(graphs.graph_nax_bf16_moe_q4_g64_scatter_f32.single, true, enc, v, compiled.pso, plan, routing, x, weight.mlx_q4_g64, epilogue, y_out),
        .moe_fp8_b128_bf16 => try encodeMoeFp8Block128(graphs.graph_nax_bf16_moe_fp8_b128_bf16.single, enc, v, compiled.pso, plan, routing, x, weight.fp8_block128, y_out),
        .moe_mxfp4_bf16 => try encodeMoeBlockQuant(graphs.graph_nax_bf16_moe_mxfp4_bf16.single, false, enc, v, compiled.pso, plan, routing, x, weight.mxfp4, epilogue, y_out),
        .moe_mxfp4_scatter_f32 => try encodeMoeBlockQuant(graphs.graph_nax_bf16_moe_mxfp4_scatter_f32.single, true, enc, v, compiled.pso, plan, routing, x, weight.mxfp4, epilogue, y_out),
        .moe_mxfp4_split_bf16 => try encodeMoeMxfp4Split(graphs.graph_nax_bf16_moe_mxfp4_split_bf16.single, false, enc, v, compiled.pso, plan, routing, x, weight.mxfp4_split, epilogue, y_out),
        .moe_mxfp4_split_scatter_f32 => try encodeMoeMxfp4Split(graphs.graph_nax_bf16_moe_mxfp4_split_scatter_f32.single, true, enc, v, compiled.pso, plan, routing, x, weight.mxfp4_split, epilogue, y_out),
        else => unreachable,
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
        Fp8E4m3Weight,
        Fp8Block128Weight,
        BlockQuantWeight,
        Mxfp4SplitWeight,
        ResidualEpilogue,
        BiasEpilogue,
        MoeWeightedScatterEpilogue,
        MoeRoutingSpec,
        TileSpec,
        OccupancyContract,
        PsoMetrics,
        GraphSelection,
        DispatchPlan,
        MoeDispatchPlan,
        CompiledPipeline,
        DispatchResult,
        MoeDispatchResult,
        NaxBf16ContractScalars,
        NaxBf16MoeContractScalars,
        NaxBf16Dims,
        NaxBf16MoeDims,
    }) |T| {
        const si = @typeInfo(T).@"struct";
        inline for (si.field_attrs) |fa| {
            try std.testing.expect(fa.default_value_ptr == null);
        }
    }
    // Core `CompiledKernel.static_tg_memory_bytes` and `Pipeline.static_tg_memory_bytes`
    // must carry no default value so missing telemetry cannot fail open as 0 B.
    inline for (.{ qs.backend.CompiledKernel, qs.Pipeline }) |CoreT| {
        const idx = std.meta.fieldIndex(CoreT, "static_tg_memory_bytes").?;
        try std.testing.expect(@typeInfo(CoreT).@"struct".field_attrs[idx].default_value_ptr == null);
    }
    // `MoeRoutingSpec` derives `grid_y` from `total_assignments`; no unchecked caller tile bound.
    try std.testing.expect(!@hasField(MoeRoutingSpec, "max_m_tiles_per_expert"));
}

test "nax_bf16 dispatch: selectGraph covers all 31 supported compositions with exact kernel symbols and contracts" {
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
        // Standard BM=64 MatmulCore (15)
        .{ .ck = .matmul_bm64, .wf = .dense_bf16_nt, .ep = .none, .id = .gemm_nt_bf16, .sym = "qs_fus__nax_bf16_gemm_nt_bf16", .bm = 64, .split_k = 1, .k_quantum = 1, .tgp = false },
        .{ .ck = .matmul_bm64, .wf = .dense_bf16_nn, .ep = .none, .id = .gemm_nn_bf16, .sym = "qs_fus__nax_bf16_gemm_nn_bf16", .bm = 64, .split_k = 1, .k_quantum = 1, .tgp = false },
        .{ .ck = .matmul_bm64, .wf = .mlx_q4_g64, .ep = .none, .id = .gemm_q4_g64_bf16, .sym = "qs_fus__nax_bf16_gemm_q4_g64_bf16", .bm = 64, .split_k = 1, .k_quantum = 64, .tgp = true },
        .{ .ck = .matmul_bm64, .wf = .mlx_q8_g64, .ep = .none, .id = .gemm_q8_g64_bf16, .sym = "qs_fus__nax_bf16_gemm_q8_g64_bf16", .bm = 64, .split_k = 1, .k_quantum = 64, .tgp = true },
        .{ .ck = .matmul_bm64, .wf = .mlx_q2_g64, .ep = .none, .id = .gemm_q2_g64_bf16, .sym = "qs_fus__nax_bf16_gemm_q2_g64_bf16", .bm = 64, .split_k = 1, .k_quantum = 64, .tgp = true },
        .{ .ck = .matmul_bm64, .wf = .dense_bf16_nt, .ep = .residual_add, .id = .gemm_nt_residual_bf16, .sym = "qs_fus__nax_bf16_gemm_nt_residual_bf16", .bm = 64, .split_k = 1, .k_quantum = 1, .tgp = false },
        .{ .ck = .matmul_bm64, .wf = .dense_bf16_nt, .ep = .bias_add, .id = .gemm_nt_bias_bf16, .sym = "qs_fus__nax_bf16_gemm_nt_bias_bf16", .bm = 64, .split_k = 1, .k_quantum = 1, .tgp = false },
        .{ .ck = .matmul_bm64, .wf = .mlx_q4_g64, .ep = .residual_add, .id = .gemm_q4_g64_residual_bf16, .sym = "qs_fus__nax_bf16_gemm_q4_g64_residual_bf16", .bm = 64, .split_k = 1, .k_quantum = 64, .tgp = true },
        .{ .ck = .matmul_bm64, .wf = .mlx_q4_g64, .ep = .silu, .id = .gemm_q4_g64_silu_bf16, .sym = "qs_fus__nax_bf16_gemm_q4_g64_silu_bf16", .bm = 64, .split_k = 1, .k_quantum = 64, .tgp = true },
        .{ .ck = .matmul_bm64, .wf = .fp8_e4m3, .ep = .none, .id = .gemm_fp8_e4m3_bf16, .sym = "qs_fus__nax_bf16_gemm_fp8_e4m3_bf16", .bm = 64, .split_k = 1, .k_quantum = 32, .tgp = true },
        .{ .ck = .matmul_bm64, .wf = .gguf_q4_0, .ep = .none, .id = .gemm_q4_0_bf16, .sym = "qs_fus__nax_bf16_gemm_q4_0_bf16", .bm = 64, .split_k = 1, .k_quantum = 32, .tgp = true },
        .{ .ck = .matmul_bm64, .wf = .gguf_q8_0, .ep = .none, .id = .gemm_q8_0_bf16, .sym = "qs_fus__nax_bf16_gemm_q8_0_bf16", .bm = 64, .split_k = 1, .k_quantum = 32, .tgp = true },
        .{ .ck = .matmul_bm64, .wf = .mxfp4, .ep = .none, .id = .gemm_mxfp4_bf16, .sym = "qs_fus__nax_bf16_gemm_mxfp4_bf16", .bm = 64, .split_k = 1, .k_quantum = 32, .tgp = true },
        .{ .ck = .matmul_bm64, .wf = .mxfp4_split, .ep = .none, .id = .gemm_mxfp4_split_bf16, .sym = "qs_fus__nax_bf16_gemm_mxfp4_split_bf16", .bm = 64, .split_k = 1, .k_quantum = 32, .tgp = true },
        .{ .ck = .matmul_bm64, .wf = .fp8_block128, .ep = .none, .id = .gemm_fp8_b128_bf16, .sym = "qs_fus__nax_bf16_gemm_fp8_b128_bf16", .bm = 64, .split_k = 1, .k_quantum = 32, .tgp = true },
        // Narrow BM=16 in-TG Split-K=2 Decode Core (7)
        .{ .ck = .narrow_bm16, .wf = .dense_bf16_nt, .ep = .none, .id = .narrow_nt_bf16, .sym = "qs_fus__nax_bf16_narrow_nt_bf16", .bm = 16, .split_k = 2, .k_quantum = 1, .tgp = false },
        .{ .ck = .narrow_bm16, .wf = .dense_bf16_nt, .ep = .residual_add, .id = .narrow_nt_residual_bf16, .sym = "qs_fus__nax_bf16_narrow_nt_residual_bf16", .bm = 16, .split_k = 2, .k_quantum = 1, .tgp = false },
        .{ .ck = .narrow_bm16, .wf = .mlx_q4_g64, .ep = .none, .id = .narrow_q4_g64_bf16, .sym = "qs_fus__nax_bf16_narrow_q4_g64_bf16", .bm = 16, .split_k = 2, .k_quantum = 64, .tgp = true },
        .{ .ck = .narrow_bm16, .wf = .mlx_q4_g64, .ep = .silu, .id = .narrow_q4_g64_silu_bf16, .sym = "qs_fus__nax_bf16_narrow_q4_g64_silu_bf16", .bm = 16, .split_k = 2, .k_quantum = 64, .tgp = true },
        .{ .ck = .narrow_bm16, .wf = .fp8_block128, .ep = .none, .id = .narrow_fp8_b128_bf16, .sym = "qs_fus__nax_bf16_narrow_fp8_b128_bf16", .bm = 16, .split_k = 2, .k_quantum = 32, .tgp = true },
        .{ .ck = .narrow_bm16, .wf = .mxfp4, .ep = .none, .id = .narrow_mxfp4_bf16, .sym = "qs_fus__nax_bf16_narrow_mxfp4_bf16", .bm = 16, .split_k = 2, .k_quantum = 32, .tgp = true },
        .{ .ck = .narrow_bm16, .wf = .mxfp4_split, .ep = .none, .id = .narrow_mxfp4_split_bf16, .sym = "qs_fus__nax_bf16_narrow_mxfp4_split_bf16", .bm = 16, .split_k = 2, .k_quantum = 32, .tgp = true },
        // MoE BM=32 Grouped-GEMM Core (9)
        .{ .ck = .moe_bm32, .wf = .dense_bf16_nt, .ep = .none, .id = .moe_nt_bf16, .sym = "qs_fus__nax_bf16_moe_nt_bf16", .bm = 32, .split_k = 1, .k_quantum = 1, .tgp = false },
        .{ .ck = .moe_bm32, .wf = .dense_bf16_nt, .ep = .moe_weighted_scatter_f32, .id = .moe_nt_scatter_f32, .sym = "qs_fus__nax_bf16_moe_nt_scatter_f32", .bm = 32, .split_k = 1, .k_quantum = 1, .tgp = false },
        .{ .ck = .moe_bm32, .wf = .mlx_q4_g64, .ep = .none, .id = .moe_q4_g64_bf16, .sym = "qs_fus__nax_bf16_moe_q4_g64_bf16", .bm = 32, .split_k = 1, .k_quantum = 64, .tgp = true },
        .{ .ck = .moe_bm32, .wf = .mlx_q4_g64, .ep = .moe_weighted_scatter_f32, .id = .moe_q4_g64_scatter_f32, .sym = "qs_fus__nax_bf16_moe_q4_g64_scatter_f32", .bm = 32, .split_k = 1, .k_quantum = 64, .tgp = true },
        .{ .ck = .moe_bm32, .wf = .fp8_block128, .ep = .none, .id = .moe_fp8_b128_bf16, .sym = "qs_fus__nax_bf16_moe_fp8_b128_bf16", .bm = 32, .split_k = 1, .k_quantum = 32, .tgp = true },
        .{ .ck = .moe_bm32, .wf = .mxfp4, .ep = .none, .id = .moe_mxfp4_bf16, .sym = "qs_fus__nax_bf16_moe_mxfp4_bf16", .bm = 32, .split_k = 1, .k_quantum = 32, .tgp = true },
        .{ .ck = .moe_bm32, .wf = .mxfp4, .ep = .moe_weighted_scatter_f32, .id = .moe_mxfp4_scatter_f32, .sym = "qs_fus__nax_bf16_moe_mxfp4_scatter_f32", .bm = 32, .split_k = 1, .k_quantum = 32, .tgp = true },
        .{ .ck = .moe_bm32, .wf = .mxfp4_split, .ep = .none, .id = .moe_mxfp4_split_bf16, .sym = "qs_fus__nax_bf16_moe_mxfp4_split_bf16", .bm = 32, .split_k = 1, .k_quantum = 32, .tgp = true },
        .{ .ck = .moe_bm32, .wf = .mxfp4_split, .ep = .moe_weighted_scatter_f32, .id = .moe_mxfp4_split_scatter_f32, .sym = "qs_fus__nax_bf16_moe_mxfp4_split_scatter_f32", .bm = 32, .split_k = 1, .k_quantum = 32, .tgp = true },
    };

    try std.testing.expectEqual(@as(usize, 31), expected.len);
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
    try std.testing.expectEqual(@as(usize, 31), supported_count);
    try std.testing.expectEqual(@as(usize, 3 * 11 * 5 - 31), unsupported_count);

    try std.testing.expectError(error.UnsupportedComposition, selectGraph(.matmul_bm64, .dense_bf16_nt, .silu));
    try std.testing.expectError(error.UnsupportedComposition, selectGraph(.matmul_bm64, .dense_bf16_nt, .moe_weighted_scatter_f32));
    try std.testing.expectError(error.UnsupportedComposition, selectGraph(.narrow_bm16, .dense_bf16_nn, .none));
    try std.testing.expectError(error.UnsupportedComposition, selectGraph(.narrow_bm16, .mlx_q4_g64, .residual_add));
    try std.testing.expectError(error.UnsupportedComposition, selectGraph(.moe_bm32, .fp8_block128, .moe_weighted_scatter_f32));
    try std.testing.expectError(error.UnsupportedComposition, selectGraph(.moe_bm32, .dense_bf16_nt, .bias_add));
}

test "nax_bf16 dispatch: planDispatch and planMoeDispatch grid math edge cases and refusals" {
    // Standard BM=64 aligned & odd
    const p_aligned = try planDispatch(.matmul_bm64, .dense_bf16_nt, .none, 128, 256, 64);
    try std.testing.expectEqual([3]u32{ 4, 2, 1 }, p_aligned.grid);
    try std.testing.expectEqual([3]u32{ 32, 4, 1 }, p_aligned.tg);
    try std.testing.expectEqual(@as(u32, 128), p_aligned.params.m_dim);
    try std.testing.expectEqual(@as(u32, 256), p_aligned.params.n_dim);
    try std.testing.expectEqual(@as(u32, 64), p_aligned.params.k_dim);

    const p_odd = try planDispatch(.matmul_bm64, .dense_bf16_nt, .bias_add, 37, 71, 33);
    try std.testing.expectEqual([3]u32{ 2, 1, 1 }, p_odd.grid);

    const p_fp8_b128 = try planDispatch(.matmul_bm64, .fp8_block128, .none, 73, 135, 192);
    try std.testing.expectEqual([3]u32{ 3, 2, 1 }, p_fp8_b128.grid);

    // Narrow BM=16 Split-K=2 (in-TG reduction => grid_z == 1)
    const p_narrow_1 = try planDispatch(.narrow_bm16, .mlx_q4_g64, .silu, 1, 135, 192);
    try std.testing.expectEqual([3]u32{ 3, 1, 1 }, p_narrow_1.grid);
    try std.testing.expectEqual([3]u32{ 32, 4, 1 }, p_narrow_1.tg);

    const p_narrow_17 = try planDispatch(.narrow_bm16, .fp8_block128, .none, 17, 71, 160);
    try std.testing.expectEqual([3]u32{ 2, 2, 1 }, p_narrow_17.grid);

    // MoE BM=32 grouped-GEMM & scatter-add: grid_y is derived directly from total_assignments
    // (`ceil(total_assignments / 32)`), guaranteeing full row coverage for any skewed expert.
    const p_moe = try planMoeDispatch(.mlx_q4_g64, .moe_weighted_scatter_f32, 6, 95, 135, 256);
    try std.testing.expectEqual([3]u32{ 3, 3, 6 }, p_moe.grid);
    try std.testing.expectEqual([3]u32{ 32, 4, 1 }, p_moe.tg);
    try std.testing.expectEqual(@as(u32, 6), p_moe.params.num_experts);
    try std.testing.expectEqual(@as(u32, 95), p_moe.params.total_assignments);
    try std.testing.expectEqual(@as(u32, 135), p_moe.params.n_dim);
    try std.testing.expectEqual(@as(u32, 256), p_moe.params.k_dim);

    // Skewed-expert boundary: 32 -> 1 tile, 33 -> 2 tiles, 35 -> 2 tiles (covers rows 32..34).
    try std.testing.expectEqual([3]u32{ 1, 1, 4 }, (try planMoeDispatch(.dense_bf16_nt, .none, 4, 32, 64, 64)).grid);
    try std.testing.expectEqual([3]u32{ 1, 2, 4 }, (try planMoeDispatch(.dense_bf16_nt, .none, 4, 33, 64, 64)).grid);
    try std.testing.expectEqual([3]u32{ 3, 2, 4 }, (try planMoeDispatch(.mxfp4, .none, 4, 35, 135, 128)).grid);

    // Refusals: moe_bm32 rejected by planDispatch, zero dims, K-quantum misalignment, unsupported compositions
    try std.testing.expectError(error.UnsupportedComposition, planDispatch(.moe_bm32, .dense_bf16_nt, .none, 32, 64, 64));
    try std.testing.expectError(error.InvalidShape, planDispatch(.matmul_bm64, .dense_bf16_nt, .none, 0, 64, 64));
    try std.testing.expectError(error.InvalidShape, planDispatch(.narrow_bm16, .dense_bf16_nt, .none, 16, 0, 64));
    try std.testing.expectError(error.InvalidShape, planDispatch(.narrow_bm16, .dense_bf16_nt, .none, 16, 64, 0));
    try std.testing.expectError(error.InvalidShape, planDispatch(.matmul_bm64, .mlx_q4_g64, .none, 64, 64, 32));
    try std.testing.expectError(error.InvalidShape, planDispatch(.narrow_bm16, .fp8_block128, .none, 16, 64, 16));
    try std.testing.expectError(error.InvalidShape, planDispatch(.matmul_bm64, .mxfp4, .none, 64, 64, 48));
    try std.testing.expectError(error.UnsupportedComposition, planDispatch(.matmul_bm64, .mxfp4, .bias_add, 64, 64, 64));

    try std.testing.expectError(error.InvalidShape, planMoeDispatch(.dense_bf16_nt, .none, 0, 16, 64, 64));
    try std.testing.expectError(error.InvalidShape, planMoeDispatch(.dense_bf16_nt, .none, 4, 0, 64, 64));
    try std.testing.expectError(error.InvalidShape, planMoeDispatch(.dense_bf16_nt, .none, 4, 16, 0, 64));
    try std.testing.expectError(error.InvalidShape, planMoeDispatch(.dense_bf16_nt, .none, 4, 16, 64, 0));
    try std.testing.expectError(error.InvalidShape, planMoeDispatch(.mlx_q4_g64, .none, 4, 16, 64, 32));
    try std.testing.expectError(error.InvalidShape, planMoeDispatch(.mxfp4, .moe_weighted_scatter_f32, 4, 16, 64, 16));
    try std.testing.expectError(error.UnsupportedComposition, planMoeDispatch(.fp8_block128, .moe_weighted_scatter_f32, 4, 16, 64, 64));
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
        fn encSetKernel(_: *anyopaque, _: *anyopaque) void {}
        fn encSetBuffer(_: *anyopaque, _: *anyopaque, _: usize, _: u32) void {}
        fn encSetBytes(_: *anyopaque, _: *const anyopaque, _: usize, _: u32) void {}
        fn encSetSharedMem(_: *anyopaque, _: usize, _: u32) void {}
        fn encBarrier(_: *anyopaque) void {}
        fn encLaunchBlocks(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn encLaunchThreads(_: *anyopaque, _: [3]u32, _: [3]u32) void {}
        fn encEnd(_: *anyopaque) void {}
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
            .encSetKernel = encSetKernel,
            .encSetBuffer = encSetBuffer,
            .encSetBuffers = null,
            .encReplayBatch = null,
            .encSetBytes = encSetBytes,
            .encSetSharedMem = encSetSharedMem,
            .encBarrier = encBarrier,
            .encLaunchBlocks = encLaunchBlocks,
            .encLaunchThreads = encLaunchThreads,
            .encEnd = encEnd,
            .cmdAddCompletedHandler = cmdAddCompletedHandler,
            .cmdCommitAsync = cmdCommitAsync,
            .cmdWait = cmdWait,
            .cmdCommitAndWait = cmdCommitAndWait,
            .cmdRelease = cmdRelease,
            .lastError = lastError,
        };
    };

    const sel = try selectGraph(.matmul_bm64, .mlx_q4_g64, .none);

    // 1. Cross the C ABI v2 plugin boundary: even if the backend's PSO exceeds the SRAM
    //    ceiling (20480 B > 16384 B), C ABI v2 does not carry `static_tg_memory_bytes`,
    //    so the C-plugin trampoline reports `null` and the gate fails closed.
    Mock.compile_calls = 0;
    Mock.reported_static_tg = 20480;
    const c_vt = reg.exportZigVTable(&Mock.vtable, "0.1.0");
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

    // 2. Native Zig VTable with explicit `static_tg_memory_bytes`:
    //    - 20480 B fails with `ThreadgroupSramExceeded`
    //    - `null` fails with `StaticTgMemoryUnknown`
    //    - 0 B (direct dense graph) passes and preserves `0`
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
        const compiled = try compileAndValidatePipeline(native_dev, &cache_zero, try selectGraph(.matmul_bm64, .dense_bf16_nt, .none));
        try std.testing.expectEqual(@as(?u32, 0), compiled.metrics.static_tg_memory_bytes);
    }
}

test "nax_bf16 dispatch: op_contract validates dense, narrow, FP8-B128, and MoE contracts headlessly" {
    // 1. Dense/narrow MLX Q4_G64 + Residual
    {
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
            op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.nax_bf16_narrow_q4_g64_bf16_metal_fn)),
        );

        // Refuses non-contiguous input & output aliasing with residual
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
    }

    // 2. Narrow FP8-Block128 (2D scale blocks [ceil(N/128), ceil(K/128)])
    {
        const x_t = try qs.Tensor.initContiguous(@ptrFromInt(0x10000), 0, null, &.{ 5, 192 }, .bfloat16);
        const wf_t = try qs.Tensor.initContiguous(@ptrFromInt(0x20000), 0, null, &.{ 135, 192 }, .uint8);
        const ws_t = try qs.Tensor.initContiguous(@ptrFromInt(0x30000), 0, null, &.{ 2, 2 }, .float32);
        const y_t = try qs.Tensor.initContiguous(@ptrFromInt(0x40000), 0, null, &.{ 5, 135 }, .bfloat16);

        const facts: op_contract.Facts(NaxBf16Arg) = .init(.{
            .x_in = x_t.facts(),
            .w0 = wf_t.facts(),
            .w1 = ws_t.facts(),
            .w2 = null,
            .epilogue_buf = null,
            .y_out = y_t.facts(),
        });
        const c = comptime graphContract(.narrow_fp8_b128_bf16);
        const v = try op_contract.validate(&c, .metal, &facts, .{
            .weight_format = .fp8_block128,
            .epilogue = .none,
        });
        try std.testing.expectEqual(@as(u32, 5), v.dims.m);
        try std.testing.expectEqual(@as(u32, 135), v.dims.n);
        try std.testing.expectEqual(@as(u32, 192), v.dims.k);

        // Wrong scale block count refused
        const bad_ws = try qs.Tensor.initContiguous(@ptrFromInt(0x30000), 0, null, &.{ 1, 2 }, .float32);
        const bad_facts: op_contract.Facts(NaxBf16Arg) = .init(.{
            .x_in = x_t.facts(),
            .w0 = wf_t.facts(),
            .w1 = bad_ws.facts(),
            .w2 = null,
            .epilogue_buf = null,
            .y_out = y_t.facts(),
        });
        try std.testing.expectError(error.InvalidShape, op_contract.validate(&c, .metal, &bad_facts, .{
            .weight_format = .fp8_block128,
            .epilogue = .none,
        }));
    }

    // 3. MoE Q4_G64 + Weighted Scatter-Add (allows RO alias token_indices == scatter_indices, refuses WO/RW alias)
    {
        const off_t = try qs.Tensor.initContiguous(@ptrFromInt(0x100000), 0, null, &.{7}, .uint32);
        const tok_t = try qs.Tensor.initContiguous(@ptrFromInt(0x110000), 0, null, &.{95}, .uint32);
        const x_t = try qs.Tensor.initContiguous(@ptrFromInt(0x120000), 0, null, &.{ 48, 256 }, .bfloat16);
        const wq_t = try qs.Tensor.initContiguous(@ptrFromInt(0x130000), 0, null, &.{ 6 * 135, 32 }, .uint32);
        const ws_t = try qs.Tensor.initContiguous(@ptrFromInt(0x140000), 0, null, &.{ 6 * 135, 4 }, .bfloat16);
        const wb_t = try qs.Tensor.initContiguous(@ptrFromInt(0x150000), 0, null, &.{ 6 * 135, 4 }, .bfloat16);
        const rw_t = try qs.Tensor.initContiguous(@ptrFromInt(0x160000), 0, null, &.{95}, .float32);
        const y_t = try qs.Tensor.initContiguous(@ptrFromInt(0x170000), 0, null, &.{ 48, 135 }, .float32);

        const facts: op_contract.Facts(NaxBf16MoeArg) = .init(.{
            .expert_offsets = off_t.facts(),
            .token_indices = tok_t.facts(),
            .x_in = x_t.facts(),
            .w0 = wq_t.facts(),
            .w1 = ws_t.facts(),
            .w2 = wb_t.facts(),
            .scatter_indices = tok_t.facts(),
            .route_weights = rw_t.facts(),
            .y_out = y_t.facts(),
        });
        const c = comptime moeGraphContract(.moe_q4_g64_scatter_f32);
        const v = try op_contract.validate(&c, .metal, &facts, .{
            .weight_format = .mlx_q4_g64,
            .epilogue = .moe_weighted_scatter_f32,
            .num_experts = 6,
            .total_assignments = 95,
        });
        try std.testing.expectEqual(@as(u32, 6), v.dims.num_experts);
        try std.testing.expectEqual(@as(u32, 95), v.dims.total_assignments);
        try std.testing.expectEqual(@as(u32, 48), v.dims.num_tokens);
        try op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.nax_bf16_moe_q4_g64_scatter_f32_metal_fn));
        try std.testing.expectError(
            error.UnvalidatedDispatch,
            op_contract.checkBind(v.ticket(), op_contract.pipelineKernelId(fusion_gen.nax_bf16_moe_q4_g64_bf16_metal_fn)),
        );

        // Wrong scatter y_out dtype (bfloat16 instead of float32) refused
        const bad_y = try qs.Tensor.initContiguous(@ptrFromInt(0x180000), 0, null, &.{ 48, 135 }, .bfloat16);
        const bad_facts: op_contract.Facts(NaxBf16MoeArg) = .init(.{
            .expert_offsets = off_t.facts(),
            .token_indices = tok_t.facts(),
            .x_in = x_t.facts(),
            .w0 = wq_t.facts(),
            .w1 = ws_t.facts(),
            .w2 = wb_t.facts(),
            .scatter_indices = tok_t.facts(),
            .route_weights = rw_t.facts(),
            .y_out = bad_y.facts(),
        });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&c, .metal, &bad_facts, .{
            .weight_format = .mlx_q4_g64,
            .epilogue = .moe_weighted_scatter_f32,
            .num_experts = 6,
            .total_assignments = 95,
        }));
    }

    // 4. Zero-copy split MXFP4: accepts both [N, K/2] u8 and [N, K/8] u32 nibbles + [N, K/32] u8 scales (dense & MoE)
    {
        const x_t = try qs.Tensor.initContiguous(@ptrFromInt(0x210000), 0, null, &.{ 17, 160 }, .bfloat16);
        const nib_u8 = try qs.Tensor.initContiguous(@ptrFromInt(0x220000), 0, null, &.{ 71, 80 }, .uint8);
        const nib_u32 = try qs.Tensor.initContiguous(@ptrFromInt(0x230000), 0, null, &.{ 71, 20 }, .uint32);
        const scl_u8 = try qs.Tensor.initContiguous(@ptrFromInt(0x240000), 0, null, &.{ 71, 5 }, .uint8);
        const y_t = try qs.Tensor.initContiguous(@ptrFromInt(0x250000), 0, null, &.{ 17, 71 }, .bfloat16);
        const c = comptime graphContract(.gemm_mxfp4_split_bf16);
        inline for (.{ nib_u8, nib_u32 }) |nib_t| {
            const facts: op_contract.Facts(NaxBf16Arg) = .init(.{
                .x_in = x_t.facts(),
                .w0 = nib_t.facts(),
                .w1 = scl_u8.facts(),
                .w2 = null,
                .epilogue_buf = null,
                .y_out = y_t.facts(),
            });
            const v = try op_contract.validate(&c, .metal, &facts, .{
                .weight_format = .mxfp4_split,
                .epilogue = .none,
            });
            try std.testing.expectEqual(@as(u32, 160), v.dims.k);
        }
        // Wrong scale dtype (f32 instead of u8) refused
        const bad_scl = try qs.Tensor.initContiguous(@ptrFromInt(0x240000), 0, null, &.{ 71, 5 }, .float32);
        const bad_facts: op_contract.Facts(NaxBf16Arg) = .init(.{
            .x_in = x_t.facts(),
            .w0 = nib_u8.facts(),
            .w1 = bad_scl.facts(),
            .w2 = null,
            .epilogue_buf = null,
            .y_out = y_t.facts(),
        });
        try std.testing.expectError(error.InvalidDType, op_contract.validate(&c, .metal, &bad_facts, .{
            .weight_format = .mxfp4_split,
            .epilogue = .none,
        }));
    }
}
