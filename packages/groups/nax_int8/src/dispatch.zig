// SPDX-License-Identifier: Apache-2.0
//! Single-owner typed runtime dispatch and Metal PSO occupancy-floor gate for
//! composable Apple Metal 4.0 NAX INT8 graphs (`quickgroup-nax-int8`).
//!
//! Covers all 29 composable single-output NAX INT8 graphs across all 3 cores
//! (including all 26 `KernelGroup.nax_int8` graphs plus the 3 dense W8A8/W8A16
//! B256f baseline graphs):
//! - Dense `NaxMatmulCore` (11 graphs): W8A8 B256f, B256f row-scaled, W8A16 B256f,
//!   HINT4L_G16 (+ residual_add), HINT4M_G32, HINT8_H256, GGUF Q8_0 (FG=32),
//!   B256f bias_add, and vectorized 17B + zero-copy split OCP MXFP4 -> INT8 (FG=32).
//! - MoE `NaxInt8MoeCore` (10 graphs): grouped-GEMM BF16 and weighted atomic
//!   scatter-add F32 across W8A8 B256f, HINT4L_G16, HINT4M_G32, HINT8_H256,
//!   17B MXFP4 -> INT8, and zero-copy split MXFP4 -> INT8.
//! - Wave-31B Decode GEMV `NaxInt8GemvCore` (8 graphs): M=1 and M=4 BF16 decode
//!   tiled over `gid.y` across W8A8/W8A16 B256f, HINT8_H256, HINT4L_G16 (+ residual_add),
//!   HINT4M_G32, 17B MXFP4 -> INT8, and zero-copy split MXFP4 -> INT8.
//!
//! Design invariants:
//! - Zero default field values on all public descriptor and contract structs.
//! - Exhaustive selection tables per core; unsupported compositions fail closed
//!   with `error.UnsupportedComposition` (zero silent fallback).
//! - Live Metal PSO occupancy-floor gate validates `maxTotalThreadsPerThreadgroup`,
//!   `threadExecutionWidth`, and `staticThreadgroupMemoryLength <= 16384` before
//!   encoding any dispatch.
//! - Buffer binding slots and `Params` ABI layouts come directly from
//!   `quickgroup_fusion` ABI derivation and `qs_fusion_generated` artifacts.

const std = @import("std");
const qs = @import("quicksilver");
const fusion = @import("quickgroup_fusion");
const fusion_gen = @import("qs_fusion_generated");

const op_contract = qs.op_contract;
const graphs = @import("graphs.zig");

pub const NaxInt8GemmParams = graphs.NaxInt8GemmHint4lG16Bf16Params;
pub const NaxInt8MoeParams = graphs.NaxInt8MoeParams;
pub const NaxInt8GemvParams = graphs.NaxInt8GemvParams;

pub const SIMD_WIDTH: u32 = 32;
pub const MAX_STATIC_TG_SRAM_BYTES: u32 = 16384;

pub const CoreKind = enum(u8) {
    dense_gemm,
    moe_grouped_gemm,
    decode_gemv,
};

pub const ActivationKind = enum(u8) {
    int8_b256f,
    int8_g32,
    bf16,
};

pub const WeightFormat = enum(u8) {
    b256f,
    b256f_row,
    w8a16_b256f,
    hint4l_g16_h256,
    hint4m_g32_h256,
    hint8_h256,
    gguf_q8_0,
    mxfp4_g32,
    mxfp4_split_int8,
};

pub const EpilogueKind = enum(u8) {
    none,
    residual_add,
    bias_add,
};

pub const MoeOutputKind = enum(u8) {
    grouped_bf16,
    weighted_scatter_f32,
};

pub const GemvBatchTile = enum(u8) {
    m1,
    m4,

    pub fn bm(self: GemvBatchTile) u32 {
        return switch (self) {
            .m1 => 1,
            .m4 => 4,
        };
    }
};

pub const GraphId = enum(u8) {
    // Dense NaxMatmulCore (10)
    gemm_i8_b256f_bf16,
    gemm_i8_br_bf16,
    w8a16_b256f_bf16,
    gemm_hint4l_g16_bf16,
    gemm_hint8_packed_bf16,
    gemm_q8_0_bf16,
    gemm_hint4l_g16_residual_bf16,
    gemm_b256f_bias_bf16,
    gemm_hint4m_g32_bf16,
    gemm_mxfp4_bf16,
    gemm_mxfp4_split_bf16,
    // MoE NaxInt8MoeCore (10)
    moe_i8_b256f_bf16,
    moe_i8_b256f_scatter_f32,
    moe_hint4l_g16_bf16,
    moe_hint4l_g16_scatter_f32,
    moe_hint4m_g32_bf16,
    moe_hint8_packed_bf16,
    moe_mxfp4_bf16,
    moe_mxfp4_scatter_f32,
    moe_mxfp4_split_bf16,
    moe_mxfp4_split_scatter_f32,
    // Wave-31B Decode GEMV NaxInt8GemvCore (8)
    gemv_i8_b256f_m1_bf16,
    gemv_i8_b256f_m4_bf16,
    gemv_hint8_packed_m1_bf16,
    gemv_hint4l_g16_m1_bf16,
    gemv_hint4l_g16_m1_residual_bf16,
    gemv_hint4m_g32_m1_bf16,
    gemv_mxfp4_m1_bf16,
    gemv_mxfp4_split_m1_bf16,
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
    int8_g32: Int8BlockActivation,
    bf16: Bf16Activation,

    pub fn kind(self: ActivationSpec) ActivationKind {
        return std.meta.activeTag(self);
    }
};

pub const B256fWeight = struct {
    qweight: qs.Tensor,
    scales: qs.Tensor,
};

pub const RowScaledWeight = struct {
    qweight: qs.Tensor,
    row_scales: qs.Tensor,
};

pub const Hint4lG16Weight = struct {
    packed_nibbles: qs.Tensor,
    mscales: qs.Tensor,
    scales: qs.Tensor,
};

pub const Hint4mG32Weight = struct {
    packed_nibbles: qs.Tensor,
    mscales: qs.Tensor,
    scales: qs.Tensor,
};

pub const PackedBlockWeight = struct {
    blocks: qs.Tensor,
};

/// Unforgeable zero-sized proof that an MXFP4 weight has passed PD5 host scale admission once
/// (`admitMxfp4G32` / `admitMxfp4Split`). Kept private to `dispatch.zig` so callers cannot
/// construct an unadmitted MXFP4 `WeightSpec`, while `encode`/`encodeMoe`/`encodeGemv` run O(1)
/// with zero per-dispatch host scans.
const Mxfp4AdmissionToken = struct {};

pub const Mxfp4G32Weight = struct {
    blocks: qs.Tensor,
    _admitted: Mxfp4AdmissionToken,
};

pub const Mxfp4SplitWeight = struct {
    nibbles: qs.Tensor,
    scales: qs.Tensor,
    _admitted: Mxfp4AdmissionToken,
};

pub const WeightSpec = union(WeightFormat) {
    b256f: B256fWeight,
    b256f_row: RowScaledWeight,
    w8a16_b256f: B256fWeight,
    hint4l_g16_h256: Hint4lG16Weight,
    hint4m_g32_h256: Hint4mG32Weight,
    hint8_h256: PackedBlockWeight,
    gguf_q8_0: PackedBlockWeight,
    mxfp4_g32: Mxfp4G32Weight,
    mxfp4_split_int8: Mxfp4SplitWeight,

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

pub const MoeRoutingSpec = struct {
    expert_offsets: qs.Tensor,
    token_indices: qs.Tensor,
};

pub const MoeWeightedScatterOutput = struct {
    scatter_indices: qs.Tensor,
    route_weights: qs.Tensor,
    y_out: qs.Tensor,
};

pub const MoeOutputSpec = union(MoeOutputKind) {
    grouped_bf16: qs.Tensor,
    weighted_scatter_f32: MoeWeightedScatterOutput,

    pub fn kind(self: MoeOutputSpec) MoeOutputKind {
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
    moe_output: ?MoeOutputKind,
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

pub const MoeDispatchPlan = struct {
    selection: GraphSelection,
    params: NaxInt8MoeParams,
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
    ThreadgroupSramExceeded,
};

pub const AdmissionError = error{
    /// NAX INT8 MXFP4 applies the block scale after the integer dot product and cannot
    /// represent per-element overflow or exact `2^127` scaling (`e8m0 == 254`, #922 PD5).
    UnsupportedMxfp4Scale254,
    /// MXFP4 PD5 weight admission requires host-readable block or scale bytes at load time.
    UnreadableMxfp4Weight,
};

pub const PlanError = SelectError || error{
    InvalidShape,
};

pub const DispatchError = qs.Error || SelectError || OccupancyError;

var mxfp4_admission_scan_count: std.atomic.Value(u64) = .init(0);

/// Total MXFP4 host scale scans performed by PD5 weight admission (for tests proving
/// `encode`/`encodeMoe`/`encodeGemv` perform zero rescans on an admitted weight).
pub fn mxfp4AdmissionScanCount() u64 {
    return mxfp4_admission_scan_count.load(.monotonic);
}

fn tensorHostBytes(t: qs.Tensor) ?[]const u8 {
    const n = t.nbytes();
    if (t.hostPtr()) |p| return p[0..n];
    if (t.inlineBytes()) |bytes| {
        if (bytes.len >= n) return bytes[0..n];
    }
    return null;
}

/// Single-owner PD5 weight admission check for 17-byte interleaved OCP MXFP4 blocks
/// (`16` nibble bytes + `1` UE8M0 scale byte) on the NAX INT8 route (#922).
/// Refuses any block with `e8m0 == 254` (`2^127`) with `error.UnsupportedMxfp4Scale254`.
pub fn admitMxfp4Blocks(blocks: []const u8) (AdmissionError || error{InvalidShape})!void {
    _ = mxfp4_admission_scan_count.fetchAdd(1, .monotonic);
    if ((blocks.len % 17) != 0) return error.InvalidShape;
    var off: usize = 16;
    while (off < blocks.len) : (off += 17) {
        if (blocks[off] == 254) return error.UnsupportedMxfp4Scale254;
    }
}

/// Single-owner PD5 weight admission check for zero-copy split OCP MXFP4 UE8M0 scales
/// on the NAX INT8 route (#922). Refuses any scale equal to `254` (`2^127`).
pub fn admitMxfp4Scales(scales: []const u8) AdmissionError!void {
    _ = mxfp4_admission_scan_count.fetchAdd(1, .monotonic);
    for (scales) |e8m0| {
        if (e8m0 == 254) return error.UnsupportedMxfp4Scale254;
    }
}

/// Single-owner PD5 weight admission for 17-byte interleaved OCP MXFP4 weights (#922).
/// Scans the host scale bytes once at weight load/admission time and returns an admitted
/// `Mxfp4G32Weight` accepted by `encode`, `encodeMoe`, and `encodeGemv` without rescanning.
pub fn admitMxfp4G32(blocks: qs.Tensor) (AdmissionError || error{InvalidShape})!Mxfp4G32Weight {
    const bytes = tensorHostBytes(blocks) orelse return error.UnreadableMxfp4Weight;
    try admitMxfp4Blocks(bytes);
    return .{ .blocks = blocks, ._admitted = .{} };
}

/// Single-owner PD5 weight admission for zero-copy split OCP MXFP4 weights (#922).
/// Scans the host scale bytes once at weight load/admission time and returns an admitted
/// `Mxfp4SplitWeight` accepted by `encode`, `encodeMoe`, and `encodeGemv` without rescanning.
pub fn admitMxfp4Split(nibbles: qs.Tensor, scales: qs.Tensor) AdmissionError!Mxfp4SplitWeight {
    const bytes = tensorHostBytes(scales) orelse return error.UnreadableMxfp4Weight;
    try admitMxfp4Scales(bytes);
    return .{ .nibbles = nibbles, .scales = scales, ._admitted = .{} };
}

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
        .moe_output = null,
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

fn makeMoeSelection(
    comptime graph_id: GraphId,
    comptime activation_kind: ActivationKind,
    comptime weight_format: WeightFormat,
    comptime moe_output: MoeOutputKind,
    comptime kernel_symbol: [:0]const u8,
    comptime g: fusion.tree.Graph,
    comptime k_quantum: u32,
) GraphSelection {
    const tile = tileFromGraph(g, null, k_quantum);
    return .{
        .graph_id = graph_id,
        .core_kind = .moe_grouped_gemm,
        .activation_kind = activation_kind,
        .weight_format = weight_format,
        .epilogue = .none,
        .moe_output = moe_output,
        .gemv_batch_tile = null,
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
        .moe_output = null,
        .gemv_batch_tile = batch_tile,
        .kernel_symbol = kernel_symbol,
        .tile = tile,
        .occupancy = .{
            .required_tg_threads = tile.nsg * SIMD_WIDTH,
            .required_simdgroups = tile.nsg,
            .max_static_tg_sram_bytes = MAX_STATIC_TG_SRAM_BYTES,
        },
        .uses_tgp_staging = false,
    };
}

/// Complete static table of all 25 supported composable NAX INT8 graphs
/// (10 dense MatmulCore + 8 MoE NaxInt8MoeCore + 7 Wave-31B NaxInt8GemvCore).
pub const SUPPORTED_COMPOSITIONS = [_]GraphSelection{
    // ── Dense NaxMatmulCore (10) ──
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
        .gemm_i8_br_bf16,
        .int8_b256f,
        .b256f_row,
        .none,
        fusion_gen.nax_gemm_i8_br_bf16_metal_fn,
        graphs.graph_nax_gemm_i8_br_bf16,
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
        .gemm_hint8_packed_bf16,
        .int8_b256f,
        .hint8_h256,
        .none,
        fusion_gen.nax_int8_gemm_hint8_packed_bf16_metal_fn,
        graphs.graph_nax_int8_gemm_hint8_packed_bf16,
        256,
        true,
    ),
    makeDenseSelection(
        .gemm_q8_0_bf16,
        .int8_g32,
        .gguf_q8_0,
        .none,
        fusion_gen.nax_int8_gemm_q8_0_bf16_metal_fn,
        graphs.graph_nax_int8_gemm_q8_0_bf16,
        32,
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
    makeDenseSelection(
        .gemm_hint4m_g32_bf16,
        .int8_b256f,
        .hint4m_g32_h256,
        .none,
        fusion_gen.nax_int8_gemm_hint4m_g32_bf16_metal_fn,
        graphs.graph_nax_int8_gemm_hint4m_g32_bf16,
        256,
        true,
    ),
    makeDenseSelection(
        .gemm_mxfp4_bf16,
        .int8_g32,
        .mxfp4_g32,
        .none,
        fusion_gen.nax_int8_gemm_mxfp4_bf16_metal_fn,
        graphs.graph_nax_int8_gemm_mxfp4_bf16,
        32,
        true,
    ),
    makeDenseSelection(
        .gemm_mxfp4_split_bf16,
        .int8_g32,
        .mxfp4_split_int8,
        .none,
        fusion_gen.nax_int8_gemm_mxfp4_split_bf16_metal_fn,
        graphs.graph_nax_int8_gemm_mxfp4_split_bf16,
        32,
        true,
    ),
    // ── MoE NaxInt8MoeCore (10) ──
    makeMoeSelection(
        .moe_i8_b256f_bf16,
        .int8_b256f,
        .b256f,
        .grouped_bf16,
        fusion_gen.nax_int8_moe_i8_b256f_bf16_metal_fn,
        graphs.graph_nax_int8_moe_i8_b256f_bf16,
        256,
    ),
    makeMoeSelection(
        .moe_i8_b256f_scatter_f32,
        .int8_b256f,
        .b256f,
        .weighted_scatter_f32,
        fusion_gen.nax_int8_moe_i8_b256f_scatter_f32_metal_fn,
        graphs.graph_nax_int8_moe_i8_b256f_scatter_f32,
        256,
    ),
    makeMoeSelection(
        .moe_hint4l_g16_bf16,
        .int8_b256f,
        .hint4l_g16_h256,
        .grouped_bf16,
        fusion_gen.nax_int8_moe_hint4l_g16_bf16_metal_fn,
        graphs.graph_nax_int8_moe_hint4l_g16_bf16,
        256,
    ),
    makeMoeSelection(
        .moe_hint4l_g16_scatter_f32,
        .int8_b256f,
        .hint4l_g16_h256,
        .weighted_scatter_f32,
        fusion_gen.nax_int8_moe_hint4l_g16_scatter_f32_metal_fn,
        graphs.graph_nax_int8_moe_hint4l_g16_scatter_f32,
        256,
    ),
    makeMoeSelection(
        .moe_hint4m_g32_bf16,
        .int8_b256f,
        .hint4m_g32_h256,
        .grouped_bf16,
        fusion_gen.nax_int8_moe_hint4m_g32_bf16_metal_fn,
        graphs.graph_nax_int8_moe_hint4m_g32_bf16,
        256,
    ),
    makeMoeSelection(
        .moe_hint8_packed_bf16,
        .int8_b256f,
        .hint8_h256,
        .grouped_bf16,
        fusion_gen.nax_int8_moe_hint8_packed_bf16_metal_fn,
        graphs.graph_nax_int8_moe_hint8_packed_bf16,
        256,
    ),
    makeMoeSelection(
        .moe_mxfp4_bf16,
        .int8_g32,
        .mxfp4_g32,
        .grouped_bf16,
        fusion_gen.nax_int8_moe_mxfp4_bf16_metal_fn,
        graphs.graph_nax_int8_moe_mxfp4_bf16,
        32,
    ),
    makeMoeSelection(
        .moe_mxfp4_scatter_f32,
        .int8_g32,
        .mxfp4_g32,
        .weighted_scatter_f32,
        fusion_gen.nax_int8_moe_mxfp4_scatter_f32_metal_fn,
        graphs.graph_nax_int8_moe_mxfp4_scatter_f32,
        32,
    ),
    makeMoeSelection(
        .moe_mxfp4_split_bf16,
        .int8_g32,
        .mxfp4_split_int8,
        .grouped_bf16,
        fusion_gen.nax_int8_moe_mxfp4_split_bf16_metal_fn,
        graphs.graph_nax_int8_moe_mxfp4_split_bf16,
        32,
    ),
    makeMoeSelection(
        .moe_mxfp4_split_scatter_f32,
        .int8_g32,
        .mxfp4_split_int8,
        .weighted_scatter_f32,
        fusion_gen.nax_int8_moe_mxfp4_split_scatter_f32_metal_fn,
        graphs.graph_nax_int8_moe_mxfp4_split_scatter_f32,
        32,
    ),
    // ── Wave-31B Decode GEMV NaxInt8GemvCore (8) ──
    makeGemvSelection(
        .gemv_i8_b256f_m1_bf16,
        .b256f,
        .m1,
        .none,
        fusion_gen.nax_int8_gemv_i8_b256f_m1_bf16_metal_fn,
        graphs.graph_nax_int8_gemv_i8_b256f_m1_bf16,
        256,
    ),
    makeGemvSelection(
        .gemv_i8_b256f_m4_bf16,
        .b256f,
        .m4,
        .none,
        fusion_gen.nax_int8_gemv_i8_b256f_m4_bf16_metal_fn,
        graphs.graph_nax_int8_gemv_i8_b256f_m4_bf16,
        256,
    ),
    makeGemvSelection(
        .gemv_hint8_packed_m1_bf16,
        .hint8_h256,
        .m1,
        .none,
        fusion_gen.nax_int8_gemv_hint8_packed_m1_bf16_metal_fn,
        graphs.graph_nax_int8_gemv_hint8_packed_m1_bf16,
        256,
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
    makeGemvSelection(
        .gemv_hint4m_g32_m1_bf16,
        .hint4m_g32_h256,
        .m1,
        .none,
        fusion_gen.nax_int8_gemv_hint4m_g32_m1_bf16_metal_fn,
        graphs.graph_nax_int8_gemv_hint4m_g32_m1_bf16,
        256,
    ),
    makeGemvSelection(
        .gemv_mxfp4_m1_bf16,
        .mxfp4_g32,
        .m1,
        .none,
        fusion_gen.nax_int8_gemv_mxfp4_m1_bf16_metal_fn,
        graphs.graph_nax_int8_gemv_mxfp4_m1_bf16,
        32,
    ),
    makeGemvSelection(
        .gemv_mxfp4_split_m1_bf16,
        .mxfp4_split_int8,
        .m1,
        .none,
        fusion_gen.nax_int8_gemv_mxfp4_split_m1_bf16_metal_fn,
        graphs.graph_nax_int8_gemv_mxfp4_split_m1_bf16,
        32,
    ),
};

fn graphForId(comptime graph_id: GraphId) fusion.tree.Graph {
    return switch (graph_id) {
        .gemm_i8_b256f_bf16 => graphs.graph_nax_gemm_i8_b256f_bf16,
        .gemm_i8_br_bf16 => graphs.graph_nax_gemm_i8_br_bf16,
        .w8a16_b256f_bf16 => graphs.graph_nax_w8a16_b256f_bf16,
        .gemm_hint4l_g16_bf16 => graphs.graph_nax_int8_gemm_hint4l_g16_bf16,
        .gemm_hint8_packed_bf16 => graphs.graph_nax_int8_gemm_hint8_packed_bf16,
        .gemm_q8_0_bf16 => graphs.graph_nax_int8_gemm_q8_0_bf16,
        .gemm_hint4l_g16_residual_bf16 => graphs.graph_nax_int8_gemm_hint4l_g16_residual_bf16,
        .gemm_b256f_bias_bf16 => graphs.graph_nax_int8_gemm_b256f_bias_bf16,
        .gemm_hint4m_g32_bf16 => graphs.graph_nax_int8_gemm_hint4m_g32_bf16,
        .gemm_mxfp4_bf16 => graphs.graph_nax_int8_gemm_mxfp4_bf16,
        .gemm_mxfp4_split_bf16 => graphs.graph_nax_int8_gemm_mxfp4_split_bf16,
        .moe_i8_b256f_bf16 => graphs.graph_nax_int8_moe_i8_b256f_bf16,
        .moe_i8_b256f_scatter_f32 => graphs.graph_nax_int8_moe_i8_b256f_scatter_f32,
        .moe_hint4l_g16_bf16 => graphs.graph_nax_int8_moe_hint4l_g16_bf16,
        .moe_hint4l_g16_scatter_f32 => graphs.graph_nax_int8_moe_hint4l_g16_scatter_f32,
        .moe_hint4m_g32_bf16 => graphs.graph_nax_int8_moe_hint4m_g32_bf16,
        .moe_hint8_packed_bf16 => graphs.graph_nax_int8_moe_hint8_packed_bf16,
        .moe_mxfp4_bf16 => graphs.graph_nax_int8_moe_mxfp4_bf16,
        .moe_mxfp4_scatter_f32 => graphs.graph_nax_int8_moe_mxfp4_scatter_f32,
        .moe_mxfp4_split_bf16 => graphs.graph_nax_int8_moe_mxfp4_split_bf16,
        .moe_mxfp4_split_scatter_f32 => graphs.graph_nax_int8_moe_mxfp4_split_scatter_f32,
        .gemv_i8_b256f_m1_bf16 => graphs.graph_nax_int8_gemv_i8_b256f_m1_bf16,
        .gemv_i8_b256f_m4_bf16 => graphs.graph_nax_int8_gemv_i8_b256f_m4_bf16,
        .gemv_hint8_packed_m1_bf16 => graphs.graph_nax_int8_gemv_hint8_packed_m1_bf16,
        .gemv_hint4l_g16_m1_bf16 => graphs.graph_nax_int8_gemv_hint4l_g16_m1_bf16,
        .gemv_hint4l_g16_m1_residual_bf16 => graphs.graph_nax_int8_gemv_hint4l_g16_m1_residual_bf16,
        .gemv_hint4m_g32_m1_bf16 => graphs.graph_nax_int8_gemv_hint4m_g32_m1_bf16,
        .gemv_mxfp4_m1_bf16 => graphs.graph_nax_int8_gemv_mxfp4_m1_bf16,
        .gemv_mxfp4_split_m1_bf16 => graphs.graph_nax_int8_gemv_mxfp4_split_m1_bf16,
    };
}

comptime {
    @setEvalBranchQuota(200_000);
    if (SUPPORTED_COMPOSITIONS.len != 29) {
        @compileError("SUPPORTED_COMPOSITIONS must cover all 29 composable nax_int8 graphs");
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
    // composable `nax_int8_*` entry (all 26) must be covered in `SUPPORTED_COMPOSITIONS`.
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
    if (nax_int8_smoke_count != 26) {
        @compileError("expected 26 composable nax_int8_* graphs in DEVICE_SMOKE_GRAPHS");
    }
    // Verify HostParamsType ABI layouts for all 25 graphs.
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
            .moe_grouped_gemm => {
                if (@sizeOf(P) != 20 or
                    @offsetOf(P, "num_experts") != 0 or
                    @offsetOf(P, "num_tokens") != 4 or
                    @offsetOf(P, "total_assignments") != 8 or
                    @offsetOf(P, "n_dim") != 12 or
                    @offsetOf(P, "k_dim") != 16)
                {
                    @compileError("nax_int8 MoE HostParamsType ABI layout drifted from (num_experts, num_tokens, total_assignments, n_dim, k_dim)");
                }
            },
        }
    }
}

/// Exhaustively select the generated dense `NaxMatmulCore` kernel and occupancy contract for
/// `(weight_format, epilogue)`. Fails closed with `error.UnsupportedComposition`
/// for any unsupported pair (zero silent fallback).
pub fn selectGraph(weight_format: WeightFormat, epilogue: EpilogueKind) SelectError!GraphSelection {
    return switch (weight_format) {
        .b256f => switch (epilogue) {
            .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_i8_b256f_bf16)],
            .bias_add => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_b256f_bias_bf16)],
            .residual_add => error.UnsupportedComposition,
        },
        .b256f_row => switch (epilogue) {
            .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_i8_br_bf16)],
            .residual_add, .bias_add => error.UnsupportedComposition,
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
        .hint4m_g32_h256 => switch (epilogue) {
            .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_hint4m_g32_bf16)],
            .residual_add, .bias_add => error.UnsupportedComposition,
        },
        .hint8_h256 => switch (epilogue) {
            .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_hint8_packed_bf16)],
            .residual_add, .bias_add => error.UnsupportedComposition,
        },
        .gguf_q8_0 => switch (epilogue) {
            .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_q8_0_bf16)],
            .residual_add, .bias_add => error.UnsupportedComposition,
        },
        .mxfp4_g32 => switch (epilogue) {
            .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_mxfp4_bf16)],
            .residual_add, .bias_add => error.UnsupportedComposition,
        },
        .mxfp4_split_int8 => switch (epilogue) {
            .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemm_mxfp4_split_bf16)],
            .residual_add, .bias_add => error.UnsupportedComposition,
        },
    };
}

/// Exhaustively select the generated `NaxInt8MoeCore` kernel and occupancy contract for
/// `(weight_format, output_kind)`. Fails closed with `error.UnsupportedComposition`.
pub fn selectMoeGraph(weight_format: WeightFormat, output_kind: MoeOutputKind) SelectError!GraphSelection {
    return switch (weight_format) {
        .b256f => switch (output_kind) {
            .grouped_bf16 => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.moe_i8_b256f_bf16)],
            .weighted_scatter_f32 => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.moe_i8_b256f_scatter_f32)],
        },
        .hint4l_g16_h256 => switch (output_kind) {
            .grouped_bf16 => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.moe_hint4l_g16_bf16)],
            .weighted_scatter_f32 => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.moe_hint4l_g16_scatter_f32)],
        },
        .hint4m_g32_h256 => switch (output_kind) {
            .grouped_bf16 => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.moe_hint4m_g32_bf16)],
            .weighted_scatter_f32 => error.UnsupportedComposition,
        },
        .hint8_h256 => switch (output_kind) {
            .grouped_bf16 => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.moe_hint8_packed_bf16)],
            .weighted_scatter_f32 => error.UnsupportedComposition,
        },
        .mxfp4_g32 => switch (output_kind) {
            .grouped_bf16 => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.moe_mxfp4_bf16)],
            .weighted_scatter_f32 => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.moe_mxfp4_scatter_f32)],
        },
        .mxfp4_split_int8 => switch (output_kind) {
            .grouped_bf16 => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.moe_mxfp4_split_bf16)],
            .weighted_scatter_f32 => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.moe_mxfp4_split_scatter_f32)],
        },
        .b256f_row, .w8a16_b256f, .gguf_q8_0 => error.UnsupportedComposition,
    };
}

/// Exhaustively select the generated Wave-31B `NaxInt8GemvCore` kernel and occupancy
/// contract for `(weight_format, batch_tile, epilogue)`. Fails closed with
/// `error.UnsupportedComposition`.
pub fn selectGemvGraph(
    weight_format: WeightFormat,
    batch_tile: GemvBatchTile,
    epilogue: EpilogueKind,
) SelectError!GraphSelection {
    return switch (weight_format) {
        .b256f => switch (epilogue) {
            .none => switch (batch_tile) {
                .m1 => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemv_i8_b256f_m1_bf16)],
                .m4 => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemv_i8_b256f_m4_bf16)],
            },
            .residual_add, .bias_add => error.UnsupportedComposition,
        },
        .hint8_h256 => switch (batch_tile) {
            .m1 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemv_hint8_packed_m1_bf16)],
                .residual_add, .bias_add => error.UnsupportedComposition,
            },
            .m4 => error.UnsupportedComposition,
        },
        .hint4l_g16_h256 => switch (batch_tile) {
            .m1 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemv_hint4l_g16_m1_bf16)],
                .residual_add => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemv_hint4l_g16_m1_residual_bf16)],
                .bias_add => error.UnsupportedComposition,
            },
            .m4 => error.UnsupportedComposition,
        },
        .hint4m_g32_h256 => switch (batch_tile) {
            .m1 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemv_hint4m_g32_m1_bf16)],
                .residual_add, .bias_add => error.UnsupportedComposition,
            },
            .m4 => error.UnsupportedComposition,
        },
        .mxfp4_g32 => switch (batch_tile) {
            .m1 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemv_mxfp4_m1_bf16)],
                .residual_add, .bias_add => error.UnsupportedComposition,
            },
            .m4 => error.UnsupportedComposition,
        },
        .mxfp4_split_int8 => switch (batch_tile) {
            .m1 => switch (epilogue) {
                .none => SUPPORTED_COMPOSITIONS[@intFromEnum(GraphId.gemv_mxfp4_split_m1_bf16)],
                .residual_add, .bias_add => error.UnsupportedComposition,
            },
            .m4 => error.UnsupportedComposition,
        },
        .b256f_row, .w8a16_b256f, .gguf_q8_0 => error.UnsupportedComposition,
    };
}

/// Explicit Metal PSO occupancy-floor gate.
/// Refuses pipelines that cannot sustain the required threadgroup size, violate SIMD
/// width alignment/count, fail to report static threadgroup memory (`null`), or exceed
/// the static threadgroup SRAM ceiling.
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

/// Plan a typed dense `NaxMatmulCore` dispatch: selects the exact graph, refuses zero or misaligned
/// dimensions, computes exact Metal grid (1D flattened when `swz > 0`, 2D `(ceil(N/BN), ceil(M/BM), 1)`
/// when `swz == 0`) and 1D threadgroup `(NSG * 32, 1, 1)`, and packs the ABI params struct.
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

/// Plan a typed `NaxInt8MoeCore` grouped-GEMM or weighted scatter-add dispatch.
/// Derives `max_m_tiles = ceil(total_assignments / BM)` directly from the validated
/// assignment count (zero untrusted caller tile-count hints; excess tiles early-return
/// inside `NaxInt8MoeCore::run`, so no expert row can ever be silently dropped).
/// Grid: `(ceil(N / BN), ceil(total_assignments / BM), num_experts)`, TG: `(NSG * 32, 1, 1)`.
pub fn planMoeDispatch(
    weight_format: WeightFormat,
    output_kind: MoeOutputKind,
    num_experts: u32,
    num_tokens: u32,
    total_assignments: u32,
    n: u32,
    k: u32,
) PlanError!MoeDispatchPlan {
    const sel = try selectMoeGraph(weight_format, output_kind);
    if (num_experts == 0 or num_tokens == 0 or total_assignments == 0 or n == 0 or k == 0) {
        return error.InvalidShape;
    }
    if ((k % sel.tile.k_quantum) != 0) {
        return error.InvalidShape;
    }
    const tn = ceilDivPos(n, sel.tile.bn);
    const max_m_tiles = ceilDivPos(total_assignments, sel.tile.bm);
    return .{
        .selection = sel,
        .params = .{
            .num_experts = num_experts,
            .num_tokens = num_tokens,
            .total_assignments = total_assignments,
            .n_dim = n,
            .k_dim = k,
        },
        .grid = .{ tn, max_m_tiles, num_experts },
        .tg = .{ sel.tile.nsg * SIMD_WIDTH, 1, 1 },
    };
}

/// Plan a typed Wave-31B `NaxInt8GemvCore` decode dispatch.
/// Grid: `(ceil(N / BN), ceil(M / gemv_bm), 1)` tiling arbitrary `M >= 1` over `gid.y`,
/// TG: `(NSG * 32, 1, 1)`.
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

/// Look up the generated Metal `KernelBundle` for any selected `GraphId`.
pub fn kernelBundle(graph_id: GraphId) qs.KernelBundle {
    return switch (graph_id) {
        .gemm_i8_b256f_bf16 => .{
            .fn_name_z = fusion_gen.nax_gemm_i8_b256f_bf16_metal_fn,
            .msl_source = fusion_gen.nax_gemm_i8_b256f_bf16_metal_msl,
            .math_mode = fusion_gen.nax_gemm_i8_b256f_bf16_metal_math_mode,
        },
        .gemm_i8_br_bf16 => .{
            .fn_name_z = fusion_gen.nax_gemm_i8_br_bf16_metal_fn,
            .msl_source = fusion_gen.nax_gemm_i8_br_bf16_metal_msl,
            .math_mode = fusion_gen.nax_gemm_i8_br_bf16_metal_math_mode,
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
        .gemm_hint8_packed_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_gemm_hint8_packed_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemm_hint8_packed_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemm_hint8_packed_bf16_metal_math_mode,
        },
        .gemm_q8_0_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_gemm_q8_0_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemm_q8_0_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemm_q8_0_bf16_metal_math_mode,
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
        .gemm_hint4m_g32_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_gemm_hint4m_g32_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemm_hint4m_g32_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemm_hint4m_g32_bf16_metal_math_mode,
        },
        .gemm_mxfp4_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_gemm_mxfp4_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemm_mxfp4_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemm_mxfp4_bf16_metal_math_mode,
        },
        .gemm_mxfp4_split_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_gemm_mxfp4_split_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemm_mxfp4_split_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemm_mxfp4_split_bf16_metal_math_mode,
        },
        .moe_i8_b256f_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_moe_i8_b256f_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_moe_i8_b256f_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_moe_i8_b256f_bf16_metal_math_mode,
        },
        .moe_i8_b256f_scatter_f32 => .{
            .fn_name_z = fusion_gen.nax_int8_moe_i8_b256f_scatter_f32_metal_fn,
            .msl_source = fusion_gen.nax_int8_moe_i8_b256f_scatter_f32_metal_msl,
            .math_mode = fusion_gen.nax_int8_moe_i8_b256f_scatter_f32_metal_math_mode,
        },
        .moe_hint4l_g16_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_moe_hint4l_g16_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_moe_hint4l_g16_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_moe_hint4l_g16_bf16_metal_math_mode,
        },
        .moe_hint4l_g16_scatter_f32 => .{
            .fn_name_z = fusion_gen.nax_int8_moe_hint4l_g16_scatter_f32_metal_fn,
            .msl_source = fusion_gen.nax_int8_moe_hint4l_g16_scatter_f32_metal_msl,
            .math_mode = fusion_gen.nax_int8_moe_hint4l_g16_scatter_f32_metal_math_mode,
        },
        .moe_hint4m_g32_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_moe_hint4m_g32_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_moe_hint4m_g32_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_moe_hint4m_g32_bf16_metal_math_mode,
        },
        .moe_hint8_packed_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_moe_hint8_packed_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_moe_hint8_packed_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_moe_hint8_packed_bf16_metal_math_mode,
        },
        .moe_mxfp4_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_moe_mxfp4_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_moe_mxfp4_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_moe_mxfp4_bf16_metal_math_mode,
        },
        .moe_mxfp4_scatter_f32 => .{
            .fn_name_z = fusion_gen.nax_int8_moe_mxfp4_scatter_f32_metal_fn,
            .msl_source = fusion_gen.nax_int8_moe_mxfp4_scatter_f32_metal_msl,
            .math_mode = fusion_gen.nax_int8_moe_mxfp4_scatter_f32_metal_math_mode,
        },
        .moe_mxfp4_split_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_moe_mxfp4_split_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_moe_mxfp4_split_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_moe_mxfp4_split_bf16_metal_math_mode,
        },
        .moe_mxfp4_split_scatter_f32 => .{
            .fn_name_z = fusion_gen.nax_int8_moe_mxfp4_split_scatter_f32_metal_fn,
            .msl_source = fusion_gen.nax_int8_moe_mxfp4_split_scatter_f32_metal_msl,
            .math_mode = fusion_gen.nax_int8_moe_mxfp4_split_scatter_f32_metal_math_mode,
        },
        .gemv_i8_b256f_m1_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m1_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m1_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m1_bf16_metal_math_mode,
        },
        .gemv_i8_b256f_m4_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_i8_b256f_m4_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_i8_b256f_m4_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_i8_b256f_m4_bf16_metal_math_mode,
        },
        .gemv_hint8_packed_m1_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_hint8_packed_m1_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_hint8_packed_m1_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_hint8_packed_m1_bf16_metal_math_mode,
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
        .gemv_hint4m_g32_m1_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_hint4m_g32_m1_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_hint4m_g32_m1_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_hint4m_g32_m1_bf16_metal_math_mode,
        },
        .gemv_mxfp4_m1_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_mxfp4_m1_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_mxfp4_m1_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_mxfp4_m1_bf16_metal_math_mode,
        },
        .gemv_mxfp4_split_m1_bf16 => .{
            .fn_name_z = fusion_gen.nax_int8_gemv_mxfp4_split_m1_bf16_metal_fn,
            .msl_source = fusion_gen.nax_int8_gemv_mxfp4_split_m1_bf16_metal_msl,
            .math_mode = fusion_gen.nax_int8_gemv_mxfp4_split_m1_bf16_metal_math_mode,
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

// ── Shared op_contract Validation Helpers ────────────────────────────────────

pub const NaxInt8Arg = enum(u8) {
    x_main = 0,
    x_scales = 1,
    w0 = 2,
    w1 = 3,
    w2 = 4,
    epilogue_buf = 5,
    y_out = 6,
};

pub const NaxInt8MoeArg = enum(u8) {
    expert_offsets = 0,
    token_indices = 1,
    x_main = 2,
    x_scales = 3,
    w0 = 4,
    w1 = 5,
    w2 = 6,
    scatter_indices = 7,
    route_weights = 8,
    y_out = 9,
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

pub const NaxInt8MoeContractScalars = struct {
    activation_kind: ActivationKind,
    weight_format: WeightFormat,
    output_kind: MoeOutputKind,
};

pub const NaxInt8Dims = struct {
    m: u32,
    n: u32,
    k: u32,
};

pub const NaxInt8MoeDims = struct {
    num_experts: u32,
    num_tokens: u32,
    total_assignments: u32,
    n: u32,
    k: u32,
};

fn expectedDenseActivationKind(weight_format: WeightFormat) ActivationKind {
    return switch (weight_format) {
        .b256f, .b256f_row, .hint4l_g16_h256, .hint4m_g32_h256, .hint8_h256 => .int8_b256f,
        .gguf_q8_0, .mxfp4_g32, .mxfp4_split_int8 => .int8_g32,
        .w8a16_b256f => .bf16,
    };
}

fn expectedMoeActivationKind(weight_format: WeightFormat) op_contract.Error!ActivationKind {
    return switch (weight_format) {
        .b256f, .hint4l_g16_h256, .hint4m_g32_h256, .hint8_h256 => .int8_b256f,
        .mxfp4_g32, .mxfp4_split_int8 => .int8_g32,
        .b256f_row, .w8a16_b256f, .gguf_q8_0 => error.InvalidDType,
    };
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
    e: u64,
    n: u64,
    k64: u64,
) op_contract.Error!u64 {
    const row_elems: u64 = switch (wf.dtype) {
        .uint8 => k64 / 2,
        .uint32 => k64 / 8,
        else => return error.InvalidDType,
    };
    const en = try op_contract.checkedMulU64(e, n);
    const total = try op_contract.checkedMulU64(en, row_elems);
    if (wf.ndim == 3) {
        const s0 = try op_contract.checkedPosDimU32(wf.shape[0]);
        const s1 = try op_contract.checkedPosDimU32(wf.shape[1]);
        const s2 = try op_contract.checkedPosDimU32(wf.shape[2]);
        if (@as(u64, s0) != e or @as(u64, s1) != n or @as(u64, s2) != row_elems) return error.InvalidShape;
        return total;
    }
    return validateMxfp4SplitNibbles(wf, en, k64);
}

fn validatePackedByteMatrix(
    wf: op_contract.ArgFacts,
    rows: u64,
    row_bytes: u64,
    allow_signed_bytes: bool,
) op_contract.Error!u64 {
    const dtype_ok = (wf.dtype == .uint8) or (allow_signed_bytes and wf.dtype == .int8);
    if (!dtype_ok) return error.InvalidDType;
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

fn validateStacked2dOr3d(
    tf: op_contract.ArgFacts,
    e: u64,
    d1: u64,
    d2: u64,
) op_contract.Error!u64 {
    const e_d1 = try op_contract.checkedMulU64(e, d1);
    const total = try op_contract.checkedMulU64(e_d1, d2);
    if (tf.ndim == 3) {
        const s0 = try op_contract.checkedPosDimU32(tf.shape[0]);
        const s1 = try op_contract.checkedPosDimU32(tf.shape[1]);
        const s2 = try op_contract.checkedPosDimU32(tf.shape[2]);
        if (@as(u64, s0) != e or @as(u64, s1) != d1 or @as(u64, s2) != d2) return error.InvalidShape;
        return total;
    }
    if (tf.ndim == 2) {
        const s0 = try op_contract.checkedPosDimU32(tf.shape[0]);
        const s1 = try op_contract.checkedPosDimU32(tf.shape[1]);
        if (@as(u64, s0) != e_d1 or @as(u64, s1) != d2) return error.InvalidShape;
        return total;
    }
    return error.InvalidShape;
}

fn validateMoePackedBytes(
    wf: op_contract.ArgFacts,
    e: u64,
    n: u64,
    row_bytes: u64,
    allow_signed_bytes: bool,
) op_contract.Error!u64 {
    const dtype_ok = (wf.dtype == .uint8) or (allow_signed_bytes and wf.dtype == .int8);
    if (!dtype_ok) return error.InvalidDType;
    const en = try op_contract.checkedMulU64(e, n);
    const total = try op_contract.checkedMulU64(en, row_bytes);
    if (wf.ndim == 3) {
        const s0 = try op_contract.checkedPosDimU32(wf.shape[0]);
        const s1 = try op_contract.checkedPosDimU32(wf.shape[1]);
        const s2 = try op_contract.checkedPosDimU32(wf.shape[2]);
        if (@as(u64, s0) != e or @as(u64, s1) != n or @as(u64, s2) != row_bytes) return error.InvalidShape;
        return total;
    }
    return validatePackedByteMatrix(wf, en, row_bytes, allow_signed_bytes);
}

fn naxInt8Dims(
    facts: *const op_contract.Facts(NaxInt8Arg),
    scalars: NaxInt8ContractScalars,
) op_contract.Error!op_contract.Need(NaxInt8Arg, NaxInt8Dims) {
    const want_act: ActivationKind = switch (scalars.core_kind) {
        .dense_gemm => expectedDenseActivationKind(scalars.weight_format),
        .decode_gemv => .bf16,
        .moe_grouped_gemm => return error.InvalidShape,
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
        .int8_g32 => {
            if (xf.dtype != .int8) return error.InvalidDType;
            if ((k % 32) != 0) return error.InvalidShape;
            const nb: u32 = k / 32;
            const xsf = facts.get(.x_scales) orelse return error.InvalidShape;
            if (xsf.dtype != .float32) return error.InvalidDType;
            if (xsf.ndim != 2) return error.InvalidShape;
            if (try op_contract.checkedPosDimU32(xsf.shape[0]) != m or
                try op_contract.checkedPosDimU32(xsf.shape[1]) != nb)
            {
                return error.InvalidShape;
            }
            xs_elems = try op_contract.checkedMulU64(m64, nb);
        },
        .bf16 => {
            if (xf.dtype != .bfloat16) return error.InvalidDType;
            if (facts.get(.x_scales) != null) return error.InvalidShape;
            const want_kq: u32 = if (scalars.weight_format == .mxfp4_g32 or scalars.weight_format == .mxfp4_split_int8) 32 else 256;
            if ((k % want_kq) != 0) return error.InvalidShape;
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
        .b256f_row => {
            if ((k % 256) != 0) return error.InvalidShape;
            if (facts.get(.w2) != null) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            if (w0f.dtype != .int8 or w1f.dtype != .float32) return error.InvalidDType;
            if (w0f.ndim != 2 or w1f.ndim != 1) return error.InvalidShape;
            if (try op_contract.checkedPosDimU32(w0f.shape[0]) != n or
                try op_contract.checkedPosDimU32(w0f.shape[1]) != k)
            {
                return error.InvalidShape;
            }
            if (try op_contract.checkedPosDimU32(w1f.shape[0]) != n) return error.InvalidShape;
            w0_elems = try op_contract.checkedMulU64(n64, k64);
            w1_elems = n64;
        },
        .hint4l_g16_h256 => {
            if ((k % 256) != 0) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            const w2f = facts.get(.w2) orelse return error.InvalidShape;
            if (w1f.dtype != .uint64 or w2f.dtype != .float32) return error.InvalidDType;
            if (w1f.ndim != 2 or w2f.ndim != 2) return error.InvalidShape;
            const nb: u32 = k / 256;
            w0_elems = try validatePackedByteMatrix(w0f, n64, k64 / 2, false);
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
        .hint4m_g32_h256 => {
            if ((k % 256) != 0) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            const w2f = facts.get(.w2) orelse return error.InvalidShape;
            if (w1f.dtype != .uint32 or w2f.dtype != .float32) return error.InvalidDType;
            if (w1f.ndim != 2 or w2f.ndim != 2) return error.InvalidShape;
            const nb: u32 = k / 256;
            w0_elems = try validatePackedByteMatrix(w0f, n64, k64 / 2, false);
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
        .hint8_h256 => {
            if ((k % 256) != 0) return error.InvalidShape;
            if (facts.get(.w1) != null or facts.get(.w2) != null) return error.InvalidShape;
            const row_bytes = try op_contract.checkedMulU64(k64 / 256, 260);
            w0_elems = try validatePackedByteMatrix(w0f, n64, row_bytes, true);
        },
        .gguf_q8_0 => {
            if ((k % 32) != 0) return error.InvalidShape;
            if (facts.get(.w1) != null or facts.get(.w2) != null) return error.InvalidShape;
            const row_bytes = try op_contract.checkedMulU64(k64 / 32, 34);
            w0_elems = try validatePackedByteMatrix(w0f, n64, row_bytes, true);
        },
        .mxfp4_g32 => {
            if ((k % 32) != 0) return error.InvalidShape;
            if (facts.get(.w1) != null or facts.get(.w2) != null) return error.InvalidShape;
            const row_bytes = try op_contract.checkedMulU64(k64 / 32, 17);
            w0_elems = try validatePackedByteMatrix(w0f, n64, row_bytes, false);
        },
        .mxfp4_split_int8 => {
            if ((k % 32) != 0) return error.InvalidShape;
            if (facts.get(.w2) != null) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            w0_elems = try validateMxfp4SplitNibbles(w0f, n64, k64);
            w1_elems = try validatePackedByteMatrix(w1f, n64, k64 / 32, false);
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

fn naxInt8MoeDims(
    facts: *const op_contract.Facts(NaxInt8MoeArg),
    scalars: NaxInt8MoeContractScalars,
) op_contract.Error!op_contract.Need(NaxInt8MoeArg, NaxInt8MoeDims) {
    const want_act = try expectedMoeActivationKind(scalars.weight_format);
    if (scalars.activation_kind != want_act) {
        return error.InvalidDType;
    }

    const eof = facts.get(.expert_offsets) orelse return error.InvalidShape;
    const tif = facts.get(.token_indices) orelse return error.InvalidShape;
    const xf = facts.get(.x_main) orelse return error.InvalidShape;
    const xsf = facts.get(.x_scales) orelse return error.InvalidShape;
    const w0f = facts.get(.w0) orelse return error.InvalidShape;
    const yf = facts.get(.y_out) orelse return error.InvalidShape;

    if (eof.ndim != 1 or tif.ndim != 1 or xf.ndim != 2 or xsf.ndim != 2 or yf.ndim != 2) {
        return error.InvalidShape;
    }
    const eo_len = try op_contract.checkedPosDimU32(eof.shape[0]);
    if (eo_len < 2) return error.InvalidShape;
    const num_experts: u32 = eo_len - 1;
    const total_assignments = try op_contract.checkedPosDimU32(tif.shape[0]);
    const num_tokens = try op_contract.checkedPosDimU32(xf.shape[0]);
    const k = try op_contract.checkedPosDimU32(xf.shape[1]);
    const y_rows = try op_contract.checkedPosDimU32(yf.shape[0]);
    const n = try op_contract.checkedPosDimU32(yf.shape[1]);

    const e64: u64 = num_experts;
    const t64: u64 = num_tokens;
    const a64: u64 = total_assignments;
    const n64: u64 = n;
    const k64: u64 = k;

    const x_elems = try op_contract.checkedMulU64(t64, k64);
    var xs_elems: u64 = 0;
    switch (scalars.activation_kind) {
        .int8_b256f => {
            if ((k % 256) != 0) return error.InvalidShape;
            const nb: u32 = k / 256;
            if (try op_contract.checkedPosDimU32(xsf.shape[0]) != nb or
                try op_contract.checkedPosDimU32(xsf.shape[1]) != num_tokens)
            {
                return error.InvalidShape;
            }
            xs_elems = try op_contract.checkedMulU64(nb, t64);
        },
        .int8_g32 => {
            if ((k % 32) != 0) return error.InvalidShape;
            const nb: u32 = k / 32;
            if (try op_contract.checkedPosDimU32(xsf.shape[0]) != num_tokens or
                try op_contract.checkedPosDimU32(xsf.shape[1]) != nb)
            {
                return error.InvalidShape;
            }
            xs_elems = try op_contract.checkedMulU64(t64, nb);
        },
        .bf16 => return error.InvalidDType,
    }

    var w0_elems: u64 = 0;
    var w1_elems: u64 = 0;
    var w2_elems: u64 = 0;
    switch (scalars.weight_format) {
        .b256f => {
            if ((k % 256) != 0) return error.InvalidShape;
            if (facts.get(.w2) != null) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            if (w0f.dtype != .int8 or w1f.dtype != .float32) return error.InvalidDType;
            const nb: u64 = k / 256;
            w0_elems = try validateStacked2dOr3d(w0f, e64, n64, k64);
            w1_elems = try validateStacked2dOr3d(w1f, e64, nb, n64);
        },
        .hint4l_g16_h256 => {
            if ((k % 256) != 0) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            const w2f = facts.get(.w2) orelse return error.InvalidShape;
            if (w1f.dtype != .uint64 or w2f.dtype != .float32) return error.InvalidDType;
            const nb: u64 = k / 256;
            w0_elems = try validateMoePackedBytes(w0f, e64, n64, k64 / 2, false);
            w1_elems = try validateStacked2dOr3d(w1f, e64, n64, nb);
            w2_elems = try validateStacked2dOr3d(w2f, e64, nb, n64);
        },
        .hint4m_g32_h256 => {
            if ((k % 256) != 0) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            const w2f = facts.get(.w2) orelse return error.InvalidShape;
            if (w1f.dtype != .uint32 or w2f.dtype != .float32) return error.InvalidDType;
            const nb: u64 = k / 256;
            w0_elems = try validateMoePackedBytes(w0f, e64, n64, k64 / 2, false);
            w1_elems = try validateStacked2dOr3d(w1f, e64, n64, nb);
            w2_elems = try validateStacked2dOr3d(w2f, e64, nb, n64);
        },
        .hint8_h256 => {
            if ((k % 256) != 0) return error.InvalidShape;
            if (facts.get(.w1) != null or facts.get(.w2) != null) return error.InvalidShape;
            const row_bytes = try op_contract.checkedMulU64(k64 / 256, 260);
            w0_elems = try validateMoePackedBytes(w0f, e64, n64, row_bytes, true);
        },
        .mxfp4_g32 => {
            if ((k % 32) != 0) return error.InvalidShape;
            if (facts.get(.w1) != null or facts.get(.w2) != null) return error.InvalidShape;
            const row_bytes = try op_contract.checkedMulU64(k64 / 32, 17);
            w0_elems = try validateMoePackedBytes(w0f, e64, n64, row_bytes, false);
        },
        .mxfp4_split_int8 => {
            if ((k % 32) != 0) return error.InvalidShape;
            if (facts.get(.w2) != null) return error.InvalidShape;
            const w1f = facts.get(.w1) orelse return error.InvalidShape;
            w0_elems = try validateMoeMxfp4SplitNibbles(w0f, e64, n64, k64);
            w1_elems = try validateMoePackedBytes(w1f, e64, n64, k64 / 32, false);
        },
        .b256f_row, .w8a16_b256f, .gguf_q8_0 => return error.InvalidDType,
    }

    var scat_elems: u64 = 0;
    var rw_elems: u64 = 0;
    var y_elems: u64 = 0;
    switch (scalars.output_kind) {
        .grouped_bf16 => {
            if (facts.get(.scatter_indices) != null or facts.get(.route_weights) != null) {
                return error.InvalidShape;
            }
            if (yf.dtype != .bfloat16) return error.InvalidDType;
            if (y_rows != total_assignments) return error.InvalidShape;
            y_elems = try op_contract.checkedMulU64(a64, n64);
        },
        .weighted_scatter_f32 => {
            const sif = facts.get(.scatter_indices) orelse return error.InvalidShape;
            const rwf = facts.get(.route_weights) orelse return error.InvalidShape;
            if (sif.ndim != 1 or rwf.ndim != 1) return error.InvalidShape;
            if (try op_contract.checkedPosDimU32(sif.shape[0]) != total_assignments or
                try op_contract.checkedPosDimU32(rwf.shape[0]) != total_assignments)
            {
                return error.InvalidShape;
            }
            if (yf.dtype != .float32) return error.InvalidDType;
            if (y_rows != num_tokens) return error.InvalidShape;
            scat_elems = a64;
            rw_elems = a64;
            y_elems = try op_contract.checkedMulU64(t64, n64);
        },
    }

    return .{
        .dims = .{
            .num_experts = num_experts,
            .num_tokens = num_tokens,
            .total_assignments = total_assignments,
            .n = n,
            .k = k,
        },
        .elems = .init(.{
            .expert_offsets = eo_len,
            .token_indices = a64,
            .x_main = x_elems,
            .x_scales = xs_elems,
            .w0 = w0_elems,
            .w1 = w1_elems,
            .w2 = w2_elems,
            .scatter_indices = scat_elems,
            .route_weights = rw_elems,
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

fn moeContractArgs(comptime output_kind: MoeOutputKind) std.enums.EnumArray(NaxInt8MoeArg, op_contract.ArgContract(NaxInt8Route)) {
    @setEvalBranchQuota(10_000);
    const is_scatter = (output_kind == .weighted_scatter_f32);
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
        .x_main = .{
            .role = .buffer_ro,
            .required = true,
            .rank = op_contract.Rank.exact(2),
            .dtypes = op_contract.DTypeSet.only(.int8),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .x_scales = .{
            .role = .buffer_ro,
            .required = true,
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
            .rank = op_contract.Rank.range(1, 3),
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .int8, .uint8, .uint32 }),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .w1 = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.range(1, 3),
            .dtypes = op_contract.DTypeSet.fromSlice(&.{ .float32, .uint8, .uint32, .uint64 }),
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .w2 = .{
            .role = .buffer_ro,
            .required = false,
            .rank = op_contract.Rank.range(2, 3),
            .dtypes = op_contract.DTypeSet.only(.float32),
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
            .dtype_as = null,
            .layout = .init(.{ .metal = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    });
}

/// Build a single-kernel `op_contract` for one dense GEMM or Wave-31B GEMV Metal graph.
/// Each graph's ticket authorizes exclusively its own generated kernel symbol.
pub fn graphContract(comptime graph_id: GraphId) op_contract.OpContract(
    NaxInt8Arg,
    NaxInt8Route,
    NaxInt8ContractScalars,
    NaxInt8Dims,
) {
    const sel = SUPPORTED_COMPOSITIONS[@intFromEnum(graph_id)];
    if (sel.core_kind == .moe_grouped_gemm) {
        @compileError("use moeGraphContract for MoE graphs");
    }
    return .{
        .args = SHARED_CONTRACT_ARGS,
        .index = .initFill(.unread),
        .kernels = .init(.{
            .metal = &.{sel.kernel_symbol},
        }),
        .dims = naxInt8Dims,
    };
}

/// Build a single-kernel `op_contract` for one `NaxInt8MoeCore` Metal graph.
/// Each graph's ticket authorizes exclusively its own generated kernel symbol.
pub fn moeGraphContract(comptime graph_id: GraphId) op_contract.OpContract(
    NaxInt8MoeArg,
    NaxInt8Route,
    NaxInt8MoeContractScalars,
    NaxInt8MoeDims,
) {
    const sel = SUPPORTED_COMPOSITIONS[@intFromEnum(graph_id)];
    if (sel.core_kind != .moe_grouped_gemm) {
        @compileError("moeGraphContract requires a MoE graph");
    }
    return .{
        .args = moeContractArgs(sel.moe_output.?),
        .index = .initFill(.unread),
        .kernels = .init(.{
            .metal = &.{sel.kernel_symbol},
        }),
        .dims = naxInt8MoeDims,
    };
}

comptime {
    @setEvalBranchQuota(100_000);
    for (std.enums.values(GraphId)) |gid| {
        const sel = SUPPORTED_COMPOSITIONS[@intFromEnum(gid)];
        switch (sel.core_kind) {
            .dense_gemm, .decode_gemv => {
                const c = graphContract(gid);
                op_contract.assertValidDecl(&c);
            },
            .moe_grouped_gemm => {
                const c = moeGraphContract(gid);
                op_contract.assertValidDecl(&c);
            },
        }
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
            if (comptime SUPPORTED_COMPOSITIONS[@intFromEnum(gid)].core_kind == .moe_grouped_gemm) {
                break :blk error.InvalidShape;
            }
            const c = comptime graphContract(gid);
            break :blk op_contract.validate(&c, .metal, facts, scalars);
        },
    };
}

fn validateForMoe(
    graph_id: GraphId,
    facts: *const op_contract.Facts(NaxInt8MoeArg),
    scalars: NaxInt8MoeContractScalars,
) op_contract.Error!op_contract.Validated(NaxInt8Route, NaxInt8MoeDims) {
    comptime {
        @setEvalBranchQuota(100_000);
    }
    return switch (graph_id) {
        inline else => |gid| blk: {
            if (comptime SUPPORTED_COMPOSITIONS[@intFromEnum(gid)].core_kind != .moe_grouped_gemm) {
                break :blk error.InvalidShape;
            }
            const c = comptime moeGraphContract(gid);
            break :blk op_contract.validate(&c, .metal, facts, scalars);
        },
    };
}

// ── ABI Binding Helpers ──────────────────────────────────────────────────────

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

fn setMoeParams(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    params: NaxInt8MoeParams,
) qs.Error!void {
    const RootParams = fusion.params.HostParamsType(root);
    const p: RootParams = .{
        .num_experts = params.num_experts,
        .num_tokens = params.num_tokens,
        .total_assignments = params.total_assignments,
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
        .b256f_row => |w| .{ .w0 = w.qweight.facts(), .w1 = w.row_scales.facts(), .w2 = null },
        .w8a16_b256f => |w| .{ .w0 = w.qweight.facts(), .w1 = w.scales.facts(), .w2 = null },
        .hint4l_g16_h256 => |w| .{ .w0 = w.packed_nibbles.facts(), .w1 = w.mscales.facts(), .w2 = w.scales.facts() },
        .hint4m_g32_h256 => |w| .{ .w0 = w.packed_nibbles.facts(), .w1 = w.mscales.facts(), .w2 = w.scales.facts() },
        .hint8_h256 => |w| .{ .w0 = w.blocks.facts(), .w1 = null, .w2 = null },
        .gguf_q8_0 => |w| .{ .w0 = w.blocks.facts(), .w1 = null, .w2 = null },
        .mxfp4_g32 => |w| .{ .w0 = w.blocks.facts(), .w1 = null, .w2 = null },
        .mxfp4_split_int8 => |w| .{ .w0 = w.nibbles.facts(), .w1 = w.scales.facts(), .w2 = null },
    };
}

// ── Dense NaxMatmulCore Encoders ─────────────────────────────────────────────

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

fn encodeInlinePacked(
    comptime root: fusion.tree.Root,
    comptime act_scale_slot: []const u8,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxInt8Route, NaxInt8Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    act: Int8BlockActivation,
    w: PackedBlockWeight,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(act.q, comptime bufSlot(root, "x_q"));
    try enc.setTensorReadOnly(w.blocks, comptime bufSlot(root, "w_packed"));
    try enc.setTensorReadOnly(act.scales, comptime bufSlot(root, act_scale_slot));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try setGemmOrGemvParams(root, enc, plan.params);
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeMxfp4SplitDense(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxInt8Route, NaxInt8Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    act: Int8BlockActivation,
    w: Mxfp4SplitWeight,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(act.q, comptime bufSlot(root, "x_q"));
    try enc.setTensorReadOnly(w.nibbles, comptime bufSlot(root, "w_nibbles"));
    try enc.setTensorReadOnly(w.scales, comptime bufSlot(root, "w_scales"));
    try enc.setTensorReadOnly(act.scales, comptime bufSlot(root, "x_scale"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try setGemmOrGemvParams(root, enc, plan.params);
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

/// Validate tensor shapes/dtypes/contiguity/aliasing, compile and occupancy-gate the
/// live Metal PSO, pack the generated `Params` ABI struct, and encode a dense
/// `NaxMatmulCore` dispatch.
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
        .int8_g32 => |a| a.q.facts(),
        .bf16 => |a| a.data.facts(),
    };
    const x_scales_facts: ?op_contract.ArgFacts = switch (activation) {
        .int8_b256f => |a| a.scales.facts(),
        .int8_g32 => |a| a.scales.facts(),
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
        .gemm_i8_br_bf16 => try encodeDirectInt8(
            graphs.graph_nax_gemm_i8_br_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            activation.int8_b256f,
            weight.b256f_row.qweight,
            weight.b256f_row.row_scales,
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
        .gemm_hint4m_g32_bf16 => try encodeHint4Dense(
            graphs.graph_nax_int8_gemm_hint4m_g32_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            activation.int8_b256f,
            weight.hint4m_g32_h256.packed_nibbles,
            weight.hint4m_g32_h256.mscales,
            weight.hint4m_g32_h256.scales,
            y_out,
        ),
        .gemm_hint8_packed_bf16 => try encodeInlinePacked(
            graphs.graph_nax_int8_gemm_hint8_packed_bf16.single,
            "x_s",
            enc,
            v,
            compiled.pso,
            plan,
            activation.int8_b256f,
            weight.hint8_h256,
            y_out,
        ),
        .gemm_q8_0_bf16 => try encodeInlinePacked(
            graphs.graph_nax_int8_gemm_q8_0_bf16.single,
            "x_scale",
            enc,
            v,
            compiled.pso,
            plan,
            activation.int8_g32,
            weight.gguf_q8_0,
            y_out,
        ),
        .gemm_mxfp4_bf16 => try encodeInlinePacked(
            graphs.graph_nax_int8_gemm_mxfp4_bf16.single,
            "x_scale",
            enc,
            v,
            compiled.pso,
            plan,
            activation.int8_g32,
            .{ .blocks = weight.mxfp4_g32.blocks },
            y_out,
        ),
        .gemm_mxfp4_split_bf16 => try encodeMxfp4SplitDense(
            graphs.graph_nax_int8_gemm_mxfp4_split_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            activation.int8_g32,
            weight.mxfp4_split_int8,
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
        else => return error.UnsupportedComposition,
    }

    return .{
        .plan = plan,
        .metrics = compiled.metrics,
    };
}

// ── MoE NaxInt8MoeCore Encoders ──────────────────────────────────────────────

fn bindMoeCommonAndLaunch(
    comptime root: fusion.tree.Root,
    comptime is_scatter: bool,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxInt8Route, NaxInt8MoeDims),
    plan: MoeDispatchPlan,
    output: MoeOutputSpec,
) qs.Error!void {
    const ticket = v.ticket();
    if (is_scatter) {
        const sc = output.weighted_scatter_f32;
        try enc.setTensorReadOnly(sc.scatter_indices, comptime bufSlot(root, "scatter_indices"));
        try enc.setTensorReadOnly(sc.route_weights, comptime bufSlot(root, "route_weights"));
        try enc.setTensor(sc.y_out, comptime bufSlot(root, "y_out"));
    } else {
        try enc.setTensor(output.grouped_bf16, comptime bufSlot(root, "y_out"));
    }
    try setMoeParams(root, enc, plan.params);
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeMoeB256f(
    comptime root: fusion.tree.Root,
    comptime is_scatter: bool,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxInt8Route, NaxInt8MoeDims),
    pso: qs.Pipeline,
    plan: MoeDispatchPlan,
    routing: MoeRoutingSpec,
    act: Int8BlockActivation,
    w: B256fWeight,
    output: MoeOutputSpec,
) qs.Error!void {
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(routing.expert_offsets, comptime bufSlot(root, "expert_offsets"));
    try enc.setTensorReadOnly(routing.token_indices, comptime bufSlot(root, "token_indices"));
    try enc.setTensorReadOnly(act.q, comptime bufSlot(root, "x_q"));
    try enc.setTensorReadOnly(w.qweight, comptime bufSlot(root, "w_q"));
    try enc.setTensorReadOnly(act.scales, comptime bufSlot(root, "x_s"));
    try enc.setTensorReadOnly(w.scales, comptime bufSlot(root, "w_s"));
    try bindMoeCommonAndLaunch(root, is_scatter, enc, v, plan, output);
}

fn encodeMoeHint4(
    comptime root: fusion.tree.Root,
    comptime is_scatter: bool,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxInt8Route, NaxInt8MoeDims),
    pso: qs.Pipeline,
    plan: MoeDispatchPlan,
    routing: MoeRoutingSpec,
    act: Int8BlockActivation,
    packed_nibbles: qs.Tensor,
    mscales: qs.Tensor,
    scales: qs.Tensor,
    output: MoeOutputSpec,
) qs.Error!void {
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(routing.expert_offsets, comptime bufSlot(root, "expert_offsets"));
    try enc.setTensorReadOnly(routing.token_indices, comptime bufSlot(root, "token_indices"));
    try enc.setTensorReadOnly(act.q, comptime bufSlot(root, "x_q"));
    try enc.setTensorReadOnly(packed_nibbles, comptime bufSlot(root, "w_packed"));
    try enc.setTensorReadOnly(mscales, comptime bufSlot(root, "mscales"));
    try enc.setTensorReadOnly(act.scales, comptime bufSlot(root, "x_s"));
    try enc.setTensorReadOnly(scales, comptime bufSlot(root, "w_s"));
    try bindMoeCommonAndLaunch(root, is_scatter, enc, v, plan, output);
}

fn encodeMoeInlinePacked(
    comptime root: fusion.tree.Root,
    comptime act_scale_slot: []const u8,
    comptime is_scatter: bool,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxInt8Route, NaxInt8MoeDims),
    pso: qs.Pipeline,
    plan: MoeDispatchPlan,
    routing: MoeRoutingSpec,
    act: Int8BlockActivation,
    w: PackedBlockWeight,
    output: MoeOutputSpec,
) qs.Error!void {
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(routing.expert_offsets, comptime bufSlot(root, "expert_offsets"));
    try enc.setTensorReadOnly(routing.token_indices, comptime bufSlot(root, "token_indices"));
    try enc.setTensorReadOnly(act.q, comptime bufSlot(root, "x_q"));
    try enc.setTensorReadOnly(w.blocks, comptime bufSlot(root, "w_packed"));
    try enc.setTensorReadOnly(act.scales, comptime bufSlot(root, act_scale_slot));
    try bindMoeCommonAndLaunch(root, is_scatter, enc, v, plan, output);
}

fn encodeMoeMxfp4Split(
    comptime root: fusion.tree.Root,
    comptime is_scatter: bool,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxInt8Route, NaxInt8MoeDims),
    pso: qs.Pipeline,
    plan: MoeDispatchPlan,
    routing: MoeRoutingSpec,
    act: Int8BlockActivation,
    w: Mxfp4SplitWeight,
    output: MoeOutputSpec,
) qs.Error!void {
    try enc.bindPipeline(v.ticket(), pso);
    try enc.setTensorReadOnly(routing.expert_offsets, comptime bufSlot(root, "expert_offsets"));
    try enc.setTensorReadOnly(routing.token_indices, comptime bufSlot(root, "token_indices"));
    try enc.setTensorReadOnly(act.q, comptime bufSlot(root, "x_q"));
    try enc.setTensorReadOnly(w.nibbles, comptime bufSlot(root, "w_nibbles"));
    try enc.setTensorReadOnly(w.scales, comptime bufSlot(root, "w_scales"));
    try enc.setTensorReadOnly(act.scales, comptime bufSlot(root, "x_scale"));
    try bindMoeCommonAndLaunch(root, is_scatter, enc, v, plan, output);
}

/// Validate MoE routing/activation/weight/output tensors, compile and occupancy-gate the
/// live Metal PSO, pack `NaxInt8MoeParams`, and encode any of the 8 `NaxInt8MoeCore` graphs.
pub fn encodeMoe(
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    routing: MoeRoutingSpec,
    activation: ActivationSpec,
    weight: WeightSpec,
    output: MoeOutputSpec,
) DispatchError!MoeDispatchResult {
    if (dev.vt.kind != .metal or !dev.info.supportsNax()) {
        return error.UnsupportedOperation;
    }

    const selection = try selectMoeGraph(weight.format(), output.kind());

    const x_main_facts: op_contract.ArgFacts = switch (activation) {
        .int8_b256f => |a| a.q.facts(),
        .int8_g32 => |a| a.q.facts(),
        .bf16 => return error.InvalidDType,
    };
    const x_scales_facts: op_contract.ArgFacts = switch (activation) {
        .int8_b256f => |a| a.scales.facts(),
        .int8_g32 => |a| a.scales.facts(),
        .bf16 => return error.InvalidDType,
    };
    const wf = weightFacts(weight);

    const facts: op_contract.Facts(NaxInt8MoeArg) = .init(.{
        .expert_offsets = routing.expert_offsets.facts(),
        .token_indices = routing.token_indices.facts(),
        .x_main = x_main_facts,
        .x_scales = x_scales_facts,
        .w0 = wf.w0,
        .w1 = wf.w1,
        .w2 = wf.w2,
        .scatter_indices = switch (output) {
            .grouped_bf16 => null,
            .weighted_scatter_f32 => |sc| sc.scatter_indices.facts(),
        },
        .route_weights = switch (output) {
            .grouped_bf16 => null,
            .weighted_scatter_f32 => |sc| sc.route_weights.facts(),
        },
        .y_out = switch (output) {
            .grouped_bf16 => |y| y.facts(),
            .weighted_scatter_f32 => |sc| sc.y_out.facts(),
        },
    });
    const v = try validateForMoe(selection.graph_id, &facts, .{
        .activation_kind = activation.kind(),
        .weight_format = weight.format(),
        .output_kind = output.kind(),
    });

    const plan = try planMoeDispatch(
        weight.format(),
        output.kind(),
        v.dims.num_experts,
        v.dims.num_tokens,
        v.dims.total_assignments,
        v.dims.n,
        v.dims.k,
    );
    const compiled = try compileAndValidatePipeline(dev, cache, selection);

    switch (selection.graph_id) {
        .moe_i8_b256f_bf16 => try encodeMoeB256f(
            graphs.graph_nax_int8_moe_i8_b256f_bf16.single,
            false,
            enc,
            v,
            compiled.pso,
            plan,
            routing,
            activation.int8_b256f,
            weight.b256f,
            output,
        ),
        .moe_i8_b256f_scatter_f32 => try encodeMoeB256f(
            graphs.graph_nax_int8_moe_i8_b256f_scatter_f32.single,
            true,
            enc,
            v,
            compiled.pso,
            plan,
            routing,
            activation.int8_b256f,
            weight.b256f,
            output,
        ),
        .moe_hint4l_g16_bf16 => try encodeMoeHint4(
            graphs.graph_nax_int8_moe_hint4l_g16_bf16.single,
            false,
            enc,
            v,
            compiled.pso,
            plan,
            routing,
            activation.int8_b256f,
            weight.hint4l_g16_h256.packed_nibbles,
            weight.hint4l_g16_h256.mscales,
            weight.hint4l_g16_h256.scales,
            output,
        ),
        .moe_hint4l_g16_scatter_f32 => try encodeMoeHint4(
            graphs.graph_nax_int8_moe_hint4l_g16_scatter_f32.single,
            true,
            enc,
            v,
            compiled.pso,
            plan,
            routing,
            activation.int8_b256f,
            weight.hint4l_g16_h256.packed_nibbles,
            weight.hint4l_g16_h256.mscales,
            weight.hint4l_g16_h256.scales,
            output,
        ),
        .moe_hint4m_g32_bf16 => try encodeMoeHint4(
            graphs.graph_nax_int8_moe_hint4m_g32_bf16.single,
            false,
            enc,
            v,
            compiled.pso,
            plan,
            routing,
            activation.int8_b256f,
            weight.hint4m_g32_h256.packed_nibbles,
            weight.hint4m_g32_h256.mscales,
            weight.hint4m_g32_h256.scales,
            output,
        ),
        .moe_hint8_packed_bf16 => try encodeMoeInlinePacked(
            graphs.graph_nax_int8_moe_hint8_packed_bf16.single,
            "x_s",
            false,
            enc,
            v,
            compiled.pso,
            plan,
            routing,
            activation.int8_b256f,
            weight.hint8_h256,
            output,
        ),
        .moe_mxfp4_bf16 => try encodeMoeInlinePacked(
            graphs.graph_nax_int8_moe_mxfp4_bf16.single,
            "x_scale",
            false,
            enc,
            v,
            compiled.pso,
            plan,
            routing,
            activation.int8_g32,
            .{ .blocks = weight.mxfp4_g32.blocks },
            output,
        ),
        .moe_mxfp4_scatter_f32 => try encodeMoeInlinePacked(
            graphs.graph_nax_int8_moe_mxfp4_scatter_f32.single,
            "x_scale",
            true,
            enc,
            v,
            compiled.pso,
            plan,
            routing,
            activation.int8_g32,
            .{ .blocks = weight.mxfp4_g32.blocks },
            output,
        ),
        .moe_mxfp4_split_bf16 => try encodeMoeMxfp4Split(
            graphs.graph_nax_int8_moe_mxfp4_split_bf16.single,
            false,
            enc,
            v,
            compiled.pso,
            plan,
            routing,
            activation.int8_g32,
            weight.mxfp4_split_int8,
            output,
        ),
        .moe_mxfp4_split_scatter_f32 => try encodeMoeMxfp4Split(
            graphs.graph_nax_int8_moe_mxfp4_split_scatter_f32.single,
            true,
            enc,
            v,
            compiled.pso,
            plan,
            routing,
            activation.int8_g32,
            weight.mxfp4_split_int8,
            output,
        ),
        else => return error.UnsupportedComposition,
    }

    return .{
        .plan = plan,
        .metrics = compiled.metrics,
    };
}

// ── Wave-31B Decode GEMV NaxInt8GemvCore Encoders ────────────────────────────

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

fn encodeGemvInlinePacked(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxInt8Route, NaxInt8Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    act: Bf16Activation,
    w: PackedBlockWeight,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(act.data, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(w.blocks, comptime bufSlot(root, "w_packed"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try setGemmOrGemvParams(root, enc, plan.params);
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

fn encodeGemvMxfp4Split(
    comptime root: fusion.tree.Root,
    enc: *qs.Encoder,
    v: op_contract.Validated(NaxInt8Route, NaxInt8Dims),
    pso: qs.Pipeline,
    plan: DispatchPlan,
    act: Bf16Activation,
    w: Mxfp4SplitWeight,
    y_out: qs.Tensor,
) qs.Error!void {
    const ticket = v.ticket();
    try enc.bindPipeline(ticket, pso);
    try enc.setTensorReadOnly(act.data, comptime bufSlot(root, "x_rot"));
    try enc.setTensorReadOnly(w.nibbles, comptime bufSlot(root, "w_nibbles"));
    try enc.setTensorReadOnly(w.scales, comptime bufSlot(root, "w_scales"));
    try enc.setTensor(y_out, comptime bufSlot(root, "y_out"));
    try setGemmOrGemvParams(root, enc, plan.params);
    try enc.launchThreadgroups(ticket, plan.grid, plan.tg);
}

/// Validate BF16 activation, weight, epilogue, and output tensors, compile and occupancy-gate
/// the live Metal PSO, pack `NaxInt8GemvParams`, and encode any of the 7 Wave-31B
/// `NaxInt8GemvCore` decode graphs (tiling arbitrary `M >= 1` over `gid.y`).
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
        .gemv_i8_b256f_m1_bf16 => try encodeW8a16(
            graphs.graph_nax_int8_gemv_i8_b256f_m1_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            activation,
            weight.b256f,
            y_out,
        ),
        .gemv_i8_b256f_m4_bf16 => try encodeW8a16(
            graphs.graph_nax_int8_gemv_i8_b256f_m4_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            activation,
            weight.b256f,
            y_out,
        ),
        .gemv_hint8_packed_m1_bf16 => try encodeGemvInlinePacked(
            graphs.graph_nax_int8_gemv_hint8_packed_m1_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            activation,
            weight.hint8_h256,
            y_out,
        ),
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
        .gemv_hint4m_g32_m1_bf16 => try encodeGemvHint4(
            graphs.graph_nax_int8_gemv_hint4m_g32_m1_bf16.single,
            false,
            enc,
            v,
            compiled.pso,
            plan,
            activation,
            weight.hint4m_g32_h256.packed_nibbles,
            weight.hint4m_g32_h256.mscales,
            weight.hint4m_g32_h256.scales,
            null,
            y_out,
        ),
        .gemv_mxfp4_m1_bf16 => try encodeGemvInlinePacked(
            graphs.graph_nax_int8_gemv_mxfp4_m1_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            activation,
            .{ .blocks = weight.mxfp4_g32.blocks },
            y_out,
        ),
        .gemv_mxfp4_split_m1_bf16 => try encodeGemvMxfp4Split(
            graphs.graph_nax_int8_gemv_mxfp4_split_m1_bf16.single,
            enc,
            v,
            compiled.pso,
            plan,
            activation,
            weight.mxfp4_split_int8,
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
        RowScaledWeight,
        Hint4lG16Weight,
        Hint4mG32Weight,
        PackedBlockWeight,
        Mxfp4G32Weight,
        Mxfp4SplitWeight,
        ResidualEpilogue,
        BiasEpilogue,
        MoeRoutingSpec,
        MoeWeightedScatterOutput,
        TileSpec,
        OccupancyContract,
        PsoMetrics,
        GraphSelection,
        DispatchPlan,
        MoeDispatchPlan,
        CompiledPipeline,
        DispatchResult,
        MoeDispatchResult,
        NaxInt8ContractScalars,
        NaxInt8MoeContractScalars,
        NaxInt8Dims,
        NaxInt8MoeDims,
        NaxInt8GemmParams,
        NaxInt8MoeParams,
        NaxInt8GemvParams,
    }) |T| {
        const si = @typeInfo(T).@"struct";
        inline for (si.field_attrs) |fa| {
            try std.testing.expect(fa.default_value_ptr == null);
        }
    }
}

test "nax_int8 dispatch: selection tables cover all 29 graphs with exact symbols, tiles, and bundles" {
    const DenseExp = struct {
        wf: WeightFormat,
        ep: EpilogueKind,
        act: ActivationKind,
        id: GraphId,
        sym: [:0]const u8,
        bm: u32,
        bn: u32,
        fg: u32,
        nsg: u32,
        swz: u32,
        tgp: bool,
    };
    const dense_expected = [_]DenseExp{
        .{ .wf = .b256f, .ep = .none, .act = .int8_b256f, .id = .gemm_i8_b256f_bf16, .sym = "qs_fus__nax_gemm_i8_b256f_bf16", .bm = 64, .bn = 128, .fg = 256, .nsg = 8, .swz = 2, .tgp = false },
        .{ .wf = .b256f_row, .ep = .none, .act = .int8_b256f, .id = .gemm_i8_br_bf16, .sym = "qs_fus__nax_gemm_i8_br_bf16", .bm = 64, .bn = 128, .fg = 256, .nsg = 8, .swz = 2, .tgp = false },
        .{ .wf = .w8a16_b256f, .ep = .none, .act = .bf16, .id = .w8a16_b256f_bf16, .sym = "qs_fus__nax_w8a16_b256f_bf16", .bm = 16, .bn = 64, .fg = 256, .nsg = 4, .swz = 0, .tgp = false },
        .{ .wf = .hint4l_g16_h256, .ep = .none, .act = .int8_b256f, .id = .gemm_hint4l_g16_bf16, .sym = "qs_fus__nax_int8_gemm_hint4l_g16_bf16", .bm = 64, .bn = 64, .fg = 256, .nsg = 4, .swz = 2, .tgp = true },
        .{ .wf = .hint8_h256, .ep = .none, .act = .int8_b256f, .id = .gemm_hint8_packed_bf16, .sym = "qs_fus__nax_int8_gemm_hint8_packed_bf16", .bm = 64, .bn = 64, .fg = 256, .nsg = 4, .swz = 2, .tgp = true },
        .{ .wf = .gguf_q8_0, .ep = .none, .act = .int8_g32, .id = .gemm_q8_0_bf16, .sym = "qs_fus__nax_int8_gemm_q8_0_bf16", .bm = 64, .bn = 64, .fg = 32, .nsg = 4, .swz = 2, .tgp = true },
        .{ .wf = .hint4l_g16_h256, .ep = .residual_add, .act = .int8_b256f, .id = .gemm_hint4l_g16_residual_bf16, .sym = "qs_fus__nax_int8_gemm_hint4l_g16_residual_bf16", .bm = 64, .bn = 64, .fg = 256, .nsg = 4, .swz = 2, .tgp = true },
        .{ .wf = .b256f, .ep = .bias_add, .act = .int8_b256f, .id = .gemm_b256f_bias_bf16, .sym = "qs_fus__nax_int8_gemm_b256f_bias_bf16", .bm = 64, .bn = 64, .fg = 256, .nsg = 4, .swz = 2, .tgp = false },
        .{ .wf = .hint4m_g32_h256, .ep = .none, .act = .int8_b256f, .id = .gemm_hint4m_g32_bf16, .sym = "qs_fus__nax_int8_gemm_hint4m_g32_bf16", .bm = 64, .bn = 64, .fg = 256, .nsg = 4, .swz = 2, .tgp = true },
        .{ .wf = .mxfp4_g32, .ep = .none, .act = .int8_g32, .id = .gemm_mxfp4_bf16, .sym = "qs_fus__nax_int8_gemm_mxfp4_bf16", .bm = 64, .bn = 64, .fg = 32, .nsg = 4, .swz = 2, .tgp = true },
        .{ .wf = .mxfp4_split_int8, .ep = .none, .act = .int8_g32, .id = .gemm_mxfp4_split_bf16, .sym = "qs_fus__nax_int8_gemm_mxfp4_split_bf16", .bm = 64, .bn = 64, .fg = 32, .nsg = 4, .swz = 2, .tgp = true },
    };
    for (dense_expected) |exp| {
        const sel = try selectGraph(exp.wf, exp.ep);
        try std.testing.expectEqual(CoreKind.dense_gemm, sel.core_kind);
        try std.testing.expectEqual(exp.id, sel.graph_id);
        try std.testing.expectEqual(exp.act, sel.activation_kind);
        try std.testing.expectEqualStrings(exp.sym, sel.kernel_symbol);
        try std.testing.expectEqual(exp.bm, sel.tile.bm);
        try std.testing.expectEqual(exp.bn, sel.tile.bn);
        try std.testing.expectEqual(exp.fg, sel.tile.fg);
        try std.testing.expectEqual(exp.nsg, sel.tile.nsg);
        try std.testing.expectEqual(exp.swz, sel.tile.swz);
        try std.testing.expectEqual(exp.tgp, sel.uses_tgp_staging);
        const bundle = kernelBundle(sel.graph_id);
        try std.testing.expectEqualStrings(exp.sym, bundle.fn_name_z);
        try std.testing.expect(bundle.msl_source != null and bundle.msl_source.?.len > 0);
    }

    const MoeExp = struct {
        wf: WeightFormat,
        out: MoeOutputKind,
        act: ActivationKind,
        id: GraphId,
        sym: [:0]const u8,
        fg: u32,
    };
    const moe_expected = [_]MoeExp{
        .{ .wf = .b256f, .out = .grouped_bf16, .act = .int8_b256f, .id = .moe_i8_b256f_bf16, .sym = "qs_fus__nax_int8_moe_i8_b256f_bf16", .fg = 256 },
        .{ .wf = .b256f, .out = .weighted_scatter_f32, .act = .int8_b256f, .id = .moe_i8_b256f_scatter_f32, .sym = "qs_fus__nax_int8_moe_i8_b256f_scatter_f32", .fg = 256 },
        .{ .wf = .hint4l_g16_h256, .out = .grouped_bf16, .act = .int8_b256f, .id = .moe_hint4l_g16_bf16, .sym = "qs_fus__nax_int8_moe_hint4l_g16_bf16", .fg = 256 },
        .{ .wf = .hint4l_g16_h256, .out = .weighted_scatter_f32, .act = .int8_b256f, .id = .moe_hint4l_g16_scatter_f32, .sym = "qs_fus__nax_int8_moe_hint4l_g16_scatter_f32", .fg = 256 },
        .{ .wf = .hint4m_g32_h256, .out = .grouped_bf16, .act = .int8_b256f, .id = .moe_hint4m_g32_bf16, .sym = "qs_fus__nax_int8_moe_hint4m_g32_bf16", .fg = 256 },
        .{ .wf = .hint8_h256, .out = .grouped_bf16, .act = .int8_b256f, .id = .moe_hint8_packed_bf16, .sym = "qs_fus__nax_int8_moe_hint8_packed_bf16", .fg = 256 },
        .{ .wf = .mxfp4_g32, .out = .grouped_bf16, .act = .int8_g32, .id = .moe_mxfp4_bf16, .sym = "qs_fus__nax_int8_moe_mxfp4_bf16", .fg = 32 },
        .{ .wf = .mxfp4_g32, .out = .weighted_scatter_f32, .act = .int8_g32, .id = .moe_mxfp4_scatter_f32, .sym = "qs_fus__nax_int8_moe_mxfp4_scatter_f32", .fg = 32 },
        .{ .wf = .mxfp4_split_int8, .out = .grouped_bf16, .act = .int8_g32, .id = .moe_mxfp4_split_bf16, .sym = "qs_fus__nax_int8_moe_mxfp4_split_bf16", .fg = 32 },
        .{ .wf = .mxfp4_split_int8, .out = .weighted_scatter_f32, .act = .int8_g32, .id = .moe_mxfp4_split_scatter_f32, .sym = "qs_fus__nax_int8_moe_mxfp4_split_scatter_f32", .fg = 32 },
    };
    for (moe_expected) |exp| {
        const sel = try selectMoeGraph(exp.wf, exp.out);
        try std.testing.expectEqual(CoreKind.moe_grouped_gemm, sel.core_kind);
        try std.testing.expectEqual(exp.id, sel.graph_id);
        try std.testing.expectEqual(exp.act, sel.activation_kind);
        try std.testing.expectEqual(exp.out, sel.moe_output.?);
        try std.testing.expectEqualStrings(exp.sym, sel.kernel_symbol);
        try std.testing.expectEqual(@as(u32, 32), sel.tile.bm);
        try std.testing.expectEqual(@as(u32, 64), sel.tile.bn);
        try std.testing.expectEqual(exp.fg, sel.tile.fg);
        try std.testing.expectEqual(@as(u32, 4), sel.tile.nsg);
        const bundle = kernelBundle(sel.graph_id);
        try std.testing.expectEqualStrings(exp.sym, bundle.fn_name_z);
        try std.testing.expect(bundle.msl_source != null and bundle.msl_source.?.len > 0);
    }

    const GemvExp = struct {
        wf: WeightFormat,
        bt: GemvBatchTile,
        ep: EpilogueKind,
        id: GraphId,
        sym: [:0]const u8,
        bm: u32,
        bn: u32,
        fg: u32,
    };
    const gemv_expected = [_]GemvExp{
        .{ .wf = .b256f, .bt = .m1, .ep = .none, .id = .gemv_i8_b256f_m1_bf16, .sym = "qs_fus__nax_int8_gemv_i8_b256f_m1_bf16", .bm = 1, .bn = 8, .fg = 256 },
        .{ .wf = .b256f, .bt = .m4, .ep = .none, .id = .gemv_i8_b256f_m4_bf16, .sym = "qs_fus__nax_int8_gemv_i8_b256f_m4_bf16", .bm = 4, .bn = 8, .fg = 256 },
        .{ .wf = .hint8_h256, .bt = .m1, .ep = .none, .id = .gemv_hint8_packed_m1_bf16, .sym = "qs_fus__nax_int8_gemv_hint8_packed_m1_bf16", .bm = 1, .bn = 8, .fg = 256 },
        .{ .wf = .hint4l_g16_h256, .bt = .m1, .ep = .none, .id = .gemv_hint4l_g16_m1_bf16, .sym = "qs_fus__nax_int8_gemv_hint4l_g16_m1_bf16", .bm = 1, .bn = 8, .fg = 256 },
        .{ .wf = .hint4l_g16_h256, .bt = .m1, .ep = .residual_add, .id = .gemv_hint4l_g16_m1_residual_bf16, .sym = "qs_fus__nax_int8_gemv_hint4l_g16_m1_residual_bf16", .bm = 1, .bn = 8, .fg = 256 },
        .{ .wf = .hint4m_g32_h256, .bt = .m1, .ep = .none, .id = .gemv_hint4m_g32_m1_bf16, .sym = "qs_fus__nax_int8_gemv_hint4m_g32_m1_bf16", .bm = 1, .bn = 8, .fg = 256 },
        .{ .wf = .mxfp4_g32, .bt = .m1, .ep = .none, .id = .gemv_mxfp4_m1_bf16, .sym = "qs_fus__nax_int8_gemv_mxfp4_m1_bf16", .bm = 1, .bn = 64, .fg = 32 },
        .{ .wf = .mxfp4_split_int8, .bt = .m1, .ep = .none, .id = .gemv_mxfp4_split_m1_bf16, .sym = "qs_fus__nax_int8_gemv_mxfp4_split_m1_bf16", .bm = 1, .bn = 64, .fg = 32 },
    };
    for (gemv_expected) |exp| {
        const sel = try selectGemvGraph(exp.wf, exp.bt, exp.ep);
        try std.testing.expectEqual(CoreKind.decode_gemv, sel.core_kind);
        try std.testing.expectEqual(exp.id, sel.graph_id);
        try std.testing.expectEqual(ActivationKind.bf16, sel.activation_kind);
        try std.testing.expectEqual(exp.bt, sel.gemv_batch_tile.?);
        try std.testing.expectEqualStrings(exp.sym, sel.kernel_symbol);
        try std.testing.expectEqual(exp.bm, sel.tile.bm);
        try std.testing.expectEqual(exp.bn, sel.tile.bn);
        try std.testing.expectEqual(exp.fg, sel.tile.fg);
        try std.testing.expectEqual(@as(u32, 4), sel.tile.nsg);
        const bundle = kernelBundle(sel.graph_id);
        try std.testing.expectEqualStrings(exp.sym, bundle.fn_name_z);
        try std.testing.expect(bundle.msl_source != null and bundle.msl_source.?.len > 0);
    }
}

test "nax_int8 dispatch: unsupported compositions fail closed across all 3 cores" {
    var dense_ok: usize = 0;
    var dense_err: usize = 0;
    for (std.enums.values(WeightFormat)) |wf| {
        for (std.enums.values(EpilogueKind)) |ep| {
            if (selectGraph(wf, ep)) |_| {
                dense_ok += 1;
            } else |err| {
                try std.testing.expectEqual(error.UnsupportedComposition, err);
                dense_err += 1;
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 11), dense_ok);
    try std.testing.expectEqual(@as(usize, 9 * 3 - 11), dense_err);

    var moe_ok: usize = 0;
    var moe_err: usize = 0;
    for (std.enums.values(WeightFormat)) |wf| {
        for (std.enums.values(MoeOutputKind)) |out| {
            if (selectMoeGraph(wf, out)) |_| {
                moe_ok += 1;
            } else |err| {
                try std.testing.expectEqual(error.UnsupportedComposition, err);
                moe_err += 1;
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 10), moe_ok);
    try std.testing.expectEqual(@as(usize, 9 * 2 - 10), moe_err);

    var gemv_ok: usize = 0;
    var gemv_err: usize = 0;
    for (std.enums.values(WeightFormat)) |wf| {
        for (std.enums.values(GemvBatchTile)) |bt| {
            for (std.enums.values(EpilogueKind)) |ep| {
                if (selectGemvGraph(wf, bt, ep)) |_| {
                    gemv_ok += 1;
                } else |err| {
                    try std.testing.expectEqual(error.UnsupportedComposition, err);
                    gemv_err += 1;
                }
            }
        }
    }
    try std.testing.expectEqual(@as(usize, 8), gemv_ok);
    try std.testing.expectEqual(@as(usize, 9 * 2 * 3 - 8), gemv_err);
}

test "nax_int8 dispatch: planDispatch, planMoeDispatch, and planGemvDispatch grid math and refusals" {
    // Dense GEMM: swizzled 64x128 NSG=8 B256f, 64x64 NSG=4 B256f+bias, FG=32 Q8_0/MXFP4, unswizzled W8A16
    const p_b256f = try planDispatch(.b256f, .none, 128, 256, 512);
    try std.testing.expectEqual([3]u32{ 4, 1, 1 }, p_b256f.grid);
    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, p_b256f.tg);

    const p_bias = try planDispatch(.b256f, .bias_add, 1, 129, 256);
    try std.testing.expectEqual([3]u32{ 3, 1, 1 }, p_bias.grid);
    try std.testing.expectEqual([3]u32{ 128, 1, 1 }, p_bias.tg);

    const p_mxfp4 = try planDispatch(.mxfp4_g32, .none, 37, 71, 96);
    try std.testing.expectEqual([3]u32{ 2, 1, 1 }, p_mxfp4.grid);
    try std.testing.expectEqual([3]u32{ 128, 1, 1 }, p_mxfp4.tg);

    const p_w8a16 = try planDispatch(.w8a16_b256f, .none, 24, 192, 1024);
    try std.testing.expectEqual([3]u32{ 3, 2, 1 }, p_w8a16.grid);
    try std.testing.expectEqual([3]u32{ 128, 1, 1 }, p_w8a16.tg);

    // Dense shape & K-quantum refusals
    try std.testing.expectError(error.InvalidShape, planDispatch(.b256f, .none, 0, 64, 256));
    try std.testing.expectError(error.InvalidShape, planDispatch(.hint4m_g32_h256, .none, 64, 64, 128));
    try std.testing.expectError(error.InvalidShape, planDispatch(.mxfp4_g32, .none, 64, 64, 48));
    try std.testing.expectError(error.UnsupportedComposition, planDispatch(.mxfp4_g32, .residual_add, 64, 64, 64));

    // MoE: (ceil(N/64), ceil(total_assignments/32), num_experts), TG=(128, 1, 1) — derived directly
    // from total_assignments with zero untrusted caller tile hints.
    const p_moe = try planMoeDispatch(.hint4l_g16_h256, .weighted_scatter_f32, 4, 48, 110, 71, 512);
    try std.testing.expectEqual([3]u32{ 2, 4, 4 }, p_moe.grid);
    try std.testing.expectEqual([3]u32{ 128, 1, 1 }, p_moe.tg);
    try std.testing.expectEqual(@as(u32, 4), p_moe.params.num_experts);
    try std.testing.expectEqual(@as(u32, 110), p_moe.params.total_assignments);

    const p_moe_mxfp4 = try planMoeDispatch(.mxfp4_g32, .grouped_bf16, 8, 32, 64, 128, 160);
    try std.testing.expectEqual([3]u32{ 2, 2, 8 }, p_moe_mxfp4.grid);

    const p_moe_single = try planMoeDispatch(.b256f, .grouped_bf16, 4, 16, 1, 64, 256);
    try std.testing.expectEqual([3]u32{ 1, 1, 4 }, p_moe_single.grid);

    // MoE refusals
    try std.testing.expectError(error.InvalidShape, planMoeDispatch(.b256f, .grouped_bf16, 0, 16, 32, 64, 256));
    try std.testing.expectError(error.InvalidShape, planMoeDispatch(.b256f, .grouped_bf16, 4, 16, 0, 64, 256));
    try std.testing.expectError(error.InvalidShape, planMoeDispatch(.b256f, .grouped_bf16, 4, 16, 32, 64, 128));
    try std.testing.expectError(error.InvalidShape, planMoeDispatch(.mxfp4_g32, .grouped_bf16, 4, 16, 32, 64, 48));
    try std.testing.expectError(error.UnsupportedComposition, planMoeDispatch(.hint8_h256, .weighted_scatter_f32, 4, 16, 32, 64, 256));

    // Wave-31B GEMV: M=1 and M=4 tiled cleanly over gid.y!
    const p_gemv_m1_multi = try planGemvDispatch(.b256f, .m1, .none, 3, 71, 768);
    try std.testing.expectEqual([3]u32{ 9, 3, 1 }, p_gemv_m1_multi.grid);
    try std.testing.expectEqual([3]u32{ 128, 1, 1 }, p_gemv_m1_multi.tg);

    const p_gemv_m4_partial = try planGemvDispatch(.b256f, .m4, .none, 7, 71, 768);
    try std.testing.expectEqual([3]u32{ 9, 2, 1 }, p_gemv_m4_partial.grid);
    try std.testing.expectEqual([3]u32{ 128, 1, 1 }, p_gemv_m4_partial.tg);

    const p_gemv_mxfp4 = try planGemvDispatch(.mxfp4_g32, .m1, .none, 2, 130, 160);
    try std.testing.expectEqual([3]u32{ 3, 2, 1 }, p_gemv_mxfp4.grid);

    // GEMV refusals
    try std.testing.expectError(error.InvalidShape, planGemvDispatch(.b256f, .m1, .none, 0, 64, 256));
    try std.testing.expectError(error.InvalidShape, planGemvDispatch(.hint4l_g16_h256, .m1, .residual_add, 1, 64, 128));
    try std.testing.expectError(error.InvalidShape, planGemvDispatch(.mxfp4_g32, .m1, .none, 1, 64, 48));
    try std.testing.expectError(error.UnsupportedComposition, planGemvDispatch(.hint4m_g32_h256, .m4, .none, 4, 64, 256));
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

test "nax_int8 dispatch: op_contract validates dense, MoE, and GEMV shapes, dtypes, aliasing, and ticket scope" {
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

    // 2. MoE MXFP4 weighted scatter-add contract
    const eo_t = try qs.Tensor.initContiguous(@ptrFromInt(0x110000), 0, null, &.{5}, .uint32);
    const ti_t = try qs.Tensor.initContiguous(@ptrFromInt(0x120000), 0, null, &.{110}, .uint32);
    const mx_xq = try qs.Tensor.initContiguous(@ptrFromInt(0x130000), 0, null, &.{ 48, 160 }, .int8);
    const mx_xs = try qs.Tensor.initContiguous(@ptrFromInt(0x140000), 0, null, &.{ 48, 5 }, .float32);
    const mx_wp = try qs.Tensor.initContiguous(@ptrFromInt(0x150000), 0, null, &.{ 4, 71, 5 * 17 }, .uint8);
    const si_t = try qs.Tensor.initContiguous(@ptrFromInt(0x160000), 0, null, &.{110}, .uint32);
    const rw_t = try qs.Tensor.initContiguous(@ptrFromInt(0x170000), 0, null, &.{110}, .float32);
    const y_scat = try qs.Tensor.initContiguous(@ptrFromInt(0x180000), 0, null, &.{ 48, 71 }, .float32);
    const moe_facts: op_contract.Facts(NaxInt8MoeArg) = .init(.{
        .expert_offsets = eo_t.facts(),
        .token_indices = ti_t.facts(),
        .x_main = mx_xq.facts(),
        .x_scales = mx_xs.facts(),
        .w0 = mx_wp.facts(),
        .w1 = null,
        .w2 = null,
        .scatter_indices = si_t.facts(),
        .route_weights = rw_t.facts(),
        .y_out = y_scat.facts(),
    });
    const moe_c = comptime moeGraphContract(.moe_mxfp4_scatter_f32);
    const mv = try op_contract.validate(&moe_c, .metal, &moe_facts, .{
        .activation_kind = .int8_g32,
        .weight_format = .mxfp4_g32,
        .output_kind = .weighted_scatter_f32,
    });
    try std.testing.expectEqual(@as(u32, 4), mv.dims.num_experts);
    try std.testing.expectEqual(@as(u32, 48), mv.dims.num_tokens);
    try std.testing.expectEqual(@as(u32, 110), mv.dims.total_assignments);
    try op_contract.checkBind(mv.ticket(), op_contract.pipelineKernelId(fusion_gen.nax_int8_moe_mxfp4_scatter_f32_metal_fn));
    try std.testing.expectError(
        error.UnvalidatedDispatch,
        op_contract.checkBind(mv.ticket(), op_contract.pipelineKernelId(fusion_gen.nax_int8_moe_mxfp4_bf16_metal_fn)),
    );

    // 3. Wave-31B GEMV M=4 contract
    const gx_t = try qs.Tensor.initContiguous(@ptrFromInt(0x210000), 0, null, &.{ 7, 768 }, .bfloat16);
    const gw_t = try qs.Tensor.initContiguous(@ptrFromInt(0x220000), 0, null, &.{ 71, 768 }, .int8);
    const gws_t = try qs.Tensor.initContiguous(@ptrFromInt(0x230000), 0, null, &.{ 3, 71 }, .float32);
    const gy_t = try qs.Tensor.initContiguous(@ptrFromInt(0x240000), 0, null, &.{ 7, 71 }, .bfloat16);
    const gemv_facts: op_contract.Facts(NaxInt8Arg) = .init(.{
        .x_main = gx_t.facts(),
        .x_scales = null,
        .w0 = gw_t.facts(),
        .w1 = gws_t.facts(),
        .w2 = null,
        .epilogue_buf = null,
        .y_out = gy_t.facts(),
    });
    const gemv_c = comptime graphContract(.gemv_i8_b256f_m4_bf16);
    const gv = try op_contract.validate(&gemv_c, .metal, &gemv_facts, .{
        .core_kind = .decode_gemv,
        .activation_kind = .bf16,
        .weight_format = .b256f,
        .epilogue = .none,
    });
    try std.testing.expectEqual(@as(u32, 7), gv.dims.m);
    try std.testing.expectEqual(@as(u32, 71), gv.dims.n);
    try std.testing.expectEqual(@as(u32, 768), gv.dims.k);
    try op_contract.checkBind(gv.ticket(), op_contract.pipelineKernelId(fusion_gen.nax_int8_gemv_i8_b256f_m4_bf16_metal_fn));

    // 4. Zero-copy split MXFP4 -> INT8 contract (dense, MoE, GEMV; both [N, K/2] u8 and [N, K/8] u32 nibbles)
    {
        const sx_q = try qs.Tensor.initContiguous(@ptrFromInt(0x310000), 0, null, &.{ 17, 160 }, .int8);
        const sx_s = try qs.Tensor.initContiguous(@ptrFromInt(0x320000), 0, null, &.{ 17, 5 }, .float32);
        const snib_u8 = try qs.Tensor.initContiguous(@ptrFromInt(0x330000), 0, null, &.{ 71, 80 }, .uint8);
        const snib_u32 = try qs.Tensor.initContiguous(@ptrFromInt(0x340000), 0, null, &.{ 71, 20 }, .uint32);
        const sscl_u8 = try qs.Tensor.initContiguous(@ptrFromInt(0x350000), 0, null, &.{ 71, 5 }, .uint8);
        const sy_t = try qs.Tensor.initContiguous(@ptrFromInt(0x360000), 0, null, &.{ 17, 71 }, .bfloat16);
        const split_dense_c = comptime graphContract(.gemm_mxfp4_split_bf16);
        inline for (.{ snib_u8, snib_u32 }) |nib_t| {
            const f: op_contract.Facts(NaxInt8Arg) = .init(.{
                .x_main = sx_q.facts(),
                .x_scales = sx_s.facts(),
                .w0 = nib_t.facts(),
                .w1 = sscl_u8.facts(),
                .w2 = null,
                .epilogue_buf = null,
                .y_out = sy_t.facts(),
            });
            const sv = try op_contract.validate(&split_dense_c, .metal, &f, .{
                .core_kind = .dense_gemm,
                .activation_kind = .int8_g32,
                .weight_format = .mxfp4_split_int8,
                .epilogue = .none,
            });
            try std.testing.expectEqual(@as(u32, 160), sv.dims.k);
        }
        // GEMV split MXFP4 accepts BF16 activation with K % 32 == 0 and both u8/u32 nibbles
        const sgx_t = try qs.Tensor.initContiguous(@ptrFromInt(0x370000), 0, null, &.{ 5, 160 }, .bfloat16);
        const sgy_t = try qs.Tensor.initContiguous(@ptrFromInt(0x380000), 0, null, &.{ 5, 71 }, .bfloat16);
        const split_gemv_c = comptime graphContract(.gemv_mxfp4_split_m1_bf16);
        const gf: op_contract.Facts(NaxInt8Arg) = .init(.{
            .x_main = sgx_t.facts(),
            .x_scales = null,
            .w0 = snib_u32.facts(),
            .w1 = sscl_u8.facts(),
            .w2 = null,
            .epilogue_buf = null,
            .y_out = sgy_t.facts(),
        });
        const sgv = try op_contract.validate(&split_gemv_c, .metal, &gf, .{
            .core_kind = .decode_gemv,
            .activation_kind = .bf16,
            .weight_format = .mxfp4_split_int8,
            .epilogue = .none,
        });
        try std.testing.expectEqual(@as(u32, 5), sgv.dims.m);
        // MoE split MXFP4 accepts 3D [E, N, K/8] u32 nibbles + 3D [E, N, K/32] u8 scales
        const mnib_u32 = try qs.Tensor.initContiguous(@ptrFromInt(0x390000), 0, null, &.{ 4, 71, 20 }, .uint32);
        const mscl_u8 = try qs.Tensor.initContiguous(@ptrFromInt(0x3a0000), 0, null, &.{ 4, 71, 5 }, .uint8);
        const split_moe_c = comptime moeGraphContract(.moe_mxfp4_split_scatter_f32);
        const mf: op_contract.Facts(NaxInt8MoeArg) = .init(.{
            .expert_offsets = eo_t.facts(),
            .token_indices = ti_t.facts(),
            .x_main = mx_xq.facts(),
            .x_scales = mx_xs.facts(),
            .w0 = mnib_u32.facts(),
            .w1 = mscl_u8.facts(),
            .w2 = null,
            .scatter_indices = si_t.facts(),
            .route_weights = rw_t.facts(),
            .y_out = y_scat.facts(),
        });
        const smv = try op_contract.validate(&split_moe_c, .metal, &mf, .{
            .activation_kind = .int8_g32,
            .weight_format = .mxfp4_split_int8,
            .output_kind = .weighted_scatter_f32,
        });
        try std.testing.expectEqual(@as(u32, 4), smv.dims.num_experts);
    }

    // Force full semantic analysis of all public runtime dispatch entry points during host tests.
    _ = .{ &compileAndValidatePipeline, &encode, &encodeMoe, &encodeGemv };
}

test "nax_int8 dispatch: PD5 MXFP4 weight admission refuses e8m0 == 254 and admits all other codes" {
    // 1. Interleaved 17-byte blocks: e8m0 in {0, 1, 127, 253, 255} admitted; e8m0 == 254 refused.
    var ok_blocks: [5 * 17]u8 = @splat(0x55);
    const ok_scales = [_]u8{ 0, 1, 127, 253, 255 };
    for (ok_scales, 0..) |sc, i| ok_blocks[i * 17 + 16] = sc;
    try admitMxfp4Blocks(&ok_blocks);

    // Byte 254 inside nibble payload must NOT be misread as scale 254.
    var nib_254: [17]u8 = @splat(254);
    nib_254[16] = 127;
    try admitMxfp4Blocks(&nib_254);

    // Non-multiple-of-17 byte length fails closed with InvalidShape.
    try std.testing.expectError(error.InvalidShape, admitMxfp4Blocks(ok_blocks[0..16]));

    var bad_blocks = ok_blocks;
    bad_blocks[3 * 17 + 16] = 254;
    try std.testing.expectError(error.UnsupportedMxfp4Scale254, admitMxfp4Blocks(&bad_blocks));

    // 2. Zero-copy split scales: e8m0 in {0, 1, 127, 253, 255} admitted; e8m0 == 254 refused.
    try admitMxfp4Scales(&ok_scales);
    const bad_scales = [_]u8{ 0, 127, 254, 255 };
    try std.testing.expectError(error.UnsupportedMxfp4Scale254, admitMxfp4Scales(&bad_scales));

    // 3. Once-per-weight admission constructors (`admitMxfp4G32`, `admitMxfp4Split`):
    //    host_ptr, inline_ptr, scale-254 refusal, distinct UnreadableMxfp4Weight on null host_ptr,
    //    and scan counter increments once per admitted weight (zero on early null-pointer refusal).
    const ok_blk_t = try qs.Tensor.initContiguous(@ptrFromInt(0x410000), 0, &ok_blocks, &.{ 5, 17 }, .uint8);
    const bad_blk_t = try qs.Tensor.initContiguous(@ptrFromInt(0x420000), 0, &bad_blocks, &.{ 5, 17 }, .uint8);
    const unmapped_blk_t = try qs.Tensor.initContiguous(@ptrFromInt(0x430000), 0, null, &.{ 5, 17 }, .uint8);
    const s0 = mxfp4AdmissionScanCount();
    const admitted_blk = try admitMxfp4G32(ok_blk_t);
    try std.testing.expectEqual(s0 + 1, mxfp4AdmissionScanCount());
    try std.testing.expectEqual(ok_blk_t.mtlBuf(), admitted_blk.blocks.mtlBuf());
    try std.testing.expectError(error.UnsupportedMxfp4Scale254, admitMxfp4G32(bad_blk_t));
    const s1 = mxfp4AdmissionScanCount();
    try std.testing.expectError(error.UnreadableMxfp4Weight, admitMxfp4G32(unmapped_blk_t));
    try std.testing.expectEqual(s1, mxfp4AdmissionScanCount());

    var ok_nib: [4 * 16]u8 = @splat(0);
    const nib_t = try qs.Tensor.initContiguous(@ptrFromInt(0x440000), 0, &ok_nib, &.{ 4, 16 }, .uint8);
    var ok_sc_buf = [_]u8{ 0, 1, 253, 255 };
    var bad_sc_buf = [_]u8{ 0, 1, 254, 255 };
    const ok_sc_t = try qs.Tensor.initContiguous(@ptrFromInt(0x450000), 0, &ok_sc_buf, &.{ 4, 1 }, .uint8);
    const bad_sc_t = try qs.Tensor.initContiguous(@ptrFromInt(0x460000), 0, &bad_sc_buf, &.{ 4, 1 }, .uint8);
    const bad_sc_inline = try qs.Tensor.initInline(&bad_sc_buf, &.{ 4, 1 }, .uint8);
    const unmapped_sc_t = try qs.Tensor.initContiguous(@ptrFromInt(0x470000), 0, null, &.{ 4, 1 }, .uint8);
    const s2 = mxfp4AdmissionScanCount();
    const admitted_split = try admitMxfp4Split(nib_t, ok_sc_t);
    try std.testing.expectEqual(s2 + 1, mxfp4AdmissionScanCount());
    try std.testing.expectEqual(ok_sc_t.mtlBuf(), admitted_split.scales.mtlBuf());
    try std.testing.expectError(error.UnsupportedMxfp4Scale254, admitMxfp4Split(nib_t, bad_sc_t));
    try std.testing.expectError(error.UnsupportedMxfp4Scale254, admitMxfp4Split(nib_t, bad_sc_inline));
    const s3 = mxfp4AdmissionScanCount();
    try std.testing.expectError(error.UnreadableMxfp4Weight, admitMxfp4Split(nib_t, unmapped_sc_t));
    try std.testing.expectEqual(s3, mxfp4AdmissionScanCount());
}
