// SPDX-License-Identifier: Apache-2.0
//! Fusions of vendored MLX 0.33.0 kernels: `gate`, `up` and SwiGLU of an MLP in one dispatch.
//!
//! The core calls MLX's own 4-bit matmul twice. The first call stores `gate` in the output buffer, rounded as MLX stores
//! it. The second call stores through a 2-byte type whose assignment replaces `gate` with `silu(gate) * up`. The same
//! thread stores the same element in both calls, so the two need no barrier.

const c = @import("contract.zig");
const tree = @import("tree.zig");
const params = @import("params.zig");
const graphs = @import("graphs.zig");

const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_U32: c.ValueType = .{ .dtype = .uint32 };

const TILE_NAX = [_]c.TileShape{.{ .m = 64, .n = 64, .k = 64 }};
/// `qmv_fast`: 2 SIMD groups of 4 rows, 512 values of x per step.
const TILE_QMV = [_]c.TileShape{.{ .m = 1, .n = 8, .k = 512 }};

const Kind = enum { nax, qmv };

fn refCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mlx_q4_pair_core");
}
fn refAct(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mlx_act");
}
fn refWeight(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mlx_q4_pair_weight");
}
fn refStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mlx_swiglu_store");
}

fn context(comptime row: bool, comptime col: bool, comptime k: bool, comptime group: bool) c.ContextMask {
    return .{
        .row_idx = row,
        .col_idx = col,
        .k_idx = k,
        .batch_idx = false,
        .group_idx = group,
        .lane_idx = false,
        .warp_idx = false,
        .row_len = false,
        .head_idx = false,
    };
}

fn input(comptime name: []const u8, comptime vt: c.ValueType, comptime domain: c.IndexDomain) c.OperandDecl {
    return .{ .name = name, .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = domain } }, .required = true };
}

fn Nodes(comptime kind: Kind, comptime dt: c.DType) type {
    return struct {
        const vt: c.ValueType = .{ .dtype = dt };
        const tiles: []const c.TileShape = if (kind == .nax) &TILE_NAX else &TILE_QMV;
        const suffix = switch (dt) {
            .bfloat16 => "bf16",
            .float16 => "f16",
            else => @compileError("MLX pair fusion: bf16 and f16 only"),
        };
        const Suffix = if (dt == .bfloat16) "Bf16" else "F16";

        fn node(
            comptime id: []const u8,
            comptime role: c.NodeRole,
            comptime in_arity: u8,
            comptime pair: c.TypePair,
            comptime operands: []const c.OperandDecl,
            comptime ctx: c.ContextMask,
            comptime symbol: []const u8,
            comptime cpu_ref: tree.CpuRefFn,
        ) tree.KernelNode {
            return tree.KernelNode.init(id, .{
                .role = role,
                .in_arity = in_arity,
                .out_arity = 1,
                .granularity = .tile_2d,
                .supported_tiles = tiles,
                .type_pairs = &.{pair},
                .width_ratio = graphs.RATIO_1_1,
                .output_transform = .none,
                .operands = operands,
                .needs_context = ctx,
                .load_schedule = .default,
                .block_m = 1,
                .block_k = tiles[0].k,
                .cpp_symbol = symbol,
                .cpp_header = "fusion/mlx_q4_pair_hooks.qkh.hpp",
            }, cpu_ref, graphs.METAL_ONLY_BACKEND, null, null);
        }

        const act = node("mlx_act_" ++ suffix, .source_loader, 0, .{ .in = vt, .out = vt }, &.{
            input("x_in", vt, .tile),
        }, context(true, false, true, false), "MlxAct" ++ Suffix, refAct);

        const weight = node("mlx_q4_g64_pair_" ++ suffix, .dual_loader, 0, .{ .in = .{ .quant = .mlx_q4_g64 }, .out = vt }, &.{
            input("gate_w", VT_U32, .tile),
            input("gate_scales", vt, .group),
            input("gate_biases", vt, .group),
            input("up_w", VT_U32, .tile),
            input("up_scales", vt, .group),
            input("up_biases", vt, .group),
        }, context(false, true, true, true), "MlxQ4G64Pair" ++ Suffix, refWeight);

        const store = node("mlx_swiglu_store_" ++ suffix, .hook_epilogue, 1, .{ .in = VT_F32, .out = vt }, &.{
            .{ .name = "y_out", .spec = .{ .buffer_rw = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .tile } }, .required = true },
        }, context(true, true, false, false), "MlxSwigluStore" ++ Suffix, refStore);

        fn slot(comptime pair: c.TypePair, comptime ctx: c.ContextMask, comptime max_buffers: u8) c.SlotContract {
            return .{
                .accepted_granularity = .tile_2d,
                .accepted_tiles = tiles,
                .accepted_type_pairs = &.{pair},
                .accepted_width_ratio = graphs.RATIO_1_1,
                .accepted_transforms = c.TransformSet.only_none,
                .available_context = ctx,
                .operand_constraints = .{
                    .allowed_value_types = graphs.ALL_VT,
                    .allowed_addr_spaces = graphs.ALL_ADDR,
                    .allowed_index_domains = graphs.ALL_DOMAINS,
                    .max_buffers = max_buffers,
                },
                .supports_load_before_prologue = false,
            };
        }

        const fills: tree.GemvSlots = .{
            .act_prepass = null,
            .act = &act,
            .weight = &weight,
            .k_fold = null,
            .store = &store,
        };
        const contracts: tree.GemvSlotContracts = .{
            .act_prepass = graphs.GEMV_SLOT_CONTRACTS.act_prepass,
            .act = slot(.{ .in = vt, .out = vt }, context(true, false, true, false), 1),
            .weight = slot(.{ .in = .{ .quant = .mlx_q4_g64 }, .out = vt }, context(false, true, true, true), 6),
            .k_fold = graphs.GEMV_SLOT_CONTRACTS.k_fold,
            .store = slot(.{ .in = VT_F32, .out = vt }, context(true, true, false, false), 1),
        };

        const core: c.NodeContract = .{
            .role = if (kind == .nax) .core_matmul else .core_gemv,
            .in_arity = 2,
            .out_arity = 1,
            .granularity = .tile_2d,
            .supported_tiles = tiles,
            .type_pairs = &.{.{ .in = vt, .out = VT_F32 }},
            .width_ratio = graphs.RATIO_1_1,
            .output_transform = .none,
            // i32, because MLX's kernels take `const constant int&`.
            .operands = if (kind == .nax) &.{
                .{ .name = "m_dim", .spec = .scalar_i32, .required = true },
                .{ .name = "n_dim", .spec = .scalar_i32, .required = true },
                .{ .name = "k_dim", .spec = .scalar_i32, .required = true },
            } else &.{
                .{ .name = "n_dim", .spec = .scalar_i32, .required = true },
                .{ .name = "k_dim", .spec = .scalar_i32, .required = true },
            },
            .needs_context = c.ContextMask.empty,
            .load_schedule = .default,
            .block_m = tiles[0].m,
            .block_k = tiles[0].k,
            .cpp_symbol = if (kind == .nax) "MlxQmmPairNaxCore" else "MlxQmvPairCore",
            .cpp_header = if (kind == .nax) "fusion/mlx_qmm_pair_nax_core.qkh.hpp" else "fusion/mlx_qmv_pair_core.qkh.hpp",
        };

        const graph: tree.Graph = .{
            .single = switch (kind) {
                .nax => .{
                    .matmul = tree.MatmulCore.initWithConsumed(
                        "mlx_q4_swiglu_nax_" ++ suffix,
                        core,
                        graphs.ROOT_OPERAND_CONSTRAINTS,
                        .{
                            // MLX's staged tile: bm 64, bk 64, bn 64, wm 4, wn 1.
                            .bm = 64,
                            .bn = 64,
                            .fg = 64,
                            .nsg = 4,
                            .sg_b = 1,
                            .mode2_pipe = false,
                            .paired_n = false,
                            .split_k = 1,
                            .swz = 0,
                            .comptime_n = 0,
                            .comptime_k = 0,
                            .bf16_layout = null,
                        },
                        null,
                        tree.GemvConsumedSlots.direct_matmul,
                        refCore,
                        graphs.METAL_ONLY_BACKEND,
                        fills,
                        contracts,
                    ),
                },
                .qmv => .{ .gemv = tree.GemvCore.initWithSmem(
                    "mlx_q4_swiglu_qmv_" ++ suffix,
                    core,
                    graphs.ROOT_OPERAND_CONSTRAINTS,
                    0,
                    .metal3_2,
                    tree.GemvConsumedSlots.direct_matmul,
                    refCore,
                    graphs.METAL_ONLY_BACKEND,
                    fills,
                    contracts,
                ) },
            },
        };
    };
}

pub const graph_q4_swiglu_nax_bf16 = Nodes(.nax, .bfloat16).graph;
pub const graph_q4_swiglu_nax_f16 = Nodes(.nax, .float16).graph;
pub const graph_q4_swiglu_qmv_bf16 = Nodes(.qmv, .bfloat16).graph;
pub const graph_q4_swiglu_qmv_f16 = Nodes(.qmv, .float16).graph;

pub const NaxParams = params.HostParamsType(graph_q4_swiglu_nax_bf16.single);
pub const QmvParams = params.HostParamsType(graph_q4_swiglu_qmv_bf16.single);

pub const MATRIX = [_]graphs.AotMatrixEntry{
    .{ .graph = graph_q4_swiglu_nax_bf16, .math_order = .mlx, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_q4_swiglu_nax_f16, .math_order = .mlx, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_q4_swiglu_qmv_bf16, .math_order = .mlx, .backend = .metal, .group = .mlx_abi },
    .{ .graph = graph_q4_swiglu_qmv_f16, .math_order = .mlx, .backend = .metal, .group = .mlx_abi },
};
