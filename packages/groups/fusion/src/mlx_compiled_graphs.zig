// SPDX-License-Identifier: Apache-2.0
//! Composable KGDAG graphs for prebuilt `mlx_*` compiled elementwise chains (`#1351`).
//!
//! Every graph here is registered in `mlx_references.zig`, compiled under `.mlx_abi` (`.mlx_safe`),
//! and assembled with the build-flattened stock MLX 0.33.0 operator prelude so every op executes
//! verbatim stock MLX functors with 0-ULP bit parity.

const c = @import("contract.zig");
const tree = @import("tree.zig");
const params = @import("params.zig");
const graphs = @import("graphs.zig");
const mlx_ref = @import("mlx_references.zig");

const VT_F32: c.ValueType = .{ .dtype = .float32 };
const VT_F16: c.ValueType = .{ .dtype = .float16 };
const VT_BF16: c.ValueType = .{ .dtype = .bfloat16 };

fn vtFor(comptime dt: mlx_ref.FloatDTypeTag) c.ValueType {
    return switch (dt) {
        .bf16 => VT_BF16,
        .f16 => VT_F16,
        .f32 => VT_F32,
    };
}

const METAL_ONLY_BACKEND: c.BackendImpls = .{
    .metal = .{ .entry_symbol = "qs_fusion_metal", .source_file = "fusion_metal.qk.hpp" },
    .cuda = null,
    .hip = null,
    .rdna4_hsa = null,
};

const CTX_EMPTY: c.ContextMask = c.ContextMask.empty;
const CTX_ROW_ONLY: c.ContextMask = .{
    .row_idx = true,
    .col_idx = false,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = false,
};
const CTX_COL_ONLY: c.ContextMask = .{
    .row_idx = false,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = false,
};
const CTX_ROW_COL: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = false,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = false,
};
const CTX_K_ONLY: c.ContextMask = .{
    .row_idx = false,
    .col_idx = false,
    .k_idx = true,
    .batch_idx = false,
    .group_idx = false,
    .lane_idx = false,
    .warp_idx = false,
    .row_len = false,
    .head_idx = false,
};

const FULL_CONTEXT: c.ContextMask = .{
    .row_idx = true,
    .col_idx = true,
    .k_idx = true,
    .batch_idx = true,
    .group_idx = true,
    .lane_idx = true,
    .warp_idx = true,
    .row_len = true,
    .head_idx = true,
};

const SLOT_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = graphs.ALL_VT,
    .allowed_addr_spaces = graphs.ALL_ADDR,
    .allowed_index_domains = graphs.ALL_DOMAINS,
    .max_buffers = 8,
};

const ROOT_CONSTRAINTS: c.OperandConstraints = .{
    .allowed_value_types = graphs.ALL_VT,
    .allowed_addr_spaces = graphs.ALL_ADDR,
    .allowed_index_domains = graphs.ALL_DOMAINS,
    .max_buffers = 16,
};

fn refCore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mlx_elem_contig_core");
}
fn refLoad(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mlx_elem_load");
}
fn refAct(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mlx_elem_act");
}
fn refStore(ctx: *tree.CpuRefContext) anyerror!void {
    try ctx.record("mlx_elem_store");
}

fn coreContract(comptime variant: mlx_ref.ContigVariant, comptime in_vt: c.ValueType, comptime out_vt: c.ValueType) c.NodeContract {
    return .{
        .role = .core_map,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &graphs.TILE_1x64x16,
        .type_pairs = &.{.{ .in = in_vt, .out = out_vt }},
        .width_ratio = graphs.RATIO_1_1,
        .output_transform = .none,
        .operands = &.{
            .{ .name = "total_elems", .spec = .scalar_u32, .required = true },
        },
        .needs_context = CTX_EMPTY,
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = switch (variant) {
            .v => "MlxElemContigCore",
            .vn => "MlxElemContigWideCore",
        },
        .cpp_header = "fusion/mlx_compiled_cores.qkh.hpp",
    };
}

fn makeStoreNode(comptime dt: mlx_ref.FloatDTypeTag) tree.KernelNode {
    const vt = vtFor(dt);
    return tree.KernelNode.init(
        "mlx_elem_store1_" ++ dt.suffix(),
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .element,
            .supported_tiles = &graphs.TILE_1x64x16,
            .type_pairs = &.{.{ .in = vt, .out = vt }},
            .width_ratio = graphs.RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "y_out", .spec = .{ .buffer_wo = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            .needs_context = CTX_ROW_ONLY,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = "MlxElemStore1" ++ dt.cppSuffix(),
            .cpp_header = "fusion/mlx_compiled_hooks.qkh.hpp",
        },
        refStore,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

const store_bf16 = makeStoreNode(.bf16);
const store_f16 = makeStoreNode(.f16);
const store_f32 = makeStoreNode(.f32);

fn storePtr(comptime dt: mlx_ref.FloatDTypeTag) *const tree.KernelNode {
    return switch (dt) {
        .bf16 => &store_bf16,
        .f16 => &store_f16,
        .f32 => &store_f32,
    };
}

fn makeLoad1Node(comptime dt: mlx_ref.FloatDTypeTag, comptime next_node: ?*const tree.KernelNode) tree.KernelNode {
    const vt = vtFor(dt);
    return tree.KernelNode.init(
        "mlx_elem_load1_" ++ dt.suffix(),
        .{
            .role = .source_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .element,
            .supported_tiles = &graphs.TILE_1x64x16,
            .type_pairs = &.{.{ .in = vt, .out = vt }},
            .width_ratio = graphs.RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "x_in", .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            .needs_context = CTX_COL_ONLY,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = "MlxElemLoad1" ++ dt.cppSuffix(),
            .cpp_header = "fusion/mlx_compiled_hooks.qkh.hpp",
        },
        refLoad,
        METAL_ONLY_BACKEND,
        null,
        next_node,
    );
}

fn makeMulBNode(comptime dt: mlx_ref.FloatDTypeTag) tree.KernelNode {
    const vt = vtFor(dt);
    return tree.KernelNode.init(
        "mlx_mul_b_" ++ dt.suffix(),
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .element,
            .supported_tiles = &graphs.TILE_1x64x16,
            .type_pairs = &.{.{ .in = vt, .out = vt }},
            .width_ratio = graphs.RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "b_in", .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            .needs_context = CTX_K_ONLY,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = "MlxMulB" ++ dt.cppSuffix() ++ "Hook",
            .cpp_header = "fusion/mlx_compiled_hooks.qkh.hpp",
        },
        refAct,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

const mul_b_bf16 = makeMulBNode(.bf16);
const mul_b_f16 = makeMulBNode(.f16);
const mul_b_f32 = makeMulBNode(.f32);

fn mulBPtr(comptime dt: mlx_ref.FloatDTypeTag) *const tree.KernelNode {
    return switch (dt) {
        .bf16 => &mul_b_bf16,
        .f16 => &mul_b_f16,
        .f32 => &mul_b_f32,
    };
}

fn sameTypeSlot(comptime vt: c.ValueType) c.SlotContract {
    return .{
        .accepted_granularity = .element,
        .accepted_tiles = &graphs.TILE_1x64x16,
        .accepted_type_pairs = &.{.{ .in = vt, .out = vt }},
        .accepted_width_ratio = graphs.RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = SLOT_CONSTRAINTS,
        .supports_load_before_prologue = false,
    };
}

fn makeUnaryGraph(
    comptime chain: mlx_ref.UnaryChain,
    comptime variant: mlx_ref.ContigVariant,
    comptime dt: mlx_ref.FloatDTypeTag,
) tree.Graph {
    const vt = vtFor(dt);
    const act_node = comptime tree.KernelNode.init(
        "mlx_u1_act_" ++ chain.id ++ "_" ++ dt.suffix(),
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .element,
            .supported_tiles = &graphs.TILE_1x64x16,
            .type_pairs = &.{.{ .in = vt, .out = vt }},
            .width_ratio = graphs.RATIO_1_1,
            .output_transform = .none,
            .operands = &.{},
            .needs_context = CTX_EMPTY,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = "Mlx" ++ chain.cpp_name ++ dt.cppSuffix() ++ "Hook",
            .cpp_header = "fusion/mlx_compiled_hooks.qkh.hpp",
        },
        refAct,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    const load_node = comptime makeLoad1Node(dt, &act_node);
    const slot_contract = comptime sameTypeSlot(vt);
    return .{
        .single = .{
            .map = tree.MapCore.init(
                mlx_ref.unaryContigGraphId(chain, variant, dt),
                coreContract(variant, vt, vt),
                ROOT_CONSTRAINTS,
                refCore,
                METAL_ONLY_BACKEND,
                .{ .in = &load_node, .store = storePtr(dt) },
                .{ .in = slot_contract, .store = slot_contract },
            ),
        },
    };
}

fn makeBinaryGatedGraph(
    comptime chain: mlx_ref.BinaryGatedChain,
    comptime variant: mlx_ref.ContigVariant,
    comptime dt: mlx_ref.FloatDTypeTag,
) tree.Graph {
    const vt = vtFor(dt);
    const act_node = comptime tree.KernelNode.init(
        "mlx_b2_act_" ++ chain.id ++ "_" ++ dt.suffix(),
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .element,
            .supported_tiles = &graphs.TILE_1x64x16,
            .type_pairs = &.{.{ .in = vt, .out = vt }},
            .width_ratio = graphs.RATIO_1_1,
            .output_transform = .none,
            .operands = &.{},
            .needs_context = CTX_EMPTY,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = "Mlx" ++ chain.act_cpp_name ++ dt.cppSuffix() ++ "Hook",
            .cpp_header = "fusion/mlx_compiled_hooks.qkh.hpp",
        },
        refAct,
        METAL_ONLY_BACKEND,
        null,
        mulBPtr(dt),
    );
    const load_node = comptime makeLoad1Node(dt, &act_node);
    const slot_contract = comptime sameTypeSlot(vt);
    return .{
        .single = .{
            .map = tree.MapCore.init(
                mlx_ref.binaryContigGraphId(chain.id, variant, dt),
                coreContract(variant, vt, vt),
                ROOT_CONSTRAINTS,
                refCore,
                METAL_ONLY_BACKEND,
                .{ .in = &load_node, .store = storePtr(dt) },
                .{ .in = slot_contract, .store = slot_contract },
            ),
        },
    };
}

fn makeSwigluF32Graph(
    comptime variant: mlx_ref.ContigVariant,
    comptime dt: mlx_ref.FloatDTypeTag,
) tree.Graph {
    const vt = vtFor(dt);
    const cast_from_f32 = comptime tree.KernelNode.init(
        "mlx_cast_from_f32_" ++ dt.suffix(),
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .element,
            .supported_tiles = &graphs.TILE_1x64x16,
            .type_pairs = &.{.{ .in = VT_F32, .out = vt }},
            .width_ratio = graphs.RATIO_1_1,
            .output_transform = .none,
            .operands = &.{},
            .needs_context = CTX_EMPTY,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = "MlxCastFromF32" ++ dt.cppSuffix() ++ "Hook",
            .cpp_header = "fusion/mlx_compiled_hooks.qkh.hpp",
        },
        refAct,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    const mul_b_f32_cast = comptime tree.KernelNode.init(
        "mlx_mul_b_cast_f32_" ++ dt.suffix(),
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .element,
            .supported_tiles = &graphs.TILE_1x64x16,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
            .width_ratio = graphs.RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "b_in", .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            .needs_context = CTX_K_ONLY,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = "MlxMulBCastF32" ++ dt.cppSuffix() ++ "Hook",
            .cpp_header = "fusion/mlx_compiled_hooks.qkh.hpp",
        },
        refAct,
        METAL_ONLY_BACKEND,
        null,
        &cast_from_f32,
    );
    const silu_f32 = comptime tree.KernelNode.init(
        "mlx_silu_f32_mid",
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .element,
            .supported_tiles = &graphs.TILE_1x64x16,
            .type_pairs = &.{.{ .in = VT_F32, .out = VT_F32 }},
            .width_ratio = graphs.RATIO_1_1,
            .output_transform = .none,
            .operands = &.{},
            .needs_context = CTX_EMPTY,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = "MlxSiluF32Hook",
            .cpp_header = "fusion/mlx_compiled_hooks.qkh.hpp",
        },
        refAct,
        METAL_ONLY_BACKEND,
        null,
        &mul_b_f32_cast,
    );
    const cast_to_f32 = comptime tree.KernelNode.init(
        "mlx_cast_to_f32_" ++ dt.suffix(),
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .element,
            .supported_tiles = &graphs.TILE_1x64x16,
            .type_pairs = &.{.{ .in = vt, .out = VT_F32 }},
            .width_ratio = graphs.RATIO_1_1,
            .output_transform = .none,
            .operands = &.{},
            .needs_context = CTX_EMPTY,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = "MlxCastToF32" ++ dt.cppSuffix() ++ "Hook",
            .cpp_header = "fusion/mlx_compiled_hooks.qkh.hpp",
        },
        refAct,
        METAL_ONLY_BACKEND,
        null,
        &silu_f32,
    );
    const load_node = comptime makeLoad1Node(dt, &cast_to_f32);
    const in_slot: c.SlotContract = .{
        .accepted_granularity = .element,
        .accepted_tiles = &graphs.TILE_1x64x16,
        .accepted_type_pairs = &.{
            .{ .in = vt, .out = vt },
            .{ .in = vt, .out = VT_F32 },
            .{ .in = VT_F32, .out = VT_F32 },
            .{ .in = VT_F32, .out = vt },
        },
        .accepted_width_ratio = graphs.RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = SLOT_CONSTRAINTS,
        .supports_load_before_prologue = false,
    };
    const out_slot = comptime sameTypeSlot(vt);
    return .{
        .single = .{
            .map = tree.MapCore.init(
                mlx_ref.binaryContigGraphId("swiglu_f32", variant, dt),
                coreContract(variant, vt, vt),
                ROOT_CONSTRAINTS,
                refCore,
                METAL_ONLY_BACKEND,
                .{ .in = &load_node, .store = storePtr(dt) },
                .{ .in = in_slot, .store = out_slot },
            ),
        },
    };
}

fn makeSwigluOaiGraph(
    comptime variant: mlx_ref.ContigVariant,
    comptime dt: mlx_ref.FloatDTypeTag,
) tree.Graph {
    const vt = vtFor(dt);
    const oai_node = comptime tree.KernelNode.init(
        "mlx_swiglu_oai_" ++ dt.suffix(),
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .element,
            .supported_tiles = &graphs.TILE_1x64x16,
            .type_pairs = &.{.{ .in = vt, .out = vt }},
            .width_ratio = graphs.RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "b_in", .spec = .{ .buffer_ro = .{ .value_type = vt, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "alpha_bits", .spec = .scalar_u32, .required = true },
                .{ .name = "limit_bits", .spec = .scalar_u32, .required = true },
                .{ .name = "neg_limit_bits", .spec = .scalar_u32, .required = true },
            },
            .needs_context = CTX_K_ONLY,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = "MlxSwigluOai" ++ dt.cppSuffix() ++ "Hook",
            .cpp_header = "fusion/mlx_compiled_hooks.qkh.hpp",
        },
        refAct,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    const load_node = comptime makeLoad1Node(dt, &oai_node);
    const slot_contract = comptime sameTypeSlot(vt);
    return .{
        .single = .{
            .map = tree.MapCore.init(
                mlx_ref.binaryContigGraphId("swiglu_oai", variant, dt),
                coreContract(variant, vt, vt),
                ROOT_CONSTRAINTS,
                refCore,
                METAL_ONLY_BACKEND,
                .{ .in = &load_node, .store = storePtr(dt) },
                .{ .in = slot_contract, .store = slot_contract },
            ),
        },
    };
}

fn makeGdnGLoadNode(comptime pair: mlx_ref.GdnDTypePair) tree.KernelNode {
    const a_vt = vtFor(pair.a_dt);
    const alog_vt = vtFor(pair.a_log_dt);
    return tree.KernelNode.init(
        "mlx_gdn_g_load_" ++ pair.suffix(),
        .{
            .role = .dual_loader,
            .in_arity = 0,
            .out_arity = 1,
            .granularity = .element,
            .supported_tiles = &graphs.TILE_1x64x16,
            .type_pairs = &.{.{ .in = a_vt, .out = VT_F32 }},
            .width_ratio = graphs.RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "a_log", .spec = .{ .buffer_ro = .{ .value_type = alog_vt, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "a_in", .spec = .{ .buffer_ro = .{ .value_type = a_vt, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "dt_bias", .spec = .{ .buffer_ro = .{ .value_type = a_vt, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "heads", .spec = .scalar_u32, .required = true },
            },
            .needs_context = CTX_COL_ONLY,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = "MlxGdnGLoad" ++ pair.cppSuffix(),
            .cpp_header = "fusion/mlx_compiled_hooks.qkh.hpp",
        },
        refLoad,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
}

fn makeGdnGGraph(comptime pair: mlx_ref.GdnDTypePair) tree.Graph {
    const a_vt = vtFor(pair.a_dt);
    const load_node = comptime makeGdnGLoadNode(pair);
    const in_slot: c.SlotContract = .{
        .accepted_granularity = .element,
        .accepted_tiles = &graphs.TILE_1x64x16,
        .accepted_type_pairs = &.{.{ .in = a_vt, .out = VT_F32 }},
        .accepted_width_ratio = graphs.RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = SLOT_CONSTRAINTS,
        .supports_load_before_prologue = false,
    };
    const out_slot = comptime sameTypeSlot(VT_F32);
    return .{
        .single = .{
            .map = tree.MapCore.init(
                mlx_ref.gdnGGraphId(pair),
                coreContract(.v, VT_F32, VT_F32),
                ROOT_CONSTRAINTS,
                refCore,
                METAL_ONLY_BACKEND,
                .{ .in = &load_node, .store = &store_f32 },
                .{ .in = in_slot, .store = out_slot },
            ),
        },
    };
}

fn makeGdnGBetaGraph(comptime pair: mlx_ref.GdnDTypePair) tree.Graph {
    const a_vt = vtFor(pair.a_dt);
    const load_node = comptime makeGdnGLoadNode(pair);
    const beta_store = comptime tree.KernelNode.init(
        "mlx_gdn_beta_store_" ++ pair.a_dt.suffix(),
        .{
            .role = .hook_epilogue,
            .in_arity = 1,
            .out_arity = 1,
            .granularity = .element,
            .supported_tiles = &graphs.TILE_1x64x16,
            .type_pairs = &.{.{ .in = VT_F32, .out = a_vt }},
            .width_ratio = graphs.RATIO_1_1,
            .output_transform = .none,
            .operands = &.{
                .{ .name = "b_in", .spec = .{ .buffer_ro = .{ .value_type = a_vt, .addr_space = .device_global, .index_domain = .element } }, .required = true },
                .{ .name = "beta_out", .spec = .{ .buffer_wo = .{ .value_type = a_vt, .addr_space = .device_global, .index_domain = .element } }, .required = true },
            },
            .needs_context = CTX_ROW_COL,
            .load_schedule = .default,
            .block_m = 1,
            .block_k = 1,
            .cpp_symbol = "MlxGdnBetaStore" ++ pair.a_dt.cppSuffix(),
            .cpp_header = "fusion/mlx_compiled_hooks.qkh.hpp",
        },
        refStore,
        METAL_ONLY_BACKEND,
        null,
        null,
    );
    const g_store_with_beta = comptime tree.KernelNode.init(
        "mlx_elem_store1_f32",
        store_f32.contract,
        refStore,
        METAL_ONLY_BACKEND,
        null,
        &beta_store,
    );
    const in_slot: c.SlotContract = .{
        .accepted_granularity = .element,
        .accepted_tiles = &graphs.TILE_1x64x16,
        .accepted_type_pairs = &.{.{ .in = a_vt, .out = VT_F32 }},
        .accepted_width_ratio = graphs.RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = SLOT_CONSTRAINTS,
        .supports_load_before_prologue = false,
    };
    const out_slot: c.SlotContract = .{
        .accepted_granularity = .element,
        .accepted_tiles = &graphs.TILE_1x64x16,
        .accepted_type_pairs = if (pair.a_dt == .f32)
            &.{.{ .in = VT_F32, .out = VT_F32 }}
        else
            &.{
                .{ .in = VT_F32, .out = VT_F32 },
                .{ .in = VT_F32, .out = a_vt },
            },
        .accepted_width_ratio = graphs.RATIO_1_1,
        .accepted_transforms = c.TransformSet.only_none,
        .available_context = FULL_CONTEXT,
        .operand_constraints = SLOT_CONSTRAINTS,
        .supports_load_before_prologue = false,
    };
    return .{
        .single = .{
            .map = tree.MapCore.init(
                mlx_ref.gdnGBetaGraphId(pair),
                coreContract(.v, VT_F32, VT_F32),
                ROOT_CONSTRAINTS,
                refCore,
                METAL_ONLY_BACKEND,
                .{ .in = &load_node, .store = &g_store_with_beta },
                .{ .in = in_slot, .store = out_slot },
            ),
        },
    };
}

pub const graph_mlx_gdn_g_bf16_bf16 = makeGdnGGraph(mlx_ref.GDN_DTYPE_PAIRS[0]);
pub const graph_mlx_gdn_g_beta_bf16_bf16 = makeGdnGBetaGraph(mlx_ref.GDN_DTYPE_PAIRS[0]);
pub const graph_mlx_u1_silu_v_bf16 = makeUnaryGraph(mlx_ref.UNARY_CHAINS[0], .v, .bf16);
pub const graph_mlx_b2_swiglu_vv_bf16 = makeBinaryGatedGraph(mlx_ref.BINARY_GATED_CHAINS[0], .v, .bf16);
pub const graph_mlx_b2_swiglu_oai_vv_bf16 = makeSwigluOaiGraph(.v, .bf16);

pub const UnaryContigParams = params.HostParamsType(graph_mlx_u1_silu_v_bf16.single);
pub const BinaryContigParams = params.HostParamsType(graph_mlx_b2_swiglu_vv_bf16.single);
pub const SwigluOaiContigParams = params.HostParamsType(graph_mlx_b2_swiglu_oai_vv_bf16.single);
pub const GdnGParams = params.HostParamsType(graph_mlx_gdn_g_bf16_bf16.single);

pub const MATRIX: [mlx_ref.TABLE_LEN]graphs.AotMatrixEntry = blk: {
    @setEvalBranchQuota(1_000_000);
    var out: [mlx_ref.TABLE_LEN]graphs.AotMatrixEntry = undefined;
    var idx: usize = 0;

    for (mlx_ref.GDN_DTYPE_PAIRS) |pair| {
        out[idx] = .{
            .graph = makeGdnGGraph(pair),
            .math_order = .mlx,
            .backend = .metal,
            .group = .mlx_abi,
        };
        idx += 1;
    }
    for (mlx_ref.GDN_DTYPE_PAIRS) |pair| {
        out[idx] = .{
            .graph = makeGdnGBetaGraph(pair),
            .math_order = .mlx,
            .backend = .metal,
            .group = .mlx_abi,
        };
        idx += 1;
    }
    for (mlx_ref.BINARY_GATED_CHAINS) |chain| {
        for (mlx_ref.CONTIG_VARIANTS) |variant| {
            for (mlx_ref.FLOAT_DTYPES) |dt| {
                out[idx] = .{
                    .graph = makeBinaryGatedGraph(chain, variant, dt),
                    .math_order = .mlx,
                    .backend = .metal,
                    .group = .mlx_abi,
                };
                idx += 1;
            }
        }
    }
    for (mlx_ref.CONTIG_VARIANTS) |variant| {
        for (mlx_ref.HALF_DTYPES) |dt| {
            out[idx] = .{
                .graph = makeSwigluF32Graph(variant, dt),
                .math_order = .mlx,
                .backend = .metal,
                .group = .mlx_abi,
            };
            idx += 1;
        }
    }
    for (mlx_ref.CONTIG_VARIANTS) |variant| {
        for (mlx_ref.FLOAT_DTYPES) |dt| {
            out[idx] = .{
                .graph = makeSwigluOaiGraph(variant, dt),
                .math_order = .mlx,
                .backend = .metal,
                .group = .mlx_abi,
            };
            idx += 1;
        }
    }
    for (mlx_ref.UNARY_CHAINS) |chain| {
        for (mlx_ref.CONTIG_VARIANTS) |variant| {
            for (mlx_ref.FLOAT_DTYPES) |dt| {
                out[idx] = .{
                    .graph = makeUnaryGraph(chain, variant, dt),
                    .math_order = .mlx,
                    .backend = .metal,
                    .group = .mlx_abi,
                };
                idx += 1;
            }
        }
    }
    if (idx != mlx_ref.TABLE_LEN) @compileError("mlx_compiled_graphs.MATRIX length mismatch");
    break :blk out;
};
