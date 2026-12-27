// SPDX-License-Identifier: Apache-2.0
//! Comptime KernelGroup binary tree, named multi-input core slots, single `walk(root, Visitor)`
//! traversal owner, 6-rule edge validator, per-backend availability intersection, and composed
//! CPU composition-order runner (`quickgroup-fusion`, FUS-1, #221/#223/#249).
//!
//! Phase 1 scope:
//! - Unary binary `KernelNode` (`prologue` / `epilogue`) + named core slots (`GemvCore`,
//!   `MapCore`, `RopeCore`). `Horizontal` and `TwoStage` composites live in FUS-4.
//! - Rules 1-5 + Rule 6 (`load_schedule` & `.mlx` structural refusal). Cross-lane and
//!   tail-safety rules return once G-AIR computes those facts from compiled AIR.

const std = @import("std");
const c = @import("contract.zig");
const mlx_references = @import("mlx_references.zig");

/// Runtime execution context passed through composed `cpu_ref` composition-order runners.
pub const CpuRefContext = struct {
    trace: ?*std.ArrayList([]const u8),
    allocator: ?std.mem.Allocator,
    values: []f32,
    aux: []const f32,
    weights: []const f32,
    rows: usize,
    cols: usize,
    math_order: c.MathOrder,

    pub fn record(self: *CpuRefContext, node_id: []const u8) !void {
        if (self.trace) |t| {
            const alloc = self.allocator orelse return error.MissingAllocator;
            try t.append(alloc, node_id);
        }
    }
};

pub const CpuRefFn = *const fn (ctx: *CpuRefContext) anyerror!void;

/// Unary / chainable compile-time binary tree node. Zero default values.
pub const KernelNode = struct {
    id: []const u8,
    contract: c.NodeContract,
    cpu_ref: CpuRefFn,
    impls: c.BackendImpls,
    prologue: ?*const KernelNode,
    epilogue: ?*const KernelNode,

    pub fn init(
        id: []const u8,
        contract: c.NodeContract,
        cpu_ref: CpuRefFn,
        impls: c.BackendImpls,
        pro: ?*const KernelNode,
        epi: ?*const KernelNode,
    ) KernelNode {
        return .{
            .id = id,
            .contract = contract,
            .cpu_ref = cpu_ref,
            .impls = impls,
            .prologue = pro,
            .epilogue = epi,
        };
    }
};

/// Named slots on a GEMV/Matmul core (zero positional swapping, zero defaults).
/// `.store` is required (uniform with `MapSlots`), owning the output buffer conversion.
/// Field order matches deterministic pre-core -> post-core traversal order.
pub const GemvSlots = struct {
    act_prepass: ?*const KernelNode,
    act: ?*const KernelNode,
    weight: *const KernelNode,
    k_fold: ?*const KernelNode,
    store: *const KernelNode,
};

pub const GemvSlotContracts = struct {
    act_prepass: c.SlotContract,
    act: c.SlotContract,
    weight: c.SlotContract,
    k_fold: c.SlotContract,
    store: c.SlotContract,
};

/// Optional pre-core coordinate/offset transform slots on a GEMV/Matmul core (zero defaults).
/// Orthogonal to value loaders: each `index_map` hook maps coordinates to a `u32`/`i32` index/offset.
pub const GemvIndexSlots = struct {
    lhs_index: ?*const KernelNode,
    rhs_index: ?*const KernelNode,

    pub const none: GemvIndexSlots = .{
        .lhs_index = null,
        .rhs_index = null,
    };
};

pub const GemvIndexSlotContracts = struct {
    lhs_index: c.SlotContract,
    rhs_index: c.SlotContract,

    pub const default_contracts: GemvIndexSlotContracts = .{
        .lhs_index = DEFAULT_INDEX_SLOT_CONTRACT,
        .rhs_index = DEFAULT_INDEX_SLOT_CONTRACT,
    };
};

const INDEX_SLOT_DTYPES = [_]c.DType{ .uint8, .int8, .uint16, .int16, .uint32, .int32, .uint64, .int64, .float32, .bfloat16 };
const INDEX_SLOT_TILES = [_]c.TileShape{
    .{ .m = 1, .n = 64, .k = 16 },
    .{ .m = 16, .n = 16, .k = 16 },
    .{ .m = 64, .n = 64, .k = 32 },
    .{ .m = 64, .n = 64, .k = 64 },
    .{ .m = 64, .n = 128, .k = 64 },
    .{ .m = 128, .n = 64, .k = 64 },
    .{ .m = 128, .n = 128, .k = 64 },
};
const INDEX_SLOT_TYPE_PAIRS = [_]c.TypePair{
    .{ .in = .{ .dtype = .uint32 }, .out = .{ .dtype = .uint32 } },
    .{ .in = .{ .dtype = .int32 }, .out = .{ .dtype = .int32 } },
    .{ .in = .{ .dtype = .uint32 }, .out = .{ .dtype = .int32 } },
    .{ .in = .{ .dtype = .int32 }, .out = .{ .dtype = .uint32 } },
};

pub const DEFAULT_INDEX_SLOT_CONTRACT: c.SlotContract = .{
    .accepted_granularity = .element,
    .accepted_tiles = &INDEX_SLOT_TILES,
    .accepted_type_pairs = &INDEX_SLOT_TYPE_PAIRS,
    .accepted_width_ratio = .{ .in_width = 1, .out_width = 1 },
    .accepted_transforms = c.TransformSet.only_none,
    .available_context = .{
        .row_idx = true,
        .col_idx = true,
        .k_idx = true,
        .batch_idx = true,
        .group_idx = true,
        .lane_idx = true,
        .warp_idx = true,
        .row_len = true,
        .head_idx = true,
    },
    .operand_constraints = .{
        .allowed_value_types = .{ .dtypes = &INDEX_SLOT_DTYPES, .quants = &.{} },
        .allowed_addr_spaces = .{ .device_global = true, .constant = true, .threadgroup = false },
        .allowed_index_domains = .{
            .element = true,
            .row = true,
            .col = true,
            .block = true,
            .group = true,
            .tile = true,
            .flat_param = true,
            .indexed_list = true,
            .mask = true,
            .stencil_state = false,
        },
        .max_buffers = 4,
    },
    .supports_load_before_prologue = false,
};

/// Explicit slot-consumption mask declared by a `GemvCore` or `MatmulCore` (zero defaults).
/// `validateGraph` refuses any populated slot whose bit is `false`, preventing cores from
/// silently ignoring attached hooks or store prologue/epilogue chains.
pub const GemvConsumedSlots = struct {
    act_prepass: bool,
    act: bool,
    k_fold: bool,
    store_chain: bool,
    lhs_index: bool,
    rhs_index: bool,

    pub const standard: GemvConsumedSlots = .{
        .act_prepass = true,
        .act = true,
        .k_fold = true,
        .store_chain = true,
        .lhs_index = false,
        .rhs_index = false,
    };

    pub const direct_matmul: GemvConsumedSlots = .{
        .act_prepass = false,
        .act = true,
        .k_fold = false,
        .store_chain = false,
        .lhs_index = false,
        .rhs_index = false,
    };
};

/// Explicit slot-consumption mask declared by a `MapCore` (zero defaults).
pub const MapConsumedSlots = struct {
    store_chain: bool,
    src_index: bool,
    dst_index: bool,

    pub const standard: MapConsumedSlots = .{
        .store_chain = true,
        .src_index = false,
        .dst_index = false,
    };
};

pub const GemvCore = struct {
    id: []const u8,
    contract: c.NodeContract,
    operand_constraints: c.OperandConstraints,
    smem_bytes: u32,
    metal_attrs: c.MetalAttrProfile,
    metal_std: c.MetalStd,
    fn_const_params: []const []const u8,
    consumed_slots: GemvConsumedSlots,
    cpu_ref: CpuRefFn,
    impls: c.BackendImpls,
    index_slots: GemvIndexSlots,
    index_slot_contracts: GemvIndexSlotContracts,
    slots: GemvSlots,
    slot_contracts: GemvSlotContracts,

    pub fn init(
        id: []const u8,
        contract: c.NodeContract,
        operand_constraints: c.OperandConstraints,
        cpu_ref: CpuRefFn,
        impls: c.BackendImpls,
        gemv_slots: GemvSlots,
        gemv_slot_contracts: GemvSlotContracts,
    ) GemvCore {
        return .{
            .id = id,
            .contract = contract,
            .operand_constraints = operand_constraints,
            .smem_bytes = 0,
            .metal_attrs = .full,
            .metal_std = .metal3_2,
            .fn_const_params = &.{},
            .consumed_slots = GemvConsumedSlots.standard,
            .cpu_ref = cpu_ref,
            .impls = impls,
            .index_slots = GemvIndexSlots.none,
            .index_slot_contracts = GemvIndexSlotContracts.default_contracts,
            .slots = gemv_slots,
            .slot_contracts = gemv_slot_contracts,
        };
    }

    pub fn initWithSmem(
        id: []const u8,
        contract: c.NodeContract,
        operand_constraints: c.OperandConstraints,
        smem_bytes: u32,
        metal_std: c.MetalStd,
        consumed_slots: GemvConsumedSlots,
        cpu_ref: CpuRefFn,
        impls: c.BackendImpls,
        gemv_slots: GemvSlots,
        gemv_slot_contracts: GemvSlotContracts,
    ) GemvCore {
        return .{
            .id = id,
            .contract = contract,
            .operand_constraints = operand_constraints,
            .smem_bytes = smem_bytes,
            .metal_attrs = .full,
            .metal_std = metal_std,
            .fn_const_params = &.{},
            .consumed_slots = consumed_slots,
            .cpu_ref = cpu_ref,
            .impls = impls,
            .index_slots = GemvIndexSlots.none,
            .index_slot_contracts = GemvIndexSlotContracts.default_contracts,
            .slots = gemv_slots,
            .slot_contracts = gemv_slot_contracts,
        };
    }

    pub fn initWithIndex(
        id: []const u8,
        contract: c.NodeContract,
        operand_constraints: c.OperandConstraints,
        metal_std: c.MetalStd,
        consumed_slots: GemvConsumedSlots,
        cpu_ref: CpuRefFn,
        impls: c.BackendImpls,
        index_slots: GemvIndexSlots,
        index_slot_contracts: GemvIndexSlotContracts,
        gemv_slots: GemvSlots,
        gemv_slot_contracts: GemvSlotContracts,
    ) GemvCore {
        return .{
            .id = id,
            .contract = contract,
            .operand_constraints = operand_constraints,
            .smem_bytes = 0,
            .metal_attrs = .full,
            .metal_std = metal_std,
            .fn_const_params = &.{},
            .consumed_slots = consumed_slots,
            .cpu_ref = cpu_ref,
            .impls = impls,
            .index_slots = index_slots,
            .index_slot_contracts = index_slot_contracts,
            .slots = gemv_slots,
            .slot_contracts = gemv_slot_contracts,
        };
    }

    pub fn withMetalAttrs(self: GemvCore, attrs: c.MetalAttrProfile) GemvCore {
        var copy = self;
        copy.metal_attrs = attrs;
        return copy;
    }

    pub fn withFnConstParams(self: GemvCore, fields: []const []const u8) GemvCore {
        var copy = self;
        copy.fn_const_params = fields;
        return copy;
    }
};

/// Optional pre-core coordinate/offset transform slots on a Map core (zero defaults).
pub const MapIndexSlots = struct {
    src_index: ?*const KernelNode,
    dst_index: ?*const KernelNode,

    pub const none: MapIndexSlots = .{
        .src_index = null,
        .dst_index = null,
    };
};

pub const MapIndexSlotContracts = struct {
    src_index: c.SlotContract,
    dst_index: c.SlotContract,

    pub const default_contracts: MapIndexSlotContracts = .{
        .src_index = DEFAULT_INDEX_SLOT_CONTRACT,
        .dst_index = DEFAULT_INDEX_SLOT_CONTRACT,
    };
};

/// Named slots on a Map core (standalone decode = `MapCore{ .in = LoaderTree, .store = Store }`).
pub const MapSlots = struct {
    in: *const KernelNode,
    store: *const KernelNode,
};

pub const MapSlotContracts = struct {
    in: c.SlotContract,
    store: c.SlotContract,
};

pub const MapCore = struct {
    id: []const u8,
    contract: c.NodeContract,
    operand_constraints: c.OperandConstraints,
    smem_bytes: u32,
    smem_decls: []const c.SmemArrayDecl,
    metal_attrs: c.MetalAttrProfile,
    metal_std: c.MetalStd,
    fn_const_params: []const []const u8,
    consumed_slots: MapConsumedSlots,
    cpu_ref: CpuRefFn,
    impls: c.BackendImpls,
    index_slots: MapIndexSlots,
    index_slot_contracts: MapIndexSlotContracts,
    slots: MapSlots,
    slot_contracts: MapSlotContracts,

    pub fn init(
        id: []const u8,
        contract: c.NodeContract,
        operand_constraints: c.OperandConstraints,
        cpu_ref: CpuRefFn,
        impls: c.BackendImpls,
        map_slots: MapSlots,
        map_slot_contracts: MapSlotContracts,
    ) MapCore {
        return .{
            .id = id,
            .contract = contract,
            .operand_constraints = operand_constraints,
            .smem_bytes = 0,
            .smem_decls = &.{},
            .metal_attrs = .full,
            .metal_std = .metal3_2,
            .fn_const_params = &.{},
            .consumed_slots = MapConsumedSlots.standard,
            .cpu_ref = cpu_ref,
            .impls = impls,
            .index_slots = MapIndexSlots.none,
            .index_slot_contracts = MapIndexSlotContracts.default_contracts,
            .slots = map_slots,
            .slot_contracts = map_slot_contracts,
        };
    }

    pub fn initMinimalMetal(
        id: []const u8,
        contract: c.NodeContract,
        operand_constraints: c.OperandConstraints,
        smem_bytes: u32,
        cpu_ref: CpuRefFn,
        impls: c.BackendImpls,
        map_slots: MapSlots,
        map_slot_contracts: MapSlotContracts,
    ) MapCore {
        return .{
            .id = id,
            .contract = contract,
            .operand_constraints = operand_constraints,
            .smem_bytes = smem_bytes,
            .smem_decls = &.{},
            .metal_attrs = .minimal,
            .metal_std = .metal3_2,
            .fn_const_params = &.{},
            .consumed_slots = MapConsumedSlots.standard,
            .cpu_ref = cpu_ref,
            .impls = impls,
            .index_slots = MapIndexSlots.none,
            .index_slot_contracts = MapIndexSlotContracts.default_contracts,
            .slots = map_slots,
            .slot_contracts = map_slot_contracts,
        };
    }

    pub fn initTypedSmem(
        id: []const u8,
        contract: c.NodeContract,
        operand_constraints: c.OperandConstraints,
        smem_decls: []const c.SmemArrayDecl,
        metal_attrs: c.MetalAttrProfile,
        cpu_ref: CpuRefFn,
        impls: c.BackendImpls,
        map_slots: MapSlots,
        map_slot_contracts: MapSlotContracts,
    ) MapCore {
        return .{
            .id = id,
            .contract = contract,
            .operand_constraints = operand_constraints,
            .smem_bytes = 0,
            .smem_decls = smem_decls,
            .metal_attrs = metal_attrs,
            .metal_std = .metal3_2,
            .fn_const_params = &.{},
            .consumed_slots = MapConsumedSlots.standard,
            .cpu_ref = cpu_ref,
            .impls = impls,
            .index_slots = MapIndexSlots.none,
            .index_slot_contracts = MapIndexSlotContracts.default_contracts,
            .slots = map_slots,
            .slot_contracts = map_slot_contracts,
        };
    }

    pub fn initMetal4(
        id: []const u8,
        contract: c.NodeContract,
        operand_constraints: c.OperandConstraints,
        smem_bytes: u32,
        smem_decls: []const c.SmemArrayDecl,
        metal_attrs: c.MetalAttrProfile,
        cpu_ref: CpuRefFn,
        impls: c.BackendImpls,
        map_slots: MapSlots,
        map_slot_contracts: MapSlotContracts,
    ) MapCore {
        return .{
            .id = id,
            .contract = contract,
            .operand_constraints = operand_constraints,
            .smem_bytes = smem_bytes,
            .smem_decls = smem_decls,
            .metal_attrs = metal_attrs,
            .metal_std = .metal4_0,
            .fn_const_params = &.{},
            .consumed_slots = MapConsumedSlots.standard,
            .cpu_ref = cpu_ref,
            .impls = impls,
            .index_slots = MapIndexSlots.none,
            .index_slot_contracts = MapIndexSlotContracts.default_contracts,
            .slots = map_slots,
            .slot_contracts = map_slot_contracts,
        };
    }

    pub fn initWithIndex(
        id: []const u8,
        contract: c.NodeContract,
        operand_constraints: c.OperandConstraints,
        smem_bytes: u32,
        smem_decls: []const c.SmemArrayDecl,
        metal_attrs: c.MetalAttrProfile,
        metal_std: c.MetalStd,
        consumed_slots: MapConsumedSlots,
        cpu_ref: CpuRefFn,
        impls: c.BackendImpls,
        index_slots: MapIndexSlots,
        index_slot_contracts: MapIndexSlotContracts,
        map_slots: MapSlots,
        map_slot_contracts: MapSlotContracts,
    ) MapCore {
        return .{
            .id = id,
            .contract = contract,
            .operand_constraints = operand_constraints,
            .smem_bytes = smem_bytes,
            .smem_decls = smem_decls,
            .metal_attrs = metal_attrs,
            .metal_std = metal_std,
            .fn_const_params = &.{},
            .consumed_slots = consumed_slots,
            .cpu_ref = cpu_ref,
            .impls = impls,
            .index_slots = index_slots,
            .index_slot_contracts = index_slot_contracts,
            .slots = map_slots,
            .slot_contracts = map_slot_contracts,
        };
    }

    pub fn withFnConstParams(self: MapCore, fields: []const []const u8) MapCore {
        var copy = self;
        copy.fn_const_params = fields;
        return copy;
    }
};

/// Named slots on a RoPE core (e.g. `RoPE(.epilogue = AppendKV)`).
pub const RopeSlots = struct {
    epilogue: ?*const KernelNode,
};

pub const RopeSlotContracts = struct {
    epilogue: c.SlotContract,
};

pub const RopeCore = struct {
    id: []const u8,
    contract: c.NodeContract,
    operand_constraints: c.OperandConstraints,
    fn_const_params: []const []const u8,
    cpu_ref: CpuRefFn,
    impls: c.BackendImpls,
    slots: RopeSlots,
    slot_contracts: RopeSlotContracts,

    pub fn withFnConstParams(self: RopeCore, fields: []const []const u8) RopeCore {
        var copy = self;
        copy.fn_const_params = fields;
        return copy;
    }
};

/// Named slots on a 2D tile Matmul core (NAX MPP `matmul2d`, zero positional swapping, zero defaults).
/// Shares `GemvSlots` / `GemvSlotContracts` so `.act_prepass`, `.act`, `.weight`, `.k_fold`, `.store`
/// keep one canonical slot vocabulary.
pub const MatmulCore = struct {
    id: []const u8,
    contract: c.NodeContract,
    operand_constraints: c.OperandConstraints,
    tile_config: c.MatmulTileConfig,
    /// Optional explicit weight-slot output `ValueType` for mixed-precision matmul cores
    /// (e.g. W8A16 consuming `int8` weights with `bfloat16` activations). When `null`,
    /// `.weight` must output `core_tp.out` or `core_tp.in`.
    weight_value_type: ?c.ValueType,
    fn_const_params: []const []const u8,
    consumed_slots: GemvConsumedSlots,
    cpu_ref: CpuRefFn,
    impls: c.BackendImpls,
    index_slots: GemvIndexSlots,
    index_slot_contracts: GemvIndexSlotContracts,
    slots: GemvSlots,
    slot_contracts: GemvSlotContracts,

    pub fn init(
        id: []const u8,
        contract: c.NodeContract,
        operand_constraints: c.OperandConstraints,
        tile_config: c.MatmulTileConfig,
        weight_value_type: ?c.ValueType,
        cpu_ref: CpuRefFn,
        impls: c.BackendImpls,
        matmul_slots: GemvSlots,
        matmul_slot_contracts: GemvSlotContracts,
    ) MatmulCore {
        return .{
            .id = id,
            .contract = contract,
            .operand_constraints = operand_constraints,
            .tile_config = tile_config,
            .weight_value_type = weight_value_type,
            .fn_const_params = &.{},
            .consumed_slots = GemvConsumedSlots.standard,
            .cpu_ref = cpu_ref,
            .impls = impls,
            .index_slots = GemvIndexSlots.none,
            .index_slot_contracts = GemvIndexSlotContracts.default_contracts,
            .slots = matmul_slots,
            .slot_contracts = matmul_slot_contracts,
        };
    }

    pub fn initWithConsumed(
        id: []const u8,
        contract: c.NodeContract,
        operand_constraints: c.OperandConstraints,
        tile_config: c.MatmulTileConfig,
        weight_value_type: ?c.ValueType,
        consumed_slots: GemvConsumedSlots,
        cpu_ref: CpuRefFn,
        impls: c.BackendImpls,
        matmul_slots: GemvSlots,
        matmul_slot_contracts: GemvSlotContracts,
    ) MatmulCore {
        return .{
            .id = id,
            .contract = contract,
            .operand_constraints = operand_constraints,
            .tile_config = tile_config,
            .weight_value_type = weight_value_type,
            .fn_const_params = &.{},
            .consumed_slots = consumed_slots,
            .cpu_ref = cpu_ref,
            .impls = impls,
            .index_slots = GemvIndexSlots.none,
            .index_slot_contracts = GemvIndexSlotContracts.default_contracts,
            .slots = matmul_slots,
            .slot_contracts = matmul_slot_contracts,
        };
    }

    pub fn initWithIndex(
        id: []const u8,
        contract: c.NodeContract,
        operand_constraints: c.OperandConstraints,
        tile_config: c.MatmulTileConfig,
        weight_value_type: ?c.ValueType,
        consumed_slots: GemvConsumedSlots,
        cpu_ref: CpuRefFn,
        impls: c.BackendImpls,
        index_slots: GemvIndexSlots,
        index_slot_contracts: GemvIndexSlotContracts,
        matmul_slots: GemvSlots,
        matmul_slot_contracts: GemvSlotContracts,
    ) MatmulCore {
        return .{
            .id = id,
            .contract = contract,
            .operand_constraints = operand_constraints,
            .tile_config = tile_config,
            .weight_value_type = weight_value_type,
            .fn_const_params = &.{},
            .consumed_slots = consumed_slots,
            .cpu_ref = cpu_ref,
            .impls = impls,
            .index_slots = index_slots,
            .index_slot_contracts = index_slot_contracts,
            .slots = matmul_slots,
            .slot_contracts = matmul_slot_contracts,
        };
    }

    pub fn withFnConstParams(self: MatmulCore, fields: []const []const u8) MatmulCore {
        var copy = self;
        copy.fn_const_params = fields;
        return copy;
    }
};

pub const Root = union(enum) {
    gemv: GemvCore,
    map: MapCore,
    rope: RopeCore,
    matmul: MatmulCore,

    pub fn id(self: Root) []const u8 {
        return switch (self) {
            inline else => |core| core.id,
        };
    }

    pub fn contract(self: Root) c.NodeContract {
        return switch (self) {
            inline else => |core| core.contract,
        };
    }

    pub fn operandConstraints(self: Root) c.OperandConstraints {
        return switch (self) {
            inline else => |core| core.operand_constraints,
        };
    }

    pub fn impls(self: Root) c.BackendImpls {
        return switch (self) {
            inline else => |core| core.impls,
        };
    }

    pub fn cpuRef(self: Root) CpuRefFn {
        return switch (self) {
            inline else => |core| core.cpu_ref,
        };
    }

    pub fn weightValueType(self: Root) ?c.ValueType {
        return switch (self) {
            .matmul => |core| core.weight_value_type,
            .gemv, .map, .rope => null,
        };
    }

    pub fn fnConstParams(self: Root) []const []const u8 {
        return switch (self) {
            inline else => |core| core.fn_const_params,
        };
    }

    pub fn withFnConstParams(self: Root, fields: []const []const u8) Root {
        return switch (self) {
            .gemv => |core| .{ .gemv = core.withFnConstParams(fields) },
            .map => |core| .{ .map = core.withFnConstParams(fields) },
            .rope => |core| .{ .rope = core.withFnConstParams(fields) },
            .matmul => |core| .{ .matmul = core.withFnConstParams(fields) },
        };
    }
};

pub const RootTag = std.meta.Tag(Root);

pub const MAX_CHAIN_DEPTH: usize = 16;
pub const MAX_ROOT_SLOTS: usize = 16;
const MAX_GRAPH_TRACKED_ITEMS: usize = 128;

pub fn expectedCoreRole(core_tag: RootTag) c.NodeRole {
    return switch (core_tag) {
        .gemv => .core_gemv,
        .map => .core_map,
        .rope => .core_rope,
        .matmul => .core_matmul,
    };
}

pub fn expectedCoreInArity(core_tag: RootTag) u8 {
    return switch (core_tag) {
        .gemv => 2,
        .map => 1,
        .rope => 1,
        .matmul => 2,
    };
}

/// Single owner of slot identity: maps `(core_tag, slot_field_name)` -> `c.SlotKind`.
/// Adding a slot field without mapping it here is a Zig compile error (never fail-open).
pub fn slotKindForField(comptime core_tag: RootTag, comptime field_name: []const u8) c.SlotKind {
    return switch (core_tag) {
        .gemv, .matmul => if (std.mem.eql(u8, field_name, "lhs_index"))
            .lhs_index
        else if (std.mem.eql(u8, field_name, "rhs_index"))
            .rhs_index
        else if (std.mem.eql(u8, field_name, "act_prepass"))
            .act_prepass
        else if (std.mem.eql(u8, field_name, "act"))
            .act
        else if (std.mem.eql(u8, field_name, "weight"))
            .weight
        else if (std.mem.eql(u8, field_name, "k_fold"))
            .k_fold
        else if (std.mem.eql(u8, field_name, "store"))
            .store
        else
            @compileError("unmapped GemvSlots field: " ++ field_name),
        .map => if (std.mem.eql(u8, field_name, "src_index"))
            .src_index
        else if (std.mem.eql(u8, field_name, "dst_index"))
            .dst_index
        else if (std.mem.eql(u8, field_name, "in"))
            .map_in
        else if (std.mem.eql(u8, field_name, "store"))
            .store
        else
            @compileError("unmapped MapSlots field: " ++ field_name),
        .rope => if (std.mem.eql(u8, field_name, "epilogue"))
            .rope_epilogue
        else
            @compileError("unmapped RopeSlots field: " ++ field_name),
    };
}

// Comptime proof that every `Root` core's `index_slots`/`slots` and matching contract structs
// have identical fields, fit within `MAX_ROOT_SLOTS`, are ordered pre-core before post-core,
// and map through `slotKindForField`.
comptime {
    const root_fields = @typeInfo(Root).@"union";
    for (root_fields.field_names, root_fields.field_types) |tag_name, CoreT| {
        const tag = @field(RootTag, tag_name);
        const SlotsT = @FieldType(CoreT, "slots");
        const ContractsT = @FieldType(CoreT, "slot_contracts");
        const s_names = @typeInfo(SlotsT).@"struct".field_names;
        const c_names = @typeInfo(ContractsT).@"struct".field_names;
        if (s_names.len != c_names.len) {
            @compileError("slots and slot_contracts field count mismatch on " ++ tag_name);
        }
        var total_slots: usize = s_names.len;
        if (@hasField(CoreT, "index_slots")) {
            const IdxSlotsT = @FieldType(CoreT, "index_slots");
            const IdxContractsT = @FieldType(CoreT, "index_slot_contracts");
            const is_names = @typeInfo(IdxSlotsT).@"struct".field_names;
            const ic_names = @typeInfo(IdxContractsT).@"struct".field_names;
            if (is_names.len != ic_names.len) {
                @compileError("index_slots and index_slot_contracts field count mismatch on " ++ tag_name);
            }
            for (is_names, ic_names) |isn, icn| {
                if (!std.mem.eql(u8, isn, icn)) {
                    @compileError("index_slots/index_slot_contracts field name mismatch on " ++ tag_name ++ ": " ++ isn ++ " vs " ++ icn);
                }
                const ikind = slotKindForField(tag, isn);
                if (ikind.phase() != .pre_core) {
                    @compileError("index_slots field must be pre_core on " ++ tag_name ++ ": " ++ isn);
                }
            }
            total_slots += is_names.len;
        }
        if (total_slots > MAX_ROOT_SLOTS) {
            @compileError("slot count exceeds MAX_ROOT_SLOTS on " ++ tag_name);
        }
        var seen_post = false;
        for (s_names, c_names) |sn, cn| {
            if (!std.mem.eql(u8, sn, cn)) {
                @compileError("slots/slot_contracts field name mismatch on " ++ tag_name ++ ": " ++ sn ++ " vs " ++ cn);
            }
            const kind = slotKindForField(tag, sn);
            if (kind.phase() == .post_core) {
                seen_post = true;
            } else if (seen_post) {
                @compileError("pre_core slot declared after post_core slot on " ++ tag_name ++ ": " ++ sn);
            }
        }
    }
}

fn slotValueAsOpt(val: anytype) ?*const KernelNode {
    const T = @TypeOf(val);
    return switch (@typeInfo(T)) {
        .optional => val,
        .pointer => val,
        else => @compileError("expected ?*const KernelNode or *const KernelNode slot field"),
    };
}

/// Per-node metadata passed to `Visitor` hooks during `walk(root, visitor)`.
pub const WalkNodeInfo = struct {
    parent_id: []const u8,
    slot_kind: c.SlotKind,
    slot_contract: c.SlotContract,
    node: *const KernelNode,
    depth: usize,
    is_slot_root: bool,
    has_prologue: bool,
    has_epilogue: bool,
};

fn visitorType(comptime VPtr: type) type {
    return switch (@typeInfo(VPtr)) {
        .pointer => |p| p.child,
        else => VPtr,
    };
}

fn visitorHasErrorReturn(comptime VPtr: type) bool {
    const V = visitorType(VPtr);
    const hook_names = [_][]const u8{
        "onRoot",
        "onCore",
        "onSlot",
        "onSlotEnd",
        "onEmptySlot",
        "onNodeEnter",
        "onNodeInOrder",
        "onNodeExit",
        "onChainOpen",
        "onChainMid",
        "onChainClose",
        "onChainEmptyBranch",
        "onOverflow",
    };
    inline for (hook_names) |hn| {
        if (@hasDecl(V, hn)) {
            const ret = @typeInfo(@TypeOf(@field(V, hn))).@"fn".return_type orelse void;
            if (@typeInfo(ret) == .error_union) return true;
        }
    }
    return false;
}

pub fn WalkReturnType(comptime VPtr: type) type {
    return if (visitorHasErrorReturn(VPtr)) anyerror!void else void;
}

inline fn invokeVoid(comptime fallible: bool, res: anytype) if (fallible) anyerror!void else void {
    const T = @TypeOf(res);
    if (comptime @typeInfo(T) == .error_union) {
        try res;
    } else if (comptime T == void) {
        return;
    } else {
        @compileError("visitor hook must return void or error union");
    }
}

inline fn invokeEnter(comptime fallible: bool, res: anytype) if (fallible) anyerror!bool else bool {
    const T = @TypeOf(res);
    if (comptime @typeInfo(T) == .error_union) {
        const inner = try res;
        return if (@TypeOf(inner) == bool) inner else true;
    } else if (comptime T == bool) {
        return res;
    } else if (comptime T == void) {
        return true;
    } else {
        @compileError("onNodeEnter must return void, bool, or error union thereof");
    }
}

/// Private single recursive walker over `KernelNode.prologue` / `KernelNode.epilogue`.
/// No other function in the fusion package recurses over `KernelNode` or loops over root slots.
fn walkNode(
    parent_id: []const u8,
    slot_kind: c.SlotKind,
    slot_contract: c.SlotContract,
    node: *const KernelNode,
    depth: usize,
    is_slot_root: bool,
    visitor: anytype,
) WalkReturnType(@TypeOf(visitor)) {
    const V = visitorType(@TypeOf(visitor));
    const fallible = comptime visitorHasErrorReturn(@TypeOf(visitor));

    if (depth >= MAX_CHAIN_DEPTH) {
        if (comptime @hasDecl(V, "onOverflow")) {
            const r = invokeVoid(fallible, visitor.onOverflow(parent_id, slot_kind, node));
            if (comptime fallible) try r;
        }
        return;
    }

    const info: WalkNodeInfo = .{
        .parent_id = parent_id,
        .slot_kind = slot_kind,
        .slot_contract = slot_contract,
        .node = node,
        .depth = depth,
        .is_slot_root = is_slot_root,
        .has_prologue = node.prologue != null,
        .has_epilogue = node.epilogue != null,
    };

    if (comptime @hasDecl(V, "onNodeEnter")) {
        const cont = if (comptime fallible)
            try invokeEnter(true, visitor.onNodeEnter(info))
        else
            invokeEnter(false, visitor.onNodeEnter(info));
        if (!cont) return;
    }

    const is_chain = info.has_prologue or info.has_epilogue;
    const child_slot = chainSlotFor(node.contract, slot_contract);

    if (is_chain and comptime @hasDecl(V, "onChainOpen")) {
        const r = invokeVoid(fallible, visitor.onChainOpen(info));
        if (comptime fallible) try r;
    }

    if (node.prologue) |pro| {
        const r = walkNode(node.id, .prologue_chain, child_slot, pro, depth + 1, false, visitor);
        if (comptime fallible) try r;
    } else if (is_chain and comptime @hasDecl(V, "onChainEmptyBranch")) {
        const r = invokeVoid(fallible, visitor.onChainEmptyBranch(info, .prologue_chain));
        if (comptime fallible) try r;
    }

    if (is_chain and comptime @hasDecl(V, "onChainMid")) {
        const r = invokeVoid(fallible, visitor.onChainMid(info));
        if (comptime fallible) try r;
    }

    if (comptime @hasDecl(V, "onNodeInOrder")) {
        const r = invokeVoid(fallible, visitor.onNodeInOrder(info));
        if (comptime fallible) try r;
    }

    if (node.epilogue) |epi| {
        const r = walkNode(node.id, .epilogue_chain, child_slot, epi, depth + 1, false, visitor);
        if (comptime fallible) try r;
    } else if (is_chain and comptime @hasDecl(V, "onChainEmptyBranch")) {
        const r = invokeVoid(fallible, visitor.onChainEmptyBranch(info, .epilogue_chain));
        if (comptime fallible) try r;
    }

    if (is_chain and comptime @hasDecl(V, "onChainClose")) {
        const r = invokeVoid(fallible, visitor.onChainClose(info));
        if (comptime fallible) try r;
    }

    if (comptime @hasDecl(V, "onNodeExit")) {
        const r = invokeVoid(fallible, visitor.onNodeExit(info));
        if (comptime fallible) try r;
    }
}

/// Single traversal owner for all KernelGroup passes (validation, availability, CPU composition,
/// host `Params` collection, C++14 codegen, and generated per-row ABI checks).
pub fn walk(root: Root, visitor: anytype) WalkReturnType(@TypeOf(visitor)) {
    const V = visitorType(@TypeOf(visitor));
    const fallible = comptime visitorHasErrorReturn(@TypeOf(visitor));

    if (comptime @hasDecl(V, "onRoot")) {
        const r = invokeVoid(fallible, visitor.onRoot(root));
        if (comptime fallible) try r;
    }

    switch (root) {
        inline else => |core, core_tag| {
            const base_idx: usize = comptime switch (core_tag) {
                .map, .gemv, .matmul => 2,
                .rope => 0,
            };
            const idx_entries = switch (core_tag) {
                .map => .{
                    .{ "src_index", c.SlotKind.src_index, core.index_slot_contracts.src_index, core.index_slots.src_index },
                    .{ "dst_index", c.SlotKind.dst_index, core.index_slot_contracts.dst_index, core.index_slots.dst_index },
                },
                .gemv, .matmul => .{
                    .{ "lhs_index", c.SlotKind.lhs_index, core.index_slot_contracts.lhs_index, core.index_slots.lhs_index },
                    .{ "rhs_index", c.SlotKind.rhs_index, core.index_slot_contracts.rhs_index, core.index_slots.rhs_index },
                },
                .rope => .{},
            };
            inline for (idx_entries, 0..) |entry, idx_slot_i| {
                const fname = entry[0];
                const kind = entry[1];
                const slot_contract: c.SlotContract = entry[2];
                const child_opt: ?*const KernelNode = entry[3];
                if (comptime @hasDecl(V, "onSlot")) {
                    const r = invokeVoid(fallible, visitor.onSlot(fname, idx_slot_i, kind, slot_contract, child_opt));
                    if (comptime fallible) try r;
                }
                if (child_opt) |child| {
                    const r = walkNode(core.id, kind, slot_contract, child, 0, true, visitor);
                    if (comptime fallible) try r;
                } else if (comptime @hasDecl(V, "onEmptySlot")) {
                    const r = invokeVoid(fallible, visitor.onEmptySlot(fname, idx_slot_i, kind));
                    if (comptime fallible) try r;
                }
                if (comptime @hasDecl(V, "onSlotEnd")) {
                    const r = invokeVoid(fallible, visitor.onSlotEnd(fname, idx_slot_i, kind, slot_contract, child_opt));
                    if (comptime fallible) try r;
                }
            }
            const field_names = @typeInfo(@TypeOf(core.slots)).@"struct".field_names;
            var core_invoked = false;
            inline for (field_names, 0..) |fname, slot_i| {
                const slot_idx = base_idx + slot_i;
                const kind = comptime slotKindForField(core_tag, fname);
                if (comptime kind.phase() == .post_core) {
                    if (!core_invoked) {
                        core_invoked = true;
                        if (comptime @hasDecl(V, "onCore")) {
                            const r = invokeVoid(fallible, visitor.onCore(root));
                            if (comptime fallible) try r;
                        }
                    }
                }
                const slot_contract: c.SlotContract = @field(core.slot_contracts, fname);
                const child_opt = slotValueAsOpt(@field(core.slots, fname));
                if (comptime @hasDecl(V, "onSlot")) {
                    const r = invokeVoid(fallible, visitor.onSlot(fname, slot_idx, kind, slot_contract, child_opt));
                    if (comptime fallible) try r;
                }
                if (child_opt) |child| {
                    const r = walkNode(core.id, kind, slot_contract, child, 0, true, visitor);
                    if (comptime fallible) try r;
                } else if (comptime @hasDecl(V, "onEmptySlot")) {
                    const r = invokeVoid(fallible, visitor.onEmptySlot(fname, slot_idx, kind));
                    if (comptime fallible) try r;
                }
                if (comptime @hasDecl(V, "onSlotEnd")) {
                    const r = invokeVoid(fallible, visitor.onSlotEnd(fname, slot_idx, kind, slot_contract, child_opt));
                    if (comptime fallible) try r;
                }
            }
            if (!core_invoked) {
                if (comptime @hasDecl(V, "onCore")) {
                    const r = invokeVoid(fallible, visitor.onCore(root));
                    if (comptime fallible) try r;
                }
            }
        },
    }
}

/// Single owner of X7 split-K / two-stage partials layout and reduction split count (zero defaults).
pub const PartialsLayout = struct {
    dtype: c.DType,
    split_k: u16,
};

/// X7 TwoStage composite: two ordered dispatches sharing an explicit `PartialsLayout` scratch buffer.
pub const TwoStage = struct {
    id: []const u8,
    stage1: Root,
    stage2: Root,
    partials: PartialsLayout,
};

pub const MAX_HORIZONTAL_BRANCHES: usize = 8;

/// Single sibling branch inside an X3 `Horizontal` composite (zero defaults).
/// Each branch owns a strictly disjoint `[tg_offset, tg_offset + tg_count)` threadgroup slice.
pub const HorizontalBranch = struct {
    tg_offset: u32,
    tg_count: u32,
    root: Root,
};

/// X3 Horizontal sibling composite: one fused launch partitioning threadgroups across
/// 2..=MAX_HORIZONTAL_BRANCHES independent sibling roots sharing read-only inputs.
pub const Horizontal = struct {
    id: []const u8,
    branches: []const HorizontalBranch,
};

/// KernelGroup graph wrapper (`single` root, `two_stage` X7 composite, or `horizontal` X3 sibling composite).
pub const Graph = union(enum) {
    single: Root,
    two_stage: TwoStage,
    horizontal: Horizontal,

    pub fn id(self: Graph) []const u8 {
        return switch (self) {
            .single => |r| r.id(),
            .two_stage => |ts| ts.id,
            .horizontal => |h| h.id,
        };
    }

    pub fn stageCount(self: Graph) u8 {
        return switch (self) {
            .single => 1,
            .two_stage => 2,
            .horizontal => 1,
        };
    }

    pub fn withFnConstParams(self: Graph, fields: []const []const u8) Graph {
        return switch (self) {
            .single => |r| .{ .single = r.withFnConstParams(fields) },
            .two_stage, .horizontal => @compileError("withFnConstParams is only supported on single-root graphs"),
        };
    }
};

pub const RuleId = enum(u8) {
    rule1_role_and_arity = 1,
    rule2_granularity_and_tile = 2,
    rule3_type_pair_width_transform = 3,
    rule4_context_availability = 4,
    rule5_operands_and_bindings = 5,
    rule6_schedule_and_math_order = 6,

    pub fn fromInt(v: u8) c.ParseError!RuleId {
        return std.enums.fromInt(RuleId, v) orelse c.ParseError.UnknownEnumValue;
    }
};

pub const ValidationFailure = struct {
    parent: []const u8,
    child: []const u8,
    slot: c.SlotKind,
    rule: RuleId,
    reason: []const u8,
};

pub const ValidationOutcome = union(enum) {
    ok: ValidatedSummary,
    err: ValidationFailure,
};

pub const ValidatedSummary = struct {
    node_count: usize,
    buffer_count: usize,
    available_backends: c.BackendMask,
    stage_count: u8,
};

pub const AvailabilityFailure = struct {
    graph_id: []const u8,
    missing_node_id: []const u8,
    backend: c.BackendKind,
};

pub const AvailabilityResult = union(enum) {
    ok: void,
    missing: AvailabilityFailure,
};

fn roleAllowedInSlot(role: c.NodeRole, in_arity: u8, slot: c.SlotKind, slot_granularity: c.Granularity) bool {
    return switch (slot) {
        .weight, .map_in => (role == .source_loader and in_arity == 0) or
            (role == .hook_prologue and in_arity == 1) or
            (role == .block_encoder and in_arity == 1) or
            (role == .indexed_gather and (in_arity == 0 or in_arity == 1)) or
            (role == .route_histogram and in_arity == 0) or
            (role == .mask_hook and in_arity == 1) or
            (role == .stencil_conv and (in_arity == 0 or in_arity == 1)) or
            (role == .dual_loader and in_arity == 0) or
            (role == .int8_attn_quant and (in_arity == 0 or in_arity == 1)),
        .act => (role == .source_loader and in_arity == 0 and slot_granularity == .tile_2d) or
            (role == .hook_prologue and in_arity == 1) or
            (role == .block_encoder and in_arity == 1) or
            (role == .indexed_gather and in_arity == 1) or
            (role == .mask_hook and in_arity == 1) or
            (role == .stencil_conv and in_arity == 1) or
            (role == .int8_attn_quant and in_arity == 1),
        .act_prepass => (role == .prepass_reduce and in_arity == 1) or
            (role == .route_histogram and in_arity == 1),
        .k_fold => role == .k_fold and in_arity == 1,
        .store, .rope_epilogue => (role == .hook_epilogue and in_arity == 1) or
            (role == .block_encoder and in_arity == 1) or
            (role == .prepass_reduce and in_arity == 1) or
            (role == .tee_store and in_arity == 1) or
            (role == .indexed_scatter and in_arity == 1) or
            (role == .grouped_reduce and in_arity == 1) or
            (role == .fixed_point_scatter and in_arity == 1) or
            (role == .mask_hook and in_arity == 1) or
            (role == .row_select_epilogue and in_arity == 1) or
            (role == .bounded_topk and in_arity == 1) or
            (role == .int8_attn_quant and in_arity == 1),
        .prologue_chain => (role == .source_loader and in_arity == 0) or
            (role == .hook_prologue and in_arity == 1) or
            (role == .block_encoder and in_arity == 1) or
            (role == .indexed_gather and (in_arity == 0 or in_arity == 1)) or
            (role == .mask_hook and in_arity == 1) or
            (role == .stencil_conv and (in_arity == 0 or in_arity == 1)) or
            (role == .dual_loader and in_arity == 0) or
            (role == .int8_attn_quant and (in_arity == 0 or in_arity == 1)),
        .epilogue_chain => (role == .hook_epilogue and in_arity == 1) or
            (role == .block_encoder and in_arity == 1) or
            (role == .prepass_reduce and in_arity == 1) or
            (role == .tee_store and in_arity == 1) or
            (role == .indexed_scatter and in_arity == 1) or
            (role == .grouped_reduce and in_arity == 1) or
            (role == .fixed_point_scatter and in_arity == 1) or
            (role == .mask_hook and in_arity == 1) or
            (role == .row_select_epilogue and in_arity == 1) or
            (role == .bounded_topk and in_arity == 1) or
            (role == .int8_attn_quant and in_arity == 1),
        .src_index, .dst_index, .lhs_index, .rhs_index => role == .index_map and (in_arity == 0 or in_arity == 1),
        .root_core => false,
    };
}

fn findMatchingTile(
    child: c.NodeContract,
    slot: c.SlotContract,
) ?c.TileShape {
    for (child.supported_tiles) |ct| {
        if (!ct.isValid()) continue;
        for (slot.accepted_tiles) |st| {
            if (!st.isValid()) continue;
            if (ct.eql(st)) {
                if (child.role == .source_loader) {
                    if (child.block_m == 0 or child.block_k == 0) return null;
                    if ((ct.m % child.block_m) != 0 or (ct.k % child.block_k) != 0) continue;
                }
                return ct;
            }
        }
    }
    return null;
}

/// Return the exact `(in -> out)` `TypePair` matched between a child node and its consumer slot.
/// Used by both validation and codegen so signature checks never drift from validation.
pub fn findMatchingTypePair(
    child_pairs: []const c.TypePair,
    slot_pairs: []const c.TypePair,
) ?c.TypePair {
    for (child_pairs) |pa| {
        for (slot_pairs) |pb| {
            if (pa.eql(pb)) return pa;
        }
    }
    return null;
}

/// Return the matched `TypePair` for a prologue child feeding `consumer_in` within `slot_pairs`.
pub fn findMatchingPrologueTypePair(
    producer_pairs: []const c.TypePair,
    slot_pairs: []const c.TypePair,
    consumer_in: c.ValueType,
) ?c.TypePair {
    for (producer_pairs) |pa| {
        if (!pa.out.eql(consumer_in)) continue;
        for (slot_pairs) |pb| {
            if (pa.eql(pb)) return pa;
        }
    }
    return null;
}

/// Return the matched `TypePair` for an epilogue child consuming `producer_out` within `slot_pairs`.
pub fn findMatchingEpilogueTypePair(
    epilogue_pairs: []const c.TypePair,
    slot_pairs: []const c.TypePair,
    producer_out: c.ValueType,
) ?c.TypePair {
    for (epilogue_pairs) |pa| {
        if (!pa.in.eql(producer_out)) continue;
        for (slot_pairs) |pb| {
            if (pa.eql(pb)) return pa;
        }
    }
    return null;
}

/// Check that a core's `(in -> out)` TypePair is compatible with an attached slot's matched pair.
/// For `.weight`, an explicit `weight_value_type` on the core requires an exact match; otherwise
/// the weight loader must output the core's compute/accumulator type (`core_tp.out` or `core_tp.in`).
fn corePairCompatibleWithSlot(
    core_tp: c.TypePair,
    weight_value_type: ?c.ValueType,
    slot_kind: c.SlotKind,
    child_tp: c.TypePair,
) bool {
    return switch (slot_kind) {
        .act, .map_in => child_tp.out.eql(core_tp.in),
        .act_prepass => child_tp.in.eql(core_tp.in),
        .weight => if (weight_value_type) |wt|
            child_tp.out.eql(wt)
        else
            child_tp.out.eql(core_tp.out) or child_tp.out.eql(core_tp.in),
        .k_fold => child_tp.in.eql(core_tp.out) and child_tp.out.eql(core_tp.out),
        .store, .rope_epilogue => child_tp.in.eql(core_tp.out),
        .src_index, .dst_index, .lhs_index, .rhs_index => child_tp.out.eql(.{ .dtype = .uint32 }) or child_tp.out.eql(.{ .dtype = .int32 }),
        .prologue_chain, .epilogue_chain, .root_core => unreachable,
    };
}

/// Check that every writable buffer (`buffer_rw` or `buffer_wo`) operand declared on a node
/// matches the node's `TypePair` (`.stencil_state` rolling state buffers match `pair.in`;
/// for `.tee_store`, every writable buffer must match at least one `tp.out` declared in `nc.type_pairs`;
/// for all other roles, writable buffers must match `pair.out` via `matchesBufferType`).
fn checkWritableBuffersMatchOutputType(
    parent_id: []const u8,
    node_id: []const u8,
    slot_kind: c.SlotKind,
    nc: c.NodeContract,
    pair: c.TypePair,
) ?ValidationFailure {
    for (nc.operands) |op| {
        if (op.spec.role().isWritten()) {
            const buf = op.spec.buffer() orelse unreachable;
            if (buf.index_domain == .stencil_state) {
                if (!pair.in.matchesBufferType(buf.value_type)) {
                    return .{
                        .parent = parent_id,
                        .child = node_id,
                        .slot = slot_kind,
                        .rule = .rule3_type_pair_width_transform,
                        .reason = "writable stencil_state buffer operand value_type disagrees with node input type",
                    };
                }
                continue;
            }
            if (nc.role == .tee_store) {
                var matched = false;
                for (nc.type_pairs) |tp| {
                    if (tp.out.matchesBufferType(buf.value_type)) {
                        matched = true;
                        break;
                    }
                }
                if (!matched) {
                    return .{
                        .parent = parent_id,
                        .child = node_id,
                        .slot = slot_kind,
                        .rule = .rule3_type_pair_width_transform,
                        .reason = "tee_store writable buffer operand value_type disagrees with all declared type_pairs",
                    };
                }
            } else if (!pair.out.matchesBufferType(buf.value_type)) {
                return .{
                    .parent = parent_id,
                    .child = node_id,
                    .slot = slot_kind,
                    .rule = .rule3_type_pair_width_transform,
                    .reason = "writable buffer operand value_type disagrees with node output type",
                };
            }
        }
    }
    return null;
}

/// Validate intrinsic Rule 5 operand invariants on any node (root cores and children alike):
/// - Non-`.none` operand names must be valid unreserved C++ identifiers and unique within the node.
/// - Writable buffers (`buffer_rw`, `buffer_wo`) can never reside in read-only `.constant` address space.
/// - Host-bound buffers cannot use `.threadgroup` address space (no separate threadgroup binding namespace).
fn validateNodeOperandInvariants(
    parent_id: []const u8,
    node_id: []const u8,
    slot_kind: c.SlotKind,
    operands: []const c.OperandDecl,
) ?ValidationFailure {
    for (operands, 0..) |op, i| {
        if (op.spec.role() == .none) continue;
        if (!c.isValidCppIdent(op.name)) {
            return .{
                .parent = parent_id,
                .child = node_id,
                .slot = slot_kind,
                .rule = .rule5_operands_and_bindings,
                .reason = "operand name must be a valid unreserved C++ identifier (not keyword or params)",
            };
        }
        for (operands[0..i]) |prev| {
            if (prev.spec.role() == .none) continue;
            if (std.mem.eql(u8, prev.name, op.name)) {
                return .{
                    .parent = parent_id,
                    .child = node_id,
                    .slot = slot_kind,
                    .rule = .rule5_operands_and_bindings,
                    .reason = "duplicate operand name on node",
                };
            }
        }
        if (op.spec.role().isWritten()) {
            const buf = op.spec.buffer() orelse unreachable;
            if (buf.addr_space == .constant) {
                return .{
                    .parent = parent_id,
                    .child = node_id,
                    .slot = slot_kind,
                    .rule = .rule5_operands_and_bindings,
                    .reason = "writable buffer operand cannot reside in constant address space",
                };
            }
        }
        if (op.spec.buffer()) |buf| {
            if (buf.value_type == .vec) {
                return .{
                    .parent = parent_id,
                    .child = node_id,
                    .slot = slot_kind,
                    .rule = .rule5_operands_and_bindings,
                    .reason = "buffer operands must declare scalar dtype or quant value_type (use ValueType.vec on type_pairs)",
                };
            }
            if (buf.addr_space == .threadgroup) {
                return .{
                    .parent = parent_id,
                    .child = node_id,
                    .slot = slot_kind,
                    .rule = .rule5_operands_and_bindings,
                    .reason = "threadgroup address space unsupported in host-bound buffer operands",
                };
            }
        }
    }
    return null;
}

/// Shared Rule 5 constraint check applied to both root cores and child nodes regardless of `required`.
fn checkOperandConstraints(
    parent_id: []const u8,
    node_id: []const u8,
    slot_kind: c.SlotKind,
    operands: []const c.OperandDecl,
    constraints: c.OperandConstraints,
) ?ValidationFailure {
    var buf_count: u8 = 0;
    for (operands) |op| {
        const buf = op.spec.buffer() orelse continue;
        if (!constraints.allowed_value_types.contains(buf.value_type)) {
            return .{
                .parent = parent_id,
                .child = node_id,
                .slot = slot_kind,
                .rule = .rule5_operands_and_bindings,
                .reason = "operand value_type disallowed by operand constraints",
            };
        }
        if (!constraints.allowed_addr_spaces.contains(buf.addr_space)) {
            return .{
                .parent = parent_id,
                .child = node_id,
                .slot = slot_kind,
                .rule = .rule5_operands_and_bindings,
                .reason = "operand addr_space disallowed by operand constraints",
            };
        }
        if (!constraints.allowed_index_domains.contains(buf.index_domain)) {
            return .{
                .parent = parent_id,
                .child = node_id,
                .slot = slot_kind,
                .rule = .rule5_operands_and_bindings,
                .reason = "operand index_domain disallowed by operand constraints",
            };
        }
        buf_count += 1;
        if (buf_count > constraints.max_buffers) {
            return .{
                .parent = parent_id,
                .child = node_id,
                .slot = slot_kind,
                .rule = .rule5_operands_and_bindings,
                .reason = "operand buffer count exceeds max_buffers",
            };
        }
    }
    return null;
}

fn checkNodeSelf(
    root_id: []const u8,
    parent_id: []const u8,
    node_id: []const u8,
    slot_kind: c.SlotKind,
    nc: c.NodeContract,
    order: c.MathOrder,
) ?ValidationFailure {
    // Single structural .mlx refusal: reads no node flags. Only a graph whose root is listed
    // in `mlx_references.TABLE` (with a flattened MLX prelude and bit-exact GPU test) may
    // request `MathOrder.mlx`.
    if (order == .mlx and mlx_references.find(root_id) == null) {
        return .{
            .parent = parent_id,
            .child = node_id,
            .slot = slot_kind,
            .rule = .rule6_schedule_and_math_order,
            .reason = "mlx math order refused: graph names no MLX reference in mlx_references.zig",
        };
    }
    if (!c.isValidCppIdent(node_id)) {
        return .{
            .parent = parent_id,
            .child = node_id,
            .slot = slot_kind,
            .rule = .rule1_role_and_arity,
            .reason = "node id must be a valid unreserved C++ identifier",
        };
    }
    if (!c.isValidCppIdent(nc.cpp_symbol)) {
        return .{
            .parent = parent_id,
            .child = node_id,
            .slot = slot_kind,
            .rule = .rule1_role_and_arity,
            .reason = "cpp_symbol must be a valid unreserved C++ identifier",
        };
    }
    if (nc.role == .tee_store) {
        if (nc.out_arity < 2 or nc.out_arity > 8) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule1_role_and_arity, .reason = "tee_store must declare out_arity in 2..=8" };
        }
        var written_bufs: u8 = 0;
        for (nc.operands) |op| {
            if (op.spec.role().isWritten()) written_bufs += 1;
        }
        if (written_bufs < nc.out_arity) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule5_operands_and_bindings, .reason = "tee_store must declare at least out_arity writable output buffers" };
        }
    } else if (nc.out_arity != 1) {
        return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule1_role_and_arity, .reason = "non-tee_store nodes must declare out_arity == 1" };
    }
    if (nc.role == .index_map) {
        for (nc.type_pairs) |tp| {
            if (!tp.out.eql(.{ .dtype = .uint32 }) and !tp.out.eql(.{ .dtype = .int32 })) {
                return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule3_type_pair_width_transform, .reason = "index_map output ValueType must be uint32 or int32" };
            }
        }
        for (nc.operands) |op| {
            if (op.spec.role().isWritten()) {
                return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule5_operands_and_bindings, .reason = "index_map cannot declare writable buffer operands" };
            }
        }
    }
    if (nc.role == .block_encoder) {
        if (nc.granularity != .block_1d or nc.block_k != 256) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule2_granularity_and_tile, .reason = "block_encoder (X1) requires granularity == .block_1d and block_k == 256" };
        }
    }
    if (nc.role == .prepass_reduce) {
        if (nc.granularity != .row_segment) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule2_granularity_and_tile, .reason = "prepass_reduce (X2) requires granularity == .row_segment" };
        }
    }
    if (nc.role == .indexed_gather or nc.role == .indexed_scatter) {
        var has_idx_list = false;
        for (nc.operands) |op| {
            if (op.spec == .buffer_ro) {
                const buf = op.spec.buffer_ro;
                if (buf.index_domain == .indexed_list and buf.value_type.eql(.{ .dtype = .int32 })) {
                    has_idx_list = true;
                    break;
                }
            }
        }
        if (!has_idx_list) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule5_operands_and_bindings, .reason = "indexed_gather/indexed_scatter (X4) requires a read-only i32 buffer with index_domain == .indexed_list" };
        }
    }
    if (nc.role == .grouped_reduce) {
        if (!nc.needs_context.group_idx) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule4_context_availability, .reason = "grouped_reduce (X5) must require needs_context.group_idx" };
        }
        var has_group_weights = false;
        for (nc.operands) |op| {
            if (op.spec == .buffer_ro and op.spec.buffer_ro.index_domain == .group) {
                has_group_weights = true;
                break;
            }
        }
        if (!has_group_weights) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule5_operands_and_bindings, .reason = "grouped_reduce (X5) requires a read-only buffer operand with index_domain == .group" };
        }
    }
    if (nc.role == .route_histogram) {
        var has_routes = false;
        for (nc.operands) |op| {
            if (std.mem.eql(u8, op.name, "route_ids") and op.spec == .buffer_ro and
                op.spec.buffer_ro.index_domain == .indexed_list and
                op.spec.buffer_ro.value_type.eql(.{ .dtype = .int32 }))
            {
                has_routes = true;
                break;
            }
        }
        if (!has_routes) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule5_operands_and_bindings, .reason = "route_histogram (X8) requires read-only i32 indexed_list operand route_ids" };
        }
    }
    if (nc.role == .fixed_point_scatter) {
        var has_idx = false;
        var has_acc = false;
        var has_hi = false;
        var has_ovf = false;
        var has_row_ovf = false;
        var has_table_len = false;
        var has_n_out = false;
        for (nc.operands) |op| {
            if (std.mem.eql(u8, op.name, "scatter_idx") and op.spec == .buffer_ro and
                op.spec.buffer_ro.index_domain == .indexed_list and
                op.spec.buffer_ro.value_type.eql(.{ .dtype = .int32 })) has_idx = true;
            if (op.spec.role().isWritten()) {
                const buf = op.spec.buffer() orelse unreachable;
                if (buf.value_type.eql(.{ .dtype = .uint32 })) {
                    if (std.mem.eql(u8, op.name, "dst_fp_acc")) has_acc = true;
                    if (std.mem.eql(u8, op.name, "dst_fp_hi")) has_hi = true;
                    if (std.mem.eql(u8, op.name, "dst_ovf_flags")) has_ovf = true;
                    if (std.mem.eql(u8, op.name, "dst_row_ovf")) has_row_ovf = true;
                }
            }
            if (std.mem.eql(u8, op.name, "dst_table_len") and op.spec == .scalar_u32) has_table_len = true;
            if (std.mem.eql(u8, op.name, "n_out") and op.spec == .scalar_u32) has_n_out = true;
        }
        if (!has_idx or !has_acc or !has_hi or !has_ovf or !has_row_ovf or !has_table_len or !has_n_out) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule5_operands_and_bindings, .reason = "fixed_point_scatter (X9) requires scatter_idx, dst_fp_acc/dst_fp_hi/dst_ovf_flags/dst_row_ovf u32 rw buffers, and dst_table_len/n_out scalar_u32" };
        }
    }
    if (nc.role == .mask_hook) {
        if (!nc.needs_context.row_idx or !nc.needs_context.col_idx) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule4_context_availability, .reason = "mask_hook (X11) must require row_idx and col_idx" };
        }
        var has_mask = false;
        for (nc.operands) |op| {
            if (op.spec == .buffer_ro and op.spec.buffer_ro.index_domain == .mask) {
                has_mask = true;
                break;
            }
        }
        if (!has_mask) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule5_operands_and_bindings, .reason = "mask_hook (X11) requires a read-only mask buffer with index_domain == .mask" };
        }
    }
    if (nc.role == .stencil_conv) {
        var has_state = false;
        for (nc.operands) |op| {
            if (op.spec.role().isWritten()) {
                const buf = op.spec.buffer() orelse unreachable;
                if (buf.index_domain == .stencil_state) {
                    has_state = true;
                    break;
                }
            }
        }
        if (!has_state) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule5_operands_and_bindings, .reason = "stencil_conv (X12) requires a writable state-carry buffer with index_domain == .stencil_state" };
        }
    }
    if (nc.role == .dual_loader) {
        var ro_bufs: u8 = 0;
        for (nc.operands) |op| {
            if (op.spec == .buffer_ro) ro_bufs += 1;
        }
        if (ro_bufs < 2) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule5_operands_and_bindings, .reason = "dual_loader (X13) requires at least 2 read-only buffer operands" };
        }
    }
    if (nc.role == .row_select_epilogue) {
        if (!nc.needs_context.row_len) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule4_context_availability, .reason = "row_select_epilogue (X14) must require needs_context.row_len" };
        }
        var has_out = false;
        for (nc.operands) |op| {
            if (op.spec.role().isWritten()) has_out = true;
        }
        if (!has_out) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule5_operands_and_bindings, .reason = "row_select_epilogue (X14) requires a writable output buffer" };
        }
    }
    if (nc.role == .bounded_topk) {
        if (!nc.needs_context.row_len) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule4_context_availability, .reason = "bounded_topk (X15) must require needs_context.row_len" };
        }
        var has_bound = false;
        var has_ids_out = false;
        var has_max_k = false;
        for (nc.operands) |op| {
            if (std.mem.eql(u8, op.name, "row_k_bounds") and op.spec == .buffer_ro and op.spec.buffer_ro.index_domain == .row) has_bound = true;
            if (std.mem.eql(u8, op.name, "topk_ids") and op.spec.role().isWritten()) {
                const buf = op.spec.buffer() orelse unreachable;
                if (buf.value_type.eql(.{ .dtype = .int32 })) has_ids_out = true;
            }
            if (std.mem.eql(u8, op.name, "max_k") and op.spec == .scalar_u32) has_max_k = true;
        }
        if (!has_bound or !has_ids_out or !has_max_k) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule5_operands_and_bindings, .reason = "bounded_topk (X15) requires row_k_bounds (.row), writable i32 topk_ids, and scalar_u32 max_k" };
        }
    }
    if (nc.role == .int8_attn_quant) {
        var has_i8 = false;
        var has_scales = false;
        var has_means = false;
        var has_head_dim = false;
        var has_num_heads = false;
        for (nc.operands) |op| {
            if (std.mem.eql(u8, op.name, "head_dim") and op.spec == .scalar_u32) has_head_dim = true;
            if (std.mem.eql(u8, op.name, "num_heads") and op.spec == .scalar_u32) has_num_heads = true;
            const buf = op.spec.buffer() orelse continue;
            if (std.mem.eql(u8, op.name, "q_i8") and buf.value_type.eql(.{ .dtype = .int8 })) has_i8 = true;
            if (std.mem.eql(u8, op.name, "ch_scales") and buf.value_type.eql(.{ .dtype = .float32 }) and (buf.index_domain == .col or buf.index_domain == .row)) has_scales = true;
            if (std.mem.eql(u8, op.name, "ch_means") and buf.value_type.eql(.{ .dtype = .float32 }) and (buf.index_domain == .col or buf.index_domain == .row)) has_means = true;
        }
        if (!has_i8 or !has_scales or !has_means or !has_head_dim or !has_num_heads) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule5_operands_and_bindings, .reason = "int8_attn_quant (X16) requires q_i8, ch_scales, ch_means, head_dim, and num_heads operands" };
        }
    }
    if (nc.supported_tiles.len == 0) {
        return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule2_granularity_and_tile, .reason = "empty supported_tiles" };
    }
    for (nc.supported_tiles) |t| {
        if (!t.isValid()) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule2_granularity_and_tile, .reason = "zero dimension in supported_tiles" };
        }
    }
    if (nc.type_pairs.len == 0) {
        return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule3_type_pair_width_transform, .reason = "empty type_pairs" };
    }
    for (nc.type_pairs) |tp| {
        if (!tp.in.isValid() or !tp.out.isValid()) {
            return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule3_type_pair_width_transform, .reason = "unsupported ValueType.vec elem/lanes pair in type_pairs" };
        }
    }
    if (!nc.width_ratio.isValid()) {
        return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule3_type_pair_width_transform, .reason = "zero width_ratio dimension" };
    }
    if (validateNodeOperandInvariants(parent_id, node_id, slot_kind, nc.operands)) |fail| return fail;
    return null;
}

/// Validate a single `parent -> child` edge against all 6 Phase 1 rules.
/// `slot_kind` is derived by the caller from the enclosing core's slot field name (single owner).
pub fn validateEdge(
    parent_id: []const u8,
    slot_kind: c.SlotKind,
    slot: c.SlotContract,
    child: *const KernelNode,
    order: c.MathOrder,
) ?ValidationFailure {
    return validateEdgeWithRoot(parent_id, parent_id, slot_kind, slot, child, order);
}

fn validateEdgeWithRoot(
    root_id: []const u8,
    parent_id: []const u8,
    slot_kind: c.SlotKind,
    slot: c.SlotContract,
    child: *const KernelNode,
    order: c.MathOrder,
) ?ValidationFailure {
    const nc = child.contract;

    // Rule 1: slot role & arity.
    if (!roleAllowedInSlot(nc.role, nc.in_arity, slot_kind, slot.accepted_granularity)) {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot_kind,
            .rule = .rule1_role_and_arity,
            .reason = "child role or in_arity not allowed in slot",
        };
    }

    // Single .mlx gate + identifier, arity, tile, type_pairs, and operand-safety checks.
    if (checkNodeSelf(root_id, parent_id, child.id, slot_kind, nc, order)) |fail| return fail;

    // Rule 2: strict granularity equality + non-empty tile intersection + loader block divisibility.
    if (nc.granularity != slot.accepted_granularity) {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot_kind,
            .rule = .rule2_granularity_and_tile,
            .reason = "granularity mismatch (strict equality required)",
        };
    }
    if (findMatchingTile(nc, slot) == null) {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot_kind,
            .rule = .rule2_granularity_and_tile,
            .reason = "empty tile intersection or loader block_m/block_k does not divide tile",
        };
    }

    // Rule 3: value type pair, width ratio, output transform & writable buffer dtype.
    const matched_tp = findMatchingTypePair(nc.type_pairs, slot.accepted_type_pairs) orelse {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot_kind,
            .rule = .rule3_type_pair_width_transform,
            .reason = "no matching (in -> out) TypePair",
        };
    };
    if (checkWritableBuffersMatchOutputType(parent_id, child.id, slot_kind, nc, matched_tp)) |fail| return fail;
    if (!nc.width_ratio.eql(slot.accepted_width_ratio)) {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot_kind,
            .rule = .rule3_type_pair_width_transform,
            .reason = "width_ratio mismatch",
        };
    }
    if (!slot.accepted_transforms.contains(nc.output_transform)) {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot_kind,
            .rule = .rule3_type_pair_width_transform,
            .reason = "output_transform not accepted by consumer slot",
        };
    }

    // Rule 4: context availability (`child.needs_context <= slot.available_context`).
    if (nc.role == .prepass_reduce and !nc.needs_context.row_len) {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot_kind,
            .rule = .rule4_context_availability,
            .reason = "prepass_reduce (X2) must require needs_context.row_len",
        };
    }
    if (!nc.needs_context.isSubsetOf(slot.available_context)) {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot_kind,
            .rule = .rule4_context_availability,
            .reason = "child requires context fields unavailable in slot",
        };
    }

    // Rule 5: every non-`.none` buffer operand checked regardless of `required`.
    if (checkOperandConstraints(parent_id, child.id, slot_kind, nc.operands, slot.operand_constraints)) |fail| return fail;

    // Rule 6: load schedule.
    if (nc.load_schedule == .load_before_prologue and !slot.supports_load_before_prologue) {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot_kind,
            .rule = .rule6_schedule_and_math_order,
            .reason = "slot does not support load_before_prologue schedule",
        };
    }

    return null;
}

fn countBuffers(operands: []const c.OperandDecl) usize {
    var n: usize = 0;
    for (operands) |op| {
        if (op.spec.role().isBuffer()) n += 1;
    }
    return n;
}

/// Derive the internal chain slot contract from a parent unary node's contract and its
/// enclosing core slot constraints.
pub fn chainSlotFor(
    parent_contract: c.NodeContract,
    enclosing_slot: c.SlotContract,
) c.SlotContract {
    return .{
        .accepted_granularity = parent_contract.granularity,
        .accepted_tiles = parent_contract.supported_tiles,
        .accepted_type_pairs = enclosing_slot.accepted_type_pairs,
        .accepted_width_ratio = parent_contract.width_ratio,
        .accepted_transforms = enclosing_slot.accepted_transforms,
        .available_context = enclosing_slot.available_context,
        .operand_constraints = enclosing_slot.operand_constraints,
        .supports_load_before_prologue = enclosing_slot.supports_load_before_prologue,
    };
}

const AttachedSlotEdge = struct {
    kind: c.SlotKind,
    child_id: []const u8,
    matched_pair: c.TypePair,
};

const ValidateVisitor = struct {
    order: c.MathOrder,
    root_id: []const u8,
    node_count: usize,
    buf_count: usize,
    avail_mask: c.BackendMask,
    failure: ?ValidationFailure,
    edges: [MAX_ROOT_SLOTS]AttachedSlotEdge,
    edge_count: usize,
    pair_stack: [MAX_CHAIN_DEPTH]c.TypePair,
    seen_scalars: [MAX_GRAPH_TRACKED_ITEMS][]const u8,
    seen_scalar_roles: [MAX_GRAPH_TRACKED_ITEMS]c.OperandRole,
    scalar_count: usize,
    seen_buffers: [MAX_GRAPH_TRACKED_ITEMS][]const u8,
    buffer_name_count: usize,
    seen_symbols: [MAX_GRAPH_TRACKED_ITEMS][]const u8,
    symbol_count: usize,
    consumed_gemv: ?GemvConsumedSlots,
    consumed_map: ?MapConsumedSlots,

    fn recordOperandsAndSymbol(
        self: *ValidateVisitor,
        parent_id: []const u8,
        node_id: []const u8,
        slot_kind: c.SlotKind,
        nc: c.NodeContract,
    ) ?ValidationFailure {
        for (self.seen_symbols[0..self.symbol_count]) |prev| {
            if (std.mem.eql(u8, prev, nc.cpp_symbol)) {
                return .{
                    .parent = parent_id,
                    .child = node_id,
                    .slot = slot_kind,
                    .rule = .rule1_role_and_arity,
                    .reason = "duplicate cpp_symbol across nodes in graph",
                };
            }
        }
        if (self.symbol_count >= MAX_GRAPH_TRACKED_ITEMS) {
            return .{
                .parent = parent_id,
                .child = node_id,
                .slot = slot_kind,
                .rule = .rule1_role_and_arity,
                .reason = "graph node count exceeds tracking limit",
            };
        }
        self.seen_symbols[self.symbol_count] = nc.cpp_symbol;
        self.symbol_count += 1;

        for (nc.operands) |op| {
            const role = op.spec.role();
            if (role == .none) continue;
            if (role.isScalar()) {
                for (self.seen_scalars[0..self.scalar_count]) |prev| {
                    if (std.mem.eql(u8, prev, op.name)) {
                        return .{
                            .parent = parent_id,
                            .child = node_id,
                            .slot = slot_kind,
                            .rule = .rule5_operands_and_bindings,
                            .reason = "duplicate scalar operand name across graph",
                        };
                    }
                }
                if (self.scalar_count >= MAX_GRAPH_TRACKED_ITEMS) {
                    return .{
                        .parent = parent_id,
                        .child = node_id,
                        .slot = slot_kind,
                        .rule = .rule5_operands_and_bindings,
                        .reason = "scalar operand count exceeds tracking limit",
                    };
                }
                self.seen_scalars[self.scalar_count] = op.name;
                self.seen_scalar_roles[self.scalar_count] = role;
                self.scalar_count += 1;
            } else if (role.isBuffer()) {
                for (self.seen_buffers[0..self.buffer_name_count]) |prev| {
                    if (std.mem.eql(u8, prev, op.name)) {
                        return .{
                            .parent = parent_id,
                            .child = node_id,
                            .slot = slot_kind,
                            .rule = .rule5_operands_and_bindings,
                            .reason = "duplicate buffer operand name across graph",
                        };
                    }
                }
                if (self.buffer_name_count >= MAX_GRAPH_TRACKED_ITEMS) {
                    return .{
                        .parent = parent_id,
                        .child = node_id,
                        .slot = slot_kind,
                        .rule = .rule5_operands_and_bindings,
                        .reason = "buffer operand count exceeds tracking limit",
                    };
                }
                self.seen_buffers[self.buffer_name_count] = op.name;
                self.buffer_name_count += 1;
            }
        }
        return null;
    }

    pub fn onRoot(self: *ValidateVisitor, root: Root) void {
        const core_tag: RootTag = std.meta.activeTag(root);
        const core_contract = root.contract();
        self.root_id = root.id();
        self.avail_mask = root.impls().mask();

        if (core_contract.role != expectedCoreRole(core_tag)) {
            self.failure = .{
                .parent = root.id(),
                .child = root.id(),
                .slot = .root_core,
                .rule = .rule1_role_and_arity,
                .reason = "root role does not match core variant",
            };
            return;
        }
        if (core_contract.in_arity != expectedCoreInArity(core_tag)) {
            self.failure = .{
                .parent = root.id(),
                .child = root.id(),
                .slot = .root_core,
                .rule = .rule1_role_and_arity,
                .reason = "root in_arity does not match core variant",
            };
            return;
        }
        if (checkNodeSelf(root.id(), root.id(), root.id(), .root_core, core_contract, self.order)) |fail| {
            self.failure = fail;
            return;
        }
        if (checkOperandConstraints(root.id(), root.id(), .root_core, core_contract.operands, root.operandConstraints())) |fail| {
            self.failure = fail;
            return;
        }
        if (root == .map) {
            const sb = root.map.smem_bytes;
            const sd = root.map.smem_decls;
            if (sb > 0 and sd.len > 0) {
                self.failure = .{
                    .parent = root.id(),
                    .child = root.id(),
                    .slot = .root_core,
                    .rule = .rule2_granularity_and_tile,
                    .reason = "MapCore cannot specify both smem_bytes and smem_decls",
                };
                return;
            }
            if (sb > c.MAX_SMEM_BYTES or (sb % 16) != 0) {
                self.failure = .{
                    .parent = root.id(),
                    .child = root.id(),
                    .slot = .root_core,
                    .rule = .rule2_granularity_and_tile,
                    .reason = "MapCore smem_bytes must be <= 32768 and 16-byte aligned",
                };
                return;
            }
            if (sd.len > 0) {
                if (c.validateSmemDecls(sd)) |reason| {
                    self.failure = .{
                        .parent = root.id(),
                        .child = root.id(),
                        .slot = .root_core,
                        .rule = .rule2_granularity_and_tile,
                        .reason = reason,
                    };
                    return;
                }
            }
        }
        // Record core's declared slot-consumption mask; `onNodeEnter` enforces fail-closed
        // rejection for every visited slot/chain via the single-owner `walk` traversal (FUS-1).
        switch (root) {
            .gemv => |g| {
                self.consumed_gemv = g.consumed_slots;
                self.consumed_map = null;
            },
            .matmul => |m| {
                self.consumed_gemv = m.consumed_slots;
                self.consumed_map = null;
            },
            .map => |m| {
                self.consumed_gemv = null;
                self.consumed_map = m.consumed_slots;
            },
            .rope => {
                self.consumed_gemv = null;
                self.consumed_map = null;
            },
        }
        if (self.recordOperandsAndSymbol(root.id(), root.id(), .root_core, core_contract)) |fail| {
            self.failure = fail;
            return;
        }
        self.node_count = 1;
        self.buf_count = countBuffers(core_contract.operands);
    }

    pub fn onOverflow(self: *ValidateVisitor, parent_id: []const u8, slot_kind: c.SlotKind, node: *const KernelNode) void {
        if (self.failure != null) return;
        self.failure = .{
            .parent = parent_id,
            .child = node.id,
            .slot = slot_kind,
            .rule = .rule1_role_and_arity,
            .reason = "tree depth exceeded MAX_CHAIN_DEPTH (possible cycle)",
        };
    }

    pub fn onNodeEnter(self: *ValidateVisitor, info: WalkNodeInfo) bool {
        if (self.failure != null) return false;

        if (info.is_slot_root) {
            if (self.consumed_gemv) |cg| {
                const slot_reason: ?[]const u8 = switch (info.slot_kind) {
                    .act_prepass => if (!cg.act_prepass) "core does not consume act_prepass slot" else null,
                    .act => if (!cg.act) "core does not consume act slot" else null,
                    .k_fold => if (!cg.k_fold) "core does not consume k_fold slot" else null,
                    .lhs_index => if (!cg.lhs_index) "core does not consume lhs_index slot" else null,
                    .rhs_index => if (!cg.rhs_index) "core does not consume rhs_index slot" else null,
                    .store => if ((info.has_prologue or info.has_epilogue) and !cg.store_chain) "core does not consume store prologue/epilogue chain" else null,
                    else => null,
                };
                if (slot_reason) |reason| {
                    self.failure = .{
                        .parent = info.parent_id,
                        .child = info.node.id,
                        .slot = info.slot_kind,
                        .rule = .rule1_role_and_arity,
                        .reason = reason,
                    };
                    return false;
                }
            }
            if (self.consumed_map) |cm| {
                const slot_reason: ?[]const u8 = switch (info.slot_kind) {
                    .src_index => if (!cm.src_index) "core does not consume src_index slot" else null,
                    .dst_index => if (!cm.dst_index) "core does not consume dst_index slot" else null,
                    .store => if ((info.has_prologue or info.has_epilogue) and !cm.store_chain) "core does not consume store prologue/epilogue chain" else null,
                    else => null,
                };
                if (slot_reason) |reason| {
                    self.failure = .{
                        .parent = info.parent_id,
                        .child = info.node.id,
                        .slot = info.slot_kind,
                        .rule = .rule1_role_and_arity,
                        .reason = reason,
                    };
                    return false;
                }
            }
        }

        if (validateEdgeWithRoot(self.root_id, info.parent_id, info.slot_kind, info.slot_contract, info.node, self.order)) |fail| {
            self.failure = fail;
            return false;
        }

        const matched_pair = if (info.is_slot_root)
            (findMatchingTypePair(info.node.contract.type_pairs, info.slot_contract.accepted_type_pairs) orelse {
                self.failure = .{
                    .parent = info.parent_id,
                    .child = info.node.id,
                    .slot = info.slot_kind,
                    .rule = .rule3_type_pair_width_transform,
                    .reason = "no matching (in -> out) TypePair",
                };
                return false;
            })
        else if (info.slot_kind == .prologue_chain)
            (findMatchingPrologueTypePair(
                info.node.contract.type_pairs,
                info.slot_contract.accepted_type_pairs,
                self.pair_stack[info.depth - 1].in,
            ) orelse {
                self.failure = .{
                    .parent = info.parent_id,
                    .child = info.node.id,
                    .slot = .prologue_chain,
                    .rule = .rule3_type_pair_width_transform,
                    .reason = "prologue output ValueType does not match consumer input ValueType",
                };
                return false;
            })
        else
            (findMatchingEpilogueTypePair(
                info.node.contract.type_pairs,
                info.slot_contract.accepted_type_pairs,
                self.pair_stack[info.depth - 1].out,
            ) orelse {
                self.failure = .{
                    .parent = info.parent_id,
                    .child = info.node.id,
                    .slot = .epilogue_chain,
                    .rule = .rule3_type_pair_width_transform,
                    .reason = "node output ValueType does not match epilogue input ValueType",
                };
                return false;
            });

        self.pair_stack[info.depth] = matched_pair;

        if (checkWritableBuffersMatchOutputType(info.parent_id, info.node.id, info.slot_kind, info.node.contract, matched_pair)) |fail| {
            self.failure = fail;
            return false;
        }

        if (info.has_prologue and info.node.contract.in_arity == 0) {
            self.failure = .{
                .parent = info.node.id,
                .child = info.node.id,
                .slot = .prologue_chain,
                .rule = .rule1_role_and_arity,
                .reason = "source node (in_arity=0) cannot have a prologue child",
            };
            return false;
        }
        if (!info.has_prologue and (info.slot_kind == .weight or info.slot_kind == .map_in or info.slot_kind == .prologue_chain)) {
            if (info.node.contract.in_arity != 0) {
                self.failure = .{
                    .parent = info.parent_id,
                    .child = info.node.id,
                    .slot = info.slot_kind,
                    .rule = .rule1_role_and_arity,
                    .reason = "loader chain must terminate at a source_loader (in_arity=0)",
                };
                return false;
            }
        }

        if (self.recordOperandsAndSymbol(info.parent_id, info.node.id, info.slot_kind, info.node.contract)) |fail| {
            self.failure = fail;
            return false;
        }

        self.node_count += 1;
        self.buf_count += countBuffers(info.node.contract.operands);
        self.avail_mask = self.avail_mask.intersect(info.node.impls.mask());

        if (info.is_slot_root) {
            // Defensive guard; comptime slot-count assertion on every Root core guarantees <= MAX_ROOT_SLOTS.
            if (self.edge_count >= MAX_ROOT_SLOTS) {
                self.failure = .{
                    .parent = self.root_id,
                    .child = info.node.id,
                    .slot = info.slot_kind,
                    .rule = .rule1_role_and_arity,
                    .reason = "root slot count exceeds MAX_ROOT_SLOTS",
                };
                return false;
            }
            self.edges[self.edge_count] = .{
                .kind = info.slot_kind,
                .child_id = info.node.id,
                .matched_pair = matched_pair,
            };
            self.edge_count += 1;
        }
        return true;
    }
};

fn validateRoot(
    root: Root,
    order: c.MathOrder,
    backend_limit: c.BackendKind,
) ValidationOutcome {
    var v: ValidateVisitor = .{
        .order = order,
        .root_id = root.id(),
        .node_count = 0,
        .buf_count = 0,
        .avail_mask = root.impls().mask(),
        .failure = null,
        .edges = undefined,
        .edge_count = 0,
        .pair_stack = undefined,
        .seen_scalars = undefined,
        .seen_scalar_roles = undefined,
        .scalar_count = 0,
        .seen_buffers = undefined,
        .buffer_name_count = 0,
        .seen_symbols = undefined,
        .symbol_count = 0,
        .consumed_gemv = null,
        .consumed_map = null,
    };

    walk(root, &v);
    if (v.failure) |f| return .{ .err = f };

    // Rule 3: at least one core TypePair must simultaneously satisfy every attached slot
    // AND match every `buffer_rw` output operand declared directly on the core.
    const core_contract = root.contract();
    const weight_value_type = root.weightValueType();
    var any_core_pair_fits = false;
    var first_mismatch: ?ValidationFailure = null;
    for (core_contract.type_pairs) |core_tp| {
        if (checkWritableBuffersMatchOutputType(root.id(), root.id(), .root_core, core_contract, core_tp)) |buf_fail| {
            if (first_mismatch == null) first_mismatch = buf_fail;
            continue;
        }
        var all_slots_ok = true;
        for (v.edges[0..v.edge_count]) |edge| {
            if (!corePairCompatibleWithSlot(core_tp, weight_value_type, edge.kind, edge.matched_pair)) {
                all_slots_ok = false;
                if (first_mismatch == null) {
                    first_mismatch = .{
                        .parent = root.id(),
                        .child = edge.child_id,
                        .slot = edge.kind,
                        .rule = .rule3_type_pair_width_transform,
                        .reason = "core type_pairs incompatible with slot matched TypePair",
                    };
                }
                break;
            }
        }
        if (all_slots_ok) {
            any_core_pair_fits = true;
            break;
        }
    }
    if (!any_core_pair_fits) {
        return .{ .err = first_mismatch orelse .{
            .parent = root.id(),
            .child = root.id(),
            .slot = .root_core,
            .rule = .rule3_type_pair_width_transform,
            .reason = "core type_pairs incompatible with attached slots or output buffers",
        } };
    }

    // Reserve +1 buffer binding for the generated Params constant buffer.
    const total_bindings = v.buf_count + 1;
    if (total_bindings > c.maxBufferBindings(backend_limit)) {
        return .{ .err = .{
            .parent = root.id(),
            .child = root.id(),
            .slot = .root_core,
            .rule = .rule5_operands_and_bindings,
            .reason = "total graph buffer bindings (including Params) exceed backend limit",
        } };
    }

    if (root == .matmul) {
        if (!root.matmul.tile_config.isValid()) {
            return .{ .err = .{
                .parent = root.id(),
                .child = root.id(),
                .slot = .root_core,
                .rule = .rule2_granularity_and_tile,
                .reason = "invalid MatmulTileConfig (bm/bn/fg/nsg/sg_b/split_k or CAP > 64)",
            } };
        }
    }

    const fc_names = root.fnConstParams();
    if (fc_names.len > c.MAX_FN_CONSTANTS) {
        return .{ .err = .{
            .parent = root.id(),
            .child = root.id(),
            .slot = .root_core,
            .rule = .rule5_operands_and_bindings,
            .reason = "fn_const_params exceeds FnConstants.capacity",
        } };
    }
    for (fc_names, 0..) |fc_name, fi| {
        for (fc_names[0..fi]) |prev| {
            if (std.mem.eql(u8, prev, fc_name)) {
                return .{ .err = .{
                    .parent = root.id(),
                    .child = root.id(),
                    .slot = .root_core,
                    .rule = .rule5_operands_and_bindings,
                    .reason = "duplicate field name in fn_const_params",
                } };
            }
        }
        var matched_role: ?c.OperandRole = null;
        for (v.seen_scalars[0..v.scalar_count], v.seen_scalar_roles[0..v.scalar_count]) |sname, srole| {
            if (std.mem.eql(u8, sname, fc_name)) {
                matched_role = srole;
                break;
            }
        }
        const role = matched_role orelse return .{ .err = .{
            .parent = root.id(),
            .child = root.id(),
            .slot = .root_core,
            .rule = .rule5_operands_and_bindings,
            .reason = "fn_const_params field is not a scalar operand of this graph",
        } };
        if (role != .scalar_u32 and role != .scalar_i32) {
            return .{ .err = .{
                .parent = root.id(),
                .child = root.id(),
                .slot = .root_core,
                .rule = .rule5_operands_and_bindings,
                .reason = "fn_const_params only supports scalar_u32 and scalar_i32 operands",
            } };
        }
    }

    return .{ .ok = .{
        .node_count = v.node_count,
        .buffer_count = total_bindings,
        .available_backends = v.avail_mask,
        .stage_count = 1,
    } };
}

/// Validate a complete `Graph` against all rules for a target `MathOrder` and `BackendKind`.
pub fn validateGraph(
    graph: Graph,
    order: c.MathOrder,
    backend_limit: c.BackendKind,
) ValidationOutcome {
    return switch (graph) {
        .single => |r| validateRoot(r, order, backend_limit),
        .two_stage => |ts| blk: {
            if (!c.isValidCppIdent(ts.id)) {
                break :blk .{ .err = .{
                    .parent = ts.id,
                    .child = ts.id,
                    .slot = .root_core,
                    .rule = .rule1_role_and_arity,
                    .reason = "two_stage id must be a valid unreserved C++ identifier",
                } };
            }
            if (std.mem.eql(u8, ts.stage1.id(), ts.stage2.id())) {
                break :blk .{ .err = .{
                    .parent = ts.id,
                    .child = ts.stage2.id(),
                    .slot = .root_core,
                    .rule = .rule1_role_and_arity,
                    .reason = "two_stage stage1 and stage2 ids must be distinct",
                } };
            }
            if (ts.partials.split_k < 2) {
                break :blk .{ .err = .{
                    .parent = ts.id,
                    .child = ts.stage1.id(),
                    .slot = .root_core,
                    .rule = .rule2_granularity_and_tile,
                    .reason = "TwoStage partials.split_k must be >= 2",
                } };
            }
            if (ts.stage1 == .matmul and ts.stage1.matmul.tile_config.split_k != ts.partials.split_k) {
                break :blk .{ .err = .{
                    .parent = ts.id,
                    .child = ts.stage1.id(),
                    .slot = .root_core,
                    .rule = .rule2_granularity_and_tile,
                    .reason = "TwoStage stage1 tile_config.split_k disagrees with partials.split_k",
                } };
            }
            const s1 = switch (validateRoot(ts.stage1, order, backend_limit)) {
                .ok => |v| v,
                .err => |e| break :blk .{ .err = e },
            };
            const s2 = switch (validateRoot(ts.stage2, order, backend_limit)) {
                .ok => |v| v,
                .err => |e| break :blk .{ .err = e },
            };
            break :blk .{ .ok = .{
                .node_count = s1.node_count + s2.node_count,
                .buffer_count = @max(s1.buffer_count, s2.buffer_count),
                .available_backends = s1.available_backends.intersect(s2.available_backends),
                .stage_count = 2,
            } };
        },
        .horizontal => |h| blk: {
            if (!c.isValidCppIdent(h.id)) {
                break :blk .{ .err = .{
                    .parent = h.id,
                    .child = h.id,
                    .slot = .root_core,
                    .rule = .rule1_role_and_arity,
                    .reason = "horizontal id must be a valid unreserved C++ identifier",
                } };
            }
            if (h.branches.len < 2 or h.branches.len > MAX_HORIZONTAL_BRANCHES) {
                break :blk .{ .err = .{
                    .parent = h.id,
                    .child = h.id,
                    .slot = .root_core,
                    .rule = .rule1_role_and_arity,
                    .reason = "horizontal graph (X3) must declare 2..=MAX_HORIZONTAL_BRANCHES sibling branches",
                } };
            }

            const SeenBuf = struct {
                name: []const u8,
                is_written: bool,
                value_type: c.ValueType,
                addr_space: c.AddrSpace,
            };
            const HorizBufCollector = struct {
                seen: *[MAX_GRAPH_TRACKED_ITEMS]SeenBuf,
                count: *usize,
                parent_id: []const u8,
                branch_id: []const u8,
                fail: ?ValidationFailure = null,

                fn addOps(self: *@This(), ops: []const c.OperandDecl) void {
                    if (self.fail != null) return;
                    for (ops) |op| {
                        const buf = op.spec.buffer() orelse continue;
                        const is_written = op.spec.role().isWritten();
                        for (self.seen[0..self.count.*]) |prev| {
                            if (std.mem.eql(u8, prev.name, op.name)) {
                                // Sibling branches may share identical read-only inputs; writable aliasing is refused.
                                if (prev.is_written or is_written) {
                                    self.fail = .{
                                        .parent = self.parent_id,
                                        .child = self.branch_id,
                                        .slot = .root_core,
                                        .rule = .rule5_operands_and_bindings,
                                        .reason = "horizontal sibling branches cannot share writable buffer operand",
                                    };
                                    return;
                                }
                                if (!prev.value_type.eql(buf.value_type) or prev.addr_space != buf.addr_space) {
                                    self.fail = .{
                                        .parent = self.parent_id,
                                        .child = self.branch_id,
                                        .slot = .root_core,
                                        .rule = .rule5_operands_and_bindings,
                                        .reason = "horizontal shared read-only buffer operand has mismatched ValueType or AddrSpace",
                                    };
                                    return;
                                }
                                return;
                            }
                        }
                        if (self.count.* >= MAX_GRAPH_TRACKED_ITEMS) {
                            self.fail = .{
                                .parent = self.parent_id,
                                .child = self.branch_id,
                                .slot = .root_core,
                                .rule = .rule5_operands_and_bindings,
                                .reason = "horizontal combined buffer operands exceed tracking limit",
                            };
                            return;
                        }
                        self.seen[self.count.*] = .{
                            .name = op.name,
                            .is_written = is_written,
                            .value_type = buf.value_type,
                            .addr_space = buf.addr_space,
                        };
                        self.count.* += 1;
                    }
                }

                pub fn onRoot(self: *@This(), r: Root) void {
                    self.addOps(r.contract().operands);
                }
                pub fn onNodeInOrder(self: *@This(), info: WalkNodeInfo) void {
                    self.addOps(info.node.contract.operands);
                }
            };

            var seen_bufs: [MAX_GRAPH_TRACKED_ITEMS]SeenBuf = undefined;
            var seen_buf_count: usize = 0;
            var total_nodes: usize = 0;
            var avail: c.BackendMask = .{ .metal = true, .cuda = true, .hip = true, .rdna4_hsa = true };

            for (h.branches, 0..) |br, bi| {
                if (br.tg_count == 0) {
                    break :blk .{ .err = .{
                        .parent = h.id,
                        .child = br.root.id(),
                        .slot = .root_core,
                        .rule = .rule2_granularity_and_tile,
                        .reason = "horizontal branch tg_count must be > 0",
                    } };
                }
                const br_end: u64 = @as(u64, br.tg_offset) + @as(u64, br.tg_count);
                for (h.branches[0..bi]) |prev| {
                    if (std.mem.eql(u8, prev.root.id(), br.root.id())) {
                        break :blk .{ .err = .{
                            .parent = h.id,
                            .child = br.root.id(),
                            .slot = .root_core,
                            .rule = .rule1_role_and_arity,
                            .reason = "horizontal branch root ids must be distinct",
                        } };
                    }
                    const prev_end: u64 = @as(u64, prev.tg_offset) + @as(u64, prev.tg_count);
                    const overlaps = (@as(u64, br.tg_offset) < prev_end) and (@as(u64, prev.tg_offset) < br_end);
                    if (overlaps) {
                        break :blk .{ .err = .{
                            .parent = h.id,
                            .child = br.root.id(),
                            .slot = .root_core,
                            .rule = .rule2_granularity_and_tile,
                            .reason = "horizontal branch [tg_offset, tg_offset + tg_count) partitions must be disjoint",
                        } };
                    }
                }

                const res = switch (validateRoot(br.root, order, backend_limit)) {
                    .ok => |v| v,
                    .err => |e| break :blk .{ .err = e },
                };
                total_nodes += res.node_count;
                avail = avail.intersect(res.available_backends);

                var collector: HorizBufCollector = .{
                    .seen = &seen_bufs,
                    .count = &seen_buf_count,
                    .parent_id = h.id,
                    .branch_id = br.root.id(),
                };
                walk(br.root, &collector);
                if (collector.fail) |f| break :blk .{ .err = f };
            }

            const total_bindings = seen_buf_count + 1;
            if (total_bindings > c.maxBufferBindings(backend_limit)) {
                break :blk .{ .err = .{
                    .parent = h.id,
                    .child = h.id,
                    .slot = .root_core,
                    .rule = .rule5_operands_and_bindings,
                    .reason = "horizontal combined buffer bindings (including Params) exceed backend limit",
                } };
            }

            break :blk .{ .ok = .{
                .node_count = total_nodes,
                .buffer_count = total_bindings,
                .available_backends = avail,
                .stage_count = 1,
            } };
        },
    };
}

/// Comptime-only gate: fails compilation with `{ parent, child, slot, rule, reason }` on any violation.
pub fn assertValidGraph(
    comptime graph: Graph,
    comptime order: c.MathOrder,
    comptime backend: c.BackendKind,
) ValidatedSummary {
    comptime {
        @setEvalBranchQuota(200_000);
        switch (validateGraph(graph, order, backend)) {
            .ok => |s| {
                switch (checkBackendAvailability(graph, backend)) {
                    .ok => return s,
                    .missing => |m| @compileError(std.fmt.comptimePrint(
                        "KernelGroup backend unavailable: graph={s} missing_node={s} backend={s}",
                        .{ m.graph_id, m.missing_node_id, @tagName(m.backend) },
                    )),
                }
            },
            .err => |f| @compileError(std.fmt.comptimePrint(
                "KernelGroup edge invalid: parent={s} child={s} slot={s} rule={s} reason={s}",
                .{ f.parent, f.child, @tagName(f.slot), @tagName(f.rule), f.reason },
            )),
        }
    }
}

const AvailabilityVisitor = struct {
    graph_id: []const u8,
    backend: c.BackendKind,
    missing: ?AvailabilityFailure,

    pub fn onRoot(self: *AvailabilityVisitor, root: Root) void {
        if (!root.impls().mask().contains(self.backend)) {
            self.missing = .{
                .graph_id = self.graph_id,
                .missing_node_id = root.id(),
                .backend = self.backend,
            };
        }
    }

    pub fn onOverflow(self: *AvailabilityVisitor, _: []const u8, _: c.SlotKind, node: *const KernelNode) void {
        if (self.missing != null) return;
        self.missing = .{
            .graph_id = self.graph_id,
            .missing_node_id = node.id,
            .backend = self.backend,
        };
    }

    pub fn onNodeEnter(self: *AvailabilityVisitor, info: WalkNodeInfo) bool {
        if (self.missing != null) return false;
        if (!info.node.impls.mask().contains(self.backend)) {
            self.missing = .{
                .graph_id = self.graph_id,
                .missing_node_id = info.node.id,
                .backend = self.backend,
            };
            return false;
        }
        return true;
    }
};

/// Fail-closed per-backend availability intersection: names the exact missing node on failure.
pub fn checkBackendAvailability(graph: Graph, backend: c.BackendKind) AvailabilityResult {
    return switch (graph) {
        .single => |r| blk: {
            var v: AvailabilityVisitor = .{
                .graph_id = r.id(),
                .backend = backend,
                .missing = null,
            };
            walk(r, &v);
            break :blk if (v.missing) |m| .{ .missing = m } else .ok;
        },
        .two_stage => |ts| blk: {
            var v1: AvailabilityVisitor = .{ .graph_id = ts.id, .backend = backend, .missing = null };
            walk(ts.stage1, &v1);
            if (v1.missing) |m| break :blk .{ .missing = m };
            var v2: AvailabilityVisitor = .{ .graph_id = ts.id, .backend = backend, .missing = null };
            walk(ts.stage2, &v2);
            break :blk if (v2.missing) |m| .{ .missing = m } else .ok;
        },
        .horizontal => |h| blk: {
            for (h.branches) |br| {
                var v: AvailabilityVisitor = .{ .graph_id = h.id, .backend = backend, .missing = null };
                walk(br.root, &v);
                if (v.missing) |m| break :blk .{ .missing = m };
            }
            break :blk .ok;
        },
    };
}

const CpuRefVisitor = struct {
    ctx: *CpuRefContext,

    pub fn onOverflow(_: *CpuRefVisitor, _: []const u8, _: c.SlotKind, _: *const KernelNode) anyerror!void {
        return error.TreeDepthExceeded;
    }

    pub fn onNodeInOrder(self: *CpuRefVisitor, info: WalkNodeInfo) anyerror!void {
        try info.node.cpu_ref(self.ctx);
    }

    pub fn onCore(self: *CpuRefVisitor, root: Root) anyerror!void {
        try root.cpuRef()(self.ctx);
    }
};

/// Deterministic composed `cpu_ref` traversal for composition-order verification.
pub fn runComposedCpuRef(graph: Graph, ctx: *CpuRefContext) anyerror!void {
    switch (graph) {
        .single => |r| {
            var v: CpuRefVisitor = .{ .ctx = ctx };
            try walk(r, &v);
        },
        .two_stage => |ts| {
            var v1: CpuRefVisitor = .{ .ctx = ctx };
            try walk(ts.stage1, &v1);
            var v2: CpuRefVisitor = .{ .ctx = ctx };
            try walk(ts.stage2, &v2);
        },
        .horizontal => |h| {
            for (h.branches) |br| {
                var v: CpuRefVisitor = .{ .ctx = ctx };
                try walk(br.root, &v);
            }
        },
    }
}

test "tree: RuleId unknown integer fails closed" {
    try std.testing.expectError(c.ParseError.UnknownEnumValue, RuleId.fromInt(99));
}

test "tree: ValueType.vec, generalized tee_store, and index_map slots validate positive and fail closed on negatives" {
    const graphs_mod = @import("graphs.zig");
    const base_map = graphs_mod.graph_smoke_map_identity.single.map;
    const all_be = graphs_mod.ALL_BACKENDS;
    const vt_u32: c.ValueType = .{ .dtype = .uint32 };
    const vt_i32: c.ValueType = .{ .dtype = .int32 };
    const vt_f32: c.ValueType = .{ .dtype = .float32 };
    const vt_bf16: c.ValueType = .{ .dtype = .bfloat16 };
    const vt_bf16x8: c.ValueType = .{ .vec = .{ .elem = .bfloat16, .lanes = 8 } };
    const vt_bad_vec: c.ValueType = .{ .vec = .{ .elem = .bfloat16, .lanes = 2 } };
    const noop_ref = base_map.cpu_ref;

    const idx_node: KernelNode = KernelNode.init("test_src_idx", .{
        .role = .index_map,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &.{.{ .m = 1, .n = 64, .k = 16 }},
        .type_pairs = &.{.{ .in = vt_u32, .out = vt_i32 }},
        .width_ratio = .{ .in_width = 1, .out_width = 1 },
        .output_transform = .none,
        .operands = &.{
            .{ .name = "slot_map", .spec = .{ .buffer_ro = .{ .value_type = vt_i32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = false, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "TestSrcIdxMap",
        .cpp_header = "fusion/map_core.qkh.hpp",
    }, noop_ref, all_be, null, null);

    // 1a. Unconsumed index slot on base MapCore (`consumed_slots.src_index == false`) fails closed (rule1).
    var m_unconsumed = base_map;
    m_unconsumed.index_slots.src_index = &idx_node;
    switch (validateGraph(.{ .single = .{ .map = m_unconsumed } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| try std.testing.expectEqual(RuleId.rule1_role_and_arity, e.rule),
    }

    // 1b. Valid index_map (in_arity=0 -> i32) passes when core explicitly declares `consumed_slots.src_index = true`.
    var m_ok = base_map;
    m_ok.consumed_slots.src_index = true;
    m_ok.index_slots.src_index = &idx_node;
    try std.testing.expect(validateGraph(.{ .single = .{ .map = m_ok } }, .fast_lossless, .metal) == .ok);

    // 2. index_map returning f32 fails closed (rule3).
    var bad_idx_type = idx_node;
    bad_idx_type.contract.type_pairs = &.{.{ .in = vt_u32, .out = vt_f32 }};
    var m_bad_idx = m_ok;
    m_bad_idx.index_slots.src_index = &bad_idx_type;
    switch (validateGraph(.{ .single = .{ .map = m_bad_idx } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| try std.testing.expectEqual(RuleId.rule3_type_pair_width_transform, e.rule),
    }

    // 3. index_map with writable buffer fails closed (rule5).
    var bad_idx_rw = idx_node;
    bad_idx_rw.contract.operands = &.{
        .{ .name = "bad_rw", .spec = .{ .buffer_rw = .{ .value_type = vt_i32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
    };
    m_bad_idx.index_slots.src_index = &bad_idx_rw;
    switch (validateGraph(.{ .single = .{ .map = m_bad_idx } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| try std.testing.expectEqual(RuleId.rule5_operands_and_bindings, e.rule),
    }

    // 4. Heterogeneous tee_store (i32 + f32, out_arity=2) passes when both out dtypes are in type_pairs,
    //    and fails closed when an undeclared bf16 writable buffer is added.
    const het_tee: KernelNode = KernelNode.init("test_het_tee", .{
        .role = .tee_store,
        .in_arity = 1,
        .out_arity = 2,
        .granularity = .element,
        .supported_tiles = &.{.{ .m = 1, .n = 64, .k = 16 }},
        .type_pairs = &.{
            .{ .in = vt_i32, .out = vt_i32 },
            .{ .in = vt_f32, .out = vt_f32 },
        },
        .width_ratio = .{ .in_width = 1, .out_width = 1 },
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out_id", .spec = .{ .buffer_wo = .{ .value_type = vt_i32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "out_val", .spec = .{ .buffer_wo = .{ .value_type = vt_f32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = false, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "TestHetTeeStore",
        .cpp_header = "fusion/map_core.qkh.hpp",
    }, noop_ref, all_be, null, null);

    var m_tee = base_map;
    m_tee.slots.store = &het_tee;
    m_tee.slot_contracts.store.accepted_type_pairs = &.{.{ .in = vt_f32, .out = vt_f32 }};
    try std.testing.expect(validateGraph(.{ .single = .{ .map = m_tee } }, .fast_lossless, .metal) == .ok);

    var bad_tee = het_tee;
    bad_tee.contract.operands = &.{
        .{ .name = "out_id", .spec = .{ .buffer_wo = .{ .value_type = vt_i32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        .{ .name = "out_bad", .spec = .{ .buffer_wo = .{ .value_type = vt_bf16, .addr_space = .device_global, .index_domain = .row } }, .required = true },
    };
    m_tee.slots.store = &bad_tee;
    switch (validateGraph(.{ .single = .{ .map = m_tee } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| try std.testing.expectEqual(RuleId.rule3_type_pair_width_transform, e.rule),
    }

    // 5. ValueType.vec (bf16x8 -> bf16 buffer) passes; unsupported lane-2 vec fails closed; .vec on BufferOperand fails closed.
    const vec_store: KernelNode = KernelNode.init("test_vec_store", .{
        .role = .hook_epilogue,
        .in_arity = 1,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &.{.{ .m = 1, .n = 64, .k = 16 }},
        .type_pairs = &.{.{ .in = vt_bf16x8, .out = vt_bf16x8 }},
        .width_ratio = .{ .in_width = 1, .out_width = 1 },
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out_v", .spec = .{ .buffer_wo = .{ .value_type = vt_bf16, .addr_space = .device_global, .index_domain = .element } }, .required = true },
        },
        .needs_context = .{ .row_idx = false, .col_idx = true, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "TestVecStore",
        .cpp_header = "fusion/map_core.qkh.hpp",
    }, noop_ref, all_be, null, null);

    var vec_in = base_map.slots.in.*;
    vec_in.id = "test_vec_in";
    vec_in.contract.cpp_symbol = "TestVecIn";
    vec_in.contract.type_pairs = &.{.{ .in = vt_bf16x8, .out = vt_bf16x8 }};

    var m_vec = base_map;
    m_vec.contract.type_pairs = &.{.{ .in = vt_bf16x8, .out = vt_bf16x8 }};
    m_vec.slots.in = &vec_in;
    m_vec.slots.store = &vec_store;
    m_vec.slot_contracts.in.accepted_type_pairs = &.{.{ .in = vt_bf16x8, .out = vt_bf16x8 }};
    m_vec.slot_contracts.store.accepted_type_pairs = &.{.{ .in = vt_bf16x8, .out = vt_bf16x8 }};
    try std.testing.expect(validateGraph(.{ .single = .{ .map = m_vec } }, .fast_lossless, .metal) == .ok);

    var bad_vec_store = vec_store;
    bad_vec_store.contract.type_pairs = &.{.{ .in = vt_bad_vec, .out = vt_bad_vec }};
    m_vec.slots.store = &bad_vec_store;
    switch (validateGraph(.{ .single = .{ .map = m_vec } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| try std.testing.expectEqual(RuleId.rule3_type_pair_width_transform, e.rule),
    }

    var bad_vec_buf = vec_store;
    bad_vec_buf.contract.operands = &.{
        .{ .name = "out_v", .spec = .{ .buffer_wo = .{ .value_type = vt_bf16x8, .addr_space = .device_global, .index_domain = .element } }, .required = true },
    };
    m_vec.slots.store = &bad_vec_buf;
    switch (validateGraph(.{ .single = .{ .map = m_vec } }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| try std.testing.expectEqual(RuleId.rule5_operands_and_bindings, e.rule),
    }
}

test "tree: fn_const_params validation accepts u32/i32 scalars and refuses unknown, duplicate, f32, or overflow" {
    const graphs = @import("graphs.zig");
    const base_scaled = graphs.graph_smoke_map_scaled.single; // scalars: total_elems (u32), scale (f32)

    // 1. Valid u32 scalar opt-in passes.
    try std.testing.expect(validateGraph(.{ .single = base_scaled.withFnConstParams(&.{"total_elems"}) }, .fast_lossless, .metal) == .ok);

    // 2. Unknown field name fails closed.
    switch (validateGraph(.{ .single = base_scaled.withFnConstParams(&.{"no_such_param"}) }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| try std.testing.expectEqual(RuleId.rule5_operands_and_bindings, e.rule),
    }

    // 3. Duplicate field name fails closed.
    switch (validateGraph(.{ .single = base_scaled.withFnConstParams(&.{ "total_elems", "total_elems" }) }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| try std.testing.expectEqual(RuleId.rule5_operands_and_bindings, e.rule),
    }

    // 4. scalar_f32 field fails closed (Metal FnConstants supports bool/i32/u32 only).
    switch (validateGraph(.{ .single = base_scaled.withFnConstParams(&.{"scale"}) }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| try std.testing.expectEqual(RuleId.rule5_operands_and_bindings, e.rule),
    }

    // 5. Exceeding FnConstants.capacity fails closed.
    const too_many: [c.MAX_FN_CONSTANTS + 1][]const u8 = @splat("total_elems");
    switch (validateGraph(.{ .single = base_scaled.withFnConstParams(&too_many) }, .fast_lossless, .metal)) {
        .ok => return error.ExpectedFailure,
        .err => |e| try std.testing.expectEqual(RuleId.rule5_operands_and_bindings, e.rule),
    }
}
