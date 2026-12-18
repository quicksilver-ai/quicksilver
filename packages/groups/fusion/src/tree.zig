// SPDX-License-Identifier: Apache-2.0
//! Comptime KernelGroup binary tree, named multi-input core slots, 6-rule edge validator,
//! single `@typeInfo`-driven slot walker, per-backend availability intersection, and
//! composed CPU composition-order runner (`quickgroup-fusion`, FUS-1, #221/#223/#249).
//!
//! Phase 1 scope:
//! - Unary binary `KernelNode` (`prologue` / `epilogue`) + named core slots (`GemvCore`,
//!   `MapCore`, `RopeCore`). `Horizontal` and `TwoStage` composites live in FUS-4.
//! - Rules 1-5 + Rule 6 (`load_schedule` & `.mlx` structural refusal). Cross-lane and
//!   tail-safety rules return once G-AIR computes those facts from compiled AIR.

const std = @import("std");
const c = @import("contract.zig");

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

/// Unary / chainable compile-time binary tree node. ZERO default values (#249 R02).
pub const KernelNode = struct {
    id: []const u8,
    contract: c.NodeContract,
    cpu_ref: CpuRefFn,
    impls: c.BackendImpls,
    prologue: ?*const KernelNode,
    epilogue: ?*const KernelNode,
};

/// Named slots on a GEMV/Matmul core (zero positional swapping, zero defaults).
/// Field order matches deterministic pre-core -> post-core traversal order.
pub const GemvSlots = struct {
    act_prepass: ?*const KernelNode,
    act: ?*const KernelNode,
    weight: *const KernelNode,
    k_fold: ?*const KernelNode,
    store: ?*const KernelNode,
};

pub const GemvSlotContracts = struct {
    act_prepass: c.SlotContract,
    act: c.SlotContract,
    weight: c.SlotContract,
    k_fold: c.SlotContract,
    store: c.SlotContract,
};

pub const GemvCore = struct {
    id: []const u8,
    contract: c.NodeContract,
    cpu_ref: CpuRefFn,
    impls: c.BackendImpls,
    slots: GemvSlots,
    slot_contracts: GemvSlotContracts,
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
    cpu_ref: CpuRefFn,
    impls: c.BackendImpls,
    slots: MapSlots,
    slot_contracts: MapSlotContracts,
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
    cpu_ref: CpuRefFn,
    impls: c.BackendImpls,
    slots: RopeSlots,
    slot_contracts: RopeSlotContracts,
};

pub const Root = union(enum) {
    gemv: GemvCore,
    map: MapCore,
    rope: RopeCore,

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
};

pub const RootTag = std.meta.Tag(Root);

/// Single owner of slot identity: maps `(core_tag, slot_field_name)` -> `c.SlotKind`.
/// Adding a slot field without mapping it here is a Zig compile error (never fail-open).
pub fn slotKindForField(comptime core_tag: RootTag, comptime field_name: []const u8) c.SlotKind {
    return switch (core_tag) {
        .gemv => if (std.mem.eql(u8, field_name, "act_prepass"))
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
        .map => if (std.mem.eql(u8, field_name, "in"))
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

// Comptime proof that every `Root` core's `slots` and `slot_contracts` have identical fields
// and every field maps through `slotKindForField`.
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
        for (s_names, c_names) |sn, cn| {
            if (!std.mem.eql(u8, sn, cn)) {
                @compileError("slots/slot_contracts field name mismatch on " ++ tag_name ++ ": " ++ sn ++ " vs " ++ cn);
            }
            _ = slotKindForField(tag, sn);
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

/// Single `@typeInfo`-driven slot walker shared across validation, availability, CPU ref,
/// host `Params` collection, and C++14 codegen (zero duplicated per-core slot switches).
/// `visitFn` signature: `fn (ctx: anytype, comptime field_name: []const u8, comptime kind: c.SlotKind, slot: c.SlotContract, child: ?*const KernelNode) void`.
pub fn forEachRootSlot(root: Root, ctx: anytype, comptime visitFn: anytype) void {
    switch (root) {
        inline else => |core, core_tag| {
            const field_names = @typeInfo(@TypeOf(core.slots)).@"struct".field_names;
            inline for (field_names) |fname| {
                const kind = comptime slotKindForField(core_tag, fname);
                const slot_contract: c.SlotContract = @field(core.slot_contracts, fname);
                const child_opt = slotValueAsOpt(@field(core.slots, fname));
                visitFn(ctx, fname, kind, slot_contract, child_opt);
            }
        },
    }
}

/// Error-propagating variant of `forEachRootSlot` for I/O and CPU composition traversal.
pub fn visitRootSlots(root: Root, ctx: anytype, comptime visitFn: anytype) anyerror!void {
    switch (root) {
        inline else => |core, core_tag| {
            const field_names = @typeInfo(@TypeOf(core.slots)).@"struct".field_names;
            inline for (field_names) |fname| {
                const kind = comptime slotKindForField(core_tag, fname);
                const slot_contract: c.SlotContract = @field(core.slot_contracts, fname);
                const child_opt = slotValueAsOpt(@field(core.slots, fname));
                try visitFn(ctx, fname, kind, slot_contract, child_opt);
            }
        },
    }
}

/// Phase 1 graph wrapper (`Horizontal` and `TwoStage` composites are added in FUS-4).
pub const Graph = union(enum) {
    single: Root,

    pub fn id(self: Graph) []const u8 {
        return switch (self) {
            .single => |r| r.id(),
        };
    }

    pub fn stageCount(self: Graph) u8 {
        return switch (self) {
            .single => 1,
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

pub const MAX_CHAIN_DEPTH: usize = 16;

fn roleAllowedInSlot(role: c.NodeRole, in_arity: u8, slot: c.SlotKind) bool {
    return switch (slot) {
        .weight, .map_in => (role == .source_loader and in_arity == 0) or (role == .hook_prologue and in_arity == 1),
        .act => role == .hook_prologue and in_arity == 1,
        .act_prepass => role == .prepass_reduce and in_arity == 1,
        .k_fold => role == .k_fold and in_arity == 1,
        .store, .rope_epilogue => role == .hook_epilogue and in_arity == 1,
        .prologue_chain => (role == .source_loader and in_arity == 0) or (role == .hook_prologue and in_arity == 1),
        .epilogue_chain => role == .hook_epilogue and in_arity == 1,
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
/// Used by both `validateEdge` and `codegen.emitRootHeader` so `CheckSig` never drifts from validation.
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

fn corePairCompatibleWithSlot(core_tp: c.TypePair, slot_kind: c.SlotKind, child_tp: c.TypePair) bool {
    return switch (slot_kind) {
        .act, .map_in => child_tp.out.eql(core_tp.in),
        .act_prepass => child_tp.in.eql(core_tp.in),
        .weight => child_tp.out.eql(core_tp.out),
        .k_fold => child_tp.in.eql(core_tp.out) and child_tp.out.eql(core_tp.out),
        .store, .rope_epilogue => child_tp.in.eql(core_tp.out),
        .prologue_chain, .epilogue_chain => unreachable,
    };
}

/// Validate intrinsic Rule 5 operand invariants on ANY node (root cores and children alike):
/// - `buffer_rw` can NEVER reside in read-only `.constant` address space.
/// - Non-`.none` operand names must be non-empty and unique within the node.
fn validateNodeOperandInvariants(
    parent_id: []const u8,
    node_id: []const u8,
    slot_kind: c.SlotKind,
    operands: []const c.OperandDecl,
) ?ValidationFailure {
    for (operands, 0..) |op, i| {
        if (op.spec.role() == .none) continue;
        if (op.name.len == 0) {
            return .{
                .parent = parent_id,
                .child = node_id,
                .slot = slot_kind,
                .rule = .rule5_operands_and_bindings,
                .reason = "empty operand name",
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
        if (op.spec == .buffer_rw and op.spec.buffer_rw.addr_space == .constant) {
            return .{
                .parent = parent_id,
                .child = node_id,
                .slot = slot_kind,
                .rule = .rule5_operands_and_bindings,
                .reason = "buffer_rw operand cannot reside in constant address space",
            };
        }
    }
    return null;
}

fn checkNodeSelf(
    parent_id: []const u8,
    node_id: []const u8,
    slot_kind: c.SlotKind,
    nc: c.NodeContract,
    order: c.MathOrder,
) ?ValidationFailure {
    // Structural .mlx refusal: reads NO node flags. Until OpContract unfused output dtypes
    // and ledger-recorded parity evidence exist, every .mlx request fails closed (Q1 / M4).
    if (order == .mlx) {
        return .{
            .parent = parent_id,
            .child = node_id,
            .slot = slot_kind,
            .rule = .rule6_schedule_and_math_order,
            .reason = "mlx math order refused until OpContract unfused output dtypes and ledger evidence exist",
        };
    }
    if (nc.out_arity != 1) {
        return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule1_role_and_arity, .reason = "Phase 1 nodes must declare out_arity == 1" };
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
    if (!nc.width_ratio.isValid()) {
        return .{ .parent = parent_id, .child = node_id, .slot = slot_kind, .rule = .rule3_type_pair_width_transform, .reason = "zero width_ratio dimension" };
    }
    if (validateNodeOperandInvariants(parent_id, node_id, slot_kind, nc.operands)) |fail| return fail;
    return null;
}

/// Validate a single `parent -> child` edge against all 6 Phase 1 rules (#223 / #249 R02-R03).
/// `slot_kind` is derived by the caller from the enclosing core's slot field name (single owner).
pub fn validateEdge(
    parent_id: []const u8,
    slot_kind: c.SlotKind,
    slot: c.SlotContract,
    child: *const KernelNode,
    order: c.MathOrder,
) ?ValidationFailure {
    const nc = child.contract;

    // Rule 1: slot role & arity.
    if (!roleAllowedInSlot(nc.role, nc.in_arity, slot_kind)) {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot_kind,
            .rule = .rule1_role_and_arity,
            .reason = "child role or in_arity not allowed in slot",
        };
    }

    // Single .mlx gate + node-self invariants (out_arity, tiles, type_pairs, width_ratio, operand invariants).
    if (checkNodeSelf(parent_id, child.id, slot_kind, nc, order)) |fail| return fail;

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

    // Rule 3: value type pair, width ratio & output transform.
    if (findMatchingTypePair(nc.type_pairs, slot.accepted_type_pairs) == null) {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot_kind,
            .rule = .rule3_type_pair_width_transform,
            .reason = "no matching (in -> out) TypePair",
        };
    }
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
    if (!nc.needs_context.isSubsetOf(slot.available_context)) {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot_kind,
            .rule = .rule4_context_availability,
            .reason = "child requires context fields unavailable in slot",
        };
    }

    // Rule 5: EVERY non-`.none` buffer operand checked regardless of `required` (#249 R03).
    var buf_count: u8 = 0;
    for (nc.operands) |op| {
        const buf = op.spec.buffer() orelse continue;
        if (!slot.operand_constraints.allowed_value_types.contains(buf.value_type)) {
            return .{
                .parent = parent_id,
                .child = child.id,
                .slot = slot_kind,
                .rule = .rule5_operands_and_bindings,
                .reason = "operand value_type disallowed by slot constraints",
            };
        }
        if (!slot.operand_constraints.allowed_addr_spaces.contains(buf.addr_space)) {
            return .{
                .parent = parent_id,
                .child = child.id,
                .slot = slot_kind,
                .rule = .rule5_operands_and_bindings,
                .reason = "operand addr_space disallowed by slot constraints",
            };
        }
        if (!slot.operand_constraints.allowed_index_domains.contains(buf.index_domain)) {
            return .{
                .parent = parent_id,
                .child = child.id,
                .slot = slot_kind,
                .rule = .rule5_operands_and_bindings,
                .reason = "operand index_domain disallowed by slot constraints",
            };
        }
        buf_count += 1;
        if (buf_count > slot.operand_constraints.max_buffers) {
            return .{
                .parent = parent_id,
                .child = child.id,
                .slot = slot_kind,
                .rule = .rule5_operands_and_bindings,
                .reason = "operand buffer count exceeds slot max_buffers",
            };
        }
    }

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

fn validateSubtree(
    parent_id: []const u8,
    slot_kind: c.SlotKind,
    slot: c.SlotContract,
    node: *const KernelNode,
    expected_pair: ?c.TypePair,
    order: c.MathOrder,
    depth: usize,
    node_count: *usize,
    buf_count: *usize,
    avail_mask: *c.BackendMask,
    out_matched_pair: ?*c.TypePair,
) ?ValidationFailure {
    if (depth >= MAX_CHAIN_DEPTH) {
        return .{
            .parent = parent_id,
            .child = node.id,
            .slot = slot_kind,
            .rule = .rule1_role_and_arity,
            .reason = "tree depth exceeded MAX_CHAIN_DEPTH (possible cycle)",
        };
    }

    if (validateEdge(parent_id, slot_kind, slot, node, order)) |fail| return fail;

    const matched_pair = expected_pair orelse
        (findMatchingTypePair(node.contract.type_pairs, slot.accepted_type_pairs) orelse
            return .{
                .parent = parent_id,
                .child = node.id,
                .slot = slot_kind,
                .rule = .rule3_type_pair_width_transform,
                .reason = "no matching (in -> out) TypePair",
            });
    if (out_matched_pair) |p| p.* = matched_pair;

    node_count.* += 1;
    buf_count.* += countBuffers(node.contract.operands);
    avail_mask.* = avail_mask.*.intersect(node.impls.mask());

    if (node.prologue) |pro| {
        if (node.contract.in_arity == 0) {
            return .{
                .parent = node.id,
                .child = pro.id,
                .slot = .prologue_chain,
                .rule = .rule1_role_and_arity,
                .reason = "source node (in_arity=0) cannot have a prologue child",
            };
        }
        const pro_slot = chainSlotFor(node.contract, slot);
        const pro_pair = findMatchingPrologueTypePair(
            pro.contract.type_pairs,
            pro_slot.accepted_type_pairs,
            matched_pair.in,
        ) orelse return .{
            .parent = node.id,
            .child = pro.id,
            .slot = .prologue_chain,
            .rule = .rule3_type_pair_width_transform,
            .reason = "prologue output ValueType does not match consumer input ValueType",
        };
        if (validateSubtree(node.id, .prologue_chain, pro_slot, pro, pro_pair, order, depth + 1, node_count, buf_count, avail_mask, null)) |fail| {
            return fail;
        }
    } else if (slot_kind == .weight or slot_kind == .map_in or slot_kind == .prologue_chain) {
        if (node.contract.in_arity != 0) {
            return .{
                .parent = parent_id,
                .child = node.id,
                .slot = slot_kind,
                .rule = .rule1_role_and_arity,
                .reason = "loader chain must terminate at a source_loader (in_arity=0)",
            };
        }
    }

    if (node.epilogue) |epi| {
        const epi_slot = chainSlotFor(node.contract, slot);
        const epi_pair = findMatchingEpilogueTypePair(
            epi.contract.type_pairs,
            epi_slot.accepted_type_pairs,
            matched_pair.out,
        ) orelse return .{
            .parent = node.id,
            .child = epi.id,
            .slot = .epilogue_chain,
            .rule = .rule3_type_pair_width_transform,
            .reason = "node output ValueType does not match epilogue input ValueType",
        };
        if (validateSubtree(node.id, .epilogue_chain, epi_slot, epi, epi_pair, order, depth + 1, node_count, buf_count, avail_mask, null)) |fail| {
            return fail;
        }
    }

    return null;
}

const MAX_ROOT_SLOTS: usize = 16;

const AttachedSlotEdge = struct {
    kind: c.SlotKind,
    child_id: []const u8,
    matched_pair: c.TypePair,
};

fn validateRoot(
    root: Root,
    order: c.MathOrder,
    backend_limit: c.BackendKind,
) ValidationOutcome {
    const core_contract = root.contract();
    if (checkNodeSelf(root.id(), root.id(), .store, core_contract, order)) |fail| {
        return .{ .err = fail };
    }

    const State = struct {
        root_id: []const u8,
        order: c.MathOrder,
        node_count: usize,
        buf_count: usize,
        avail_mask: c.BackendMask,
        failure: ?ValidationFailure,
        edges: [MAX_ROOT_SLOTS]AttachedSlotEdge,
        edge_count: usize,
    };
    var st: State = .{
        .root_id = root.id(),
        .order = order,
        .node_count = 1,
        .buf_count = countBuffers(core_contract.operands),
        .avail_mask = root.impls().mask(),
        .failure = null,
        .edges = undefined,
        .edge_count = 0,
    };

    forEachRootSlot(root, &st, struct {
        fn visit(
            s: *State,
            comptime _: []const u8,
            comptime kind: c.SlotKind,
            slot_contract: c.SlotContract,
            child_opt: ?*const KernelNode,
        ) void {
            if (s.failure != null) return;
            const child = child_opt orelse return;
            var matched: c.TypePair = undefined;
            if (validateSubtree(
                s.root_id,
                kind,
                slot_contract,
                child,
                null,
                s.order,
                0,
                &s.node_count,
                &s.buf_count,
                &s.avail_mask,
                &matched,
            )) |f| {
                s.failure = f;
                return;
            }
            if (s.edge_count < MAX_ROOT_SLOTS) {
                s.edges[s.edge_count] = .{
                    .kind = kind,
                    .child_id = child.id,
                    .matched_pair = matched,
                };
                s.edge_count += 1;
            }
        }
    }.visit);

    if (st.failure) |f| return .{ .err = f };

    // Rule 3 (core <-> slot TypePair compatibility): there must exist at least one core
    // TypePair consistent with EVERY attached slot's matched TypePair.
    var any_core_pair_fits = false;
    var first_mismatch_edge: ?AttachedSlotEdge = null;
    for (core_contract.type_pairs) |core_tp| {
        var all_ok = true;
        for (st.edges[0..st.edge_count]) |edge| {
            if (!corePairCompatibleWithSlot(core_tp, edge.kind, edge.matched_pair)) {
                all_ok = false;
                if (first_mismatch_edge == null) first_mismatch_edge = edge;
                break;
            }
        }
        if (all_ok) {
            any_core_pair_fits = true;
            break;
        }
    }
    if (!any_core_pair_fits) {
        const bad = first_mismatch_edge orelse AttachedSlotEdge{
            .kind = .store,
            .child_id = root.id(),
            .matched_pair = core_contract.type_pairs[0],
        };
        return .{ .err = .{
            .parent = root.id(),
            .child = bad.child_id,
            .slot = bad.kind,
            .rule = .rule3_type_pair_width_transform,
            .reason = "core type_pairs incompatible with slot matched TypePair",
        } };
    }

    // Reserve +1 buffer binding for the generated Params constant buffer.
    const total_bindings = st.buf_count + 1;
    if (total_bindings > c.maxBufferBindings(backend_limit)) {
        return .{ .err = .{
            .parent = root.id(),
            .child = root.id(),
            .slot = .store,
            .rule = .rule5_operands_and_bindings,
            .reason = "total graph buffer bindings (including Params) exceed backend limit",
        } };
    }

    return .{ .ok = .{
        .node_count = st.node_count,
        .buffer_count = total_bindings,
        .available_backends = st.avail_mask,
        .stage_count = 1,
    } };
}

/// Validate a complete `Graph` against all Phase 1 rules for a target `MathOrder` and `BackendKind`.
pub fn validateGraph(
    graph: Graph,
    order: c.MathOrder,
    backend_limit: c.BackendKind,
) ValidationOutcome {
    return switch (graph) {
        .single => |r| validateRoot(r, order, backend_limit),
    };
}

/// Comptime-only gate: fails compilation with `{ parent, child, slot, rule, reason }` on any violation.
pub fn assertValidGraph(
    comptime graph: Graph,
    comptime order: c.MathOrder,
    comptime backend: c.BackendKind,
) ValidatedSummary {
    comptime {
        @setEvalBranchQuota(20_000);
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

fn findMissingBackendInSubtree(
    graph_id: []const u8,
    node: *const KernelNode,
    backend: c.BackendKind,
    depth: usize,
) ?AvailabilityFailure {
    // Fail closed at MAX_CHAIN_DEPTH (#249 R02 / M10): never report available when truncated.
    if (depth >= MAX_CHAIN_DEPTH) {
        return .{ .graph_id = graph_id, .missing_node_id = node.id, .backend = backend };
    }
    if (!node.impls.mask().contains(backend)) {
        return .{ .graph_id = graph_id, .missing_node_id = node.id, .backend = backend };
    }
    if (node.prologue) |pro| {
        if (findMissingBackendInSubtree(graph_id, pro, backend, depth + 1)) |m| return m;
    }
    if (node.epilogue) |epi| {
        if (findMissingBackendInSubtree(graph_id, epi, backend, depth + 1)) |m| return m;
    }
    return null;
}

fn findMissingBackendInRoot(graph_id: []const u8, root: Root, backend: c.BackendKind) ?AvailabilityFailure {
    if (!root.impls().mask().contains(backend)) {
        return .{ .graph_id = graph_id, .missing_node_id = root.id(), .backend = backend };
    }
    const State = struct {
        graph_id: []const u8,
        backend: c.BackendKind,
        missing: ?AvailabilityFailure,
    };
    var st: State = .{ .graph_id = graph_id, .backend = backend, .missing = null };
    forEachRootSlot(root, &st, struct {
        fn visit(
            s: *State,
            comptime _: []const u8,
            comptime _: c.SlotKind,
            _: c.SlotContract,
            child_opt: ?*const KernelNode,
        ) void {
            if (s.missing != null) return;
            const child = child_opt orelse return;
            s.missing = findMissingBackendInSubtree(s.graph_id, child, s.backend, 0);
        }
    }.visit);
    return st.missing;
}

/// Fail-closed per-backend availability intersection: names the exact missing node on failure.
pub fn checkBackendAvailability(graph: Graph, backend: c.BackendKind) AvailabilityResult {
    return switch (graph) {
        .single => |r| if (findMissingBackendInRoot(r.id(), r, backend)) |m| .{ .missing = m } else .ok,
    };
}

/// Deterministic composed `cpu_ref` traversal for composition-order verification (prologue -> node -> epilogue).
pub fn runNodeChainCpuRef(node: *const KernelNode, ctx: *CpuRefContext, depth: usize) anyerror!void {
    if (depth >= MAX_CHAIN_DEPTH) return error.TreeDepthExceeded;
    if (node.prologue) |pro| try runNodeChainCpuRef(pro, ctx, depth + 1);
    try node.cpu_ref(ctx);
    if (node.epilogue) |epi| try runNodeChainCpuRef(epi, ctx, depth + 1);
}

fn runRootCpuRef(root: Root, ctx: *CpuRefContext) anyerror!void {
    const PhaseState = struct {
        phase: c.SlotPhase,
        cpu_ctx: *CpuRefContext,
    };
    var pre: PhaseState = .{ .phase = .pre_core, .cpu_ctx = ctx };
    try visitRootSlots(root, &pre, struct {
        fn visit(
            s: *PhaseState,
            comptime _: []const u8,
            comptime kind: c.SlotKind,
            _: c.SlotContract,
            child_opt: ?*const KernelNode,
        ) anyerror!void {
            if (comptime kind.phase() != .pre_core) return;
            const child = child_opt orelse return;
            try runNodeChainCpuRef(child, s.cpu_ctx, 0);
        }
    }.visit);

    try root.cpuRef()(ctx);

    var post: PhaseState = .{ .phase = .post_core, .cpu_ctx = ctx };
    try visitRootSlots(root, &post, struct {
        fn visit(
            s: *PhaseState,
            comptime _: []const u8,
            comptime kind: c.SlotKind,
            _: c.SlotContract,
            child_opt: ?*const KernelNode,
        ) anyerror!void {
            if (comptime kind.phase() != .post_core) return;
            const child = child_opt orelse return;
            try runNodeChainCpuRef(child, s.cpu_ctx, 0);
        }
    }.visit);
}

pub fn runComposedCpuRef(graph: Graph, ctx: *CpuRefContext) anyerror!void {
    switch (graph) {
        .single => |r| try runRootCpuRef(r, ctx),
    }
}

test "tree: VL-E1 R02 RuleId unknown integer fails closed (M2)" {
    try std.testing.expectError(c.ParseError.UnknownEnumValue, RuleId.fromInt(99));
}
