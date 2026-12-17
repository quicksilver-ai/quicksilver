// SPDX-License-Identifier: Apache-2.0
//! Comptime KernelGroup binary tree, named multi-input core slots, 6-rule edge validator,
//! per-backend availability intersection, and composed CPU composition-order runner
//! (`quickgroup-fusion`, FUS-1, #221/#223/#249).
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
pub const GemvSlots = struct {
    act: ?*const KernelNode,
    act_prepass: ?*const KernelNode,
    weight: *const KernelNode,
    k_fold: ?*const KernelNode,
    store: ?*const KernelNode,
};

pub const GemvSlotContracts = struct {
    act: c.SlotContract,
    act_prepass: c.SlotContract,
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
            .gemv => |g| g.id,
            .map => |m| m.id,
            .rope => |r| r.id,
        };
    }

    pub fn contract(self: Root) c.NodeContract {
        return switch (self) {
            .gemv => |g| g.contract,
            .map => |m| m.contract,
            .rope => |r| r.contract,
        };
    }

    pub fn impls(self: Root) c.BackendImpls {
        return switch (self) {
            .gemv => |g| g.impls,
            .map => |m| m.impls,
            .rope => |r| r.impls,
        };
    }
};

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
        .store => role == .hook_epilogue and in_arity == 1,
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
    return null;
}

/// Validate a single `parent -> child` edge against all 6 Phase 1 rules (#223 / #249 R02-R03).
pub fn validateEdge(
    parent_id: []const u8,
    slot: c.SlotContract,
    child: *const KernelNode,
    order: c.MathOrder,
) ?ValidationFailure {
    const nc = child.contract;

    // Rule 6 (.mlx structural gate): checked first on any edge with zero node-flag reads.
    if (order == .mlx) {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot.kind,
            .rule = .rule6_schedule_and_math_order,
            .reason = "mlx math order refused until OpContract unfused output dtypes and ledger evidence exist",
        };
    }

    // Rule 1: slot role & arity.
    if (!roleAllowedInSlot(nc.role, nc.in_arity, slot.kind)) {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot.kind,
            .rule = .rule1_role_and_arity,
            .reason = "child role or in_arity not allowed in slot",
        };
    }

    if (checkNodeSelf(parent_id, child.id, slot.kind, nc, order)) |fail| return fail;

    // Rule 2: strict granularity equality + non-empty tile intersection + loader block divisibility.
    if (nc.granularity != slot.accepted_granularity) {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot.kind,
            .rule = .rule2_granularity_and_tile,
            .reason = "granularity mismatch (strict equality required)",
        };
    }
    if (findMatchingTile(nc, slot) == null) {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot.kind,
            .rule = .rule2_granularity_and_tile,
            .reason = "empty tile intersection or loader block_m/block_k does not divide tile",
        };
    }

    // Rule 3: value type pair, width ratio & output transform.
    if (findMatchingTypePair(nc.type_pairs, slot.accepted_type_pairs) == null) {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot.kind,
            .rule = .rule3_type_pair_width_transform,
            .reason = "no matching (in -> out) TypePair",
        };
    }
    if (!nc.width_ratio.eql(slot.accepted_width_ratio)) {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot.kind,
            .rule = .rule3_type_pair_width_transform,
            .reason = "width_ratio mismatch",
        };
    }
    if (!slot.accepted_transforms.contains(nc.output_transform)) {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot.kind,
            .rule = .rule3_type_pair_width_transform,
            .reason = "output_transform not accepted by consumer slot",
        };
    }

    // Rule 4: context availability (`child.needs_context <= slot.available_context`).
    if (!nc.needs_context.isSubsetOf(slot.available_context)) {
        return .{
            .parent = parent_id,
            .child = child.id,
            .slot = slot.kind,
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
                .slot = slot.kind,
                .rule = .rule5_operands_and_bindings,
                .reason = "operand value_type disallowed by slot constraints",
            };
        }
        if (!slot.operand_constraints.allowed_addr_spaces.contains(buf.addr_space)) {
            return .{
                .parent = parent_id,
                .child = child.id,
                .slot = slot.kind,
                .rule = .rule5_operands_and_bindings,
                .reason = "operand addr_space disallowed by slot constraints",
            };
        }
        if (!slot.operand_constraints.allowed_index_domains.contains(buf.index_domain)) {
            return .{
                .parent = parent_id,
                .child = child.id,
                .slot = slot.kind,
                .rule = .rule5_operands_and_bindings,
                .reason = "operand index_domain disallowed by slot constraints",
            };
        }
        buf_count += 1;
        if (buf_count > slot.operand_constraints.max_buffers) {
            return .{
                .parent = parent_id,
                .child = child.id,
                .slot = slot.kind,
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
            .slot = slot.kind,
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
    kind: c.SlotKind,
) c.SlotContract {
    return .{
        .kind = kind,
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
    slot: c.SlotContract,
    node: *const KernelNode,
    expected_pair: ?c.TypePair,
    order: c.MathOrder,
    depth: usize,
    node_count: *usize,
    buf_count: *usize,
    avail_mask: *c.BackendMask,
) ?ValidationFailure {
    if (depth >= MAX_CHAIN_DEPTH) {
        return .{
            .parent = parent_id,
            .child = node.id,
            .slot = slot.kind,
            .rule = .rule1_role_and_arity,
            .reason = "tree depth exceeded MAX_CHAIN_DEPTH (possible cycle)",
        };
    }

    if (validateEdge(parent_id, slot, node, order)) |fail| return fail;

    const matched_pair = expected_pair orelse
        (findMatchingTypePair(node.contract.type_pairs, slot.accepted_type_pairs) orelse
            return .{
                .parent = parent_id,
                .child = node.id,
                .slot = slot.kind,
                .rule = .rule3_type_pair_width_transform,
                .reason = "no matching (in -> out) TypePair",
            });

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
        const pro_slot = chainSlotFor(node.contract, slot, .prologue_chain);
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
        if (validateSubtree(node.id, pro_slot, pro, pro_pair, order, depth + 1, node_count, buf_count, avail_mask)) |fail| {
            return fail;
        }
    } else if (slot.kind == .weight or slot.kind == .map_in or slot.kind == .prologue_chain) {
        if (node.contract.in_arity != 0) {
            return .{
                .parent = parent_id,
                .child = node.id,
                .slot = slot.kind,
                .rule = .rule1_role_and_arity,
                .reason = "loader chain must terminate at a source_loader (in_arity=0)",
            };
        }
    }

    if (node.epilogue) |epi| {
        const epi_slot = chainSlotFor(node.contract, slot, .epilogue_chain);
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
        if (validateSubtree(node.id, epi_slot, epi, epi_pair, order, depth + 1, node_count, buf_count, avail_mask)) |fail| {
            return fail;
        }
    }

    return null;
}

fn validateRoot(
    root: Root,
    order: c.MathOrder,
    backend_limit: c.BackendKind,
) ValidationOutcome {
    var node_count: usize = 1;
    var buf_count: usize = countBuffers(root.contract().operands);
    var avail_mask: c.BackendMask = root.impls().mask();

    if (checkNodeSelf(root.id(), root.id(), .store, root.contract(), order)) |fail| {
        return .{ .err = fail };
    }

    switch (root) {
        .gemv => |g| {
            if (g.slots.act) |act| {
                if (validateSubtree(g.id, g.slot_contracts.act, act, null, order, 0, &node_count, &buf_count, &avail_mask)) |f| {
                    return .{ .err = f };
                }
            }
            if (g.slots.act_prepass) |pre| {
                if (validateSubtree(g.id, g.slot_contracts.act_prepass, pre, null, order, 0, &node_count, &buf_count, &avail_mask)) |f| {
                    return .{ .err = f };
                }
            }
            if (validateSubtree(g.id, g.slot_contracts.weight, g.slots.weight, null, order, 0, &node_count, &buf_count, &avail_mask)) |f| {
                return .{ .err = f };
            }
            if (g.slots.k_fold) |kf| {
                if (validateSubtree(g.id, g.slot_contracts.k_fold, kf, null, order, 0, &node_count, &buf_count, &avail_mask)) |f| {
                    return .{ .err = f };
                }
            }
            if (g.slots.store) |st| {
                if (validateSubtree(g.id, g.slot_contracts.store, st, null, order, 0, &node_count, &buf_count, &avail_mask)) |f| {
                    return .{ .err = f };
                }
            }
        },
        .map => |m| {
            if (validateSubtree(m.id, m.slot_contracts.in, m.slots.in, null, order, 0, &node_count, &buf_count, &avail_mask)) |f| {
                return .{ .err = f };
            }
            if (validateSubtree(m.id, m.slot_contracts.store, m.slots.store, null, order, 0, &node_count, &buf_count, &avail_mask)) |f| {
                return .{ .err = f };
            }
        },
        .rope => |r| {
            if (r.slots.epilogue) |epi| {
                if (validateSubtree(r.id, r.slot_contracts.epilogue, epi, null, order, 0, &node_count, &buf_count, &avail_mask)) |f| {
                    return .{ .err = f };
                }
            }
        },
    }

    // Reserve +1 buffer binding for the generated Params constant buffer.
    const total_bindings = buf_count + 1;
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
        .node_count = node_count,
        .buffer_count = total_bindings,
        .available_backends = avail_mask,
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
    switch (root) {
        .gemv => |g| {
            if (g.slots.act) |n| if (findMissingBackendInSubtree(graph_id, n, backend, 0)) |m| return m;
            if (g.slots.act_prepass) |n| if (findMissingBackendInSubtree(graph_id, n, backend, 0)) |m| return m;
            if (findMissingBackendInSubtree(graph_id, g.slots.weight, backend, 0)) |m| return m;
            if (g.slots.k_fold) |n| if (findMissingBackendInSubtree(graph_id, n, backend, 0)) |m| return m;
            if (g.slots.store) |n| if (findMissingBackendInSubtree(graph_id, n, backend, 0)) |m| return m;
        },
        .map => |m| {
            if (findMissingBackendInSubtree(graph_id, m.slots.in, backend, 0)) |miss| return miss;
            if (findMissingBackendInSubtree(graph_id, m.slots.store, backend, 0)) |miss| return miss;
        },
        .rope => |r| {
            if (r.slots.epilogue) |n| if (findMissingBackendInSubtree(graph_id, n, backend, 0)) |m| return m;
        },
    }
    return null;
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
    switch (root) {
        .gemv => |g| {
            if (g.slots.act_prepass) |n| try runNodeChainCpuRef(n, ctx, 0);
            if (g.slots.act) |n| try runNodeChainCpuRef(n, ctx, 0);
            try runNodeChainCpuRef(g.slots.weight, ctx, 0);
            if (g.slots.k_fold) |n| try runNodeChainCpuRef(n, ctx, 0);
            try g.cpu_ref(ctx);
            if (g.slots.store) |n| try runNodeChainCpuRef(n, ctx, 0);
        },
        .map => |m| {
            try runNodeChainCpuRef(m.slots.in, ctx, 0);
            try m.cpu_ref(ctx);
            try runNodeChainCpuRef(m.slots.store, ctx, 0);
        },
        .rope => |r| {
            try r.cpu_ref(ctx);
            if (r.slots.epilogue) |n| try runNodeChainCpuRef(n, ctx, 0);
        },
    }
}

pub fn runComposedCpuRef(graph: Graph, ctx: *CpuRefContext) anyerror!void {
    switch (graph) {
        .single => |r| try runRootCpuRef(r, ctx),
    }
}

test "tree: VL-E1 R02 RuleId unknown integer fails closed (M2)" {
    try std.testing.expectError(c.ParseError.UnknownEnumValue, RuleId.fromInt(99));
}
