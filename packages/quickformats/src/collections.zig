//! MoE routed expert-collection grouping and intra-collection uniformity validation (`#181`).
//!
//! Groups the routed experts of one projection in one MoE layer (stacked 3D `[E, N, K]` or
//! per-expert 2D `[N, K]`) into validated `ExpertCollectionDescriptor`s while keeping shared
//! experts as standalone `WeightDescriptor`s. Every expert in a collection must share identical
//! encoding, logical shape, and scale layout; any mismatch fails with a `Diagnostic` naming the
//! exact offending tensor.

const std = @import("std");
const Allocator = std.mem.Allocator;
const desc = @import("descriptor.zig");

pub const WeightDescriptor = desc.WeightDescriptor;
pub const ExpertCollectionDescriptor = desc.ExpertCollectionDescriptor;
pub const StorageRefs = desc.StorageRefs;
pub const Diagnostic = desc.Diagnostic;

pub const GroupCollectionsResult = struct {
    arena: std.heap.ArenaAllocator,
    collections: []const ExpertCollectionDescriptor = &.{},
    standalone_weights: []const WeightDescriptor = &.{},
    diagnostics: []const Diagnostic = &.{},

    pub fn deinit(self: *GroupCollectionsResult) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn isOk(self: *const GroupCollectionsResult) bool {
        return self.diagnostics.len == 0;
    }
};

fn isSharedExpertName(name: []const u8) bool {
    return std.mem.indexOf(u8, name, "shared_expert") != null or
        std.mem.indexOf(u8, name, "shexp") != null;
}

fn isStackedRoutedExpertName(name: []const u8) bool {
    if (isSharedExpertName(name)) return false;
    return std.mem.indexOf(u8, name, ".experts.") != null or
        std.mem.indexOf(u8, name, ".switch_mlp.") != null or
        std.mem.indexOf(u8, name, "_exps.") != null;
}

const ParsedPerExpert = struct {
    prefix: []const u8,
    expert_idx: u32,
    suffix: []const u8,
};

/// Parse per-expert routed naming patterns such as:
/// - `model.layers.12.mlp.experts.0.gate_proj.weight`
/// - `blk.12.ffn_gate.0.weight`
fn parsePerExpertName(name: []const u8) ?ParsedPerExpert {
    if (isSharedExpertName(name)) return null;

    // Pattern 1: `...experts.<digits>.<suffix>`
    if (std.mem.indexOf(u8, name, ".experts.")) |pos| {
        const after = name[pos + ".experts.".len ..];
        const dot = std.mem.indexOfScalar(u8, after, '.') orelse return null;
        if (dot == 0) return null;
        const idx = std.fmt.parseInt(u32, after[0..dot], 10) catch return null;
        return .{
            .prefix = name[0 .. pos + ".experts.".len],
            .expert_idx = idx,
            .suffix = after[dot + 1 ..],
        };
    }

    // Pattern 2: GGUF per-expert `...ffn_<proj>.<digits>.weight`
    const gguf_markers = [_][]const u8{ ".ffn_gate.", ".ffn_up.", ".ffn_down.", ".ffn_gate_up." };
    for (gguf_markers) |marker| {
        if (std.mem.indexOf(u8, name, marker)) |pos| {
            const after = name[pos + marker.len ..];
            const dot = std.mem.indexOfScalar(u8, after, '.') orelse return null;
            if (dot == 0) return null;
            const idx = std.fmt.parseInt(u32, after[0..dot], 10) catch return null;
            return .{
                .prefix = name[0 .. pos + marker.len],
                .expert_idx = idx,
                .suffix = after[dot + 1 ..],
            };
        }
    }

    return null;
}

const IndexedExpert = struct {
    expert_idx: u32,
    weight: WeightDescriptor,
};

fn compareEncodingMismatch(base: desc.Encoding, cand: desc.Encoding, tensor_name: []const u8) ?Diagnostic {
    if (base.format != cand.format) {
        return .{
            .tensor_name = tensor_name,
            .field = "encoding.format",
            .reason = "expert encoding format differs from expert 0 in collection",
        };
    }
    if (base.format_version != cand.format_version) {
        return .{
            .tensor_name = tensor_name,
            .field = "encoding.format_version",
            .reason = "expert encoding format_version differs from expert 0 in collection",
        };
    }
    if (base.storage_layout != cand.storage_layout) {
        return .{
            .tensor_name = tensor_name,
            .field = "encoding.storage_layout",
            .reason = "expert storage_layout differs from expert 0 in collection",
        };
    }
    if (base.orientation != cand.orientation) {
        return .{
            .tensor_name = tensor_name,
            .field = "encoding.orientation",
            .reason = "expert orientation differs from expert 0 in collection",
        };
    }
    if (base.group_size != cand.group_size or base.block_m != cand.block_m or base.group_axis != cand.group_axis) {
        return .{
            .tensor_name = tensor_name,
            .field = "encoding.group_size",
            .reason = "expert block/group geometry differs from expert 0 in collection",
        };
    }
    if (!base.scale_contract.eql(cand.scale_contract)) {
        return .{
            .tensor_name = tensor_name,
            .field = "encoding.scale_contract",
            .reason = "expert scale layout/dtype/zero-point contract differs from expert 0 in collection",
        };
    }
    if (base.transform != cand.transform) {
        return .{
            .tensor_name = tensor_name,
            .field = "encoding.transform",
            .reason = "expert transform differs from expert 0 in collection",
        };
    }
    if (base.pack_order != cand.pack_order or base.rate_x8 != cand.rate_x8) {
        return .{
            .tensor_name = tensor_name,
            .field = "encoding.pack_order",
            .reason = "expert pack_order/rate differs from expert 0 in collection",
        };
    }
    return null;
}

/// Group detected `WeightDescriptor`s into validated routed `ExpertCollectionDescriptor`s
/// plus remaining standalone `WeightDescriptor`s (including shared experts).
pub fn groupExpertCollections(
    allocator: Allocator,
    weights: []const WeightDescriptor,
) !GroupCollectionsResult {
    var result: GroupCollectionsResult = .{ .arena = std.heap.ArenaAllocator.init(allocator) };
    errdefer result.deinit();
    const a = result.arena.allocator();

    var collections: std.ArrayListUnmanaged(ExpertCollectionDescriptor) = .empty;
    var standalone: std.ArrayListUnmanaged(WeightDescriptor) = .empty;
    var diags: std.ArrayListUnmanaged(Diagnostic) = .empty;

    var groups: std.StringArrayHashMapUnmanaged(std.ArrayListUnmanaged(IndexedExpert)) = .empty;
    defer {
        for (groups.values()) |*list| list.deinit(allocator);
        groups.deinit(allocator);
    }

    for (weights) |wd| {
        // Case 1: Stacked 3D routed expert tensor `[E, N, K]`.
        if (wd.logical_ndim == 3 and isStackedRoutedExpertName(wd.name)) {
            const num_experts = std.math.cast(u32, wd.logical_shape[0]) orelse {
                try diags.append(a, .{
                    .tensor_name = wd.name,
                    .field = "num_experts",
                    .reason = "stacked expert count overflows u32",
                });
                continue;
            };
            const coll: ExpertCollectionDescriptor = .{
                .collection_name = wd.name,
                .num_experts = num_experts,
                .encoding = wd.encoding,
                .expert_logical_shape = .{ wd.logical_shape[1], wd.logical_shape[2] },
                .storage = .{ .stacked = wd.storage_refs },
                .total_bytes = wd.total_bytes,
            };
            if (coll.validate()) |d| {
                try diags.append(a, d);
            } else {
                try collections.append(a, coll);
            }
            continue;
        }

        // Case 2: Per-expert 2D routed expert tensor `<prefix><idx>.<suffix>`.
        if (wd.logical_ndim == 2) {
            if (parsePerExpertName(wd.name)) |parsed| {
                const key = try std.fmt.allocPrint(a, "{s}*.{s}", .{ parsed.prefix, parsed.suffix });
                const gop = try groups.getOrPut(allocator, key);
                if (!gop.found_existing) {
                    gop.value_ptr.* = .empty;
                }
                try gop.value_ptr.append(allocator, .{ .expert_idx = parsed.expert_idx, .weight = wd });
                continue;
            }
        }

        // Case 3: Standalone weight (trunk projection, norm, embedding, router, or shared expert).
        try standalone.append(a, wd);
    }

    // Sort collection keys for deterministic output.
    var keys: std.ArrayListUnmanaged([]const u8) = .empty;
    defer keys.deinit(allocator);
    for (groups.keys()) |k| try keys.append(allocator, k);
    std.mem.sort([]const u8, keys.items, {}, struct {
        fn cmp(_: void, lhs: []const u8, rhs: []const u8) bool {
            return std.mem.lessThan(u8, lhs, rhs);
        }
    }.cmp);

    for (keys.items) |key| {
        const list = groups.getPtr(key).?;
        std.mem.sort(IndexedExpert, list.items, {}, struct {
            fn cmp(_: void, lhs: IndexedExpert, rhs: IndexedExpert) bool {
                return lhs.expert_idx < rhs.expert_idx;
            }
        }.cmp);

        const first = list.items[0];
        const base_shape = first.weight.logicalShape2D().?;
        var valid = true;

        // Validate contiguous 0..E-1 indexing and uniform encoding/shape/companions.
        for (list.items, 0..) |entry, expected_idx| {
            if (entry.expert_idx != expected_idx) {
                if (expected_idx > 0 and entry.expert_idx == list.items[expected_idx - 1].expert_idx) {
                    try diags.append(a, .{
                        .tensor_name = entry.weight.name,
                        .field = "expert_index",
                        .reason = "duplicate expert index in routed expert collection",
                    });
                } else {
                    try diags.append(a, .{
                        .tensor_name = entry.weight.name,
                        .field = "expert_index",
                        .reason = "non-contiguous expert index (missing expert in routed expert collection)",
                    });
                }
                valid = false;
                break;
            }
            const shape = entry.weight.logicalShape2D().?;
            if (shape[0] != base_shape[0] or shape[1] != base_shape[1]) {
                try diags.append(a, .{
                    .tensor_name = entry.weight.name,
                    .field = "logical_shape",
                    .reason = "expert logical shape differs from expert 0 in collection",
                });
                valid = false;
                break;
            }
            if (compareEncodingMismatch(first.weight.encoding, entry.weight.encoding, entry.weight.name)) |d| {
                try diags.append(a, d);
                valid = false;
                break;
            }
            if ((first.weight.storage_refs.scales != null) != (entry.weight.storage_refs.scales != null) or
                (first.weight.storage_refs.biases_or_zeros != null) != (entry.weight.storage_refs.biases_or_zeros != null))
            {
                try diags.append(a, .{
                    .tensor_name = entry.weight.name,
                    .field = "storage_refs",
                    .reason = "expert companion tensor presence differs from expert 0 in collection",
                });
                valid = false;
                break;
            }
        }

        if (!valid) continue;

        const refs = try a.alloc(StorageRefs, list.items.len);
        var total_bytes: u64 = 0;
        for (list.items, 0..) |entry, i| {
            refs[i] = entry.weight.storage_refs;
            total_bytes +|= entry.weight.total_bytes;
        }
        const coll: ExpertCollectionDescriptor = .{
            .collection_name = key,
            .num_experts = @intCast(list.items.len),
            .encoding = first.weight.encoding,
            .expert_logical_shape = base_shape,
            .storage = .{ .per_expert = refs },
            .total_bytes = total_bytes,
        };
        if (coll.validate()) |d| {
            try diags.append(a, d);
        } else {
            try collections.append(a, coll);
        }
    }

    result.collections = collections.items;
    result.standalone_weights = standalone.items;
    result.diagnostics = diags.items;
    return result;
}
