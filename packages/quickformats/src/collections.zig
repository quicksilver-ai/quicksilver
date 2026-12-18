// SPDX-License-Identifier: Apache-2.0
//! MoE routed expert-collection grouping and intra-collection uniformity validation (`#181`).
//!
//! Uses explicit caller-provided `CollectionSpec` entries (no name-pattern heuristics).
//! Shared experts stay standalone `WeightDescriptor`s; any 3D tensor not classified by a
//! spec is refused with a `Diagnostic` naming that tensor. Every expert in a per-expert
//! collection is checked across all `Encoding` fields via `Encoding.firstDiffField`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const desc = @import("descriptor.zig");

pub const WeightDescriptor = desc.WeightDescriptor;
pub const ExpertCollectionDescriptor = desc.ExpertCollectionDescriptor;
pub const StorageRefs = desc.StorageRefs;
pub const Diagnostic = desc.Diagnostic;

pub const PerExpertMember = struct {
    expert_idx: u32,
    tensor_name: []const u8,
};

pub const StackedSpec = struct {
    collection_name: []const u8,
    tensor_name: []const u8,
    num_experts: u32,
};

pub const PerExpertSpec = struct {
    collection_name: []const u8,
    num_experts: u32,
    members: []const PerExpertMember,
};

/// Explicit classification rule for routed MoE collections and standalone/shared tensors.
pub const CollectionSpec = union(enum) {
    stacked: StackedSpec,
    per_expert: PerExpertSpec,
    /// Explicit standalone or shared-expert tensor (kept in `standalone_weights`, never grouped).
    standalone: []const u8,
};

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

fn addDiag(
    a: Allocator,
    diags: *std.ArrayListUnmanaged(Diagnostic),
    tensor_name: []const u8,
    field: []const u8,
    reason: []const u8,
) !void {
    try diags.append(a, .{
        .tensor_name = try a.dupe(u8, tensor_name),
        .field = field,
        .reason = reason,
    });
}

/// Group detected `WeightDescriptor`s according to explicit `CollectionSpec` rules.
///
/// - `.stacked` specs validate `logical_ndim == 3` and `logical_shape[0] == num_experts`.
/// - `.per_expert` specs validate dense indices `0..num_experts-1` (refusing duplicates,
///   out-of-range indices, and gaps with diagnostics naming the offending tensor) and
///   verify uniformity across `logical_shape` and every `Encoding` field.
/// - `.standalone` specs explicitly mark shared experts or non-routed 3D tensors as standalone.
/// - Any 3D tensor (`logical_ndim == 3`) not referenced by a spec is refused (never silently standalone).
pub fn groupExpertCollections(
    allocator: Allocator,
    weights: []const WeightDescriptor,
    specs: []const CollectionSpec,
) !GroupCollectionsResult {
    var result: GroupCollectionsResult = .{
        .arena = std.heap.ArenaAllocator.init(allocator),
    };
    errdefer result.deinit();
    const a = result.arena.allocator();

    var collections: std.ArrayListUnmanaged(ExpertCollectionDescriptor) = .empty;
    var standalone: std.ArrayListUnmanaged(WeightDescriptor) = .empty;
    var diags: std.ArrayListUnmanaged(Diagnostic) = .empty;

    var name_to_idx: std.StringHashMapUnmanaged(usize) = .empty;
    try name_to_idx.ensureTotalCapacity(a, std.math.cast(u32, weights.len) orelse return error.OutOfMemory);
    for (weights, 0..) |w, idx| {
        const gop = name_to_idx.getOrPutAssumeCapacity(w.name);
        if (gop.found_existing) {
            try addDiag(a, &diags, w.name, "name", "duplicate weight descriptor name");
        } else {
            gop.value_ptr.* = idx;
        }
    }

    const claimed = try a.alloc(bool, weights.len);
    @memset(claimed, false);
    const marked_standalone = try a.alloc(bool, weights.len);
    @memset(marked_standalone, false);

    for (specs) |spec| {
        switch (spec) {
            .standalone => |tensor_name| {
                const idx = name_to_idx.get(tensor_name) orelse {
                    try addDiag(a, &diags, tensor_name, "collection", "standalone spec references missing tensor");
                    continue;
                };
                if (claimed[idx]) {
                    try addDiag(a, &diags, tensor_name, "collection", "tensor claimed by multiple collection specs");
                    continue;
                }
                claimed[idx] = true;
                marked_standalone[idx] = true;
                try standalone.append(a, weights[idx]);
            },
            .stacked => |st| {
                const idx = name_to_idx.get(st.tensor_name) orelse {
                    try addDiag(a, &diags, st.tensor_name, "collection", "stacked collection spec references missing tensor");
                    continue;
                };
                if (claimed[idx]) {
                    try addDiag(a, &diags, st.tensor_name, "collection", "tensor claimed by multiple collection specs");
                    continue;
                }
                claimed[idx] = true;
                const w = weights[idx];
                if (st.num_experts == 0) {
                    try addDiag(a, &diags, w.name, "num_experts", "stacked collection num_experts must be positive");
                    continue;
                }
                if (w.logical_ndim != 3) {
                    try addDiag(a, &diags, w.name, "logical_shape", "stacked expert collection tensor must be 3D [E, N, K]");
                    continue;
                }
                if (w.logical_shape[0] != st.num_experts) {
                    try addDiag(a, &diags, w.name, "num_experts", "stacked tensor expert dimension disagrees with spec num_experts");
                    continue;
                }
                try collections.append(a, .{
                    .collection_name = try a.dupe(u8, st.collection_name),
                    .num_experts = st.num_experts,
                    .encoding = w.encoding,
                    .expert_logical_shape = .{ w.logical_shape[1], w.logical_shape[2] },
                    .storage = .{ .stacked = w.storage },
                    .total_bytes = w.total_bytes,
                });
            },
            .per_expert => |pe| {
                if (pe.num_experts == 0) {
                    const label = if (pe.members.len > 0) pe.members[0].tensor_name else pe.collection_name;
                    try addDiag(a, &diags, label, "num_experts", "per-expert collection num_experts must be positive");
                    continue;
                }
                const n_exp = std.math.cast(usize, pe.num_experts) orelse return error.OutOfMemory;
                const slots = try a.alloc(?usize, n_exp);
                @memset(slots, null);

                var spec_ok = true;
                for (pe.members) |m| {
                    const idx = name_to_idx.get(m.tensor_name) orelse {
                        try addDiag(a, &diags, m.tensor_name, "collection", "per-expert spec references missing tensor");
                        spec_ok = false;
                        continue;
                    };
                    if (claimed[idx]) {
                        try addDiag(a, &diags, m.tensor_name, "collection", "tensor claimed by multiple collection specs");
                        spec_ok = false;
                        continue;
                    }
                    claimed[idx] = true;

                    const w = weights[idx];
                    if (m.expert_idx >= pe.num_experts) {
                        try addDiag(a, &diags, w.name, "expert_idx", "expert index out of range for collection num_experts");
                        spec_ok = false;
                        continue;
                    }
                    if (w.logical_ndim != 2) {
                        try addDiag(a, &diags, w.name, "logical_shape", "per-expert tensor must be 2D [N, K]");
                        spec_ok = false;
                        continue;
                    }
                    if (slots[m.expert_idx] != null) {
                        try addDiag(a, &diags, w.name, "expert_idx", "duplicate expert index in collection");
                        spec_ok = false;
                        continue;
                    }
                    slots[m.expert_idx] = idx;
                }

                // Check for missing expert indices (gaps). Name the next present tensor after
                // the gap (or the last present tensor if trailing indices are missing).
                for (slots, 0..) |slot, e_idx| {
                    if (slot != null) continue;
                    var offending_name: []const u8 = pe.collection_name;
                    var j = e_idx + 1;
                    while (j < slots.len) : (j += 1) {
                        if (slots[j]) |w_idx| {
                            offending_name = weights[w_idx].name;
                            break;
                        }
                    }
                    if (std.mem.eql(u8, offending_name, pe.collection_name)) {
                        var k = e_idx;
                        while (k > 0) {
                            k -= 1;
                            if (slots[k]) |w_idx| {
                                offending_name = weights[w_idx].name;
                                break;
                            }
                        }
                    }
                    try addDiag(a, &diags, offending_name, "expert_idx", "missing expert index (gap) in collection");
                    spec_ok = false;
                }

                if (!spec_ok) continue;

                const base = weights[slots[0].?];
                const expert_shape: [2]u64 = .{ base.logical_shape[0], base.logical_shape[1] };
                const storage_list = try a.alloc(StorageRefs, n_exp);
                storage_list[0] = base.storage;
                var total_bytes: u64 = base.total_bytes;

                var uniform_ok = true;
                for (1..n_exp) |e_idx| {
                    const cand = weights[slots[e_idx].?];
                    if (cand.logical_shape[0] != expert_shape[0] or cand.logical_shape[1] != expert_shape[1]) {
                        try addDiag(a, &diags, cand.name, "logical_shape", "expert logical shape differs from expert 0 in collection");
                        uniform_ok = false;
                    }
                    if (base.encoding.firstDiffField(cand.encoding)) |diff_field| {
                        try addDiag(a, &diags, cand.name, diff_field, "expert encoding differs from expert 0 in collection");
                        uniform_ok = false;
                    }
                    storage_list[e_idx] = cand.storage;
                    total_bytes = std.math.add(u64, total_bytes, cand.total_bytes) catch {
                        try addDiag(a, &diags, cand.name, "total_bytes", "collection byte total overflow");
                        uniform_ok = false;
                        break;
                    };
                }
                if (!uniform_ok) continue;

                try collections.append(a, .{
                    .collection_name = try a.dupe(u8, pe.collection_name),
                    .num_experts = pe.num_experts,
                    .encoding = base.encoding,
                    .expert_logical_shape = expert_shape,
                    .storage = .{ .per_expert = storage_list },
                    .total_bytes = total_bytes,
                });
            },
        }
    }

    // Remaining unclaimed weights: 1D/2D stay standalone, 3D unclassified tensors are REFUSED.
    for (weights, 0..) |w, idx| {
        if (claimed[idx]) continue;
        if (w.logical_ndim == 3) {
            try addDiag(a, &diags, w.name, "collection", "unclassified 3D tensor requires explicit collection or standalone spec");
            continue;
        }
        try standalone.append(a, w);
    }

    result.collections = collections.items;
    result.standalone_weights = standalone.items;
    result.diagnostics = diags.items;
    return result;
}
