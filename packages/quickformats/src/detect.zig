// SPDX-License-Identifier: Apache-2.0
//! Per-tensor mixed-format encoding detection for GGUF and single/sharded Safetensors (`#181`).
//!
//! Reads only parsed container/metadata structures (`gguf.GgufFile`, `safetensors_meta.Header`,
//! `config_json.Config`, `manifest.OverrideManifest`) — never raw JSON or file bytes, and never
//! infers formats from tensor names, bit widths, or raw `U8`/`I8`/`U32` storage alone.
//!
//! Fail-closed invariants:
//! - Unknown `quant_method`, conflicting config/manifest sources, and unsupported families
//!   (GPTQ, AWQ, bitsandbytes, HINT, unsupported GGML types) return structured `Diagnostic`s.
//! - Manifest format names parse strictly without aliases (`FormatSpec.parseExactManifest`).
//! - Every Safetensors tensor is either resolved as a primary `WeightDescriptor` or claimed by
//!   exactly one descriptor; orphan or ambiguous companion tensors return diagnostics.
//! - Every non-dense descriptor has checked byte lengths and/or companion shapes.

const std = @import("std");
const Allocator = std.mem.Allocator;
const registry = @import("registry.zig");
const gguf = @import("containers/gguf.zig");
const safetensors_meta = @import("containers/safetensors_meta.zig");
const config_json = @import("containers/config_json.zig");
const manifest = @import("containers/manifest.zig");
const row_codec = @import("codecs/row_codec.zig");
const float_fp8 = @import("codecs/float_fp8.zig");
const mlx_affine = @import("codecs/mlx_affine.zig");
const ocp_mx = @import("codecs/ocp_mx.zig");
const decode_cpu = @import("decode_cpu.zig");
const desc = @import("descriptor.zig");

pub const WeightDescriptor = desc.WeightDescriptor;
pub const TensorSliceRef = desc.TensorSliceRef;
pub const StorageRefs = desc.StorageRefs;
pub const Encoding = desc.Encoding;
pub const FormatSpec = desc.FormatSpec;
pub const Diagnostic = desc.Diagnostic;
pub const MAX_DIMS = desc.MAX_DIMS;

pub const DetectResult = struct {
    arena: std.heap.ArenaAllocator,
    weights: []const WeightDescriptor = &.{},
    diagnostics: []const Diagnostic = &.{},

    pub fn deinit(self: *DetectResult) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn isOk(self: *const DetectResult) bool {
        return self.diagnostics.len == 0;
    }

    pub fn findWeight(self: *const DetectResult, name: []const u8) ?WeightDescriptor {
        for (self.weights) |w| {
            if (std.mem.eql(u8, w.name, name)) return w;
        }
        return null;
    }
};

const COMPANION_SUFFIXES = [_][]const u8{
    ".scales",
    ".biases",
    ".weight_scale_inv",
    ".weight_scale",
    ".scale_inv",
    ".qzeros",
    ".g_idx",
    ".absmax",
    ".quant_map",
    ".super_scales",
};

fn hasCompanionSuffix(name: []const u8) bool {
    for (COMPANION_SUFFIXES) |sfx| {
        if (std.mem.endsWith(u8, name, sfx)) return true;
    }
    return false;
}

fn stripWeightSuffix(name: []const u8) []const u8 {
    if (std.mem.endsWith(u8, name, ".weight")) {
        return name[0 .. name.len - ".weight".len];
    }
    return name;
}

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

fn checkedNdim(len: usize) ?u8 {
    if (len > MAX_DIMS) return null;
    return std.math.cast(u8, len);
}

fn copyShapeFixed(shape: []const u64) ?struct { dims: [MAX_DIMS]u64, ndim: u8 } {
    const ndim = checkedNdim(shape.len) orelse return null;
    var dims: [MAX_DIMS]u64 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
    for (shape, 0..) |d, i| dims[i] = d;
    return .{ .dims = dims, .ndim = ndim };
}

fn elemCount(shape: []const u64) ?u64 {
    var prod: u64 = 1;
    for (shape) |d| {
        prod = std.math.mul(u64, prod, d) catch return null;
    }
    return prod;
}

fn outerRows(shape: []const u64) ?u64 {
    if (shape.len == 0) return null;
    if (shape.len == 1) return 1;
    return elemCount(shape[0 .. shape.len - 1]);
}

fn ceilDivU64(num: u64, den: u64) ?u64 {
    if (den == 0) return null;
    if (num == 0) return 0;
    return (num - 1) / den + 1;
}

fn sameShape(a: []const u64, b: []const u64) bool {
    if (a.len != b.len) return false;
    for (a, b) |x, y| {
        if (x != y) return false;
    }
    return true;
}

// ── GGUF Per-Tensor Detection ────────────────────────────────────────────────

/// Detect validated `WeightDescriptor`s for every tensor in a parsed `GgufFile`.
/// Reverses GGUF innermost-first dimensions (`dims[0..n_dims]`) into row-major logical shape
/// and preserves exact `GgmlType` on `StorageRefs.data.storage_dtype`.
pub fn detectGguf(allocator: Allocator, file: *const gguf.GgufFile) !DetectResult {
    var result: DetectResult = .{
        .arena = std.heap.ArenaAllocator.init(allocator),
    };
    errdefer result.deinit();
    const a = result.arena.allocator();

    var weights: std.ArrayListUnmanaged(WeightDescriptor) = .empty;
    var diags: std.ArrayListUnmanaged(Diagnostic) = .empty;

    // Collect and sort tensor names for deterministic output order.
    var names: std.ArrayListUnmanaged([]const u8) = .empty;
    var it = file.tensors.keyIterator();
    while (it.next()) |k| {
        try names.append(a, k.*);
    }
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lessThan(_: void, lhs: []const u8, rhs: []const u8) bool {
            return std.mem.lessThan(u8, lhs, rhs);
        }
    }.lessThan);

    for (names.items) |name| {
        const info = file.tensors.get(name) orelse continue;
        if (info.n_dims == 0 or info.n_dims > MAX_DIMS) {
            try addDiag(a, &diags, info.name, "n_dims", "GGUF tensor rank must be in 1..MAX_DIMS");
            continue;
        }
        const ndim: u8 = std.math.cast(u8, info.n_dims) orelse {
            try addDiag(a, &diags, info.name, "n_dims", "GGUF tensor rank overflows u8");
            continue;
        };

        const raw_shape = info.shape();
        const expected_bytes = gguf.tensorByteLen(info.ggml_type, raw_shape) catch {
            try addDiag(a, &diags, info.name, "byte_len", "GGUF tensor shape is invalid for its GGML type");
            continue;
        };
        if (expected_bytes != info.byte_len) {
            try addDiag(a, &diags, info.name, "byte_len", "GGUF tensor byte_len disagrees with tensorByteLen");
            continue;
        }

        const abs_offset = std.math.add(u64, @as(u64, file.data_offset), info.offset) catch {
            try addDiag(a, &diags, info.name, "offset", "GGUF tensor byte offset overflow");
            continue;
        };

        var logical_shape: [MAX_DIMS]u64 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
        var storage_shape: [MAX_DIMS]u64 = .{ 0, 0, 0, 0, 0, 0, 0, 0 };
        for (0..ndim) |i| {
            storage_shape[i] = raw_shape[i];
            // GGUF stores innermost dimension first (`dims[0] = K`, `dims[1] = N`);
            // reverse into logical `[..., N, K]`.
            logical_shape[i] = raw_shape[ndim - 1 - i];
        }

        const encoding: Encoding = switch (info.ggml_type) {
            .f32 => .{
                .format = .{ .dense = .float32 },
                .storage = .raw_dense,
                .orientation = .row_major_nt,
                .group_size = 0,
                .block_m = 1,
                .scale_layout = .none,
                .scale_dtype = .none,
                .zero_point = .none,
                .transform = .none,
                .pack_order = .default,
                .precision_sensitive = true,
            },
            .f16 => .{
                .format = .{ .dense = .float16 },
                .storage = .raw_dense,
                .orientation = .row_major_nt,
                .group_size = 0,
                .block_m = 1,
                .scale_layout = .none,
                .scale_dtype = .none,
                .zero_point = .none,
                .transform = .none,
                .pack_order = .default,
                .precision_sensitive = true,
            },
            .bf16 => .{
                .format = .{ .dense = .bfloat16 },
                .storage = .raw_dense,
                .orientation = .row_major_nt,
                .group_size = 0,
                .block_m = 1,
                .scale_layout = .none,
                .scale_dtype = .none,
                .zero_point = .none,
                .transform = .none,
                .pack_order = .default,
                .precision_sensitive = true,
            },
            else => blk: {
                const qf = info.ggml_type.toQuantFormat() orelse {
                    try addDiag(a, &diags, info.name, "ggml_type", "unsupported GGML tensor type");
                    continue;
                };
                const spec = row_codec.interleavedSpec(qf);
                break :blk .{
                    .format = .{ .quant = qf },
                    .storage = .interleaved_blocks,
                    .orientation = .row_major_nt,
                    .group_size = spec.group_size,
                    .block_m = 1,
                    .scale_layout = .inline_block,
                    .scale_dtype = spec.scale_dtype,
                    .zero_point = spec.zero_point,
                    .transform = spec.transform,
                    .pack_order = .default,
                    .precision_sensitive = true,
                };
            },
        };

        const name_copy = try a.dupe(u8, info.name);
        const data_ref: TensorSliceRef = .{
            .name = name_copy,
            .shard_idx = 0,
            .byte_offset = abs_offset,
            .byte_len = @intCast(info.byte_len),
            .storage_dtype = .{ .ggml = info.ggml_type },
            .storage_shape = storage_shape,
            .ndim = ndim,
        };
        const storage: StorageRefs = .{ .data = data_ref };
        try weights.append(a, .{
            .name = name_copy,
            .logical_shape = logical_shape,
            .logical_ndim = ndim,
            .encoding = encoding,
            .storage = storage,
            .total_bytes = data_ref.byte_len,
        });
    }

    result.weights = weights.items;
    result.diagnostics = diags.items;
    return result;
}

// ── Safetensors Per-Tensor Mixed-Format Detection ────────────────────────────

const IndexedTensor = struct {
    shard_idx: u32,
    header: safetensors_meta.TensorHeader,
    data_base_offset: u64,
    claimed: bool,
    is_companion: bool,
};

fn sliceRefFromIndexed(a: Allocator, entry: IndexedTensor) !?TensorSliceRef {
    const fixed = copyShapeFixed(entry.header.shape) orelse return null;
    const abs_offset = std.math.add(u64, entry.data_base_offset, entry.header.data_start) catch return null;
    return .{
        .name = try a.dupe(u8, entry.header.name),
        .shard_idx = entry.shard_idx,
        .byte_offset = abs_offset,
        .byte_len = entry.header.byteLen(),
        .storage_dtype = .{ .safetensors = entry.header.dtype },
        .storage_shape = fixed.dims,
        .ndim = fixed.ndim,
    };
}

fn hasAnyHintBlock(cfg: *const config_json.Config) bool {
    return cfg.hint4l_quant != null or
        cfg.hint8_quant != null or
        cfg.hint8_trunk != null or
        cfg.ple_ngram_quant != null or
        cfg.ple_ngram_table != null;
}

fn validateConfigCheckpoint(
    a: Allocator,
    diags: *std.ArrayListUnmanaged(Diagnostic),
    cfg: *const config_json.Config,
) !bool {
    if (cfg.has_quantization_block and cfg.has_quantization_config_block) {
        // mlx-lm writes identical `quantization` and `quantization_config` blocks (no `quant_method`)
        // on standard quantized checkpoints. Accept only when both blocks are MLX and agree on
        // method, bits, group_size, and mode; refuse any disagreement.
        const agrees = cfg.quantization_config_method == null and
            cfg.mlx != null and
            cfg.quantization_config_mlx != null and
            cfg.mlx.?.eqlCore(cfg.quantization_config_mlx.?);
        if (!agrees) {
            try addDiag(a, diags, "", "config", "conflicting quantization and quantization_config blocks in config.json");
            return false;
        }
    }

    const has_mlx = cfg.mlx != null;
    const has_qm = cfg.quant_method != null;
    const has_hint = hasAnyHintBlock(cfg);

    const active_count: u8 = @as(u8, @intFromBool(has_mlx)) +
        @as(u8, @intFromBool(has_qm)) +
        @as(u8, @intFromBool(has_hint));
    if (active_count > 1) {
        try addDiag(a, diags, "", "config", "conflicting quantization blocks in config.json");
        return false;
    }

    if (cfg.quant_method) |qm| {
        if (config_json.QuantMethod.parseQuantMethod(qm) == null) {
            try addDiag(a, diags, "", "quant_method", "unknown quant_method in config.json");
            return false;
        }
    }

    switch (cfg.method()) {
        .none => return true,
        .mlx => {
            if (cfg.mlx == null) {
                try addDiag(a, diags, "", "quantization", "missing MLX quantization block");
                return false;
            }
            return true;
        },
        .fp8 => {
            if (cfg.fp8 == null) {
                try addDiag(a, diags, "", "quantization_config", "missing FP8 quantization block");
                return false;
            }
            return true;
        },
        .compressed_tensors => {
            const ct = cfg.compressed_tensors orelse {
                try addDiag(a, diags, "", "quantization_config", "missing compressed-tensors block");
                return false;
            };
            if (ct.groups.len == 0) {
                try addDiag(a, diags, "", "config_groups", "compressed-tensors config_groups must be non-empty");
                return false;
            }
            return true;
        },
        .gptq => {
            try addDiag(a, diags, "", "quant_method", "gptq checkpoints are refused until per-format decode support lands");
            return false;
        },
        .awq => {
            try addDiag(a, diags, "", "quant_method", "awq checkpoints are refused until per-format decode support lands");
            return false;
        },
        .bitsandbytes => {
            try addDiag(a, diags, "", "quant_method", "bitsandbytes checkpoints are refused until per-format decode support lands");
            return false;
        },
        .hint => {
            try addDiag(a, diags, "", "hint", "HINT pack detection is refused until HINT format support lands");
            return false;
        },
    }
}

fn findBySuffix(
    a: Allocator,
    index: *const std.StringHashMapUnmanaged(usize),
    stem: []const u8,
    suffix: []const u8,
) !?usize {
    const key = try std.fmt.allocPrint(a, "{s}{s}", .{ stem, suffix });
    return index.get(key);
}

fn findSingleScaleCompanion(
    a: Allocator,
    index: *const std.StringHashMapUnmanaged(usize),
    stem: []const u8,
    candidates: []const []const u8,
) !union(enum) { none, single: usize, ambiguous } {
    var found: ?usize = null;
    for (candidates) |sfx| {
        if (try findBySuffix(a, index, stem, sfx)) |idx| {
            if (found) |prev| {
                if (prev != idx) return .ambiguous;
            } else {
                found = idx;
            }
        }
    }
    if (found) |idx| return .{ .single = idx };
    return .none;
}

fn claimEntry(
    a: Allocator,
    diags: *std.ArrayListUnmanaged(Diagnostic),
    entries: []IndexedTensor,
    idx: usize,
    owner_name: []const u8,
) !bool {
    if (entries[idx].claimed) {
        try addDiag(a, diags, entries[idx].header.name, "companion", "companion tensor already claimed by another descriptor");
        _ = owner_name;
        return false;
    }
    entries[idx].claimed = true;
    return true;
}

const AllowedCompanions = struct {
    scales: bool = false,
    biases_or_zeros: bool = false,
    super_scales: bool = false,
    g_idx: bool = false,
    quant_map: bool = false,
};

fn refuseUnexpectedCompanions(
    a: Allocator,
    diags: *std.ArrayListUnmanaged(Diagnostic),
    tensor_name: []const u8,
    ov: manifest.TensorOverride,
    allowed: AllowedCompanions,
) !bool {
    var ok = true;
    if (!allowed.scales and ov.scales != null) {
        try addDiag(a, diags, tensor_name, "scales", "scales companion is not permitted for this format/storage");
        ok = false;
    }
    if (!allowed.biases_or_zeros and ov.biases_or_zeros != null) {
        try addDiag(a, diags, tensor_name, "biases_or_zeros", "biases_or_zeros companion is not permitted for this format/storage");
        ok = false;
    }
    if (!allowed.super_scales and ov.super_scales != null) {
        try addDiag(a, diags, tensor_name, "super_scales", "super_scales companion is not permitted for this format/storage");
        ok = false;
    }
    if (!allowed.g_idx and ov.g_idx != null) {
        try addDiag(a, diags, tensor_name, "g_idx", "g_idx companion is not permitted for this format/storage");
        ok = false;
    }
    if (!allowed.quant_map and ov.quant_map != null) {
        try addDiag(a, diags, tensor_name, "quant_map", "quant_map companion is not permitted for this format/storage");
        ok = false;
    }
    return ok;
}

fn isValidFp8ScaleDType(dt: desc.ScaleDType) bool {
    return switch (dt) {
        .f32, .bf16, .f16, .e8m0 => true,
        else => false,
    };
}

fn isValidFloatScaleDType(dt: desc.ScaleDType) bool {
    return switch (dt) {
        .f32, .bf16, .f16 => true,
        else => false,
    };
}

fn checkScaleShapeMatchesPerRowOrGroup(
    weight_shape: []const u64,
    scale_shape: []const u64,
    group_size: u32,
) bool {
    if (weight_shape.len < 2) return false;
    const rows = outerRows(weight_shape) orelse return false;
    const k = weight_shape[weight_shape.len - 1];
    const scale_elems = elemCount(scale_shape) orelse return false;

    if (group_size == 0) {
        // Per-row: [N] or [N, 1] (or [E, N] / [E, N, 1] for 3D).
        if (scale_elems != rows) return false;
        if (scale_shape.len == weight_shape.len - 1) {
            return sameShape(scale_shape, weight_shape[0 .. weight_shape.len - 1]);
        }
        if (scale_shape.len == weight_shape.len and scale_shape[scale_shape.len - 1] == 1) {
            return sameShape(scale_shape[0 .. scale_shape.len - 1], weight_shape[0 .. weight_shape.len - 1]);
        }
        return false;
    }

    const groups_per_row = ceilDivU64(k, group_size) orelse return false;
    const expected_elems = std.math.mul(u64, rows, groups_per_row) catch return false;
    if (scale_elems != expected_elems) return false;
    if (scale_shape.len != weight_shape.len) return false;
    if (!sameShape(scale_shape[0 .. scale_shape.len - 1], weight_shape[0 .. weight_shape.len - 1])) return false;
    return scale_shape[scale_shape.len - 1] == groups_per_row;
}

fn isScalarScaleShape(scale_shape: []const u64) bool {
    if (scale_shape.len == 0) return true;
    if (scale_shape.len == 1 and scale_shape[0] == 1) return true;
    if (scale_shape.len == 2 and scale_shape[0] == 1 and scale_shape[1] == 1) return true;
    return false;
}

fn checkFp8Block2dScaleShape(
    weight_shape: []const u64,
    scale_shape: []const u64,
    bm: u32,
    bk: u32,
) bool {
    if (bm == 0 or bk == 0) return false;
    if (weight_shape.len < 2 or scale_shape.len != weight_shape.len) return false;
    const nd = weight_shape.len;
    if (!sameShape(weight_shape[0 .. nd - 2], scale_shape[0 .. nd - 2])) return false;
    const n = weight_shape[nd - 2];
    const k = weight_shape[nd - 1];
    const exp_m = ceilDivU64(n, bm) orelse return false;
    const exp_k = ceilDivU64(k, bk) orelse return false;
    return scale_shape[nd - 2] == exp_m and scale_shape[nd - 1] == exp_k;
}

fn makeDenseDescriptor(
    a: Allocator,
    entry: IndexedTensor,
    orientation: desc.Orientation,
    precision_sensitive: bool,
) !?WeightDescriptor {
    const data_ref = (try sliceRefFromIndexed(a, entry)) orelse return null;
    const fixed = copyShapeFixed(entry.header.shape) orelse return null;
    const storage: StorageRefs = .{ .data = data_ref };
    return .{
        .name = data_ref.name,
        .logical_shape = fixed.dims,
        .logical_ndim = fixed.ndim,
        .encoding = .{
            .format = .{ .dense = entry.header.dtype },
            .storage = .raw_dense,
            .orientation = orientation,
            .group_size = 0,
            .block_m = 1,
            .scale_layout = .none,
            .scale_dtype = .none,
            .zero_point = .none,
            .transform = .none,
            .pack_order = .default,
            .precision_sensitive = precision_sensitive,
        },
        .storage = storage,
        .total_bytes = data_ref.byte_len,
    };
}

fn resolveManifestTensor(
    a: Allocator,
    diags: *std.ArrayListUnmanaged(Diagnostic),
    weights: *std.ArrayListUnmanaged(WeightDescriptor),
    entries: []IndexedTensor,
    index: *const std.StringHashMapUnmanaged(usize),
    primary_idx: usize,
    ov: manifest.TensorOverride,
) !void {
    const entry = entries[primary_idx];
    const t = entry.header;

    const fmt = FormatSpec.parseExactManifest(ov.format) orelse {
        try addDiag(a, diags, t.name, "format", "unknown or aliased format name in manifest override");
        return;
    };
    const storage_layout = ov.storage orelse {
        try addDiag(a, diags, t.name, "storage", "manifest override missing required storage layout");
        return;
    };
    const precision_sensitive = if (ov.precision_sensitive_set) ov.precision_sensitive else true;

    switch (fmt) {
        .dense => |dense_tag| {
            if (storage_layout != .raw_dense) {
                try addDiag(a, diags, t.name, "storage", "dense manifest format requires raw_dense storage");
                return;
            }
            if (t.dtype != dense_tag) {
                try addDiag(a, diags, t.name, "dtype", "dense manifest format disagrees with tensor dtype");
                return;
            }
            if (!try refuseUnexpectedCompanions(a, diags, t.name, ov, .{})) return;
            if (ov.group_size != 0) {
                try addDiag(a, diags, t.name, "group_size", "dense manifest format cannot declare group_size");
                return;
            }
            if (ov.block_size != 1) {
                try addDiag(a, diags, t.name, "block_size", "dense manifest format cannot declare block_size");
                return;
            }
            if (ov.scale_dtype != .none) {
                try addDiag(a, diags, t.name, "scale_dtype", "dense manifest format cannot declare scale_dtype");
                return;
            }
            if (ov.zero_point) |zp| {
                if (zp != .none) {
                    try addDiag(a, diags, t.name, "zero_point", "dense manifest format cannot declare zero_point");
                    return;
                }
            }
            if (ov.transform) |tr| {
                if (tr != .none) {
                    try addDiag(a, diags, t.name, "transform", "dense manifest format cannot declare transform");
                    return;
                }
            }
            if (ov.pack_order) |po| {
                if (po != .default) {
                    try addDiag(a, diags, t.name, "pack_order", "dense manifest format cannot declare non-default pack_order");
                    return;
                }
            }
            const wd = (try makeDenseDescriptor(a, entry, ov.orientation, precision_sensitive)) orelse {
                try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
                return;
            };
            try weights.append(a, wd);
        },
        .int8_sym => {
            if (storage_layout != .split_tensors) {
                try addDiag(a, diags, t.name, "storage", "int8_sym requires split_tensors storage");
                return;
            }
            if (t.dtype != .int8) {
                try addDiag(a, diags, t.name, "dtype", "int8_sym weight tensor must have I8 dtype");
                return;
            }
            if (!try refuseUnexpectedCompanions(a, diags, t.name, ov, .{ .scales = true })) return;
            if (ov.block_size != 1) {
                try addDiag(a, diags, t.name, "block_size", "int8_sym does not use 2D block_size");
                return;
            }
            if (ov.scale_dtype == .none) {
                try addDiag(a, diags, t.name, "scale_dtype", "int8_sym manifest entry must declare explicit scale_dtype");
                return;
            }
            const transform = ov.transform orelse {
                try addDiag(a, diags, t.name, "transform", "int8_sym manifest entry must declare explicit transform");
                return;
            };
            const pack_order = ov.pack_order orelse {
                try addDiag(a, diags, t.name, "pack_order", "int8_sym manifest entry must declare explicit pack_order");
                return;
            };
            const zp = ov.zero_point orelse {
                try addDiag(a, diags, t.name, "zero_point", "int8_sym manifest entry must declare explicit zero_point");
                return;
            };
            if (zp != .symmetric) {
                try addDiag(a, diags, t.name, "zero_point", "int8_sym requires symmetric zero_point");
                return;
            }
            const scale_idx = blk: {
                if (ov.scales) |sname| {
                    break :blk index.get(sname) orelse {
                        try addDiag(a, diags, t.name, "scales", "manifest scales companion missing from shards");
                        return;
                    };
                }
                const stem = stripWeightSuffix(t.name);
                switch (try findSingleScaleCompanion(a, index, stem, &.{ ".scales", ".weight_scale", ".weight_scale_inv" })) {
                    .none => {
                        try addDiag(a, diags, t.name, "scales", "int8_sym missing scales companion tensor");
                        return;
                    },
                    .ambiguous => {
                        try addDiag(a, diags, t.name, "scales", "ambiguous multiple scale companions for int8_sym tensor");
                        return;
                    },
                    .single => |idx| break :blk idx,
                }
            };
            if (!try claimEntry(a, diags, entries, scale_idx, t.name)) return;
            const sc = entries[scale_idx].header;
            if (!desc.scaleDTypeMatchesSafetensors(ov.scale_dtype, sc.dtype)) {
                try addDiag(a, diags, t.name, "scale_dtype", "manifest scale_dtype disagrees with scales companion dtype");
                return;
            }
            if (!checkScaleShapeMatchesPerRowOrGroup(t.shape, sc.shape, ov.group_size)) {
                try addDiag(a, diags, t.name, "scales.shape", "scales companion shape disagrees with weight shape and group_size");
                return;
            }
            const data_ref = (try sliceRefFromIndexed(a, entry)) orelse {
                try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
                return;
            };
            const scale_ref = (try sliceRefFromIndexed(a, entries[scale_idx])) orelse {
                try addDiag(a, diags, t.name, "scales.shape", "scales companion rank exceeds MAX_DIMS");
                return;
            };
            const fixed = copyShapeFixed(t.shape) orelse {
                try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
                return;
            };
            const storage: StorageRefs = .{
                .data = data_ref,
                .scales = scale_ref,
            };
            const total = storage.totalBytes() orelse {
                try addDiag(a, diags, t.name, "byte_len", "descriptor byte total overflow");
                return;
            };
            try weights.append(a, .{
                .name = data_ref.name,
                .logical_shape = fixed.dims,
                .logical_ndim = fixed.ndim,
                .encoding = .{
                    .format = .int8_sym,
                    .storage = .split_tensors,
                    .orientation = ov.orientation,
                    .group_size = ov.group_size,
                    .block_m = 1,
                    .scale_layout = if (ov.group_size == 0) .per_row else .per_group,
                    .scale_dtype = ov.scale_dtype,
                    .zero_point = .symmetric,
                    .transform = transform,
                    .pack_order = pack_order,
                    .precision_sensitive = precision_sensitive,
                },
                .storage = storage,
                .total_bytes = total,
            });
        },
        .quant => |qf| {
            switch (storage_layout) {
                .interleaved_blocks => {
                    const spec = row_codec.interleavedSpec(qf);
                    if (spec.is_dense_float) {
                        try addDiag(a, diags, t.name, "storage", "dense float format cannot use interleaved_blocks storage");
                        return;
                    }
                    if (!try refuseUnexpectedCompanions(a, diags, t.name, ov, .{})) return;
                    if (t.dtype != .uint8) {
                        try addDiag(a, diags, t.name, "dtype", "interleaved_blocks manifest tensor must have U8 storage dtype");
                        return;
                    }
                    if (t.shape.len == 0) {
                        try addDiag(a, diags, t.name, "shape", "interleaved_blocks tensor must have rank >= 1");
                        return;
                    }
                    if (ov.scale_dtype == .none) {
                        try addDiag(a, diags, t.name, "scale_dtype", "interleaved_blocks manifest entry must declare explicit scale_dtype");
                        return;
                    }
                    if (ov.scale_dtype != spec.scale_dtype) {
                        try addDiag(a, diags, t.name, "scale_dtype", "interleaved_blocks scale_dtype disagrees with format codec");
                        return;
                    }
                    const zp = ov.zero_point orelse {
                        try addDiag(a, diags, t.name, "zero_point", "interleaved_blocks manifest entry must declare explicit zero_point");
                        return;
                    };
                    if (zp != spec.zero_point) {
                        try addDiag(a, diags, t.name, "zero_point", "interleaved_blocks zero_point disagrees with format codec");
                        return;
                    }
                    const transform = ov.transform orelse {
                        try addDiag(a, diags, t.name, "transform", "interleaved_blocks manifest entry must declare explicit transform");
                        return;
                    };
                    const pack_order = ov.pack_order orelse {
                        try addDiag(a, diags, t.name, "pack_order", "interleaved_blocks manifest entry must declare explicit pack_order");
                        return;
                    };
                    const bs: u64 = @intCast(qf.blockSize());
                    const bb: u64 = @intCast(qf.blockBytes());
                    if (ov.group_size != 0 and ov.group_size != bs) {
                        try addDiag(a, diags, t.name, "group_size", "manifest group_size disagrees with format blockSize");
                        return;
                    }
                    if (ov.block_size != 1 and ov.block_size != bs) {
                        try addDiag(a, diags, t.name, "block_size", "manifest block_size disagrees with format blockSize");
                        return;
                    }
                    const row_bytes = t.shape[t.shape.len - 1];
                    if (row_bytes == 0 or row_bytes % bb != 0) {
                        try addDiag(a, diags, t.name, "byte_len", "interleaved_blocks row byte width is not a multiple of format blockBytes");
                        return;
                    }
                    const blocks_per_row = row_bytes / bb;
                    const logical_k = std.math.mul(u64, blocks_per_row, bs) catch {
                        try addDiag(a, diags, t.name, "shape", "interleaved_blocks logical width overflow");
                        return;
                    };
                    const logical_k_usize = std.math.cast(usize, logical_k) orelse {
                        try addDiag(a, diags, t.name, "shape", "interleaved_blocks logical width overflows usize");
                        return;
                    };
                    const expected_row_bytes = row_codec.serializedBytes(qf, logical_k_usize) catch {
                        try addDiag(a, diags, t.name, "byte_len", "interleaved_blocks serializedBytes validation failed");
                        return;
                    };
                    if (expected_row_bytes != row_bytes) {
                        try addDiag(a, diags, t.name, "byte_len", "interleaved_blocks row byte width disagrees with serializedBytes");
                        return;
                    }
                    const rows = outerRows(t.shape) orelse {
                        try addDiag(a, diags, t.name, "shape", "interleaved_blocks outer row count overflow");
                        return;
                    };
                    const expected_total = std.math.mul(u64, rows, row_bytes) catch {
                        try addDiag(a, diags, t.name, "byte_len", "interleaved_blocks total byte overflow");
                        return;
                    };
                    if (t.byteLen() != expected_total) {
                        try addDiag(a, diags, t.name, "byte_len", "interleaved_blocks byte_len disagrees with serializedBytes");
                        return;
                    }
                    const data_ref = (try sliceRefFromIndexed(a, entry)) orelse {
                        try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
                        return;
                    };
                    var fixed = copyShapeFixed(t.shape) orelse {
                        try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
                        return;
                    };
                    fixed.dims[fixed.ndim - 1] = logical_k;
                    const storage: StorageRefs = .{
                        .data = data_ref,
                    };
                    const total = storage.totalBytes() orelse {
                        try addDiag(a, diags, t.name, "byte_len", "descriptor byte total overflow");
                        return;
                    };
                    try weights.append(a, .{
                        .name = data_ref.name,
                        .logical_shape = fixed.dims,
                        .logical_ndim = fixed.ndim,
                        .encoding = .{
                            .format = .{ .quant = qf },
                            .storage = .interleaved_blocks,
                            .orientation = ov.orientation,
                            .group_size = spec.group_size,
                            .block_m = 1,
                            .scale_layout = .inline_block,
                            .scale_dtype = ov.scale_dtype,
                            .zero_point = zp,
                            .transform = transform,
                            .pack_order = pack_order,
                            .precision_sensitive = precision_sensitive,
                        },
                        .storage = storage,
                        .total_bytes = total,
                    });
                },
                .split_tensors => {
                    if (ov.group_size == 0) {
                        try addDiag(a, diags, t.name, "group_size", "split_tensors manifest entry must declare explicit group_size");
                        return;
                    }
                    if (ov.scale_dtype == .none) {
                        try addDiag(a, diags, t.name, "scale_dtype", "split_tensors manifest entry must declare explicit scale_dtype");
                        return;
                    }
                    const transform = ov.transform orelse {
                        try addDiag(a, diags, t.name, "transform", "split_tensors manifest entry must declare explicit transform");
                        return;
                    };
                    const pack_order = ov.pack_order orelse {
                        try addDiag(a, diags, t.name, "pack_order", "split_tensors manifest entry must declare explicit pack_order");
                        return;
                    };
                    const zp = ov.zero_point orelse {
                        try addDiag(a, diags, t.name, "zero_point", "split_tensors manifest entry must declare explicit zero_point");
                        return;
                    };

                    // Enforce permitted companion slots before claiming anything.
                    const is_mxfp = ocp_mx.mxfpDataBytesPerBlock(qf) != null;
                    const fp8_want_tag = float_fp8.fp8DTypeForQuantFormat(qf);
                    const mlx_params = mlx_affine.affineSpec(qf);
                    if (is_mxfp or fp8_want_tag != null) {
                        if (!try refuseUnexpectedCompanions(a, diags, t.name, ov, .{ .scales = true })) return;
                    } else if (mlx_params != null) {
                        if (!try refuseUnexpectedCompanions(a, diags, t.name, ov, .{ .scales = true, .biases_or_zeros = true })) return;
                    } else {
                        try addDiag(a, diags, t.name, "storage", "split_tensors manifest format has no verified layout validator yet");
                        return;
                    }

                    const scale_idx = blk: {
                        if (ov.scales) |sname| {
                            break :blk index.get(sname) orelse {
                                try addDiag(a, diags, t.name, "scales", "manifest scales companion missing from shards");
                                return;
                            };
                        }
                        const stem = stripWeightSuffix(t.name);
                        switch (try findSingleScaleCompanion(a, index, stem, &.{ ".scales", ".weight_scale_inv", ".weight_scale", ".scale_inv" })) {
                            .none => {
                                try addDiag(a, diags, t.name, "scales", "split_tensors manifest entry missing scales companion");
                                return;
                            },
                            .ambiguous => {
                                try addDiag(a, diags, t.name, "scales", "ambiguous multiple scale companions for split_tensors entry");
                                return;
                            },
                            .single => |idx| break :blk idx,
                        }
                    };
                    if (!try claimEntry(a, diags, entries, scale_idx, t.name)) return;
                    const sc = entries[scale_idx].header;
                    if (!desc.scaleDTypeMatchesSafetensors(ov.scale_dtype, sc.dtype)) {
                        try addDiag(a, diags, t.name, "scale_dtype", "manifest scale_dtype disagrees with scales companion dtype");
                        return;
                    }
                    if (t.shape.len < 2) {
                        try addDiag(a, diags, t.name, "shape", "split_tensors weight tensor must have rank >= 2");
                        return;
                    }
                    const rows = outerRows(t.shape) orelse {
                        try addDiag(a, diags, t.name, "shape", "split_tensors row count overflow");
                        return;
                    };
                    var logical_fixed = copyShapeFixed(t.shape) orelse {
                        try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
                        return;
                    };
                    var scale_layout: desc.ScaleLayout = .per_group;
                    var block_m: u32 = 1;
                    var biases_ref: ?TensorSliceRef = null;

                    // Checked byte-length and remainder verification per split format family.
                    if (ocp_mx.mxfpDataBytesPerBlock(qf)) |data_bytes_per_block_usize| {
                        const mxfp_bs: u64 = @intCast(qf.blockSize());
                        const data_bytes_per_block: u64 = @intCast(data_bytes_per_block_usize);
                        if (ov.block_size != 1) {
                            try addDiag(a, diags, t.name, "block_size", "MXFP split format does not use 2D block_size");
                            return;
                        }
                        if (ov.group_size != mxfp_bs) {
                            try addDiag(a, diags, t.name, "group_size", "MXFP group_size disagrees with format blockSize");
                            return;
                        }
                        if (ov.scale_dtype != row_codec.interleavedSpec(qf).scale_dtype) {
                            try addDiag(a, diags, t.name, "scale_dtype", "MXFP formats require e8m0 scale_dtype");
                            return;
                        }
                        if (zp != .none) {
                            try addDiag(a, diags, t.name, "zero_point", "MXFP formats require zero_point none");
                            return;
                        }
                        if (qf == .mxfp8_e4m3) {
                            if (t.dtype != .f8_e4m3 and t.dtype != .uint8) {
                                try addDiag(a, diags, t.name, "dtype", "mxfp8_e4m3 split weight must have F8_E4M3 or U8 dtype");
                                return;
                            }
                        } else if (t.dtype != .uint8) {
                            try addDiag(a, diags, t.name, "dtype", "packed MXFP split weight must have U8 dtype");
                            return;
                        }
                        const packed_cols = t.shape[t.shape.len - 1];
                        if (packed_cols == 0 or packed_cols % data_bytes_per_block != 0) {
                            try addDiag(a, diags, t.name, "byte_len", "MXFP split weight width is not an exact multiple of block payload bytes");
                            return;
                        }
                        const n_blocks = packed_cols / data_bytes_per_block;
                        const logical_k = std.math.mul(u64, n_blocks, mxfp_bs) catch {
                            try addDiag(a, diags, t.name, "shape", "MXFP logical K overflow");
                            return;
                        };
                        const expected_bytes = std.math.mul(u64, rows, packed_cols) catch {
                            try addDiag(a, diags, t.name, "byte_len", "MXFP byte length overflow");
                            return;
                        };
                        if (t.byteLen() != expected_bytes) {
                            try addDiag(a, diags, t.name, "byte_len", "MXFP split weight byte_len disagrees with shape");
                            return;
                        }
                        if (sc.shape.len != t.shape.len or
                            !sameShape(sc.shape[0 .. sc.shape.len - 1], t.shape[0 .. t.shape.len - 1]) or
                            sc.shape[sc.shape.len - 1] != n_blocks)
                        {
                            try addDiag(a, diags, t.name, "scales.shape", "MXFP scales companion shape disagrees with weight block count");
                            return;
                        }
                        logical_fixed.dims[logical_fixed.ndim - 1] = logical_k;
                    } else if (fp8_want_tag) |want_tag| {
                        if (t.dtype != want_tag) {
                            try addDiag(a, diags, t.name, "dtype", "FP8 manifest format disagrees with tensor dtype");
                            return;
                        }
                        if (!isValidFp8ScaleDType(ov.scale_dtype)) {
                            try addDiag(a, diags, t.name, "scale_dtype", "unsupported scale_dtype for FP8 manifest entry");
                            return;
                        }
                        if (zp != .none) {
                            try addDiag(a, diags, t.name, "zero_point", "FP8 formats require zero_point none");
                            return;
                        }
                        if (ov.block_size > 1) {
                            if (!checkFp8Block2dScaleShape(t.shape, sc.shape, ov.block_size, ov.group_size)) {
                                try addDiag(a, diags, t.name, "scales.shape", "FP8 2D block scale shape mismatch");
                                return;
                            }
                            scale_layout = .block_2d;
                            block_m = ov.block_size;
                        } else if (!checkScaleShapeMatchesPerRowOrGroup(t.shape, sc.shape, ov.group_size)) {
                            try addDiag(a, diags, t.name, "scales.shape", "FP8 group scale shape mismatch");
                            return;
                        }
                    } else if (mlx_params) |mb| {
                        if (ov.block_size != 1) {
                            try addDiag(a, diags, t.name, "block_size", "MLX split format does not use 2D block_size");
                            return;
                        }
                        if (ov.group_size != mb.group_size) {
                            try addDiag(a, diags, t.name, "group_size", "MLX manifest group_size disagrees with format");
                            return;
                        }
                        if (!isValidFloatScaleDType(ov.scale_dtype)) {
                            try addDiag(a, diags, t.name, "scale_dtype", "MLX split manifest entry requires float scale_dtype");
                            return;
                        }
                        if (zp != .affine) {
                            try addDiag(a, diags, t.name, "zero_point", "MLX affine format requires zero_point affine");
                            return;
                        }
                        if (t.dtype != .uint32) {
                            try addDiag(a, diags, t.name, "dtype", "MLX split weight must have U32 dtype");
                            return;
                        }
                        const bname = ov.biases_or_zeros orelse {
                            try addDiag(a, diags, t.name, "biases_or_zeros", "MLX split manifest entry requires biases_or_zeros companion");
                            return;
                        };
                        const bidx = index.get(bname) orelse {
                            try addDiag(a, diags, t.name, "biases_or_zeros", "manifest biases_or_zeros companion missing from shards");
                            return;
                        };
                        if (!try claimEntry(a, diags, entries, bidx, t.name)) return;
                        const b_ref = (try sliceRefFromIndexed(a, entries[bidx])) orelse {
                            try addDiag(a, diags, t.name, "biases_or_zeros", "biases companion rank exceeds MAX_DIMS");
                            return;
                        };
                        biases_ref = b_ref;
                        if (!sameShape(b_ref.shapeSlice(), sc.shape) or !b_ref.storage_dtype.eql(.{ .safetensors = sc.dtype })) {
                            try addDiag(a, diags, t.name, "biases", "MLX biases shape or dtype disagrees with scales");
                            return;
                        }
                        if (sc.shape.len != t.shape.len or
                            !sameShape(sc.shape[0 .. sc.shape.len - 1], t.shape[0 .. t.shape.len - 1]))
                        {
                            try addDiag(a, diags, t.name, "scales.shape", "MLX scales outer dimensions disagree with weight");
                            return;
                        }
                        const n_groups = sc.shape[sc.shape.len - 1];
                        const logical_k = std.math.mul(u64, n_groups, mb.group_size) catch {
                            try addDiag(a, diags, t.name, "shape", "MLX logical K overflow");
                            return;
                        };
                        const total_bits = std.math.mul(u64, logical_k, mb.bits) catch {
                            try addDiag(a, diags, t.name, "shape", "MLX bit width overflow");
                            return;
                        };
                        if (total_bits % 32 != 0 or t.shape[t.shape.len - 1] != total_bits / 32) {
                            try addDiag(a, diags, t.name, "shape", "MLX packed U32 width disagrees with scales shape, bits, and group_size");
                            return;
                        }
                        logical_fixed.dims[logical_fixed.ndim - 1] = logical_k;
                    } else {
                        unreachable;
                    }

                    const data_ref = (try sliceRefFromIndexed(a, entry)) orelse {
                        try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
                        return;
                    };
                    const scale_ref = (try sliceRefFromIndexed(a, entries[scale_idx])) orelse {
                        try addDiag(a, diags, t.name, "scales.shape", "scales companion rank exceeds MAX_DIMS");
                        return;
                    };
                    const storage: StorageRefs = .{
                        .data = data_ref,
                        .scales = scale_ref,
                        .biases_or_zeros = biases_ref,
                    };
                    const total = storage.totalBytes() orelse {
                        try addDiag(a, diags, t.name, "byte_len", "descriptor byte total overflow");
                        return;
                    };
                    try weights.append(a, .{
                        .name = data_ref.name,
                        .logical_shape = logical_fixed.dims,
                        .logical_ndim = logical_fixed.ndim,
                        .encoding = .{
                            .format = .{ .quant = qf },
                            .storage = .split_tensors,
                            .orientation = ov.orientation,
                            .group_size = ov.group_size,
                            .block_m = block_m,
                            .scale_layout = scale_layout,
                            .scale_dtype = ov.scale_dtype,
                            .zero_point = zp,
                            .transform = transform,
                            .pack_order = pack_order,
                            .precision_sensitive = precision_sensitive,
                        },
                        .storage = storage,
                        .total_bytes = total,
                    });
                },
                .raw_dense, .sidecar_container => {
                    try addDiag(a, diags, t.name, "storage", "quantized manifest format cannot use raw_dense or sidecar_container storage");
                },
            }
        },
    }
}

fn resolveMlxTensor(
    a: Allocator,
    diags: *std.ArrayListUnmanaged(Diagnostic),
    weights: *std.ArrayListUnmanaged(WeightDescriptor),
    entries: []IndexedTensor,
    index: *const std.StringHashMapUnmanaged(usize),
    primary_idx: usize,
    mlx: *const config_json.MlxQuant,
) !void {
    const entry = entries[primary_idx];
    const t = entry.header;
    const stem = stripWeightSuffix(t.name);
    const layer_ov = mlx.layerOverride(stem);

    if (layer_ov) |ov| {
        if (ov.kind == .unquantized) {
            if (decode_cpu.WeightPlan.isSupportedDenseTag(t.dtype)) {
                const wd = (try makeDenseDescriptor(a, entry, .row_major_nt, true)) orelse {
                    try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
                    return;
                };
                try weights.append(a, wd);
                return;
            }
            try addDiag(a, diags, t.name, "encoding", "MLX unquantized layer override has non-float tensor dtype");
            return;
        }
    }

    const maybe_scales = try findBySuffix(a, index, stem, ".scales");
    if (maybe_scales == null) {
        if (decode_cpu.WeightPlan.isSupportedDenseTag(t.dtype)) {
            const wd = (try makeDenseDescriptor(a, entry, .row_major_nt, true)) orelse {
                try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
                return;
            };
            try weights.append(a, wd);
            return;
        }
        try addDiag(a, diags, t.name, "encoding", "non-float tensor in MLX checkpoint has no .scales companion");
        return;
    }

    const scale_idx = maybe_scales.?;
    if (!try claimEntry(a, diags, entries, scale_idx, t.name)) return;

    const bits = (if (layer_ov) |ov| ov.bits else null) orelse mlx.bits orelse {
        try addDiag(a, diags, t.name, "bits", "MLX quantization missing bits field");
        return;
    };
    const group_size = (if (layer_ov) |ov| ov.group_size else null) orelse mlx.group_size orelse {
        try addDiag(a, diags, t.name, "group_size", "MLX quantization missing group_size field");
        return;
    };
    // Apple mlx-lm (`mlx.nn.quantize`) documents `mode="affine"` as the default when omitted
    // in `config.json`; any explicitly specified mode other than `"affine"` is refused.
    const mode = (if (layer_ov) |ov| ov.mode else null) orelse mlx.mode;
    if (mode) |m| {
        if (!std.mem.eql(u8, m, "affine")) {
            try addDiag(a, diags, t.name, "mode", "unsupported MLX quantization mode (expected affine)");
            return;
        }
    }
    const qf = mlx_affine.formatFromParams(bits, group_size) orelse {
        try addDiag(a, diags, t.name, "bits", "unsupported MLX (bits, group_size) combination");
        return;
    };
    if (t.dtype != .uint32) {
        try addDiag(a, diags, t.name, "dtype", "MLX quantized weight tensor must have U32 dtype");
        return;
    }

    const bias_idx = (try findBySuffix(a, index, stem, ".biases")) orelse {
        try addDiag(a, diags, t.name, "biases", "MLX affine quantized weight missing .biases companion");
        return;
    };
    if (!try claimEntry(a, diags, entries, bias_idx, t.name)) return;

    const sc = entries[scale_idx].header;
    const bi = entries[bias_idx].header;
    if (!sameShape(sc.shape, bi.shape) or sc.dtype != bi.dtype) {
        try addDiag(a, diags, t.name, "biases", "MLX .biases shape or dtype disagrees with .scales");
        return;
    }
    const scale_dtype = desc.scaleDTypeFromFloatTag(sc.dtype) orelse {
        try addDiag(a, diags, t.name, "scales.dtype", "MLX .scales must have F16, BF16, or F32 dtype");
        return;
    };
    if (t.shape.len < 2 or sc.shape.len != t.shape.len or
        !sameShape(t.shape[0 .. t.shape.len - 1], sc.shape[0 .. sc.shape.len - 1]))
    {
        try addDiag(a, diags, t.name, "scales.shape", "MLX .scales outer dimensions disagree with weight tensor");
        return;
    }
    const n_groups = sc.shape[sc.shape.len - 1];
    const logical_k = std.math.mul(u64, n_groups, group_size) catch {
        try addDiag(a, diags, t.name, "shape", "MLX logical K overflow");
        return;
    };
    const total_bits = std.math.mul(u64, logical_k, bits) catch {
        try addDiag(a, diags, t.name, "shape", "MLX packed bit width overflow");
        return;
    };
    if (total_bits % 32 != 0 or t.shape[t.shape.len - 1] != total_bits / 32) {
        try addDiag(a, diags, t.name, "shape", "MLX packed U32 width disagrees with scales shape, bits, and group_size");
        return;
    }

    const data_ref = (try sliceRefFromIndexed(a, entry)) orelse {
        try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
        return;
    };
    const scale_ref = (try sliceRefFromIndexed(a, entries[scale_idx])) orelse {
        try addDiag(a, diags, t.name, "scales.shape", "scales rank exceeds MAX_DIMS");
        return;
    };
    const bias_ref = (try sliceRefFromIndexed(a, entries[bias_idx])) orelse {
        try addDiag(a, diags, t.name, "biases.shape", "biases rank exceeds MAX_DIMS");
        return;
    };
    var logical_fixed = copyShapeFixed(t.shape) orelse {
        try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
        return;
    };
    logical_fixed.dims[logical_fixed.ndim - 1] = logical_k;

    const storage: StorageRefs = .{
        .data = data_ref,
        .scales = scale_ref,
        .biases_or_zeros = bias_ref,
    };
    const total = storage.totalBytes() orelse {
        try addDiag(a, diags, t.name, "byte_len", "descriptor byte total overflow");
        return;
    };
    try weights.append(a, .{
        .name = data_ref.name,
        .logical_shape = logical_fixed.dims,
        .logical_ndim = logical_fixed.ndim,
        .encoding = .{
            .format = .{ .quant = qf },
            .storage = .split_tensors,
            .orientation = .row_major_nt,
            .group_size = group_size,
            .block_m = 1,
            .scale_layout = .per_group,
            .scale_dtype = scale_dtype,
            .zero_point = .affine,
            .transform = .none,
            .pack_order = .default,
            .precision_sensitive = true,
        },
        .storage = storage,
        .total_bytes = total,
    });
}

fn resolveFp8Tensor(
    a: Allocator,
    diags: *std.ArrayListUnmanaged(Diagnostic),
    weights: *std.ArrayListUnmanaged(WeightDescriptor),
    entries: []IndexedTensor,
    index: *const std.StringHashMapUnmanaged(usize),
    primary_idx: usize,
    fp8: *const config_json.Fp8,
) !void {
    const entry = entries[primary_idx];
    const t = entry.header;

    const qf = float_fp8.fp8QuantFormatFromDType(t.dtype) orelse {
        if (decode_cpu.WeightPlan.isSupportedDenseTag(t.dtype)) {
            const wd = (try makeDenseDescriptor(a, entry, .row_major_nt, true)) orelse {
                try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
                return;
            };
            try weights.append(a, wd);
            return;
        }
        try addDiag(a, diags, t.name, "encoding", "non-float non-FP8 tensor in FP8 checkpoint has no encoding metadata");
        return;
    };

    const stem = stripWeightSuffix(t.name);
    const scale_idx = switch (try findSingleScaleCompanion(a, index, stem, &.{ ".weight_scale_inv", ".weight_scale", ".scale_inv" })) {
        .none => {
            try addDiag(a, diags, t.name, "scales", "FP8 tensor missing scale companion");
            return;
        },
        .ambiguous => {
            try addDiag(a, diags, t.name, "scales", "ambiguous multiple FP8 scale companions present");
            return;
        },
        .single => |idx| idx,
    };
    if (!try claimEntry(a, diags, entries, scale_idx, t.name)) return;
    const sc = entries[scale_idx].header;

    // Derive scale dtype from the artifact (companion tensor's safetensors header dtype);
    // when config.json explicitly declares `scale_fmt`, require exact agreement.
    const scale_dt = float_fp8.fp8ScaleDTypeFromTag(sc.dtype) orelse {
        try addDiag(a, diags, t.name, "scales.dtype", "unsupported FP8 scale companion dtype");
        return;
    };
    if (fp8.canonicalScaleDTypeName()) |canonical_scale_name| {
        const want_scale_dt = manifest.ScaleDType.parse(canonical_scale_name) orelse {
            try addDiag(a, diags, t.name, "scale_fmt", "unsupported FP8 scale_fmt in config.json");
            return;
        };
        if (!isValidFp8ScaleDType(want_scale_dt)) {
            try addDiag(a, diags, t.name, "scale_fmt", "unsupported FP8 scale_fmt in config.json");
            return;
        }
        if (want_scale_dt != scale_dt) {
            try addDiag(a, diags, t.name, "scale_dtype", "FP8 scale companion dtype disagrees with config scale_fmt");
            return;
        }
    }

    var scale_layout: desc.ScaleLayout = .none;
    var block_m: u32 = 1;
    var group_size: u32 = 0;

    if (fp8.weight_block_size) |wbs| {
        if (!checkFp8Block2dScaleShape(t.shape, sc.shape, wbs[0], wbs[1])) {
            try addDiag(a, diags, t.name, "scales.shape", "FP8 2D block scale shape disagrees with weight shape and weight_block_size");
            return;
        }
        scale_layout = .block_2d;
        block_m = wbs[0];
        group_size = wbs[1];
    } else if (isScalarScaleShape(sc.shape)) {
        scale_layout = .per_tensor;
    } else if (checkScaleShapeMatchesPerRowOrGroup(t.shape, sc.shape, 0)) {
        scale_layout = .per_row;
    } else {
        try addDiag(a, diags, t.name, "scales.shape", "FP8 scale shape without weight_block_size matches neither scalar nor per-row layout");
        return;
    }

    const data_ref = (try sliceRefFromIndexed(a, entry)) orelse {
        try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
        return;
    };
    const scale_ref = (try sliceRefFromIndexed(a, entries[scale_idx])) orelse {
        try addDiag(a, diags, t.name, "scales.shape", "scales rank exceeds MAX_DIMS");
        return;
    };
    const fixed = copyShapeFixed(t.shape) orelse {
        try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
        return;
    };
    const storage: StorageRefs = .{
        .data = data_ref,
        .scales = scale_ref,
    };
    const total = storage.totalBytes() orelse {
        try addDiag(a, diags, t.name, "byte_len", "descriptor byte total overflow");
        return;
    };
    try weights.append(a, .{
        .name = data_ref.name,
        .logical_shape = fixed.dims,
        .logical_ndim = fixed.ndim,
        .encoding = .{
            .format = .{ .quant = qf },
            .storage = .split_tensors,
            .orientation = .row_major_nt,
            .group_size = group_size,
            .block_m = block_m,
            .scale_layout = scale_layout,
            .scale_dtype = scale_dt,
            .zero_point = .none,
            .transform = .none,
            .pack_order = .default,
            .precision_sensitive = true,
        },
        .storage = storage,
        .total_bytes = total,
    });
}

fn isInListExact(list: []const []const u8, name: []const u8, stem: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, name) or std.mem.eql(u8, item, stem)) return true;
    }
    return false;
}

fn selectCompressedTensorsGroup(
    ct: *const config_json.CompressedTensors,
    name: []const u8,
    stem: []const u8,
) union(enum) { single: config_json.CompressedTensorsGroup, ambiguous, none } {
    if (ct.groups.len == 0) return .none;
    if (ct.groups.len == 1) return .{ .single = ct.groups[0] };

    var matched: ?config_json.CompressedTensorsGroup = null;
    for (ct.groups) |g| {
        const targets = g.targets orelse continue;
        if (isInListExact(targets, name, stem)) {
            if (matched != null) return .ambiguous;
            matched = g;
        }
    }
    if (matched) |m| return .{ .single = m };
    return .ambiguous;
}

fn resolveCompressedTensorsTensor(
    a: Allocator,
    diags: *std.ArrayListUnmanaged(Diagnostic),
    weights: *std.ArrayListUnmanaged(WeightDescriptor),
    entries: []IndexedTensor,
    index: *const std.StringHashMapUnmanaged(usize),
    primary_idx: usize,
    ct: *const config_json.CompressedTensors,
) !void {
    const entry = entries[primary_idx];
    const t = entry.header;
    const stem = stripWeightSuffix(t.name);

    if (isInListExact(ct.ignore, t.name, stem)) {
        if (decode_cpu.WeightPlan.isSupportedDenseTag(t.dtype)) {
            const wd = (try makeDenseDescriptor(a, entry, .row_major_nt, true)) orelse {
                try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
                return;
            };
            try weights.append(a, wd);
            return;
        }
        try addDiag(a, diags, t.name, "encoding", "ignored compressed-tensors tensor has non-float dtype");
        return;
    }

    // Unquantized dense float layers (norms, embeddings, biases) remain dense float.
    if (decode_cpu.WeightPlan.isSupportedDenseTag(t.dtype)) {
        const wd = (try makeDenseDescriptor(a, entry, .row_major_nt, true)) orelse {
            try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
            return;
        };
        try weights.append(a, wd);
        return;
    }

    const group = switch (selectCompressedTensorsGroup(ct, t.name, stem)) {
        .single => |g| g,
        .none => {
            try addDiag(a, diags, t.name, "config_groups", "compressed-tensors has no matching weight group");
            return;
        },
        .ambiguous => {
            try addDiag(a, diags, t.name, "config_groups", "compressed-tensors has multiple config_groups without unambiguous target match");
            return;
        },
    };
    const wcfg = group.weights orelse {
        try addDiag(a, diags, t.name, "weights", "compressed-tensors group missing weights block");
        return;
    };
    const wtype = wcfg.type orelse {
        try addDiag(a, diags, t.name, "weights.type", "compressed-tensors weights missing type");
        return;
    };
    const nbits = wcfg.num_bits orelse {
        try addDiag(a, diags, t.name, "weights.num_bits", "compressed-tensors weights missing num_bits");
        return;
    };
    const strategy = wcfg.strategy orelse {
        try addDiag(a, diags, t.name, "weights.strategy", "compressed-tensors weights missing strategy");
        return;
    };

    const scale_idx = switch (try findSingleScaleCompanion(a, index, stem, &.{ ".weight_scale", ".weight_scale_inv", ".scale_inv" })) {
        .none => {
            try addDiag(a, diags, t.name, "scales", "compressed-tensors quantized weight missing scale companion");
            return;
        },
        .ambiguous => {
            try addDiag(a, diags, t.name, "scales", "ambiguous multiple scale companions for compressed-tensors weight");
            return;
        },
        .single => |idx| idx,
    };
    if (!try claimEntry(a, diags, entries, scale_idx, t.name)) return;
    const sc = entries[scale_idx].header;
    const scale_dtype = desc.scaleDTypeFromFloatTag(sc.dtype) orelse {
        try addDiag(a, diags, t.name, "scales.dtype", "compressed-tensors scale companion must have float dtype");
        return;
    };

    if (std.mem.eql(u8, wtype, "int") and nbits == 8 and (wcfg.symmetric orelse false)) {
        if (t.dtype != .int8) {
            try addDiag(a, diags, t.name, "dtype", "compressed-tensors INT8 weight must have I8 dtype");
            return;
        }
        var scale_layout: desc.ScaleLayout = .none;
        var group_size: u32 = 0;
        if (std.mem.eql(u8, strategy, "channel")) {
            if (!checkScaleShapeMatchesPerRowOrGroup(t.shape, sc.shape, 0)) {
                try addDiag(a, diags, t.name, "scales.shape", "compressed-tensors per-channel INT8 scale count mismatch");
                return;
            }
            scale_layout = .per_row;
        } else if (std.mem.eql(u8, strategy, "group")) {
            const gs = wcfg.group_size orelse {
                try addDiag(a, diags, t.name, "group_size", "compressed-tensors group strategy missing group_size");
                return;
            };
            if (gs == 0 or !checkScaleShapeMatchesPerRowOrGroup(t.shape, sc.shape, gs)) {
                try addDiag(a, diags, t.name, "scales.shape", "compressed-tensors grouped INT8 scale count mismatch");
                return;
            }
            scale_layout = .per_group;
            group_size = gs;
        } else if (std.mem.eql(u8, strategy, "tensor")) {
            if (!isScalarScaleShape(sc.shape)) {
                try addDiag(a, diags, t.name, "scales.shape", "compressed-tensors per-tensor INT8 scale must be scalar");
                return;
            }
            scale_layout = .per_tensor;
        } else {
            try addDiag(a, diags, t.name, "weights.strategy", "unsupported compressed-tensors INT8 strategy");
            return;
        }

        const data_ref = (try sliceRefFromIndexed(a, entry)) orelse {
            try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
            return;
        };
        const scale_ref = (try sliceRefFromIndexed(a, entries[scale_idx])) orelse {
            try addDiag(a, diags, t.name, "scales.shape", "scales rank exceeds MAX_DIMS");
            return;
        };
        const fixed = copyShapeFixed(t.shape) orelse {
            try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
            return;
        };
        const storage: StorageRefs = .{
            .data = data_ref,
            .scales = scale_ref,
        };
        const total = storage.totalBytes() orelse {
            try addDiag(a, diags, t.name, "byte_len", "descriptor byte total overflow");
            return;
        };
        try weights.append(a, .{
            .name = data_ref.name,
            .logical_shape = fixed.dims,
            .logical_ndim = fixed.ndim,
            .encoding = .{
                .format = .int8_sym,
                .storage = .split_tensors,
                .orientation = .row_major_nt,
                .group_size = group_size,
                .block_m = 1,
                .scale_layout = scale_layout,
                .scale_dtype = scale_dtype,
                .zero_point = .symmetric,
                .transform = .none,
                .pack_order = .default,
                .precision_sensitive = true,
            },
            .storage = storage,
            .total_bytes = total,
        });
        return;
    }

    if (std.mem.eql(u8, wtype, "float") and nbits == 8) {
        const qf = float_fp8.fp8QuantFormatFromDType(t.dtype) orelse {
            try addDiag(a, diags, t.name, "dtype", "compressed-tensors FP8 weight must have FP8 dtype");
            return;
        };
        var scale_layout: desc.ScaleLayout = .none;
        var block_m: u32 = 1;
        var group_size: u32 = 0;
        if (std.mem.eql(u8, strategy, "block")) {
            const bs = wcfg.block_structure orelse {
                try addDiag(a, diags, t.name, "block_structure", "compressed-tensors block FP8 missing block_structure");
                return;
            };
            if (bs.len != 2 or !checkFp8Block2dScaleShape(t.shape, sc.shape, bs[0], bs[1])) {
                try addDiag(a, diags, t.name, "scales.shape", "compressed-tensors block FP8 scale shape mismatch");
                return;
            }
            scale_layout = .block_2d;
            block_m = bs[0];
            group_size = bs[1];
        } else if (std.mem.eql(u8, strategy, "channel")) {
            if (!checkScaleShapeMatchesPerRowOrGroup(t.shape, sc.shape, 0)) {
                try addDiag(a, diags, t.name, "scales.shape", "compressed-tensors per-channel FP8 scale count mismatch");
                return;
            }
            scale_layout = .per_row;
        } else if (std.mem.eql(u8, strategy, "tensor")) {
            if (!isScalarScaleShape(sc.shape)) {
                try addDiag(a, diags, t.name, "scales.shape", "compressed-tensors per-tensor FP8 scale must be scalar");
                return;
            }
            scale_layout = .per_tensor;
        } else {
            try addDiag(a, diags, t.name, "weights.strategy", "unsupported compressed-tensors FP8 strategy");
            return;
        }

        const data_ref = (try sliceRefFromIndexed(a, entry)) orelse {
            try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
            return;
        };
        const scale_ref = (try sliceRefFromIndexed(a, entries[scale_idx])) orelse {
            try addDiag(a, diags, t.name, "scales.shape", "scales rank exceeds MAX_DIMS");
            return;
        };
        const fixed = copyShapeFixed(t.shape) orelse {
            try addDiag(a, diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
            return;
        };
        const storage: StorageRefs = .{
            .data = data_ref,
            .scales = scale_ref,
        };
        const total = storage.totalBytes() orelse {
            try addDiag(a, diags, t.name, "byte_len", "descriptor byte total overflow");
            return;
        };
        try weights.append(a, .{
            .name = data_ref.name,
            .logical_shape = fixed.dims,
            .logical_ndim = fixed.ndim,
            .encoding = .{
                .format = .{ .quant = qf },
                .storage = .split_tensors,
                .orientation = .row_major_nt,
                .group_size = group_size,
                .block_m = block_m,
                .scale_layout = scale_layout,
                .scale_dtype = scale_dtype,
                .zero_point = .none,
                .transform = .none,
                .pack_order = .default,
                .precision_sensitive = true,
            },
            .storage = storage,
            .total_bytes = total,
        });
        return;
    }

    try addDiag(a, diags, t.name, "weights", "unsupported compressed-tensors weight quantization scheme");
}

/// Detect validated per-tensor `WeightDescriptor`s across one or more parsed Safetensors shards.
pub fn detectSafetensors(
    allocator: Allocator,
    shards: []const *const safetensors_meta.Header,
    config: ?*const config_json.Config,
    overrides: ?*const manifest.OverrideManifest,
) !DetectResult {
    var result: DetectResult = .{
        .arena = std.heap.ArenaAllocator.init(allocator),
    };
    errdefer result.deinit();
    const a = result.arena.allocator();

    var weights: std.ArrayListUnmanaged(WeightDescriptor) = .empty;
    var diags: std.ArrayListUnmanaged(Diagnostic) = .empty;

    // 1. Validate checkpoint-level config.json blocks before per-tensor resolution.
    if (config) |cfg| {
        if (!try validateConfigCheckpoint(a, &diags, cfg)) {
            result.weights = weights.items;
            result.diagnostics = diags.items;
            return result;
        }
    }

    // 2. Index every tensor across all shards; refuse cross-shard duplicates and rank overflows.
    var entries_list: std.ArrayListUnmanaged(IndexedTensor) = .empty;
    var index: std.StringHashMapUnmanaged(usize) = .empty;
    for (shards, 0..) |hdr, s_idx_usize| {
        const s_idx = std.math.cast(u32, s_idx_usize) orelse return error.OutOfMemory;
        for (hdr.tensors) |t| {
            if (checkedNdim(t.shape.len) == null) {
                try addDiag(a, &diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
                continue;
            }
            if (index.contains(t.name)) {
                try addDiag(a, &diags, t.name, "shard", "duplicate tensor name across safetensors shards");
                continue;
            }
            const entry_idx = entries_list.items.len;
            try entries_list.append(a, .{
                .shard_idx = s_idx,
                .header = t,
                .data_base_offset = hdr.data_base_offset,
                .claimed = false,
                .is_companion = hasCompanionSuffix(t.name),
            });
            try index.put(a, t.name, entry_idx);
        }
    }
    const entries = entries_list.items;

    // Mark companions explicitly named in manifest overrides and diagnose missing override targets.
    if (overrides) |ov_map| {
        for (ov_map.tensors) |ov| {
            if (!index.contains(ov.name)) {
                try addDiag(a, &diags, ov.name, "manifest", "manifest override references missing tensor");
            }
            const explicit_companions = [_]?[]const u8{
                ov.scales,
                ov.biases_or_zeros,
                ov.super_scales,
                ov.g_idx,
                ov.quant_map,
            };
            for (explicit_companions) |maybe_c| {
                if (maybe_c) |cname| {
                    if (index.get(cname)) |cidx| {
                        entries[cidx].is_companion = true;
                    }
                }
            }
        }
    }

    // 3. Resolve every primary tensor deterministically (sorted by tensor name).
    var primary_indices: std.ArrayListUnmanaged(usize) = .empty;
    for (entries, 0..) |e, idx| {
        if (!e.is_companion) try primary_indices.append(a, idx);
    }
    std.mem.sort(usize, primary_indices.items, entries, struct {
        fn lessThan(ctx: []IndexedTensor, lhs: usize, rhs: usize) bool {
            return std.mem.lessThan(u8, ctx[lhs].header.name, ctx[rhs].header.name);
        }
    }.lessThan);

    const cfg_method: config_json.QuantMethod = if (config) |cfg| cfg.method() else .none;

    for (primary_indices.items) |idx| {
        entries[idx].claimed = true;
        const t = entries[idx].header;

        if (overrides) |ov_map| {
            if (ov_map.get(t.name)) |ov| {
                if (cfg_method != .none) {
                    try addDiag(a, &diags, t.name, "manifest", "manifest override conflicts with config.json quantization block");
                    continue;
                }
                try resolveManifestTensor(a, &diags, &weights, entries, &index, idx, ov);
                continue;
            }
        }

        switch (cfg_method) {
            .mlx => try resolveMlxTensor(a, &diags, &weights, entries, &index, idx, &config.?.mlx.?),
            .fp8 => try resolveFp8Tensor(a, &diags, &weights, entries, &index, idx, &config.?.fp8.?),
            .compressed_tensors => try resolveCompressedTensorsTensor(
                a,
                &diags,
                &weights,
                entries,
                &index,
                idx,
                &config.?.compressed_tensors.?,
            ),
            .none => {
                if (decode_cpu.WeightPlan.isSupportedDenseTag(t.dtype)) {
                    const wd = (try makeDenseDescriptor(a, entries[idx], .row_major_nt, true)) orelse {
                        try addDiag(a, &diags, t.name, "shape", "tensor rank exceeds MAX_DIMS");
                        continue;
                    };
                    try weights.append(a, wd);
                } else {
                    try addDiag(a, &diags, t.name, "encoding", "ambiguous or unsupported raw tensor dtype without encoding metadata");
                }
            },
            .gptq, .awq, .bitsandbytes, .hint => unreachable,
        }
    }

    // 4. Every tensor across all shards must be claimed (orphan companions return a diagnostic).
    for (entries) |e| {
        if (!e.claimed) {
            try addDiag(a, &diags, e.header.name, "companion", "unclaimed orphan companion tensor");
        }
    }

    result.weights = weights.items;
    result.diagnostics = diags.items;
    return result;
}

/// Convenience wrapper for single-shard Safetensors detection.
pub fn detectSafetensorsSingle(
    allocator: Allocator,
    header: *const safetensors_meta.Header,
    config: ?*const config_json.Config,
    overrides: ?*const manifest.OverrideManifest,
) !DetectResult {
    const shards = [_]*const safetensors_meta.Header{header};
    return detectSafetensors(allocator, &shards, config, overrides);
}
