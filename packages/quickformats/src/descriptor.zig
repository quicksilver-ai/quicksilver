// SPDX-License-Identifier: Apache-2.0
//! Backend-neutral weight and expert-collection descriptors for `quickformats` (`#181`).
//!
//! Pure `std`-only metadata and byte-range references (zero dependency on `quicksilver`).
//! Reuses single-owner enums from `registry.zig`, `containers/safetensors_meta.zig`,
//! `containers/gguf.zig`, and `containers/manifest.zig` with zero copied format or layout tables.

const std = @import("std");
const registry = @import("registry.zig");
const safetensors_meta = @import("containers/safetensors_meta.zig");
const gguf = @import("containers/gguf.zig");
const manifest = @import("containers/manifest.zig");
const row_codec = @import("codecs/row_codec.zig");
const decode_cpu = @import("decode_cpu.zig");

pub const MAX_DIMS: usize = safetensors_meta.MAX_DIMS;
pub const DTypeTag = safetensors_meta.DTypeTag;
pub const QuantFormat = registry.QuantFormat;
pub const GgmlType = gguf.GgmlType;

// Single-owner layout/scale/transform enums shared directly with `containers/manifest.zig`.
pub const StorageLayout = manifest.StorageLayout;
pub const Orientation = manifest.Orientation;
pub const ScaleDType = manifest.ScaleDType;
pub const TransformKind = manifest.TransformKind;
pub const ZeroPointKind = manifest.ZeroPointKind;
pub const PackOrder = manifest.PackOrder;

/// Structured diagnostic returned for ambiguous, conflicting, malformed, or unsupported
/// weight encodings and expert collections.
pub const Diagnostic = struct {
    tensor_name: []const u8,
    field: []const u8,
    reason: []const u8,
};

/// Single-owner format identity composing dense `DTypeTag`, `registry.QuantFormat`, and
/// explicit unrotated symmetric scaled INT8 without mirroring `QuantFormat` variants.
pub const FormatSpec = union(enum) {
    dense: DTypeTag,
    quant: QuantFormat,
    int8_sym,

    /// Exact manifest format parser (zero aliases; `"gptq"`, `"fp4"`, `"q4"`, etc. return `null`).
    pub fn parseExactManifest(s: []const u8) ?FormatSpec {
        if (std.mem.eql(u8, s, "f32")) return .{ .dense = .float32 };
        if (std.mem.eql(u8, s, "fp16")) return .{ .dense = .float16 };
        if (std.mem.eql(u8, s, "bf16")) return .{ .dense = .bfloat16 };
        if (std.mem.eql(u8, s, "int8_sym")) return .int8_sym;
        if (std.meta.stringToEnum(QuantFormat, s)) |qf| {
            return .{ .quant = qf };
        }
        return null;
    }

    pub fn eql(a: FormatSpec, b: FormatSpec) bool {
        return std.meta.eql(a, b);
    }
};

/// Container-native storage element type of a `TensorSliceRef` (GGUF quantized tensors retain
/// their exact `GgmlType` rather than a synthetic `.uint8` `DTypeTag`).
pub const StorageDType = union(enum) {
    safetensors: DTypeTag,
    ggml: GgmlType,

    pub fn eql(a: StorageDType, b: StorageDType) bool {
        return std.meta.eql(a, b);
    }
};

/// Granularity of scaling factors for a weight tensor.
pub const ScaleLayout = enum {
    none,
    inline_block,
    per_tensor,
    per_row,
    per_group,
    block_2d,
};

/// Semantic role of auxiliary companion slots in `StorageRefs.aux`.
pub const AuxRole = enum {
    none,
    super_scales,
    g_idx,
    lut_or_codebook,
    selector,
    hadamard_suh,
    hadamard_svh,
};

/// Checked byte-range and storage shape reference into one checkpoint shard or file.
pub const TensorSliceRef = struct {
    name: []const u8,
    shard_idx: u32,
    byte_offset: u64,
    byte_len: u64,
    storage_dtype: StorageDType,
    storage_shape: [MAX_DIMS]u64,
    ndim: u8,

    pub fn shapeSlice(self: *const TensorSliceRef) []const u64 {
        return self.storage_shape[0..self.ndim];
    }
};

/// Fixed 5-slot storage reference bundle (`data`, `scales`, `biases_or_zeros`, `aux[2]`).
pub const StorageRefs = struct {
    data: TensorSliceRef,
    scales: ?TensorSliceRef = null,
    biases_or_zeros: ?TensorSliceRef = null,
    aux: [2]?TensorSliceRef = .{ null, null },
    aux_roles: [2]AuxRole = .{ .none, .none },

    pub fn totalBytes(self: *const StorageRefs) ?u64 {
        var total = self.data.byte_len;
        if (self.scales) |s| total = std.math.add(u64, total, s.byte_len) catch return null;
        if (self.biases_or_zeros) |b| total = std.math.add(u64, total, b.byte_len) catch return null;
        for (self.aux) |maybe_aux| {
            if (maybe_aux) |a| total = std.math.add(u64, total, a.byte_len) catch return null;
        }
        return total;
    }
};

/// Complete encoding metadata for one logical weight tensor or uniform expert collection.
/// `precision_sensitive` defaults fail-closed to `true` when not explicitly declared.
pub const Encoding = struct {
    format: FormatSpec,
    storage: StorageLayout,
    orientation: Orientation,
    group_size: u32,
    block_m: u32,
    scale_layout: ScaleLayout,
    scale_dtype: ScaleDType,
    zero_point: ZeroPointKind,
    transform: TransformKind,
    pack_order: PackOrder,
    precision_sensitive: bool,

    pub fn eql(a: Encoding, b: Encoding) bool {
        return std.meta.eql(a, b);
    }

    /// Returns the exact name of the first differing `Encoding` field, or `null` if identical.
    /// Every field of `Encoding` is checked; adding a field without updating this comparator
    /// fails compilation at comptime.
    pub fn firstDiffField(a: Encoding, b: Encoding) ?[]const u8 {
        comptime {
            const expected_fields = 11;
            if (@typeInfo(Encoding).@"struct".field_names.len != expected_fields) {
                @compileError("Encoding field count changed; update Encoding.firstDiffField");
            }
        }
        if (!a.format.eql(b.format)) return "format";
        if (a.storage != b.storage) return "storage";
        if (a.orientation != b.orientation) return "orientation";
        if (a.group_size != b.group_size) return "group_size";
        if (a.block_m != b.block_m) return "block_m";
        if (a.scale_layout != b.scale_layout) return "scale_layout";
        if (a.scale_dtype != b.scale_dtype) return "scale_dtype";
        if (a.zero_point != b.zero_point) return "zero_point";
        if (a.transform != b.transform) return "transform";
        if (a.pack_order != b.pack_order) return "pack_order";
        if (a.precision_sensitive != b.precision_sensitive) return "precision_sensitive";
        return null;
    }

    /// True iff `decode_cpu.WeightPlan` implements CPU reference decoding for this exact
    /// encoding (format, storage, orientation, group_size, block_m, scale_layout, scale_dtype,
    /// zero_point, transform, pack_order). Refuses any layout field not implemented by
    /// `decode_cpu.WeightPlan` / `row_codec.dequantizeRow`, and refuses all split layouts until `#183`.
    pub fn canDecodeCpu(self: Encoding) bool {
        if (self.orientation != .row_major_nt) return false;
        if (self.pack_order != .default) return false;
        if (self.block_m != 1) return false;
        return switch (self.format) {
            .dense => |tag| self.storage == .raw_dense and
                decode_cpu.WeightPlan.isSupportedDenseTag(tag) and
                self.group_size == 0 and
                self.scale_layout == .none and
                self.scale_dtype == .none and
                self.zero_point == .none and
                self.transform == .none,
            .quant => |qf| blk: {
                if (self.storage != .interleaved_blocks) break :blk false;
                const spec = row_codec.interleavedSpec(qf);
                const want_scale_layout: ScaleLayout = if (spec.is_dense_float) .none else .inline_block;
                break :blk self.group_size == spec.group_size and
                    self.scale_layout == want_scale_layout and
                    self.scale_dtype == spec.scale_dtype and
                    self.zero_point == spec.zero_point and
                    self.transform == spec.transform;
            },
            .int8_sym => false,
        };
    }
};

/// Validated metadata and storage descriptor for a single logical weight tensor.
/// For 2D matrices, `logical_shape[0..2]` is always `[out_features, in_features]` (`[N, K]`).
pub const WeightDescriptor = struct {
    name: []const u8,
    logical_shape: [MAX_DIMS]u64,
    logical_ndim: u8,
    encoding: Encoding,
    storage: StorageRefs,
    total_bytes: u64,

    pub fn shapeSlice(self: *const WeightDescriptor) []const u64 {
        return self.logical_shape[0..self.logical_ndim];
    }

    /// Construct a CPU reference `WeightPlan` for this descriptor against shard byte buffers.
    /// Refuses split layouts and any non-canonical orientation, transform, pack_order, zero_point,
    /// scale_dtype, or external companion slots with `error.UnsupportedDecodeLayout`.
    pub fn toCpuWeightPlan(
        self: *const WeightDescriptor,
        shard_buffers: []const []const u8,
    ) !decode_cpu.WeightPlan {
        if (!self.encoding.canDecodeCpu()) return error.UnsupportedDecodeLayout;
        if (self.storage.scales != null or
            self.storage.biases_or_zeros != null or
            self.storage.aux[0] != null or
            self.storage.aux[1] != null)
        {
            return error.UnsupportedDecodeLayout;
        }
        if (self.logical_ndim == 0) return error.InvalidShape;
        const data_ref = self.storage.data;
        if (data_ref.shard_idx >= shard_buffers.len) return error.InvalidShardIndex;
        const shard = shard_buffers[data_ref.shard_idx];
        const start = std.math.cast(usize, data_ref.byte_offset) orelse return error.InvalidShape;
        const len = std.math.cast(usize, data_ref.byte_len) orelse return error.InvalidShape;
        const end = std.math.add(usize, start, len) catch return error.InvalidShape;
        if (end > shard.len) return error.InvalidShape;

        const width = std.math.cast(usize, self.logical_shape[self.logical_ndim - 1]) orelse return error.InvalidShape;
        const layout: decode_cpu.WeightPlan.Layout = switch (self.encoding.format) {
            .dense => |tag| decode_cpu.WeightPlan.layoutForDTypeTag(tag) catch return error.UnsupportedDecodeLayout,
            .quant => |qf| .{ .blocks = qf },
            .int8_sym => return error.UnsupportedDecodeLayout,
        };
        return decode_cpu.WeightPlan.init(layout, width, shard[start..end]);
    }
};

pub const ExpertCollectionStorage = union(enum) {
    stacked: StorageRefs,
    per_expert: []const StorageRefs,
};

/// Validated descriptor for routed MoE experts of one projection in one layer.
/// Shared experts remain standalone `WeightDescriptor`s.
pub const ExpertCollectionDescriptor = struct {
    collection_name: []const u8,
    num_experts: u32,
    encoding: Encoding,
    expert_logical_shape: [2]u64,
    storage: ExpertCollectionStorage,
    total_bytes: u64,
};

/// Cross-check a Safetensors `DTypeTag` against a `manifest.ScaleDType`.
pub fn scaleDTypeMatchesSafetensors(scale_dtype: ScaleDType, tag: DTypeTag) bool {
    return switch (scale_dtype) {
        .f32 => tag == .float32,
        .bf16 => tag == .bfloat16,
        .f16 => tag == .float16,
        .e8m0 => tag == .uint8,
        .fp8_e4m3 => tag == .f8_e4m3,
        .u8_lut_sel => tag == .uint8,
        .u4_lut_sel => tag == .uint8,
        .none => false,
    };
}

/// Convert a Safetensors scale companion `DTypeTag` to `ScaleDType` when unambiguous.
pub fn scaleDTypeFromFloatTag(tag: DTypeTag) ?ScaleDType {
    return switch (tag) {
        .float32 => .f32,
        .bfloat16 => .bf16,
        .float16 => .f16,
        else => null,
    };
}
