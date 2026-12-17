//! Backend-neutral weight and expert-collection descriptors for `quickformats` (`#181`).
//!
//! Pure `std`-only metadata and byte-range references (zero dependency on `quicksilver`).
//! Operators (`#111` `qs.llm`) wrap these descriptors with handle-based device tensor views.

const std = @import("std");
const registry = @import("registry.zig");
const safetensors_meta = @import("containers/safetensors_meta.zig");

pub const MAX_DIMS: usize = safetensors_meta.MAX_DIMS;
pub const DTypeTag = safetensors_meta.DTypeTag;

/// Structured, zero-allocation (when borrowed/static) diagnostic returned for ambiguous,
/// conflicting, malformed, or unsupported weight encodings and expert collections.
pub const Diagnostic = struct {
    tensor_name: []const u8,
    field: []const u8,
    reason: []const u8,
};

/// Canonical format identifier covering dense FP32, exact unrotated symmetric scaled INT8,
/// and every quantization format registered in `registry.QuantFormat`.
pub const FormatId = enum(u32) {
    // Dense float passthrough
    f32 = 0,
    fp16 = 1,
    bf16 = 2,
    // Exact unrotated symmetric scaled INT8 (zero-copy passthrough contract)
    int8_sym = 3,
    // OCP FP8
    fp8_e4m3 = 10,
    fp8_e5m2 = 11,
    // OCP Microscaling & Blackwell
    mxfp8_e4m3 = 20,
    mxfp6_e3m2 = 21,
    mxfp4 = 22,
    nvfp4 = 23,
    // HINT Hadamard-rotated
    hint8_h256 = 30,
    hint4l_g16_h256 = 31,
    hint4m_g32_h256 = 32,
    // MLX Affine
    mlx_q8_g64 = 40,
    mlx_q6_g64 = 41,
    mlx_q4_g64 = 42,
    mlx_q4_g32 = 43,
    mlx_q3_g64 = 44,
    mlx_q2_g64 = 45,
    // GGUF Legacy & K-Quants
    gguf_q8_0 = 50,
    gguf_q6_k = 51,
    gguf_q5_k = 52,
    gguf_q4_k = 53,
    gguf_q4_0 = 54,
    gguf_q3_k = 55,
    gguf_q2_k = 56,
    // AWQ / NF4 / BitNet
    awq_int4_g128 = 60,
    nf4_g64 = 61,
    bitnet_i2_s = 62,

    pub fn fromQuantFormat(fmt: registry.QuantFormat) FormatId {
        return switch (fmt) {
            .fp16 => .fp16,
            .bf16 => .bf16,
            .fp8_e4m3 => .fp8_e4m3,
            .fp8_e5m2 => .fp8_e5m2,
            .mxfp8_e4m3 => .mxfp8_e4m3,
            .mxfp6_e3m2 => .mxfp6_e3m2,
            .mxfp4 => .mxfp4,
            .nvfp4 => .nvfp4,
            .hint8_h256 => .hint8_h256,
            .hint4l_g16_h256 => .hint4l_g16_h256,
            .hint4m_g32_h256 => .hint4m_g32_h256,
            .mlx_q8_g64 => .mlx_q8_g64,
            .mlx_q6_g64 => .mlx_q6_g64,
            .mlx_q4_g64 => .mlx_q4_g64,
            .mlx_q4_g32 => .mlx_q4_g32,
            .mlx_q3_g64 => .mlx_q3_g64,
            .mlx_q2_g64 => .mlx_q2_g64,
            .gguf_q8_0 => .gguf_q8_0,
            .gguf_q6_k => .gguf_q6_k,
            .gguf_q5_k => .gguf_q5_k,
            .gguf_q4_k => .gguf_q4_k,
            .gguf_q4_0 => .gguf_q4_0,
            .gguf_q3_k => .gguf_q3_k,
            .gguf_q2_k => .gguf_q2_k,
            .awq_int4_g128 => .awq_int4_g128,
            .nf4_g64 => .nf4_g64,
            .bitnet_i2_s => .bitnet_i2_s,
        };
    }

    pub fn toQuantFormat(self: FormatId) ?registry.QuantFormat {
        return switch (self) {
            .f32, .int8_sym => null,
            .fp16 => .fp16,
            .bf16 => .bf16,
            .fp8_e4m3 => .fp8_e4m3,
            .fp8_e5m2 => .fp8_e5m2,
            .mxfp8_e4m3 => .mxfp8_e4m3,
            .mxfp6_e3m2 => .mxfp6_e3m2,
            .mxfp4 => .mxfp4,
            .nvfp4 => .nvfp4,
            .hint8_h256 => .hint8_h256,
            .hint4l_g16_h256 => .hint4l_g16_h256,
            .hint4m_g32_h256 => .hint4m_g32_h256,
            .mlx_q8_g64 => .mlx_q8_g64,
            .mlx_q6_g64 => .mlx_q6_g64,
            .mlx_q4_g64 => .mlx_q4_g64,
            .mlx_q4_g32 => .mlx_q4_g32,
            .mlx_q3_g64 => .mlx_q3_g64,
            .mlx_q2_g64 => .mlx_q2_g64,
            .gguf_q8_0 => .gguf_q8_0,
            .gguf_q6_k => .gguf_q6_k,
            .gguf_q5_k => .gguf_q5_k,
            .gguf_q4_k => .gguf_q4_k,
            .gguf_q4_0 => .gguf_q4_0,
            .gguf_q3_k => .gguf_q3_k,
            .gguf_q2_k => .gguf_q2_k,
            .awq_int4_g128 => .awq_int4_g128,
            .nf4_g64 => .nf4_g64,
            .bitnet_i2_s => .bitnet_i2_s,
        };
    }

    pub fn fromString(s: []const u8) ?FormatId {
        if (std.mem.eql(u8, s, "f32") or std.mem.eql(u8, s, "fp32") or std.mem.eql(u8, s, "float32")) return .f32;
        if (std.mem.eql(u8, s, "int8_sym") or std.mem.eql(u8, s, "int8") or std.mem.eql(u8, s, "i8_sym")) return .int8_sym;
        if (registry.QuantFormat.fromString(s)) |qf| return fromQuantFormat(qf);
        return null;
    }

    pub fn isDenseFloat(self: FormatId) bool {
        return self == .f32 or self == .fp16 or self == .bf16;
    }

    pub fn name(self: FormatId) []const u8 {
        return @tagName(self);
    }
};

pub const StorageLayout = enum {
    dense,
    block_interleaved,
    split_companion,
    trellis_packed,
};

/// Physical matrix orientation. Regardless of physical orientation, `WeightDescriptor.logical_shape`
/// for 2D matrices ALWAYS uses `[out_features, in_features]` (`[N, K]`).
pub const Orientation = enum {
    row_major_nk,
    col_major_kn,
};

pub const ScaleLayout = enum {
    none,
    inline_block,
    per_row,
    per_group,
    block_2d,
    two_level_tensor_and_group,
    two_level_superblock,
    block_major_kn,
};

pub const ScalarDType = enum {
    none,
    f32,
    f16,
    bf16,
    e8m0,
    e4m3,
    u8,
    i8,
};

pub const ZeroPointKind = enum {
    none,
    affine_bias,
    integer_zero,
    symmetric_offset,
};

pub const TransformKind = enum {
    none,
    wht256,
    wht128,
    wht16,
    hadamard_2d_16x16,
    g_idx_perm,
};

pub const PackOrder = enum {
    none,
    lsb_first,
    msb_first,
    interleaved_32,
    bitstream,
    trellis_packed,
};

pub const AuxRole = enum {
    none,
    super_scales,
    g_idx,
    lut_or_codebook,
    selector,
    hadamard_suh,
    hadamard_svh,
};

pub const ScaleContract = struct {
    layout: ScaleLayout = .none,
    dtype: ScalarDType = .none,
    super_scale_dtype: ScalarDType = .none,
    symmetric: bool = false,
    zero_point_kind: ZeroPointKind = .none,
    zero_point_offset: i8 = 0,
    axis: u8 = 1,
    group_size: u32 = 0,

    pub fn eql(a: ScaleContract, b: ScaleContract) bool {
        return std.meta.eql(a, b);
    }
};

pub const Encoding = struct {
    format: FormatId,
    format_version: u16 = 1,
    storage_layout: StorageLayout = .dense,
    orientation: Orientation = .row_major_nk,
    group_axis: u8 = 1,
    group_size: u32 = 0,
    block_m: u32 = 1,
    scale_contract: ScaleContract = .{},
    transform: TransformKind = .none,
    pack_order: PackOrder = .none,
    rate_x8: u8 = 0,
    precision_sensitive: bool = false,

    pub fn eql(a: Encoding, b: Encoding) bool {
        return std.meta.eql(a, b);
    }
};

/// Pure byte-range reference to one tensor inside a single or sharded container.
pub const TensorSliceRef = struct {
    name: []const u8,
    shard_idx: u32 = 0,
    byte_offset: u64,
    byte_len: u64,
    storage_dtype: DTypeTag,
    storage_shape: [MAX_DIMS]u64 = @splat(0),
    storage_ndim: u8 = 0,

    pub fn shapeSlice(self: *const TensorSliceRef) []const u64 {
        return self.storage_shape[0..self.storage_ndim];
    }
};

/// Fixed 5-slot zero-allocation companion storage binding aligned with `#111` `qs.llm.WeightStorage`
/// and `#223` `QfLoader_<Fmt>::Params`.
pub const StorageRefs = struct {
    data: TensorSliceRef,
    scales: ?TensorSliceRef = null,
    biases_or_zeros: ?TensorSliceRef = null,
    aux: [2]?TensorSliceRef = .{ null, null },
    aux_roles: [2]AuxRole = .{ .none, .none },

    pub fn totalBytes(self: StorageRefs) u64 {
        var total = self.data.byte_len;
        if (self.scales) |s| total +|= s.byte_len;
        if (self.biases_or_zeros) |b| total +|= b.byte_len;
        for (self.aux) |maybe_a| {
            if (maybe_a) |a| total +|= a.byte_len;
        }
        return total;
    }

    pub fn hasAuxRole(self: StorageRefs, role: AuxRole) bool {
        for (self.aux, self.aux_roles) |slot, r| {
            if (slot != null and r == role) return true;
        }
        return false;
    }
};

/// Symmetric INT8 policy parameters (`group_size == 0` means per-row `[N]`; `G > 0` means per-group `[N, ceil(K/G)]`).
pub const Int8Policy = struct {
    group_size: u32 = 0,
    allow_precision_sensitive: bool = false,
};

/// Validated metadata descriptor for one logical weight tensor.
/// For 2D matrices, `logical_shape[0] = out_features (N)` and `logical_shape[1] = in_features (K)`
/// regardless of physical `encoding.orientation`.
pub const WeightDescriptor = struct {
    name: []const u8,
    encoding: Encoding,
    logical_shape: [MAX_DIMS]u64 = @splat(0),
    logical_ndim: u8 = 0,
    storage_refs: StorageRefs,
    total_bytes: u64,

    pub fn shapeSlice(self: *const WeightDescriptor) []const u64 {
        return self.logical_shape[0..self.logical_ndim];
    }

    pub fn logicalShape2D(self: WeightDescriptor) ?[2]u64 {
        if (self.logical_ndim != 2) return null;
        return .{ self.logical_shape[0], self.logical_shape[1] };
    }

    pub fn logicalShape2DI32(self: WeightDescriptor) ![2]i32 {
        const s = self.logicalShape2D() orelse return error.InvalidShape;
        const n = std.math.cast(i32, s[0]) orelse return error.InvalidShape;
        const k = std.math.cast(i32, s[1]) orelse return error.InvalidShape;
        return .{ n, k };
    }

    /// Logical output width `N` (`out_features`) for 2D matrices or 3D stacked experts `[E, N, K]`.
    pub fn outputWidth(self: WeightDescriptor) ?u64 {
        return switch (self.logical_ndim) {
            2 => self.logical_shape[0],
            3 => self.logical_shape[1],
            else => null,
        };
    }

    /// Logical input width `K` (`in_features`) for 2D matrices or 3D stacked experts `[E, N, K]`.
    pub fn inFeatures(self: WeightDescriptor) ?u64 {
        return switch (self.logical_ndim) {
            2 => self.logical_shape[1],
            3 => self.logical_shape[2],
            else => null,
        };
    }

    /// True iff this weight already matches the exact unrotated symmetric scaled INT8 contract
    /// (zero-copy passthrough eligible: no requantization needed).
    pub fn isExactInt8Match(self: WeightDescriptor, policy: Int8Policy) bool {
        if (self.encoding.format != .int8_sym) return false;
        if (self.encoding.transform != .none) return false;
        if (self.encoding.orientation != .row_major_nk) return false;
        if (self.storage_refs.data.storage_dtype != .int8) return false;
        const sc = self.encoding.scale_contract;
        if (!sc.symmetric or sc.dtype != .f32 or sc.zero_point_kind != .none or sc.zero_point_offset != 0) return false;
        if (self.storage_refs.scales == null) return false;
        if (self.storage_refs.scales.?.storage_dtype != .float32) return false;
        if (policy.group_size == 0) {
            return sc.layout == .per_row and sc.group_size == 0;
        }
        return sc.layout == .per_group and sc.group_size == policy.group_size;
    }

    /// Structural self-consistency validation. Returns `null` when valid, or a `Diagnostic` on error.
    pub fn validate(self: WeightDescriptor) ?Diagnostic {
        if (self.name.len == 0) {
            return .{ .tensor_name = "<unnamed>", .field = "name", .reason = "tensor name must not be empty" };
        }
        if (self.logical_ndim == 0 or self.logical_ndim > MAX_DIMS) {
            return .{ .tensor_name = self.name, .field = "logical_ndim", .reason = "logical rank must be in 1..MAX_DIMS" };
        }
        for (self.logical_shape[0..self.logical_ndim]) |dim| {
            if (dim == 0) {
                return .{ .tensor_name = self.name, .field = "logical_shape", .reason = "logical dimensions must be > 0" };
            }
        }
        if (self.storage_refs.data.byte_len == 0) {
            return .{ .tensor_name = self.name, .field = "storage_refs.data", .reason = "primary tensor byte_len must be > 0" };
        }
        if (self.total_bytes != self.storage_refs.totalBytes()) {
            return .{ .tensor_name = self.name, .field = "total_bytes", .reason = "total_bytes does not match sum of storage_refs byte lengths" };
        }
        for (self.storage_refs.aux, self.storage_refs.aux_roles) |slot, role| {
            if (slot != null and role == .none) {
                return .{ .tensor_name = self.name, .field = "storage_refs.aux_roles", .reason = "populated aux slot must declare a non-none AuxRole" };
            }
            if (slot == null and role != .none) {
                return .{ .tensor_name = self.name, .field = "storage_refs.aux", .reason = "declared AuxRole has no bound TensorSliceRef" };
            }
        }
        if (self.encoding.format == .int8_sym and self.encoding.transform != .none) {
            return .{ .tensor_name = self.name, .field = "encoding.transform", .reason = "int8_sym must be unrotated (transform == .none)" };
        }
        return null;
    }
};

pub const ExpertCollectionStorage = union(enum) {
    stacked: StorageRefs,
    per_expert: []const StorageRefs,
};

/// Routed experts of one projection in one MoE layer (shared experts are separate `WeightDescriptor`s).
pub const ExpertCollectionDescriptor = struct {
    collection_name: []const u8,
    num_experts: u32,
    encoding: Encoding,
    /// Logical `[out_features, in_features]` (`[N, K]`) of each individual expert.
    expert_logical_shape: [2]u64,
    storage: ExpertCollectionStorage,
    total_bytes: u64,

    pub fn validate(self: ExpertCollectionDescriptor) ?Diagnostic {
        if (self.collection_name.len == 0) {
            return .{ .tensor_name = "<unnamed>", .field = "collection_name", .reason = "collection name must not be empty" };
        }
        if (self.num_experts == 0) {
            return .{ .tensor_name = self.collection_name, .field = "num_experts", .reason = "expert collection must have at least one expert" };
        }
        if (self.expert_logical_shape[0] == 0 or self.expert_logical_shape[1] == 0) {
            return .{ .tensor_name = self.collection_name, .field = "expert_logical_shape", .reason = "expert logical dimensions must be > 0" };
        }
        switch (self.storage) {
            .stacked => |s| {
                if (self.total_bytes != s.totalBytes()) {
                    return .{ .tensor_name = self.collection_name, .field = "total_bytes", .reason = "stacked total_bytes does not match storage bytes" };
                }
            },
            .per_expert => |list| {
                if (list.len != self.num_experts) {
                    return .{ .tensor_name = self.collection_name, .field = "storage.per_expert", .reason = "per_expert count does not match num_experts" };
                }
                var sum: u64 = 0;
                for (list) |s| sum +|= s.totalBytes();
                if (self.total_bytes != sum) {
                    return .{ .tensor_name = self.collection_name, .field = "total_bytes", .reason = "per_expert total_bytes does not match sum of expert bytes" };
                }
            },
        }
        return null;
    }
};
