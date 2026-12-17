//! Mixed-format per-tensor encoding detection across GGUF and single/sharded Safetensors (`#181`).
//!
//! Enforces the `#177` detection invariants:
//! - Inspects every tensor independently (one checkpoint may mix formats freely).
//! - Never infers an encoding from file names, tensor names, bit widths, or raw `U8`/`I8`/`U32` storage alone.
//! - A per-tensor override manifest can fill missing metadata but can NEVER contradict the tensor bytes,
//!   storage dtype, or companion shapes.
//! - Every ambiguous, conflicting, missing-companion, or unsupported tensor returns a structured
//!   `Diagnostic { tensor_name, field, reason }`.

const std = @import("std");
const Allocator = std.mem.Allocator;

const desc = @import("descriptor.zig");
const gguf = @import("containers/gguf.zig");
const safetensors_meta = @import("containers/safetensors_meta.zig");
const config_json = @import("containers/config_json.zig");
const manifest = @import("containers/manifest.zig");
const row_codec = @import("codecs/row_codec.zig");

pub const WeightDescriptor = desc.WeightDescriptor;
pub const Diagnostic = desc.Diagnostic;
pub const FormatId = desc.FormatId;
pub const Encoding = desc.Encoding;
pub const ScaleContract = desc.ScaleContract;
pub const TensorSliceRef = desc.TensorSliceRef;
pub const StorageRefs = desc.StorageRefs;
pub const DTypeTag = safetensors_meta.DTypeTag;

pub const DetectTensorResult = union(enum) {
    ok: WeightDescriptor,
    err: Diagnostic,
};

pub const DetectCheckpointResult = struct {
    arena: std.heap.ArenaAllocator,
    weights: []const WeightDescriptor = &.{},
    diagnostics: []const Diagnostic = &.{},

    pub fn deinit(self: *DetectCheckpointResult) void {
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn isOk(self: *const DetectCheckpointResult) bool {
        return self.diagnostics.len == 0;
    }
};

pub const ShardView = struct {
    shard_idx: u32 = 0,
    header: *const safetensors_meta.Header,
};

const ShardTensor = struct {
    shard_idx: u32,
    header: *const safetensors_meta.Header,
    tensor: safetensors_meta.TensorHeader,

    fn toSliceRef(self: ShardTensor) TensorSliceRef {
        var shape: [desc.MAX_DIMS]u64 = @splat(0);
        const ndim: u8 = @intCast(@min(self.tensor.shape.len, desc.MAX_DIMS));
        for (0..ndim) |i| shape[i] = self.tensor.shape[i];
        return .{
            .name = self.tensor.name,
            .shard_idx = self.shard_idx,
            .byte_offset = self.header.data_base_offset + self.tensor.data_start,
            .byte_len = self.tensor.byteLen(),
            .storage_dtype = self.tensor.dtype,
            .storage_shape = shape,
            .storage_ndim = ndim,
        };
    }
};

/// Conservative safety heuristic for marking precision-sensitive tensors so INT8 fallback
/// never silently requantizes norms, routers, sinks, or token embeddings/heads.
/// Note: NEVER used to guess an encoding — only sets the safety guard flag.
pub fn isPrecisionSensitiveName(name: []const u8, ndim: u8) bool {
    if (ndim <= 1) return true;
    const markers = [_][]const u8{
        "layernorm",
        "rmsnorm",
        ".norm.",
        "_norm.",
        "norm.weight",
        "embed_tokens",
        "token_embd",
        "lm_head",
        "output.weight",
        "mlp.gate.weight",
        "router",
        "attn_sink",
        "e_score_correction_bias",
    };
    for (markers) |m| {
        if (std.mem.indexOf(u8, name, m) != null) return true;
    }
    return false;
}

fn ggmlTypeToDTypeTag(t: gguf.GgmlType) DTypeTag {
    return switch (t) {
        .f32 => .float32,
        .f16 => .float16,
        .bf16 => .bfloat16,
        else => .uint8,
    };
}

fn ggufEncodingForType(t: gguf.GgmlType, precision_sensitive: bool) ?Encoding {
    if (t == .f32) {
        return .{
            .format = .f32,
            .storage_layout = .dense,
            .orientation = .row_major_nk,
            .precision_sensitive = precision_sensitive,
        };
    }
    const qf = t.toQuantFormat() orelse return null;
    const fid = FormatId.fromQuantFormat(qf);
    return switch (qf) {
        .fp16, .bf16 => .{
            .format = fid,
            .storage_layout = .dense,
            .orientation = .row_major_nk,
            .precision_sensitive = precision_sensitive,
        },
        .gguf_q8_0, .gguf_q4_0 => .{
            .format = fid,
            .storage_layout = .block_interleaved,
            .orientation = .row_major_nk,
            .group_axis = 1,
            .group_size = 32,
            .scale_contract = .{
                .layout = .inline_block,
                .dtype = .f16,
                .symmetric = true,
                .zero_point_kind = if (qf == .gguf_q4_0) .symmetric_offset else .none,
                .zero_point_offset = if (qf == .gguf_q4_0) -8 else 0,
                .axis = 1,
                .group_size = 32,
            },
            .pack_order = if (qf == .gguf_q4_0) .lsb_first else .none,
            .precision_sensitive = precision_sensitive,
        },
        .gguf_q2_k, .gguf_q3_k, .gguf_q4_k, .gguf_q5_k, .gguf_q6_k => .{
            .format = fid,
            .storage_layout = .block_interleaved,
            .orientation = .row_major_nk,
            .group_axis = 1,
            .group_size = 256,
            .scale_contract = .{
                .layout = .two_level_superblock,
                .dtype = .u8,
                .super_scale_dtype = .f16,
                .symmetric = (qf == .gguf_q3_k or qf == .gguf_q6_k),
                .zero_point_kind = if (qf == .gguf_q2_k or qf == .gguf_q4_k or qf == .gguf_q5_k) .affine_bias else .none,
                .axis = 1,
                .group_size = 256,
            },
            .pack_order = .bitstream,
            .precision_sensitive = precision_sensitive,
        },
        else => null,
    };
}

/// Detect and validate one tensor from a parsed `GgufFile`.
pub fn detectGgufTensor(file: *const gguf.GgufFile, name: []const u8) DetectTensorResult {
    const info = file.getTensor(name) orelse return .{ .err = .{
        .tensor_name = name,
        .field = "name",
        .reason = "tensor not found in GGUF file",
    } };
    if (info.n_dims == 0 or info.n_dims > gguf.MAX_GGUF_DIMS) {
        return .{ .err = .{
            .tensor_name = name,
            .field = "dims",
            .reason = "invalid GGUF tensor rank",
        } };
    }
    const raw = file.tensorBytes(name) orelse return .{ .err = .{
        .tensor_name = name,
        .field = "byte_offset",
        .reason = "GGUF tensor byte range exceeds file payload",
    } };
    const expected_bytes = gguf.tensorByteLen(info.ggml_type, info.dims[0..info.n_dims]) catch return .{ .err = .{
        .tensor_name = name,
        .field = "shape",
        .reason = "GGUF tensor shape is not divisible by GGML block size or overflows",
    } };
    if (raw.len != expected_bytes) {
        return .{ .err = .{
            .tensor_name = name,
            .field = "byte_len",
            .reason = "GGUF tensor payload byte length does not match GGML type and shape",
        } };
    }

    const ndim: u8 = @intCast(info.n_dims);
    const enc = ggufEncodingForType(info.ggml_type, isPrecisionSensitiveName(name, ndim)) orelse return .{ .err = .{
        .tensor_name = name,
        .field = "ggml_type",
        .reason = "GGML tensor type is not yet supported in quickformats registry",
    } };

    // GGUF stores dims innermost-first (`dims[0] = K`, `dims[1] = N`, `dims[2] = E`).
    // Convert to logical row-major `[..., N, K]`.
    var logical: [desc.MAX_DIMS]u64 = @splat(0);
    for (0..ndim) |i| {
        logical[i] = info.dims[ndim - 1 - i];
    }

    var storage_shape: [desc.MAX_DIMS]u64 = @splat(0);
    for (0..ndim) |i| storage_shape[i] = info.dims[i];

    const slice_ref: TensorSliceRef = .{
        .name = info.name,
        .shard_idx = 0,
        .byte_offset = file.data_offset + info.offset,
        .byte_len = raw.len,
        .storage_dtype = ggmlTypeToDTypeTag(info.ggml_type),
        .storage_shape = storage_shape,
        .storage_ndim = ndim,
    };
    const refs: StorageRefs = .{ .data = slice_ref };
    const wd: WeightDescriptor = .{
        .name = info.name,
        .encoding = enc,
        .logical_shape = logical,
        .logical_ndim = ndim,
        .storage_refs = refs,
        .total_bytes = refs.totalBytes(),
    };
    if (wd.validate()) |diag| return .{ .err = diag };
    return .{ .ok = wd };
}

/// Detect all tensors in a parsed `GgufFile` in deterministic sorted order.
pub fn detectGguf(allocator: Allocator, file: *const gguf.GgufFile) !DetectCheckpointResult {
    var result: DetectCheckpointResult = .{ .arena = std.heap.ArenaAllocator.init(allocator) };
    errdefer result.deinit();
    const a = result.arena.allocator();

    var names: std.ArrayListUnmanaged([]const u8) = .empty;
    defer names.deinit(allocator);
    var it = file.tensors.keyIterator();
    while (it.next()) |kp| try names.append(allocator, kp.*);
    std.mem.sort([]const u8, names.items, {}, struct {
        fn cmp(_: void, lhs: []const u8, rhs: []const u8) bool {
            return std.mem.lessThan(u8, lhs, rhs);
        }
    }.cmp);

    var weights: std.ArrayListUnmanaged(WeightDescriptor) = .empty;
    var diags: std.ArrayListUnmanaged(Diagnostic) = .empty;
    for (names.items) |name| {
        switch (detectGgufTensor(file, name)) {
            .ok => |wd| try weights.append(a, wd),
            .err => |d| try diags.append(a, d),
        }
    }
    result.weights = weights.items;
    result.diagnostics = diags.items;
    return result;
}

const companion_suffixes = [_][]const u8{
    ".scales",
    ".biases",
    ".qzeros",
    ".g_idx",
    ".absmax",
    ".quant_map",
    ".mscales",
    ".weight_scale_inv",
    ".weight_scale",
    ".scale_inv",
    ".nested_absmax",
    ".nested_quant_map",
};

fn isCompanionSuffix(name: []const u8) ?struct { prefix: []const u8, suffix: []const u8 } {
    for (companion_suffixes) |suf| {
        if (std.mem.endsWith(u8, name, suf) and name.len > suf.len) {
            return .{ .prefix = name[0 .. name.len - suf.len], .suffix = suf };
        }
    }
    return null;
}

fn stripWeightSuffix(name: []const u8) []const u8 {
    if (std.mem.endsWith(u8, name, ".weight")) return name[0 .. name.len - ".weight".len];
    if (std.mem.endsWith(u8, name, ".qweight")) return name[0 .. name.len - ".qweight".len];
    return name;
}

fn findCompanion(
    a: Allocator,
    index: *const std.StringArrayHashMapUnmanaged(ShardTensor),
    base: []const u8,
    suffix: []const u8,
) !?ShardTensor {
    const candidate = try std.fmt.allocPrint(a, "{s}{s}", .{ base, suffix });
    return index.get(candidate);
}

fn denseFormatFromTag(tag: DTypeTag) ?FormatId {
    return switch (tag) {
        .float32 => .f32,
        .float16 => .fp16,
        .bfloat16 => .bf16,
        else => null,
    };
}

fn scalarDTypeFromTag(tag: DTypeTag) desc.ScalarDType {
    return switch (tag) {
        .float32 => .f32,
        .float16 => .f16,
        .bfloat16 => .bf16,
        .f8_e4m3 => .e4m3,
        .uint8 => .u8,
        .int8 => .i8,
        else => .none,
    };
}

fn scaleDTypeFromManifest(sd: manifest.ScaleDType) desc.ScalarDType {
    return switch (sd) {
        .none => .none,
        .f32 => .f32,
        .bf16 => .bf16,
        .f16 => .f16,
        .e8m0 => .e8m0,
        .fp8_e4m3 => .e4m3,
        .u8_lut_sel, .u4_lut_sel => .u8,
    };
}

fn transformFromManifest(t: ?manifest.TransformKind) desc.TransformKind {
    const tk = t orelse return .none;
    return switch (tk) {
        .none => .none,
        .fwht_256 => .wht256,
        .fwht_block => .wht128,
        .g_idx_perm => .g_idx_perm,
    };
}

fn storageFromManifest(s: ?manifest.StorageLayout, fmt: FormatId) desc.StorageLayout {
    if (s) |sl| {
        return switch (sl) {
            .raw_dense => .dense,
            .interleaved_blocks => .block_interleaved,
            .split_tensors => .split_companion,
            .sidecar_container => .trellis_packed,
        };
    }
    return if (fmt.isDenseFloat()) .dense else .split_companion;
}

fn orientationFromManifest(o: manifest.Orientation) desc.Orientation {
    return switch (o) {
        .row_major_nt => .row_major_nk,
        .col_major_nn => .col_major_kn,
    };
}

fn elemCount(shape: []const u64) ?u64 {
    if (shape.len == 0) return null;
    var n: u64 = 1;
    for (shape) |d| {
        if (d == 0) return null;
        n = std.math.mul(u64, n, d) catch return null;
    }
    return n;
}

fn ceilDivU64(num: u64, den: u64) u64 {
    return (num + den - 1) / den;
}

fn validateDenseDescriptor(st: ShardTensor, fmt: FormatId, precision_sensitive: bool) DetectTensorResult {
    const expected_tag: DTypeTag = switch (fmt) {
        .f32 => .float32,
        .fp16 => .float16,
        .bf16 => .bfloat16,
        else => unreachable,
    };
    if (st.tensor.dtype != expected_tag) {
        return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "dtype",
            .reason = "declared dense float format contradicts Safetensors storage dtype",
        } };
    }
    const elems = elemCount(st.tensor.shape) orelse return .{ .err = .{
        .tensor_name = st.tensor.name,
        .field = "shape",
        .reason = "invalid or empty tensor shape",
    } };
    const expected_bytes = std.math.mul(u64, elems, expected_tag.byteSize()) catch return .{ .err = .{
        .tensor_name = st.tensor.name,
        .field = "byte_len",
        .reason = "tensor byte length overflow",
    } };
    if (st.tensor.byteLen() != expected_bytes) {
        return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "byte_len",
            .reason = "tensor payload byte length contradicts dense shape and dtype",
        } };
    }
    const ref = st.toSliceRef();
    const refs: StorageRefs = .{ .data = ref };
    const wd: WeightDescriptor = .{
        .name = st.tensor.name,
        .encoding = .{
            .format = fmt,
            .storage_layout = .dense,
            .orientation = .row_major_nk,
            .precision_sensitive = precision_sensitive,
        },
        .logical_shape = ref.storage_shape,
        .logical_ndim = ref.storage_ndim,
        .storage_refs = refs,
        .total_bytes = refs.totalBytes(),
    };
    if (wd.validate()) |diag| return .{ .err = diag };
    return .{ .ok = wd };
}

fn resolveManifestEntry(
    st: ShardTensor,
    ov: manifest.TensorOverride,
    index: *const std.StringArrayHashMapUnmanaged(ShardTensor),
) DetectTensorResult {
    const fmt = FormatId.fromString(ov.format) orelse return .{ .err = .{
        .tensor_name = st.tensor.name,
        .field = "manifest.format",
        .reason = "unknown format in per-tensor override manifest",
    } };
    const storage_layout = storageFromManifest(ov.storage, fmt);
    const orientation = orientationFromManifest(ov.orientation);
    const transform = transformFromManifest(ov.transform);
    const ndim: u8 = @intCast(@min(st.tensor.shape.len, desc.MAX_DIMS));
    const precision_sensitive = ov.precision_sensitive or isPrecisionSensitiveName(st.tensor.name, ndim);

    if (fmt.isDenseFloat()) {
        if (storage_layout != .dense) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "manifest.storage",
                .reason = "dense float format cannot use packed/block storage layout",
            } };
        }
        return validateDenseDescriptor(st, fmt, precision_sensitive);
    }

    var refs: StorageRefs = .{ .data = st.toSliceRef() };
    if (ov.scales) |sname| {
        const sc = index.get(sname) orelse return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "manifest.scales",
            .reason = "declared scales companion tensor is missing",
        } };
        refs.scales = sc.toSliceRef();
    }
    if (ov.biases_or_zeros) |bname| {
        const bi = index.get(bname) orelse return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "manifest.biases_or_zeros",
            .reason = "declared biases_or_zeros companion tensor is missing",
        } };
        refs.biases_or_zeros = bi.toSliceRef();
    }
    var aux_i: usize = 0;
    if (ov.super_scales) |ss| {
        const s = index.get(ss) orelse return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "manifest.super_scales",
            .reason = "declared super_scales companion tensor is missing",
        } };
        refs.aux[aux_i] = s.toSliceRef();
        refs.aux_roles[aux_i] = .super_scales;
        aux_i += 1;
    }
    if (ov.g_idx) |gi| {
        if (aux_i >= 2) return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "manifest.g_idx",
            .reason = "more than two auxiliary companion tensors declared",
        } };
        const g = index.get(gi) orelse return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "manifest.g_idx",
            .reason = "declared g_idx companion tensor is missing",
        } };
        refs.aux[aux_i] = g.toSliceRef();
        refs.aux_roles[aux_i] = .g_idx;
        aux_i += 1;
    }
    if (ov.quant_map) |qm| {
        if (aux_i >= 2) return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "manifest.quant_map",
            .reason = "more than two auxiliary companion tensors declared",
        } };
        const q = index.get(qm) orelse return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "manifest.quant_map",
            .reason = "declared quant_map companion tensor is missing",
        } };
        refs.aux[aux_i] = q.toSliceRef();
        refs.aux_roles[aux_i] = .lut_or_codebook;
        aux_i += 1;
    }

    var logical = refs.data.storage_shape;
    const logical_ndim = refs.data.storage_ndim;

    if (fmt == .int8_sym) {
        if (st.tensor.dtype != .int8) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "dtype",
                .reason = "int8_sym manifest contradicts non-I8 storage dtype",
            } };
        }
        if (transform != .none) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "manifest.transform",
                .reason = "int8_sym must be unrotated (transform == .none)",
            } };
        }
        const sc_ref = refs.scales orelse return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "manifest.scales",
            .reason = "int8_sym requires an F32 scales companion tensor",
        } };
        if (sc_ref.storage_dtype != .float32) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "scales.dtype",
                .reason = "int8_sym scales must have F32 storage dtype",
            } };
        }
        if (logical_ndim < 2) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "shape",
                .reason = "int8_sym weight must have rank >= 2",
            } };
        }
        const k_dim = logical[logical_ndim - 1];
        const leading_rows: u64 = blk: {
            var prod: u64 = 1;
            for (0..logical_ndim - 1) |d| prod = std.math.mul(u64, prod, logical[d]) catch return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "shape",
                .reason = "row product overflow",
            } };
            break :blk prod;
        };
        const groups_per_row: u64 = if (ov.group_size == 0) 1 else ceilDivU64(k_dim, ov.group_size);
        const need_scales = std.math.mul(u64, leading_rows, groups_per_row) catch return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "scales.shape",
            .reason = "scale count overflow",
        } };
        const actual_scales = elemCount(sc_ref.shapeSlice()) orelse 0;
        if (actual_scales != need_scales) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "scales.shape",
                .reason = "int8_sym scales element count contradicts weight shape and group_size",
            } };
        }
        const wd: WeightDescriptor = .{
            .name = st.tensor.name,
            .encoding = .{
                .format = .int8_sym,
                .format_version = if (ov.version > 0) @intCast(@min(ov.version, std.math.maxInt(u16))) else 1,
                .storage_layout = .split_companion,
                .orientation = orientation,
                .group_axis = logical_ndim - 1,
                .group_size = ov.group_size,
                .scale_contract = .{
                    .layout = if (ov.group_size == 0) .per_row else .per_group,
                    .dtype = .f32,
                    .symmetric = true,
                    .zero_point_kind = .none,
                    .zero_point_offset = 0,
                    .axis = logical_ndim - 1,
                    .group_size = ov.group_size,
                },
                .transform = .none,
                .precision_sensitive = precision_sensitive,
            },
            .logical_shape = logical,
            .logical_ndim = logical_ndim,
            .storage_refs = refs,
            .total_bytes = refs.totalBytes(),
        };
        if (wd.validate()) |diag| return .{ .err = diag };
        return .{ .ok = wd };
    }

    if (storage_layout == .block_interleaved) {
        const qf = fmt.toQuantFormat() orelse return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "manifest.format",
            .reason = "format does not support block_interleaved layout",
        } };
        if (st.tensor.dtype != .uint8) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "dtype",
                .reason = "block_interleaved storage requires U8 tensor dtype",
            } };
        }
        if (logical_ndim < 2) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "shape",
                .reason = "block_interleaved tensor must have rank >= 2",
            } };
        }
        const row_bytes = logical[logical_ndim - 1];
        const bb: u64 = qf.blockBytes();
        const bs: u64 = qf.blockSize();
        if (row_bytes == 0 or (row_bytes % bb) != 0) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "byte_len",
                .reason = "block_interleaved row byte width is not a multiple of format blockBytes()",
            } };
        }
        logical[logical_ndim - 1] = std.math.mul(u64, row_bytes / bb, bs) catch return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "shape",
            .reason = "logical column count overflow",
        } };
    }

    const wd: WeightDescriptor = .{
        .name = st.tensor.name,
        .encoding = .{
            .format = fmt,
            .format_version = if (ov.version > 0) @intCast(@min(ov.version, std.math.maxInt(u16))) else 1,
            .storage_layout = storage_layout,
            .orientation = orientation,
            .group_axis = if (logical_ndim > 0) logical_ndim - 1 else 0,
            .group_size = if (ov.group_size > 0) ov.group_size else if (fmt.toQuantFormat()) |qf| @intCast(qf.blockSize()) else 0,
            .block_m = if (ov.block_size > 0) ov.block_size else 1,
            .scale_contract = .{
                .layout = if (storage_layout == .block_interleaved) .inline_block else if (ov.group_size == 0) .per_row else .per_group,
                .dtype = if (ov.scale_dtype != .none) scaleDTypeFromManifest(ov.scale_dtype) else if (refs.scales) |s| scalarDTypeFromTag(s.storage_dtype) else .none,
                .symmetric = (ov.zero_point == .symmetric),
                .zero_point_kind = if (ov.zero_point == .affine) .affine_bias else .none,
                .axis = if (logical_ndim > 0) logical_ndim - 1 else 0,
                .group_size = ov.group_size,
            },
            .transform = transform,
            .rate_x8 = ov.rate_x8,
            .precision_sensitive = precision_sensitive,
        },
        .logical_shape = logical,
        .logical_ndim = logical_ndim,
        .storage_refs = refs,
        .total_bytes = refs.totalBytes(),
    };
    if (wd.validate()) |diag| return .{ .err = diag };
    return .{ .ok = wd };
}

fn mlxFormatFromBitsGroup(bits: u32, group_size: u32, mode: ?[]const u8) ?FormatId {
    if (mode) |m| {
        if (std.mem.eql(u8, m, "mxfp4")) return if (bits == 4 and group_size == 32) .mxfp4 else null;
        if (std.mem.eql(u8, m, "mxfp8")) return if (bits == 8 and group_size == 32) .mxfp8_e4m3 else null;
        if (!std.mem.eql(u8, m, "affine")) return null;
    }
    return switch (bits) {
        8 => if (group_size == 64) .mlx_q8_g64 else null,
        6 => if (group_size == 64) .mlx_q6_g64 else null,
        4 => if (group_size == 64) .mlx_q4_g64 else if (group_size == 32) .mlx_q4_g32 else null,
        3 => if (group_size == 64) .mlx_q3_g64 else null,
        2 => if (group_size == 64) .mlx_q2_g64 else null,
        else => null,
    };
}

fn resolveMlxTensor(
    a: Allocator,
    st: ShardTensor,
    mlx: config_json.MlxQuant,
    index: *const std.StringArrayHashMapUnmanaged(ShardTensor),
) !DetectTensorResult {
    const base = stripWeightSuffix(st.tensor.name);
    const ndim: u8 = @intCast(@min(st.tensor.shape.len, desc.MAX_DIMS));
    const precision_sensitive = isPrecisionSensitiveName(st.tensor.name, ndim);

    var bits = mlx.bits;
    var group_size = mlx.group_size;
    var mode = mlx.mode;
    if (mlx.layerOverride(base)) |ov| {
        switch (ov.kind) {
            .unquantized => {
                const dense = denseFormatFromTag(st.tensor.dtype) orelse return .{ .err = .{
                    .tensor_name = st.tensor.name,
                    .field = "dtype",
                    .reason = "MLX layer override marks tensor unquantized, but storage dtype is not dense float",
                } };
                return validateDenseDescriptor(st, dense, precision_sensitive);
            },
            .quantized => {
                if (ov.bits) |b| bits = b;
                if (ov.group_size) |g| group_size = g;
                if (ov.mode) |m| mode = m;
            },
            .inherit => {},
        }
    }

    const maybe_scales = try findCompanion(a, index, base, ".scales");
    if (maybe_scales == null) {
        if (denseFormatFromTag(st.tensor.dtype)) |dense| {
            return validateDenseDescriptor(st, dense, precision_sensitive);
        }
        return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "scales",
            .reason = "non-float tensor in MLX checkpoint is missing required .scales companion",
        } };
    }

    const sc = maybe_scales.?;
    const b = bits orelse return .{ .err = .{
        .tensor_name = st.tensor.name,
        .field = "config.mlx.bits",
        .reason = "MLX config is missing bit-width for quantized tensor",
    } };
    const g = group_size orelse return .{ .err = .{
        .tensor_name = st.tensor.name,
        .field = "config.mlx.group_size",
        .reason = "MLX config is missing group_size for quantized tensor",
    } };
    const fid = mlxFormatFromBitsGroup(b, g, mode) orelse return .{ .err = .{
        .tensor_name = st.tensor.name,
        .field = "config.mlx",
        .reason = "unsupported MLX (mode, bits, group_size) combination",
    } };

    if (ndim < 2 or sc.tensor.shape.len != ndim) {
        return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "scales.shape",
            .reason = "MLX .scales rank must match quantized weight rank (>= 2)",
        } };
    }
    for (0..ndim - 1) |d| {
        if (st.tensor.shape[d] != sc.tensor.shape[d]) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "scales.shape",
                .reason = "MLX .scales leading dimensions contradict weight shape",
            } };
        }
    }

    const is_mx = (fid == .mxfp4 or fid == .mxfp8_e4m3);
    const groups_per_row = sc.tensor.shape[ndim - 1];
    const logical_k = std.math.mul(u64, groups_per_row, g) catch return .{ .err = .{
        .tensor_name = st.tensor.name,
        .field = "shape",
        .reason = "logical K overflow",
    } };

    var refs: StorageRefs = .{
        .data = st.toSliceRef(),
        .scales = sc.toSliceRef(),
    };
    if (is_mx) {
        if (sc.tensor.dtype != .uint8) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "scales.dtype",
                .reason = "MLX MXFP scales must be U8 (E8M0)",
            } };
        }
        const expected_row_bytes = (logical_k * b) / 8;
        const actual_row_bytes = st.tensor.shape[ndim - 1] * st.tensor.dtype.byteSize();
        if (actual_row_bytes != expected_row_bytes) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "byte_len",
                .reason = "packed weight row bytes contradict MLX MXFP bits and scales group count",
            } };
        }
    } else {
        if (st.tensor.dtype != .uint32) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "dtype",
                .reason = "MLX affine quantized weights must have U32 storage dtype",
            } };
        }
        const bi = (try findCompanion(a, index, base, ".biases")) orelse return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "biases",
            .reason = "MLX affine quantized weight is missing required .biases companion",
        } };
        if (!std.mem.eql(u64, bi.tensor.shape, sc.tensor.shape) or bi.tensor.dtype != sc.tensor.dtype) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "biases.shape",
                .reason = "MLX .biases shape or dtype contradicts .scales",
            } };
        }
        const expected_bits = logical_k * b;
        const actual_bits = st.tensor.shape[ndim - 1] * 32;
        if (actual_bits != expected_bits) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "shape",
                .reason = "MLX packed U32 width contradicts bits and .scales group count",
            } };
        }
        refs.biases_or_zeros = bi.toSliceRef();
    }

    var logical = refs.data.storage_shape;
    logical[ndim - 1] = logical_k;

    const wd: WeightDescriptor = .{
        .name = st.tensor.name,
        .encoding = .{
            .format = fid,
            .storage_layout = .split_companion,
            .orientation = .row_major_nk,
            .group_axis = ndim - 1,
            .group_size = g,
            .scale_contract = .{
                .layout = .per_group,
                .dtype = if (is_mx) .e8m0 else scalarDTypeFromTag(sc.tensor.dtype),
                .symmetric = is_mx,
                .zero_point_kind = if (is_mx) .none else .affine_bias,
                .axis = ndim - 1,
                .group_size = g,
            },
            .pack_order = .lsb_first,
            .precision_sensitive = precision_sensitive,
        },
        .logical_shape = logical,
        .logical_ndim = ndim,
        .storage_refs = refs,
        .total_bytes = refs.totalBytes(),
    };
    if (wd.validate()) |diag| return .{ .err = diag };
    return .{ .ok = wd };
}

fn resolveFp8Tensor(
    a: Allocator,
    st: ShardTensor,
    fp8: config_json.Fp8,
    index: *const std.StringArrayHashMapUnmanaged(ShardTensor),
) !DetectTensorResult {
    const ndim: u8 = @intCast(@min(st.tensor.shape.len, desc.MAX_DIMS));
    const precision_sensitive = isPrecisionSensitiveName(st.tensor.name, ndim);
    if (denseFormatFromTag(st.tensor.dtype)) |dense| {
        return validateDenseDescriptor(st, dense, precision_sensitive);
    }
    if (!st.tensor.dtype.isFp8()) {
        return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "dtype",
            .reason = "non-float tensor in FP8 checkpoint has neither dense float nor FP8 dtype",
        } };
    }
    const base = stripWeightSuffix(st.tensor.name);
    const sc = (try findCompanion(a, index, base, ".weight_scale_inv")) orelse
        (try findCompanion(a, index, base, ".weight_scale")) orelse
        (try findCompanion(a, index, base, ".scales")) orelse
        return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "scales",
            .reason = "FP8 weight tensor is missing scale companion (.weight_scale_inv/.weight_scale/.scales)",
        } };

    const expected_scale_dtype: DTypeTag = if (fp8.usesUe8m0Scales()) .uint8 else .float32;
    if (sc.tensor.dtype != expected_scale_dtype) {
        return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "scales.dtype",
            .reason = "FP8 scale companion dtype contradicts config.fp8.scale_fmt",
        } };
    }

    const block_m: u32 = if (fp8.weight_block_size) |bs| bs[0] else 1;
    const block_k: u32 = if (fp8.weight_block_size) |bs| bs[1] else 128;
    if (fp8.weight_block_size != null and ndim >= 2) {
        const n_dim = st.tensor.shape[ndim - 2];
        const k_dim = st.tensor.shape[ndim - 1];
        const exp_m = ceilDivU64(n_dim, block_m);
        const exp_k = ceilDivU64(k_dim, block_k);
        if (sc.tensor.shape.len < 2 or sc.tensor.shape[sc.tensor.shape.len - 2] != exp_m or sc.tensor.shape[sc.tensor.shape.len - 1] != exp_k) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "scales.shape",
                .reason = "FP8 2D scale grid shape contradicts weight_block_size",
            } };
        }
    }

    const refs: StorageRefs = .{
        .data = st.toSliceRef(),
        .scales = sc.toSliceRef(),
    };
    const wd: WeightDescriptor = .{
        .name = st.tensor.name,
        .encoding = .{
            .format = if (st.tensor.dtype == .f8_e4m3) .fp8_e4m3 else .fp8_e5m2,
            .storage_layout = .split_companion,
            .orientation = .row_major_nk,
            .group_axis = if (ndim > 0) ndim - 1 else 0,
            .group_size = block_k,
            .block_m = block_m,
            .scale_contract = .{
                .layout = if (fp8.weight_block_size != null) .block_2d else .per_row,
                .dtype = if (fp8.usesUe8m0Scales()) .e8m0 else .f32,
                .symmetric = true,
                .axis = if (ndim > 0) ndim - 1 else 0,
                .group_size = block_k,
            },
            .precision_sensitive = precision_sensitive,
        },
        .logical_shape = refs.data.storage_shape,
        .logical_ndim = ndim,
        .storage_refs = refs,
        .total_bytes = refs.totalBytes(),
    };
    if (wd.validate()) |diag| return .{ .err = diag };
    return .{ .ok = wd };
}

fn resolveCompressedTensors(
    a: Allocator,
    st: ShardTensor,
    ct: config_json.CompressedTensors,
    index: *const std.StringArrayHashMapUnmanaged(ShardTensor),
) !DetectTensorResult {
    const ndim: u8 = @intCast(@min(st.tensor.shape.len, desc.MAX_DIMS));
    const precision_sensitive = isPrecisionSensitiveName(st.tensor.name, ndim);
    if (denseFormatFromTag(st.tensor.dtype)) |dense| {
        return validateDenseDescriptor(st, dense, precision_sensitive);
    }

    // Find first matching weight group spec.
    var weight_spec: ?config_json.CompressedTensorsWeights = null;
    for (ct.groups) |grp| {
        if (grp.weights) |w| {
            weight_spec = w;
            break;
        }
    }
    const ws = weight_spec orelse return .{ .err = .{
        .tensor_name = st.tensor.name,
        .field = "config.compressed_tensors",
        .reason = "compressed-tensors config has no weight quantization group",
    } };
    const base = stripWeightSuffix(st.tensor.name);
    const sc = (try findCompanion(a, index, base, ".weight_scale")) orelse
        (try findCompanion(a, index, base, ".scales")) orelse
        return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "scales",
            .reason = "compressed-tensors quantized weight is missing .weight_scale/.scales companion",
        } };

    if (ws.type != null and std.mem.eql(u8, ws.type.?, "int") and (ws.num_bits orelse 0) == 8 and (ws.symmetric orelse false)) {
        if (st.tensor.dtype != .int8) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "dtype",
                .reason = "compressed-tensors INT8 config contradicts non-I8 storage dtype",
            } };
        }
        if (sc.tensor.dtype != .float32) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "scales.dtype",
                .reason = "compressed-tensors symmetric INT8 scales must be F32",
            } };
        }
        const g: u32 = ws.group_size orelse 0;
        const refs: StorageRefs = .{ .data = st.toSliceRef(), .scales = sc.toSliceRef() };
        const wd: WeightDescriptor = .{
            .name = st.tensor.name,
            .encoding = .{
                .format = .int8_sym,
                .storage_layout = .split_companion,
                .orientation = .row_major_nk,
                .group_axis = if (ndim > 0) ndim - 1 else 0,
                .group_size = g,
                .scale_contract = .{
                    .layout = if (g == 0) .per_row else .per_group,
                    .dtype = .f32,
                    .symmetric = true,
                    .zero_point_kind = .none,
                    .axis = if (ndim > 0) ndim - 1 else 0,
                    .group_size = g,
                },
                .transform = .none,
                .precision_sensitive = precision_sensitive,
            },
            .logical_shape = refs.data.storage_shape,
            .logical_ndim = ndim,
            .storage_refs = refs,
            .total_bytes = refs.totalBytes(),
        };
        if (wd.validate()) |diag| return .{ .err = diag };
        return .{ .ok = wd };
    }

    if (st.tensor.dtype.isFp8()) {
        return resolveFp8Tensor(a, st, .{}, index);
    }

    return .{ .err = .{
        .tensor_name = st.tensor.name,
        .field = "config.compressed_tensors",
        .reason = "unsupported compressed-tensors weight specification",
    } };
}

fn isRefusedLegacyHint(s: ?[]const u8) bool {
    const val = s orelse return false;
    return std.mem.eql(u8, val, "L4G8") or
        std.mem.eql(u8, val, "L4G16B") or
        std.mem.eql(u8, val, "hint4l-g16b") or
        std.mem.eql(u8, val, "hint4l-g16-m6");
}

fn resolveHintTensor(
    a: Allocator,
    st: ShardTensor,
    cfg: *const config_json.Config,
    index: *const std.StringArrayHashMapUnmanaged(ShardTensor),
) !DetectTensorResult {
    const ndim: u8 = @intCast(@min(st.tensor.shape.len, desc.MAX_DIMS));
    const precision_sensitive = isPrecisionSensitiveName(st.tensor.name, ndim);
    if (cfg.hint4l_quant) |h4| {
        if (isRefusedLegacyHint(h4.expert_format) or isRefusedLegacyHint(h4.expert_layout)) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "config.hint4l_quant.expert_format",
                .reason = "legacy HINT4 variant (L4G8/L4G16B/m6) is explicitly refused",
            } };
        }
    }
    if (denseFormatFromTag(st.tensor.dtype)) |dense| {
        return validateDenseDescriptor(st, dense, precision_sensitive);
    }
    const base = stripWeightSuffix(st.tensor.name);
    if (st.tensor.dtype == .int8) {
        const sc = (try findCompanion(a, index, base, ".scales")) orelse return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "scales",
            .reason = "HINT8 int8 weight tensor is missing required .scales companion",
        } };
        if (sc.tensor.dtype != .float32) {
            return .{ .err = .{
                .tensor_name = st.tensor.name,
                .field = "scales.dtype",
                .reason = "HINT8 scales must be F32",
            } };
        }
        const refs: StorageRefs = .{ .data = st.toSliceRef(), .scales = sc.toSliceRef() };
        const block_k: u32 = if (cfg.hint4l_quant) |h4| (h4.block_size orelse 256) else if (cfg.hint8_quant) |h8| (h8.block_size orelse 256) else 256;
        const wd: WeightDescriptor = .{
            .name = st.tensor.name,
            .encoding = .{
                .format = .hint8_h256,
                .storage_layout = .split_companion,
                .orientation = .row_major_nk,
                .group_axis = if (ndim > 0) ndim - 1 else 0,
                .group_size = block_k,
                .scale_contract = .{
                    .layout = .per_group,
                    .dtype = .f32,
                    .symmetric = true,
                    .axis = if (ndim > 0) ndim - 1 else 0,
                    .group_size = block_k,
                },
                .transform = .wht256,
                .precision_sensitive = precision_sensitive,
            },
            .logical_shape = refs.data.storage_shape,
            .logical_ndim = ndim,
            .storage_refs = refs,
            .total_bytes = refs.totalBytes(),
        };
        if (wd.validate()) |diag| return .{ .err = diag };
        return .{ .ok = wd };
    }
    return .{ .err = .{
        .tensor_name = st.tensor.name,
        .field = "encoding",
        .reason = "HINT tensor requires explicit per-tensor manifest or registered HINT4 codec (#184)",
    } };
}

fn resolveQuicksilverMetadataPacked(st: ShardTensor) ?DetectTensorResult {
    const fmt_marker = st.header.getMetadata("format") orelse return null;
    if (!std.mem.eql(u8, fmt_marker, "quicksilver")) return null;
    const fmt_override = st.header.getMetadata("format_override") orelse return null;
    if (st.tensor.dtype != .uint8) return null;

    const fid = FormatId.fromString(fmt_override) orelse return .{ .err = .{
        .tensor_name = st.tensor.name,
        .field = "__metadata__.format_override",
        .reason = "unknown format_override in Safetensors __metadata__",
    } };
    const qf = fid.toQuantFormat() orelse return .{ .err = .{
        .tensor_name = st.tensor.name,
        .field = "__metadata__.format_override",
        .reason = "format_override is not a block-serialized format",
    } };
    const ndim: u8 = @intCast(@min(st.tensor.shape.len, desc.MAX_DIMS));
    if (ndim < 2) {
        return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "shape",
            .reason = "block-packed tensor must have rank >= 2",
        } };
    }
    const row_bytes = st.tensor.shape[ndim - 1];
    const bb: u64 = qf.blockBytes();
    const bs: u64 = qf.blockSize();
    if (row_bytes == 0 or (row_bytes % bb) != 0) {
        return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "byte_len",
            .reason = "packed row bytes contradict __metadata__.format_override blockBytes()",
        } };
    }
    const ref = st.toSliceRef();
    var logical = ref.storage_shape;
    logical[ndim - 1] = (row_bytes / bb) * bs;
    const expected_bytes = row_codec.serializedBytes(qf, @intCast(logical[ndim - 1])) catch return .{ .err = .{
        .tensor_name = st.tensor.name,
        .field = "shape",
        .reason = "serialized row byte calculation overflow",
    } };
    if (expected_bytes != row_bytes) {
        return .{ .err = .{
            .tensor_name = st.tensor.name,
            .field = "byte_len",
            .reason = "serialized byte length mismatch",
        } };
    }
    const refs: StorageRefs = .{ .data = ref };
    const wd: WeightDescriptor = .{
        .name = st.tensor.name,
        .encoding = .{
            .format = fid,
            .storage_layout = .block_interleaved,
            .orientation = .row_major_nk,
            .group_axis = ndim - 1,
            .group_size = @intCast(bs),
            .scale_contract = .{
                .layout = .inline_block,
                .axis = ndim - 1,
                .group_size = @intCast(bs),
            },
            .transform = if (fid == .hint8_h256 or fid == .hint4l_g16_h256 or fid == .hint4m_g32_h256) .wht256 else .none,
            .precision_sensitive = isPrecisionSensitiveName(st.tensor.name, ndim),
        },
        .logical_shape = logical,
        .logical_ndim = ndim,
        .storage_refs = refs,
        .total_bytes = refs.totalBytes(),
    };
    if (wd.validate()) |diag| return .{ .err = diag };
    return .{ .ok = wd };
}

/// Detect and validate every tensor across one or more Safetensors shard headers.
/// Cross-shard companions (e.g. `.weight` in shard 0 and `.scales` in shard 1) are matched seamlessly.
pub fn detectSafetensors(
    allocator: Allocator,
    shards: []const ShardView,
    cfg: ?*const config_json.Config,
    override_manifest: ?*const manifest.OverrideManifest,
) !DetectCheckpointResult {
    var result: DetectCheckpointResult = .{ .arena = std.heap.ArenaAllocator.init(allocator) };
    errdefer result.deinit();
    const a = result.arena.allocator();

    var index: std.StringArrayHashMapUnmanaged(ShardTensor) = .empty;
    defer index.deinit(allocator);
    var diags: std.ArrayListUnmanaged(Diagnostic) = .empty;
    var weights: std.ArrayListUnmanaged(WeightDescriptor) = .empty;

    for (shards) |shard| {
        for (shard.header.tensors) |tensor| {
            if (index.contains(tensor.name)) {
                try diags.append(a, .{
                    .tensor_name = tensor.name,
                    .field = "shard",
                    .reason = "duplicate tensor name across shards",
                });
                continue;
            }
            try index.put(allocator, tensor.name, .{
                .shard_idx = shard.shard_idx,
                .header = shard.header,
                .tensor = tensor,
            });
        }
    }

    // Collect names explicitly claimed as companions by manifest entries so they are not emitted standalone.
    var claimed_companions: std.StringHashMapUnmanaged(void) = .empty;
    defer claimed_companions.deinit(allocator);
    if (override_manifest) |om| {
        for (om.tensors) |ov| {
            if (ov.scales) |s| try claimed_companions.put(allocator, s, {});
            if (ov.biases_or_zeros) |s| try claimed_companions.put(allocator, s, {});
            if (ov.super_scales) |s| try claimed_companions.put(allocator, s, {});
            if (ov.g_idx) |s| try claimed_companions.put(allocator, s, {});
            if (ov.quant_map) |s| try claimed_companions.put(allocator, s, {});
        }
    }

    // Sort tensor names for deterministic output.
    var names: std.ArrayListUnmanaged([]const u8) = .empty;
    defer names.deinit(allocator);
    for (index.keys()) |k| try names.append(allocator, k);
    std.mem.sort([]const u8, names.items, {}, struct {
        fn cmp(_: void, lhs: []const u8, rhs: []const u8) bool {
            return std.mem.lessThan(u8, lhs, rhs);
        }
    }.cmp);

    for (names.items) |name| {
        if (claimed_companions.contains(name)) continue;

        // Skip standard companion tensors when their parent primary tensor exists in the checkpoint.
        if (isCompanionSuffix(name)) |cs| {
            const parent_w = try std.fmt.allocPrint(a, "{s}.weight", .{cs.prefix});
            const parent_qw = try std.fmt.allocPrint(a, "{s}.qweight", .{cs.prefix});
            if (index.contains(parent_w) or index.contains(parent_qw) or index.contains(cs.prefix)) {
                continue;
            }
        }

        const st = index.get(name).?;
        const detected: DetectTensorResult = blk: {
            // 1. Explicit per-tensor override manifest takes precedence (with strict anti-contradiction checks).
            if (override_manifest) |om| {
                if (om.get(name)) |ov| {
                    break :blk resolveManifestEntry(st, ov, &index);
                }
            }
            // 2. Model config.json quantization block.
            if (cfg) |c| {
                switch (c.method()) {
                    .mlx => break :blk try resolveMlxTensor(a, st, c.mlx.?, &index),
                    .fp8 => break :blk try resolveFp8Tensor(a, st, c.fp8 orelse .{}, &index),
                    .compressed_tensors => break :blk try resolveCompressedTensors(a, st, c.compressed_tensors orelse .{}, &index),
                    .hint => break :blk try resolveHintTensor(a, st, c, &index),
                    .none => {},
                    .gptq, .awq, .bitsandbytes => {
                        if (denseFormatFromTag(st.tensor.dtype)) |dense| {
                            const ndim: u8 = @intCast(@min(st.tensor.shape.len, desc.MAX_DIMS));
                            break :blk validateDenseDescriptor(st, dense, isPrecisionSensitiveName(name, ndim));
                        }
                        break :blk .{ .err = .{
                            .tensor_name = name,
                            .field = "config.quant_method",
                            .reason = "quant_method requires per-tensor manifest until format codec lands in #183",
                        } };
                    },
                }
            }
            // 3. Quicksilver self-describing packed Safetensors metadata.
            if (resolveQuicksilverMetadataPacked(st)) |res| {
                break :blk res;
            }
            // 4. Unambiguous dense float tensors.
            if (denseFormatFromTag(st.tensor.dtype)) |dense| {
                const ndim: u8 = @intCast(@min(st.tensor.shape.len, desc.MAX_DIMS));
                break :blk validateDenseDescriptor(st, dense, isPrecisionSensitiveName(name, ndim));
            }
            // 5. Fail closed — never infer encoding from name, bit width, or U8/I8/U32 storage alone.
            break :blk .{ .err = .{
                .tensor_name = name,
                .field = "encoding",
                .reason = "ambiguous non-float tensor requires config.json quantization metadata or per-tensor manifest",
            } };
        };

        switch (detected) {
            .ok => |wd| try weights.append(a, wd),
            .err => |d| try diags.append(a, d),
        }
    }

    result.weights = weights.items;
    result.diagnostics = diags.items;
    return result;
}
