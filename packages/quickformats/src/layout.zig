// SPDX-License-Identifier: Apache-2.0
//! Single-owner layout rules and reflective admission for `quickformats` (`#710`).
//!
//! Every `Encoding` emitted by `detect` is constructed by `admit()` from the rule returned
//! by `rule(format, storage)`, the source's `Declared` fields, and `ArtifactFacts`.
//! `Rule` and `Declared` are synthesized at comptime directly from `Encoding`, so adding a
//! new `Encoding` field is a compile error until every rule classifies it.

const std = @import("std");
const registry = @import("registry.zig");
const desc = @import("descriptor.zig");
const common = @import("codecs/common.zig");
const row_codec = @import("codecs/row_codec.zig");
const ocp_mx = @import("codecs/ocp_mx.zig");
const float_fp8 = @import("codecs/float_fp8.zig");
const mlx_affine = @import("codecs/mlx_affine.zig");
const decode_cpu = @import("decode_cpu.zig");

pub const Encoding = desc.Encoding;
pub const FormatSpec = desc.FormatSpec;
pub const StorageLayout = desc.StorageLayout;
pub const ScaleLayout = desc.ScaleLayout;
pub const ScaleDType = desc.ScaleDType;
pub const Orientation = desc.Orientation;
pub const ZeroPointKind = desc.ZeroPointKind;
pub const TransformKind = desc.TransformKind;
pub const PackOrder = desc.PackOrder;

pub fn DeclaredConfirmed(comptime T: type) type {
    return struct {
        min: ?T = null,
        default: ?T = null,
    };
}

/// Classification of one `Encoding` field within a `Rule`.
pub fn FieldRule(comptime T: type) type {
    return union(enum) {
        /// Input to `rule()` (`format`, `storage`). Equal by construction.
        key: T,
        /// Owner-fixed value. A declared value must equal it; absent is allowed.
        fixed: T,
        /// Artifact-observed value constrained to an allowed slice.
        /// Observed value must be in the slice; declared value (if present) must equal observed.
        observed: []const T,
        /// Source-declared value confirmed by the arm's artifact check.
        /// Absent takes `default` (or refuses if `default == null`).
        declared_confirmed: DeclaredConfirmed(T),
        /// Derived from admitted fields and artifact scale-shape class. Not declarable.
        derived: void,
        /// Source policy field (not a layout constraint). Emits declared value or default.
        policy: T,
    };
}

/// Comptime-generated rule type containing one `FieldRule(T)` entry per `Encoding` field,
/// with no default values so adding any `Encoding` field forces every rule to classify it.
pub const Rule = blk: {
    const info = @typeInfo(Encoding).@"struct";
    var types: [info.field_names.len]type = undefined;
    var attrs: [info.field_names.len]std.builtin.Type.Struct.FieldAttributes = undefined;
    for (info.field_types, 0..) |T, i| {
        types[i] = FieldRule(T);
        attrs[i] = .{};
    }
    break :blk @Struct(.auto, null, info.field_names, &types, &attrs);
};

/// Comptime-generated declaration struct containing one optional `?T` field (default `null`)
/// per `Encoding` field.
pub const Declared = blk: {
    const info = @typeInfo(Encoding).@"struct";
    var types: [info.field_names.len]type = undefined;
    var attrs: [info.field_names.len]std.builtin.Type.Struct.FieldAttributes = undefined;
    for (info.field_types, 0..) |T, i| {
        const OptT = ?T;
        const default_null: OptT = null;
        types[i] = OptT;
        attrs[i] = .{ .default_value_ptr = @ptrCast(&default_null) };
    }
    break :blk @Struct(.auto, null, info.field_names, &types, &attrs);
};

/// Artifact-confirmed scale shape class fed to `derived` `scale_layout` rules.
pub const ScaleShapeClass = enum {
    none,
    per_tensor,
    per_row_or_group,
    block_2d,
};

/// Artifact facts observed from container/companion headers and passed into `admit()`.
pub const ArtifactFacts = struct {
    scale_dtype: ?ScaleDType = null,
    scale_shape_class: ScaleShapeClass = .none,
};

pub const AdmitResult = union(enum) {
    ok: Encoding,
    mismatch: []const u8,
};

const INT8_SYM_SCALE_DTYPES = [_]ScaleDType{ .f32, .bf16, .f16 };

fn u32FieldRule(spec: common.SplitU32Rule, format_group_size: u32) FieldRule(u32) {
    return switch (spec) {
        .fixed => |v| .{ .fixed = v },
        .format_block_size => .{ .fixed = format_group_size },
        .declared_confirmed => |dc| .{ .declared_confirmed = .{ .min = dc.min, .default = dc.default } },
    };
}

fn scaleDTypeFieldRule(spec: common.SplitScaleDTypeRule) FieldRule(ScaleDType) {
    return switch (spec) {
        .fixed => |v| .{ .fixed = v },
        .observed => |allowed| .{ .observed = allowed },
    };
}

fn ruleFromSplitSpec(qf: registry.QuantFormat, spec: common.SplitLayoutSpec, format_group_size: u32) Rule {
    return .{
        .format = .{ .key = .{ .quant = qf } },
        .storage = .{ .key = .split_tensors },
        .orientation = .{ .fixed = spec.orientation },
        .group_size = u32FieldRule(spec.group_size, format_group_size),
        .block_m = u32FieldRule(spec.block_m, format_group_size),
        .scale_layout = switch (spec.scale_layout) {
            .per_group => .{ .fixed = .per_group },
            .derived => .derived,
        },
        .scale_dtype = scaleDTypeFieldRule(spec.scale_dtype),
        .zero_point = .{ .fixed = spec.zero_point },
        .transform = .{ .fixed = spec.transform },
        .pack_order = .{ .fixed = spec.pack_order },
        .precision_sensitive = .{ .policy = true },
    };
}

/// Single-owner split-tensor family classification shared by `rule()` and `detect`.
pub const SplitFamily = enum {
    mxfp,
    fp8,
    mlx,
};

pub fn splitFamily(qf: registry.QuantFormat) ?SplitFamily {
    if (ocp_mx.mxfpDataBytesPerBlock(qf) != null) return .mxfp;
    if (float_fp8.fp8DTypeForQuantFormat(qf) != null) return .fp8;
    if (mlx_affine.affineSpec(qf) != null) return .mlx;
    return null;
}

/// Single-owner layout rule lookup for a `(format, storage)` pair.
/// Returns `null` when the owner defines no layout for this pair.
pub fn rule(format: FormatSpec, storage: StorageLayout) ?Rule {
    return switch (format) {
        .dense => |tag| blk: {
            if (storage != .raw_dense) break :blk null;
            if (!decode_cpu.WeightPlan.isSupportedDenseTag(tag)) break :blk null;
            break :blk .{
                .format = .{ .key = format },
                .storage = .{ .key = .raw_dense },
                .orientation = .{ .fixed = .row_major_nt },
                .group_size = .{ .fixed = 0 },
                .block_m = .{ .fixed = 1 },
                .scale_layout = .{ .fixed = .none },
                .scale_dtype = .{ .fixed = .none },
                .zero_point = .{ .fixed = .none },
                .transform = .{ .fixed = .none },
                .pack_order = .{ .fixed = .default },
                .precision_sensitive = .{ .policy = true },
            };
        },
        .int8_sym => blk: {
            if (storage != .split_tensors) break :blk null;
            break :blk .{
                .format = .{ .key = .int8_sym },
                .storage = .{ .key = .split_tensors },
                .orientation = .{ .fixed = .row_major_nt },
                .group_size = .{ .declared_confirmed = .{ .min = 0, .default = 0 } },
                .block_m = .{ .fixed = 1 },
                .scale_layout = .derived,
                .scale_dtype = .{ .observed = &INT8_SYM_SCALE_DTYPES },
                .zero_point = .{ .fixed = .symmetric },
                .transform = .{ .fixed = .none },
                .pack_order = .{ .fixed = .default },
                .precision_sensitive = .{ .policy = true },
            };
        },
        .quant => |qf| switch (storage) {
            .interleaved_blocks => blk: {
                const spec = row_codec.interleavedSpec(qf);
                break :blk .{
                    .format = .{ .key = format },
                    .storage = .{ .key = .interleaved_blocks },
                    .orientation = .{ .fixed = .row_major_nt },
                    .group_size = .{ .fixed = spec.group_size },
                    .block_m = .{ .fixed = 1 },
                    .scale_layout = .{ .fixed = if (spec.is_dense_float) .none else .inline_block },
                    .scale_dtype = .{ .fixed = spec.scale_dtype },
                    .zero_point = .{ .fixed = spec.zero_point },
                    .transform = .{ .fixed = spec.transform },
                    .pack_order = .{ .fixed = .default },
                    .precision_sensitive = .{ .policy = true },
                };
            },
            .split_tensors => switch (splitFamily(qf) orelse return null) {
                .mxfp => ruleFromSplitSpec(qf, ocp_mx.SPLIT_RULE, @intCast(qf.blockSize())),
                .fp8 => ruleFromSplitSpec(qf, float_fp8.SPLIT_RULE, @intCast(qf.blockSize())),
                .mlx => ruleFromSplitSpec(qf, mlx_affine.SPLIT_RULE, mlx_affine.affineSpec(qf).?.group_size),
            },
            .raw_dense, .sidecar_container => null,
        },
    };
}

fn observedFieldValue(comptime field_name: []const u8, comptime FType: type, artifact: ArtifactFacts) ?FType {
    if (comptime std.mem.eql(u8, field_name, "scale_dtype")) {
        return artifact.scale_dtype;
    }
    return null;
}

fn deriveScaleLayout(block_m: u32, group_size: u32, shape_class: ScaleShapeClass) ?ScaleLayout {
    if (block_m > 1) {
        return if (shape_class == .block_2d) .block_2d else null;
    }
    return switch (shape_class) {
        .block_2d => .block_2d,
        .per_tensor => if (group_size == 0) .per_tensor else null,
        .per_row_or_group => if (group_size > 0) .per_group else .per_row,
        .none => null,
    };
}

fn derivedFieldValue(
    comptime field_name: []const u8,
    comptime FType: type,
    partial: *const Encoding,
    artifact: ArtifactFacts,
) ?FType {
    if (comptime std.mem.eql(u8, field_name, "scale_layout")) {
        return deriveScaleLayout(partial.block_m, partial.group_size, artifact.scale_shape_class);
    }
    return null;
}

fn sliceContains(comptime T: type, slice: []const T, needle: T) bool {
    for (slice) |item| {
        if (std.meta.eql(item, needle)) return true;
    }
    return false;
}

/// Reflectively validate every `Encoding` field against `r`, combining `declared` values
/// and `artifact` facts. Returns `.{ .mismatch = "<field_name>" }` on the first violation.
pub fn admit(r: Rule, declared: Declared, artifact: ArtifactFacts) AdmitResult {
    var out: Encoding = undefined;
    const enc_info = @typeInfo(Encoding).@"struct";

    // Pass 1: all non-derived fields.
    inline for (enc_info.field_names, enc_info.field_types) |fname, FType| {
        const field_rule = @field(r, fname);
        const decl_opt = @field(declared, fname);
        const maybe_val: ?FType = switch (field_rule) {
            .key => |v| blk: {
                if (decl_opt) |d| {
                    if (!std.meta.eql(d, v)) return .{ .mismatch = fname };
                }
                break :blk v;
            },
            .fixed => |v| blk: {
                if (decl_opt) |d| {
                    if (!std.meta.eql(d, v)) return .{ .mismatch = fname };
                }
                break :blk v;
            },
            .observed => |allowed| blk: {
                const obs = observedFieldValue(fname, FType, artifact) orelse return .{ .mismatch = fname };
                if (!sliceContains(FType, allowed, obs)) return .{ .mismatch = fname };
                if (decl_opt) |d| {
                    if (!std.meta.eql(d, obs)) return .{ .mismatch = fname };
                }
                break :blk obs;
            },
            .declared_confirmed => |dc| blk: {
                const val = decl_opt orelse (dc.default orelse return .{ .mismatch = fname });
                if (comptime @typeInfo(FType) == .int) {
                    if (dc.min) |lo| {
                        if (val < lo) return .{ .mismatch = fname };
                    }
                }
                break :blk val;
            },
            .policy => |default_val| decl_opt orelse default_val,
            .derived => blk: {
                if (decl_opt != null) return .{ .mismatch = fname };
                break :blk null;
            },
        };
        if (maybe_val) |val| {
            @field(out, fname) = val;
        }
    }

    // Pass 2: derived fields (may read admitted non-derived fields from `out`).
    inline for (enc_info.field_names, enc_info.field_types) |fname, FType| {
        switch (@field(r, fname)) {
            .derived => {
                const val = derivedFieldValue(fname, FType, &out, artifact) orelse return .{ .mismatch = fname };
                @field(out, fname) = val;
            },
            else => {},
        }
    }

    return .{ .ok = out };
}

/// True iff `dt` is allowed by `r.scale_dtype` (fixed equality or membership in the observed set).
pub fn scaleDTypeAllowed(r: Rule, dt: ScaleDType) bool {
    return switch (r.scale_dtype) {
        .fixed => |v| v == dt,
        .observed => |allowed| sliceContains(ScaleDType, allowed, dt),
        else => false,
    };
}

/// True iff `decode_cpu.WeightPlan` implements CPU decoding for `(format, storage)`.
pub fn cpuSupportsPair(format: FormatSpec, storage: StorageLayout) bool {
    return switch (format) {
        .dense => |tag| storage == .raw_dense and decode_cpu.WeightPlan.isSupportedDenseTag(tag),
        .quant => storage == .interleaved_blocks,
        .int8_sym => false,
    };
}

/// True iff every `key` and `fixed` field in `r` matches the corresponding field in `enc`.
pub fn matchesRuleFixed(enc: Encoding, r: Rule) bool {
    inline for (@typeInfo(Encoding).@"struct".field_names) |fname| {
        const actual = @field(enc, fname);
        switch (@field(r, fname)) {
            .key => |v| if (!std.meta.eql(actual, v)) return false,
            .fixed => |v| if (!std.meta.eql(actual, v)) return false,
            .policy => {},
            .observed, .declared_confirmed, .derived => return false,
        }
    }
    return true;
}

comptime {
    @setEvalBranchQuota(20_000);
    // Prove every CPU-decodable `(format, storage)` pair has a non-null owner rule whose
    // non-policy fields are all `key` or `fixed`, and whose admitted encoding satisfies
    // `matchesRuleFixed` (and therefore `Encoding.canDecodeCpu`).
    const dense_tags = [_]desc.DTypeTag{ .float32, .float16, .bfloat16 };
    for (dense_tags) |tag| {
        const fmt: FormatSpec = .{ .dense = tag };
        if (!cpuSupportsPair(fmt, .raw_dense)) @compileError("dense CPU pair missing");
        const r = rule(fmt, .raw_dense) orelse @compileError("missing rule for dense CPU pair");
        const res = admit(r, .{}, .{});
        switch (res) {
            .ok => |enc| if (!matchesRuleFixed(enc, r)) @compileError("dense encoding fails matchesRuleFixed"),
            .mismatch => @compileError("dense owner rule rejected empty declaration"),
        }
    }
    for (registry.QuantFormat.ALL) |qf| {
        const fmt: FormatSpec = .{ .quant = qf };
        if (!cpuSupportsPair(fmt, .interleaved_blocks)) @compileError("interleaved CPU pair missing");
        const r = rule(fmt, .interleaved_blocks) orelse @compileError("missing rule for interleaved CPU pair");
        const res = admit(r, .{}, .{});
        switch (res) {
            .ok => |enc| if (!matchesRuleFixed(enc, r)) @compileError("interleaved encoding fails matchesRuleFixed"),
            .mismatch => @compileError("interleaved owner rule rejected empty declaration"),
        }
    }
}
