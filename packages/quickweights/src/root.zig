// SPDX-License-Identifier: Apache-2.0
//! `quickweights`: zero-overhead comptime-typed model tensor layouts, declarative
//! SafeTensors weight transforms, and single-owner `BufferPlan` for Quicksilver
//! model runners.
//!
//! Complementary to `op_contract`, closing three recurring bugs between on-disk
//! SafeTensors weights and runtime kernel dispatch:
//!   1. Silent axis-order / transpose mixups between tensors with identical rank
//!      and element count (e.g. `[B, HV, DK, DV]` vs `[B, HV, DV, DK]`, `[N, K]`
//!      vs `[K, N]`, `[E, N, nb]` vs `[E, nb, N]`) — caught at compile time via
//!      distinct `TypedTensor(comptime layout)` types (`@sizeOf == @sizeOf(qs.Tensor)`).
//!   2. Scattered load-time math conventions (`+1` delta norms vs plain norms,
//!      `1/HC` pre-scaling, `f16 -> bf16` / `f32 -> bf16` coercion, transposes) —
//!      declared once per weight via `WeightSpec` and materialized through
//!      `quickformats`'s single-owner float codecs.
//!   3. Duplicated GPU scratch sizing vs startup dry-run vs per-step allocation —
//!      derived from one single-owner `BufferPlan` table so sizing and allocation
//!      cannot drift.

const std = @import("std");
const qs = @import("quicksilver");
const qf = @import("quickformats");

/// Zero-copy Safetensors loader and the aligned weight arena.
pub const weights = @import("weights.zig");
pub const SafetensorsFile = weights.SafetensorsFile;
pub const ShardedSafetensors = weights.ShardedSafetensors;
pub const AlignedWeightArena = weights.AlignedWeightArena;

test {
    _ = weights;
}

pub const MAX_DIMS: usize = qs.types.MAX_DIMS;

comptime {
    if (MAX_DIMS != @typeInfo(@FieldType(qs.Tensor, "shape")).array.len) {
        @compileError("quickweights.MAX_DIMS diverged from qs.Tensor.shape length");
    }
    if (MAX_DIMS != qf.safetensors_meta.MAX_DIMS) {
        @compileError("quickweights.MAX_DIMS diverged from quickformats.safetensors_meta.MAX_DIMS");
    }
}

pub const Error = qs.Error || error{
    DTypeMismatch,
    RankMismatch,
    ShapeMismatch,
    InvalidAxisPermutation,
    InvalidAlignment,
    BufferPlanOverflow,
    SlotDisabled,
    UnsupportedWeightDType,
    ByteLengthMismatch,
};

/// Symbolic axis identifiers used to distinguish semantically different tensor layouts
/// even when their numeric shapes match (e.g. `[1, 32, 128, 128]` as `dv,dk` vs `dk,dv`).
pub const Axis = enum(u8) {
    b,
    m,
    seq,
    kv,
    nb,
    h,
    hc,
    kh,
    lr,
    hq,
    hkv,
    hd,
    hk,
    hv,
    dk,
    dv,
    e,
    topk,
    i_moe,
    i_sh,
    vocab,
    out,
    in,
    k_blocks,
    conv_k,
    conv_hist,
    chunks,
    chunk_bt,
    splits,
    two,
    one,
    raw,
};

pub const NormConvention = enum(u8) {
    none,
    plain,
    delta_plus_one,
};

/// Compile-time layout, dtype, and math-convention descriptor for a `TypedTensor`.
pub const TensorLayout = struct {
    axes: []const Axis,
    dtype: qs.DType,
    norm: NormConvention = .none,

    pub fn eql(comptime a: TensorLayout, comptime b: TensorLayout) bool {
        if (a.dtype != b.dtype or a.norm != b.norm or a.axes.len != b.axes.len) return false;
        for (a.axes, b.axes) |ax, bx| {
            if (ax != bx) return false;
        }
        return true;
    }
};

/// Zero-overhead comptime-typed view over `qs.Tensor`.
/// Distinct `TensorLayout`s produce distinct Zig types so passing a `[B, HV, DK, DV]` state
/// to a kernel expecting `[B, HV, DV, DK]`, or `[N, K]` where `[K, N]` is required, is a
/// compile-time type error with zero runtime penalty.
pub fn TypedTensor(comptime layout_val: TensorLayout) type {
    comptime {
        if (layout_val.axes.len == 0 or layout_val.axes.len > MAX_DIMS) {
            @compileError("TypedTensor requires 1..MAX_DIMS axes");
        }
    }
    return struct {
        pub const layout: TensorLayout = layout_val;
        raw: qs.Tensor,

        comptime {
            if (@sizeOf(@This()) != @sizeOf(qs.Tensor)) {
                @compileError("TypedTensor must be zero-overhead over qs.Tensor");
            }
        }

        /// Wraps an untyped `qs.Tensor` after validating dtype, rank, and optional exact dims.
        pub fn wrap(t: qs.Tensor, expected_dims: ?[layout_val.axes.len]i32) Error!@This() {
            if (t.dtype != layout_val.dtype) return error.DTypeMismatch;
            if (t.ndim != layout_val.axes.len) return error.RankMismatch;
            if (expected_dims) |dims| {
                for (dims, 0..) |d, i| {
                    if (d <= 0) return error.InvalidShape;
                    if (t.shape[i] != d) return error.ShapeMismatch;
                }
            }
            return .{ .raw = t };
        }

        /// Allocates a new tensor directly in `arena` (`*qs.Arena` or compatible arena)
        /// with this exact typed layout.
        pub fn alloc(arena: anytype, dims: [layout_val.axes.len]i32) Error!@This() {
            for (dims) |d| {
                if (d <= 0) return error.InvalidShape;
            }
            const t = try arena.allocTensor(&dims, layout_val.dtype);
            return .{ .raw = t };
        }

        /// Explicit, self-documenting contiguous view reinterpretation to another `TensorLayout`.
        /// Refuses non-positive dimensions (`InvalidShape`) and views exceeding the source
        /// tensor's byte footprint (`ShapeMismatch`).
        pub fn viewAs(
            self: @This(),
            comptime dst_layout: TensorLayout,
            dims: [dst_layout.axes.len]i32,
        ) Error!TypedTensor(dst_layout) {
            for (dims) |d| {
                if (d <= 0) return error.InvalidShape;
            }
            var v = try qs.Tensor.initContiguous(null, 0, null, &dims, dst_layout.dtype);
            if (v.nbytes() > self.raw.nbytes()) return error.ShapeMismatch;
            v = v.adoptBacking(self.raw);
            return .{ .raw = v };
        }
    };
}

// ── Reference Model Typed Tensor Aliases ─────────────────────────────────────

pub const GdnStateDvDk = TypedTensor(.{ .axes = &.{ .b, .hv, .dv, .dk }, .dtype = .float32 });
pub const GdnStateDkDv = TypedTensor(.{ .axes = &.{ .b, .hv, .dk, .dv }, .dtype = .float32 });
pub const GdnConvState = TypedTensor(.{ .axes = &.{ .b, .conv_hist, .in }, .dtype = .bfloat16 });
pub const WeightNK = TypedTensor(.{ .axes = &.{ .out, .in }, .dtype = .bfloat16 });
pub const WeightKN = TypedTensor(.{ .axes = &.{ .in, .out }, .dtype = .bfloat16 });
pub const MoeScalesEbn = TypedTensor(.{ .axes = &.{ .e, .k_blocks, .out }, .dtype = .float32 });
pub const NormVecPlain = TypedTensor(.{ .axes = &.{.hd}, .dtype = .bfloat16, .norm = .plain });
pub const NormVecDelta = TypedTensor(.{ .axes = &.{.hd}, .dtype = .bfloat16, .norm = .delta_plus_one });
pub const KvCache = TypedTensor(.{ .axes = &.{ .b, .hkv, .kv, .hd }, .dtype = .bfloat16 });
pub const QsaPool = TypedTensor(.{ .axes = &.{ .b, .nb, .dk }, .dtype = .bfloat16 });

// ── Declarative SafeTensors Weight Entry Contract ────────────────────────────

pub const TransformKind = enum(u8) {
    identity,
    transpose_2d, // [D0, D1] -> [D1, D0]
    transpose_3d_12, // [D0, D1, D2] -> [D0, D2, D1] (e.g. MoE scales [E, N, nb] -> [E, nb, N])
};

/// Declarative per-weight contract binding on-disk SafeTensors axes and conventions to the
/// target in-memory `TensorLayout` expected by kernels.
pub const WeightSpec = struct {
    key_suffix: []const u8,
    disk_axes: []const Axis,
    target: TensorLayout,
    scale_factor: f32 = 1.0,

    pub fn transformKind(comptime self: WeightSpec) TransformKind {
        comptime {
            if (self.disk_axes.len != self.target.axes.len) {
                @compileError("WeightSpec rank mismatch between disk_axes and target.axes");
            }
            if (sameAxes(self.disk_axes, self.target.axes)) return .identity;
            if (self.disk_axes.len == 2 and
                self.disk_axes[0] == self.target.axes[1] and
                self.disk_axes[1] == self.target.axes[0])
            {
                return .transpose_2d;
            }
            if (self.disk_axes.len == 3 and
                self.disk_axes[0] == self.target.axes[0] and
                self.disk_axes[1] == self.target.axes[2] and
                self.disk_axes[2] == self.target.axes[1])
            {
                return .transpose_3d_12;
            }
            @compileError("WeightSpec unsupported axis permutation");
        }
    }

    pub fn targetDimsFromDisk(
        comptime self: WeightSpec,
        disk_dims: [self.disk_axes.len]usize,
    ) [self.target.axes.len]usize {
        return switch (comptime self.transformKind()) {
            .identity => disk_dims,
            .transpose_2d => .{ disk_dims[1], disk_dims[0] },
            .transpose_3d_12 => .{ disk_dims[0], disk_dims[2], disk_dims[1] },
        };
    }

    fn sameAxes(comptime a: []const Axis, comptime b: []const Axis) bool {
        if (a.len != b.len) return false;
        for (a, b) |x, y| if (x != y) return false;
        return true;
    }
};

fn checkedElemCount(dims: []const usize) Error!usize {
    if (dims.len == 0 or dims.len > MAX_DIMS) return error.InvalidShape;
    var total: usize = 1;
    for (dims) |d| {
        if (d == 0) return error.InvalidShape;
        total = std.math.mul(usize, total, d) catch return error.InvalidShape;
    }
    return total;
}

fn isSupportedFloatTag(tag: qf.DTypeTag) bool {
    return tag == .float32 or tag == .bfloat16 or tag == .float16;
}

fn isSupportedTargetFloatDType(dt: qs.DType) bool {
    return dt == .float32 or dt == .bfloat16 or dt == .float16;
}

/// Validates a parsed SafeTensors `TensorHeader` against a declarative `WeightSpec` before
/// reading or transforming weight bytes:
/// - Checks rank == `spec.disk_axes.len`, positive non-overflowing dims, and optional exact dims.
/// - Checks that `header.dtype` can be coerced into `spec.target.dtype` (F32/BF16/F16 float
///   coercion for float targets, or exact dtype tag match otherwise).
/// - Checks `header.byteLen() == checked_elems * header.dtype.byteSize()`.
pub fn validateSafetensorsHeader(
    comptime spec: WeightSpec,
    header: qf.TensorHeader,
    expected_disk_dims: ?[spec.disk_axes.len]usize,
) Error![spec.disk_axes.len]usize {
    if (header.shape.len != spec.disk_axes.len) return error.RankMismatch;

    var disk_dims: [spec.disk_axes.len]usize = undefined;
    for (header.shape, 0..) |raw_d, i| {
        if (raw_d == 0) return error.InvalidShape;
        const d = std.math.cast(usize, raw_d) orelse return error.InvalidShape;
        if (expected_disk_dims) |exp| {
            if (d != exp[i]) return error.ShapeMismatch;
        }
        disk_dims[i] = d;
    }

    if (isSupportedTargetFloatDType(spec.target.dtype)) {
        if (!isSupportedFloatTag(header.dtype)) return error.UnsupportedWeightDType;
    } else {
        if (header.dtype != qs.types.dtypeToTag(spec.target.dtype)) return error.DTypeMismatch;
    }

    const total = try checkedElemCount(&disk_dims);
    const expected_bytes = std.math.mul(u64, @intCast(total), @intCast(header.dtype.byteSize())) catch return error.InvalidShape;
    if (header.byteLen() != expected_bytes) return error.ByteLengthMismatch;
    return disk_dims;
}

fn readFloatElemLe(tag: qf.DTypeTag, src_bytes: []const u8, elem_idx: usize) f32 {
    return switch (tag) {
        .float32 => blk: {
            const off = elem_idx * 4;
            const bits = std.mem.readInt(u32, src_bytes[off..][0..4], .little);
            break :blk @bitCast(bits);
        },
        .bfloat16 => blk: {
            const off = elem_idx * 2;
            const bits = std.mem.readInt(u16, src_bytes[off..][0..2], .little);
            break :blk qf.bf16ToF32(bits);
        },
        .float16 => blk: {
            const off = elem_idx * 2;
            const bits = std.mem.readInt(u16, src_bytes[off..][0..2], .little);
            break :blk @floatCast(qf.bitsToF16(bits));
        },
        else => unreachable,
    };
}

fn writeFloatElemLe(dt: qs.DType, dst_bytes: []u8, elem_idx: usize, val: f32) void {
    switch (dt) {
        .float32 => {
            const off = elem_idx * 4;
            std.mem.writeInt(u32, dst_bytes[off..][0..4], @bitCast(val), .little);
        },
        .bfloat16 => {
            const off = elem_idx * 2;
            std.mem.writeInt(u16, dst_bytes[off..][0..2], qf.f32ToBf16(val), .little);
        },
        .float16 => {
            const off = elem_idx * 2;
            std.mem.writeInt(u16, dst_bytes[off..][0..2], qf.f32ToF16Bits(val), .little);
        },
        else => unreachable,
    }
}

fn applySpecScalar(comptime spec: WeightSpec, v: f32) f32 {
    var out = v;
    if (comptime spec.target.norm == .delta_plus_one) out += 1.0;
    if (comptime spec.scale_factor != 1.0) out *= spec.scale_factor;
    return out;
}

/// Host-side materialization helper for a `WeightSpec`: checks disk shape, applies the
/// declared axis transform (identity / 2D transpose / 3D axes-1,2 transpose), `+1.0` delta
/// norm offset, and optional `scale_factor` in one single place.
/// When `norm != .delta_plus_one` and `scale_factor == 1.0`, elements are copied/permuted
/// without arithmetic so `-0.0` and NaN payloads are preserved bit-for-bit.
pub fn materializeHostF32(
    comptime spec: WeightSpec,
    disk_dims: [spec.disk_axes.len]usize,
    src: []const f32,
    dst: []f32,
) Error![spec.target.axes.len]usize {
    const total = try checkedElemCount(&disk_dims);
    if (src.len != total or dst.len != total) return error.ShapeMismatch;

    const no_math = comptime (spec.target.norm != .delta_plus_one and spec.scale_factor == 1.0);

    switch (comptime spec.transformKind()) {
        .identity => {
            if (no_math) {
                @memcpy(dst, src);
            } else {
                for (src, dst) |v, *out| out.* = applySpecScalar(spec, v);
            }
        },
        .transpose_2d => {
            const d0 = disk_dims[0];
            const d1 = disk_dims[1];
            for (0..d0) |r| {
                for (0..d1) |c| {
                    const v = src[r * d1 + c];
                    dst[c * d0 + r] = if (no_math) v else applySpecScalar(spec, v);
                }
            }
        },
        .transpose_3d_12 => {
            const d0 = disk_dims[0];
            const d1 = disk_dims[1];
            const d2 = disk_dims[2];
            const plane = d1 * d2;
            for (0..d0) |e| {
                for (0..d1) |r| {
                    for (0..d2) |c| {
                        const v = src[e * plane + r * d2 + c];
                        dst[e * plane + c * d1 + r] = if (no_math) v else applySpecScalar(spec, v);
                    }
                }
            }
        },
    }
    return spec.targetDimsFromDisk(disk_dims);
}

/// Declarative SafeTensors raw-byte materializer: validates dtype & byte sizes, decodes
/// `F32`/`BF16`/`F16` via `quickformats`'s single-owner codecs, applies the declared axis
/// permutation, `+1.0` delta norm offset, and `scale_factor`, and encodes directly into
/// `spec.target.dtype` (`float32`, `bfloat16`, or `float16`).
/// When `disk_dtype` matches `spec.target.dtype` and neither `+1` delta nor `scale_factor != 1.0`
/// applies, raw element bytes are copied/permuted verbatim (bit-exact for `-0.0` and NaN payloads).
pub fn materializeFromSafetensorsBytes(
    comptime spec: WeightSpec,
    disk_dtype: qf.DTypeTag,
    disk_dims: [spec.disk_axes.len]usize,
    src_bytes: []const u8,
    dst_bytes: []u8,
) Error![spec.target.axes.len]usize {
    if (!isSupportedFloatTag(disk_dtype) or !isSupportedTargetFloatDType(spec.target.dtype)) {
        return error.UnsupportedWeightDType;
    }
    const total = try checkedElemCount(&disk_dims);
    const need_src = std.math.mul(usize, total, disk_dtype.byteSize()) catch return error.InvalidShape;
    const need_dst = std.math.mul(usize, total, spec.target.dtype.byteSize()) catch return error.InvalidShape;
    if (src_bytes.len != need_src or dst_bytes.len != need_dst) return error.ByteLengthMismatch;

    const no_math = comptime (spec.target.norm != .delta_plus_one and spec.scale_factor == 1.0);
    const target_tag = comptime qs.types.dtypeToTag(spec.target.dtype);
    const elem_size = comptime spec.target.dtype.byteSize();

    if (no_math and disk_dtype == target_tag) {
        switch (comptime spec.transformKind()) {
            .identity => @memcpy(dst_bytes, src_bytes),
            .transpose_2d => {
                const d0 = disk_dims[0];
                const d1 = disk_dims[1];
                for (0..d0) |r| {
                    for (0..d1) |c| {
                        const src_off = (r * d1 + c) * elem_size;
                        const dst_off = (c * d0 + r) * elem_size;
                        @memcpy(dst_bytes[dst_off..][0..elem_size], src_bytes[src_off..][0..elem_size]);
                    }
                }
            },
            .transpose_3d_12 => {
                const d0 = disk_dims[0];
                const d1 = disk_dims[1];
                const d2 = disk_dims[2];
                const plane = d1 * d2;
                for (0..d0) |e| {
                    for (0..d1) |r| {
                        for (0..d2) |c| {
                            const src_off = (e * plane + r * d2 + c) * elem_size;
                            const dst_off = (e * plane + c * d1 + r) * elem_size;
                            @memcpy(dst_bytes[dst_off..][0..elem_size], src_bytes[src_off..][0..elem_size]);
                        }
                    }
                }
            },
        }
        return spec.targetDimsFromDisk(disk_dims);
    }

    switch (comptime spec.transformKind()) {
        .identity => {
            for (0..total) |i| {
                const v = applySpecScalar(spec, readFloatElemLe(disk_dtype, src_bytes, i));
                writeFloatElemLe(spec.target.dtype, dst_bytes, i, v);
            }
        },
        .transpose_2d => {
            const d0 = disk_dims[0];
            const d1 = disk_dims[1];
            for (0..d0) |r| {
                for (0..d1) |c| {
                    const v = applySpecScalar(spec, readFloatElemLe(disk_dtype, src_bytes, r * d1 + c));
                    writeFloatElemLe(spec.target.dtype, dst_bytes, c * d0 + r, v);
                }
            }
        },
        .transpose_3d_12 => {
            const d0 = disk_dims[0];
            const d1 = disk_dims[1];
            const d2 = disk_dims[2];
            const plane = d1 * d2;
            for (0..d0) |e| {
                for (0..d1) |r| {
                    for (0..d2) |c| {
                        const v = applySpecScalar(spec, readFloatElemLe(disk_dtype, src_bytes, e * plane + r * d2 + c));
                        writeFloatElemLe(spec.target.dtype, dst_bytes, e * plane + c * d1 + r, v);
                    }
                }
            }
        },
    }
    return spec.targetDimsFromDisk(disk_dims);
}

// ── Single-Owner `BufferPlan` (replaces duplicated scratch sizing/alloc) ─────

pub const BufferSpec = struct {
    name: []const u8,
    shape: [MAX_DIMS]i32 = @splat(0),
    ndim: u8 = 0,
    dtype: qs.DType = .bfloat16,
    enabled: bool = true,

    pub fn initChecked(name: []const u8, dims: []const i32, dtype: qs.DType, enabled: bool) Error!BufferSpec {
        if (dims.len == 0 or dims.len > MAX_DIMS) return error.InvalidShape;
        var s: BufferSpec = .{
            .name = name,
            .ndim = @intCast(dims.len),
            .dtype = dtype,
            .enabled = enabled,
        };
        for (dims, 0..) |d, i| {
            if (d <= 0) return error.InvalidShape;
            s.shape[i] = d;
        }
        if (enabled) _ = try s.elemBytes();
        return s;
    }

    pub fn dimsSlice(self: *const BufferSpec) []const i32 {
        return self.shape[0..self.ndim];
    }

    pub fn elemBytes(self: BufferSpec) Error!u64 {
        if (!self.enabled or self.ndim == 0) return 0;
        var elems: u64 = 1;
        for (0..self.ndim) |i| {
            if (self.shape[i] <= 0) return error.InvalidShape;
            elems = std.math.mul(u64, elems, @intCast(self.shape[i])) catch return error.InvalidShape;
        }
        return std.math.mul(u64, elems, @intCast(self.dtype.byteSize())) catch return error.InvalidShape;
    }

    /// Bytes reserved in a `qs.Arena` before bump alignment (`@max(elemBytes, MIN_METAL_BUFFER_LEN)`).
    pub fn arenaSlotBytes(self: BufferSpec) Error!u64 {
        if (!self.enabled or self.ndim == 0) return 0;
        return @max(try self.elemBytes(), @as(u64, qs.types.MIN_METAL_BUFFER_LEN));
    }
};

fn alignUpCheckedU64(v: u64, alignment: u64) Error!u64 {
    if (alignment == 0 or !std.math.isPowerOfTwo(alignment)) return error.InvalidAlignment;
    const bumped = std.math.add(u64, v, alignment - 1) catch return error.InvalidShape;
    return bumped & ~(alignment - 1);
}

/// Single-owner GPU buffer slab planner built from `BufferSpec` entries.
/// One descriptor list drives byte budgeting (`exactBytes`), startup dry-run checks
/// (`dryRunVerify`), and per-step allocation (`allocAll`) so sizing can never drift.
pub fn BufferPlan(comptime max_slots: usize) type {
    return struct {
        slots: [max_slots]BufferSpec = undefined,
        len: usize = 0,

        pub fn add(
            self: *@This(),
            name: []const u8,
            dims: []const i32,
            dtype: qs.DType,
            enabled: bool,
        ) Error!usize {
            if (self.len >= max_slots) return error.BufferPlanOverflow;
            const spec = try BufferSpec.initChecked(name, dims, dtype, enabled);
            const idx = self.len;
            self.slots[idx] = spec;
            self.len += 1;
            return idx;
        }

        /// Adds a slot directly from a `TypedTensor` type so rank and dtype stay single-owner.
        pub fn addTyped(
            self: *@This(),
            comptime T: type,
            name: []const u8,
            dims: [T.layout.axes.len]i32,
            enabled: bool,
        ) Error!usize {
            return self.add(name, &dims, T.layout.dtype, enabled);
        }

        /// Exact total bytes across all enabled slots with `slot_align` bump alignment per slot
        /// (pass `qs.arena.ARENA_ALIGN` for exact `qs.Arena` footprint, or `4096` for page-aligned budget).
        pub fn exactBytes(self: *const @This(), slot_align: u64) Error!u64 {
            if (slot_align == 0 or !std.math.isPowerOfTwo(slot_align)) return error.InvalidAlignment;
            var total: u64 = 0;
            for (self.slots[0..self.len]) |s| {
                if (!s.enabled) continue;
                const slot_bytes = try alignUpCheckedU64(try s.arenaSlotBytes(), slot_align);
                total = std.math.add(u64, total, slot_bytes) catch return error.InvalidShape;
            }
            return total;
        }

        /// Allocates every enabled slot in `arena` (`*qs.Arena` or compatible arena) into
        /// `out_slots[0..self.len]` and sets disabled slots to `null`.
        pub fn allocAll(self: *const @This(), arena: anytype, out_slots: []?qs.Tensor) Error!usize {
            if (out_slots.len < self.len) return error.BufferPlanOverflow;
            for (self.slots[0..self.len], 0..) |s, i| {
                if (!s.enabled) {
                    out_slots[i] = null;
                    continue;
                }
                out_slots[i] = try arena.allocTensor(s.dimsSlice(), s.dtype);
            }
            return arena.offset;
        }

        /// Wraps allocated slot `idx` into `TypedTensor` `T`, returning `SlotDisabled` if disabled.
        pub fn typedSlot(
            self: *const @This(),
            comptime T: type,
            slots: []const ?qs.Tensor,
            idx: usize,
        ) Error!T {
            if (idx >= self.len or idx >= slots.len) return error.BufferPlanOverflow;
            const raw = slots[idx] orelse return error.SlotDisabled;
            return T.wrap(raw, null);
        }

        /// Resets `arena`, checks `exactBytes(qs.arena.ARENA_ALIGN) <= arena.capacity()`, dry-run
        /// allocates every enabled slot, verifies `used <= exactBytes(qs.arena.ARENA_ALIGN)` so sizing
        /// and allocation cannot drift, and resets `arena` cleanly.
        pub fn dryRunVerify(self: *const @This(), arena: anytype) Error!usize {
            try arena.reset();
            const budget = try self.exactBytes(qs.arena.ARENA_ALIGN);
            if (budget > arena.capacity()) return error.ArenaOutOfMemory;
            for (self.slots[0..self.len]) |s| {
                if (!s.enabled) continue;
                _ = try arena.allocTensor(s.dimsSlice(), s.dtype);
            }
            const used = arena.offset;
            try arena.reset();
            if (used > budget) return error.ArenaOutOfMemory;
            return used;
        }
    };
}
