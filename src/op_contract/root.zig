// SPDX-License-Identifier: Apache-2.0
//! Single owner of GPU operation argument contracts, tensor dtype vocabulary,
//! operand roles, per-route layout capabilities, checked span/overlap math,
//! and fail-closed validation (`op_contract`, pure std-only Zig, zero libc).
//!
//! Design invariants:
//! - Zero default field values on contract declaration structs (`ArgContract`,
//!   `OpContract`, `Rank`, `DTypeSet`): omitting any field is a compile error.
//! - Comptime declaration validation refuses invalid contracts (including
//!   `in_place_with != null` on any role other than `.buffer_rw`).
//! - `Validated(Route, Dims)` carries a private witness and can only be
//!   constructed by `validate` / `validateInputs`, binding the checked route
//!   to the dispatched route.
//! - `OperandRole.buffer_wo` is a declaration claim (store-only; never loaded).
//!   Consumers must not act on `buffer_wo` until verified against compiled AIR;
//!   until then `.buffer_rw` is the conservative declaration.
//! - Scalar roles (`scalar_u32`, `scalar_i32`, `scalar_f32`, `scalar_u64`)
//!   carry counts, offsets, and indices only — never device addresses.

const std = @import("std");

pub const MAX_DIMS: usize = 8;
pub const index_limit: u64 = std.math.maxInt(u32);

pub const Error = error{
    InvalidShape,
    InvalidDType,
};

pub const ParseError = error{
    UnknownEnumValue,
};

/// Canonical tensor element data types across core runtime, ops, and kernel groups.
pub const DType = enum(u8) {
    bool_ = 0,
    uint8 = 1,
    uint16 = 2,
    uint32 = 3,
    uint64 = 4,
    int8 = 5,
    int16 = 6,
    int32 = 7,
    int64 = 8,
    float16 = 9,
    float32 = 10,
    bfloat16 = 11,

    pub fn fromInt(v: u8) ParseError!DType {
        return std.enums.fromInt(DType, v) orelse ParseError.UnknownEnumValue;
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .bool_, .uint8, .int8 => 1,
            .uint16, .int16, .float16, .bfloat16 => 2,
            .uint32, .int32, .float32 => 4,
            .uint64, .int64 => 8,
        };
    }

    /// Exact MSL type string matching MLX `CustomKernel` (`get_type_string`).
    pub fn mslName(self: DType) []const u8 {
        return switch (self) {
            .bool_ => "bool",
            .uint8 => "uint8_t",
            .uint16 => "uint16_t",
            .uint32 => "uint32_t",
            .uint64 => "uint64_t",
            .int8 => "int8_t",
            .int16 => "int16_t",
            .int32 => "int32_t",
            .int64 => "int64_t",
            .float16 => "half",
            .float32 => "float",
            .bfloat16 => "bfloat16_t",
        };
    }

    pub fn bit(self: DType) u32 {
        return @as(u32, 1) << @as(u5, @intCast(@backingInt(self)));
    }
};

/// Bitmask set of allowed `DType` values (zero default: callers must declare explicitly).
pub const DTypeSet = struct {
    mask: u32,

    pub const valid_bits: u32 = blk: {
        var m: u32 = 0;
        for (std.enums.values(DType)) |dt| {
            m |= dt.bit();
        }
        break :blk m;
    };

    pub const all_floats: DTypeSet = fromSlice(&.{ .float16, .float32, .bfloat16 });
    pub const any: DTypeSet = .{ .mask = valid_bits };

    pub fn only(dt: DType) DTypeSet {
        return .{ .mask = dt.bit() };
    }

    pub fn fromSlice(comptime dts: []const DType) DTypeSet {
        var m: u32 = 0;
        for (dts) |dt| {
            m |= dt.bit();
        }
        return .{ .mask = m };
    }

    pub fn fromMask(mask: u32) ParseError!DTypeSet {
        if ((mask & ~valid_bits) != 0) return ParseError.UnknownEnumValue;
        return .{ .mask = mask };
    }

    pub fn contains(self: DTypeSet, dt: DType) bool {
        return (self.mask & dt.bit()) != 0;
    }

    pub fn isEmpty(self: DTypeSet) bool {
        return self.mask == 0;
    }

    pub fn unionWith(self: DTypeSet, other: DTypeSet) DTypeSet {
        return .{ .mask = self.mask | other.mask };
    }

    pub fn intersect(self: DTypeSet, other: DTypeSet) DTypeSet {
        return .{ .mask = self.mask & other.mask };
    }
};

/// Single-owner operand role vocabulary across ops and kernel-group contracts.
/// Values 0..6 preserve exact binary compatibility with kernel-group contracts;
/// `buffer_wo = 7` is appended for store-only output buffers.
pub const OperandRole = enum(u8) {
    none = 0,
    buffer_ro = 1,
    buffer_rw = 2,
    scalar_u32 = 3,
    scalar_i32 = 4,
    scalar_f32 = 5,
    scalar_u64 = 6,
    buffer_wo = 7,

    pub fn fromInt(v: u8) ParseError!OperandRole {
        return std.enums.fromInt(OperandRole, v) orelse ParseError.UnknownEnumValue;
    }

    pub fn isBuffer(self: OperandRole) bool {
        return switch (self) {
            .buffer_ro, .buffer_rw, .buffer_wo => true,
            .none, .scalar_u32, .scalar_i32, .scalar_f32, .scalar_u64 => false,
        };
    }

    pub fn isWritten(self: OperandRole) bool {
        return switch (self) {
            .buffer_rw, .buffer_wo => true,
            .none, .buffer_ro, .scalar_u32, .scalar_i32, .scalar_f32, .scalar_u64 => false,
        };
    }

    pub fn isScalar(self: OperandRole) bool {
        return switch (self) {
            .scalar_u32, .scalar_i32, .scalar_f32, .scalar_u64 => true,
            .none, .buffer_ro, .buffer_rw, .buffer_wo => false,
        };
    }
};

/// Nested memory layout classes: `row_contiguous <= inner_unit <= strided`.
pub const Layout = enum(u8) {
    row_contiguous = 0,
    inner_unit = 1,
    strided = 2,

    pub fn fromInt(v: u8) ParseError!Layout {
        return std.enums.fromInt(Layout, v) orelse ParseError.UnknownEnumValue;
    }

    /// True iff `actual` is accepted by a route whose widest supported layout is `cap`.
    pub fn satisfies(actual: Layout, cap: Layout) bool {
        return @backingInt(actual) <= @backingInt(cap);
    }
};

/// Element-count matching policy against `Need.elems`.
pub const Extent = enum(u8) {
    exact = 0,
    at_least = 1,

    pub fn fromInt(v: u8) ParseError!Extent {
        return std.enums.fromInt(Extent, v) orelse ParseError.UnknownEnumValue;
    }
};

/// Inclusive rank bounds `[min, max]` (zero default fields).
pub const Rank = struct {
    min: u8,
    max: u8,

    pub const any: Rank = .{ .min = 0, .max = MAX_DIMS };
    pub const at_least_1: Rank = .{ .min = 1, .max = MAX_DIMS };

    pub fn exact(n: u8) Rank {
        return .{ .min = n, .max = n };
    }

    pub fn range(min_r: u8, max_r: u8) Rank {
        return .{ .min = min_r, .max = max_r };
    }

    pub fn contains(self: Rank, ndim: u8) bool {
        return ndim >= self.min and ndim <= self.max;
    }
};

/// Per-route layout capability map: every route in `Route` must declare its widest accepted layout.
pub fn LayoutCap(comptime Route: type) type {
    return std.enums.EnumArray(Route, Layout);
}

/// One-value route enum for runtime slice callers (e.g. plugin C ABI validation).
pub const SingleRoute = enum(u8) {
    default = 0,
};

/// Per-argument contract parameterized by an op family's `Route` enum (zero defaults).
pub fn ArgContract(comptime Route: type) type {
    return struct {
        role: OperandRole,
        required: bool,
        rank: Rank,
        dtypes: DTypeSet,
        dtype_as: ?u8,
        layout: LayoutCap(Route),
        extent: Extent,
        in_place_with: ?u8,
    };
}

/// Decoupled tensor metadata snapshot built by `Tensor.facts()` so `op_contract` never imports `Tensor`.
pub const ArgFacts = struct {
    dtype: DType,
    ndim: u8,
    shape: [MAX_DIMS]i32,
    strides: [MAX_DIMS]i64,
    /// Opaque backing-buffer identity (`0` if unbacked / no buffer identity).
    buffer_id: usize,
    byte_offset: usize,
};

/// Per-argument facts table passed to `validate`. Absent optional arguments are `null`.
pub fn Facts(comptime Arg: type) type {
    return std.enums.EnumArray(Arg, ?ArgFacts);
}

/// Validated dimensions and required per-argument element counts returned by an op's `dims` callback.
pub fn Need(comptime Arg: type, comptime Dims: type) type {
    return struct {
        dims: Dims,
        elems: std.enums.EnumArray(Arg, u64),
    };
}

/// Full declarative contract for one public GPU op (zero defaults).
pub fn OpContract(comptime Arg: type, comptime Route: type, comptime Scalars: type, comptime Dims: type) type {
    return struct {
        pub const ArgType = Arg;
        pub const RouteType = Route;
        pub const ScalarsType = Scalars;
        pub const DimsType = Dims;

        args: std.enums.EnumArray(Arg, ArgContract(Route)),
        dims: *const fn (f: *const Facts(Arg), s: Scalars) Error!Need(Arg, Dims),
    };
}

const ValidateWitness = struct {
    _: void = {},
};

/// Proof value returned only by `validate` / `validateInputs`, binding the checked route and dims.
pub fn Validated(comptime Route: type, comptime Dims: type) type {
    return struct {
        route: Route,
        dims: Dims,
        _witness: ValidateWitness,
    };
}

/// Checked element count and half-open byte interval `[byte_lo, byte_hi)` touched by a strided view.
pub const Span = struct {
    elems: u64,
    byte_lo: u64,
    byte_hi: u64,
};

pub fn checkedDimU32(d: i32) Error!u32 {
    if (d < 0) return Error.InvalidShape;
    return @intCast(d);
}

pub fn checkedPosDimU32(d: i32) Error!u32 {
    if (d <= 0) return Error.InvalidShape;
    return @intCast(d);
}

pub fn checkedMulU64(a: u64, b: u64) Error!u64 {
    return std.math.mul(u64, a, b) catch Error.InvalidShape;
}

pub fn checkedAddU64(a: u64, b: u64) Error!u64 {
    return std.math.add(u64, a, b) catch Error.InvalidShape;
}

pub fn dimU32(f: ArgFacts, axis: usize) Error!u32 {
    if (f.ndim > MAX_DIMS or axis >= f.ndim) return Error.InvalidShape;
    return checkedDimU32(f.shape[axis]);
}

/// Checked element count (`<= index_limit`), failing closed on negative dims or overflow.
pub fn checkedElemCount(f: ArgFacts) Error!u64 {
    if (f.ndim > MAX_DIMS) return Error.InvalidShape;
    for (0..f.ndim) |i| {
        if (f.shape[i] < 0) return Error.InvalidShape;
    }
    var elems: u64 = 1;
    for (0..f.ndim) |i| {
        elems = std.math.mul(u64, elems, @intCast(f.shape[i])) catch return Error.InvalidShape;
    }
    if (elems > index_limit) return Error.InvalidShape;
    return elems;
}

/// Computes the narrowest `Layout` satisfied by `f` without wrapping arithmetic.
pub fn layoutOf(f: ArgFacts) Error!Layout {
    if (f.ndim > MAX_DIMS) return Error.InvalidShape;
    for (0..f.ndim) |i| {
        if (f.shape[i] < 0) return Error.InvalidShape;
    }
    if (f.ndim == 0) return .row_contiguous;

    var is_rc = true;
    var expected: i64 = 1;
    var i: usize = f.ndim;
    while (i > 0) {
        i -= 1;
        if (f.shape[i] != 1 and f.strides[i] != expected) {
            is_rc = false;
            break;
        }
        expected = std.math.mul(i64, expected, @as(i64, f.shape[i])) catch {
            is_rc = false;
            break;
        };
    }
    if (is_rc) return .row_contiguous;

    if (f.strides[f.ndim - 1] == 1) {
        var non_neg = true;
        for (0..f.ndim - 1) |ax| {
            if (f.strides[ax] < 0) {
                non_neg = false;
                break;
            }
        }
        if (non_neg) return .inner_unit;
    }

    return .strided;
}

/// Computes checked element count (`<= index_limit`) and strided byte span `[byte_lo, byte_hi)`.
/// Refuses negative dimensions, element count overflow or `> index_limit`, negative span low end,
/// and byte offset overflow past `maxInt(u64)`.
pub fn computeSpan(f: ArgFacts) Error!Span {
    const elems = try checkedElemCount(f);
    if (elems == 0) {
        return .{
            .elems = 0,
            .byte_lo = f.byte_offset,
            .byte_hi = f.byte_offset,
        };
    }

    var min_elem_off: i128 = 0;
    var max_elem_off: i128 = 0;
    for (0..f.ndim) |i| {
        const extent_m1: i128 = @as(i128, f.shape[i]) - 1;
        const delta: i128 = extent_m1 * @as(i128, f.strides[i]);
        if (delta < 0) {
            min_elem_off += delta;
        } else {
            max_elem_off += delta;
        }
    }

    const elem_bytes: i128 = @intCast(f.dtype.byteSize());
    const base: i128 = @intCast(f.byte_offset);
    const lo_i128: i128 = base + min_elem_off * elem_bytes;
    const hi_i128: i128 = base + (max_elem_off + 1) * elem_bytes;

    if (lo_i128 < 0) return Error.InvalidShape;
    if (hi_i128 < lo_i128 or hi_i128 > std.math.maxInt(u64)) return Error.InvalidShape;

    return .{
        .elems = elems,
        .byte_lo = @intCast(lo_i128),
        .byte_hi = @intCast(hi_i128),
    };
}

/// Conservative strided byte-interval overlap test over two validated spans.
fn spanOverlaps(a: ArgFacts, sa: Span, b: ArgFacts, sb: Span) bool {
    if (a.buffer_id == 0 or b.buffer_id == 0 or a.buffer_id != b.buffer_id) return false;
    if (sa.elems == 0 or sb.elems == 0) return false;
    return sa.byte_lo < sb.byte_hi and sb.byte_lo < sa.byte_hi;
}

/// Conservative byte-span overlap check replacing ad-hoc overlap helpers.
pub fn overlaps(a: ArgFacts, b: ArgFacts) Error!bool {
    const sa = try computeSpan(a);
    const sb = try computeSpan(b);
    return spanOverlaps(a, sa, b, sb);
}

/// True iff `a` and `b` denote the exact same backing buffer, offset, dtype, rank, shape, and strides.
pub fn isExactSameView(a: ArgFacts, b: ArgFacts) bool {
    if (a.buffer_id == 0 or a.buffer_id != b.buffer_id) return false;
    if (a.byte_offset != b.byte_offset) return false;
    if (a.dtype != b.dtype) return false;
    if (a.ndim != b.ndim or a.ndim > MAX_DIMS) return false;
    return std.mem.eql(i32, a.shape[0..a.ndim], b.shape[0..b.ndim]) and
        std.mem.eql(i64, a.strides[0..a.ndim], b.strides[0..b.ndim]);
}

/// Comptime structural check for an `OpContract` declaration.
pub fn assertValidDecl(comptime contract_ptr: anytype) void {
    const Contract = @typeInfo(@TypeOf(contract_ptr)).pointer.child;
    const Arg = Contract.ArgType;
    const arg_vals = std.enums.values(Arg);
    const contract = contract_ptr.*;

    if (arg_vals.len > 255) @compileError("OpContract supports at most 255 arguments");

    inline for (arg_vals) |arg| {
        const idx: u8 = @backingInt(arg);
        const spec = contract.args.get(arg);

        if (!spec.role.isBuffer()) {
            @compileError("OpContract ArgContract must use a buffer OperandRole (buffer_ro, buffer_rw, or buffer_wo)");
        }
        if (spec.rank.min > spec.rank.max or spec.rank.max > MAX_DIMS) {
            @compileError("OpContract ArgContract rank bounds invalid");
        }
        if (spec.dtypes.isEmpty() or (spec.dtypes.mask & ~DTypeSet.valid_bits) != 0) {
            @compileError("OpContract ArgContract dtypes set must be non-empty and contain only valid DType bits");
        }
        if (spec.dtype_as) |target_idx| {
            if (target_idx >= arg_vals.len or target_idx == idx) {
                @compileError("OpContract ArgContract dtype_as must reference a distinct valid argument index");
            }
        }
        if (spec.in_place_with) |target_idx| {
            if (spec.role != .buffer_rw) {
                @compileError("OpContract ArgContract in_place_with is allowed only on role == .buffer_rw");
            }
            if (target_idx >= arg_vals.len or target_idx == idx) {
                @compileError("OpContract ArgContract in_place_with must reference a distinct valid argument index");
            }
            const target_arg: Arg = @fromBackingInt(@intCast(target_idx));
            if (contract.args.get(target_arg).role != .buffer_ro) {
                @compileError("OpContract ArgContract in_place_with must target a .buffer_ro input argument");
            }
        }
    }
}

const ValidateOptions = struct {
    allow_absent_outputs: bool,
};

fn validateImpl(
    comptime contract_ptr: anytype,
    route: @typeInfo(@TypeOf(contract_ptr)).pointer.child.RouteType,
    facts: *const Facts(@typeInfo(@TypeOf(contract_ptr)).pointer.child.ArgType),
    scalars: @typeInfo(@TypeOf(contract_ptr)).pointer.child.ScalarsType,
    comptime opts: ValidateOptions,
) Error!Validated(
    @typeInfo(@TypeOf(contract_ptr)).pointer.child.RouteType,
    @typeInfo(@TypeOf(contract_ptr)).pointer.child.DimsType,
) {
    comptime assertValidDecl(contract_ptr);

    const Contract = @typeInfo(@TypeOf(contract_ptr)).pointer.child;
    const Arg = Contract.ArgType;
    const arg_vals = std.enums.values(Arg);
    const n_args = arg_vals.len;
    const contract = contract_ptr.*;

    // Step 1: Arity and presence.
    inline for (arg_vals) |arg| {
        const spec = contract.args.get(arg);
        const maybe_f = facts.get(arg);
        if (maybe_f == null and spec.required) {
            if (!(opts.allow_absent_outputs and spec.role.isWritten())) {
                return Error.InvalidShape;
            }
        }
    }

    // Step 2: Dtype (`InvalidDType`; every later step returns `InvalidShape`).
    inline for (arg_vals) |arg| {
        if (facts.get(arg)) |f| {
            const spec = contract.args.get(arg);
            if (!spec.dtypes.contains(f.dtype)) return Error.InvalidDType;
        }
    }
    inline for (arg_vals) |arg| {
        if (facts.get(arg)) |f| {
            const spec = contract.args.get(arg);
            if (spec.dtype_as) |target_idx| {
                const target_arg: Arg = @fromBackingInt(@intCast(target_idx));
                if (facts.get(target_arg)) |tf| {
                    if (f.dtype != tf.dtype) return Error.InvalidDType;
                }
            }
        }
    }

    // Step 3: Rank and per-route layout capability.
    inline for (arg_vals) |arg| {
        if (facts.get(arg)) |f| {
            const spec = contract.args.get(arg);
            if (!spec.rank.contains(f.ndim)) return Error.InvalidShape;
            const actual = try layoutOf(f);
            const cap = spec.layout.get(route);
            if (!actual.satisfies(cap)) return Error.InvalidShape;
        }
    }

    // Step 4: Checked element count (`<= index_limit`) and strided byte span (`byte_lo >= 0`).
    var spans: [n_args]?Span = @splat(null);
    inline for (arg_vals, 0..) |arg, i| {
        if (facts.get(arg)) |f| {
            spans[i] = try computeSpan(f);
        }
    }

    // Step 5: Op-specific shape relations and element-count needs.
    const need = try contract.dims(facts, scalars);

    // Step 6: Extent (`exact` or `at_least`).
    inline for (arg_vals, 0..) |arg, i| {
        if (spans[i]) |sp| {
            const spec = contract.args.get(arg);
            const req = need.elems.get(arg);
            if (req > index_limit) return Error.InvalidShape;
            switch (spec.extent) {
                .exact => if (sp.elems != req) return Error.InvalidShape,
                .at_least => if (sp.elems < req) return Error.InvalidShape,
            }
        }
    }

    // Step 7: Alias check over every written argument (`buffer_rw` and `buffer_wo`).
    // The sole exception is `buffer_rw` with `in_place_with` referencing the exact same view.
    inline for (arg_vals, 0..) |arg, i| {
        const spec = contract.args.get(arg);
        if (spec.role.isWritten()) {
            if (facts.get(arg)) |f| {
                const sp = spans[i].?;
                inline for (arg_vals, 0..) |other, j| {
                    if (i != j) {
                        if (facts.get(other)) |of| {
                            const osp = spans[j].?;
                            if (spanOverlaps(f, sp, of, osp)) {
                                const allowed_in_place =
                                    spec.role == .buffer_rw and
                                    spec.in_place_with != null and
                                    spec.in_place_with.? == @backingInt(other) and
                                    isExactSameView(f, of);
                                if (!allowed_in_place) return Error.InvalidShape;
                            }
                        }
                    }
                }
            }
        }
    }

    return .{
        .route = route,
        .dims = need.dims,
        ._witness = .{},
    };
}

/// Validates all arguments against `contract_ptr` for `route`, returning `Validated(Route, Dims)`.
pub fn validate(
    comptime contract_ptr: anytype,
    route: @typeInfo(@TypeOf(contract_ptr)).pointer.child.RouteType,
    facts: *const Facts(@typeInfo(@TypeOf(contract_ptr)).pointer.child.ArgType),
    scalars: @typeInfo(@TypeOf(contract_ptr)).pointer.child.ScalarsType,
) Error!Validated(
    @typeInfo(@TypeOf(contract_ptr)).pointer.child.RouteType,
    @typeInfo(@TypeOf(contract_ptr)).pointer.child.DimsType,
) {
    return validateImpl(contract_ptr, route, facts, scalars, .{ .allow_absent_outputs = false });
}

/// Inputs-only validation (for callers like `llm.Step` that validate before allocating outputs).
/// Absent `buffer_rw`/`buffer_wo` arguments are skipped; all present arguments run the full check.
pub fn validateInputs(
    comptime contract_ptr: anytype,
    route: @typeInfo(@TypeOf(contract_ptr)).pointer.child.RouteType,
    facts: *const Facts(@typeInfo(@TypeOf(contract_ptr)).pointer.child.ArgType),
    scalars: @typeInfo(@TypeOf(contract_ptr)).pointer.child.ScalarsType,
) Error!Validated(
    @typeInfo(@TypeOf(contract_ptr)).pointer.child.RouteType,
    @typeInfo(@TypeOf(contract_ptr)).pointer.child.DimsType,
) {
    return validateImpl(contract_ptr, route, facts, scalars, .{ .allow_absent_outputs = true });
}

/// Runtime slice validation for plugin/C-ABI callers using `SingleRoute` without a `dims` callback.
pub fn validateRuntime(
    specs: []const ArgContract(SingleRoute),
    facts: []const ?ArgFacts,
) Error!void {
    if (specs.len != facts.len or specs.len > 64) return Error.InvalidShape;

    // Runtime declaration sanity check (same invariants as comptime `assertValidDecl`).
    for (specs, 0..) |spec, i| {
        if (!spec.role.isBuffer()) return Error.InvalidShape;
        if (spec.rank.min > spec.rank.max or spec.rank.max > MAX_DIMS) return Error.InvalidShape;
        if (spec.dtypes.isEmpty() or (spec.dtypes.mask & ~DTypeSet.valid_bits) != 0) return Error.InvalidShape;
        if (spec.dtype_as) |t| {
            if (t >= specs.len or t == i) return Error.InvalidShape;
        }
        if (spec.in_place_with) |t| {
            if (spec.role != .buffer_rw) return Error.InvalidShape;
            if (t >= specs.len or t == i) return Error.InvalidShape;
            if (specs[t].role != .buffer_ro) return Error.InvalidShape;
        }
    }

    // Step 1: Presence.
    for (specs, facts) |spec, maybe_f| {
        if (maybe_f == null and spec.required) return Error.InvalidShape;
    }

    // Step 2: Dtype.
    for (specs, facts) |spec, maybe_f| {
        if (maybe_f) |f| {
            if (!spec.dtypes.contains(f.dtype)) return Error.InvalidDType;
        }
    }
    for (specs, facts) |spec, maybe_f| {
        if (maybe_f) |f| {
            if (spec.dtype_as) |t| {
                if (facts[t]) |tf| {
                    if (f.dtype != tf.dtype) return Error.InvalidDType;
                }
            }
        }
    }

    // Step 3: Rank and layout.
    for (specs, facts) |spec, maybe_f| {
        if (maybe_f) |f| {
            if (!spec.rank.contains(f.ndim)) return Error.InvalidShape;
            const actual = try layoutOf(f);
            if (!actual.satisfies(spec.layout.get(.default))) return Error.InvalidShape;
        }
    }

    // Step 4: Count and span.
    var spans: [64]?Span = @splat(null);
    for (facts, 0..) |maybe_f, i| {
        if (maybe_f) |f| {
            spans[i] = try computeSpan(f);
        }
    }

    // Step 7: Alias check on all written arguments (`buffer_rw` and `buffer_wo`).
    for (specs, 0..) |spec, i| {
        if (!spec.role.isWritten()) continue;
        const f = facts[i] orelse continue;
        const sp = spans[i].?;
        for (facts, 0..) |maybe_of, j| {
            if (i == j) continue;
            const of = maybe_of orelse continue;
            const osp = spans[j].?;
            if (spanOverlaps(f, sp, of, osp)) {
                const allowed_in_place =
                    spec.role == .buffer_rw and
                    spec.in_place_with != null and
                    spec.in_place_with.? == j and
                    isExactSameView(f, of);
                if (!allowed_in_place) return Error.InvalidShape;
            }
        }
    }
}

// ── Unit Tests ───────────────────────────────────────────────────────────────

const testing = std.testing;

fn makeFacts(
    dtype: DType,
    dims: []const i32,
    strides_opt: ?[]const i64,
    buffer_id: usize,
    byte_offset: usize,
) ArgFacts {
    var shape: [MAX_DIMS]i32 = @splat(0);
    var strides: [MAX_DIMS]i64 = @splat(0);
    for (dims, 0..) |d, i| shape[i] = d;
    if (strides_opt) |s| {
        for (s, 0..) |st, i| strides[i] = st;
    } else if (dims.len > 0) {
        var st: i64 = 1;
        var i: usize = dims.len;
        while (i > 0) {
            i -= 1;
            strides[i] = st;
            st *%= @as(i64, dims[i]);
        }
    }
    return .{
        .dtype = dtype,
        .ndim = @intCast(dims.len),
        .shape = shape,
        .strides = strides,
        .buffer_id = buffer_id,
        .byte_offset = byte_offset,
    };
}

test "op_contract: enum round-trips, OperandRole buffer_wo = 7, and DTypeSet masks fail closed" {
    try testing.expectEqual(@as(u8, 0), @backingInt(OperandRole.none));
    try testing.expectEqual(@as(u8, 1), @backingInt(OperandRole.buffer_ro));
    try testing.expectEqual(@as(u8, 2), @backingInt(OperandRole.buffer_rw));
    try testing.expectEqual(@as(u8, 3), @backingInt(OperandRole.scalar_u32));
    try testing.expectEqual(@as(u8, 4), @backingInt(OperandRole.scalar_i32));
    try testing.expectEqual(@as(u8, 5), @backingInt(OperandRole.scalar_f32));
    try testing.expectEqual(@as(u8, 6), @backingInt(OperandRole.scalar_u64));
    try testing.expectEqual(@as(u8, 7), @backingInt(OperandRole.buffer_wo));

    try testing.expect(OperandRole.buffer_ro.isBuffer());
    try testing.expect(!OperandRole.buffer_ro.isWritten());
    try testing.expect(OperandRole.buffer_rw.isBuffer());
    try testing.expect(OperandRole.buffer_rw.isWritten());
    try testing.expect(OperandRole.buffer_wo.isBuffer());
    try testing.expect(OperandRole.buffer_wo.isWritten());
    try testing.expect(!OperandRole.scalar_u64.isBuffer());
    try testing.expect(OperandRole.scalar_u64.isScalar());

    try testing.expectEqual(OperandRole.buffer_wo, try OperandRole.fromInt(7));
    try testing.expectError(ParseError.UnknownEnumValue, OperandRole.fromInt(8));
    try testing.expectEqual(DType.bfloat16, try DType.fromInt(11));
    try testing.expectError(ParseError.UnknownEnumValue, DType.fromInt(12));
    try testing.expectEqual(Layout.strided, try Layout.fromInt(2));
    try testing.expectError(ParseError.UnknownEnumValue, Layout.fromInt(3));
    try testing.expectEqual(Extent.at_least, try Extent.fromInt(1));
    try testing.expectError(ParseError.UnknownEnumValue, Extent.fromInt(2));

    const bf = DTypeSet.only(.bfloat16);
    try testing.expect(bf.contains(.bfloat16));
    try testing.expect(!bf.contains(.float32));
    try testing.expect(!bf.isEmpty());
    try testing.expectEqual(bf, try DTypeSet.fromMask(bf.mask));
    try testing.expectError(ParseError.UnknownEnumValue, DTypeSet.fromMask(@as(u32, 1) << 12));

    // Pin byteSize and mslName across all 12 canonical DType variants.
    try testing.expectEqual(@as(usize, 1), DType.bool_.byteSize());
    try testing.expectEqual(@as(usize, 1), DType.uint8.byteSize());
    try testing.expectEqual(@as(usize, 2), DType.uint16.byteSize());
    try testing.expectEqual(@as(usize, 4), DType.uint32.byteSize());
    try testing.expectEqual(@as(usize, 8), DType.uint64.byteSize());
    try testing.expectEqual(@as(usize, 1), DType.int8.byteSize());
    try testing.expectEqual(@as(usize, 2), DType.int16.byteSize());
    try testing.expectEqual(@as(usize, 4), DType.int32.byteSize());
    try testing.expectEqual(@as(usize, 8), DType.int64.byteSize());
    try testing.expectEqual(@as(usize, 2), DType.float16.byteSize());
    try testing.expectEqual(@as(usize, 4), DType.float32.byteSize());
    try testing.expectEqual(@as(usize, 2), DType.bfloat16.byteSize());
    try testing.expectEqualStrings("bfloat16_t", DType.bfloat16.mslName());
    try testing.expectEqualStrings("half", DType.float16.mslName());
    try testing.expectEqualStrings("float", DType.float32.mslName());
}

test "op_contract: layoutOf, computeSpan, negative strides, overflow, and overlaps" {
    // Row-contiguous, inner-unit, strided classification.
    const rc = makeFacts(.bfloat16, &.{ 4, 8 }, null, 0x1000, 0);
    try testing.expectEqual(Layout.row_contiguous, try layoutOf(rc));
    try testing.expect(Layout.row_contiguous.satisfies(.row_contiguous));
    try testing.expect(Layout.row_contiguous.satisfies(.inner_unit));
    try testing.expect(Layout.row_contiguous.satisfies(.strided));

    const iu = makeFacts(.bfloat16, &.{ 4, 8 }, &.{ 16, 1 }, 0x1000, 0);
    try testing.expectEqual(Layout.inner_unit, try layoutOf(iu));
    try testing.expect(!Layout.inner_unit.satisfies(.row_contiguous));
    try testing.expect(Layout.inner_unit.satisfies(.inner_unit));
    try testing.expect(Layout.inner_unit.satisfies(.strided));

    const st = makeFacts(.bfloat16, &.{ 4, 8 }, &.{ 16, 2 }, 0x1000, 0);
    try testing.expectEqual(Layout.strided, try layoutOf(st));
    try testing.expect(!Layout.strided.satisfies(.inner_unit));
    try testing.expect(Layout.strided.satisfies(.strided));

    // Negative outer stride is not inner_unit.
    const neg_outer = makeFacts(.bfloat16, &.{ 4, 8 }, &.{ -8, 1 }, 0x1000, 64);
    try testing.expectEqual(Layout.strided, try layoutOf(neg_outer));

    // Negative dim and ndim > MAX_DIMS fail closed.
    try testing.expectError(Error.InvalidShape, layoutOf(makeFacts(.bfloat16, &.{ 4, -1 }, null, 0x1000, 0)));
    var bad_ndim = rc;
    bad_ndim.ndim = MAX_DIMS + 1;
    try testing.expectError(Error.InvalidShape, layoutOf(bad_ndim));
    try testing.expectError(Error.InvalidShape, computeSpan(bad_ndim));

    // Span checks: normal, strided, flipped negative stride, underflow < 0, overflow > maxInt(u64), elems > index_limit.
    const sp_rc = try computeSpan(rc);
    try testing.expectEqual(@as(u64, 32), sp_rc.elems);
    try testing.expectEqual(@as(u64, 0), sp_rc.byte_lo);
    try testing.expectEqual(@as(u64, 64), sp_rc.byte_hi);

    const flipped_ok = makeFacts(.bfloat16, &.{4}, &.{-1}, 0x1000, 6);
    const sp_flip = try computeSpan(flipped_ok);
    try testing.expectEqual(@as(u64, 0), sp_flip.byte_lo);
    try testing.expectEqual(@as(u64, 8), sp_flip.byte_hi);

    const flipped_underflow = makeFacts(.bfloat16, &.{4}, &.{-1}, 0x1000, 4);
    try testing.expectError(Error.InvalidShape, computeSpan(flipped_underflow));

    const huge_offset = makeFacts(.bfloat16, &.{2}, &.{std.math.maxInt(i64)}, 0x1000, std.math.maxInt(u64) - 2);
    try testing.expectError(Error.InvalidShape, computeSpan(huge_offset));

    const over_limit = makeFacts(.uint8, &.{ 65536, 65536 }, null, 0x1000, 0);
    try testing.expectError(Error.InvalidShape, computeSpan(over_limit));

    // Conservative strided overlap: interleaved views on one buffer overlap; disjoint slices do not.
    const col0 = makeFacts(.bfloat16, &.{4}, &.{2}, 0x1000, 0); // [0, 14)
    const col1 = makeFacts(.bfloat16, &.{4}, &.{2}, 0x1000, 2); // [2, 16)
    const disjoint = makeFacts(.bfloat16, &.{4}, &.{2}, 0x1000, 14); // [14, 28)
    const other_buf = makeFacts(.bfloat16, &.{4}, &.{2}, 0x2000, 0);
    try testing.expect(try overlaps(col0, col1));
    try testing.expect(!try overlaps(col0, disjoint));
    try testing.expect(!try overlaps(col0, other_buf));
}

test "op_contract: validate checks all 7 steps in exact order, per-route LayoutCap, and buffer_wo alias rules" {
    const Arg = enum(u8) { x = 0, w = 1, rw = 2, wo = 3 };
    const Route = enum(u8) { contig_only = 0, stride_ok = 1 };
    const Dims = struct { n: u32 };

    const dimsFn = struct {
        fn call(f: *const Facts(Arg), _: void) Error!Need(Arg, Dims) {
            const xf = f.get(.x) orelse return Error.InvalidShape;
            const n = try checkedPosDimU32(xf.shape[xf.ndim - 1]);
            const total = try checkedElemCount(xf);
            return .{
                .dims = .{ .n = n },
                .elems = .init(.{ .x = total, .w = n, .rw = total, .wo = total }),
            };
        }
    }.call;

    const contract: OpContract(Arg, Route, void, Dims) = comptime .{
        .args = .init(.{
            .x = .{
                .role = .buffer_ro,
                .required = true,
                .rank = Rank.at_least_1,
                .dtypes = DTypeSet.all_floats,
                .dtype_as = null,
                .layout = .init(.{ .contig_only = .row_contiguous, .stride_ok = .strided }),
                .extent = .exact,
                .in_place_with = null,
            },
            .w = .{
                .role = .buffer_ro,
                .required = false,
                .rank = Rank.any,
                .dtypes = DTypeSet.all_floats,
                .dtype_as = @backingInt(Arg.x),
                .layout = .init(.{ .contig_only = .row_contiguous, .stride_ok = .row_contiguous }),
                .extent = .at_least,
                .in_place_with = null,
            },
            .rw = .{
                .role = .buffer_rw,
                .required = true,
                .rank = Rank.at_least_1,
                .dtypes = DTypeSet.all_floats,
                .dtype_as = @backingInt(Arg.x),
                .layout = .init(.{ .contig_only = .row_contiguous, .stride_ok = .strided }),
                .extent = .exact,
                .in_place_with = @backingInt(Arg.x),
            },
            .wo = .{
                .role = .buffer_wo,
                .required = true,
                .rank = Rank.at_least_1,
                .dtypes = DTypeSet.all_floats,
                .dtype_as = @backingInt(Arg.x),
                .layout = .init(.{ .contig_only = .row_contiguous, .stride_ok = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
        }),
        .dims = dimsFn,
    };

    const base: Facts(Arg) = .init(.{
        .x = makeFacts(.bfloat16, &.{ 2, 4 }, null, 0x1000, 0),
        .w = makeFacts(.bfloat16, &.{4}, null, 0x2000, 0),
        .rw = makeFacts(.bfloat16, &.{ 2, 4 }, null, 0x3000, 0),
        .wo = makeFacts(.bfloat16, &.{ 2, 4 }, null, 0x4000, 0),
    });

    // Happy path returns checked route and dims.
    const ok = try validate(&contract, .contig_only, &base, {});
    try testing.expectEqual(Route.contig_only, ok.route);
    try testing.expectEqual(@as(u32, 4), ok.dims.n);

    // Step 1: missing required arg fails; missing optional w succeeds;
    // validateInputs allows absent outputs but still refuses absent required inputs.
    {
        var f = base;
        f.set(.wo, null);
        try testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
        _ = try validateInputs(&contract, .contig_only, &f, {});
    }
    {
        var f = base;
        f.set(.x, null);
        try testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
        try testing.expectError(Error.InvalidShape, validateInputs(&contract, .contig_only, &f, {}));
    }
    {
        var f = base;
        f.set(.w, null);
        _ = try validate(&contract, .contig_only, &f, {});
    }

    // Step 2 precedence: wrong dtype + bad rank must return InvalidDType (not InvalidShape).
    {
        var f = base;
        f.set(.x, makeFacts(.int32, &.{}, null, 0x1000, 0));
        try testing.expectError(Error.InvalidDType, validate(&contract, .contig_only, &f, {}));
    }
    // dtype_as mismatch returns InvalidDType.
    {
        var f = base;
        f.set(.w, makeFacts(.float32, &.{4}, null, 0x2000, 0));
        try testing.expectError(Error.InvalidDType, validate(&contract, .contig_only, &f, {}));
    }

    // Step 3: per-route LayoutCap refuses strided x on contig_only, accepts on stride_ok.
    {
        var f = base;
        f.set(.x, makeFacts(.bfloat16, &.{ 2, 4 }, &.{ 8, 2 }, 0x1000, 0));
        try testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
        const ok_s = try validate(&contract, .stride_ok, &f, {});
        try testing.expectEqual(Route.stride_ok, ok_s.route);
    }

    // Step 6: at_least refuses short, accepts larger; exact refuses both short and larger.
    {
        var f = base;
        f.set(.w, makeFacts(.bfloat16, &.{3}, null, 0x2000, 0));
        try testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
        f.set(.w, makeFacts(.bfloat16, &.{6}, null, 0x2000, 0));
        _ = try validate(&contract, .contig_only, &f, {});
    }
    {
        var f = base;
        f.set(.wo, makeFacts(.bfloat16, &.{ 2, 5 }, null, 0x4000, 0));
        try testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
        f.set(.wo, makeFacts(.bfloat16, &.{ 2, 3 }, null, 0x4000, 0));
        try testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
    }

    // Step 7: buffer_rw exact in-place with x allowed; partial overlap, reshaped view, wrong strides,
    // overlap with non-target w, and buffer_wo overlap with x or rw all refused.
    {
        var f = base;
        f.set(.rw, base.get(.x).?);
        _ = try validate(&contract, .contig_only, &f, {});
    }
    {
        var f = base;
        f.set(.rw, makeFacts(.bfloat16, &.{ 4, 2 }, null, 0x1000, 0)); // same bytes & offset, different shape
        try testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
    }
    {
        var f = base;
        f.set(.rw, makeFacts(.bfloat16, &.{8}, null, 0x1000, 0)); // same bytes & offset, different ndim
        try testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
    }
    {
        var f = base;
        f.set(.x, makeFacts(.bfloat16, &.{ 2, 4 }, &.{ 8, 1 }, 0x1000, 0));
        f.set(.rw, makeFacts(.bfloat16, &.{ 2, 4 }, &.{ 4, 1 }, 0x1000, 0)); // different strides
        try testing.expectError(Error.InvalidShape, validate(&contract, .stride_ok, &f, {}));
    }
    {
        var f = base;
        f.set(.rw, makeFacts(.bfloat16, &.{ 2, 4 }, null, 0x1000, 2)); // partial overlap with x
        try testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
    }
    {
        var f = base;
        f.set(.rw, makeFacts(.bfloat16, &.{ 2, 4 }, null, 0x2000, 0)); // overlaps w (not in_place_with)
        try testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
    }
    {
        var f = base;
        f.set(.wo, base.get(.x).?); // buffer_wo overlaps x -> refused
        try testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
    }
    {
        var f = base;
        f.set(.wo, base.get(.rw).?); // buffer_wo overlaps rw -> refused
        try testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
    }
}

test "op_contract: Rank max bound and 3x3 LayoutCap matrix (row_contiguous, inner_unit, strided)" {
    const Arg = enum(u8) { x = 0 };
    const Route = enum(u8) { rc = 0, iu = 1, st = 2 };
    const dimsFn = struct {
        fn call(f: *const Facts(Arg), _: void) Error!Need(Arg, void) {
            const xf = f.get(.x) orelse return Error.InvalidShape;
            return .{ .dims = {}, .elems = .init(.{ .x = try checkedElemCount(xf) }) };
        }
    }.call;

    const contract: OpContract(Arg, Route, void, void) = comptime .{
        .args = .init(.{
            .x = .{
                .role = .buffer_ro,
                .required = true,
                .rank = Rank.range(2, 3),
                .dtypes = DTypeSet.only(.bfloat16),
                .dtype_as = null,
                .layout = .init(.{ .rc = .row_contiguous, .iu = .inner_unit, .st = .strided }),
                .extent = .exact,
                .in_place_with = null,
            },
        }),
        .dims = dimsFn,
    };

    // Rank bounds: 1 refused (< min), 2 and 3 accepted, 4 refused (> max).
    try testing.expectError(Error.InvalidShape, validate(&contract, .st, &Facts(Arg).init(.{ .x = makeFacts(.bfloat16, &.{4}, null, 0x1000, 0) }), {}));
    _ = try validate(&contract, .rc, &Facts(Arg).init(.{ .x = makeFacts(.bfloat16, &.{ 2, 4 }, null, 0x1000, 0) }), {});
    _ = try validate(&contract, .rc, &Facts(Arg).init(.{ .x = makeFacts(.bfloat16, &.{ 2, 3, 4 }, null, 0x1000, 0) }), {});
    try testing.expectError(Error.InvalidShape, validate(&contract, .st, &Facts(Arg).init(.{ .x = makeFacts(.bfloat16, &.{ 1, 2, 3, 4 }, null, 0x1000, 0) }), {}));

    // Full 3x3 LayoutCap matrix: actual x route cap.
    const f_rc = Facts(Arg).init(.{ .x = makeFacts(.bfloat16, &.{ 2, 4 }, &.{ 4, 1 }, 0x1000, 0) });
    const f_iu = Facts(Arg).init(.{ .x = makeFacts(.bfloat16, &.{ 2, 4 }, &.{ 8, 1 }, 0x1000, 0) });
    const f_st = Facts(Arg).init(.{ .x = makeFacts(.bfloat16, &.{ 2, 4 }, &.{ 8, 2 }, 0x1000, 0) });

    _ = try validate(&contract, .rc, &f_rc, {});
    _ = try validate(&contract, .iu, &f_rc, {});
    _ = try validate(&contract, .st, &f_rc, {});

    try testing.expectError(Error.InvalidShape, validate(&contract, .rc, &f_iu, {}));
    _ = try validate(&contract, .iu, &f_iu, {});
    _ = try validate(&contract, .st, &f_iu, {});

    try testing.expectError(Error.InvalidShape, validate(&contract, .rc, &f_st, {}));
    try testing.expectError(Error.InvalidShape, validate(&contract, .iu, &f_st, {}));
    _ = try validate(&contract, .st, &f_st, {});
}

test "op_contract: validateRuntime enforces presence, dtype, layout, span, alias, and refuses buffer_wo in_place_with" {
    const specs = [_]ArgContract(SingleRoute){
        .{
            .role = .buffer_ro,
            .required = true,
            .rank = Rank.at_least_1,
            .dtypes = DTypeSet.only(.bfloat16),
            .dtype_as = null,
            .layout = .init(.{ .default = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
        .{
            .role = .buffer_wo,
            .required = true,
            .rank = Rank.at_least_1,
            .dtypes = DTypeSet.only(.bfloat16),
            .dtype_as = 0,
            .layout = .init(.{ .default = .row_contiguous }),
            .extent = .exact,
            .in_place_with = null,
        },
    };
    const ok_facts = [_]?ArgFacts{
        makeFacts(.bfloat16, &.{4}, null, 0x1000, 0),
        makeFacts(.bfloat16, &.{4}, null, 0x2000, 0),
    };
    try validateRuntime(&specs, &ok_facts);

    const alias_facts = [_]?ArgFacts{
        makeFacts(.bfloat16, &.{4}, null, 0x1000, 0),
        makeFacts(.bfloat16, &.{4}, null, 0x1000, 0),
    };
    try testing.expectError(Error.InvalidShape, validateRuntime(&specs, &alias_facts));

    // buffer_wo with in_place_with must be refused fail-closed at runtime too.
    var bad_specs = specs;
    bad_specs[1].in_place_with = 0;
    try testing.expectError(Error.InvalidShape, validateRuntime(&bad_specs, &ok_facts));
}
