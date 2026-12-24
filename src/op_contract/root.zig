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
//! - `Validated(Route, Dims)` is returned by `validate` to carry the checked route,
//!   dimensions, and route kernel IDs to the dispatch helper via `v.ticket()`.
//!   `zigcheck` rows `OA-V1-W` and `OA-V1-T*` confine `Validated` witness fields,
//!   `DispatchTicket`, and exemption mints to their declared owners.
//! - `OperandRole.buffer_wo` is a declaration claim (store-only; never loaded).
//!   Consumers must not act on `buffer_wo` until verified against compiled AIR;
//!   until then `.buffer_rw` is the conservative declaration.
//! - Scalar roles (`scalar_u32`, `scalar_i32`, `scalar_f32`, `scalar_u64`)
//!   carry counts, offsets, and indices only — never device addresses.

const std = @import("std");

pub const MAX_DIMS: usize = 8;
pub const MAX_METAL_BUFFERS: usize = 31;
pub const index_limit: u64 = std.math.maxInt(u32);

/// Single owner of custom-kernel writable-input bitmask testing (#875).
/// - `write_in_mask == 0`: strictly read-only inputs (all slots return `false`).
/// - Bit `slot` (`0 <= slot < MAX_METAL_BUFFERS`) selects whether input `slot` may be mutated.
/// - Slots `>= MAX_METAL_BUFFERS` (including bit 31) always return `false` (no sentinel value).
pub inline fn isWriteInputSlot(write_in_mask: u32, slot: usize) bool {
    if (write_in_mask == 0 or slot >= MAX_METAL_BUFFERS) return false;
    return ((write_in_mask >> @as(u5, @intCast(slot))) & 1) != 0;
}

pub const Error = error{
    InvalidShape,
    InvalidDType,
};

pub const DispatchError = error{
    UnvalidatedDispatch,
};

pub const ParseError = error{
    UnknownEnumValue,
};

const KERNEL_ID_SEED: u64 = 0x5153_4b49_4431_0001; // "QSKID1\0\x01"

/// Entry-point prefix reserved for runtime-generated `custom_kernel` MSL functions.
pub const CUSTOM_KERNEL_PREFIX: []const u8 = "qs_ck_";

/// Family-level kernel identifier authorized by `custom_kernel_contract`.
/// Every pipeline compiled from a `"qs_ck_<name>..."` entry point carries `kernelId(CUSTOM_KERNEL_FAMILY_NAME)`.
pub const CUSTOM_KERNEL_FAMILY_NAME: [:0]const u8 = CUSTOM_KERNEL_PREFIX ++ "*";

/// Deterministic non-zero `u64` identifier for a kernel entry-point name.
/// Returns `0` only for an empty name so default-initialized synthetic pipelines (`kernel_id = 0`)
/// never collide with any valid kernel entry point.
pub fn kernelId(name: []const u8) u64 {
    if (name.len == 0) return 0;
    const h = std.hash.Wyhash.hash(KERNEL_ID_SEED, name);
    return if (h == 0) 1 else h;
}

/// Returns the `Pipeline.kernel_id` assigned when compiling entry point `name`.
/// Runtime-generated `custom_kernel` entry points (`"qs_ck_..."`) carry the family ID
/// `kernelId(CUSTOM_KERNEL_FAMILY_NAME)`; all static kernels carry `kernelId(name)`.
pub fn pipelineKernelId(name: []const u8) u64 {
    if (name.len > CUSTOM_KERNEL_PREFIX.len and std.mem.startsWith(u8, name, CUSTOM_KERNEL_PREFIX)) {
        return kernelId(CUSTOM_KERNEL_FAMILY_NAME);
    }
    return kernelId(name);
}

/// Computes a sorted, duplicate-free comptime slice of `u64` kernel IDs for one route.
/// Fails compilation on an empty list, an empty kernel name, a non-family `"qs_ck_..."` name,
/// or duplicate/colliding IDs.
pub fn comptimeKernelIds(comptime names: []const [:0]const u8) []const u64 {
    comptime {
        @setEvalBranchQuota(2_000_000);
        if (names.len == 0) {
            @compileError("OpContract route kernel list must be non-empty");
        }
        var ids: [names.len]u64 = undefined;
        for (names, 0..) |name, i| {
            if (name.len == 0) {
                @compileError("OpContract kernel name must be non-empty");
            }
            if (std.mem.startsWith(u8, name, CUSTOM_KERNEL_PREFIX) and !std.mem.eql(u8, name, CUSTOM_KERNEL_FAMILY_NAME)) {
                @compileError("OpContract custom_kernel routes must authorize CUSTOM_KERNEL_FAMILY_NAME");
            }
            ids[i] = kernelId(name);
        }
        // Insertion sort for comptime binary-search lookup.
        var i: usize = 1;
        while (i < ids.len) : (i += 1) {
            const key = ids[i];
            var j = i;
            while (j > 0 and ids[j - 1] > key) : (j -= 1) {
                ids[j] = ids[j - 1];
            }
            ids[j] = key;
        }
        for (1..ids.len) |k| {
            if (ids[k] == ids[k - 1]) {
                @compileError("OpContract duplicate or colliding kernel id in route kernel list");
            }
        }
        const final_ids = ids;
        return &final_ids;
    }
}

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
        comptime {
            for (std.enums.values(DType)) |dt| {
                std.debug.assert(@backingInt(dt) < 32);
            }
        }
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
        kernels: std.enums.EnumArray(Route, []const [:0]const u8),
        dims: *const fn (f: *const Facts(Arg), s: Scalars) Error!Need(Arg, Dims),
    };
}

const ValidateWitness = struct {
    _route_kernels: []const u64,
};

/// Type-level dispatch authorization token passed to `Encoder.bindPipeline`,
/// `Encoder.launchThreadgroups`, and `Encoder.launchThreads`.
///
/// The single required field has no default value so `.{}` literals fail to compile.
/// `zigcheck` confines the field name (`OA-V1-W`), the type name (`OA-V1-T`), and
/// exemption mints (`OA-V1-TM`, `OA-V1-TR`, `OA-V1-TU`, `OA-V1-W`) to their declared owners.
pub const DispatchTicket = struct {
    dispatch_ticket_kernels: ?[]const u64,
};

/// Result returned by `validate`, carrying the checked route, dims, and route kernel IDs.
/// `_witness` marks validated results; `zigcheck` row `OA-V1-W` confines witness names to
/// `src/op_contract/root.zig`.
pub fn Validated(comptime Route: type, comptime Dims: type) type {
    return struct {
        route: Route,
        dims: Dims,
        _witness: ValidateWitness,

        /// Mints a `DispatchTicket` authorized exclusively for the validated route's kernel list.
        pub fn ticket(self: @This()) DispatchTicket {
            return .{ .dispatch_ticket_kernels = self._witness._route_kernels };
        }
    };
}

/// Verifies `kernel_id` against `ticket`'s authorized sorted kernel-ID slice.
/// Exempt tickets (`null`) pass; validated tickets fail closed with `UnvalidatedDispatch`
/// on `kernel_id == 0` or any kernel outside the validated route's list.
pub fn checkBind(t: DispatchTicket, kernel_id: u64) DispatchError!void {
    const allowed = t.dispatch_ticket_kernels orelse return;
    if (kernel_id == 0) return DispatchError.UnvalidatedDispatch;
    var lo: usize = 0;
    var hi: usize = allowed.len;
    while (lo < hi) {
        const mid = lo + (hi - lo) / 2;
        const v = allowed[mid];
        if (v == kernel_id) return;
        if (v < kernel_id) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return DispatchError.UnvalidatedDispatch;
}

/// Exempt dispatch ticket for `src/mlx_compat/mlx.zig` (confined by `zigcheck` row `OA-V1-TM`).
pub fn mintMlxCompatTicket() DispatchTicket {
    return .{ .dispatch_ticket_kernels = null };
}

/// Exempt dispatch ticket for `src/replay.zig` (replays commands recorded under tickets;
/// confined by `zigcheck` row `OA-V1-TR`).
pub fn mintReplayTicket() DispatchTicket {
    return .{ .dispatch_ticket_kernels = null };
}

/// Exempt dispatch ticket for unit and integration tests only (compile error outside `zig test`;
/// confined by `zigcheck` row `OA-V1-W` in non-test code).
pub fn mintTestTicket() DispatchTicket {
    comptime {
        if (!@import("builtin").is_test) {
            @compileError("op_contract.mintTestTicket is test-only");
        }
    }
    return .{ .dispatch_ticket_kernels = null };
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

/// Shared validated 4D GQA SDPA dimensions (`Q/O [B, HQ, SQ, D]`, `K/V [B, HKV, SK, D]`).
pub const SdpaDims = struct {
    B: u32,
    HQ: u32,
    HKV: u32,
    SQ: u32,
    SK: u32,
    D: u32,
    q_elems: u64,
    k_elems: u64,
};

/// Shared SDPA shape validator: verifies 4D `Q/O [B, HQ, SQ, D]` and `K/V [B, HKV, SK, D]`
/// relations (`HKV > 0`, `HKV` divides `HQ`, matching batch/head/seq/head_dim extents)
/// and checked element counts without wrapping arithmetic.
pub fn sdpaDims(qf: ArgFacts, kf: ArgFacts, vf: ArgFacts, of: ArgFacts) Error!SdpaDims {
    if (qf.ndim != 4 or kf.ndim != 4 or vf.ndim != 4 or of.ndim != 4) return Error.InvalidShape;

    const B = try checkedDimU32(qf.shape[0]);
    const HQ = try checkedDimU32(qf.shape[1]);
    const SQ = try checkedDimU32(qf.shape[2]);
    const D = try checkedDimU32(qf.shape[3]);
    const HKV = try checkedPosDimU32(kf.shape[1]);
    const SK = try checkedDimU32(kf.shape[2]);

    if ((HQ % HKV) != 0) return Error.InvalidShape;
    if (kf.shape[0] != qf.shape[0] or kf.shape[3] != qf.shape[3]) return Error.InvalidShape;
    if (!std.mem.eql(i32, vf.shape[0..4], kf.shape[0..4])) return Error.InvalidShape;
    if (!std.mem.eql(i32, of.shape[0..4], qf.shape[0..4])) return Error.InvalidShape;

    const q_elems = try checkedElemCount(qf);
    const k_elems = try checkedElemCount(kf);

    return .{
        .B = B,
        .HQ = HQ,
        .HKV = HKV,
        .SQ = SQ,
        .SK = SK,
        .D = D,
        .q_elems = q_elems,
        .k_elems = k_elems,
    };
}

/// Shared validated 4D GQA SDPA dimensions allowing asymmetric value head dim
/// (`Q [B, HQ, SQ, D]`, `K [B, HKV, SK, D]`, `V [B, HKV, SK, V_D]`, `O [B, HQ, SQ, V_D]`).
pub const SdpaDimsAsym = struct {
    B: u32,
    HQ: u32,
    HKV: u32,
    SQ: u32,
    SK: u32,
    D: u32,
    V_D: u32,
    q_elems: u64,
    k_elems: u64,
    v_elems: u64,
    o_elems: u64,
};

/// Shared asymmetric SDPA shape validator (`Q [B, HQ, SQ, D]`, `K [B, HKV, SK, D]`,
/// `V [B, HKV, SK, V_D]`, `O [B, HQ, SQ, V_D]`).
pub fn sdpaDimsAsym(qf: ArgFacts, kf: ArgFacts, vf: ArgFacts, of: ArgFacts) Error!SdpaDimsAsym {
    if (qf.ndim != 4 or kf.ndim != 4 or vf.ndim != 4 or of.ndim != 4) return Error.InvalidShape;

    const B = try checkedDimU32(qf.shape[0]);
    const HQ = try checkedDimU32(qf.shape[1]);
    const SQ = try checkedDimU32(qf.shape[2]);
    const D = try checkedPosDimU32(qf.shape[3]);
    const HKV = try checkedPosDimU32(kf.shape[1]);
    const SK = try checkedDimU32(kf.shape[2]);
    const V_D = try checkedPosDimU32(vf.shape[3]);

    if ((HQ % HKV) != 0) return Error.InvalidShape;
    if (kf.shape[0] != qf.shape[0] or kf.shape[3] != qf.shape[3]) return Error.InvalidShape;
    if (vf.shape[0] != kf.shape[0] or vf.shape[1] != kf.shape[1] or vf.shape[2] != kf.shape[2]) return Error.InvalidShape;
    if (of.shape[0] != qf.shape[0] or of.shape[1] != qf.shape[1] or of.shape[2] != qf.shape[2] or of.shape[3] != vf.shape[3]) return Error.InvalidShape;

    const q_elems = try checkedElemCount(qf);
    const k_elems = try checkedElemCount(kf);
    const v_elems = try checkedElemCount(vf);
    const o_elems = try checkedElemCount(of);

    return .{
        .B = B,
        .HQ = HQ,
        .HKV = HKV,
        .SQ = SQ,
        .SK = SK,
        .D = D,
        .V_D = V_D,
        .q_elems = q_elems,
        .k_elems = k_elems,
        .v_elems = v_elems,
        .o_elems = o_elems,
    };
}

/// True iff `f.byte_offset` is a multiple of `alignment` (`alignment > 0`).
pub fn isByteOffsetAligned(f: ArgFacts, alignment: usize) bool {
    if (alignment == 0) return false;
    return (f.byte_offset % alignment) == 0;
}

/// Returns the tensor's starting byte offset inside its backing buffer.
pub fn byteOffset(f: ArgFacts) usize {
    return f.byte_offset;
}

/// Verifies that a raw-stride batched 2D kernel access (`b * batch_stride + r * ld + c`
/// for `0 <= b < batch`, `0 <= r < rows`, `0 <= c < cols`) stays within `computeSpan(f)`.
pub fn checkStridedAccess(
    f: ArgFacts,
    batch: u32,
    rows: u32,
    cols: u32,
    ld: u32,
    batch_stride: i64,
) Error!void {
    if (batch == 0 or rows == 0 or cols == 0) return;
    const span = try computeSpan(f);
    if (span.elems == 0) return Error.InvalidShape;
    const b_m1: i128 = @as(i128, batch) - 1;
    const b_delta: i128 = b_m1 * @as(i128, batch_stride);
    const min_b: i128 = if (b_delta < 0) b_delta else 0;
    const max_b: i128 = if (b_delta > 0) b_delta else 0;
    const max_rc: i128 = (@as(i128, rows) - 1) * @as(i128, ld) + (@as(i128, cols) - 1);
    const elem_bytes: i128 = @intCast(f.dtype.byteSize());
    const base: i128 = @intCast(f.byte_offset);
    const acc_lo: i128 = base + min_b * elem_bytes;
    const acc_hi: i128 = base + (max_b + max_rc + 1) * elem_bytes;
    if (acc_lo < @as(i128, span.byte_lo) or acc_hi > @as(i128, span.byte_hi)) {
        return Error.InvalidShape;
    }
}

/// Checked element count (`<= max_elems`), failing closed on negative dims or `u64` overflow.
/// Individual dimensions are statically bounded to `i32` by `ArgFacts.shape` (matching 32-bit
/// `const constant int*` kernel shape buffers).
pub fn checkedElemCountWithLimit(f: ArgFacts, max_elems: u64) Error!u64 {
    comptime std.debug.assert(@TypeOf(f.shape[0]) == i32);
    if (f.ndim > MAX_DIMS) return Error.InvalidShape;
    for (0..f.ndim) |i| {
        if (f.shape[i] < 0) return Error.InvalidShape;
    }
    var elems: u64 = 1;
    for (0..f.ndim) |i| {
        elems = std.math.mul(u64, elems, @intCast(f.shape[i])) catch return Error.InvalidShape;
    }
    if (elems > max_elems) return Error.InvalidShape;
    return elems;
}

/// Checked element count (`<= index_limit`), failing closed on negative dims or overflow.
pub fn checkedElemCount(f: ArgFacts) Error!u64 {
    return checkedElemCountWithLimit(f, index_limit);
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
        }
        expected = std.math.mul(i64, expected, @as(i64, f.shape[i])) catch return Error.InvalidShape;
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

/// Computes checked element count (`<= max_elems`) and strided byte span `[byte_lo, byte_hi)`.
/// Refuses negative dimensions, element count overflow or `> max_elems`, negative span low end,
/// and byte offset overflow past `maxInt(u64)`.
pub fn computeSpanWithLimit(f: ArgFacts, max_elems: u64) Error!Span {
    const elems = try checkedElemCountWithLimit(f, max_elems);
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

/// Computes checked element count (`<= index_limit`) and strided byte span `[byte_lo, byte_hi)`.
/// Refuses negative dimensions, element count overflow or `> index_limit`, negative span low end,
/// and byte offset overflow past `maxInt(u64)`.
pub fn computeSpan(f: ArgFacts) Error!Span {
    return computeSpanWithLimit(f, index_limit);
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
    @setEvalBranchQuota(2_000_000);
    const Contract = @typeInfo(@TypeOf(contract_ptr)).pointer.child;
    const Arg = Contract.ArgType;
    const Route = Contract.RouteType;
    const arg_vals = std.enums.values(Arg);
    const route_vals = std.enums.values(Route);
    const contract = contract_ptr.*;

    if (arg_vals.len > 255) @compileError("OpContract supports at most 255 arguments");
    if (route_vals.len == 0) @compileError("OpContract Route enum must have at least one route");

    inline for (route_vals) |r| {
        _ = comptimeKernelIds(contract.kernels.get(r));
    }

    inline for (arg_vals, 0..) |arg, i| {
        if (@backingInt(arg) != i) {
            @compileError("OpContract Arg enum values must be contiguous 0..N-1");
        }
    }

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

/// Validates all arguments against `contract_ptr` for `route`, enforcing the default 32-bit
/// `index_limit` element bound, returning `Validated(Route, Dims)`.
pub fn validate(
    comptime contract_ptr: anytype,
    route: @typeInfo(@TypeOf(contract_ptr)).pointer.child.RouteType,
    facts: *const Facts(@typeInfo(@TypeOf(contract_ptr)).pointer.child.ArgType),
    scalars: @typeInfo(@TypeOf(contract_ptr)).pointer.child.ScalarsType,
) Error!Validated(
    @typeInfo(@TypeOf(contract_ptr)).pointer.child.RouteType,
    @typeInfo(@TypeOf(contract_ptr)).pointer.child.DimsType,
) {
    return validateWithLimit(contract_ptr, route, facts, scalars, index_limit);
}

/// Validates all arguments against `contract_ptr` for `route` with an explicit element-count
/// ceiling `max_elems` (for kernels proven to use 64-bit indexing such as `init_reduce` and
/// `all_reduce` / `*_large_*`).
pub fn validateWithLimit(
    comptime contract_ptr: anytype,
    route: @typeInfo(@TypeOf(contract_ptr)).pointer.child.RouteType,
    facts: *const Facts(@typeInfo(@TypeOf(contract_ptr)).pointer.child.ArgType),
    scalars: @typeInfo(@TypeOf(contract_ptr)).pointer.child.ScalarsType,
    max_elems: u64,
) Error!Validated(
    @typeInfo(@TypeOf(contract_ptr)).pointer.child.RouteType,
    @typeInfo(@TypeOf(contract_ptr)).pointer.child.DimsType,
) {
    comptime assertValidDecl(contract_ptr);

    const Contract = @typeInfo(@TypeOf(contract_ptr)).pointer.child;
    const Arg = Contract.ArgType;
    const Route = Contract.RouteType;
    const arg_vals = std.enums.values(Arg);
    const n_args = arg_vals.len;
    const contract = contract_ptr.*;

    const route_kernel_ids: std.enums.EnumArray(Route, []const u64) = comptime blk: {
        @setEvalBranchQuota(2_000_000);
        var arr: std.enums.EnumArray(Route, []const u64) = undefined;
        for (std.enums.values(Route)) |r| {
            arr.set(r, comptimeKernelIds(contract.kernels.get(r)));
        }
        break :blk arr;
    };

    // Step 1: Arity and presence.
    inline for (arg_vals) |arg| {
        const spec = contract.args.get(arg);
        const maybe_f = facts.get(arg);
        if (maybe_f == null and spec.required) {
            return Error.InvalidShape;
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

    // Step 4: Checked element count (`<= max_elems`) and strided byte span (`byte_lo >= 0`).
    var spans: [n_args]?Span = @splat(null);
    inline for (arg_vals, 0..) |arg, i| {
        if (facts.get(arg)) |f| {
            spans[i] = try computeSpanWithLimit(f, max_elems);
        }
    }

    // Step 5: Op-specific shape relations and element-count needs.
    const need = try contract.dims(facts, scalars);

    // Step 6: Extent (`exact` or `at_least`).
    inline for (arg_vals, 0..) |arg, i| {
        if (spans[i]) |sp| {
            const spec = contract.args.get(arg);
            const req = need.elems.get(arg);
            if (req > max_elems) return Error.InvalidShape;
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
        ._witness = .{ ._route_kernels = route_kernel_ids.get(route) },
    };
}

// ── Unit Tests ───────────────────────────────────────────────────────────────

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
    try std.testing.expectEqual(@as(u8, 0), @backingInt(OperandRole.none));
    try std.testing.expectEqual(@as(u8, 1), @backingInt(OperandRole.buffer_ro));
    try std.testing.expectEqual(@as(u8, 2), @backingInt(OperandRole.buffer_rw));
    try std.testing.expectEqual(@as(u8, 3), @backingInt(OperandRole.scalar_u32));
    try std.testing.expectEqual(@as(u8, 4), @backingInt(OperandRole.scalar_i32));
    try std.testing.expectEqual(@as(u8, 5), @backingInt(OperandRole.scalar_f32));
    try std.testing.expectEqual(@as(u8, 6), @backingInt(OperandRole.scalar_u64));
    try std.testing.expectEqual(@as(u8, 7), @backingInt(OperandRole.buffer_wo));

    try std.testing.expect(OperandRole.buffer_ro.isBuffer());
    try std.testing.expect(!OperandRole.buffer_ro.isWritten());
    try std.testing.expect(OperandRole.buffer_rw.isBuffer());
    try std.testing.expect(OperandRole.buffer_rw.isWritten());
    try std.testing.expect(OperandRole.buffer_wo.isBuffer());
    try std.testing.expect(OperandRole.buffer_wo.isWritten());
    try std.testing.expect(!OperandRole.scalar_u64.isBuffer());
    try std.testing.expect(OperandRole.scalar_u64.isScalar());

    try std.testing.expectEqual(OperandRole.buffer_wo, try OperandRole.fromInt(7));
    try std.testing.expectError(ParseError.UnknownEnumValue, OperandRole.fromInt(8));
    try std.testing.expectEqual(DType.bfloat16, try DType.fromInt(11));
    try std.testing.expectError(ParseError.UnknownEnumValue, DType.fromInt(12));
    try std.testing.expectEqual(Layout.strided, try Layout.fromInt(2));
    try std.testing.expectError(ParseError.UnknownEnumValue, Layout.fromInt(3));
    try std.testing.expectEqual(Extent.at_least, try Extent.fromInt(1));
    try std.testing.expectError(ParseError.UnknownEnumValue, Extent.fromInt(2));

    const bf = DTypeSet.only(.bfloat16);
    try std.testing.expect(bf.contains(.bfloat16));
    try std.testing.expect(!bf.contains(.float32));
    try std.testing.expect(!bf.isEmpty());
    try std.testing.expectEqual(bf, try DTypeSet.fromMask(bf.mask));
    try std.testing.expectError(ParseError.UnknownEnumValue, DTypeSet.fromMask(@as(u32, 1) << 12));

    // Pin byteSize and mslName across all 12 canonical DType variants.
    try std.testing.expectEqual(@as(usize, 1), DType.bool_.byteSize());
    try std.testing.expectEqual(@as(usize, 1), DType.uint8.byteSize());
    try std.testing.expectEqual(@as(usize, 2), DType.uint16.byteSize());
    try std.testing.expectEqual(@as(usize, 4), DType.uint32.byteSize());
    try std.testing.expectEqual(@as(usize, 8), DType.uint64.byteSize());
    try std.testing.expectEqual(@as(usize, 1), DType.int8.byteSize());
    try std.testing.expectEqual(@as(usize, 2), DType.int16.byteSize());
    try std.testing.expectEqual(@as(usize, 4), DType.int32.byteSize());
    try std.testing.expectEqual(@as(usize, 8), DType.int64.byteSize());
    try std.testing.expectEqual(@as(usize, 2), DType.float16.byteSize());
    try std.testing.expectEqual(@as(usize, 4), DType.float32.byteSize());
    try std.testing.expectEqual(@as(usize, 2), DType.bfloat16.byteSize());
    try std.testing.expectEqualStrings("bfloat16_t", DType.bfloat16.mslName());
    try std.testing.expectEqualStrings("half", DType.float16.mslName());
    try std.testing.expectEqualStrings("float", DType.float32.mslName());
}

test "op_contract: layoutOf, computeSpan, negative strides, overflow, and overlaps" {
    // Row-contiguous, inner-unit, strided classification.
    const rc = makeFacts(.bfloat16, &.{ 4, 8 }, null, 0x1000, 0);
    try std.testing.expectEqual(Layout.row_contiguous, try layoutOf(rc));
    try std.testing.expect(Layout.row_contiguous.satisfies(.row_contiguous));
    try std.testing.expect(Layout.row_contiguous.satisfies(.inner_unit));
    try std.testing.expect(Layout.row_contiguous.satisfies(.strided));

    const iu = makeFacts(.bfloat16, &.{ 4, 8 }, &.{ 16, 1 }, 0x1000, 0);
    try std.testing.expectEqual(Layout.inner_unit, try layoutOf(iu));
    try std.testing.expect(!Layout.inner_unit.satisfies(.row_contiguous));
    try std.testing.expect(Layout.inner_unit.satisfies(.inner_unit));
    try std.testing.expect(Layout.inner_unit.satisfies(.strided));

    const st = makeFacts(.bfloat16, &.{ 4, 8 }, &.{ 16, 2 }, 0x1000, 0);
    try std.testing.expectEqual(Layout.strided, try layoutOf(st));
    try std.testing.expect(!Layout.strided.satisfies(.inner_unit));
    try std.testing.expect(Layout.strided.satisfies(.strided));

    // Negative outer stride is not inner_unit.
    const neg_outer = makeFacts(.bfloat16, &.{ 4, 8 }, &.{ -8, 1 }, 0x1000, 64);
    try std.testing.expectEqual(Layout.strided, try layoutOf(neg_outer));

    // Shape-1 dimensions ignore arbitrary odd strides for row_contiguous classification.
    const unit_mid = makeFacts(.bfloat16, &.{ 2, 1, 4 }, &.{ 4, 999, 1 }, 0x1000, 0);
    try std.testing.expectEqual(Layout.row_contiguous, try layoutOf(unit_mid));
    const unit_outer = makeFacts(.bfloat16, &.{ 1, 4 }, &.{ 77, 1 }, 0x1000, 0);
    try std.testing.expectEqual(Layout.row_contiguous, try layoutOf(unit_outer));
    const unit_inner = makeFacts(.bfloat16, &.{ 4, 1 }, &.{ 1, 55 }, 0x1000, 0);
    try std.testing.expectEqual(Layout.row_contiguous, try layoutOf(unit_inner));

    // Shape product overflowing i64 must be refused (kills wrapping *%= mutant where 2^90 wraps to 0).
    const i64_overflow_wrap_match = makeFacts(
        .bfloat16,
        &.{ 2, 1 << 30, 1 << 30, 1 << 30 },
        &.{ 0, @as(i64, 1) << 60, @as(i64, 1) << 30, 1 },
        0x1000,
        0,
    );
    try std.testing.expectError(Error.InvalidShape, layoutOf(i64_overflow_wrap_match));
    const i64_overflow_strided = makeFacts(
        .bfloat16,
        &.{ 1 << 30, 1 << 30, 1 << 30 },
        &.{ 99, 7, 1 },
        0x1000,
        0,
    );
    try std.testing.expectError(Error.InvalidShape, layoutOf(i64_overflow_strided));

    // Verify every DType enum tag stays < 32 and maps to a unique power-of-two bit.
    var seen_bits: u32 = 0;
    for (std.enums.values(DType)) |dt| {
        try std.testing.expect(@backingInt(dt) < 32);
        const b = dt.bit();
        try std.testing.expectEqual(@as(u32, 1) << @as(u5, @intCast(@backingInt(dt))), b);
        try std.testing.expectEqual(@as(u32, 0), seen_bits & b);
        seen_bits |= b;
    }

    // Negative dim and ndim > MAX_DIMS fail closed.
    try std.testing.expectError(Error.InvalidShape, layoutOf(makeFacts(.bfloat16, &.{ 4, -1 }, null, 0x1000, 0)));
    var bad_ndim = rc;
    bad_ndim.ndim = MAX_DIMS + 1;
    try std.testing.expectError(Error.InvalidShape, layoutOf(bad_ndim));
    try std.testing.expectError(Error.InvalidShape, computeSpan(bad_ndim));

    // Span checks: normal, strided, flipped negative stride, underflow < 0, overflow > maxInt(u64), elems > index_limit.
    const sp_rc = try computeSpan(rc);
    try std.testing.expectEqual(@as(u64, 32), sp_rc.elems);
    try std.testing.expectEqual(@as(u64, 0), sp_rc.byte_lo);
    try std.testing.expectEqual(@as(u64, 64), sp_rc.byte_hi);

    const flipped_ok = makeFacts(.bfloat16, &.{4}, &.{-1}, 0x1000, 6);
    const sp_flip = try computeSpan(flipped_ok);
    try std.testing.expectEqual(@as(u64, 0), sp_flip.byte_lo);
    try std.testing.expectEqual(@as(u64, 8), sp_flip.byte_hi);

    const flipped_underflow = makeFacts(.bfloat16, &.{4}, &.{-1}, 0x1000, 4);
    try std.testing.expectError(Error.InvalidShape, computeSpan(flipped_underflow));

    const huge_offset = makeFacts(.bfloat16, &.{2}, &.{std.math.maxInt(i64)}, 0x1000, std.math.maxInt(u64) - 2);
    try std.testing.expectError(Error.InvalidShape, computeSpan(huge_offset));

    const over_limit = makeFacts(.uint8, &.{ 65536, 65536 }, null, 0x1000, 0);
    try std.testing.expectError(Error.InvalidShape, computeSpan(over_limit));

    // Conservative strided overlap: interleaved views on one buffer overlap; disjoint slices do not.
    const col0 = makeFacts(.bfloat16, &.{4}, &.{2}, 0x1000, 0); // [0, 14)
    const col1 = makeFacts(.bfloat16, &.{4}, &.{2}, 0x1000, 2); // [2, 16)
    const disjoint = makeFacts(.bfloat16, &.{4}, &.{2}, 0x1000, 14); // [14, 28)
    const other_buf = makeFacts(.bfloat16, &.{4}, &.{2}, 0x2000, 0);
    try std.testing.expect(try overlaps(col0, col1));
    try std.testing.expect(!try overlaps(col0, disjoint));
    try std.testing.expect(!try overlaps(col0, other_buf));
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
        .kernels = .init(.{
            .contig_only = &.{"k_contig"},
            .stride_ok = &.{ "k_stride_a", "k_stride_b", "k_stride_c" },
        }),
        .dims = dimsFn,
    };

    const base: Facts(Arg) = .init(.{
        .x = makeFacts(.bfloat16, &.{ 2, 4 }, null, 0x1000, 0),
        .w = makeFacts(.bfloat16, &.{4}, null, 0x2000, 0),
        .rw = makeFacts(.bfloat16, &.{ 2, 4 }, null, 0x3000, 0),
        .wo = makeFacts(.bfloat16, &.{ 2, 4 }, null, 0x4000, 0),
    });

    // Happy path returns checked route, dims, and a ticket authorizing only that route's kernels.
    const ok = try validate(&contract, .contig_only, &base, {});
    try std.testing.expectEqual(Route.contig_only, ok.route);
    try std.testing.expectEqual(@as(u32, 4), ok.dims.n);
    try checkBind(ok.ticket(), kernelId("k_contig"));
    try std.testing.expectError(DispatchError.UnvalidatedDispatch, checkBind(ok.ticket(), kernelId("k_stride_a")));
    try std.testing.expectError(DispatchError.UnvalidatedDispatch, checkBind(ok.ticket(), 0));

    // Step 1: missing required arg fails; missing optional w succeeds.
    {
        var f = base;
        f.set(.wo, null);
        try std.testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
    }
    {
        var f = base;
        f.set(.x, null);
        try std.testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
    }
    {
        var f = base;
        f.set(.w, null);
        _ = try validate(&contract, .contig_only, &f, {});
    }

    // Step 2: all args share one dtype outside DTypeSet (dtype_as passes; only DTypeSet catches it).
    {
        const all_i32: Facts(Arg) = .init(.{
            .x = makeFacts(.int32, &.{ 2, 4 }, null, 0x1000, 0),
            .w = makeFacts(.int32, &.{4}, null, 0x2000, 0),
            .rw = makeFacts(.int32, &.{ 2, 4 }, null, 0x3000, 0),
            .wo = makeFacts(.int32, &.{ 2, 4 }, null, 0x4000, 0),
        });
        try std.testing.expectError(Error.InvalidDType, validate(&contract, .contig_only, &all_i32, {}));
    }
    // Step 2 precedence: wrong dtype + bad rank must return InvalidDType (not InvalidShape).
    {
        var f = base;
        f.set(.x, makeFacts(.int32, &.{}, null, 0x1000, 0));
        try std.testing.expectError(Error.InvalidDType, validate(&contract, .contig_only, &f, {}));
    }
    // dtype_as mismatch returns InvalidDType.
    {
        var f = base;
        f.set(.w, makeFacts(.float32, &.{4}, null, 0x2000, 0));
        try std.testing.expectError(Error.InvalidDType, validate(&contract, .contig_only, &f, {}));
    }

    // Step 3: per-route LayoutCap refuses strided x on contig_only, accepts on stride_ok.
    {
        var f = base;
        f.set(.x, makeFacts(.bfloat16, &.{ 2, 4 }, &.{ 8, 2 }, 0x1000, 0));
        try std.testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
        const ok_s = try validate(&contract, .stride_ok, &f, {});
        try std.testing.expectEqual(Route.stride_ok, ok_s.route);
    }

    // Step 6: at_least refuses short, accepts larger; exact refuses both short and larger.
    {
        var f = base;
        f.set(.w, makeFacts(.bfloat16, &.{3}, null, 0x2000, 0));
        try std.testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
        f.set(.w, makeFacts(.bfloat16, &.{6}, null, 0x2000, 0));
        _ = try validate(&contract, .contig_only, &f, {});
    }
    {
        var f = base;
        f.set(.wo, makeFacts(.bfloat16, &.{ 2, 5 }, null, 0x4000, 0));
        try std.testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
        f.set(.wo, makeFacts(.bfloat16, &.{ 2, 3 }, null, 0x4000, 0));
        try std.testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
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
        try std.testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
    }
    {
        var f = base;
        f.set(.rw, makeFacts(.bfloat16, &.{8}, null, 0x1000, 0)); // same bytes & offset, different ndim
        try std.testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
    }
    {
        var f = base;
        f.set(.x, makeFacts(.bfloat16, &.{ 2, 4 }, &.{ 8, 1 }, 0x1000, 0));
        f.set(.rw, makeFacts(.bfloat16, &.{ 2, 4 }, &.{ 4, 1 }, 0x1000, 0)); // different strides
        try std.testing.expectError(Error.InvalidShape, validate(&contract, .stride_ok, &f, {}));
    }
    {
        var f = base;
        f.set(.rw, makeFacts(.bfloat16, &.{ 2, 4 }, null, 0x1000, 2)); // partial overlap with x
        try std.testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
    }
    {
        var f = base;
        f.set(.rw, makeFacts(.bfloat16, &.{ 2, 4 }, null, 0x2000, 0)); // overlaps w (not in_place_with)
        try std.testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
    }
    {
        var f = base;
        f.set(.wo, base.get(.x).?); // buffer_wo overlaps x -> refused
        try std.testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
    }
    {
        var f = base;
        f.set(.wo, base.get(.rw).?); // buffer_wo overlaps rw -> refused
        try std.testing.expectError(Error.InvalidShape, validate(&contract, .contig_only, &f, {}));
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
        .kernels = .init(.{
            .rc = &.{"k_rc"},
            .iu = &.{"k_iu"},
            .st = &.{"k_st"},
        }),
        .dims = dimsFn,
    };

    // Rank bounds: 1 refused (< min), 2 and 3 accepted, 4 refused (> max).
    try std.testing.expectError(Error.InvalidShape, validate(&contract, .st, &Facts(Arg).init(.{ .x = makeFacts(.bfloat16, &.{4}, null, 0x1000, 0) }), {}));
    _ = try validate(&contract, .rc, &Facts(Arg).init(.{ .x = makeFacts(.bfloat16, &.{ 2, 4 }, null, 0x1000, 0) }), {});
    _ = try validate(&contract, .rc, &Facts(Arg).init(.{ .x = makeFacts(.bfloat16, &.{ 2, 3, 4 }, null, 0x1000, 0) }), {});
    try std.testing.expectError(Error.InvalidShape, validate(&contract, .st, &Facts(Arg).init(.{ .x = makeFacts(.bfloat16, &.{ 1, 2, 3, 4 }, null, 0x1000, 0) }), {}));

    // Full 3x3 LayoutCap matrix: actual x route cap.
    const f_rc = Facts(Arg).init(.{ .x = makeFacts(.bfloat16, &.{ 2, 4 }, &.{ 4, 1 }, 0x1000, 0) });
    const f_iu = Facts(Arg).init(.{ .x = makeFacts(.bfloat16, &.{ 2, 4 }, &.{ 8, 1 }, 0x1000, 0) });
    const f_st = Facts(Arg).init(.{ .x = makeFacts(.bfloat16, &.{ 2, 4 }, &.{ 8, 2 }, 0x1000, 0) });

    _ = try validate(&contract, .rc, &f_rc, {});
    _ = try validate(&contract, .iu, &f_rc, {});
    _ = try validate(&contract, .st, &f_rc, {});

    try std.testing.expectError(Error.InvalidShape, validate(&contract, .rc, &f_iu, {}));
    _ = try validate(&contract, .iu, &f_iu, {});
    _ = try validate(&contract, .st, &f_iu, {});

    try std.testing.expectError(Error.InvalidShape, validate(&contract, .rc, &f_st, {}));
    try std.testing.expectError(Error.InvalidShape, validate(&contract, .iu, &f_st, {}));
    _ = try validate(&contract, .st, &f_st, {});
}

test "op_contract: kernelId, comptimeKernelIds sorting, checkBind binary search, and mints" {
    try std.testing.expectEqual(@as(u64, 0), kernelId(""));
    try std.testing.expect(kernelId("k_alpha") != 0);
    try std.testing.expect(kernelId("k_alpha") != kernelId("k_beta"));

    // Multi-kernel route (simulating GEMM 10-variant list): sorted ascending and every member passes.
    const names = [_][:0]const u8{
        "gemm_v7", "gemm_v0", "gemm_v3", "gemm_v9", "gemm_v1",
        "gemm_v5", "gemm_v2", "gemm_v8", "gemm_v4", "gemm_v6",
    };
    const ids = comptime comptimeKernelIds(&names);
    try std.testing.expectEqual(names.len, ids.len);
    for (1..ids.len) |i| {
        try std.testing.expect(ids[i - 1] < ids[i]);
    }
    const t: DispatchTicket = .{ .dispatch_ticket_kernels = ids };
    for (names) |name| {
        try checkBind(t, kernelId(name));
    }
    try std.testing.expectError(DispatchError.UnvalidatedDispatch, checkBind(t, 0));
    try std.testing.expectError(DispatchError.UnvalidatedDispatch, checkBind(t, kernelId("gemm_unlisted")));
    try std.testing.expectError(DispatchError.UnvalidatedDispatch, checkBind(t, ids[0] - 1));
    try std.testing.expectError(DispatchError.UnvalidatedDispatch, checkBind(t, ids[ids.len - 1] + 1));

    // Empty slice in ticket fails closed.
    const empty_t: DispatchTicket = .{ .dispatch_ticket_kernels = &.{} };
    try std.testing.expectError(DispatchError.UnvalidatedDispatch, checkBind(empty_t, kernelId("gemm_v0")));

    // Exempt mints accept any kernel ID (including 0 for synthetic pipelines).
    try checkBind(mintTestTicket(), kernelId("any_kernel"));
    try checkBind(mintTestTicket(), 0);
    try checkBind(mintMlxCompatTicket(), kernelId("mlx_k"));
    try checkBind(mintReplayTicket(), kernelId("replay_k"));

    // Family-level pipelineKernelId maps runtime-generated `qs_ck_*` names to CUSTOM_KERNEL_FAMILY_NAME,
    // leaving static names, bare `qs_ck_`, and empty names distinct.
    const ck_family = kernelId(CUSTOM_KERNEL_FAMILY_NAME);
    try std.testing.expect(ck_family != 0);
    try std.testing.expectEqual(ck_family, pipelineKernelId("qs_ck_demo_float_float"));
    try std.testing.expectEqual(ck_family, pipelineKernelId("qs_ck_a"));
    try std.testing.expect(pipelineKernelId("qs_ck_") != ck_family);
    try std.testing.expectEqual(kernelId("qs_llm_rmsnorm_residual_bf16"), pipelineKernelId("qs_llm_rmsnorm_residual_bf16"));
    try std.testing.expectEqual(@as(u64, 0), pipelineKernelId(""));

    // isByteOffsetAligned checks byte_offset divisibility without caller binops on byte_offset.
    try std.testing.expect(isByteOffsetAligned(makeFacts(.bfloat16, &.{4}, null, 0x1000, 0), 2));
    try std.testing.expect(isByteOffsetAligned(makeFacts(.bfloat16, &.{4}, null, 0x1000, 6), 2));
    try std.testing.expect(!isByteOffsetAligned(makeFacts(.bfloat16, &.{4}, null, 0x1000, 3), 2));
    try std.testing.expect(!isByteOffsetAligned(makeFacts(.bfloat16, &.{4}, null, 0x1000, 0), 0));
}

test "op_contract: sdpaDims enforces 4D GQA shape relations and checked element counts" {
    const q = makeFacts(.bfloat16, &.{ 2, 8, 4, 64 }, null, 0x1000, 0);
    const k = makeFacts(.bfloat16, &.{ 2, 2, 16, 64 }, null, 0x2000, 0);
    const v = makeFacts(.bfloat16, &.{ 2, 2, 16, 64 }, null, 0x3000, 0);
    const o = makeFacts(.bfloat16, &.{ 2, 8, 4, 64 }, null, 0x4000, 0);

    const sd = try sdpaDims(q, k, v, o);
    try std.testing.expectEqual(@as(u32, 2), sd.B);
    try std.testing.expectEqual(@as(u32, 8), sd.HQ);
    try std.testing.expectEqual(@as(u32, 2), sd.HKV);
    try std.testing.expectEqual(@as(u32, 4), sd.SQ);
    try std.testing.expectEqual(@as(u32, 16), sd.SK);
    try std.testing.expectEqual(@as(u32, 64), sd.D);
    try std.testing.expectEqual(@as(u64, 2 * 8 * 4 * 64), sd.q_elems);
    try std.testing.expectEqual(@as(u64, 2 * 2 * 16 * 64), sd.k_elems);

    // HKV == 0 or HKV does not divide HQ -> InvalidShape.
    try std.testing.expectError(Error.InvalidShape, sdpaDims(q, makeFacts(.bfloat16, &.{ 2, 0, 16, 64 }, null, 0x2000, 0), makeFacts(.bfloat16, &.{ 2, 0, 16, 64 }, null, 0x3000, 0), o));
    try std.testing.expectError(Error.InvalidShape, sdpaDims(q, makeFacts(.bfloat16, &.{ 2, 3, 16, 64 }, null, 0x2000, 0), makeFacts(.bfloat16, &.{ 2, 3, 16, 64 }, null, 0x3000, 0), o));

    // Single-clause k/v/o mismatches -> InvalidShape.
    try std.testing.expectError(Error.InvalidShape, sdpaDims(q, makeFacts(.bfloat16, &.{ 3, 2, 16, 64 }, null, 0x2000, 0), v, o));
    try std.testing.expectError(Error.InvalidShape, sdpaDims(q, makeFacts(.bfloat16, &.{ 2, 2, 16, 32 }, null, 0x2000, 0), v, o));
    try std.testing.expectError(Error.InvalidShape, sdpaDims(q, k, makeFacts(.bfloat16, &.{ 3, 2, 16, 64 }, null, 0x3000, 0), o));
    try std.testing.expectError(Error.InvalidShape, sdpaDims(q, k, makeFacts(.bfloat16, &.{ 2, 4, 16, 64 }, null, 0x3000, 0), o));
    try std.testing.expectError(Error.InvalidShape, sdpaDims(q, k, makeFacts(.bfloat16, &.{ 2, 2, 8, 64 }, null, 0x3000, 0), o));
    try std.testing.expectError(Error.InvalidShape, sdpaDims(q, k, makeFacts(.bfloat16, &.{ 2, 2, 16, 32 }, null, 0x3000, 0), o));
    try std.testing.expectError(Error.InvalidShape, sdpaDims(q, k, v, makeFacts(.bfloat16, &.{ 3, 8, 4, 64 }, null, 0x4000, 0)));
    try std.testing.expectError(Error.InvalidShape, sdpaDims(q, k, v, makeFacts(.bfloat16, &.{ 2, 4, 4, 64 }, null, 0x4000, 0)));
    try std.testing.expectError(Error.InvalidShape, sdpaDims(q, k, v, makeFacts(.bfloat16, &.{ 2, 8, 2, 64 }, null, 0x4000, 0)));
    try std.testing.expectError(Error.InvalidShape, sdpaDims(q, k, v, makeFacts(.bfloat16, &.{ 2, 8, 4, 32 }, null, 0x4000, 0)));

    // Rank != 4 -> InvalidShape.
    try std.testing.expectError(Error.InvalidShape, sdpaDims(makeFacts(.bfloat16, &.{ 8, 4, 64 }, null, 0x1000, 0), k, v, o));
}

test "op_contract: validateWithLimit allows 64-bit indexed contracts > maxInt(u32) while validate rejects" {
    const Arg = enum { out };
    const Route = enum { stock };
    const Elems = struct { n: u64 };
    const dimsFn = struct {
        fn f(_: *const Facts(Arg), s: Elems) Error!Need(Arg, Elems) {
            return .{ .dims = s, .elems = .init(.{ .out = s.n }) };
        }
    }.f;
    const contract = comptime OpContract(Arg, Route, Elems, Elems){
        .args = .init(.{
            .out = .{
                .role = .buffer_wo,
                .required = true,
                .rank = Rank.any,
                .dtypes = DTypeSet.only(.bool_),
                .dtype_as = null,
                .layout = .init(.{ .stock = .row_contiguous }),
                .extent = .exact,
                .in_place_with = null,
            },
        }),
        .kernels = .init(.{ .stock = &.{"init_reduce_and_bool"} }),
        .dims = dimsFn,
    };
    const big_n: u64 = 4 * (@as(u64, 1) << 30); // (4, 2^30) bool
    const facts: Facts(Arg) = .init(.{
        .out = makeFacts(.bool_, &.{ 4, 1 << 30 }, null, 0x1000, 0),
    });
    _ = try validateWithLimit(&contract, .stock, &facts, .{ .n = big_n }, std.math.maxInt(i64));
    try std.testing.expectError(Error.InvalidShape, validate(&contract, .stock, &facts, .{ .n = big_n }));
}
