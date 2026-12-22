//! Core types for Quicksilver: DType, Tensor descriptors, zero-copy views, and BF16 helpers.

const std = @import("std");
const qf = @import("quickformats");
const op_contract = @import("op_contract");
const config = @import("config.zig");
const hold_mod = @import("lifecycle/hold.zig");
pub const Hold = hold_mod.Hold;

pub const MAX_DIMS: usize = op_contract.MAX_DIMS;
// Single owner is `op_contract.MAX_METAL_BUFFERS`; pinned against `qs_metal_c.QS_METAL_{MAX_BUFFERS,MIN_BUFFER_LEN,MAX_INLINE_BYTES}` by comptime assert in `src/backend/metal.zig`.
pub const MAX_METAL_BUFFERS: u32 = @intCast(op_contract.MAX_METAL_BUFFERS);
pub const MIN_METAL_BUFFER_LEN: usize = 16;
pub const DEFAULT_MAX_THREADGROUP_THREADS: u32 = 1024;
pub const MAX_INLINE_BYTES: usize = 4096;
pub const APPLE_PAGE_SIZE: usize = 16384;

pub const Error = error{
    NoMetalDevice,
    DeviceInfoFailed,
    QueueCreateFailed,
    BufferAllocFailed,
    BufferWrapFailed,
    PipelineCompileFailed,
    SharedEventCreateFailed,
    CommandBufferBeginFailed,
    EncoderBeginFailed,
    CommandBufferCommitFailed,
    CommandBufferExecutionFailed,
    SharedEventOpFailed,
    BufferSlotOverflow,
    ThreadgroupSizeExceeded,
    ArenaOutOfMemory,
    InvalidShape,
    InvalidDType,
    InvalidEnvValue,
    UnsupportedDType,
    UnsupportedOperation,
    UnvalidatedDispatch,
    BackendUnavailable,
    FunctionNotFound,
    PluginLoadFailed,
    PluginAbiMismatch,
    UnknownBackendLibrary,
    PluginOpFailed,
    Frozen,
    NotFrozen,
    Busy,
    Closed,
    WrongRegistry,
    AlreadyLoaded,
    AlreadyReleased,
    ImmutableBuffer,
    SharedBufferAlias,
    DeviceProfileMismatch,
    MemoryBudgetExceeded,
    NotAdmitted,
    OutOfMemory,
};

pub const MathMode = enum(c_int) {
    fast = 0,
    precise = 1,
    relaxed = 2,
    /// Metal-only: `MTLMathModeSafe` with FP contraction ON (matching Stock MLX).
    /// Value `2` (`relaxed`) is never reused to preserve ABI refusal compatibility.
    mlx_safe = 3,
};

/// Reduction-order policy for deterministic kernels:
/// - `fast_lossless` (0, default): native Quicksilver fixed-order reductions (fastest, 0-ULP repeatable).
/// - `mlx` (1): MLX-matching reduction order for cross-engine parity verification.
pub const MathOrder = enum(u8) {
    fast_lossless = 0,
    mlx = 1,
};

var g_math_order_override: std.atomic.Value(i8) = .init(-1);

/// Runtime override for `MathOrder` (`null` restores the `QUICKSILVER_MATH_ORDER` env default).
pub fn setMathOrder(opt: ?MathOrder) void {
    const v: i8 = if (opt) |m| @intCast(@intFromEnum(m)) else -1;
    g_math_order_override.store(v, .release);
}

/// Resolves the active `MathOrder` infallibly from the runtime override (`setMathOrder`)
/// and an already-snapshotted `env_default` (`dev.env.math_order`).
pub inline fn resolveMathOrder(env_default: MathOrder) MathOrder {
    const ov = g_math_order_override.load(.acquire);
    if (ov >= 0) return if (ov == @intFromEnum(MathOrder.mlx)) .mlx else .fast_lossless;
    return env_default;
}

/// Pre-object getter: returns the active `MathOrder`, loading the process environment memo
/// on first use (returns `Error.InvalidEnvValue` if the environment is malformed).
pub fn getMathOrder() Error!MathOrder {
    const env_default = try config.mathOrder();
    return resolveMathOrder(env_default);
}

/// Pre-object convenience predicate: true when `(try getMathOrder()) == .mlx`.
pub fn isMlxMathOrder() Error!bool {
    return (try getMathOrder()) == .mlx;
}

var g_strict_cow_override: std.atomic.Value(i8) = .init(-1);

/// Runtime override for strict COW-alias enforcement on explicit `write_in_mask` custom kernels
/// (`null` restores the `QUICKSILVER_STRICT_COW` environment default from `src/config.zig`).
pub fn setStrictCowForCustomWrites(opt: ?bool) void {
    const v: i8 = if (opt) |b| @intFromBool(b) else -1;
    g_strict_cow_override.store(v, .release);
}

/// Resolves strict COW-alias enforcement infallibly from the runtime override and an
/// already-snapshotted `env_default` (`dev.env.strict_cow`).
pub inline fn resolveStrictCowForCustomWrites(env_default: bool) bool {
    const ov = g_strict_cow_override.load(.acquire);
    if (ov >= 0) return ov != 0;
    return env_default;
}

/// Pre-object getter: returns whether strict COW-alias enforcement (`QUICKSILVER_STRICT_COW=1`
/// or runtime override) is active, loading `src/config.zig` on first use.
pub fn isStrictCowForCustomWrites() Error!bool {
    const env_default = try config.strictCowCustomWrites();
    return resolveStrictCowForCustomWrites(env_default);
}

pub const DType = op_contract.DType;

/// Exhaustive conversion from `DType` to `quickformats.DTypeTag`.
pub fn dtypeToTag(self: DType) qf.DTypeTag {
    return switch (self) {
        .bool_ => .bool_,
        .uint8 => .uint8,
        .uint16 => .uint16,
        .uint32 => .uint32,
        .uint64 => .uint64,
        .int8 => .int8,
        .int16 => .int16,
        .int32 => .int32,
        .int64 => .int64,
        .float16 => .float16,
        .float32 => .float32,
        .bfloat16 => .bfloat16,
    };
}

comptime {
    if (MAX_DIMS != qf.safetensors_meta.MAX_DIMS) {
        @compileError("types.MAX_DIMS diverged from quickformats.safetensors_meta.MAX_DIMS");
    }
    for (std.enums.values(DType)) |dt| {
        const tag = dtypeToTag(dt);
        if (dt.byteSize() != tag.byteSize()) {
            @compileError("DType.byteSize() diverged from quickformats.DTypeTag.byteSize()");
        }
        const roundtrip = qf.DTypeTag.parse(tag.name()) orelse
            @compileError("quickformats.DTypeTag.parse rejected DTypeTag.name()");
        if (roundtrip != tag) {
            @compileError("quickformats.DTypeTag.parse(name) round-trip mismatch");
        }
    }
}

/// Half-open host virtual byte interval `[lo, hi)` (`lo < hi`) for overlap-aware alias tracking.
pub const HostByteRange = struct {
    lo: usize,
    hi: usize,

    pub inline fn overlaps(self: HostByteRange, other: HostByteRange) bool {
        return self.lo < other.hi and other.lo < self.hi;
    }
};

/// Lightweight non-owning view of a Metal buffer (or small inline bytes `<= 4096 B`) + tensor metadata.
/// Copying a `Tensor` is O(1) with zero allocation and zero reference-count traffic.
pub const Tensor = struct {
    /// Raw `id<MTLBuffer>` pointer (retained by `Buffer`, `Arena`, or `WrapCache`), or null if `inline_ptr != null`.
    mtl_buf: ?*anyopaque = null,
    /// Byte offset inside `mtl_buf`.
    byte_offset: usize = 0,
    /// Optional host pointer for small `<= 4096 B` buffers bound via `setBytes` (avoids page-wrap).
    inline_ptr: ?*const anyopaque = null,
    /// Optional host CPU pointer corresponding to `mtl_buf + byte_offset` (for shared unified memory).
    host_ptr: ?[*]u8 = null,
    /// Optional owning GPU resource `Hold` taken automatically by `Encoder.setTensor*` at bind time.
    owner: ?*Hold = null,

    dtype: DType = .bfloat16,
    ndim: u8 = 0,
    shape: [MAX_DIMS]i32 = @splat(0),
    strides: [MAX_DIMS]i64 = @splat(0),
    /// Optional dynamic patch slot ID for automatic `ReplayGraph` capture (`null` = static buffer/arena).
    patch_id: ?u16 = null,
    /// Additional byte offset applied on top of `patch_tensors[patch_id].byte_offset` during replay.
    patch_rel_offset: usize = 0,

    pub fn initContiguous(
        mtl_buf: ?*anyopaque,
        byte_offset: usize,
        host_ptr: ?[*]u8,
        dims: []const i32,
        dtype: DType,
    ) Error!Tensor {
        if (dims.len > MAX_DIMS) return Error.InvalidShape;
        var t: Tensor = .{
            .mtl_buf = mtl_buf,
            .byte_offset = byte_offset,
            .host_ptr = host_ptr,
            .dtype = dtype,
            .ndim = @intCast(dims.len),
        };
        var stride: i64 = 1;
        var elems: usize = 1;
        var i: usize = dims.len;
        while (i > 0) {
            i -= 1;
            if (dims[i] < 0) return Error.InvalidShape;
            t.shape[i] = dims[i];
            t.strides[i] = stride;
            stride = std.math.mul(i64, stride, @as(i64, dims[i])) catch return Error.InvalidShape;
            elems = std.math.mul(usize, elems, @intCast(dims[i])) catch return Error.InvalidShape;
        }
        _ = std.math.mul(usize, elems, dtype.byteSize()) catch return Error.InvalidShape;
        return t;
    }

    pub fn initInline(
        data_ptr: *const anyopaque,
        dims: []const i32,
        dtype: DType,
    ) Error!Tensor {
        var t = try initContiguous(null, 0, null, dims, dtype);
        if (t.nbytes() > MAX_INLINE_BYTES) return Error.InvalidShape;
        t.inline_ptr = data_ptr;
        return t;
    }

    pub fn elemCount(self: Tensor) usize {
        if (self.ndim == 0) return 1;
        var n: usize = 1;
        for (0..self.ndim) |i| {
            n *= @intCast(self.shape[i]);
        }
        return n;
    }

    pub fn nbytes(self: Tensor) usize {
        return self.elemCount() * self.dtype.byteSize();
    }

    pub const RelativeByteSpan = struct {
        /// Bytes addressable strictly before the view's start pointer (non-zero for negative strides).
        back: usize,
        /// Bytes addressable at and strictly after the view's start pointer (at least `elem_bytes`).
        fwd: usize,
        /// Total addressable byte span length (`back +| fwd`), covering all elements.
        len: usize,
    };

    /// Relative byte span `(back, fwd, len)` around the view's start address (`host_ptr` /
    /// `byte_offset`), covering all addressable elements across contiguous, strided, broadcast,
    /// 0-D, and negative-stride views. Returns `null` if `ndim > MAX_DIMS`,
    /// `dtype.byteSize() == 0`, or any dimension is `<= 0`.
    pub fn relativeByteSpan(self: Tensor) ?RelativeByteSpan {
        if (self.ndim > MAX_DIMS) return null;
        const elem_bytes = self.dtype.byteSize();
        if (elem_bytes == 0) return null;
        var min_neg_elems: u64 = 0;
        var max_pos_elems: u64 = 0;
        for (0..self.ndim) |i| {
            const dim_len: i64 = self.shape[i];
            if (dim_len <= 0) return null;
            if (dim_len == 1) continue;
            const span: i128 = @as(i128, dim_len - 1) * @as(i128, self.strides[i]);
            if (span >= 0) {
                const u: u64 = std.math.cast(u64, span) orelse return .{
                    .back = std.math.maxInt(usize),
                    .fwd = std.math.maxInt(usize),
                    .len = std.math.maxInt(usize),
                };
                max_pos_elems = max_pos_elems +| u;
            } else {
                const u: u64 = std.math.cast(u64, -span) orelse return .{
                    .back = std.math.maxInt(usize),
                    .fwd = std.math.maxInt(usize),
                    .len = std.math.maxInt(usize),
                };
                min_neg_elems = min_neg_elems +| u;
            }
        }
        const neg_bytes: usize = std.math.cast(usize, min_neg_elems *| @as(u64, elem_bytes)) orelse std.math.maxInt(usize);
        const pos_bytes: usize = std.math.cast(usize, (max_pos_elems +| 1) *| @as(u64, elem_bytes)) orelse std.math.maxInt(usize);
        return .{ .back = neg_bytes, .fwd = pos_bytes, .len = neg_bytes +| pos_bytes };
    }

    /// Physical host virtual byte interval `[lo, hi)` (`lo < hi`) spanned by all addressable
    /// elements of `self` (handling contiguous, strided, broadcast stride-0, 0-D scalar, and
    /// negative-stride views). Returns `null` if `host_ptr == null` or the tensor has 0 elements.
    pub fn hostByteSpan(self: Tensor) ?HostByteRange {
        const hp = self.host_ptr orelse return null;
        const rel = self.relativeByteSpan() orelse return null;
        const base: usize = @intFromPtr(hp);
        const lo = base -| rel.back;
        const hi = base +| rel.fwd;
        if (hi <= lo) return null;
        return .{ .lo = lo, .hi = hi };
    }

    pub fn shapeSlice(self: *const Tensor) []const i32 {
        return self.shape[0..self.ndim];
    }

    pub fn stridesSlice(self: *const Tensor) []const i64 {
        return self.strides[0..self.ndim];
    }

    /// Builds decoupled `op_contract.ArgFacts` so `op_contract` validates without importing `Tensor`.
    pub fn facts(self: Tensor) op_contract.ArgFacts {
        const buf_id: usize = if (self.mtl_buf) |p|
            @intFromPtr(p)
        else if (self.inline_ptr) |p|
            @intFromPtr(p)
        else
            0;
        return .{
            .dtype = self.dtype,
            .ndim = self.ndim,
            .shape = self.shape,
            .strides = self.strides,
            .buffer_id = buf_id,
            .byte_offset = self.byte_offset,
        };
    }

    pub fn isRowContiguous(self: Tensor) bool {
        return (op_contract.layoutOf(self.facts()) catch return false) == .row_contiguous;
    }

    /// Zero-copy reshape of a row-contiguous tensor.
    pub fn reshape(self: Tensor, new_dims: []const i32) Error!Tensor {
        if (!self.isRowContiguous()) return Error.InvalidShape;
        if (new_dims.len > MAX_DIMS) return Error.InvalidShape;
        var next = try initContiguous(self.mtl_buf, self.byte_offset, self.host_ptr, new_dims, self.dtype);
        next.inline_ptr = self.inline_ptr;
        next.owner = self.owner;
        next.patch_id = self.patch_id;
        next.patch_rel_offset = self.patch_rel_offset;
        if (next.elemCount() != self.elemCount()) return Error.InvalidShape;
        return next;
    }

    /// Zero-copy strided reshape matching MLX/NumPy semantics: coalesces adjacent
    /// contiguous non-unit axes of `self` and splits them along `new_dims` without
    /// materializing a copy whenever every output axis fits inside a single coalesced
    /// block (`b_stride[k-1] == strides[i] * shape[i]`). Returns `null` if a copy is
    /// required (e.g. an output axis spans a non-contiguous stride boundary) or if
    /// `new_dims` is invalid.
    pub fn tryReshapeView(self: Tensor, new_dims: []const i32) ?Tensor {
        if (new_dims.len > MAX_DIMS) return null;
        var new_total: usize = 1;
        for (new_dims) |d| {
            if (d < 0) return null;
            new_total = std.math.mul(usize, new_total, @intCast(d)) catch return null;
        }
        if (new_total != self.elemCount()) return null;

        if (self.isRowContiguous() or new_total == 0) {
            var next = initContiguous(self.mtl_buf, self.byte_offset, self.host_ptr, new_dims, self.dtype) catch return null;
            next.inline_ptr = self.inline_ptr;
            next.owner = self.owner;
            next.patch_id = self.patch_id;
            next.patch_rel_offset = self.patch_rel_offset;
            return next;
        }

        // Coalesce contiguous non-unit dimensions into maximal linear blocks.
        var b_shape: [MAX_DIMS]i64 = @splat(0);
        var b_stride: [MAX_DIMS]i64 = @splat(0);
        var nb: usize = 0;
        for (0..self.ndim) |i| {
            const dim: i64 = self.shape[i];
            if (dim == 1) continue;
            const st: i64 = self.strides[i];
            if (nb > 0) {
                const expected = std.math.mul(i64, st, dim) catch return null;
                if (b_stride[nb - 1] == expected) {
                    b_shape[nb - 1] = std.math.mul(i64, b_shape[nb - 1], dim) catch return null;
                    b_stride[nb - 1] = st;
                    continue;
                }
            }
            b_shape[nb] = dim;
            b_stride[nb] = st;
            nb += 1;
        }
        if (nb == 0) return null;

        var out_shape: [MAX_DIMS]i32 = @splat(0);
        var out_strides: [MAX_DIMS]i64 = @splat(0);
        var bi: usize = 0;
        var rem: i64 = b_shape[0];
        for (new_dims, 0..) |nd_i32, j| {
            out_shape[j] = nd_i32;
            const nd: i64 = nd_i32;
            if (nd == 1) {
                out_strides[j] = if (bi < nb)
                    (std.math.mul(i64, b_stride[bi], rem) catch b_stride[bi])
                else
                    b_stride[nb - 1];
                continue;
            }
            if (bi >= nb) return null;
            if (@rem(rem, nd) != 0) return null;
            rem = @divExact(rem, nd);
            out_strides[j] = std.math.mul(i64, b_stride[bi], rem) catch return null;
            if (rem == 1) {
                bi += 1;
                if (bi < nb) rem = b_shape[bi];
            }
        }
        if (bi != nb) return null;

        var next = self;
        next.ndim = @intCast(new_dims.len);
        next.shape = out_shape;
        next.strides = out_strides;
        return next;
    }

    /// Zero-copy slice along the leading dimension (`[start .. start + count, ...]`).
    pub fn sliceDim0(self: Tensor, start: usize, count: usize) Error!Tensor {
        if (self.ndim == 0 or self.strides[0] < 0) return Error.InvalidShape;
        const dim0: usize = @intCast(self.shape[0]);
        if (start > dim0 or count > dim0 - start) return Error.InvalidShape;
        const delta_elems: usize = start * @as(usize, @intCast(self.strides[0]));
        const delta_bytes = delta_elems * self.dtype.byteSize();
        var next = self;
        next.shape[0] = @intCast(count);
        if (next.mtl_buf != null) {
            next.byte_offset += delta_bytes;
        }
        if (next.patch_id != null) {
            next.patch_rel_offset += delta_bytes;
        }
        if (next.host_ptr) |hp| {
            next.host_ptr = hp + delta_bytes;
        }
        if (next.inline_ptr) |ip| {
            const p: [*]const u8 = @ptrCast(ip);
            next.inline_ptr = @ptrCast(p + delta_bytes);
        }
        return next;
    }

    /// Creates a non-owning 16B-aligned byte sub-view inside a contiguous GPU-backed tensor
    /// with checked bounds and offset arithmetic so encoders track buffer dependencies.
    pub fn subviewBytes(self: Tensor, rel_offset: usize, byte_len: usize) Error!Tensor {
        if (self.mtl_buf == null) return Error.InvalidShape;
        if (!self.isRowContiguous()) return Error.InvalidShape;
        if ((self.byte_offset & 15) != 0) return Error.InvalidShape;
        const end = std.math.add(usize, rel_offset, byte_len) catch return Error.InvalidShape;
        if (end > self.nbytes()) return Error.InvalidShape;
        var view = self;
        view.byte_offset = std.math.add(usize, self.byte_offset, rel_offset) catch return Error.InvalidShape;
        if (view.patch_id != null) {
            view.patch_rel_offset = std.math.add(usize, self.patch_rel_offset, rel_offset) catch return Error.InvalidShape;
        }
        if (view.host_ptr) |hp| {
            view.host_ptr = hp + rel_offset;
        }
        return view;
    }

    /// Typed host slice view (valid only for shared `MTLBuffer` tensors after GPU completion).
    pub fn hostSlice(self: Tensor, comptime T: type) ?[]T {
        const ptr = self.host_ptr orelse return null;
        const count = self.nbytes() / @sizeOf(T);
        const aligned: [*]T = @ptrCast(@alignCast(ptr));
        return aligned[0..count];
    }
};

/// Exact IEEE-754 RNE float32 -> bfloat16 (canonical implementation in `quickformats`).
pub const f32ToBf16 = qf.f32ToBf16;

/// Exact bfloat16 (uint16) -> float32 (canonical implementation in `quickformats`).
pub const bf16ToF32 = qf.bf16ToF32;

pub inline fn ceilDiv(a: u32, b: u32) u32 {
    return if (a == 0) 0 else (a - 1) / b + 1;
}

pub inline fn alignUp(val: usize, alignment: usize) usize {
    return std.mem.alignForward(usize, val, alignment);
}

/// Overflow-checked `alignUp`. Returns `null` when `alignment` is not a positive power of two
/// or when rounding `val` up to `alignment` would overflow `usize`.
pub inline fn alignUpChecked(val: usize, alignment: usize) ?usize {
    if (alignment == 0 or !std.math.isPowerOfTwo(alignment)) return null;
    const sum = @addWithOverflow(val, alignment - 1);
    if (sum[1] != 0) return null;
    return sum[0] & ~(alignment - 1);
}

pub inline fn alignDown(val: usize, alignment: usize) usize {
    return val & ~(alignment - 1);
}
