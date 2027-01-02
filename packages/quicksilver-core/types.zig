//! Core types for Quicksilver: DType, Tensor descriptors, zero-copy views, and BF16 helpers.

const std = @import("std");
const qf = @import("quickformats");
const op_contract = @import("op_contract");
const math_mode = @import("math_mode");
const config = @import("config.zig");
const hold_mod = @import("lifecycle/hold.zig");
pub const Hold = hold_mod.Hold;

pub const MAX_DIMS: usize = op_contract.MAX_DIMS;
// Single owner is `op_contract.MAX_METAL_BUFFERS`; pinned against `qs_metal_c.QS_METAL_{MAX_BUFFERS,MIN_BUFFER_LEN,MAX_INLINE_BYTES}` by comptime assert in `packages/quicksilver-core/backend/metal.zig`.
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
    NoBackingBuffer,
    PipelineCompileFailed,
    SharedEventCreateFailed,
    CommandBufferBeginFailed,
    EncoderBeginFailed,
    CommandBufferCommitFailed,
    CommandBufferExecutionFailed,
    CaptureStartFailed,
    SharedEventOpFailed,
    BufferSlotOverflow,
    ThreadgroupSizeExceeded,
    DispatchGridExceeded,
    ArenaOutOfMemory,
    InvalidShape,
    InvalidDType,
    ElementLimitExceeded,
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
    FnConstParamMismatch,
    PipelineNotPrepared,
    OutOfMemory,
};

/// Single-owner re-exports from `packages/quicksilver-core/backend/math_mode.zig` (#520 MM-1 / #919).
pub const MathMode = math_mode.MathMode;
pub const MathOrder = math_mode.MathOrder;
pub const MathCaller = math_mode.MathCaller;
pub const resolveMode = math_mode.resolveMode;
pub const resolvePrimaryMode = math_mode.resolvePrimaryMode;
pub const resolveOrderMode = math_mode.resolveOrderMode;
pub const resolveFromOrder = math_mode.resolveFromOrder;

var g_math_order_override: std.atomic.Value(i8) = .init(-1);

/// Runtime override for the native default `MathOrder` (`null` restores the `QUICKSILVER_MATH_ORDER`
/// env default). It does not reach the `mlx_*` ABI.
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

/// Pre-object getter: returns the process default `MathOrder`, loading the process environment
/// memo on first use (returns `Error.InvalidEnvValue` if the environment is malformed).
pub fn defaultOrder() Error!MathOrder {
    const env_default = try config.mathOrder();
    return resolveMathOrder(env_default);
}

var g_strict_cow_override: std.atomic.Value(i8) = .init(-1);

/// Runtime override for strict COW-alias enforcement on explicit `write_in_mask` custom kernels
/// (`null` restores the `QUICKSILVER_STRICT_COW` environment default from `packages/quicksilver-core/config.zig`).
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
/// or runtime override) is active, loading `packages/quicksilver-core/config.zig` on first use.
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

/// Correct-by-construction backing & dynamic-patch location for a `Tensor` (`#1155`).
/// Replaces the six loose location fields (`mtl_buf`, `byte_offset`, `host_ptr`, `inline_ptr`,
/// `patch_id`, `patch_rel_offset`) with one tagged union so impossible combinations
/// (`byte_offset` on `.none`/inline, `patch_rel_offset` without `patch_id`, simultaneous
/// GPU buffer + inline bytes, or unbounded inline pointers) are unrepresentable at compile time.
pub const TensorLoc = union(enum) {
    /// Metadata-only (no GPU buffer, no host pointer, no patch).
    none,
    /// GPU buffer handle with byte offset and optional unified-memory host pointer.
    buffer: struct {
        buf: *anyopaque,
        byte_offset: usize = 0,
        host_ptr: ?[*]u8 = null,
    },
    /// Bounded inline byte slice (`<= MAX_INLINE_BYTES`, bound via `setBytes`).
    inline_bytes: []const u8,
    /// Host-only CPU/mmap backing (refused by GPU encoders and `withPatch`).
    host: struct {
        ptr: [*]u8,
        byte_offset: usize = 0,
    },
    /// Unmaterialized dynamic replay patch slot (no backing handle yet).
    patch_only: struct {
        id: u16,
        rel_offset: usize = 0,
    },
    /// GPU buffer handle tagged with a dynamic replay patch slot.
    buffer_patch: struct {
        buf: *anyopaque,
        byte_offset: usize = 0,
        host_ptr: ?[*]u8 = null,
        id: u16,
        rel_offset: usize = 0,
    },
    /// Bounded inline byte slice tagged with a dynamic replay patch slot.
    inline_patch: struct {
        bytes: []const u8,
        id: u16,
        rel_offset: usize = 0,
    },

    pub inline fn mtlBuf(self: TensorLoc) ?*anyopaque {
        return switch (self) {
            .buffer => |b| b.buf,
            .buffer_patch => |bp| bp.buf,
            .none, .inline_bytes, .host, .patch_only, .inline_patch => null,
        };
    }

    pub inline fn byteOffset(self: TensorLoc) usize {
        return switch (self) {
            .buffer => |b| b.byte_offset,
            .buffer_patch => |bp| bp.byte_offset,
            .host => |h| h.byte_offset,
            .none, .inline_bytes, .patch_only, .inline_patch => 0,
        };
    }

    pub inline fn hostPtr(self: TensorLoc) ?[*]u8 {
        return switch (self) {
            .buffer => |b| b.host_ptr,
            .buffer_patch => |bp| bp.host_ptr,
            .host => |h| h.ptr,
            .none, .inline_bytes, .patch_only, .inline_patch => null,
        };
    }

    pub inline fn inlinePtr(self: TensorLoc) ?*const anyopaque {
        return switch (self) {
            .inline_bytes => |s| @ptrCast(s.ptr),
            .inline_patch => |ip| @ptrCast(ip.bytes.ptr),
            .none, .buffer, .host, .patch_only, .buffer_patch => null,
        };
    }

    pub inline fn inlineBytes(self: TensorLoc) ?[]const u8 {
        return switch (self) {
            .inline_bytes => |s| s,
            .inline_patch => |ip| ip.bytes,
            .none, .buffer, .host, .patch_only, .buffer_patch => null,
        };
    }

    pub inline fn patchId(self: TensorLoc) ?u16 {
        return switch (self) {
            .patch_only => |p| p.id,
            .buffer_patch => |bp| bp.id,
            .inline_patch => |ip| ip.id,
            .none, .buffer, .inline_bytes, .host => null,
        };
    }

    pub inline fn patchRelOffset(self: TensorLoc) usize {
        return switch (self) {
            .patch_only => |p| p.rel_offset,
            .buffer_patch => |bp| bp.rel_offset,
            .inline_patch => |ip| ip.rel_offset,
            .none, .buffer, .inline_bytes, .host => 0,
        };
    }

    inline fn checkedAddPtr(ptr: [*]u8, delta: usize) Error![*]u8 {
        const addr = std.math.add(usize, @intFromPtr(ptr), delta) catch return Error.InvalidShape;
        return @ptrFromInt(addr);
    }

    inline fn checkedShiftOffset(cur: usize, delta: isize) Error!usize {
        if (delta >= 0) {
            return std.math.add(usize, cur, @intCast(delta)) catch return Error.InvalidShape;
        }
        const mag: usize = @intCast(-@as(i128, delta));
        return std.math.sub(usize, cur, mag) catch return Error.InvalidShape;
    }

    inline fn checkedShiftPtr(ptr: [*]u8, delta: isize) Error![*]u8 {
        const addr = try checkedShiftOffset(@intFromPtr(ptr), delta);
        if (addr == 0) return Error.InvalidShape;
        return @ptrFromInt(addr);
    }

    /// Single overflow-checked advance across every active field of `TensorLoc` (`#1155`).
    pub fn advanceBytes(self: TensorLoc, delta: usize) Error!TensorLoc {
        return switch (self) {
            .none => if (delta == 0) .none else Error.InvalidShape,
            .buffer => |b| .{ .buffer = .{
                .buf = b.buf,
                .byte_offset = std.math.add(usize, b.byte_offset, delta) catch return Error.InvalidShape,
                .host_ptr = if (b.host_ptr) |hp| try checkedAddPtr(hp, delta) else null,
            } },
            .inline_bytes => |s| blk: {
                if (delta > s.len) return Error.InvalidShape;
                break :blk .{ .inline_bytes = s[delta..] };
            },
            .host => |h| .{ .host = .{
                .ptr = try checkedAddPtr(h.ptr, delta),
                .byte_offset = std.math.add(usize, h.byte_offset, delta) catch return Error.InvalidShape,
            } },
            .patch_only => |p| .{ .patch_only = .{
                .id = p.id,
                .rel_offset = std.math.add(usize, p.rel_offset, delta) catch return Error.InvalidShape,
            } },
            .buffer_patch => |bp| .{ .buffer_patch = .{
                .buf = bp.buf,
                .byte_offset = std.math.add(usize, bp.byte_offset, delta) catch return Error.InvalidShape,
                .host_ptr = if (bp.host_ptr) |hp| try checkedAddPtr(hp, delta) else null,
                .id = bp.id,
                .rel_offset = std.math.add(usize, bp.rel_offset, delta) catch return Error.InvalidShape,
            } },
            .inline_patch => |ip| blk: {
                if (delta > ip.bytes.len) return Error.InvalidShape;
                const next_rel = std.math.add(usize, ip.rel_offset, delta) catch return Error.InvalidShape;
                break :blk .{ .inline_patch = .{
                    .bytes = ip.bytes[delta..],
                    .id = ip.id,
                    .rel_offset = next_rel,
                } };
            },
        };
    }

    /// Signed overflow/underflow-checked byte shift across every active field of `TensorLoc`
    /// (`#1484`). Non-negative shifts delegate to `advanceBytes`. Negative shifts are permitted on
    /// `.buffer`, `.buffer_patch`, and `.host` provided `byte_offset` (and `.buffer_patch`
    /// `rel_offset`) stay `>= 0` and `host_ptr` does not underflow; `.none`, `.inline_bytes`,
    /// `.inline_patch`, and `.patch_only` fail closed with `Error.InvalidShape`.
    pub fn shiftBytes(self: TensorLoc, delta: isize) Error!TensorLoc {
        if (delta >= 0) return self.advanceBytes(@intCast(delta));
        return switch (self) {
            .none, .inline_bytes, .inline_patch, .patch_only => Error.InvalidShape,
            .buffer => |b| .{ .buffer = .{
                .buf = b.buf,
                .byte_offset = try checkedShiftOffset(b.byte_offset, delta),
                .host_ptr = if (b.host_ptr) |hp| try checkedShiftPtr(hp, delta) else null,
            } },
            .host => |h| .{ .host = .{
                .ptr = try checkedShiftPtr(h.ptr, delta),
                .byte_offset = try checkedShiftOffset(h.byte_offset, delta),
            } },
            .buffer_patch => |bp| .{ .buffer_patch = .{
                .buf = bp.buf,
                .byte_offset = try checkedShiftOffset(bp.byte_offset, delta),
                .host_ptr = if (bp.host_ptr) |hp| try checkedShiftPtr(hp, delta) else null,
                .id = bp.id,
                .rel_offset = try checkedShiftOffset(bp.rel_offset, delta),
            } },
        };
    }

    /// Replay-time advance with strict inline span bounds: calls `advanceBytes(delta)`, and
    /// for `.inline_bytes` / `.inline_patch`, refuses `recorded_span_len == 0` when `delta > 0`
    /// and narrows `bytes` to `bytes[0..recorded_span_len]` (`InvalidShape` if out of bounds).
    pub fn advanceForReplay(self: TensorLoc, delta: usize, recorded_span_len: usize) Error!TensorLoc {
        var next = try self.advanceBytes(delta);
        switch (next) {
            .inline_bytes => |*s| {
                if (delta > 0 and recorded_span_len == 0) return Error.InvalidShape;
                if (recorded_span_len > 0) {
                    if (recorded_span_len > s.len) return Error.InvalidShape;
                    s.* = s.*[0..recorded_span_len];
                }
            },
            .inline_patch => |*ip| {
                if (delta > 0 and recorded_span_len == 0) return Error.InvalidShape;
                if (recorded_span_len > 0) {
                    if (recorded_span_len > ip.bytes.len) return Error.InvalidShape;
                    ip.bytes = ip.bytes[0..recorded_span_len];
                }
            },
            .none, .buffer, .host, .patch_only, .buffer_patch => {},
        }
        return next;
    }

    /// Rebind to a GPU buffer, deriving `host_ptr = host_base + byte_offset` (checked) and
    /// clearing any patch tag (always produces `.buffer`).
    pub fn rebindBuffer(buf: *anyopaque, host_base: ?[*]u8, byte_offset: usize) Error!TensorLoc {
        return .{ .buffer = .{
            .buf = buf,
            .byte_offset = byte_offset,
            .host_ptr = if (host_base) |hb| try checkedAddPtr(hb, byte_offset) else null,
        } };
    }

    pub fn initInlineBytes(bytes: []const u8) Error!TensorLoc {
        if (bytes.len > MAX_INLINE_BYTES) return Error.InvalidShape;
        return .{ .inline_bytes = bytes };
    }

    pub inline fn initHost(ptr: [*]u8) TensorLoc {
        return .{ .host = .{ .ptr = ptr, .byte_offset = 0 } };
    }

    /// Attach dynamic patch slot `id` (`rel_offset = 0`). Refuses `.host` with `UnsupportedOperation`.
    pub fn withPatch(self: TensorLoc, id: u16) Error!TensorLoc {
        return switch (self) {
            .none => .{ .patch_only = .{ .id = id, .rel_offset = 0 } },
            .buffer => |b| .{ .buffer_patch = .{
                .buf = b.buf,
                .byte_offset = b.byte_offset,
                .host_ptr = b.host_ptr,
                .id = id,
                .rel_offset = 0,
            } },
            .inline_bytes => |s| .{ .inline_patch = .{
                .bytes = s,
                .id = id,
                .rel_offset = 0,
            } },
            .host => Error.UnsupportedOperation,
            .patch_only => .{ .patch_only = .{ .id = id, .rel_offset = 0 } },
            .buffer_patch => |bp| .{ .buffer_patch = .{
                .buf = bp.buf,
                .byte_offset = bp.byte_offset,
                .host_ptr = bp.host_ptr,
                .id = id,
                .rel_offset = 0,
            } },
            .inline_patch => |ip| .{ .inline_patch = .{
                .bytes = ip.bytes,
                .id = id,
                .rel_offset = 0,
            } },
        };
    }

    /// Strip any dynamic patch tag while preserving the underlying backing.
    pub fn clearPatch(self: TensorLoc) TensorLoc {
        return switch (self) {
            .patch_only => .none,
            .buffer_patch => |bp| .{ .buffer = .{
                .buf = bp.buf,
                .byte_offset = bp.byte_offset,
                .host_ptr = bp.host_ptr,
            } },
            .inline_patch => |ip| .{ .inline_bytes = ip.bytes },
            .none, .buffer, .inline_bytes, .host => self,
        };
    }

    /// Build a `TensorLoc` from raw C-ABI `QsTensorView` location fields, rejecting impossible
    /// combinations and preserving `.host` when `mtl_buf == null and host_ptr != null`.
    pub fn fromExternalView(
        mtl_buf: ?*anyopaque,
        byte_offset: usize,
        host_ptr: ?[*]u8,
        inline_ptr: ?*const anyopaque,
        inline_len: usize,
    ) Error!TensorLoc {
        if (mtl_buf != null and inline_ptr != null) return Error.InvalidShape;
        if (inline_ptr) |ip| {
            if (host_ptr != null or byte_offset != 0) return Error.InvalidShape;
            if (inline_len > MAX_INLINE_BYTES) return Error.InvalidShape;
            const p: [*]const u8 = @ptrCast(ip);
            return .{ .inline_bytes = p[0..inline_len] };
        }
        if (mtl_buf) |mb| {
            return .{ .buffer = .{
                .buf = mb,
                .byte_offset = byte_offset,
                .host_ptr = host_ptr,
            } };
        }
        if (host_ptr) |hp| {
            return .{ .host = .{
                .ptr = hp,
                .byte_offset = byte_offset,
            } };
        }
        if (byte_offset != 0) return Error.InvalidShape;
        return .none;
    }

    /// Reconcile a `TensorLoc` returned from an external C-ABI op against `prev`:
    /// - Unpatched `prev`: verifies matching `.buffer` moves advance `byte_offset` and `host_ptr`
    ///   by the exact same non-negative delta when both `host_ptr` are non-null.
    /// - Patched `prev`: requires the same backing, computes `delta`, advances `prev` via
    ///   `advanceBytes(delta)` (narrowing inline slice to `next`'s length), and preserves the patch tag.
    pub fn reconcileExternalOp(prev: TensorLoc, next: TensorLoc) Error!TensorLoc {
        switch (prev) {
            .buffer => |pb| {
                if (next == .buffer and next.buffer.buf == pb.buf) {
                    const nb = next.buffer;
                    if (nb.byte_offset < pb.byte_offset) return Error.InvalidShape;
                    const delta = nb.byte_offset - pb.byte_offset;
                    if (pb.host_ptr != null and nb.host_ptr != null) {
                        const p_addr = @intFromPtr(pb.host_ptr.?);
                        const n_addr = @intFromPtr(nb.host_ptr.?);
                        if (n_addr < p_addr or (n_addr - p_addr) != delta) return Error.InvalidShape;
                    }
                }
                return next;
            },
            .none, .inline_bytes, .host => return next,
            .patch_only => {
                if (next == .none) return prev;
                if (next == .patch_only and next.patch_only.id == prev.patch_only.id and next.patch_only.rel_offset == prev.patch_only.rel_offset) {
                    return prev;
                }
                return Error.InvalidShape;
            },
            .buffer_patch => |pbp| {
                if (next != .buffer or next.buffer.buf != pbp.buf) return Error.InvalidShape;
                const nb = next.buffer;
                if (nb.byte_offset < pbp.byte_offset) return Error.InvalidShape;
                const delta = nb.byte_offset - pbp.byte_offset;
                if ((pbp.host_ptr == null) != (nb.host_ptr == null)) return Error.InvalidShape;
                if (pbp.host_ptr != null) {
                    const p_addr = @intFromPtr(pbp.host_ptr.?);
                    const n_addr = @intFromPtr(nb.host_ptr.?);
                    if (n_addr < p_addr or (n_addr - p_addr) != delta) return Error.InvalidShape;
                }
                return prev.advanceBytes(delta);
            },
            .inline_patch => |pip| {
                if (next != .inline_bytes) return Error.InvalidShape;
                const ns = next.inline_bytes;
                const p_addr = @intFromPtr(pip.bytes.ptr);
                const n_addr = @intFromPtr(ns.ptr);
                if (n_addr < p_addr) return Error.InvalidShape;
                const delta = n_addr - p_addr;
                const end = std.math.add(usize, delta, ns.len) catch return Error.InvalidShape;
                if (end > pip.bytes.len) return Error.InvalidShape;
                var advanced = try prev.advanceBytes(delta);
                advanced.inline_patch.bytes = advanced.inline_patch.bytes[0..ns.len];
                return advanced;
            },
        }
    }
};

/// Lightweight non-owning view of a Metal buffer (or small inline bytes `<= 4096 B`) + tensor metadata.
/// Copying a `Tensor` is O(1) with zero allocation and zero reference-count traffic.
pub const Tensor = struct {
    /// Tagged backing & dynamic-patch location (`#1155`); solely owned by `packages/quicksilver-core/types.zig`.
    tensor_loc: TensorLoc = .none,
    /// Optional owning GPU resource `Hold` taken automatically by `Encoder.setTensor*` at bind time.
    owner: ?*Hold = null,

    dtype: DType = .bfloat16,
    ndim: u8 = 0,
    shape: [MAX_DIMS]i32 = @splat(0),
    strides: [MAX_DIMS]i64 = @splat(0),

    comptime {
        if (@sizeOf(Tensor) != 160) {
            @compileError(std.fmt.comptimePrint("Tensor size changed from 160 B to {d} B", .{@sizeOf(Tensor)}));
        }
    }

    pub inline fn mtlBuf(self: Tensor) ?*anyopaque {
        return self.tensor_loc.mtlBuf();
    }

    pub inline fn byteOffset(self: Tensor) usize {
        return self.tensor_loc.byteOffset();
    }

    pub inline fn hostPtr(self: Tensor) ?[*]u8 {
        return self.tensor_loc.hostPtr();
    }

    pub inline fn inlinePtr(self: Tensor) ?*const anyopaque {
        return self.tensor_loc.inlinePtr();
    }

    pub inline fn inlineBytes(self: Tensor) ?[]const u8 {
        return self.tensor_loc.inlineBytes();
    }

    pub inline fn patchId(self: Tensor) ?u16 {
        return self.tensor_loc.patchId();
    }

    pub inline fn patchRelOffset(self: Tensor) usize {
        return self.tensor_loc.patchRelOffset();
    }

    pub inline fn isHostOnly(self: Tensor) bool {
        return self.tensor_loc == .host;
    }

    /// Single overflow-checked advance across every active field of `tensor_loc` (`#1155`).
    pub fn advanceBytes(self: Tensor, delta: usize) Error!Tensor {
        var next = self;
        next.tensor_loc = try self.tensor_loc.advanceBytes(delta);
        return next;
    }

    /// Signed overflow/underflow-checked byte shift across every active field of `tensor_loc`
    /// (`#1484`).
    pub fn shiftBytes(self: Tensor, delta: isize) Error!Tensor {
        var next = self;
        next.tensor_loc = try self.tensor_loc.shiftBytes(delta);
        return next;
    }

    /// Replay-time advance with strict inline span bounds (`#1155`).
    pub fn advanceForReplay(self: Tensor, delta: usize, recorded_span_len: usize) Error!Tensor {
        var next = self;
        next.tensor_loc = try self.tensor_loc.advanceForReplay(delta, recorded_span_len);
        return next;
    }

    /// Rebind to a GPU buffer, deriving `host_ptr = host_base + byte_offset` (checked) and
    /// clearing any patch tag (`#1155`).
    pub fn rebindBuffer(
        self: Tensor,
        buf: *anyopaque,
        host_base: ?[*]u8,
        byte_offset: usize,
        owner: ?*Hold,
    ) Error!Tensor {
        var next = self;
        next.tensor_loc = try TensorLoc.rebindBuffer(buf, host_base, byte_offset);
        next.owner = owner;
        return next;
    }

    /// Bind a bounded inline byte slice (`<= MAX_INLINE_BYTES`, `owner = null`).
    pub fn withInline(self: Tensor, bytes: []const u8) Error!Tensor {
        var next = self;
        next.tensor_loc = try TensorLoc.initInlineBytes(bytes);
        next.owner = null;
        return next;
    }

    /// Bind a host-only CPU/mmap pointer at `byte_offset = 0` (`owner = null`).
    /// Callers needing a non-zero offset chain `.advanceBytes(off)`.
    pub fn withHost(self: Tensor, ptr: [*]u8) Tensor {
        var next = self;
        next.tensor_loc = TensorLoc.initHost(ptr);
        next.owner = null;
        return next;
    }

    /// Clear backing to metadata-only `.none` (`owner = null`).
    pub fn clearBacking(self: Tensor) Tensor {
        var next = self;
        next.tensor_loc = .none;
        next.owner = null;
        return next;
    }

    /// Adopt the physical backing (`tensor_loc` stripped of any patch tag, and `owner`) from `src`
    /// without re-applying `byte_offset` to `host_ptr`.
    pub fn adoptBacking(self: Tensor, src: Tensor) Tensor {
        var next = self;
        next.tensor_loc = src.tensor_loc.clearPatch();
        next.owner = src.owner;
        return next;
    }

    /// Tag this tensor with dynamic replay patch slot `id` (`rel_offset = 0`).
    /// Refuses host-only `.host` tensors with `Error.UnsupportedOperation`.
    pub fn withPatch(self: Tensor, id: u16) Error!Tensor {
        var next = self;
        next.tensor_loc = try self.tensor_loc.withPatch(id);
        return next;
    }

    /// Strip any dynamic replay patch tag while preserving the underlying backing.
    pub fn clearPatch(self: Tensor) Tensor {
        var next = self;
        next.tensor_loc = self.tensor_loc.clearPatch();
        return next;
    }

    /// Resolve a recorded patched output view against a live `base` tensor: advances `base`
    /// by `self.patchRelOffset()`, applies `self.{ dtype, ndim, shape, strides }`, and clears
    /// any graph-scoped patch tag.
    pub fn resolvePatchView(self: Tensor, base: Tensor) Error!Tensor {
        var next = try base.advanceBytes(self.patchRelOffset());
        next.dtype = self.dtype;
        next.ndim = self.ndim;
        next.shape = self.shape;
        next.strides = self.strides;
        return next.clearPatch();
    }

    /// Reinterpret a contiguous tensor's shape and dtype while preserving its `tensor_loc` and `owner`.
    pub fn reinterpretDType(self: Tensor, dims: []const i32, dt: DType) Error!Tensor {
        var next = try initContiguous(null, 0, null, dims, dt);
        next.tensor_loc = self.tensor_loc;
        next.owner = self.owner;
        return next;
    }

    /// Construct a `Tensor` from raw C-ABI `QsTensorView` fields (`#1155`).
    pub fn fromExternalView(
        mtl_buf: ?*anyopaque,
        byte_offset: usize,
        host_ptr: ?[*]u8,
        inline_ptr: ?*const anyopaque,
        shape: [MAX_DIMS]i32,
        strides: [MAX_DIMS]i64,
        ndim: u8,
        dtype: DType,
    ) Error!Tensor {
        if (ndim > MAX_DIMS) return Error.InvalidShape;
        var total_elems: usize = 1;
        for (0..ndim) |i| {
            if (shape[i] < 0) return Error.InvalidShape;
            total_elems = std.math.mul(usize, total_elems, @intCast(shape[i])) catch return Error.InvalidShape;
        }
        const nb = std.math.mul(usize, total_elems, dtype.byteSize()) catch return Error.InvalidShape;
        const loc = try TensorLoc.fromExternalView(mtl_buf, byte_offset, host_ptr, inline_ptr, nb);
        return .{
            .tensor_loc = loc,
            .dtype = dtype,
            .ndim = ndim,
            .shape = shape,
            .strides = strides,
        };
    }

    /// Reconcile an external C-ABI op's returned `next` tensor against its input `prev` (`#1155`):
    /// preserves `next`'s geometry, preserves `prev.owner` iff `next.mtlBuf() != null and == prev.mtlBuf()`,
    /// validates buffer offset/host_ptr deltas, and preserves patched `prev` slots.
    pub fn reconcileExternalOp(prev: Tensor, next: Tensor) Error!Tensor {
        const loc = try TensorLoc.reconcileExternalOp(prev.tensor_loc, next.tensor_loc);
        const owner: ?*Hold = if (next.mtlBuf() != null and next.mtlBuf() == prev.mtlBuf()) prev.owner else null;
        var out = next;
        out.tensor_loc = loc;
        out.owner = owner;
        return out;
    }

    pub fn initContiguous(
        mtl_buf: ?*anyopaque,
        byte_offset: usize,
        host_ptr: ?[*]u8,
        dims: []const i32,
        dtype: DType,
    ) Error!Tensor {
        if (dims.len > MAX_DIMS) return Error.InvalidShape;
        const loc = try TensorLoc.fromExternalView(mtl_buf, byte_offset, host_ptr, null, 0);
        var t: Tensor = .{
            .tensor_loc = loc,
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
        const t = try initContiguous(null, 0, null, dims, dtype);
        const nb = t.nbytes();
        if (nb > MAX_INLINE_BYTES) return Error.InvalidShape;
        const p: [*]const u8 = @ptrCast(data_ptr);
        return t.withInline(p[0..nb]);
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
        const hp = self.hostPtr() orelse return null;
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
        const buf_id: usize = if (self.mtlBuf()) |p|
            @intFromPtr(p)
        else if (self.inlinePtr()) |p|
            @intFromPtr(p)
        else
            0;
        return .{
            .dtype = self.dtype,
            .ndim = self.ndim,
            .shape = self.shape,
            .strides = self.strides,
            .buffer_id = buf_id,
            .byte_offset = self.byteOffset(),
        };
    }

    pub fn isRowContiguous(self: Tensor) bool {
        return (op_contract.layoutOf(self.facts()) catch return false) == .row_contiguous;
    }

    /// Zero-copy reshape of a row-contiguous tensor.
    pub fn reshape(self: Tensor, new_dims: []const i32) Error!Tensor {
        if (!self.isRowContiguous()) return Error.InvalidShape;
        if (new_dims.len > MAX_DIMS) return Error.InvalidShape;
        var next = try initContiguous(null, 0, null, new_dims, self.dtype);
        next.tensor_loc = self.tensor_loc;
        next.owner = self.owner;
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
            var next = initContiguous(null, 0, null, new_dims, self.dtype) catch return null;
            next.tensor_loc = self.tensor_loc;
            next.owner = self.owner;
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
        const delta_elems = std.math.mul(usize, start, @as(usize, @intCast(self.strides[0]))) catch return Error.InvalidShape;
        const delta_bytes = std.math.mul(usize, delta_elems, self.dtype.byteSize()) catch return Error.InvalidShape;
        var next = try self.advanceBytes(delta_bytes);
        next.shape[0] = @intCast(count);
        return next;
    }

    /// Creates a non-owning 16B-aligned byte sub-view inside a contiguous GPU-backed tensor
    /// with checked bounds and offset arithmetic so encoders track buffer dependencies.
    pub fn subviewBytes(self: Tensor, rel_offset: usize, byte_len: usize) Error!Tensor {
        if (self.mtlBuf() == null) return Error.InvalidShape;
        if (!self.isRowContiguous()) return Error.InvalidShape;
        if ((self.byteOffset() & 15) != 0) return Error.InvalidShape;
        const end = std.math.add(usize, rel_offset, byte_len) catch return Error.InvalidShape;
        if (end > self.nbytes()) return Error.InvalidShape;
        return self.advanceBytes(rel_offset);
    }

    /// Typed host slice view (valid only for shared `MTLBuffer` tensors after GPU completion).
    pub fn hostSlice(self: Tensor, comptime T: type) ?[]T {
        const ptr = self.hostPtr() orelse return null;
        const count = self.nbytes() / @sizeOf(T);
        const aligned: [*]T = @ptrCast(@alignCast(ptr));
        return aligned[0..count];
    }
};

test "#1155 Commit 1: TensorLoc variants, checked advanceBytes/advanceForReplay, rebindBuffer, withPatch, and C-ABI reconcile" {
    const fake_buf: *anyopaque = @ptrFromInt(0x1000_0000);
    const other_buf: *anyopaque = @ptrFromInt(0x2000_0000);
    var host_mem: [64]u8 = @splat(0);

    // 1. .none: delta 0 ok, delta > 0 -> InvalidShape; withPatch -> .patch_only.
    const none_loc: TensorLoc = .none;
    try std.testing.expectEqual(none_loc, try none_loc.advanceBytes(0));
    try std.testing.expectError(Error.InvalidShape, none_loc.advanceBytes(4));
    const po = try none_loc.withPatch(7);
    try std.testing.expectEqual(@as(?u16, 7), po.patchId());
    try std.testing.expectEqual(@as(usize, 0), po.patchRelOffset());
    const po_adv = try po.advanceBytes(16);
    try std.testing.expectEqual(@as(usize, 16), po_adv.patchRelOffset());
    try std.testing.expectEqual(none_loc, po_adv.clearPatch());

    // 2. .buffer & .buffer_patch: rebindBuffer derives host_ptr and clears patch tag; checked overflow.
    const buf_loc = try TensorLoc.rebindBuffer(fake_buf, &host_mem, 8);
    try std.testing.expectEqual(@as(?*anyopaque, fake_buf), buf_loc.mtlBuf());
    try std.testing.expectEqual(@as(usize, 8), buf_loc.byteOffset());
    try std.testing.expectEqual(@intFromPtr(&host_mem) + 8, @intFromPtr(buf_loc.hostPtr().?));

    const bp = try buf_loc.withPatch(3);
    try std.testing.expectEqual(@as(?u16, 3), bp.patchId());
    try std.testing.expectEqual(@as(usize, 0), bp.patchRelOffset());
    const bp_adv = try bp.advanceBytes(12);
    try std.testing.expectEqual(@as(usize, 20), bp_adv.byteOffset());
    try std.testing.expectEqual(@intFromPtr(&host_mem) + 20, @intFromPtr(bp_adv.hostPtr().?));
    try std.testing.expectEqual(@as(usize, 12), bp_adv.patchRelOffset());
    try std.testing.expectEqual(@as(?u16, null), bp_adv.clearPatch().patchId());
    try std.testing.expectEqual(@as(usize, 20), bp_adv.clearPatch().byteOffset());
    try std.testing.expectError(Error.InvalidShape, bp_adv.advanceBytes(std.math.maxInt(usize)));

    // 3. .host: advanceBytes checks ptr + byte_offset; withPatch refuses with UnsupportedOperation.
    const host_loc = TensorLoc.initHost(&host_mem);
    try std.testing.expectError(Error.UnsupportedOperation, host_loc.withPatch(1));
    const host_adv = try host_loc.advanceBytes(16);
    try std.testing.expectEqual(@as(usize, 16), host_adv.byteOffset());
    try std.testing.expectEqual(@intFromPtr(&host_mem) + 16, @intFromPtr(host_adv.hostPtr().?));
    try std.testing.expectError(Error.InvalidShape, host_adv.advanceBytes(std.math.maxInt(usize)));

    // 4. .inline_bytes & .inline_patch: bounds, advanceForReplay span_len==0 refusal & narrowing.
    const inl = try TensorLoc.initInlineBytes(host_mem[0..32]);
    try std.testing.expectEqual(@as(usize, 32), inl.inlineBytes().?.len);
    try std.testing.expectError(Error.InvalidShape, inl.advanceBytes(33));
    try std.testing.expectError(Error.InvalidShape, inl.advanceForReplay(4, 0));
    try std.testing.expectError(Error.InvalidShape, inl.advanceForReplay(4, 29));
    const inl_rep = try inl.advanceForReplay(8, 12);
    try std.testing.expectEqual(@intFromPtr(&host_mem) + 8, @intFromPtr(inl_rep.inlinePtr().?));
    try std.testing.expectEqual(@as(usize, 12), inl_rep.inlineBytes().?.len);

    const ip = try inl.withPatch(5);
    const ip_rep = try ip.advanceForReplay(4, 16);
    try std.testing.expectEqual(@as(?u16, 5), ip_rep.patchId());
    try std.testing.expectEqual(@as(usize, 4), ip_rep.patchRelOffset());
    try std.testing.expectEqual(@as(usize, 16), ip_rep.inlineBytes().?.len);

    // 5. fromExternalView: .host round-trip and invalid-combination refusals.
    const ext_host = try TensorLoc.fromExternalView(null, 4, &host_mem, null, 0);
    try std.testing.expectEqual(@as(usize, 4), ext_host.byteOffset());
    try std.testing.expectEqual(@intFromPtr(&host_mem), @intFromPtr(ext_host.hostPtr().?));
    try std.testing.expectError(Error.InvalidShape, TensorLoc.fromExternalView(null, 4, null, null, 0));
    try std.testing.expectError(Error.InvalidShape, TensorLoc.fromExternalView(fake_buf, 0, null, &host_mem, 8));
    try std.testing.expectError(Error.InvalidShape, TensorLoc.fromExternalView(null, 4, null, &host_mem, 8));
    try std.testing.expectError(Error.InvalidShape, TensorLoc.fromExternalView(null, 0, &host_mem, &host_mem, 8));

    // 6. reconcileExternalOp: buffer delta + host_ptr mismatch refusal, patched inline & buffer.
    const next_ok = try TensorLoc.rebindBuffer(fake_buf, &host_mem, 24);
    const rec_bp = try TensorLoc.reconcileExternalOp(bp, next_ok);
    try std.testing.expectEqual(@as(?u16, 3), rec_bp.patchId());
    try std.testing.expectEqual(@as(usize, 16), rec_bp.patchRelOffset());
    try std.testing.expectEqual(@as(usize, 24), rec_bp.byteOffset());

    const next_mismatch: TensorLoc = .{ .buffer = .{ .buf = fake_buf, .byte_offset = 24, .host_ptr = &host_mem } };
    try std.testing.expectError(Error.InvalidShape, TensorLoc.reconcileExternalOp(buf_loc, next_mismatch));
    try std.testing.expectError(Error.InvalidShape, TensorLoc.reconcileExternalOp(bp, next_mismatch));
    try std.testing.expectError(Error.InvalidShape, TensorLoc.reconcileExternalOp(bp, try TensorLoc.rebindBuffer(other_buf, &host_mem, 24)));

    const rec_ip = try TensorLoc.reconcileExternalOp(ip, try TensorLoc.initInlineBytes(host_mem[8..20]));
    try std.testing.expectEqual(@as(?u16, 5), rec_ip.patchId());
    try std.testing.expectEqual(@as(usize, 8), rec_ip.patchRelOffset());
    try std.testing.expectEqual(@as(usize, 12), rec_ip.inlineBytes().?.len);
}

test "#1484: TensorLoc.shiftBytes and Tensor.shiftBytes signed shifts and underflow refusals" {
    const fake_buf: *anyopaque = @ptrFromInt(0x1000_0000);
    var host_mem: [64]u8 = @splat(0);

    // 1. .buffer: positive shift delegates to advanceBytes; negative shift stays >= 0; underflow & minInt refused.
    const buf0 = try TensorLoc.rebindBuffer(fake_buf, &host_mem, 24);
    const buf_pos = try buf0.shiftBytes(8);
    try std.testing.expectEqual(@as(usize, 32), buf_pos.byteOffset());
    try std.testing.expectEqual(@intFromPtr(&host_mem) + 32, @intFromPtr(buf_pos.hostPtr().?));
    const buf_zero = try buf_pos.shiftBytes(0);
    try std.testing.expectEqual(buf_pos, buf_zero);
    const buf_neg = try buf_pos.shiftBytes(-12);
    try std.testing.expectEqual(@as(usize, 20), buf_neg.byteOffset());
    try std.testing.expectEqual(@intFromPtr(&host_mem) + 20, @intFromPtr(buf_neg.hostPtr().?));
    const buf_back0 = try buf_neg.shiftBytes(-20);
    try std.testing.expectEqual(@as(usize, 0), buf_back0.byteOffset());
    try std.testing.expectEqual(@intFromPtr(&host_mem), @intFromPtr(buf_back0.hostPtr().?));
    try std.testing.expectError(Error.InvalidShape, buf_back0.shiftBytes(-1));
    try std.testing.expectError(Error.InvalidShape, buf_neg.shiftBytes(-21));
    try std.testing.expectError(Error.InvalidShape, buf_neg.shiftBytes(std.math.minInt(isize)));

    // .buffer with null host_ptr: negative shift updates byte_offset and refuses underflow.
    const buf_no_hp = try TensorLoc.rebindBuffer(fake_buf, null, 16);
    const buf_no_hp_neg = try buf_no_hp.shiftBytes(-16);
    try std.testing.expectEqual(@as(usize, 0), buf_no_hp_neg.byteOffset());
    try std.testing.expectEqual(@as(?[*]u8, null), buf_no_hp_neg.hostPtr());
    try std.testing.expectError(Error.InvalidShape, buf_no_hp_neg.shiftBytes(-4));

    // 2. .host: positive and negative shifts update ptr + byte_offset together; underflow refused.
    const host0 = TensorLoc.initHost(&host_mem);
    const host_pos = try host0.shiftBytes(24);
    try std.testing.expectEqual(@as(usize, 24), host_pos.byteOffset());
    try std.testing.expectEqual(@intFromPtr(&host_mem) + 24, @intFromPtr(host_pos.hostPtr().?));
    const host_neg = try host_pos.shiftBytes(-8);
    try std.testing.expectEqual(@as(usize, 16), host_neg.byteOffset());
    try std.testing.expectEqual(@intFromPtr(&host_mem) + 16, @intFromPtr(host_neg.hostPtr().?));
    try std.testing.expectError(Error.InvalidShape, host_neg.shiftBytes(-17));
    try std.testing.expectError(Error.InvalidShape, host0.shiftBytes(-1));

    // 3. .buffer_patch: negative shift allowed while byte_offset AND rel_offset stay >= 0.
    const bp0 = try buf0.withPatch(9);
    const bp_adv = try bp0.shiftBytes(16);
    try std.testing.expectEqual(@as(usize, 40), bp_adv.byteOffset());
    try std.testing.expectEqual(@as(usize, 16), bp_adv.patchRelOffset());
    const bp_neg = try bp_adv.shiftBytes(-12);
    try std.testing.expectEqual(@as(usize, 28), bp_neg.byteOffset());
    try std.testing.expectEqual(@as(usize, 4), bp_neg.patchRelOffset());
    try std.testing.expectEqual(@intFromPtr(&host_mem) + 28, @intFromPtr(bp_neg.hostPtr().?));
    // Refused when rel_offset would underflow even though byte_offset >= 0.
    try std.testing.expectError(Error.InvalidShape, bp_neg.shiftBytes(-8));

    // 4. .none, .inline_bytes, .inline_patch, .patch_only: negative shifts fail closed.
    const none_loc: TensorLoc = .none;
    try std.testing.expectEqual(none_loc, try none_loc.shiftBytes(0));
    try std.testing.expectError(Error.InvalidShape, none_loc.shiftBytes(-4));

    const inl = try TensorLoc.initInlineBytes(host_mem[0..32]);
    const inl_pos = try inl.shiftBytes(8);
    try std.testing.expectEqual(@as(usize, 24), inl_pos.inlineBytes().?.len);
    try std.testing.expectError(Error.InvalidShape, inl_pos.shiftBytes(-4));

    const ip = try (try inl.withPatch(2)).shiftBytes(8);
    try std.testing.expectError(Error.InvalidShape, ip.shiftBytes(-4));

    const po = try (try none_loc.withPatch(4)).shiftBytes(8);
    try std.testing.expectError(Error.InvalidShape, po.shiftBytes(-4));

    // 5. Tensor.shiftBytes wrapper round-trip and underflow refusal.
    const t0 = try Tensor.initContiguous(fake_buf, 16, host_mem[16..].ptr, &.{ 2, 3 }, .float32);
    const t_neg = try t0.shiftBytes(-8);
    try std.testing.expectEqual(@as(usize, 8), t_neg.byteOffset());
    try std.testing.expectEqual(@intFromPtr(&host_mem) + 8, @intFromPtr(t_neg.hostPtr().?));
    try std.testing.expectError(Error.InvalidShape, t_neg.shiftBytes(-12));
}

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
