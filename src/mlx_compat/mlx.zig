//! `quicksilver.mlx` — Production-Speed, 100% Native Metal (Zero-MLX) `mlx-c` ABI Runtime.
//!
//! Runs directly on Quicksilver's HAL + epoch-fenced `SlabPool` + auto-pipelined single-queue
//! command stream with ZERO dependency on Apple's `libmlx` or `libmlxc`.
//!
//! Architecture:
//! - Auto-pipelined single-queue `ActiveStream`: keeps an open `CommandBuffer` + `Encoder` on
//!   `ctx.queue`, auto-committing asynchronously (`signalSharedEvent` + `commitAsync`, ZERO wait)
//!   every `N` dispatches (adaptive: default 48 for decode; early-kick 64 then 4096 when CB
//!   contains a heavy prefill op >= 4M elems)
//!   and on `mlx_eval` / `mlx_async_eval` so GPU executes Layer `k` while CPU encodes Layer `k+1`.
//! - Host readback (`mlx_array_data_*`, `mlx_array_item_*`) checks the owning box's `write_epoch`
//!   against the stream's completed/handled epoch: static weights (`write_epoch == 0`) and completed
//!   tensors return immediately with ZERO GPU stall; in-flight tensors flush and wait on the stream.
//! - All temporary/output `ArrayBox` storage allocates from `root.pool.SlabPool` and embeds a
//!   `Hold` retained by open/in-flight command buffers; when the last CPU and GPU hold drops,
//!   `ArrayBox.dropHold` returns the slab to `pool.release(pb)` with zero use-after-free.
//! - Seamless `ActiveSession` (`beginSession`/`endSession`) override for arena/graph capture.
//! - 100% deterministic kernels (zero float atomics, deterministic reductions & Threefry2x32-20).

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const ext = @import("../ext/root.zig");
const root = @import("../root.zig");
const qf = @import("quickformats");
const kg_elem = @import("quickgroup_elem");
pub const dtype_rules = @import("dtype_rules.zig");
pub const array_format = @import("array_format.zig");
pub const host_f64_ops = @import("host_f64_ops.zig");
pub const stock_route = @import("stock_route.zig");
pub const stock_conv1d = @import("stock_conv1d.zig");
pub const stock_matmul_ext = @import("stock_matmul_ext.zig");
pub const stock_binary = @import("stock_binary.zig");
pub const stock_copy = @import("stock_copy.zig");
pub const stock_reduce = @import("stock_reduce.zig");
pub const stock_sort = @import("stock_sort.zig");
pub const stock_unary = @import("stock_unary.zig");
pub const order_window = @import("order_window.zig");

/// The one math order of the `mlx_*` ABI (#562): everything reached from this file runs stock
/// MLX's order, whatever the process default (`QUICKSILVER_MATH_ORDER`, `qs_ext_set_math_order`).
/// Code that calls Quicksilver ops directly in place of `mlx_*` ops passes this order.
pub const abi_order: root.MathOrder = .mlx;
/// The one math caller of the `mlx_*` ABI (#919): every kernel reached through an `mlx_*` export
/// compiles under `.mlx_stock` (via `math_mode.resolveMode`), leaving native `qs.ops` callers on
/// their `main` math modes in both `.fast_lossless` and `.mlx`.
pub const abi_caller: root.types.MathCaller = .mlx_abi;

// ── Exact `mlx-c` ABI Types (matching `include/mlx/c/*.h`) ───────────────────

pub const mlx_array = extern struct { ctx: ?*anyopaque = null };
pub const mlx_stream = extern struct { ctx: ?*anyopaque = null };
pub const mlx_device = extern struct { ctx: ?*anyopaque = null };
pub const mlx_device_info = extern struct { ctx: ?*anyopaque = null };
pub const mlx_string = extern struct { ctx: ?*anyopaque = null };
pub const mlx_vector_array = extern struct { ctx: ?*anyopaque = null };
pub const mlx_vector_string = extern struct { ctx: ?*anyopaque = null };
pub const mlx_closure = extern struct { ctx: ?*anyopaque = null };
pub const mlx_compile_cache = extern struct { ctx: ?*anyopaque = null };
pub const mlx_map_string_to_array = extern struct { ctx: ?*anyopaque = null };
pub const mlx_map_string_to_string = extern struct { ctx: ?*anyopaque = null };
pub const mlx_map_string_to_array_iterator = extern struct { ctx: ?*anyopaque = null, map_ctx: ?*anyopaque = null };
pub const mlx_map_string_to_string_iterator = extern struct { ctx: ?*anyopaque = null, map_ctx: ?*anyopaque = null };
pub const mlx_fast_metal_kernel = extern struct { ctx: ?*anyopaque = null };
pub const mlx_fast_metal_kernel_config = extern struct { ctx: ?*anyopaque = null };

pub const mlx_error_handler_func = ?*const fn ([*:0]const u8, ?*anyopaque) callconv(.c) void;

pub const mlx_device_type = enum(c_int) {
    cpu = 0,
    gpu = 1,
};

pub const mlx_dtype = enum(c_int) {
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
    float64 = 11,
    bfloat16 = 12,
    complex64 = 13,
};

pub const mlx_optional_int = extern struct {
    value: c_int = 0,
    has_value: bool = false,

    pub fn none() mlx_optional_int {
        return .{ .value = 0, .has_value = false };
    }
    pub fn some(v: c_int) mlx_optional_int {
        return .{ .value = v, .has_value = true };
    }
};

pub const mlx_optional_float = extern struct {
    value: f32 = 0,
    has_value: bool = false,

    pub fn none() mlx_optional_float {
        return .{ .value = 0, .has_value = false };
    }
    pub fn some(v: f32) mlx_optional_float {
        return .{ .value = v, .has_value = true };
    }
};

pub const mlx_optional_dtype = extern struct {
    value: mlx_dtype = .float32,
    has_value: bool = false,

    pub fn none() mlx_optional_dtype {
        return .{ .value = .float32, .has_value = false };
    }
    pub fn some(v: mlx_dtype) mlx_optional_dtype {
        return .{ .value = v, .has_value = true };
    }
};

pub fn toQsDType(dt: mlx_dtype) ext.Error!ext.DType {
    return switch (dt) {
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
        .float64, .complex64 => ext.Error.InvalidDType,
    };
}

pub fn fromQsDType(dt: ext.DType) mlx_dtype {
    return switch (dt) {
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

fn isFloatDType(dt: ext.DType) bool {
    return dt == .float16 or dt == .bfloat16 or dt == .float32;
}

// ── Diagnostics, Error Latch & `kit.mlx` Helpers ─────────────────────────────

pub var op_count: std.atomic.Value(u64) = .init(0);

var g_err_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_err_latched: std.atomic.Value(bool) = .init(false);
var g_err_buf: [1024]u8 = @splat(0);
var g_err_len: usize = 0;
var g_err_handler: mlx_error_handler_func = null;
var g_err_handler_data: ?*anyopaque = null;
var g_err_handler_dtor: ?*const fn (?*anyopaque) callconv(.c) void = null;
var g_latch_fault_rem: u64 = 0;
var g_latch_fault_fired: bool = false;

fn recordError(msg: []const u8) void {
    var cur_buf: [1024]u8 = undefined;
    const cur_n = @min(msg.len, cur_buf.len - 1);
    @memcpy(cur_buf[0..cur_n], msg[0..cur_n]);
    cur_buf[cur_n] = 0;

    _ = std.c.pthread_mutex_lock(&g_err_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_err_mu);
    if (!g_err_latched.load(.acquire)) {
        @memcpy(g_err_buf[0..cur_n], cur_buf[0..cur_n]);
        g_err_buf[cur_n] = 0;
        g_err_len = cur_n;
        g_err_latched.store(true, .release);
    }
    if (g_err_handler) |h| {
        h(@ptrCast(&cur_buf), g_err_handler_data);
    }
}

fn recordZigErrorWithCause(e: anyerror, cause: []const u8) void {
    if (cause.len > 0) {
        var buf: [1024]u8 = undefined;
        const msg = std.fmt.bufPrint(&buf, "{s}: {s}", .{ @errorName(e), cause }) catch @errorName(e);
        recordError(msg);
        return;
    }
    recordError(@errorName(e));
}

fn recordZigError(e: anyerror) void {
    recordError(@errorName(e));
}

fn failErr(msg: []const u8) c_int {
    recordError(msg);
    return -1;
}

pub fn mlx_set_error_handler(
    handler: mlx_error_handler_func,
    data: ?*anyopaque,
    dtor: ?*const fn (?*anyopaque) callconv(.c) void,
) callconv(.c) void {
    var old_data: ?*anyopaque = null;
    var old_dtor: ?*const fn (?*anyopaque) callconv(.c) void = null;
    {
        _ = std.c.pthread_mutex_lock(&g_err_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_err_mu);
        old_data = g_err_handler_data;
        old_dtor = g_err_handler_dtor;
        g_err_handler = handler;
        g_err_handler_data = data;
        g_err_handler_dtor = dtor;
    }
    if (old_dtor) |d| {
        d(old_data);
    }
}

pub fn installErrorHandler() void {}

pub fn errorPending() bool {
    return g_err_latched.load(.acquire);
}

pub fn takeError(buf: []u8) ?[]const u8 {
    if (!g_err_latched.load(.acquire)) return null;
    _ = std.c.pthread_mutex_lock(&g_err_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_err_mu);
    if (!g_err_latched.load(.acquire)) return null;
    const n = @min(g_err_len, buf.len);
    @memcpy(buf[0..n], g_err_buf[0..n]);
    g_err_len = 0;
    g_err_latched.store(false, .release);
    return buf[0..n];
}

pub fn dropLatchedErrorUnless(had_error: bool) void {
    if (!had_error and errorPending()) {
        var tmp: [1024]u8 = undefined;
        _ = takeError(&tmp);
    }
}

pub fn latchErrorForTest(msg: [:0]const u8) void {
    recordError(std.mem.span(msg.ptr));
}

pub fn armLatchingFaultForTest(k: u64) void {
    g_latch_fault_rem = k;
    g_latch_fault_fired = false;
}

pub fn latchingFaultFiredForTest() bool {
    return g_latch_fault_fired;
}

pub fn check(ret: c_int) !void {
    _ = op_count.fetchAdd(1, .monotonic);
    if (ret != 0) return error.MlxError;
    if (comptime builtin.is_test) {
        if (g_latch_fault_rem > 0) {
            g_latch_fault_rem -= 1;
            if (g_latch_fault_rem == 0) {
                g_latch_fault_fired = true;
                recordError("injected latching mlx-c raise (test only)");
                return error.MlxError;
            }
        }
    }
}

// ── Auto-Pipelined Single-Queue Stream + 16-Entry Epoch Ring + TinyConstRing ─

const INFLIGHT_RING_LEN: usize = 128;
const INFLIGHT_RING_MASK: usize = INFLIGHT_RING_LEN - 1;

/// Named epoch sentinels (F13): `0` = no GPU epoch / host-ready; `maxInt(u64)` = unbounded force-drain.
pub const EPOCH_NONE: u64 = 0;
pub const EPOCH_UNBOUNDED: u64 = std.math.maxInt(u64);

/// Single owner for whether concurrent RAW/WAW/WAR barrier tracking is enabled (F07).
inline fn barrierTrackingEnabled(use_concurrent: bool) bool {
    return use_concurrent;
}

const TINY_CONST_MAX_BYTES: usize = 256;
const TINY_CONST_SLOT_BYTES: usize = 256;
const TINY_CONST_RING_BYTES: usize = 4 * 1024 * 1024; // 4 MiB pre-registered shared ring
const TINY_CONST_NUM_SLOTS: usize = TINY_CONST_RING_BYTES / TINY_CONST_SLOT_BYTES; // 16,384 slots
const MED_CONST_MAX_BYTES: usize = 4096;
const MED_CONST_SLOT_BYTES: usize = 4096;
const MED_CONST_RING_BYTES: usize = 4 * 1024 * 1024; // 4 MiB pre-registered shared ring (B=64/128 QSA/DFlash2 metadata)
const MED_CONST_NUM_SLOTS: usize = MED_CONST_RING_BYTES / MED_CONST_SLOT_BYTES; // 1,024 slots
const TINY_CONST_PROBE_LIMIT: usize = 64;

const TinyConstSlot = struct {
    slot_idx: u16,
    byte_offset: usize,
    mtl_buf: *anyopaque,
    host_ptr: [*]u8,
};

const MAX_GPU_STREAMS: usize = root.pool.MAX_STREAMS;

/// Process-wide monotonic runtime-stream identity counter for `RuntimeEpoch` (`#1317` / `#777`).
var g_next_stream_rt_id: std.atomic.Value(u64) = .init(0);

/// Single-owner runtime-scoped GPU stream epoch (`#1317` / `#777`).
///
/// Packs monotonic `(rt_id: u24, seq: u40)` into a single lock-free `u64`:
/// - `_raw == 0` (`none`): no GPU write / already finished.
/// - upper 24 bits: `rt_id` (`1 .. MAX_RT_ID`), monotonically incremented on each `ActiveStream` init.
/// - lower 40 bits: stream-local sequence number (`1 .. MAX_SEQ`).
///
/// Unsigned `u64` ordering is lexicographic in `(rt_id, seq)`: any epoch from a live runtime
/// `(rt2, 1)` is strictly greater than any epoch from a prior dead runtime `(rt1, N)`, so
/// `AtomicRuntimeEpoch.fetchMax` atomically supersedes stale-runtime epochs in one RMW without tearing.
///
/// Ownership rule (`#1317`): only `ActiveStream.openRuntimeEpoch` opens a `RuntimeEpoch` against
/// `self.rt_id`; any epoch whose `rt_id != self.rt_id` resolves to `EPOCH_NONE` (`0`) because
/// `shutdown()` already drained every previous runtime.
pub const RuntimeEpoch = struct {
    pub const RT_ID_BITS: u6 = 24;
    pub const SEQ_BITS: u6 = 40;
    pub const SEQ_MASK: u64 = (@as(u64, 1) << SEQ_BITS) - 1;
    pub const MAX_RT_ID: u64 = (@as(u64, 1) << RT_ID_BITS) - 1;
    pub const MAX_SEQ: u64 = SEQ_MASK;
    pub const none: RuntimeEpoch = .{ ._raw = 0 };

    comptime {
        std.debug.assert(@as(usize, RT_ID_BITS) + @as(usize, SEQ_BITS) == 64);
    }

    _raw: u64 = 0,

    fn init(rt_id: u64, seq: u64) RuntimeEpoch {
        if (seq == EPOCH_NONE) return .none;
        std.debug.assert(rt_id > 0 and rt_id <= MAX_RT_ID);
        std.debug.assert(seq <= MAX_SEQ);
        return .{ ._raw = (rt_id << SEQ_BITS) | seq };
    }

    pub inline fn isNone(self: RuntimeEpoch) bool {
        return self._raw == 0;
    }

    pub inline fn eql(self: RuntimeEpoch, other: RuntimeEpoch) bool {
        return self._raw == other._raw;
    }

    inline fn latest(a: RuntimeEpoch, b: RuntimeEpoch) RuntimeEpoch {
        return if (a._raw >= b._raw) a else b;
    }

    /// Opened exclusively by `ActiveStream.openRuntimeEpoch`: returns `EPOCH_NONE` (`0`) for
    /// `.none` or any epoch belonging to a different (dead) runtime, else the stream-local `seq`.
    inline fn resolveForRuntime(self: RuntimeEpoch, active_rt_id: u64) u64 {
        if (self._raw == 0) return EPOCH_NONE;
        if ((self._raw >> SEQ_BITS) != active_rt_id) return EPOCH_NONE;
        return self._raw & SEQ_MASK;
    }
};

const AtomicRuntimeEpoch = struct {
    raw: std.atomic.Value(u64) = .init(0),

    inline fn init(ep: RuntimeEpoch) AtomicRuntimeEpoch {
        return .{ .raw = .init(ep._raw) };
    }

    inline fn load(self: *const AtomicRuntimeEpoch, comptime order: std.builtin.AtomicOrder) RuntimeEpoch {
        return .{ ._raw = self.raw.load(order) };
    }

    inline fn fetchMax(self: *AtomicRuntimeEpoch, ep: RuntimeEpoch, comptime order: std.builtin.AtomicOrder) RuntimeEpoch {
        return .{ ._raw = self.raw.fetchMax(ep._raw, order) };
    }
};

const RuntimeEpochVec = [MAX_GPU_STREAMS]RuntimeEpoch;
const ZERO_RT_EPOCHS: RuntimeEpochVec = @splat(.none);

// Test-only hook invoked inside `ConstRingCore.destroyCore` immediately before freeing the
// backing ring `Buffer` so G2 / H7 can verify exact teardown ordering (P17).
pub const TestConstRingDestroyHook = *const fn () void;
var g_test_const_ring_destroy_hook: if (@import("builtin").is_test) std.atomic.Value(?TestConstRingDestroyHook) else void =
    if (@import("builtin").is_test) .init(null) else {};

pub fn setTestConstRingDestroyHookForTest(hook: ?TestConstRingDestroyHook) void {
    comptime {
        if (!@import("builtin").is_test) @compileError("setTestConstRingDestroyHookForTest is test-only");
    }
    g_test_const_ring_destroy_hook.store(hook, .release);
}

/// Refcounted heap core for pre-registered shared Metal ring buffers (tier 0: <= 256 B,
/// tier 1: <= 4 KiB). Guarded by `mu` (zero new atomics, Teardown Clause 2):
/// - `live` starts at 1 for the owning `Runtime` and increments by 1 per checked-out slot.
/// - Owner teardown (`deinit`) evicts the buffer via `Buffer.evictAtOwnerTeardown()`, sets `closed`,
///   and drops the owner's ref. If any slot is still checked out (e.g. a CPU array surviving
///   `mlx.shutdown` or a box bound in a foreign CB), the backing `MTLBuffer` and core stay alive
///   until the last `releaseSlot` drops `live` to 0 (closing P07 & P17).
pub const ConstRingCore = struct {
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    buf: ?ext.Buffer = null,
    slot_bytes: usize,
    num_slots: usize,
    cursor: usize = 0,
    live: usize = 1,
    closed: bool = false,
    slot_in_use: []bool,

    fn create(ctx: *root.Context, slot_bytes: usize, num_slots: usize) ?*ConstRingCore {
        std.debug.assert(num_slots > 0 and (num_slots & (num_slots - 1)) == 0);
        std.debug.assert(num_slots <= std.math.maxInt(u16) + 1);
        if (!ctx.dev.info.has_unified_memory) return null;
        const ring_bytes = slot_bytes * num_slots;
        var b = ext.Buffer.allocWithHoldContext(ctx.dev, ring_bytes, ctx.holdContext()) catch return null;
        if (b.ptr == null) {
            b.deinit();
            return null;
        }
        const slots = std.heap.c_allocator.alloc(bool, num_slots) catch {
            b.deinit();
            return null;
        };
        @memset(slots, false);
        const core = std.heap.c_allocator.create(ConstRingCore) catch {
            std.heap.c_allocator.free(slots);
            b.deinit();
            return null;
        };
        if (b.wire()) {
            ctx.holdContext().commitResident();
        }
        core.* = .{
            .buf = b,
            .slot_bytes = slot_bytes,
            .num_slots = num_slots,
            .slot_in_use = slots,
        };
        return core;
    }

    fn destroyCore(self: *ConstRingCore) void {
        if (comptime @import("builtin").is_test) {
            if (g_test_const_ring_destroy_hook.load(.acquire)) |hook| hook();
        }
        if (self.buf) |*b| {
            // Residency was already evicted on owner teardown (`deinit`), so this drops
            // only the backing buffer without touching any queue.
            b.deinit();
            self.buf = null;
        }
        std.heap.c_allocator.free(self.slot_in_use);
        _ = std.c.pthread_mutex_destroy(&self.mu);
        if (comptime @import("builtin").is_test) {
            const bytes: [*]u8 = @ptrCast(self);
            @memset(bytes[0..@sizeOf(ConstRingCore)], 0xDD);
            return;
        }
        std.heap.c_allocator.destroy(self);
    }

    pub fn isPoisonedForTest(self: *const ConstRingCore) bool {
        comptime {
            if (!@import("builtin").is_test) @compileError("isPoisonedForTest is test-only");
        }
        const bytes: [*]const u8 = @ptrCast(self);
        for (bytes[0..@min(16, @sizeOf(ConstRingCore))]) |b| {
            if (b != 0xDD) return false;
        }
        return true;
    }

    fn deinit(self: *ConstRingCore, ctx: *root.Context) void {
        std.debug.assert(ctx.holdContext().inflightHandlers() == 0);
        var destroy_now = false;
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            if (self.buf) |*b| {
                b.evictAtOwnerTeardown();
            }
            self.closed = true;
            std.debug.assert(self.live > 0);
            self.live -= 1;
            destroy_now = (self.live == 0);
        }
        if (destroy_now) self.destroyCore();
    }

    fn allocSlot(self: *ConstRingCore) ?TinyConstSlot {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.closed) return null;
        const b = self.buf orelse return null;
        const base_ptr = b.ptr orelse return null;
        const mask = self.num_slots - 1;
        const start = self.cursor;
        var probe: usize = 0;
        while (probe < TINY_CONST_PROBE_LIMIT) : (probe += 1) {
            const idx = (start + probe) & mask;
            if (!self.slot_in_use[idx]) {
                self.slot_in_use[idx] = true;
                self.live += 1;
                self.cursor = (idx + 1) & mask;
                const off = idx * self.slot_bytes;
                return .{
                    .slot_idx = @intCast(idx),
                    .byte_offset = off,
                    .mtl_buf = b.raw,
                    .host_ptr = base_ptr + off,
                };
            }
        }
        // Advance cursor past a contiguous pinned/in-flight block so immediate retry and
        // subsequent allocations scan free regions instead of re-probing the same 64 busy slots.
        self.cursor = (start + TINY_CONST_PROBE_LIMIT) & mask;
        return null;
    }

    fn releaseSlot(self: *ConstRingCore, slot_idx: u16) void {
        var destroy_now = false;
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            const idx: usize = slot_idx;
            if (idx < self.num_slots) {
                self.slot_in_use[idx] = false;
            }
            std.debug.assert(self.live > 0);
            self.live -= 1;
            destroy_now = self.closed and (self.live == 0);
        }
        if (destroy_now) self.destroyCore();
    }
};

const InflightCb = struct {
    epoch: u64 = EPOCH_NONE,
    cb: ?ext.CommandBuffer = null,
};

/// Single minimum-slab-size helper (Epic #464 Rev 2.8 §4.5.3 `N1`).
inline fn pooledMinBytes(nbytes: usize) usize {
    return @max(nbytes, root.types.MIN_METAL_BUFFER_LEN);
}
inline fn boxToWaveRef(b: *const ArrayBox, is_write: bool) root.wave_engine.BufferRef {
    const bt = b.outputTensor();
    const is_inline = (bt.mtlBuf() == null and (bt.inlinePtr() != null or bt.elemCount() == 0));
    const is_managed = switch (b.rootBoxConst().storage) {
        .managed_payload => true,
        .borrowed => |bw| bw.read_only,
        else => false,
    };
    return root.wave_engine.BufferRef.fromPtr(bt.mtlBuf(), is_inline, is_managed, is_write);
}

/// Explicit input write-access tag for `wavePrepareOp` and `recordCapturedExternalBoxes`:
/// built-in ops pass `.read_only`, while custom Metal kernels pass `.custom_reflected` populated
/// from the compiled pipeline's Metal reflection (`writtenInputsFromPipeline`, #875).
const InputWriteAccess = union(enum) {
    read_only,
    custom_reflected: u32,

    inline fn isWritten(self: InputWriteAccess, idx: usize) bool {
        return switch (self) {
            .read_only => false,
            .custom_reflected => |mask| root.op_contract.isWriteInputSlot(mask, idx),
        };
    }
};

fn wavePrepareOp(
    we: *root.WaveEngine,
    enc: *ext.Encoder,
    inputs: []const *ArrayBox,
    outputs: []const *ArrayBox,
    input_access: InputWriteAccess,
) void {
    if (!we.enabled) return;
    const total = inputs.len + outputs.len;
    var stack_refs: [64]root.wave_engine.BufferRef = undefined;
    var heap_refs: ?[]root.wave_engine.BufferRef = null;
    defer if (heap_refs) |hr| std.heap.c_allocator.free(hr);

    const refs: []root.wave_engine.BufferRef = if (total <= stack_refs.len)
        stack_refs[0..total]
    else blk: {
        const buf = std.heap.c_allocator.alloc(root.wave_engine.BufferRef, total) catch {
            // Conservative fallback on OOM: emit barrier and reset wave state.
            enc.memoryBarrierBuffers();
            we.barrier_count += 1;
            we.reset();
            return;
        };
        heap_refs = buf;
        break :blk buf;
    };

    var idx: usize = 0;
    for (inputs, 0..) |ib, i| {
        refs[idx] = boxToWaveRef(ib, input_access.isWritten(i));
        idx += 1;
    }
    for (outputs) |ob| {
        refs[idx] = boxToWaveRef(ob, true);
        idx += 1;
    }

    if (order_window.forEncoder(enc)) |w| return w.beginOp(enc, refs);
    if (we.prepareOp(refs)) {
        enc.memoryBarrierBuffers();
    }
}

fn wavePrepareGraphReplay(
    we: *root.WaveEngine,
    enc: *ext.Encoder,
    in_boxes: []const *ArrayBox,
    in_is_write: []const bool,
    fresh_outs: []const ?*ArrayBox,
    exec_arena_raw: ?*anyopaque,
    ext_write_bufs: []const *anyopaque,
    mutable_retained_bufs: []const *anyopaque,
    has_managed_retained: bool,
    ext_write_has_managed: bool,
) void {
    if (order_window.forEncoder(enc)) |w| w.flush();
    if (!we.enabled) return;
    var n_outs: usize = 0;
    for (fresh_outs) |opt_ob| {
        if (opt_ob != null) n_outs += 1;
    }
    const total = in_boxes.len + n_outs;
    var stack_refs: [64]root.wave_engine.BufferRef = undefined;
    var heap_refs: ?[]root.wave_engine.BufferRef = null;
    defer if (heap_refs) |hr| std.heap.c_allocator.free(hr);

    const refs: []root.wave_engine.BufferRef = if (total <= stack_refs.len)
        stack_refs[0..total]
    else blk: {
        const buf = std.heap.c_allocator.alloc(root.wave_engine.BufferRef, total) catch {
            enc.memoryBarrierBuffers();
            we.barrier_count += 1;
            we.reset();
            return;
        };
        heap_refs = buf;
        break :blk buf;
    };

    var idx: usize = 0;
    for (in_boxes, 0..) |ib, i| {
        const is_w = i < in_is_write.len and in_is_write[i];
        refs[idx] = boxToWaveRef(ib, is_w);
        idx += 1;
    }
    for (fresh_outs) |opt_ob| {
        const ob = opt_ob orelse continue;
        refs[idx] = boxToWaveRef(ob, true);
        idx += 1;
    }

    const exec_raw: usize = if (exec_arena_raw) |er| @intFromPtr(er) else 0;
    if (we.prepareGraphReplay(
        refs,
        ext_write_bufs,
        mutable_retained_bufs,
        exec_raw,
        has_managed_retained,
        ext_write_has_managed,
    )) {
        enc.memoryBarrierBuffers();
    }
}

fn waveFinishGraphReplay(
    we: *root.WaveEngine,
    enc: *ext.Encoder,
    internal_barriers: u32,
    in_boxes: []const *ArrayBox,
    in_is_write: []const bool,
    fresh_outs: []const ?*ArrayBox,
    exec_arena_raw: ?*anyopaque,
    ext_write_bufs: []const *anyopaque,
    mutable_retained_bufs: []const *anyopaque,
    has_managed_retained: bool,
    ext_write_has_managed: bool,
) void {
    if (!we.enabled) return;
    var n_outs: usize = 0;
    for (fresh_outs) |opt_ob| {
        if (opt_ob != null) n_outs += 1;
    }
    const total = in_boxes.len + n_outs;
    var stack_refs: [64]root.wave_engine.BufferRef = undefined;
    var heap_refs: ?[]root.wave_engine.BufferRef = null;
    defer if (heap_refs) |hr| std.heap.c_allocator.free(hr);

    const refs: []root.wave_engine.BufferRef = if (total <= stack_refs.len)
        stack_refs[0..total]
    else blk: {
        const buf = std.heap.c_allocator.alloc(root.wave_engine.BufferRef, total) catch {
            if (internal_barriers > 0) we.barrier_count += internal_barriers;
            enc.memoryBarrierBuffers();
            we.barrier_count += 1;
            we.reset();
            return;
        };
        heap_refs = buf;
        break :blk buf;
    };

    var idx: usize = 0;
    for (in_boxes, 0..) |ib, i| {
        const is_w = i < in_is_write.len and in_is_write[i];
        refs[idx] = boxToWaveRef(ib, is_w);
        idx += 1;
    }
    for (fresh_outs) |opt_ob| {
        const ob = opt_ob orelse continue;
        refs[idx] = boxToWaveRef(ob, true);
        idx += 1;
    }

    const exec_raw: usize = if (exec_arena_raw) |er| @intFromPtr(er) else 0;
    if (we.finishGraphReplay(
        internal_barriers,
        refs,
        ext_write_bufs,
        mutable_retained_bufs,
        exec_raw,
        has_managed_retained,
        ext_write_has_managed,
    )) {
        enc.memoryBarrierBuffers();
    }
}

pub const ExternalKind = enum(u8) {
    session,
    replay,
};

const OpenHolder = struct {
    cb: ext.CommandBuffer,
    enc: ext.Encoder,
    epoch: u64,
    use_concurrent: bool,
};

const OpenSlot = union(enum) {
    none,
    eager: OpenHolder,
    external: struct {
        h: OpenHolder,
        thread: std.Thread.Id,
        kind: ExternalKind,
        token: u64,
    },
};

const HandlerCtx = struct {
    stream: ?*ActiveStream = null,
    epoch: u64 = EPOCH_NONE,
};

/// Test-only pause hook fired between flushing an existing eager CB and allocating a new external
/// epoch while `ActiveStream.mu` is held (proves S01 ordering under concurrency). Compiled only
/// under `builtin.is_test`.
pub const TestAfterFlushHook = *const fn (stream_id: u8) void;
var g_test_after_flush_hook: ?TestAfterFlushHook = null;

pub fn setTestAfterFlushHookForTest(hook: ?TestAfterFlushHook) void {
    if (comptime !@import("builtin").is_test) @compileError("test-only hook");
    g_test_after_flush_hook = hook;
}

/// Test-only pause hook fired in `ActiveStream.completeEpoch` strictly after `handler_mu`
/// unlocks and before `signalEventCpuOwner` runs on a faulted epoch. Compiled only in tests.
pub const TestAfterHandlerUnlockHook = *const fn () void;
var g_test_after_handler_unlock_hook: ?TestAfterHandlerUnlockHook = null;
var g_test_next_eager_wait_ev: if (builtin.is_test) ?ext.Event else void = if (builtin.is_test) null else {};
var g_test_next_eager_wait_val: if (builtin.is_test) u64 else void = if (builtin.is_test) 0 else {};

pub fn createSharedEventForTest() ext.Error!ext.Event {
    if (comptime !builtin.is_test) @compileError("test-only hook");
    const lease = try RuntimeOwner.acquireOrInit();
    defer lease.release();
    return lease.rt.ctx.dev.createSharedEvent();
}

pub fn armNextEagerWaitEventForTest(ev: ?ext.Event, value: u64) void {
    if (comptime !builtin.is_test) @compileError("test-only hook");
    g_test_next_eager_wait_ev = ev;
    g_test_next_eager_wait_val = value;
}

pub fn setTestAfterHandlerUnlockHookForTest(hook: ?TestAfterHandlerUnlockHook) void {
    if (comptime !@import("builtin").is_test) @compileError("test-only hook");
    g_test_after_handler_unlock_hook = hook;
}

const ActiveStream = struct {
    rt_id: u64 = 0,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    open_cv: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    queue: ext.Stream = undefined,
    residency_stream: ?ext.Stream = null,
    event: ext.Event = undefined,
    hold_ctx: *ext.HoldContext = undefined,
    owns_event: bool = false,
    owns_test_hold_ctx: bool = false,
    next_epoch_counter: std.atomic.Value(u64) = .init(EPOCH_NONE),
    open: OpenSlot = .none,
    open_epoch: std.atomic.Value(u64) = .init(EPOCH_NONE),
    next_hold_token: u64 = 0,
    pending_dispatches: u32 = 0,
    /// Elements of the distinct buffers bound by the open eager CB (`noteBindLocked`).
    pending_elems: u64 = 0,
    cb_has_heavy_op: bool = false,
    cb_has_graph_replay: bool = false,
    prefill_early_kicked: bool = false,
    flush_policy: root.FlushPolicy = root.FlushPolicy.defaults,
    wave_engine: root.WaveEngine = .{},
    /// Puts independent operations of the open eager command buffer next to each other.
    window: ?*order_window.Window = null,
    inflight: [INFLIGHT_RING_LEN]InflightCb = @splat(.{}),
    completed_epoch: std.atomic.Value(u64) = .init(EPOCH_NONE),
    submitted_epoch: std.atomic.Value(u64) = .init(EPOCH_NONE),
    /// The last epoch `mlx_synchronize` waited for.
    synced_epoch: std.atomic.Value(u64) = .init(EPOCH_NONE),
    reaped_epoch: u64 = EPOCH_NONE,
    synced_through: u64 = EPOCH_NONE,

    // Completion handler state (leaf lock `handler_mu`; NEVER acquires `mu`).
    handler_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    handler_cv: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    handled_through: std.atomic.Value(u64) = .init(EPOCH_NONE),
    handled_slots: [INFLIGHT_RING_LEN]u64 = @splat(EPOCH_NONE),
    faulted_slots: [INFLIGHT_RING_LEN]u64 = @splat(EPOCH_NONE),
    handler_ctxs: [INFLIGHT_RING_LEN]HandlerCtx = @splat(.{}),
    /// Sorted ascending list of epochs that completed with a GPU fault or commit/abort failure,
    /// each paired with its own thread-captured Metal diagnostic (never shared across epochs).
    failed_epochs: std.ArrayListUnmanaged(FailedEpoch) = .empty,
    failed_count: std.atomic.Value(usize) = .init(0),

    // Direct-session metadata owned by `ActiveStream` while `open == .external` (`.session`).
    session_early_kick_dispatches: u32 = 0,
    session_early_kicked: bool = false,
    session_total_dispatches: u32 = 0,
    unretained_cb: bool = false,
    /// Set by `RuntimeOwner` teardown before draining active `RuntimeLease` readers so any
    /// waiter blocked on `open_cv` wakes immediately and releases its `RuntimeLease` (`#777` D1).
    shutting_down: std.atomic.Value(bool) = .init(false),

    const FailedEpoch = struct {
        epoch: u64,
        cause_len: u16 = 0,
        cause: [768]u8 = undefined,

        fn fromCause(ep: u64, cause: []const u8) FailedEpoch {
            var out: FailedEpoch = .{ .epoch = ep };
            out.setCause(cause);
            return out;
        }

        fn setCause(self: *FailedEpoch, cause: []const u8) void {
            if (cause.len == 0 or self.cause_len > 0) return;
            const n = @min(cause.len, self.cause.len);
            @memcpy(self.cause[0..n], cause[0..n]);
            self.cause_len = @intCast(n);
        }

        fn slice(self: *const FailedEpoch) []const u8 {
            return self.cause[0..self.cause_len];
        }
    };

    fn initInPlace(
        self: *ActiveStream,
        queue: ext.Stream,
        residency_stream: ?ext.Stream,
        event: ext.Event,
        unretained_cb: bool,
        hold_ctx: *ext.HoldContext,
        flush_policy: root.FlushPolicy,
    ) void {
        const rid = g_next_stream_rt_id.fetchAdd(1, .monotonic) + 1;
        std.debug.assert(rid <= RuntimeEpoch.MAX_RT_ID);
        self.rt_id = rid;
        self.mu = std.c.PTHREAD_MUTEX_INITIALIZER;
        self.open_cv = std.c.PTHREAD_COND_INITIALIZER;
        self.queue = queue;
        self.residency_stream = residency_stream;
        self.event = event;
        self.unretained_cb = unretained_cb;
        self.hold_ctx = hold_ctx;
        self.owns_event = false;
        self.owns_test_hold_ctx = false;
        self.next_epoch_counter = .init(EPOCH_NONE);
        self.open = .none;
        self.open_epoch = .init(EPOCH_NONE);
        self.next_hold_token = 0;
        self.pending_dispatches = 0;
        self.pending_elems = 0;
        self.cb_has_heavy_op = false;
        self.cb_has_graph_replay = false;
        self.prefill_early_kicked = false;
        self.flush_policy = flush_policy;
        self.wave_engine.enabled = false;
        self.wave_engine.reset();
        self.wave_engine.barrier_count = 0;
        self.window = null;
        @memset(&self.inflight, .{});
        self.completed_epoch = .init(EPOCH_NONE);
        self.submitted_epoch = .init(EPOCH_NONE);
        self.synced_epoch = .init(EPOCH_NONE);
        self.reaped_epoch = EPOCH_NONE;
        self.synced_through = EPOCH_NONE;
        self.handler_mu = std.c.PTHREAD_MUTEX_INITIALIZER;
        self.handler_cv = std.c.PTHREAD_COND_INITIALIZER;
        self.handled_through = .init(EPOCH_NONE);
        @memset(&self.handled_slots, EPOCH_NONE);
        @memset(&self.faulted_slots, EPOCH_NONE);
        @memset(&self.handler_ctxs, .{});
        self.failed_epochs = .empty;
        self.failed_count = .init(0);
        self.session_early_kick_dispatches = 0;
        self.session_early_kicked = false;
        self.session_total_dispatches = 0;
        self.shutting_down = .init(false);
    }

    /// Wakes all threads blocked on `open_cv` before `RuntimeOwner` drains active readers (`#777` D1).
    fn signalShuttingDown(self: *ActiveStream) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.shutting_down.store(true, .release);
        _ = std.c.pthread_cond_broadcast(&self.open_cv);
        _ = std.c.pthread_mutex_unlock(&self.mu);
    }

    /// Cleanly discards any orphaned `.external` command buffer left open when `RuntimeOwner`
    /// tears down the `Runtime` (`#777` D2), without requiring caller thread match.
    fn abortExternalForTeardown(self: *ActiveStream) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.open != .external) return;
        const ext_slot = &self.open.external;
        ext_slot.h.enc.end();
        var aborted_cb = ext_slot.h.cb.take();
        const ep = ext_slot.h.epoch;
        aborted_cb.release();
        self.recordFailedEpoch(ep);
        self.completeEpoch(ep, false);
        _ = self.submitted_epoch.fetchMax(ep, .release);
        self.clearOpenSlotLocked();
        self.onExternalSessionReleased();
        _ = std.c.pthread_cond_broadcast(&self.open_cv);
    }

    /// Precondition: the owning `Context` / `Runtime` has already synced streams terminal and
    /// drained all in-flight handlers via `HoldContext.waitForInflightHandlers()`.
    fn deinit(self: *ActiveStream) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        self.syncTerminalLocked();
        _ = std.c.pthread_mutex_unlock(&self.mu);

        std.debug.assert(self.handled_through.load(.acquire) >= self.submitted_epoch.load(.acquire));
        std.debug.assert(self.hold_ctx.inflightHandlers() == 0);

        if (self.window) |w| {
            w.deinit();
            std.heap.c_allocator.destroy(w);
            self.window = null;
        }
        if (self.owns_event) {
            self.event.deinit();
            self.owns_event = false;
        }
        self.failed_epochs.deinit(std.heap.c_allocator);
        _ = std.c.pthread_cond_destroy(&self.handler_cv);
        _ = std.c.pthread_mutex_destroy(&self.handler_mu);
        _ = std.c.pthread_cond_destroy(&self.open_cv);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }

    // ── Single-owner primitive writers (guarded by zigcheck row A4A-7) ───────

    /// Only called under `self.mu` by `openEagerLocked`, `openExternalLocked`, and `replaceExternalLocked`.
    fn nextEpoch(self: *ActiveStream) u64 {
        const next = self.next_epoch_counter.fetchAdd(1, .monotonic) + 1;
        if (next > RuntimeEpoch.MAX_SEQ) @panic("ActiveStream.nextEpoch: sequence overflow");
        return next;
    }

    /// Single owner for opening an opaque `RuntimeEpoch` against this stream's `rt_id` (`#1317`).
    /// Any epoch from a different (dead) runtime resolves to `EPOCH_NONE` (already drained).
    inline fn openRuntimeEpoch(self: *const ActiveStream, ep: RuntimeEpoch) u64 {
        return ep.resolveForRuntime(self.rt_id);
    }

    inline fn tagEpoch(self: *const ActiveStream, seq: u64) RuntimeEpoch {
        return RuntimeEpoch.init(self.rt_id, seq);
    }

    fn currentOpenRuntimeEpochFast(self: *const ActiveStream) RuntimeEpoch {
        return self.tagEpoch(self.currentOpenEpochFast());
    }

    fn openRuntimeEpochLocked(self: *const ActiveStream) RuntimeEpoch {
        return self.tagEpoch(self.openEpochLocked());
    }

    inline fn belongsToStream(self: *const ActiveStream, ep: RuntimeEpoch) bool {
        return self.openRuntimeEpoch(ep) > EPOCH_NONE;
    }

    fn isRuntimeEpochTerminal(self: *ActiveStream, target: RuntimeEpoch) bool {
        return self.isEpochTerminal(self.openRuntimeEpoch(target));
    }

    fn isRuntimeEpochCompleted(self: *ActiveStream, target: RuntimeEpoch) bool {
        return self.isEpochCompleted(self.openRuntimeEpoch(target));
    }

    fn waitForRuntimeEpoch(self: *ActiveStream, target: RuntimeEpoch) ext.Error!void {
        try self.waitForEpoch(self.openRuntimeEpoch(target));
    }

    fn flushAsyncIfRuntimeEpoch(self: *ActiveStream, target: RuntimeEpoch) ext.Error!void {
        try self.flushAsyncIfEpoch(self.openRuntimeEpoch(target));
    }

    fn setOpenSlotLocked(self: *ActiveStream, slot: OpenSlot) void {
        self.open = slot;
        const ep: u64 = switch (slot) {
            .none => EPOCH_NONE,
            .eager => |h| h.epoch,
            .external => |e| e.h.epoch,
        };
        self.open_epoch.store(ep, .release);
    }

    fn clearOpenSlotLocked(self: *ActiveStream) void {
        self.open = .none;
        self.open_epoch.store(EPOCH_NONE, .release);
    }

    fn currentOpenEpochFast(self: *const ActiveStream) u64 {
        return self.open_epoch.load(.acquire);
    }

    fn openEpochLocked(self: *const ActiveStream) u64 {
        return switch (self.open) {
            .none => EPOCH_NONE,
            .eager => |h| h.epoch,
            .external => |e| e.h.epoch,
        };
    }

    fn activeEncoderLocked(self: *ActiveStream) *ext.Encoder {
        return switch (self.open) {
            .eager => |*h| &h.enc,
            .external => |*e| &e.h.enc,
            .none => unreachable,
        };
    }

    fn isOpenLocked(self: *const ActiveStream) bool {
        return self.open != .none;
    }

    fn isEagerOpenLocked(self: *const ActiveStream) bool {
        return self.open == .eager;
    }

    /// Resolves the active `.external` encoder for `token` on the owning thread (`#777` D2).
    fn activeEncoderExternal(self: *ActiveStream, token: u64) ext.Error!*ext.Encoder {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        try self.verifyExternalTokenLocked(token);
        return &self.open.external.h.enc;
    }

    fn externalDispatchCount(self: *ActiveStream, token: u64, fallback: u32) u32 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return switch (self.open) {
            .external => |e| if (e.token == token) self.session_total_dispatches + e.h.enc.dispatch_count else fallback,
            .none, .eager => fallback,
        };
    }

    fn externalBarrierCount(self: *ActiveStream, token: u64, fallback: u32) u32 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return switch (self.open) {
            .external => |e| if (e.token == token) self.wave_engine.barrierCount() else fallback,
            .none, .eager => fallback,
        };
    }

    fn externalIsConcurrent(self: *ActiveStream, token: u64) bool {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return switch (self.open) {
            .external => |e| e.token == token and e.h.use_concurrent and self.wave_engine.enabled,
            .none, .eager => false,
        };
    }

    fn advanceCompletedEpoch(self: *ActiveStream, ep: u64) void {
        if (ep > EPOCH_NONE) {
            _ = self.completed_epoch.fetchMax(ep, .acq_rel);
        }
    }

    fn completedEpochFast(self: *const ActiveStream) u64 {
        return self.completed_epoch.load(.acquire);
    }

    fn effectiveCompletedEpoch(self: *const ActiveStream) u64 {
        return @max(self.completed_epoch.load(.acquire), self.event.signaledValue());
    }

    /// Single owner for CPU-signalling `self.event` (R2-1: only called once every epoch < `ep` is terminal).
    fn signalEventCpuOwner(self: *ActiveStream, ep: u64) void {
        if (ep > EPOCH_NONE) {
            self.event.signalCpu(ep);
            self.advanceCompletedEpoch(ep);
        }
    }

    /// Single owner for encoding a GPU shared-event signal onto a command buffer.
    fn encodeSignalEventOwner(self: *ActiveStream, cb: ext.CommandBuffer, ep: u64) ext.Error!void {
        try cb.signalSharedEvent(self.event, ep);
    }

    /// Hook points for Area 1 PR 2 session ref acquire/release (single plug-in site).
    inline fn onExternalSessionAcquired(_: *ActiveStream) ext.Error!void {}
    inline fn onExternalSessionReleased(_: *ActiveStream) void {}

    // ── Completion handler & two facts: "terminal through E" and "E succeeded" ─

    fn onCmdBufCompleted(ctx_raw: ?*anyopaque, status: c_int) callconv(.c) void {
        const hctx: *HandlerCtx = @ptrCast(@alignCast(ctx_raw orelse return));
        const st = hctx.stream orelse return;
        const ep = hctx.epoch;
        const cause: []const u8 = if (status != 0) st.queue.vt.lastError() else "";
        st.completeEpochWithCause(ep, status == 0, cause);
    }

    /// Insert `ep` (and its per-epoch cause, if any) into the sorted ascending `failed_epochs`
    /// list under `handler_mu`. Never attaches an earlier epoch's error to a different epoch.
    fn recordFailedEpochLocked(self: *ActiveStream, ep: u64, cause: []const u8) void {
        if (ep == EPOCH_NONE) return;
        const items = self.failed_epochs.items;
        var lo: usize = 0;
        var hi: usize = items.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (items[mid].epoch < ep) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo < items.len and items[lo].epoch == ep) {
            items[lo].setCause(cause);
            return;
        }
        self.failed_epochs.insert(std.heap.c_allocator, lo, FailedEpoch.fromCause(ep, cause)) catch {
            // Even on OOM, bump failed_count so readers never falsely report success.
            _ = self.failed_count.fetchAdd(1, .release);
            return;
        };
        _ = self.failed_count.fetchAdd(1, .release);
    }

    fn recordFailedEpoch(self: *ActiveStream, ep: u64) void {
        _ = std.c.pthread_mutex_lock(&self.handler_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.handler_mu);
        self.recordFailedEpochLocked(ep, "");
    }

    /// Attach a synchronous-wait cause to an epoch ONLY if the completion handler already recorded
    /// `ep` as failed. Never inserts a new failed epoch: `completeEpoch` is the single owner of
    /// Fact 2 (`isEpochFailed` / `isEpochSucceeded`).
    fn attachFailedEpochCauseIfFailed(self: *ActiveStream, ep: u64, cause: []const u8) void {
        if (ep == EPOCH_NONE or cause.len == 0 or self.failed_count.load(.acquire) == 0) return;
        _ = std.c.pthread_mutex_lock(&self.handler_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.handler_mu);
        const items = self.failed_epochs.items;
        var lo: usize = 0;
        var hi: usize = items.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (items[mid].epoch < ep) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo < items.len and items[lo].epoch == ep) {
            items[lo].setCause(cause);
        }
    }

    fn copyFailedEpochCause(self: *ActiveStream, ep: u64, out_buf: *[768]u8) []const u8 {
        if (ep == EPOCH_NONE or self.failed_count.load(.acquire) == 0) return "";
        _ = std.c.pthread_mutex_lock(&self.handler_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.handler_mu);
        const items = self.failed_epochs.items;
        var lo: usize = 0;
        var hi: usize = items.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (items[mid].epoch < ep) {
                lo = mid + 1;
            } else if (items[mid].epoch > ep) {
                hi = mid;
            } else {
                const src = items[mid].slice();
                @memcpy(out_buf[0..src.len], src);
                return out_buf[0..src.len];
            }
        }
        return "";
    }

    fn copyFirstFailedCauseInRange(self: *ActiveStream, lo_exclusive: u64, hi_inclusive: u64, out_buf: *[768]u8) []const u8 {
        if (hi_inclusive <= lo_exclusive or self.failed_count.load(.acquire) == 0) return "";
        _ = std.c.pthread_mutex_lock(&self.handler_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.handler_mu);
        const items = self.failed_epochs.items;
        var lo: usize = 0;
        var hi: usize = items.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (items[mid].epoch <= lo_exclusive) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if (lo < items.len and items[lo].epoch <= hi_inclusive) {
            const src = items[lo].slice();
            @memcpy(out_buf[0..src.len], src);
            return out_buf[0..src.len];
        }
        return "";
    }

    fn recordFailedEpochError(self: *ActiveStream, ep: u64) void {
        var cause_buf: [768]u8 = undefined;
        const cause = self.copyFailedEpochCause(ep, &cause_buf);
        recordZigErrorWithCause(ext.Error.CommandBufferExecutionFailed, cause);
    }

    fn recordFailedRangeError(self: *ActiveStream, lo_exclusive: u64, hi_inclusive: u64) void {
        var cause_buf: [768]u8 = undefined;
        const cause = self.copyFirstFailedCauseInRange(lo_exclusive, hi_inclusive, &cause_buf);
        recordZigErrorWithCause(ext.Error.CommandBufferExecutionFailed, cause);
    }

    /// Lock-free fast path (D2): returns `false` without locking when `failed_count == 0`.
    fn isEpochFailed(self: *ActiveStream, ep: u64) bool {
        if (ep == EPOCH_NONE) return false;
        if (self.failed_count.load(.acquire) == 0) return false;
        _ = std.c.pthread_mutex_lock(&self.handler_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.handler_mu);
        const items = self.failed_epochs.items;
        if (items.len == 0) {
            // OOM fallback: failed_count > 0 but list could not record exact epoch -> fail closed.
            return true;
        }
        var lo: usize = 0;
        var hi: usize = items.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (items[mid].epoch < ep) {
                lo = mid + 1;
            } else if (items[mid].epoch > ep) {
                hi = mid;
            } else {
                return true;
            }
        }
        return false;
    }

    /// True iff any epoch in `(lo_exclusive, hi_inclusive]` failed.
    fn hasFailedInRange(self: *ActiveStream, lo_exclusive: u64, hi_inclusive: u64) bool {
        if (hi_inclusive <= lo_exclusive) return false;
        if (self.failed_count.load(.acquire) == 0) return false;
        _ = std.c.pthread_mutex_lock(&self.handler_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.handler_mu);
        const items = self.failed_epochs.items;
        if (items.len == 0) return true;
        // Binary search for first element > lo_exclusive.
        var lo: usize = 0;
        var hi: usize = items.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (items[mid].epoch <= lo_exclusive) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo < items.len and items[lo].epoch <= hi_inclusive;
    }

    /// Records completion of epoch `ep` (`ok == true` for success, `false` for GPU fault/abort),
    /// advances `handled_through` over the contiguous prefix, and CPU-signals any faulted
    /// epoch in that prefix strictly AFTER every earlier epoch is terminal/handled.
    /// Takes ONLY the leaf lock `handler_mu` (never `self.mu`).
    fn completeEpoch(self: *ActiveStream, ep: u64, ok: bool) void {
        self.completeEpochWithCause(ep, ok, "");
    }

    fn completeEpochWithCause(self: *ActiveStream, ep: u64, ok: bool, cause: []const u8) void {
        var to_cpu_signal: u64 = EPOCH_NONE;
        {
            _ = std.c.pthread_mutex_lock(&self.handler_mu);
            defer _ = std.c.pthread_mutex_unlock(&self.handler_mu);

            const cur_ht = self.handled_through.load(.acquire);
            const slot_idx: usize = @intCast(ep & INFLIGHT_RING_MASK);
            const already_handled = (ep == EPOCH_NONE or ep <= cur_ht or self.handled_slots[slot_idx] == ep);
            if (!already_handled) {
                if (!ok) {
                    self.recordFailedEpochLocked(ep, cause);
                    self.faulted_slots[slot_idx] = ep;
                }
                self.handled_slots[slot_idx] = ep;

                var next_ht = cur_ht;
                while (true) {
                    const cand = next_ht + 1;
                    const cidx: usize = @intCast(cand & INFLIGHT_RING_MASK);
                    if (self.handled_slots[cidx] != cand) break;
                    self.handled_slots[cidx] = EPOCH_NONE;
                    if (self.faulted_slots[cidx] == cand) {
                        self.faulted_slots[cidx] = EPOCH_NONE;
                        to_cpu_signal = cand;
                    }
                    next_ht = cand;
                }
                if (next_ht > cur_ht) {
                    self.handled_through.store(next_ht, .release);
                }
            } else if (!ok and ep != EPOCH_NONE) {
                self.recordFailedEpochLocked(ep, cause);
            }
            _ = std.c.pthread_cond_broadcast(&self.handler_cv);
        }

        // `HoldContext.endHandler` runs strictly AFTER this callback returns, so teardown waiting
        // on `HoldContext.waitForInflightHandlers()` never destroys `self.event` while this runs.
        if (comptime @import("builtin").is_test) {
            if (g_test_after_handler_unlock_hook) |hook| hook();
        }
        if (to_cpu_signal > EPOCH_NONE) {
            self.signalEventCpuOwner(to_cpu_signal);
        }
    }

    fn waitUntilHandled(self: *ActiveStream, target_epoch: u64) void {
        if (target_epoch == EPOCH_NONE) return;
        if (self.handled_through.load(.acquire) >= target_epoch) return;
        _ = std.c.pthread_mutex_lock(&self.handler_mu);
        defer _ = std.c.pthread_mutex_unlock(&self.handler_mu);
        while (self.handled_through.load(.acquire) < target_epoch) {
            _ = std.c.pthread_cond_wait(&self.handler_cv, &self.handler_mu);
        }
    }

    /// Fact 1 ("terminal through E"): event value >= E, dense and never ahead of a
    /// running epoch. Used by cross-stream waits and host readback fast paths.
    fn isEpochTerminal(self: *ActiveStream, target_epoch: u64) bool {
        if (target_epoch == EPOCH_NONE) return true;
        if (target_epoch <= self.completedEpochFast()) return true;
        const open_ep = self.currentOpenEpochFast();
        if (open_ep != EPOCH_NONE and target_epoch >= open_ep) return false;
        const hw = self.event.signaledValue();
        if (hw > EPOCH_NONE) self.advanceCompletedEpoch(hw);
        return target_epoch <= hw;
    }

    /// Alias kept for existing terminal-fact readers (pool, const rings, deferred frees).
    fn isEpochCompleted(self: *ActiveStream, target_epoch: u64) bool {
        return self.isEpochTerminal(target_epoch);
    }

    /// Fact 2 ("E succeeded"): `handled_through >= E` and `E` is not in `failed_epochs`.
    /// Used by host reads (`ensureHostReadable`, `mlx_array_eval`, `mlx_synchronize`, scalar reads).
    fn isEpochSucceeded(self: *ActiveStream, target_epoch: u64) bool {
        if (target_epoch == EPOCH_NONE) return true;
        if (self.handled_through.load(.acquire) < target_epoch) return false;
        return !self.isEpochFailed(target_epoch);
    }

    fn reapCompletedSlotsLocked(self: *ActiveStream, completed_ep: u64) void {
        const cur_ht = self.handled_through.load(.acquire);
        for (&self.inflight) |*slot| {
            if (slot.cb) |cb_val| {
                // Only reap slots once BOTH terminal and handled (handler done with HandlerCtx).
                if (slot.epoch <= completed_ep and slot.epoch <= cur_ht) {
                    var rel_cb = cb_val;
                    slot.* = .{};
                    rel_cb.release();
                }
            }
        }
    }

    /// D1 exclusive hold wait under `self.mu`: blocks another thread while `self.open` is `.external`.
    /// Aborts with `UnsupportedOperation` if `RuntimeOwner` signalled teardown (`#777` D1).
    fn waitWhileOtherThreadHoldsExternalLocked(self: *ActiveStream) ext.Error!void {
        const me = std.Thread.getCurrentId();
        while (true) {
            if (self.shutting_down.load(.acquire)) return ext.Error.UnsupportedOperation;
            switch (self.open) {
                .external => |e| {
                    if (e.thread == me) return;
                    _ = std.c.pthread_cond_wait(&self.open_cv, &self.mu);
                },
                .none, .eager => return,
            }
        }
    }

    /// Unified `openEager`.
    /// Open-slot table:
    /// - `none` -> `eager(n+1)`
    /// - `eager(e)` -> same
    /// - `external(e, t)` by `t` -> same (encodes into the caller's active external session)
    /// - `external(e, t)` by another thread -> waits on `open_cv` until `none` (D1)
    fn openEagerLocked(self: *ActiveStream) ext.Error!void {
        try self.waitWhileOtherThreadHoldsExternalLocked();

        if (self.open == .external or self.open == .eager) {
            return;
        }

        var cb = try ext.CommandBuffer.beginTimelineWithHoldContext(self.queue, self.unretained_cb, self.hold_ctx);
        errdefer cb.release();
        // An MLX operation's wait blocks at once, as stock MLX's does. Native sessions keep the bounded spin.
        cb.wait_spin_ns = 0;
        if (comptime builtin.is_test) {
            if (g_test_next_eager_wait_ev) |ev| {
                g_test_next_eager_wait_ev = null;
                try cb.waitSharedEvent(ev, g_test_next_eager_wait_val);
            }
        }

        const use_concurrent = true;
        var enc = try cb.beginComputeConcurrent();
        if (self.window) |w| w.open(&enc);
        const ep = self.nextEpoch();
        self.setOpenSlotLocked(.{ .eager = .{
            .cb = cb,
            .enc = enc,
            .epoch = ep,
            .use_concurrent = use_concurrent,
        } });
        self.pending_dispatches = 0;
        self.pending_elems = 0;
        self.cb_has_heavy_op = false;
        self.cb_has_graph_replay = false;
        self.wave_engine.enabled = barrierTrackingEnabled(use_concurrent);
        self.wave_engine.reset();
    }

    /// Open-slot event `openExternal(kind)`:
    /// - `none` -> `external(n+1, me, kind, token)`
    /// - `eager(e)` -> flush `e`, then `external(e+1, me, kind, token)`
    /// - `external(e, me)` -> refused `UnsupportedOperation` (S02)
    /// - `external(e, other)` -> waits on `open_cv` until `none` (D1)
    fn openExternal(
        self: *ActiveStream,
        kind: ExternalKind,
        use_concurrent: bool,
        early_kick_override: ?u32,
    ) ext.Error!u64 {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.openExternalLocked(kind, use_concurrent, early_kick_override);
    }

    fn openExternalLocked(
        self: *ActiveStream,
        kind: ExternalKind,
        use_concurrent: bool,
        early_kick_override: ?u32,
    ) ext.Error!u64 {
        const me = std.Thread.getCurrentId();
        while (true) {
            if (self.shutting_down.load(.acquire)) return ext.Error.UnsupportedOperation;
            switch (self.open) {
                .none => break,
                .eager => {
                    try self.flushEagerLocked();
                    if (comptime @import("builtin").is_test) {
                        if (g_test_after_flush_hook) |hook| hook(0);
                    }
                },
                .external => |e| {
                    if (e.thread == me) return ext.Error.UnsupportedOperation; // S02
                    _ = std.c.pthread_cond_wait(&self.open_cv, &self.mu); // D1
                },
            }
        }

        try self.onExternalSessionAcquired();
        errdefer self.onExternalSessionReleased();

        var cb = try ext.CommandBuffer.beginWithHoldContext(self.queue, self.unretained_cb, self.hold_ctx);
        errdefer cb.release();
        const enc = if (use_concurrent)
            try cb.beginComputeConcurrent()
        else
            try cb.beginCompute();

        const ep = self.nextEpoch();
        self.next_hold_token += 1;
        if (self.next_hold_token == 0) self.next_hold_token = 1;
        const token = self.next_hold_token;

        self.setOpenSlotLocked(.{ .external = .{
            .h = .{
                .cb = cb,
                .enc = enc,
                .epoch = ep,
                .use_concurrent = use_concurrent,
            },
            .thread = me,
            .kind = kind,
            .token = token,
        } });
        self.session_early_kick_dispatches = early_kick_override orelse
            if (kind == .session) self.flush_policy.direct_early_kick_dispatches else 0;
        self.session_early_kicked = false;
        self.session_total_dispatches = 0;
        self.wave_engine.enabled = barrierTrackingEnabled(use_concurrent);
        self.wave_engine.reset();
        self.wave_engine.barrier_count = 0;
        return token;
    }

    fn verifyExternalTokenLocked(self: *const ActiveStream, token: u64) ext.Error!void {
        if (token == 0) return ext.Error.UnsupportedOperation;
        switch (self.open) {
            .external => |e| {
                if (e.token != token or e.thread != std.Thread.getCurrentId()) {
                    return ext.Error.UnsupportedOperation;
                }
            },
            .none, .eager => return ext.Error.UnsupportedOperation,
        }
    }

    /// Commits current external epoch `e` (optionally waiting for completion) and immediately
    /// opens replacement external epoch `e+1` under the same hold `token` (`earlyKick` / `flushInSession`).
    fn replaceExternalLocked(self: *ActiveStream, token: u64, wait_completed: bool) ext.Error!void {
        try self.verifyExternalTokenLocked(token);
        const ext_slot = &self.open.external;
        const kind = ext_slot.kind;
        const use_concurrent = ext_slot.h.use_concurrent;
        const me = ext_slot.thread;

        self.session_total_dispatches += ext_slot.h.enc.dispatch_count;
        ext_slot.h.enc.end();
        var cur_cb = ext_slot.h.cb.take();
        const cur_ep = ext_slot.h.epoch;

        // Commit `cur_ep` before allocating `cur_ep + 1`.
        self.commitAndTrackLocked(&cur_cb, cur_ep) catch |e| {
            // Current CB could not be committed (already failed+handled inside commitAndTrackLocked).
            self.clearOpenSlotLocked();
            self.onExternalSessionReleased();
            _ = std.c.pthread_cond_broadcast(&self.open_cv);
            return e;
        };

        if (wait_completed) {
            _ = self.makeCommittedEpochTerminalAndHandledLocked(cur_ep, false);
            self.prefill_early_kicked = false;
            if (self.isEpochFailed(cur_ep)) {
                self.recordFailedEpochError(cur_ep);
                self.clearOpenSlotLocked();
                self.onExternalSessionReleased();
                _ = std.c.pthread_cond_broadcast(&self.open_cv);
                return ext.Error.CommandBufferExecutionFailed;
            }
        }

        // Open replacement CB at `cur_ep + 1`.
        var next_cb = ext.CommandBuffer.beginWithHoldContext(self.queue, self.unretained_cb, self.hold_ctx) catch |e| {
            self.clearOpenSlotLocked();
            self.onExternalSessionReleased();
            _ = std.c.pthread_cond_broadcast(&self.open_cv);
            return e;
        };
        const next_enc = (if (use_concurrent)
            next_cb.beginComputeConcurrent()
        else
            next_cb.beginCompute()) catch |e| {
            next_cb.release();
            self.clearOpenSlotLocked();
            self.onExternalSessionReleased();
            _ = std.c.pthread_cond_broadcast(&self.open_cv);
            return e;
        };
        const next_ep = self.nextEpoch();
        self.setOpenSlotLocked(.{ .external = .{
            .h = .{
                .cb = next_cb,
                .enc = next_enc,
                .epoch = next_ep,
                .use_concurrent = use_concurrent,
            },
            .thread = me,
            .kind = kind,
            .token = token,
        } });
        self.wave_engine.reset();
    }

    fn maybeEarlyKickExternal(self: *ActiveStream, token: u64) ext.Error!void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.session_early_kicked or self.session_early_kick_dispatches == 0) return;
        switch (self.open) {
            .external => |e| {
                if (e.token != token) return;
                if (e.h.enc.dispatch_count < self.session_early_kick_dispatches) return;
            },
            .none, .eager => return,
        }
        self.session_early_kicked = true;
        try self.replaceExternalLocked(token, false);
    }

    fn flushInSessionExternal(self: *ActiveStream, token: u64) ext.Error!void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        try self.replaceExternalLocked(token, true);
    }

    /// Commits the open `.external` slot (validating `token`) and transitions `open -> .none`.
    fn commitExternal(self: *ActiveStream, token: u64, wait_completed: bool) ext.Error!struct { committed_epoch: RuntimeEpoch, timing: ext.GpuTiming } {
        var ep: u64 = EPOCH_NONE;
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            try self.verifyExternalTokenLocked(token);
            const ext_slot = &self.open.external;
            self.session_total_dispatches += ext_slot.h.enc.dispatch_count;
            ext_slot.h.enc.end();
            var cb = ext_slot.h.cb.take();
            ep = ext_slot.h.epoch;

            // Commit BEFORE releasing the open slot so E1 queue order is strict against D1 waiters.
            self.commitAndTrackLocked(&cb, ep) catch |e| {
                self.clearOpenSlotLocked();
                self.onExternalSessionReleased();
                _ = std.c.pthread_cond_broadcast(&self.open_cv);
                return e;
            };
            self.clearOpenSlotLocked();
            self.onExternalSessionReleased();
            _ = std.c.pthread_cond_broadcast(&self.open_cv);
        }

        const tagged = self.tagEpoch(ep);
        if (wait_completed) {
            const timing = try self.waitForEpochSucceededWithTiming(ep);
            return .{ .committed_epoch = tagged, .timing = timing };
        }
        return .{ .committed_epoch = tagged, .timing = .{} };
    }

    /// Commits a queue-ordered, signal-only command buffer for an aborted epoch `ep` so the GPU
    /// signals `ep` strictly after `ep - 1` completes (R2-1, S07). Returns `true` if committed.
    fn commitSignalOnlyAbortLocked(self: *ActiveStream, ep: u64) bool {
        var sig_cb = ext.CommandBuffer.beginWithHoldContext(self.queue, true, self.hold_ctx) catch return false;
        self.commitAndTrackLocked(&sig_cb, ep) catch {
            // `commitAndTrackLocked` already released `sig_cb` and recorded failure on error.
            return true;
        };
        return true;
    }

    /// Aborts the open `.external` slot (validating `token`): releases the aborted CB without
    /// committing its work, records `failed(e)`, preserves R2-1 queue order with a signal-only
    /// buffer (or waits for `e-1` terminal + handled before CPU-signalling `e`), and transitions
    /// `open -> .none`.
    fn abortExternal(self: *ActiveStream, token: u64) ext.Error!void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        try self.verifyExternalTokenLocked(token);
        const ext_slot = &self.open.external;
        ext_slot.h.enc.end();
        var aborted_cb = ext_slot.h.cb.take();
        const ep = ext_slot.h.epoch;
        aborted_cb.release();

        // Record failure immediately so any reader observing `ep` sees `failed(ep)` (S07, D2).
        self.recordFailedEpoch(ep);

        // Preserve R2-1: signal `ep` strictly after `ep - 1` via a queue-ordered signal-only CB;
        // if that CB cannot be created, make `ep - 1` terminal + handled, then CPU-signal `ep`.
        if (!self.commitSignalOnlyAbortLocked(ep)) {
            if (ep > 1) {
                _ = self.makeCommittedEpochTerminalAndHandledLocked(ep - 1, false);
            }
            self.completeEpoch(ep, false);
            _ = self.submitted_epoch.fetchMax(ep, .release);
        }

        self.clearOpenSlotLocked();
        self.onExternalSessionReleased();
        _ = std.c.pthread_cond_broadcast(&self.open_cv);
    }

    inline fn currentCbLimit(self: *const ActiveStream) u32 {
        return self.flush_policy.limitFor(
            self.cb_has_heavy_op,
            self.prefill_early_kicked,
            self.cb_has_graph_replay,
        );
    }

    /// Counts a box the open eager CB is about to bind, once per root buffer and CB, as stock's
    /// `CommandEncoder::set_input_array` does. Call it before `markUsed` / `markWritten`.
    inline fn noteBindLocked(self: *ActiveStream, box: *ArrayBox, ep: RuntimeEpoch) void {
        if (!self.flush_policy.usesMlxRule()) return;
        if (box.rootBox().use_epochs[0].load(.monotonic).eql(ep)) return;
        self.pending_elems += box.meta().elemCount();
    }

    fn noteSynchronized(self: *ActiveStream) void {
        self.synced_epoch.store(self.submitted_epoch.load(.acquire), .release);
    }

    /// Nothing opened or submitted since the last `mlx_synchronize`.
    fn idleSinceSynchronize(self: *ActiveStream) bool {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.open == .none and
            self.submitted_epoch.load(.acquire) == self.synced_epoch.load(.acquire);
    }

    inline fn shouldFlushEagerLocked(self: *const ActiveStream) bool {
        return self.flush_policy.shouldFlush(
            self.pending_dispatches,
            self.pending_elems,
            self.cb_has_heavy_op,
            self.prefill_early_kicked,
            self.cb_has_graph_replay,
        );
    }

    /// Wait for an occupied ring slot `old_ep` to become BOTH terminal and handled before reusing
    /// `slot_idx`. On S05 (faulted old buffer in busy slot), records `failed(old_ep)` and NEVER
    /// drops the new command buffer.
    fn drainBusyRingSlotLocked(self: *ActiveStream, slot_idx: usize) void {
        if (self.inflight[slot_idx].cb != null) {
            const old_ep = self.inflight[slot_idx].epoch;
            _ = self.makeCommittedEpochTerminalAndHandledLocked(old_ep, false);
        }
    }

    /// The owner's ONLY commit path (§3):
    /// 1. Drain busy ring slot `slot_idx` (S05: never drop the new CB).
    /// 2. Register the completion callback (every backend installs the mandatory hook in `commitAsync`).
    /// 3. Encode `signal(ep)` + commit residency.
    /// 4. Commit async + place in inflight ring.
    fn commitAndTrackLocked(self: *ActiveStream, cb_ptr: *ext.CommandBuffer, ep: u64) ext.Error!void {
        var cb = cb_ptr.take();
        const slot_idx: usize = @intCast(ep & INFLIGHT_RING_MASK);

        // 1. Drain any earlier occupant of `slot_idx` so `handler_ctxs[slot_idx]` is 100% idle.
        self.drainBusyRingSlotLocked(slot_idx);

        // 2. Register completed handler BEFORE commit (while CB is still `.recording`).
        self.handler_ctxs[slot_idx] = .{ .stream = self, .epoch = ep };
        cb.addCompletedHandler(onCmdBufCompleted, &self.handler_ctxs[slot_idx]) catch |e| {
            cb.release();
            if (ep > 1) {
                _ = self.makeCommittedEpochTerminalAndHandledLocked(ep - 1, false);
            }
            self.completeEpoch(ep, false);
            _ = self.submitted_epoch.fetchMax(ep, .release);
            return e;
        };

        // 3. Encode GPU `signal(ep)` + commit residency.
        self.encodeSignalEventOwner(cb, ep) catch |e| {
            cb.release();
            if (ep > 1) {
                _ = self.makeCommittedEpochTerminalAndHandledLocked(ep - 1, false);
            }
            self.completeEpoch(ep, false);
            _ = self.submitted_epoch.fetchMax(ep, .release);
            return e;
        };
        if (self.residency_stream) |rs| {
            rs.commitResidency();
        }

        // 4. Commit async and record in inflight ring.
        //    Handler counting is owned solely by `HoldContext` inside `CommandBuffer.commitAsync`.
        cb.commitAsync() catch |e| {
            cb.release();
            if (ep > 1) {
                _ = self.makeCommittedEpochTerminalAndHandledLocked(ep - 1, false);
            }
            self.completeEpoch(ep, false);
            _ = self.submitted_epoch.fetchMax(ep, .release);
            return e;
        };

        self.inflight[slot_idx] = .{ .epoch = ep, .cb = cb };
        _ = self.submitted_epoch.fetchMax(ep, .release);

        const hw_done = self.event.signaledValue();
        if (hw_done > self.reaped_epoch) {
            self.advanceCompletedEpoch(hw_done);
            self.reapCompletedSlotsLocked(hw_done);
            self.reaped_epoch = hw_done;
        }
    }

    /// Flushes ONLY an `.eager` open slot (`none` and `.external` are no-ops per open-slot table).
    fn flushEagerLocked(self: *ActiveStream) ext.Error!void {
        switch (self.open) {
            .none, .external => return,
            .eager => |*h| {
                h.enc.end();
                var cb = h.cb.take();
                const ep = h.epoch;
                self.clearOpenSlotLocked();
                const was_heavy = self.cb_has_heavy_op;
                self.pending_dispatches = 0;
                self.pending_elems = 0;
                self.cb_has_heavy_op = false;
                self.cb_has_graph_replay = false;
                if (was_heavy) {
                    self.prefill_early_kicked = true;
                }
                self.wave_engine.reset();
                self.wave_engine.barrier_count = 0;
                try self.commitAndTrackLocked(&cb, ep);
            },
        }
    }

    fn drainAllInflightTerminalLocked(self: *ActiveStream) void {
        const last_sub = self.submitted_epoch.load(.acquire);
        if (last_sub > EPOCH_NONE) {
            _ = self.makeCommittedEpochTerminalAndHandledLocked(last_sub, false);
        }
    }

    /// Drains eager + inflight CBs to terminal + handled without swallowing wait failures.
    fn syncTerminalLocked(self: *ActiveStream) void {
        self.flushEagerLocked() catch |e| {
            recordZigError(e);
        };
        self.prefill_early_kicked = false;
        self.drainAllInflightTerminalLocked();
    }

    fn syncLocked(self: *ActiveStream) ext.Error!void {
        const prev_synced = self.synced_through;
        try self.flushEagerLocked();
        self.prefill_early_kicked = false;
        self.drainAllInflightTerminalLocked();
        const target_ep = self.submitted_epoch.load(.acquire);
        self.synced_through = target_ep;
        if (self.hasFailedInRange(prev_synced, target_ep)) {
            self.recordFailedRangeError(prev_synced, target_ep);
            return ext.Error.CommandBufferExecutionFailed;
        }
    }

    fn flushAsync(self: *ActiveStream) ext.Error!void {
        if (self.currentOpenEpochFast() == EPOCH_NONE) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        try self.flushEagerLocked();
    }

    fn flushAsyncIfEpoch(self: *ActiveStream, target_epoch: u64) ext.Error!void {
        if (target_epoch == EPOCH_NONE) return;
        if (self.currentOpenEpochFast() == EPOCH_NONE) return;
        if (self.isEpochTerminal(target_epoch)) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        switch (self.open) {
            .eager => |h| {
                if (target_epoch >= h.epoch) {
                    try self.flushEagerLocked();
                }
            },
            .none, .external => {},
        }
    }

    fn sync(self: *ActiveStream) ext.Error!void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        try self.syncLocked();
    }

    fn syncTerminal(self: *ActiveStream) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.syncTerminalLocked();
    }

    fn syncAll(self: *ActiveStream) ext.Error!void {
        return self.sync();
    }

    /// Single owner for making every committed epoch up through `target_epoch` (`<= submitted_epoch`)
    /// BOTH terminal (Fact 1) AND handled (`handled_through >= target_epoch`) under `self.mu`.
    ///
    /// Walks strictly in ascending epoch order (`handled_through + 1 .. target_epoch`). Every
    /// committed command buffer completes through the mandatory completion hook (`onCmdBufCompleted`),
    /// which advances `handled_through` and CPU-signals on fault so `waitUntilHandled` always terminates.
    fn makeCommittedEpochTerminalAndHandledLocked(
        self: *ActiveStream,
        target_epoch: u64,
        want_timing: bool,
    ) ext.GpuTiming {
        var timing: ext.GpuTiming = .{};
        if (target_epoch == EPOCH_NONE) return timing;

        while (true) {
            const ht = self.handled_through.load(.acquire);
            if (ht >= target_epoch and self.isEpochTerminal(target_epoch)) {
                if (want_timing) {
                    const tidx: usize = @intCast(target_epoch & INFLIGHT_RING_MASK);
                    if (self.inflight[tidx].cb != null and self.inflight[tidx].epoch == target_epoch) {
                        var tcb = self.inflight[tidx].cb.?;
                        self.inflight[tidx] = .{};
                        timing = tcb.wait() catch .{};
                    }
                }
                const done = self.completedEpochFast();
                self.reapCompletedSlotsLocked(done);
                if (done > self.reaped_epoch) self.reaped_epoch = done;
                return timing;
            }

            const ep = if (ht < target_epoch) ht + 1 else target_epoch;
            const slot_idx: usize = @intCast(ep & INFLIGHT_RING_MASK);
            if (self.inflight[slot_idx].cb != null and self.inflight[slot_idx].epoch == ep) {
                var wait_cb = self.inflight[slot_idx].cb.?;
                self.inflight[slot_idx] = .{};
                const need_wait = !self.isEpochTerminal(ep) or (want_timing and ep == target_epoch);
                var wait_cause_buf: [768]u8 = undefined;
                var wait_cause_len: usize = 0;
                if (need_wait) {
                    if (wait_cb.wait()) |t| {
                        if (want_timing and ep == target_epoch) timing = t;
                    } else |e| {
                        if (e == error.CommandBufferExecutionFailed) {
                            const cause = self.queue.vt.lastError();
                            const n = @min(cause.len, wait_cause_buf.len);
                            @memcpy(wait_cause_buf[0..n], cause[0..n]);
                            wait_cause_len = n;
                        } else {
                            recordZigError(e);
                        }
                        // Installed handler records fault + CPU-signal; waitUntilHandled guarantees terminal.
                    }
                } else {
                    wait_cb.release();
                }
                self.waitUntilHandled(ep);
                if (wait_cause_len > 0) {
                    self.attachFailedEpochCauseIfFailed(ep, wait_cause_buf[0..wait_cause_len]);
                }
                self.advanceCompletedEpoch(ep);
                self.prefill_early_kicked = false;
            } else {
                // Slot already removed (or never had an inflight CB): wait for installed handler.
                self.waitUntilHandled(ep);
                self.advanceCompletedEpoch(ep);
            }
        }
    }

    /// Wait table (§3) — blocking wait until `target_epoch` is terminal (Fact 1).
    /// Handles every target state:
    /// - terminal -> return
    /// - committed -> wait via `makeCommittedEpochTerminalAndHandledLocked`
    /// - `eager(e)` open -> flush, then wait
    /// - `external(e, t)` by `t` -> `flushInSession`, then wait
    /// - `external(e, t)` by another thread -> wait on `open_cv` until closed/committed, then wait
    /// Guaranteed to return ONLY once `target_epoch` is terminal (safe for release paths; no `catch {}`).
    fn waitForEpochTerminal(self: *ActiveStream, target_epoch: u64) void {
        if (target_epoch == EPOCH_NONE) return;
        if (self.isEpochTerminal(target_epoch)) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        _ = self.waitForEpochTerminalLocked(target_epoch, false) catch {};
    }

    fn waitForEpochTerminalLocked(self: *ActiveStream, target_epoch: u64, want_timing: bool) ext.Error!ext.GpuTiming {
        const me = std.Thread.getCurrentId();
        while (true) {
            if (!want_timing and self.isEpochTerminal(target_epoch) and self.handled_through.load(.acquire) >= target_epoch) {
                const done = self.completedEpochFast();
                self.reapCompletedSlotsLocked(done);
                if (done > self.reaped_epoch) self.reaped_epoch = done;
                return .{};
            }
            switch (self.open) {
                .none => {},
                .eager => {
                    // Always flush any open eager CB before blocking so the GPU stays busy and
                    // `target_epoch` is committed if it belongs to this CB.
                    self.flushEagerLocked() catch |e| {
                        recordZigError(e);
                    };
                },
                .external => |e| {
                    if (target_epoch >= e.h.epoch) {
                        if (e.thread == me) {
                            // Holder waiting on its own open external epoch: flush in session.
                            self.replaceExternalLocked(e.token, true) catch |err| {
                                recordZigError(err);
                            };
                            continue;
                        } else {
                            // Another thread waiting on an open external epoch: wake cleanly on teardown (#777 D1).
                            if (self.shutting_down.load(.acquire)) return ext.Error.UnsupportedOperation;
                            _ = std.c.pthread_cond_wait(&self.open_cv, &self.mu);
                            continue;
                        }
                    }
                },
            }
            if (target_epoch <= self.submitted_epoch.load(.acquire)) {
                return self.makeCommittedEpochTerminalAndHandledLocked(target_epoch, want_timing);
            }
            if (self.shutting_down.load(.acquire)) return ext.Error.UnsupportedOperation;
            // Wait if `target_epoch` is still being opened/submitted by another thread.
            _ = std.c.pthread_cond_wait(&self.open_cv, &self.mu);
        }
    }

    fn waitForEpochSucceededWithTiming(self: *ActiveStream, target_epoch: u64) ext.Error!ext.GpuTiming {
        if (target_epoch == EPOCH_NONE) return .{};
        var timing: ext.GpuTiming = .{};
        if (!self.isEpochSucceeded(target_epoch)) {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            timing = try self.waitForEpochTerminalLocked(target_epoch, true);
        }
        if (self.isEpochFailed(target_epoch)) {
            self.recordFailedEpochError(target_epoch);
            return ext.Error.CommandBufferExecutionFailed;
        }
        return timing;
    }

    /// Blocking wait for Fact 2 ("E succeeded"): waits until `target_epoch` is terminal AND
    /// handled, returning `CommandBufferExecutionFailed` if `target_epoch` failed or was aborted.
    fn waitForEpoch(self: *ActiveStream, target_epoch: u64) ext.Error!void {
        _ = try self.waitForEpochSucceededWithTiming(target_epoch);
    }

    /// Wait ONLY on an already-committed GPU epoch (`target_epoch <= submitted_epoch`), without
    /// ever flushing an open CB. Used by `SlabPool` memory backpressure.
    fn waitForCommittedEpoch(self: *ActiveStream, target_epoch: u64) void {
        if (target_epoch == EPOCH_NONE) return;
        if (self.isEpochTerminal(target_epoch)) return;
        if (target_epoch > self.submitted_epoch.load(.acquire)) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        if (self.isEpochTerminal(target_epoch) and self.handled_through.load(.acquire) >= target_epoch) return;
        if (target_epoch > self.submitted_epoch.load(.acquire)) return;
        _ = self.makeCommittedEpochTerminalAndHandledLocked(target_epoch, false);
    }
};

/// MLX operations commit as stock MLX does.
fn streamFlushPolicy(dev: root.Device) root.FlushPolicy {
    return switch (dev.info.skuTier()) {
        .max, .ultra => .forChip(true),
        .base, .pro => .forChip(false),
    };
}

const Runtime = struct {
    ctx: root.Context,
    pool: *root.pool.SlabPool,
    tiny_ring: ?*ConstRingCore = null,
    med_ring: ?*ConstRingCore = null,
    streams: [MAX_GPU_STREAMS]ActiveStream,
    shutting_down: std.atomic.Value(bool),
    // MLX's allocator memory limit. Wired residency limit lives solely on `DeviceFacts.ledger` (`#1121` P3).
    memory_limit: std.atomic.Value(usize),

    fn initInPlace(self: *Runtime, ctx_val: root.Context) ext.Error!void {
        self.ctx = ctx_val;
        if (self.ctx.id == 0) self.ctx.id = root.Context.nextId();
        errdefer self.ctx.deinit();
        self.pool = try self.ctx.createPool(std.heap.c_allocator);
        errdefer self.pool.deinit();
        _ = self.pool.warmBufferPool(self.ctx.dev.env.warm_pool_bytes);
        self.tiny_ring = ConstRingCore.create(&self.ctx, TINY_CONST_SLOT_BYTES, TINY_CONST_NUM_SLOTS);
        errdefer if (self.tiny_ring) |tr| tr.deinit(&self.ctx);
        self.med_ring = ConstRingCore.create(&self.ctx, MED_CONST_SLOT_BYTES, MED_CONST_NUM_SLOTS);
        errdefer if (self.med_ring) |mr| mr.deinit(&self.ctx);
        self.shutting_down = .init(false);
        const memory_default = defaultMemoryLimit(self.ctx.holdContext().budgetBytes());
        self.memory_limit = .init(memory_default);
        // MLX's default cache limit is its memory limit (max_pool_size_ = block_limit_).
        _ = self.pool.setCacheLimit(memory_default);
        var stream_ev = try self.ctx.dev.createEvent();
        errdefer stream_ev.deinit();
        if (g_next_stream_rt_id.load(.monotonic) >= RuntimeEpoch.MAX_RT_ID) return ext.Error.UnsupportedOperation;
        self.streams[0].initInPlace(
            self.ctx.queue,
            self.ctx.queue,
            stream_ev,
            self.ctx.dev.env.unretained_cb,
            self.ctx.holdContext(),
            streamFlushPolicy(self.ctx.dev),
        );
        self.streams[0].owns_event = true;
        const window = try std.heap.c_allocator.create(order_window.Window);
        window.init(self.ctx.queue.vt, &self.streams[0].wave_engine, order_window.EAGER_CAP);
        self.streams[0].window = window;
        self.pool.setBackpressure(
            &g_active_bytes,
            &self.memory_limit,
            self,
            &Runtime.backpressureFlush,
        );
    }

    fn backpressureFlush(ctx: *anyopaque) void {
        if (tls_session != null) return;
        const self: *Runtime = @ptrCast(@alignCast(ctx));
        if (self.shutting_down.load(.acquire)) return;
        self.streams[0].flushAsync() catch {};
    }

    fn quiesceForTeardown(self: *Runtime) void {
        // 1. Clear backpressure, stop new commits, and cleanly discard any orphaned `.external`
        //    session left open across teardown (`#777` D2).
        self.pool.setBackpressure(null, null, null, null);
        self.shutting_down.store(true, .release);
        for (&self.streams) |*st| {
            st.abortExternalForTeardown();
        }
        // 2. Sync all streams terminal while the owner gate is still open.
        self.syncAllStreamsTerminal();
        // 3. Close the owner gate (blocks until any active `withOwner` exits, and refuses all
        //    subsequent `withOwner` / `beginHandler` entries).
        self.ctx.holdContext().closeOwner();
        // 4. Wait for every completion handler admitted before step 3.
        self.ctx.waitForInflightHandlers();
    }

    fn finishDestroyAfterQuiesce(self: *Runtime) void {
        // 5. Destroy stream, ring cores, MemPool core, and Context (owner teardown).
        self.streams[0].deinit();
        if (self.med_ring) |mr| {
            mr.deinit(&self.ctx);
            self.med_ring = null;
        }
        if (self.tiny_ring) |tr| {
            tr.deinit(&self.ctx);
            self.tiny_ring = null;
        }
        const wide_freed = self.pool.deinitReportingWideFreed();
        if (wide_freed > 0) noteFreeBytes(wide_freed);
        // Reset the shared per-device ledger's wired_limit back to full budget and clear explicit
        // history so a tight `mlx_set_wired_limit` cannot outlive this Runtime.
        if (self.ctx.holdContext().ledger) |led| {
            led.resetWiredLimitToDefault();
        }
        self.ctx.deinit();
    }

    fn deinitInPlace(self: *Runtime) void {
        self.quiesceForTeardown();
        self.finishDestroyAfterQuiesce();
    }

    fn destroyHeap(self: *Runtime) void {
        if (comptime @import("builtin").is_test) {
            // Poison and quarantine destroyed Runtimes in test builds so any UAF traps
            // deterministically instead of silently reading reused heap memory.
            const bytes: [*]u8 = @ptrCast(self);
            @memset(bytes[0..@sizeOf(Runtime)], 0xDD);
            return;
        }
        std.heap.c_allocator.destroy(self);
    }

    fn syncAllStreamsTerminal(self: *Runtime) void {
        self.streams[0].syncTerminal();
    }

    fn syncAllStreams(self: *Runtime) ext.Error!void {
        try self.streams[0].sync();
    }

    fn waitForEpochs(self: *Runtime, eps: RuntimeEpochVec) ext.Error!void {
        if (!eps[0].isNone()) {
            try self.streams[0].waitForRuntimeEpoch(eps[0]);
        }
    }

    fn flushEpochs(self: *Runtime, eps: RuntimeEpochVec) ext.Error!void {
        if (!eps[0].isNone()) {
            try self.streams[0].flushAsyncIfRuntimeEpoch(eps[0]);
        }
    }
};

/// Single authoritative owner of global `Runtime` lifetime (`#777` D1).
/// All access to the global `*Runtime` goes through scoped `RuntimeLease` values; teardown
/// sets `TEARING_DOWN`, wakes `ActiveStream.open_cv` waiters, and drains `active_readers == 0`
/// before quiescing or destroying `Runtime`.
const RuntimeOwner = struct {
    const TEARING_DOWN: u64 = 1 << 63;
    const READER_MASK: u64 = 0xFFFF_FFFF;

    const State = struct {
        gate: std.atomic.Value(u64) align(64) = .init(0),
        rt: std.atomic.Value(?*Runtime) = .init(null),
        lifecycle_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
        drain_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
        drain_cond: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    };

    var g_rt_owner: State = .{};
    threadlocal var tls_rt_lease_depth: u32 = 0;
    threadlocal var tls_rt_leased: ?*Runtime = null;
    /// Always-compiled counter > 0 inside teardown steps 7-9 OR user `.managed_payload` `dtor`:
    /// forbids blocking on `lifecycle_mu` (prevents same-thread & completion-handler AB-BA deadlock).
    threadlocal var tls_no_runtime_block: u32 = 0;

    pub const Lease = struct {
        rt: *Runtime,
        is_root: bool,

        pub inline fn release(self: Lease) void {
            RuntimeOwner.releaseLease(self);
        }
    };

    inline fn releaseGate() void {
        const prev = g_rt_owner.gate.fetchSub(1, .acq_rel);
        if ((prev & TEARING_DOWN) != 0 and (prev & READER_MASK) == 1) {
            _ = std.c.pthread_mutex_lock(&g_rt_owner.drain_mu);
            _ = std.c.pthread_cond_broadcast(&g_rt_owner.drain_cond);
            _ = std.c.pthread_mutex_unlock(&g_rt_owner.drain_mu);
        }
    }

    inline fn releaseLease(lease: Lease) void {
        std.debug.assert(tls_rt_lease_depth > 0);
        tls_rt_lease_depth -= 1;
        if (lease.is_root) {
            std.debug.assert(tls_rt_lease_depth == 0);
            tls_rt_leased = null;
            releaseGate();
        }
    }

    pub inline fn enterNoBlockSection() void {
        tls_no_runtime_block += 1;
    }

    pub inline fn leaveNoBlockSection() void {
        std.debug.assert(tls_no_runtime_block > 0);
        tls_no_runtime_block -= 1;
    }

    pub fn acquireOrInit() ext.Error!Lease {
        if (tls_in_plugin_deinit > 0) {
            if (comptime @import("builtin").mode == .debug) {
                std.debug.assert(tls_in_plugin_deinit == 0);
            }
            return ext.Error.Busy;
        }
        if (tls_rt_lease_depth > 0) {
            tls_rt_lease_depth += 1;
            return .{ .rt = tls_rt_leased.?, .is_root = false };
        }
        if (tls_no_runtime_block > 0) return ext.Error.Busy;

        // Lock-free fast path (1 CAS when already initialized and not tearing down).
        var cur = g_rt_owner.gate.load(.acquire);
        while ((cur & TEARING_DOWN) == 0) {
            if (g_rt_owner.gate.cmpxchgWeak(cur, cur + 1, .acquire, .acquire)) |actual| {
                cur = actual;
                continue;
            }
            if (g_rt_owner.rt.load(.acquire)) |rt| {
                tls_rt_leased = rt;
                tls_rt_lease_depth = 1;
                return .{ .rt = rt, .is_root = true };
            }
            releaseGate();
            break;
        }

        // Slow path: serialize under `lifecycle_mu` (all teardowns clear TEARING_DOWN before unlock).
        _ = std.c.pthread_mutex_lock(&g_rt_owner.lifecycle_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_rt_owner.lifecycle_mu);
        if (g_rt_owner.rt.load(.acquire)) |rt| {
            _ = g_rt_owner.gate.fetchAdd(1, .acquire);
            tls_rt_leased = rt;
            tls_rt_lease_depth = 1;
            return .{ .rt = rt, .is_root = true };
        }
        const rt = std.heap.c_allocator.create(Runtime) catch return ext.Error.OutOfMemory;
        errdefer std.heap.c_allocator.destroy(rt);
        const ctx_val = try root.Context.init(std.heap.c_allocator);
        try rt.initInPlace(ctx_val);
        g_rt_owner.rt.store(rt, .release);
        _ = g_rt_owner.gate.fetchAdd(1, .acquire);
        tls_rt_leased = rt;
        tls_rt_lease_depth = 1;
        return .{ .rt = rt, .is_root = true };
    }

    /// Synchronizing reader acquisition (`mlx_eval`, `mlx_array_eval`, `mlx_synchronize`,
    /// `waitForEpoch`, `syncAll`, `ensureHostReadable`, `ensureHostWritable`).
    /// When teardown is in progress, serializes on `lifecycle_mu` (unless `tls_no_runtime_block > 0`)
    /// so sync callers never return before in-flight GPU work has drained.
    pub fn tryAcquireExisting() ?Lease {
        if (tls_rt_lease_depth > 0) {
            tls_rt_lease_depth += 1;
            return .{ .rt = tls_rt_leased.?, .is_root = false };
        }
        var cur = g_rt_owner.gate.load(.acquire);
        while ((cur & TEARING_DOWN) == 0) {
            if (g_rt_owner.gate.cmpxchgWeak(cur, cur + 1, .acquire, .acquire)) |actual| {
                cur = actual;
                continue;
            }
            if (g_rt_owner.rt.load(.acquire)) |rt| {
                tls_rt_leased = rt;
                tls_rt_lease_depth = 1;
                return .{ .rt = rt, .is_root = true };
            }
            releaseGate();
            return null;
        }
        if (tls_no_runtime_block > 0) return null;

        _ = std.c.pthread_mutex_lock(&g_rt_owner.lifecycle_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_rt_owner.lifecycle_mu);
        if (g_rt_owner.rt.load(.acquire)) |rt| {
            _ = g_rt_owner.gate.fetchAdd(1, .acquire);
            tls_rt_leased = rt;
            tls_rt_lease_depth = 1;
            return .{ .rt = rt, .is_root = true };
        }
        return null;
    }

    /// Strictly non-blocking reader acquisition (NEVER acquires `lifecycle_mu`).
    pub fn tryAcquireExistingNoWait() ?Lease {
        if (tls_rt_lease_depth > 0) {
            tls_rt_lease_depth += 1;
            return .{ .rt = tls_rt_leased.?, .is_root = false };
        }
        var cur = g_rt_owner.gate.load(.acquire);
        while ((cur & TEARING_DOWN) == 0) {
            if (g_rt_owner.gate.cmpxchgWeak(cur, cur + 1, .acquire, .acquire)) |actual| {
                cur = actual;
                continue;
            }
            if (g_rt_owner.rt.load(.acquire)) |rt| {
                tls_rt_leased = rt;
                tls_rt_lease_depth = 1;
                return .{ .rt = rt, .is_root = true };
            }
            releaseGate();
            return null;
        }
        return null;
    }

    fn drainReadersLocked() void {
        // Wake any thread holding a RuntimeLease while blocked on `ActiveStream.open_cv`.
        if (g_rt_owner.rt.load(.acquire)) |old| {
            for (&old.streams) |*st| st.signalShuttingDown();
        }
        _ = std.c.pthread_mutex_lock(&g_rt_owner.drain_mu);
        while ((g_rt_owner.gate.load(.acquire) & READER_MASK) != 0) {
            _ = std.c.pthread_cond_wait(&g_rt_owner.drain_cond, &g_rt_owner.drain_mu);
        }
        _ = std.c.pthread_mutex_unlock(&g_rt_owner.drain_mu);
    }

    pub fn initBackend(kind: ext.BackendKind) ext.Error!void {
        if (tls_in_plugin_deinit > 0) {
            if (comptime @import("builtin").mode == .debug) std.debug.assert(tls_in_plugin_deinit == 0);
            return ext.Error.Busy;
        }
        if (tls_rt_lease_depth > 0 or tls_no_runtime_block > 0) return ext.Error.Busy;

        _ = std.c.pthread_mutex_lock(&g_rt_owner.lifecycle_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_rt_owner.lifecycle_mu);

        // Construct `next` before setting TEARING_DOWN so init failure leaves `old` undisturbed.
        const next = std.heap.c_allocator.create(Runtime) catch return ext.Error.OutOfMemory;
        errdefer std.heap.c_allocator.destroy(next);
        const ctx_val = try root.Context.initBackend(std.heap.c_allocator, kind);
        try next.initInPlace(ctx_val);

        _ = g_rt_owner.gate.fetchOr(TEARING_DOWN, .acq_rel);
        defer _ = g_rt_owner.gate.fetchAnd(~TEARING_DOWN, .acq_rel);
        drainReadersLocked();

        const old_opt = g_rt_owner.rt.swap(next, .acq_rel);
        if (old_opt) |old| {
            enterNoBlockSection();
            defer leaveNoBlockSection();
            old.deinitInPlace();
            old.destroyHeap();
        }
    }

    pub fn shutdown() void {
        if (tls_in_plugin_deinit > 0) {
            if (comptime @import("builtin").mode == .debug) std.debug.assert(tls_in_plugin_deinit == 0);
            return;
        }
        if (tls_rt_lease_depth > 0 or tls_no_runtime_block > 0) return;

        _ = std.c.pthread_mutex_lock(&g_rt_owner.lifecycle_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_rt_owner.lifecycle_mu);

        _ = g_rt_owner.gate.fetchOr(TEARING_DOWN, .acq_rel);
        defer _ = g_rt_owner.gate.fetchAnd(~TEARING_DOWN, .acq_rel);
        drainReadersLocked();

        if (g_rt_owner.rt.swap(null, .acq_rel)) |old| {
            enterNoBlockSection();
            defer leaveNoBlockSection();
            old.deinitInPlace();
            old.destroyHeap();
        }
    }

    pub fn shutdownWithGlobalRegistry() ext.Error!void {
        if (tls_in_plugin_deinit > 0) {
            if (comptime @import("builtin").mode == .debug) std.debug.assert(tls_in_plugin_deinit == 0);
            return ext.Error.Busy;
        }
        if (tls_rt_lease_depth > 0 or tls_no_runtime_block > 0) return ext.Error.Busy;

        _ = std.c.pthread_mutex_lock(&g_rt_owner.lifecycle_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_rt_owner.lifecycle_mu);

        try ext.beginShutdownGlobalRegistry();

        _ = g_rt_owner.gate.fetchOr(TEARING_DOWN, .acq_rel);
        defer _ = g_rt_owner.gate.fetchAnd(~TEARING_DOWN, .acq_rel);
        drainReadersLocked();

        const old_opt = g_rt_owner.rt.swap(null, .acq_rel);
        enterNoBlockSection();
        defer leaveNoBlockSection();
        if (old_opt) |old| {
            old.quiesceForTeardown();
        }
        tls_in_plugin_deinit += 1;
        defer tls_in_plugin_deinit -= 1;
        ext.finishShutdownGlobalRegistry();
        if (old_opt) |old| {
            old.finishDestroyAfterQuiesce();
            old.destroyHeap();
        }
    }

    pub fn installForTest(ctx_val: root.Context) ext.Error!*Runtime {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        _ = std.c.pthread_mutex_lock(&g_rt_owner.lifecycle_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_rt_owner.lifecycle_mu);
        std.debug.assert(g_rt_owner.rt.load(.acquire) == null);
        const rt = std.heap.c_allocator.create(Runtime) catch return ext.Error.OutOfMemory;
        errdefer std.heap.c_allocator.destroy(rt);
        try rt.initInPlace(ctx_val);
        g_rt_owner.rt.store(rt, .release);
        return rt;
    }
};
const RuntimeLease = RuntimeOwner.Lease;

threadlocal var tls_in_plugin_deinit: u32 = 0;
var g_gpu_stream_token: u8 = 1;
var g_cpu_stream_token: u8 = 2;
var g_gpu_device_token: u8 = 1;
var g_cpu_device_token: u8 = 2;
var g_default_dev_type: mlx_device_type = .gpu;
var g_active_bytes: std.atomic.Value(usize) = .init(0);
var g_peak_bytes: std.atomic.Value(usize) = .init(0);
var g_rng_seed: std.atomic.Value(u64) = .init(0);
var g_lazy_mat_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_lazy_mat_cond: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER;

/// Optional active session on the current thread (set by `beginSession` / `endSession`,
/// `NativeDirectSession`, or `NativeGraph`).
/// When active, all `mlx_*` compute calls encode into `enc` (zero per-op CB flushes) and
/// allocate outputs from `arena` when provided or from `SlabPool` when `arena == null`.
pub const ActiveSession = struct {
    ctx: *root.Context,
    arena: ?*ext.Arena = null,
    const_arena: ?*ext.Arena = null,
    enc: *ext.Encoder,
    record_only: bool = false,
    non_recordable: bool = false,
    wave_engine: ?*root.WaveEngine = null,
    /// `0` for caller-owned custom `Context` (`beginSession`); non-zero `Context.id` for
    /// Runtime-owned `NativeDirectSession` or `NativeGraph.CaptureState` (`#777` D2).
    owner_rt_id: u64 = 0,
    direct_token: u64 = 0,
    prev: ?*ActiveSession = null,
    capture_allocs: ?*std.ArrayListUnmanaged(ext.replay.ArenaAlloc) = null,
    capture_retained: ?*std.ArrayListUnmanaged(*ArrayBox) = null,
    capture_in_specs: ?*std.ArrayListUnmanaged(NativeGraph.InputSpec) = null,
    capture_saw_managed_read: bool = false,
    capture_saw_managed_write: bool = false,
    capture_allocator: std.mem.Allocator = std.heap.c_allocator,

    /// Reads the active session's epoch through `RuntimeOwner` (zero raw `*ActiveStream` pointer).
    fn currentEpoch(self: *const ActiveSession) RuntimeEpoch {
        if (self.record_only or self.owner_rt_id == 0 or self.direct_token == 0) return .none;
        const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return .none;
        defer lease.release();
        if (lease.rt.ctx.id != self.owner_rt_id) return .none;
        return lease.rt.streams[0].currentOpenRuntimeEpochFast();
    }
};

const ResolvedSession = struct {
    lease: ?RuntimeLease,
    ctx: *root.Context,
    enc: *ext.Encoder,
    wave_engine: ?*root.WaveEngine,
    stream: ?*ActiveStream,
    ep: RuntimeEpoch,

    inline fn release(self: ResolvedSession) void {
        if (self.lease) |l| l.release();
    }
};

/// Validates `sess` against `RuntimeOwner` when `sess.owner_rt_id != 0` (`#777` D2):
/// - fails closed (`UnsupportedOperation`) if `Runtime` was shut down or swapped;
/// - resolves `ctx`, `enc`, `wave_engine`, and `stream` strictly from the live leased `Runtime`.
fn resolveSessionRuntime(sess: *const ActiveSession) ext.Error!ResolvedSession {
    if (sess.owner_rt_id == 0) {
        return .{
            .lease = null,
            .ctx = sess.ctx,
            .enc = sess.enc,
            .wave_engine = sess.wave_engine,
            .stream = null,
            .ep = .none,
        };
    }
    const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return ext.Error.UnsupportedOperation;
    errdefer lease.release();
    if (lease.rt.ctx.id != sess.owner_rt_id) return ext.Error.UnsupportedOperation;
    if (sess.record_only) {
        return .{
            .lease = lease,
            .ctx = &lease.rt.ctx,
            .enc = sess.enc,
            .wave_engine = null,
            .stream = null,
            .ep = .none,
        };
    }
    const st = &lease.rt.streams[0];
    const enc = try st.activeEncoderExternal(sess.direct_token);
    return .{
        .lease = lease,
        .ctx = &lease.rt.ctx,
        .enc = enc,
        .wave_engine = &st.wave_engine,
        .stream = st,
        .ep = st.currentOpenRuntimeEpochFast(),
    };
}

const ActiveCtx = struct {
    ctx: *root.Context,
    lease: ?RuntimeLease,
    is_custom_session: bool,

    inline fn release(self: ActiveCtx) void {
        if (self.lease) |l| l.release();
    }
};

/// Single resolver for the active `Context` (`#777` D4):
/// - `tls_session == null`: acquires `RuntimeLease` via `RuntimeOwner.acquireOrInit()`.
/// - `tls_session != null` and `sess.owner_rt_id != 0`: acquires `RuntimeLease` via
///   `RuntimeOwner.tryAcquireExistingNoWait()` and verifies `lease.rt.ctx.id == sess.owner_rt_id`.
/// - `tls_session != null` and `sess.owner_rt_id == 0`: returns the custom caller-owned
///   `sess.ctx` (`is_custom_session = true`) without ever initializing or touching `RuntimeOwner`.
fn activeContext() ext.Error!ActiveCtx {
    if (tls_session) |sess| {
        if (sess.owner_rt_id == 0) {
            return .{ .ctx = sess.ctx, .lease = null, .is_custom_session = true };
        }
        const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return ext.Error.UnsupportedOperation;
        errdefer lease.release();
        if (lease.rt.ctx.id != sess.owner_rt_id) return ext.Error.UnsupportedOperation;
        return .{ .ctx = &lease.rt.ctx, .lease = lease, .is_custom_session = false };
    }
    const lease = try RuntimeOwner.acquireOrInit();
    return .{ .ctx = &lease.rt.ctx, .lease = lease, .is_custom_session = false };
}

threadlocal var tls_session: ?*ActiveSession = null;

/// Pushes `sess` onto the thread's LIFO session stack (`S09`).
fn pushSession(sess: *ActiveSession) void {
    sess.prev = tls_session;
    tls_session = sess;
}

/// Pops `sess` from the thread's LIFO session stack; refuses with `UnsupportedOperation` if
/// `sess` is not currently on top (e.g. a `NativeGraph` capture sits on top of a direct session).
fn popSession(sess: *ActiveSession) ext.Error!void {
    if (tls_session != sess) return ext.Error.UnsupportedOperation;
    tls_session = sess.prev;
    sess.prev = null;
}

/// Unwinds `sess` from the session stack during abort/deinit even if an inner frame was leaked.
fn unwindSession(sess: *ActiveSession) void {
    if (tls_session == sess) {
        tls_session = sess.prev;
        sess.prev = null;
        return;
    }
    var cur = tls_session;
    while (cur) |node| {
        if (node.prev == sess) {
            node.prev = sess.prev;
            sess.prev = null;
            return;
        }
        cur = node.prev;
    }
}

pub fn beginSession(sess: *ActiveSession) ?*ActiveSession {
    const prev = tls_session;
    sess.prev = prev;
    tls_session = sess;
    return prev;
}

pub fn endSession(prev: ?*ActiveSession) void {
    if (tls_session) |cur| cur.prev = null;
    tls_session = prev;
}

pub fn currentSession() ?*ActiveSession {
    return tls_session;
}

/// Wait ONLY for `target_epoch` on stream 0's inflight ring without blocking on
/// newer queued command buffers (e.g. overlapped next-round draft CB at `target_epoch + 1`).
/// An epoch from a shut-down runtime counts as already finished (`#1317`).
pub fn waitForEpoch(target_epoch: RuntimeEpoch) ext.Error!void {
    if (target_epoch.isNone()) return;
    if (RuntimeOwner.tryAcquireExisting()) |lease| {
        defer lease.release();
        try lease.rt.streams[0].waitForRuntimeEpoch(target_epoch);
    }
}

/// Flush any open command buffer and drain ALL inflight command buffers on every active GPU stream.
pub fn syncAll() ext.Error!void {
    if (RuntimeOwner.tryAcquireExisting()) |lease| {
        defer lease.release();
        try lease.rt.syncAllStreams();
    }
}

/// Return the stream-0 GPU timeline write epoch of `arr`'s backing buffer (`.none` = static / CPU-ready).
pub fn arrayWriteEpoch(arr: mlx_array) RuntimeEpoch {
    const box = rawBoxFromArr(arr) orelse return .none;
    return box.rootBox().write_epochs[0].load(.acquire);
}

/// Returns a borrowed pointer to the active `Context` (for plugin ABI compatibility; valid until
/// `shutdown()` / `initBackend()`, and safe across `qs_ext_shutdown` because T01 runs plugin
/// `deinit_fn` strictly before `Runtime` destruction). Internal callers hold a scoped `RuntimeLease`.
pub fn getContext() ext.Error!*root.Context {
    const ac = try activeContext();
    defer ac.release();
    return ac.ctx;
}

/// Creates a `root.Arena` on the active `Context` while holding a scoped `RuntimeLease` (`#777` D1/D2/D4).
pub fn createArenaInActiveContext(capacity_bytes: usize) ext.Error!ext.Arena {
    const ac = try activeContext();
    defer ac.release();
    return ac.ctx.createArena(capacity_bytes);
}

pub fn initBackend(kind: ext.BackendKind) ext.Error!void {
    return RuntimeOwner.initBackend(kind);
}

pub fn shutdown() void {
    RuntimeOwner.shutdown();
}

/// T01 unified shutdown sequence under `RuntimeOwner`:
/// 1. Global registry CAS (`Busy`/`Closed` leaves both registry and Runtime untouched).
/// 2. Drain active `RuntimeLease` readers & Runtime quiesce (`syncAllStreamsTerminal` -> `closeOwner` -> `waitForInflightHandlers`).
/// 3. Global registry content teardown (`deinit_fn(userdata)` runs strictly after all Runtime CBs).
/// 4. Runtime resource destruction.
pub fn shutdownWithGlobalRegistry() ext.Error!void {
    return RuntimeOwner.shutdownWithGlobalRegistry();
}

fn noteAllocBytes(n: usize) void {
    const cur = g_active_bytes.fetchAdd(n, .monotonic) + n;
    _ = g_peak_bytes.fetchMax(cur, .monotonic);
}

fn noteFreeBytes(n: usize) void {
    _ = g_active_bytes.fetchSub(n, .monotonic);
}

// ── Reference-Counted Array Storage (`ArrayBox`) ─────────────────────────────

const LazyKey = union(enum) {
    words: [2]u32,
    box: *ArrayBox,

    fn deinit(self: LazyKey) void {
        if (self == .box) self.box.release();
    }
};

const LazyUniformBound = union(enum) {
    scalar_bits: u64,
    box: *ArrayBox,

    fn deinit(self: LazyUniformBound) void {
        if (self == .box) self.box.release();
    }
};

const LazyQuantGroup = struct {
    refs: std.atomic.Value(usize) = .init(1),
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    cond: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    in_progress: bool = false,
    materialized: bool = false,
    input: ?*ArrayBox,
    kind: union(enum) {
        affine: QuantDims,
        mxfp: struct {
            mode: root.mlx_mxfp.Mode,
            rows: u32,
            k: u32,
        },
    },
    out_boxes: [3]?*ArrayBox = @splat(null),
    n_outs: u8,

    fn release(self: *LazyQuantGroup) void {
        if (self.refs.fetchSub(1, .acq_rel) != 1) return;
        if (self.input) |inp| inp.release();
        for (self.out_boxes[0..self.n_outs]) |ob_opt| {
            if (ob_opt) |ob| ob.release();
        }
        _ = std.c.pthread_cond_destroy(&self.cond);
        _ = std.c.pthread_mutex_destroy(&self.mu);
        std.heap.c_allocator.destroy(self);
    }
};

const LazyInitSpec = struct {
    in_progress: bool = false,
    op: union(enum) {
        fill: struct { bits: u64 },
        arange: struct { scalars: [2]u64, count: u32 },
        uniform: struct { key: LazyKey, low: LazyUniformBound, high: LazyUniformBound },
        normal: struct {
            key: LazyKey,
            loc: f32 = 0.0,
            scale: f32 = 1.0,
            loc_box: ?*ArrayBox = null,
            scale_box: ?*ArrayBox = null,
        },
        quant_out: struct { group: *LazyQuantGroup, slot: u8 },
    },

    fn deinit(self: *LazyInitSpec) void {
        switch (self.op) {
            .fill, .arange => {},
            .uniform => |u| {
                u.key.deinit();
                u.low.deinit();
                u.high.deinit();
            },
            .normal => |n| {
                n.key.deinit();
                if (n.loc_box) |b| b.release();
                if (n.scale_box) |b| b.release();
            },
            .quant_out => |q| q.group.release(),
        }
        std.heap.c_allocator.destroy(self);
    }
};

/// Stock MLX 0.33.0 array layout flags (`mlx/array.h` / `mlx/backend/common/utils.h`).
const LayoutFlags = struct {
    contiguous: bool = true,
    row_contiguous: bool = true,
    col_contiguous: bool = true,

    fn forContiguous(dims: []const i32) LayoutFlags {
        var total: usize = 1;
        var max_dim: usize = 0;
        for (dims) |d| {
            const du: usize = @intCast(d);
            total *= du;
            if (du > max_dim) max_dim = du;
        }
        return .{
            .contiguous = true,
            .row_contiguous = true,
            .col_contiguous = (total <= 1 or total == max_dim),
        };
    }
};

/// Shape/stride/layout-only projection of an `ArrayBox` (carries ZERO dtype or buffer pointers;
/// replaces `metaTensor()` so broadcasting and contiguity checks can never observe storage dtype).
const TensorLayout = struct {
    ndim: u8,
    shape: [ext.types.MAX_DIMS]i32,
    strides: [ext.types.MAX_DIMS]i64,
    data_size: usize,
    flags: LayoutFlags,

    inline fn shapeSlice(self: *const TensorLayout) []const i32 {
        return self.shape[0..self.ndim];
    }

    inline fn stridesSlice(self: *const TensorLayout) []const i64 {
        return self.strides[0..self.ndim];
    }

    inline fn elemCount(self: TensorLayout) usize {
        if (self.ndim == 0) return 1;
        var count: usize = 1;
        for (0..self.ndim) |i| count *= @intCast(self.shape[i]);
        return count;
    }

    inline fn isRowContiguous(self: TensorLayout) bool {
        if (self.ndim == 0) return true;
        var expected: i64 = 1;
        var i: usize = self.ndim;
        while (i > 0) {
            i -= 1;
            const d: i64 = self.shape[i];
            if (d != 1 and self.strides[i] != expected) return false;
            expected *= d;
        }
        return true;
    }
};

/// Device-only metadata projection (`ArrayBox.meta()`): guaranteed to hold a real device `ext.DType`
/// because non-device dtypes (`.float64`, `.complex64`) are refused at `deviceBoxFromArr`.
const TensorMeta = struct {
    dtype: ext.DType,
    ndim: u8,
    shape: [ext.types.MAX_DIMS]i32,
    strides: [ext.types.MAX_DIMS]i64,

    inline fn shapeSlice(self: *const TensorMeta) []const i32 {
        return self.shape[0..self.ndim];
    }

    inline fn stridesSlice(self: *const TensorMeta) []const i64 {
        return self.strides[0..self.ndim];
    }

    inline fn elemCount(self: TensorMeta) usize {
        if (self.ndim == 0) return 1;
        var count: usize = 1;
        for (0..self.ndim) |i| count *= @intCast(self.shape[i]);
        return count;
    }

    inline fn nbytes(self: TensorMeta) usize {
        return self.elemCount() * self.dtype.byteSize();
    }

    inline fn isRowContiguous(self: TensorMeta) bool {
        if (self.ndim == 0) return true;
        var expected: i64 = 1;
        var i: usize = self.ndim;
        while (i > 0) {
            i -= 1;
            const d: i64 = self.shape[i];
            if (d != 1 and self.strides[i] != expected) return false;
            expected *= d;
        }
        return true;
    }
};

/// Logical metadata projection (`LogicalBox.meta()`): exposes true `mlx_dtype` (including
/// `.float64` and `.complex64`) with NO `ext.DType` field; width comes solely from `mlx_dtype_size`.
const LogicalMeta = struct {
    dtype: mlx_dtype,
    ndim: u8,
    shape: [ext.types.MAX_DIMS]i32,
    strides: [ext.types.MAX_DIMS]i64,
    data_size: usize,
    flags: LayoutFlags,

    inline fn shapeSlice(self: *const LogicalMeta) []const i32 {
        return self.shape[0..self.ndim];
    }

    inline fn stridesSlice(self: *const LogicalMeta) []const i64 {
        return self.strides[0..self.ndim];
    }

    inline fn elemCount(self: LogicalMeta) usize {
        if (self.ndim == 0) return 1;
        var count: usize = 1;
        for (0..self.ndim) |i| count *= @intCast(self.shape[i]);
        return count;
    }

    inline fn byteSize(self: LogicalMeta) usize {
        return mlx_dtype_size(self.dtype);
    }

    inline fn nbytes(self: LogicalMeta) usize {
        return self.elemCount() * self.byteSize();
    }

    inline fn isRowContiguous(self: LogicalMeta) bool {
        if (self.ndim == 0) return true;
        var expected: i64 = 1;
        var i: usize = self.ndim;
        while (i > 0) {
            i -= 1;
            const d: i64 = self.shape[i];
            if (d != 1 and self.strides[i] != expected) return false;
            expected *= d;
        }
        return true;
    }

    inline fn layout(self: LogicalMeta) TensorLayout {
        return .{
            .ndim = self.ndim,
            .shape = self.shape,
            .strides = self.strides,
            .data_size = self.data_size,
            .flags = self.flags,
        };
    }
};

/// Opaque logical-dtype handle for ops listed in `host_f64_ops.tsv` (`logicalBoxFromArr`).
/// Distinct type from `*ArrayBox` (device handle): carries `meta().dtype: mlx_dtype` and CANNOT
/// be passed to `encodeOp*`, `castBox`, `gpuTensor`, or `outputTensor` without `asDevice(...)`.
const LogicalBox = opaque {
    inline fn raw(self: *LogicalBox) *ArrayBox {
        return @ptrCast(@alignCast(self));
    }

    inline fn rawConst(self: *const LogicalBox) *const ArrayBox {
        return @ptrCast(@alignCast(self));
    }

    inline fn meta(self: *const LogicalBox) LogicalMeta {
        const b = self.rawConst();
        return .{
            .dtype = b.logical_dtype,
            .ndim = b._tensor_raw.ndim,
            .shape = b._tensor_raw.shape,
            .strides = b._tensor_raw.strides,
            .data_size = b.data_size,
            .flags = b.layout_flags,
        };
    }

    inline fn layout(self: *const LogicalBox) TensorLayout {
        return self.rawConst().layout();
    }

    inline fn isEmpty(self: *const LogicalBox) bool {
        return self.rawConst().storage == .empty;
    }

    inline fn isWritable(self: *const LogicalBox, kind: WriteKind) bool {
        return self.rawConst().isWritable(kind);
    }

    inline fn isLazy(self: *LogicalBox) bool {
        return self.raw().isLazy();
    }

    inline fn shapePtr(self: *const LogicalBox) [*]const c_int {
        return self.rawConst().shapePtr();
    }

    inline fn stridesUPtr(self: *const LogicalBox) [*]const usize {
        return &self.rawConst().strides_u;
    }

    inline fn retain(self: *LogicalBox) void {
        self.raw().retain();
    }

    inline fn release(self: *LogicalBox) void {
        self.raw().release();
    }

    inline fn ensureHostReadable(self: *LogicalBox) ext.Error!void {
        return ensureHostReadableRaw(self.raw());
    }

    inline fn ensureHostWritable(self: *LogicalBox) ext.Error!void {
        return ensureHostWritableRaw(self.raw());
    }

    inline fn hostPtrAfterEnsure(self: *const LogicalBox) ?[*]u8 {
        return self.rawConst().hostPtrAfterEnsure();
    }

    inline fn asDevice(self: *LogicalBox, comptime op_name: []const u8) ?*ArrayBox {
        const b = self.raw();
        if (toQsDType(b.logical_dtype)) |_| {
            return b;
        } else |_| {
            recordUnsupportedDTypeError(op_name, b.logical_dtype);
            return null;
        }
    }

    inline fn toArray(self: *LogicalBox) mlx_array {
        return .{ .ctx = @ptrCast(self) };
    }
};

fn recordUnsupportedDTypeError(comptime op_name: []const u8, dt: mlx_dtype) void {
    switch (dt) {
        .float64 => recordError("[" ++ op_name ++ "] float64 is not supported"),
        .complex64 => recordError("[" ++ op_name ++ "] complex64 is not supported"),
        else => recordError("[" ++ op_name ++ "] unsupported dtype"),
    }
}

const ContiguityCheck = struct {
    no_broadcast_data_size: usize,
    row_contiguous: bool,
    col_contiguous: bool,
};

/// Stock MLX `check_contiguity` (`mlx/backend/common/utils.h:197-214`).
fn checkContiguityLayout(shape: []const i32, strides: []const i64) ContiguityCheck {
    var no_bsx: usize = 1;
    var f_stride: i64 = 1;
    var b_stride: i64 = 1;
    var rc = true;
    var cc = true;
    const nd = shape.len;
    for (0..nd) |i| {
        const ri = nd - 1 - i;
        cc = cc and (strides[i] == f_stride or shape[i] == 1);
        rc = rc and (strides[ri] == b_stride or shape[ri] == 1);
        f_stride *= shape[i];
        b_stride *= shape[ri];
        if (strides[i] > 0) no_bsx *= @intCast(shape[i]);
    }
    return .{ .no_broadcast_data_size = no_bsx, .row_contiguous = rc, .col_contiguous = cc };
}

/// Stock MLX `broadcast()` layout update (`mlx/backend/common/broadcasting.cpp:7-22`).
fn broadcastLayout(in: TensorLayout, out_shape: []const i32) TensorLayout {
    const out_nd = out_shape.len;
    var out: TensorLayout = .{
        .ndim = @intCast(out_nd),
        .shape = @splat(0),
        .strides = @splat(0),
        .data_size = in.data_size,
        .flags = in.flags,
    };
    var out_size: usize = 1;
    for (out_shape, 0..) |d, i| {
        out.shape[i] = d;
        out_size *= @intCast(d);
    }
    if (out_size == 0) {
        var st: i64 = 1;
        var i = out_nd;
        while (i > 0) {
            i -= 1;
            out.strides[i] = st;
            st *= out.shape[i];
        }
        out.data_size = 0;
        out.flags = .{ .contiguous = true, .row_contiguous = true, .col_contiguous = true };
        return out;
    }
    if (out_nd == in.ndim and std.mem.eql(i32, out.shape[0..out_nd], in.shape[0..in.ndim])) {
        out.strides = in.strides;
        return out;
    }
    const diff = out_nd - in.ndim;
    for (0..in.ndim) |i| {
        out.strides[i + diff] = if (in.shape[i] == 1) 0 else in.strides[i];
    }
    if (out_size > in.elemCount()) {
        out.flags.row_contiguous = false;
        out.flags.col_contiguous = false;
    }
    return out;
}

/// Stock MLX `Transpose::eval` layout flags (`mlx/backend/common/common.cpp:224-258`).
fn transposeLayout(in: TensorLayout, out_shape: []const i32, out_strides: []const i64) TensorLayout {
    var flags = in.flags;
    const nd = out_shape.len;
    if (flags.contiguous and in.data_size == in.elemCount()) {
        const cc = checkContiguityLayout(out_shape, out_strides);
        flags.row_contiguous = cc.row_contiguous;
        flags.col_contiguous = cc.col_contiguous;
    } else {
        flags.row_contiguous = false;
        flags.col_contiguous = false;
    }
    var out: TensorLayout = .{
        .ndim = @intCast(nd),
        .shape = @splat(0),
        .strides = @splat(0),
        .data_size = in.data_size,
        .flags = flags,
    };
    for (0..nd) |i| {
        out.shape[i] = out_shape[i];
        out.strides[i] = out_strides[i];
    }
    return out;
}

/// Stock MLX `shared_buffer_reshape` layout flags (`mlx/backend/common/common.cpp:146-169`).
fn reshapeViewLayout(in: TensorLayout, out_shape: []const i32, out_strides: []const i64) TensorLayout {
    const nd = out_shape.len;
    var out_size: usize = 1;
    var max_dim: usize = 0;
    for (out_shape) |d| {
        const du: usize = @intCast(d);
        out_size *= du;
        if (du > max_dim) max_dim = du;
    }
    var flags = in.flags;
    var data_size = in.data_size;
    if (flags.row_contiguous) {
        flags.col_contiguous = (out_size <= 1 or out_size == max_dim);
    } else {
        const cc = checkContiguityLayout(out_shape, out_strides);
        flags.row_contiguous = cc.row_contiguous;
        flags.col_contiguous = cc.col_contiguous;
        if (cc.row_contiguous or cc.col_contiguous) {
            flags.contiguous = true;
            data_size = out_size;
        }
    }
    var out: TensorLayout = .{
        .ndim = @intCast(nd),
        .shape = @splat(0),
        .strides = @splat(0),
        .data_size = data_size,
        .flags = flags,
    };
    for (0..nd) |i| {
        out.shape[i] = out_shape[i];
        out.strides[i] = out_strides[i];
    }
    return out;
}

/// Stock MLX `shared_buffer_slice` layout flags (`mlx/backend/common/slicing.cpp:21-65`).
fn sliceViewLayout(in: TensorLayout, out_shape: []const i32, out_strides: []const i64) TensorLayout {
    const nd = out_shape.len;
    var out_size: usize = 1;
    for (out_shape) |d| out_size *= @intCast(d);
    var out: TensorLayout = .{
        .ndim = @intCast(nd),
        .shape = @splat(0),
        .strides = @splat(0),
        .data_size = 0,
        .flags = .{ .contiguous = true, .row_contiguous = true, .col_contiguous = true },
    };
    for (0..nd) |i| {
        out.shape[i] = out_shape[i];
        out.strides[i] = out_strides[i];
    }
    if (out_size == 0) return out;
    var low_idx: i64 = 0;
    var high_idx: i64 = 0;
    for (0..nd) |i| {
        const delta = out_strides[i] * (@as(i64, out_shape[i]) - 1);
        if (out_strides[i] > 0) high_idx += delta else low_idx += delta;
    }
    const ds: usize = @intCast((high_idx - low_idx) + 1);
    const cc = checkContiguityLayout(out_shape, out_strides);
    var flags = in.flags;
    flags.row_contiguous = cc.row_contiguous;
    flags.col_contiguous = cc.col_contiguous;
    flags.contiguous = cc.row_contiguous or cc.col_contiguous or (flags.contiguous and cc.no_broadcast_data_size == ds);
    out.data_size = ds;
    out.flags = flags;
    return out;
}

/// Stock MLX `AsStrided::eval` layout flags (`mlx/backend/common/common.cpp:12-45`).
fn asStridedViewLayout(in: TensorLayout, out_shape: []const i32, out_strides: []const i64) TensorLayout {
    const nd = out_shape.len;
    var out_size: usize = 1;
    var low_idx: i64 = 0;
    var high_idx: i64 = 0;
    var dims_buf: [ext.types.MAX_DIMS]struct { stride: i64, size: i32 } = undefined;
    var n_dims: usize = 0;
    for (0..nd) |i| {
        out_size *= @intCast(out_shape[i]);
        const delta = out_strides[i] * (@as(i64, out_shape[i]) - 1);
        if (out_strides[i] >= 0) high_idx += delta else low_idx += delta;
        if (out_shape[i] > 1 and out_strides[i] != 0) {
            dims_buf[n_dims] = .{ .stride = out_strides[i], .size = out_shape[i] };
            n_dims += 1;
        }
    }
    const ds: usize = if (out_size == 0) 0 else @intCast((high_idx - low_idx) + 1);
    // Insertion sort up to 8 dims by stride ascending (stock std::sort on (stride, size)).
    if (n_dims > 1) {
        for (1..n_dims) |i| {
            const key = dims_buf[i];
            var j = i;
            while (j > 0 and (dims_buf[j - 1].stride > key.stride or (dims_buf[j - 1].stride == key.stride and dims_buf[j - 1].size > key.size))) {
                dims_buf[j] = dims_buf[j - 1];
                j -= 1;
            }
            dims_buf[j] = key;
        }
    }
    var expected_stride: i64 = 1;
    var dense = true;
    for (dims_buf[0..n_dims]) |item| {
        dense = dense and (item.stride == expected_stride);
        expected_stride *= item.size;
    }
    const cc = checkContiguityLayout(out_shape, out_strides);
    var flags = in.flags;
    flags.contiguous = (out_size == 0) or dense;
    flags.row_contiguous = cc.row_contiguous;
    flags.col_contiguous = cc.col_contiguous;
    var out: TensorLayout = .{
        .ndim = @intCast(nd),
        .shape = @splat(0),
        .strides = @splat(0),
        .data_size = ds,
        .flags = flags,
    };
    for (0..nd) |i| {
        out.shape[i] = out_shape[i];
        out.strides[i] = out_strides[i];
    }
    return out;
}

const Storage = union(enum) {
    empty: void,
    pooled_buf: struct {
        pb: root.pool.PooledBuf,
        pool: *root.pool.SlabPool,
    },
    tiny_const: struct {
        slot_idx: u16,
        tier: u8 = 0,
        ring: *ConstRingCore,
    },
    /// Capture-local `cap_arena` scratch and `bindDynamic` proxies ONLY (`#777` D3).
    arena_ref: void,
    /// Borrowed external tensor retaining `owner` (`wrapBorrowedTensor`, `fromArenaTensor`,
    /// non-capture user `sess.arena`, and capture `const_arena` constants; `#777` D3).
    borrowed: struct {
        owner: ?*ext.Hold,
        read_only: bool,
    },
    /// Standalone `ext.Buffer` allocated on a custom caller-owned `ActiveSession`'s `Context`
    /// (`sess.owner_rt_id == 0 and sess.arena == null`; `#777` D4).
    standalone_buf: ext.Buffer,
    host_buf: struct {
        ptr: [*]align(8) u8,
        len: usize,
    },
    view_of: struct {
        parent: *ArrayBox,
        rel_byte_offset: usize = 0,
    },
    managed_payload: struct {
        /// Inline `GpuHold` owning the single `Hold`, `ResidencySlot`, and `evict -> commit ->
        /// bufferRelease -> dtor(payload) -> container destroy` drop order (`#1121` P3).
        gpu_hold: root.buffer.GpuHold,
        tracked_bytes: usize = 0,
        user_payload: ?*anyopaque = null,
        user_dtor: ?*const fn (?*anyopaque) callconv(.c) void = null,
    },
    lazy_init: *LazyInitSpec,
};

/// The kind of write `ArrayBox.isWritable` is asked about.
const WriteKind = enum { host, gpu };

pub const ArrayBox = struct {
    /// Active iff `has_hold == true` (`.pooled_buf`, `.tiny_const`, `.borrowed`, `.standalone_buf`,
    /// session `.arena_ref`, GPU-backed `.view_of`). Unused (`has_hold == false`) for `.managed_payload`
    /// (whose single `Hold` lives inline in `storage.managed_payload.gpu_hold.hold`) and host-only
    /// `.empty` / unowned boxes (refcounted via `host_refs`, zero `Hold.initFallback`).
    hold: ext.Hold = undefined,
    has_hold: bool = false,
    host_refs: std.atomic.Value(u32) = .init(1),
    use_epochs: [MAX_GPU_STREAMS]AtomicRuntimeEpoch = @splat(.init(.none)),
    write_epochs: [MAX_GPU_STREAMS]AtomicRuntimeEpoch = @splat(.init(.none)),
    /// Private backing tensor: external callers MUST go through `meta()` (metadata only),
    /// `gpuTensor()` (materializes lazy init), `ensureHostReadable()` + `hostPtrAfterEnsure()`,
    /// or `outputTensor()` (freshly allocated outputs).
    _tensor_raw: ext.Tensor = .{},
    strides_u: [ext.types.MAX_DIMS]usize = @splat(0),
    storage: Storage = .empty,
    /// `0` = materialized and view-synced (fast path, zero lock); `1` = `.lazy_init` root or
    /// `.view_of` created before its root materialized.
    mat_state: std.atomic.Value(u8) = .init(0),
    /// Single authoritative logical element dtype (NO default: every constructor must set it
    /// explicitly and satisfy `assertDTypeInvariant()`).
    logical_dtype: mlx_dtype,
    /// Stock MLX `data_size` and `flags` (`contiguous`, `row_contiguous`, `col_contiguous`).
    data_size: usize = 0,
    layout_flags: LayoutFlags = .{},

    inline fn assertDTypeInvariant(self: *const ArrayBox) void {
        if (toQsDType(self.logical_dtype)) |dt| {
            std.debug.assert(self._tensor_raw.dtype == dt or self.storage == .empty);
        } else |_| switch (self.logical_dtype) {
            .float64 => {
                std.debug.assert(self._tensor_raw.dtype == .uint64);
                std.debug.assert(self.mat_state.load(.acquire) == 0);
                std.debug.assert(self.storage == .host_buf or self.storage == .view_of);
            },
            .complex64 => {
                std.debug.assert(self.storage == .empty);
            },
            else => unreachable,
        }
    }

    /// A new output's strides, data_size and flags, as stock's `set_*_output_data` give them.
    fn setOutputLayout(self: *ArrayBox, l: TensorLayout) void {
        self._tensor_raw.strides = l.strides;
        self.data_size = l.data_size;
        self.layout_flags = l.flags;
        self.syncStridesU();
    }

    inline fn initContiguousLayout(self: *ArrayBox) void {
        self.data_size = self._tensor_raw.elemCount();
        self.layout_flags = LayoutFlags.forContiguous(self._tensor_raw.shapeSlice());
    }

    inline fn toLogical(self: *ArrayBox) *LogicalBox {
        return @ptrCast(self);
    }

    inline fn initBorrowed(t: ext.Tensor, owner: *ext.Hold, read_only: bool) ext.Error!*ArrayBox {
        owner.retain();
        errdefer owner.release();
        const box = std.heap.c_allocator.create(ArrayBox) catch return ext.Error.OutOfMemory;
        box.* = .{
            .hold = ext.Hold.init(ArrayBox.dropHold, owner.ctx),
            .has_hold = true,
            ._tensor_raw = t,
            .storage = .{ .borrowed = .{ .owner = owner, .read_only = read_only } },
            .logical_dtype = fromQsDType(t.dtype),
        };
        box.initContiguousLayout();
        box.assertDTypeInvariant();
        box.syncStridesU();
        return box;
    }

    inline fn activeHold(self: *ArrayBox) ?*ext.Hold {
        return switch (self.storage) {
            .managed_payload => |*m| &m.gpu_hold.hold,
            else => if (self.has_hold) &self.hold else null,
        };
    }

    inline fn activeHoldConst(self: *const ArrayBox) ?*const ext.Hold {
        return switch (self.storage) {
            .managed_payload => |*m| &m.gpu_hold.hold,
            else => if (self.has_hold) &self.hold else null,
        };
    }

    inline fn holdContextOrNull(self: *const ArrayBox) ?*root.lifecycle.hold.HoldContext {
        return if (self.activeHoldConst()) |h| h.ctx else null;
    }

    inline fn cpuRefCount(self: *const ArrayBox) u32 {
        return if (self.activeHoldConst()) |h| h.cpuRefCount() else self.host_refs.load(.acquire);
    }

    inline fn refCount(self: *const ArrayBox) u32 {
        return if (self.activeHoldConst()) |h| h.refCount() else self.host_refs.load(.acquire);
    }

    inline fn meta(self: *const ArrayBox) TensorMeta {
        std.debug.assert(self.storage == .empty or (toQsDType(self.logical_dtype) catch null) == self._tensor_raw.dtype);
        return .{
            .dtype = self._tensor_raw.dtype,
            .ndim = self._tensor_raw.ndim,
            .shape = self._tensor_raw.shape,
            .strides = self._tensor_raw.strides,
        };
    }

    inline fn layout(self: *const ArrayBox) TensorLayout {
        return .{
            .ndim = self._tensor_raw.ndim,
            .shape = self._tensor_raw.shape,
            .strides = self._tensor_raw.strides,
            .data_size = self.data_size,
            .flags = self.layout_flags,
        };
    }

    inline fn shapePtr(self: *const ArrayBox) [*]const c_int {
        return @ptrCast(&self._tensor_raw.shape);
    }

    /// View template for zero-copy view ops (`makeViewBox` / `makeViewBoxWithOffset`).
    inline fn viewBaseTensor(self: *const ArrayBox) ext.Tensor {
        return self._tensor_raw;
    }

    /// Single-owner materialization gate (`#1059` PR B). Fast path is a single acquire load on
    /// `mat_state`; cold path materializes any `.lazy_init` root once (suspending `tls_session`)
    /// and syncs all `.view_of` relative byte offsets and backing handles.
    inline fn materializeIfLazy(self: *ArrayBox) ext.Error!void {
        if (self.mat_state.load(.acquire) == 0) return;
        return self.materializeSlow();
    }

    fn materializeSlow(self: *ArrayBox) ext.Error!void {
        _ = std.c.pthread_mutex_lock(&g_lazy_mat_mu);
        var locked = true;
        defer if (locked) {
            _ = std.c.pthread_mutex_unlock(&g_lazy_mat_mu);
        };

        while (true) {
            if (self.mat_state.load(.acquire) == 0) return;

            // Walk to root and sum relative byte offsets across every `.view_of` hop.
            var cur = self;
            var total_rel_offset: usize = 0;
            while (true) {
                switch (cur.storage) {
                    .view_of => |v| {
                        total_rel_offset = std.math.add(usize, total_rel_offset, v.rel_byte_offset) catch return ext.Error.InvalidShape;
                        cur = v.parent;
                    },
                    else => break,
                }
            }
            const rb = cur;

            switch (rb.storage) {
                .lazy_init => |spec| {
                    if (spec.in_progress) {
                        _ = std.c.pthread_cond_wait(&g_lazy_mat_cond, &g_lazy_mat_mu);
                        continue;
                    }
                    spec.in_progress = true;
                    const dims_copy = rb._tensor_raw.shape;
                    const nd_copy: usize = rb._tensor_raw.ndim;
                    const dt_copy = rb._tensor_raw.dtype;
                    _ = std.c.pthread_mutex_unlock(&g_lazy_mat_mu);
                    locked = false;

                    // Suspend any active capture session so pre-existing lazy arrays materialize
                    // into real pooled buffers on stream 0 rather than transient capture arenas.
                    const saved_sess = tls_session;
                    tls_session = null;
                    const real_res = materializeLazySpec(dims_copy[0..nd_copy], dt_copy, spec);
                    tls_session = saved_sess;

                    _ = std.c.pthread_mutex_lock(&g_lazy_mat_mu);
                    locked = true;
                    const real_box = real_res catch |err| {
                        spec.in_progress = false;
                        _ = std.c.pthread_cond_broadcast(&g_lazy_mat_cond);
                        return err;
                    };

                    // Adopt `real_box` as `.view_of` parent so `rb` inherits `real_box`'s real
                    // `HoldContext`, `PooledBuf`, `owner`, and `write_epochs` cleanly.
                    const real_t = real_box._tensor_raw;
                    const rebound = if (real_t.mtlBuf()) |buf|
                        rb._tensor_raw.rebindBuffer(buf, real_t.hostPtr(), real_t.byteOffset(), real_t.owner)
                    else if (real_t.inlineBytes()) |ib|
                        rb._tensor_raw.withInline(ib)
                    else
                        rb._tensor_raw.clearBacking();
                    rb._tensor_raw = rebound catch |err| {
                        spec.in_progress = false;
                        _ = std.c.pthread_cond_broadcast(&g_lazy_mat_cond);
                        _ = std.c.pthread_mutex_unlock(&g_lazy_mat_mu);
                        locked = false;
                        real_box.release();
                        return err;
                    };
                    rb.storage = .{ .view_of = .{ .parent = real_box, .rel_byte_offset = 0 } };
                    rb.mat_state.store(0, .release);
                    _ = std.c.pthread_cond_broadcast(&g_lazy_mat_cond);

                    // Release `spec` outside `g_lazy_mat_mu` so child box drops never nest locks.
                    _ = std.c.pthread_mutex_unlock(&g_lazy_mat_mu);
                    locked = false;
                    spec.deinit();
                    _ = std.c.pthread_mutex_lock(&g_lazy_mat_mu);
                    locked = true;
                    continue;
                },
                else => {
                    try self.syncViewFromMaterializedRootLocked(rb, total_rel_offset);
                    return;
                },
            }
        }
    }

    /// Requires `g_lazy_mat_mu` held. Syncs `self._tensor_raw` from materialized root `rb`
    /// plus `total_rel_offset` and publishes `self.mat_state = 0`.
    fn syncViewFromMaterializedRootLocked(self: *ArrayBox, rb: *const ArrayBox, total_rel_offset: usize) ext.Error!void {
        if (self != rb) {
            const rb_t = rb._tensor_raw;
            if (rb_t.mtlBuf()) |buf| {
                const base_t = try self._tensor_raw.rebindBuffer(buf, rb_t.hostPtr(), rb_t.byteOffset(), rb_t.owner);
                self._tensor_raw = try base_t.advanceBytes(total_rel_offset);
            } else if (rb_t.inlineBytes()) |ib| {
                const base_t = try self._tensor_raw.withInline(ib);
                self._tensor_raw = try base_t.advanceBytes(total_rel_offset);
            } else {
                self._tensor_raw = self._tensor_raw.clearBacking();
            }
        }
        self.mat_state.store(0, .release);
    }

    inline fn gpuTensor(self: *ArrayBox) ext.Error!ext.Tensor {
        _ = try toQsDType(self.logical_dtype);
        try self.materializeIfLazy();
        return self._tensor_raw;
    }

    inline fn outputTensor(self: *const ArrayBox) ext.Tensor {
        std.debug.assert(self.mat_state.load(.acquire) == 0);
        std.debug.assert((toQsDType(self.logical_dtype) catch null) == self._tensor_raw.dtype);
        return self._tensor_raw;
    }

    inline fn hostPtrAfterEnsure(self: *const ArrayBox) ?[*]u8 {
        std.debug.assert(self.mat_state.load(.acquire) == 0);
        return self._tensor_raw.hostPtr();
    }

    /// Single-owner readiness/laziness query (`#1059` PR B).
    /// Returns `true` iff the root is still `.lazy_init` (or view sync failed, leaving
    /// `mat_state == 1` so the next `materializeIfLazy()` surfaces the error). Whenever this
    /// returns `false`, `self.mat_state == 0` and `self._tensor_raw` holds the synced backing.
    inline fn isLazy(self: *ArrayBox) bool {
        if (self.mat_state.load(.acquire) == 0) return false;
        return self.isLazySlow();
    }

    fn isLazySlow(self: *ArrayBox) bool {
        _ = std.c.pthread_mutex_lock(&g_lazy_mat_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_lazy_mat_mu);
        if (self.mat_state.load(.acquire) == 0) return false;
        var cur = self;
        var total_rel_offset: usize = 0;
        while (true) {
            switch (cur.storage) {
                .view_of => |v| {
                    total_rel_offset = std.math.add(usize, total_rel_offset, v.rel_byte_offset) catch return true;
                    cur = v.parent;
                },
                .lazy_init => return true,
                else => break,
            }
        }
        self.syncViewFromMaterializedRootLocked(cur, total_rel_offset) catch return true;
        return false;
    }

    fn rootBox(self: *ArrayBox) *ArrayBox {
        if (self.mat_state.load(.acquire) == 0) {
            var cur = self;
            while (true) {
                switch (cur.storage) {
                    .view_of => |v| cur = v.parent,
                    else => return cur,
                }
            }
        }
        _ = std.c.pthread_mutex_lock(&g_lazy_mat_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_lazy_mat_mu);
        var cur = self;
        while (true) {
            switch (cur.storage) {
                .view_of => |v| cur = v.parent,
                else => return cur,
            }
        }
    }

    fn rootBoxConst(self: *const ArrayBox) *const ArrayBox {
        if (self.mat_state.load(.acquire) == 0) {
            var cur = self;
            while (true) {
                switch (cur.storage) {
                    .view_of => |v| cur = v.parent,
                    else => return cur,
                }
            }
        }
        _ = std.c.pthread_mutex_lock(&g_lazy_mat_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_lazy_mat_mu);
        var cur = self;
        while (true) {
            switch (cur.storage) {
                .view_of => |v| cur = v.parent,
                else => return cur,
            }
        }
    }

    /// The one decision (#875 Decision 3(a), #777 D3) on whether an array's bytes may be written,
    /// by the root box's storage (set when that box was created) and the kind of write:
    /// - `.managed_payload` (mmap'd or wrapped external bytes, a load mapping included): neither;
    /// - `.tiny_const` (a slot of the shared constant ring): host writes only. A GPU write would be
    ///   tracked against the whole ring buffer, which every slot shares;
    /// - `.borrowed`: writable iff `!read_only` (`wrapBorrowedTensor` sets `read_only = true`);
    /// - everything else: both.
    /// Every write path asks with its access kind and refuses with `ImmutableBuffer`.
    fn isWritable(self: *const ArrayBox, kind: WriteKind) bool {
        return switch (self.rootBoxConst().storage) {
            .managed_payload => false,
            .tiny_const => kind == .host,
            .borrowed => |bw| !bw.read_only,
            else => true,
        };
    }

    fn snapshotWriteEpochs(self: *const ArrayBox) RuntimeEpochVec {
        var eps: RuntimeEpochVec = ZERO_RT_EPOCHS;
        inline for (0..MAX_GPU_STREAMS) |k| {
            eps[k] = self.write_epochs[k].load(.acquire);
        }
        return eps;
    }

    /// True iff this root box carries a write epoch belonging to the currently active `Runtime`.
    /// Any write epoch from a dead/shut-down runtime counts as finished (`#1317` D4).
    fn hasWriteEpochInActiveRuntime(self: *const ArrayBox) bool {
        const we = self.write_epochs[0].load(.acquire);
        if (we.isNone()) return false;
        const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return false;
        defer lease.release();
        return lease.rt.streams[0].belongsToStream(we);
    }

    /// Lazily wires `.managed_payload` (mmap'd model weights) buffers into the owning queue's
    /// `MTLResidencySet` through its inline `GpuHold.wireTracked()` (owner-gated via `withOwner`,
    /// P18, and bounded by `DeviceFacts.ledger` `wired_limit` / `budget`) on first GPU touch.
    /// When idle pooled slabs occupy the residency budget, trims idle pool residency once so model
    /// weights take priority over cached transient slabs. Denied weights stay tracked in
    /// `HoldContext` (for automatic re-wiring on `mlx_set_wired_limit` growth) and stamp
    /// `last_failed_epoch` so subsequent GPU ops skip lock/scan retries until headroom changes.
    fn ensureGpuResident(self: *ArrayBox) void {
        switch (self.storage) {
            .managed_payload => |*m| {
                if (m.gpu_hold.isWired()) return;
                if (m.gpu_hold.policy == .never or m.gpu_hold.raw == null or m.gpu_hold.len == 0) return;
                const hc = m.gpu_hold.hold.ctx;
                if (!hc.hasOwnerResidency()) return;
                const ep = hc.ledgerEpoch();
                if (m.gpu_hold.residency_slot.last_failed_epoch.load(.acquire) == ep) return;
                var admitted = m.gpu_hold.wireTracked();
                if (!admitted and @as(u64, @intCast(m.gpu_hold.len)) <= hc.wiredUnreservedCap()) {
                    if (RuntimeOwner.tryAcquireExistingNoWait()) |lease| {
                        defer lease.release();
                        if (lease.rt.ctx.holdContext() == hc) {
                            lease.rt.pool.trimResidencyFor(m.gpu_hold.len);
                            admitted = m.gpu_hold.wireTracked();
                        }
                    }
                }
            },
            else => {},
        }
    }

    fn markUsed(self: *ArrayBox, ep: RuntimeEpoch) void {
        if (ep.isNone()) return;
        const rb = self.rootBox();
        rb.ensureGpuResident();
        _ = rb.use_epochs[0].fetchMax(ep, .acq_rel);
    }

    fn markWritten(self: *ArrayBox, ep: RuntimeEpoch) void {
        if (ep.isNone()) return;
        const rb = self.rootBox();
        rb.ensureGpuResident();
        _ = rb.use_epochs[0].fetchMax(ep, .acq_rel);
        _ = rb.write_epochs[0].fetchMax(ep, .acq_rel);
    }

    fn syncStridesU(self: *ArrayBox) void {
        for (0..ext.types.MAX_DIMS) |i| {
            self.strides_u[i] = if (i < self._tensor_raw.ndim and self._tensor_raw.strides[i] >= 0)
                @intCast(self._tensor_raw.strides[i])
            else
                0;
        }
    }

    fn retain(self: *ArrayBox) void {
        if (self.activeHold()) |h| {
            h.retain();
        } else {
            _ = self.host_refs.fetchAdd(1, .monotonic);
        }
    }

    fn release(self: *ArrayBox) void {
        if (self.activeHold()) |h| {
            h.release();
        } else if (self.host_refs.fetchSub(1, .acq_rel) == 1) {
            self.dropSelf();
        }
    }

    /// Invokes a user `.managed_payload` `dtor(payload)` inside `RuntimeOwner`'s non-blocking
    /// section so callbacks triggered on a Metal completion handler thread or synchronously
    /// during teardown can never deadlock on `RuntimeOwner`'s lifecycle mutex (`#777` D1/B1).
    fn invokeManagedDtor(ctx_ptr: ?*anyopaque) callconv(.c) void {
        const self: *ArrayBox = @ptrCast(@alignCast(ctx_ptr orelse return));
        const m = &self.storage.managed_payload;
        if (m.user_dtor) |d| {
            RuntimeOwner.enterNoBlockSection();
            defer RuntimeOwner.leaveNoBlockSection();
            d(m.user_payload);
        }
    }

    /// Final container teardown invoked by `GpuHold.drop` for inline `.managed_payload` boxes
    /// strictly after `evict -> commit -> bufferRelease -> dtor(payload)` (`#1121` P3).
    fn dropManagedContainer(ctx_ptr: ?*anyopaque) void {
        const self: *ArrayBox = @ptrCast(@alignCast(ctx_ptr.?));
        if (self.storage.managed_payload.tracked_bytes > 0) {
            noteFreeBytes(self.storage.managed_payload.tracked_bytes);
        }
        std.heap.c_allocator.destroy(self);
    }

    fn dropSelf(self: *ArrayBox) void {
        switch (self.storage) {
            .empty, .arena_ref => {},
            .borrowed => |bw| if (bw.owner) |o| o.release(),
            .standalone_buf => |*b| b.deinit(),
            .host_buf => |hb| {
                if (hb.len > 0) std.heap.c_allocator.free(hb.ptr[0..hb.len]);
            },
            .view_of => |v| v.parent.release(),
            .lazy_init => |spec| spec.deinit(),
            .pooled_buf => |p| {
                if (p.pb.wide_gen == 0) {
                    noteFreeBytes(p.pb.capacity);
                    p.pool.release(p.pb);
                } else {
                    const freed_wide = p.pool.releaseReportingWideFreed(p.pb);
                    if (freed_wide > 0) noteFreeBytes(freed_wide);
                }
            },
            .tiny_const => |tc| tc.ring.releaseSlot(tc.slot_idx),
            .managed_payload => unreachable, // drops through inline `GpuHold.drop` -> `dropManagedContainer`
        }
        std.heap.c_allocator.destroy(self);
    }

    /// Final resource drop when `hold.refs` reaches 0 (either on the caller thread when GPU-idle,
    /// or inside a Metal command-buffer completion handler). Takes leaf locks only (`pool.mu`,
    /// ring `mu`; never `hc.mu` and never `RuntimeOwner`), holds no raw `*Runtime`, and never waits on GPU.
    fn dropHold(h: *ext.Hold) void {
        const self: *ArrayBox = @fieldParentPtr("hold", h);
        self.dropSelf();
    }
};

/// Internal raw handle extraction confined by `zigcheck` `MLX-BOX-1` strictly to lifecycle,
/// container, sync, and test hooks (never for compute ops).
fn rawBoxFromArr(arr: mlx_array) ?*ArrayBox {
    const p = arr.ctx orelse return null;
    return @ptrCast(@alignCast(p));
}

/// Default entry point for every device-only op: refuses `.float64` and `.complex64` BEFORE
/// reading dtype, shape, or storage (even for 0-element arrays) with a clear error naming the op.
fn deviceBoxFromArr(comptime op_name: []const u8, arr: mlx_array) ?*ArrayBox {
    const box = rawBoxFromArr(arr) orelse return null;
    if (toQsDType(box.logical_dtype)) |_| {} else |_| {
        recordUnsupportedDTypeError(op_name, box.logical_dtype);
        return null;
    }
    return box;
}

/// Comptime-gated entry point for ops listed in `host_f64_ops.tsv`: returns an opaque
/// `*LogicalBox` whose `meta().dtype` is `mlx_dtype` (no `ext.DType` field).
fn logicalBoxFromArr(comptime op_name: []const u8, arr: mlx_array) ?*LogicalBox {
    comptime host_f64_ops.requireListed(op_name);
    const box = rawBoxFromArr(arr) orelse return null;
    return box.toLogical();
}

fn arrFromBox(box: *ArrayBox) mlx_array {
    return .{ .ctx = @ptrCast(box) };
}

fn arrFromLogical(box: *LogicalBox) mlx_array {
    return .{ .ctx = @ptrCast(box) };
}

fn ensureHostReadableRaw(box: *ArrayBox) ext.Error!void {
    try box.materializeIfLazy();
    const rb = box.rootBox();
    if (tls_session) |sess| {
        if (sess.record_only) {
            const in_cap_arena = if (sess.arena) |ar| (rb._tensor_raw.mtlBuf() == ar.buf.raw) else false;
            if (in_cap_arena or rb._tensor_raw.patchId() != null or rb.hasWriteEpochInActiveRuntime()) {
                sess.non_recordable = true;
            }
            return;
        }
        if (sess.owner_rt_id == 0) {
            // Custom caller-owned `ActiveSession`: wait via tensor owner hold; never touch `RuntimeOwner`.
            if (rb._tensor_raw.owner) |owner| {
                owner.waitForReuse() catch |e| {
                    recordZigError(e);
                    return e;
                };
            }
            return;
        }
        const lease = RuntimeOwner.tryAcquireExisting() orelse return ext.Error.UnsupportedOperation;
        defer lease.release();
        if (lease.rt.ctx.id != sess.owner_rt_id) return ext.Error.UnsupportedOperation;
        const wes = rb.snapshotWriteEpochs();
        lease.rt.waitForEpochs(wes) catch |e| {
            if (e != error.CommandBufferExecutionFailed) recordZigError(e);
            return e;
        };
        return;
    }
    const wes = rb.snapshotWriteEpochs();
    if (RuntimeOwner.tryAcquireExisting()) |lease| {
        defer lease.release();
        lease.rt.waitForEpochs(wes) catch |e| {
            if (e != error.CommandBufferExecutionFailed) recordZigError(e);
            return e;
        };
    }
}

fn ensureHostReadable(box: *ArrayBox) ext.Error!void {
    return ensureHostReadableRaw(box);
}

/// Gate mutable host access (`mlx_array_data_raw`) so callers cannot overwrite a buffer while
/// any GPU command buffer is still reading or writing it.
fn ensureHostWritableRaw(box: *ArrayBox) ext.Error!void {
    try ensureHostReadableRaw(box);
    if (tls_session) |sess| {
        if (sess.record_only) return;
    }
    const rb = box.rootBox();
    if (rb._tensor_raw.owner) |owner| {
        if (owner.openCount() > 0 and tls_session == null) {
            if (RuntimeOwner.tryAcquireExisting()) |lease| {
                defer lease.release();
                lease.rt.streams[0].flushAsync() catch {};
            }
        }
        owner.waitForReuse() catch |e| {
            recordZigError(e);
            return e;
        };
    }
}

fn wrapPooledBox(
    rt: *Runtime,
    pb: root.pool.PooledBuf,
    dims: []const i32,
    dt: ext.DType,
) ext.Error!*ArrayBox {
    errdefer {
        if (pb.wide_gen == 0) {
            rt.pool.release(pb);
        } else {
            const freed_wide = rt.pool.releaseReportingWideFreed(pb);
            if (freed_wide > 0) noteFreeBytes(freed_wide);
        }
    }
    const box = std.heap.c_allocator.create(ArrayBox) catch return ext.Error.OutOfMemory;
    errdefer std.heap.c_allocator.destroy(box);
    const t = try pb.buf.asTensor(dims, dt);
    if (pb.wide_gen == 0) noteAllocBytes(pb.capacity);
    box.* = .{
        .hold = ext.Hold.init(ArrayBox.dropHold, rt.ctx.holdContext()),
        .has_hold = true,
        ._tensor_raw = t,
        .storage = .{ .pooled_buf = .{ .pb = pb, .pool = rt.pool } },
        .logical_dtype = fromQsDType(dt),
    };
    // Rule 2 (V2): CB binds retain the slab's own `BufferHold`, while `ArrayBox.dropHold` returns
    // the slab to MemPool immediately at CPU refcount 0 for same-stream timeline FIFO reuse.
    box._tensor_raw.owner = pb.buf.ownerHold();
    box.initContiguousLayout();
    box.assertDTypeInvariant();
    box.syncStridesU();
    return box;
}

fn allocFreshPooledBox(rt: *Runtime, dims: []const i32, dt: ext.DType, gpu_only: bool) ext.Error!*ArrayBox {
    const tmp_t = try ext.Tensor.initContiguous(null, 0, null, dims, dt);
    const need_bytes = pooledMinBytes(tmp_t.nbytes());
    const pb: root.pool.PooledBuf = if (!gpu_only)
        try rt.pool.acquire(need_bytes)
    else
        try rt.pool.acquireForGpu(need_bytes);
    return wrapPooledBox(rt, pb, dims, dt);
}

fn allocBoxWithPolicy(dims: []const i32, dt: ext.DType, gpu_only: bool) ext.Error!*ArrayBox {
    if (tls_session) |sess| {
        const rs = try resolveSessionRuntime(sess);
        defer rs.release();
        if (sess.arena) |ar| {
            const box = std.heap.c_allocator.create(ArrayBox) catch return ext.Error.OutOfMemory;
            errdefer std.heap.c_allocator.destroy(box);
            const t = try ar.allocTensor(dims, dt);
            if (sess.capture_allocs) |al_list| {
                al_list.append(sess.capture_allocator, .{
                    .old_off = t.byteOffset(),
                    .size = pooledMinBytes(t.nbytes()),
                }) catch return ext.Error.OutOfMemory;
            }
            if (sess.record_only) {
                box.* = .{
                    .hold = ext.Hold.init(ArrayBox.dropHold, rs.ctx.holdContext()),
                    .has_hold = true,
                    ._tensor_raw = t,
                    .storage = .arena_ref,
                    .logical_dtype = fromQsDType(dt),
                };
            } else {
                const owner = t.owner;
                if (owner) |o| o.retain();
                box.* = .{
                    .hold = ext.Hold.init(ArrayBox.dropHold, if (owner) |o| o.ctx else rs.ctx.holdContext()),
                    .has_hold = true,
                    ._tensor_raw = t,
                    .storage = .{ .borrowed = .{ .owner = owner, .read_only = false } },
                    .logical_dtype = fromQsDType(dt),
                };
            }
            box.initContiguousLayout();
            box.assertDTypeInvariant();
            box.syncStridesU();
            return box;
        }
        if (sess.owner_rt_id == 0) {
            // Custom caller-owned `ActiveSession` without an arena: allocate a standalone buffer on
            // `rs.ctx` so custom sessions never initialize or mix buffers with `RuntimeOwner` (`#777` D4).
            const tmp_t = try ext.Tensor.initContiguous(null, 0, null, dims, dt);
            const sz = pooledMinBytes(tmp_t.nbytes());
            var buf = if (!gpu_only and rs.ctx.dev.info.backend == .cuda)
                try root.buffer.Buffer.allocDomainWithHoldContext(rs.ctx.dev, sz, .unified_shared, rs.ctx.holdContext())
            else
                try rs.ctx.allocBuffer(sz);
            errdefer buf.deinit();
            var t = try buf.asTensor(dims, dt);
            t.owner = buf.ownerHold();
            const box = std.heap.c_allocator.create(ArrayBox) catch return ext.Error.OutOfMemory;
            box.* = .{
                .hold = ext.Hold.init(ArrayBox.dropHold, rs.ctx.holdContext()),
                .has_hold = true,
                ._tensor_raw = t,
                .storage = .{ .standalone_buf = buf },
                .logical_dtype = fromQsDType(dt),
            };
            box.initContiguousLayout();
            box.assertDTypeInvariant();
            box.syncStridesU();
            return box;
        }
    }

    const lease = try RuntimeOwner.acquireOrInit();
    defer lease.release();
    return allocFreshPooledBox(lease.rt, dims, dt, gpu_only);
}

fn recordCapturedExternalBoxes(
    sess: *ActiveSession,
    boxes: []const *ArrayBox,
    input_access: InputWriteAccess,
    all_written: bool,
) void {
    const ret_list = sess.capture_retained orelse return;
    for (boxes, 0..) |b, idx| {
        if (b._tensor_raw.patchId() != null) continue;
        const rb = b.rootBox();
        rb.ensureGpuResident();
        switch (rb.storage) {
            .tiny_const, .pooled_buf, .managed_payload, .borrowed, .standalone_buf => {
                // Skip capture-local `cap_arena` / `const_arena` boxes so `const_arena` constants
                // do not create redundant self-retentions in `GraphResources.retained_boxes`.
                if (rb.storage == .borrowed) {
                    if (rb._tensor_raw.mtlBuf()) |mb| {
                        if (sess.arena) |ar| if (ar.buf.raw == mb) continue;
                        if (sess.const_arena) |ca| if (ca.buf.raw == mb) continue;
                    }
                }
                const is_ro_weight = switch (rb.storage) {
                    .managed_payload => true,
                    .borrowed => |bw| bw.read_only,
                    else => false,
                };
                if (is_ro_weight) {
                    sess.capture_saw_managed_read = true;
                    const is_written = all_written or input_access.isWritten(idx);
                    if (is_written) {
                        sess.capture_saw_managed_write = true;
                    }
                }
                var exists = false;
                for (ret_list.items) |existing| {
                    if (existing == rb) {
                        exists = true;
                        break;
                    }
                }
                if (!exists) {
                    rb.retain();
                    ret_list.append(sess.capture_allocator, rb) catch {
                        rb.release();
                        sess.non_recordable = true;
                        return;
                    };
                }
            },
            .empty, .arena_ref, .host_buf, .view_of, .lazy_init => {},
        }
    }
}

fn allocOutputBox(dims: []const i32, dt: ext.DType) ext.Error!*ArrayBox {
    return allocBoxWithPolicy(dims, dt, true);
}

fn allocHostBox(dims: []const i32, dt: ext.DType) ext.Error!*ArrayBox {
    return allocBoxWithPolicy(dims, dt, false);
}

fn allocExactHostBox(dims: []const i32, dt: ext.DType) ext.Error!*ArrayBox {
    const lease = try RuntimeOwner.acquireOrInit();
    defer lease.release();
    const rt = lease.rt;
    const tmp_t = try ext.Tensor.initContiguous(null, 0, null, dims, dt);
    const pb = try rt.pool.acquireExactIdle(pooledMinBytes(tmp_t.nbytes()));
    return wrapPooledBox(rt, pb, dims, dt);
}

fn makeViewBox(parent: *ArrayBox, t: ext.Tensor) ext.Error!*ArrayBox {
    return makeViewBoxWithOffset(parent, t, 0);
}

inline fn hasNoBacking(t: ext.Tensor) bool {
    return t.mtlBuf() == null and t.hostPtr() == null and t.inlineBytes() == null and t.patchId() == null;
}

fn makeViewBoxWithOffset(parent: *ArrayBox, t: ext.Tensor, rel_byte_offset: usize) ext.Error!*ArrayBox {
    _ = try toQsDType(parent.logical_dtype);
    const box = std.heap.c_allocator.create(ArrayBox) catch return ext.Error.OutOfMemory;
    parent.retain();
    const parent_needs_sync = (parent.mat_state.load(.acquire) != 0);
    const stale_none = (!parent_needs_sync and hasNoBacking(t) and !hasNoBacking(parent._tensor_raw));
    const needs_sync: u8 = if (parent_needs_sync or stale_none) 1 else 0;
    var vt = t;
    vt.owner = if (needs_sync == 0) parent.rootBox()._tensor_raw.owner else null;
    const cc = checkContiguityLayout(vt.shapeSlice(), vt.stridesSlice());
    box.* = .{
        ._tensor_raw = vt,
        .storage = .{ .view_of = .{ .parent = parent, .rel_byte_offset = rel_byte_offset } },
        .mat_state = .init(needs_sync),
        .logical_dtype = fromQsDType(vt.dtype),
        .data_size = if (vt.elemCount() == 0) 0 else parent.data_size,
        .layout_flags = .{
            .contiguous = cc.row_contiguous or cc.col_contiguous or parent.layout_flags.contiguous,
            .row_contiguous = cc.row_contiguous,
            .col_contiguous = cc.col_contiguous,
        },
    };
    if (parent.holdContextOrNull()) |hc| {
        box.hold = ext.Hold.init(ArrayBox.dropHold, hc);
        box.has_hold = true;
    }
    box.assertDTypeInvariant();
    box.syncStridesU();
    return box;
}

fn makeLogicalView(parent: *LogicalBox, new_layout: TensorLayout) ext.Error!*LogicalBox {
    return makeLogicalViewWithOffset(parent, new_layout, parent.meta().dtype, 0);
}

fn makeLogicalViewWithOffset(
    parent: *LogicalBox,
    new_layout: TensorLayout,
    logical_dtype: mlx_dtype,
    rel_byte_offset: usize,
) ext.Error!*LogicalBox {
    const p = parent.raw();
    const box = std.heap.c_allocator.create(ArrayBox) catch return ext.Error.OutOfMemory;
    p.retain();
    errdefer {
        p.release();
        std.heap.c_allocator.destroy(box);
    }
    const parent_needs_sync = (p.mat_state.load(.acquire) != 0);
    var vt = p.viewBaseTensor();
    if (!parent_needs_sync and rel_byte_offset > 0) {
        vt = try vt.advanceBytes(rel_byte_offset);
    }
    vt.ndim = new_layout.ndim;
    vt.shape = new_layout.shape;
    vt.strides = new_layout.strides;
    if (toQsDType(logical_dtype)) |qs_dt| {
        vt.dtype = qs_dt;
    } else |_| if (logical_dtype == .float64) {
        vt.dtype = .uint64;
    }
    const stale_none = (!parent_needs_sync and hasNoBacking(vt) and !hasNoBacking(p._tensor_raw));
    const needs_sync: u8 = if (parent_needs_sync or stale_none) 1 else 0;
    vt.owner = if (needs_sync == 0) p.rootBox()._tensor_raw.owner else null;
    box.* = .{
        ._tensor_raw = vt,
        .storage = .{ .view_of = .{ .parent = p, .rel_byte_offset = rel_byte_offset } },
        .mat_state = .init(needs_sync),
        .logical_dtype = logical_dtype,
        .data_size = new_layout.data_size,
        .layout_flags = new_layout.flags,
    };
    if (p.holdContextOrNull()) |hc| {
        box.hold = ext.Hold.init(ArrayBox.dropHold, hc);
        box.has_hold = true;
    }
    box.assertDTypeInvariant();
    box.syncStridesU();
    return box.toLogical();
}

fn makeLazyInitBox(dims: []const i32, dt: ext.DType, spec: *LazyInitSpec) ext.Error!*ArrayBox {
    const t = try ext.Tensor.initContiguous(null, 0, null, dims, dt);
    const box = std.heap.c_allocator.create(ArrayBox) catch return ext.Error.OutOfMemory;
    box.* = .{
        ._tensor_raw = t,
        .storage = .{ .lazy_init = spec },
        .mat_state = .init(1),
        .logical_dtype = fromQsDType(dt),
    };
    box.initContiguousLayout();
    box.assertDTypeInvariant();
    box.syncStridesU();
    return box;
}

fn materializeLazySpec(dims: []const i32, dt: ext.DType, spec: *LazyInitSpec) ext.Error!*ArrayBox {
    return switch (spec.op) {
        .fill => |f| allocFillBoxConstant(dims, dt, 0.0, f.bits),
        .arange => |a| materializeArange(dims, dt, a.scalars, a.count),
        .uniform => |u| materializeRandomUniform(dims, dt, u.key, u.low, u.high),
        .normal => |n| if (n.loc_box != null or n.scale_box != null)
            materializeRandomNormalBroadcast(dims, dt, n.key, n.loc_box, n.scale_box)
        else
            materializeRandomNormal(dims, dt, n.key, n.loc, n.scale),
        .quant_out => |q| materializeQuantSlot(q.group, q.slot),
    };
}

fn materializeQuantSlot(group: *LazyQuantGroup, slot: u8) ext.Error!*ArrayBox {
    _ = std.c.pthread_mutex_lock(&group.mu);
    var locked = true;
    defer if (locked) {
        _ = std.c.pthread_mutex_unlock(&group.mu);
    };

    while (true) {
        if (group.materialized) {
            const chosen = group.out_boxes[slot] orelse return ext.Error.InvalidShape;
            chosen.retain();
            return chosen;
        }
        if (group.in_progress) {
            _ = std.c.pthread_cond_wait(&group.cond, &group.mu);
            continue;
        }
        group.in_progress = true;
        const inp = group.input orelse return ext.Error.InvalidShape;
        const kind = group.kind;
        _ = std.c.pthread_mutex_unlock(&group.mu);
        locked = false;

        var res_boxes: [3]?*ArrayBox = @splat(null);
        const mat_res: ext.Error!void = switch (kind) {
            .affine => |qd| blk: {
                const outs = materializeAffineQuantGroup(inp, qd) catch |err| break :blk err;
                res_boxes[0] = outs[0];
                res_boxes[1] = outs[1];
                res_boxes[2] = outs[2];
                break :blk {};
            },
            .mxfp => |m| blk: {
                const outs = materializeMxfpQuantGroup(inp, m.mode, m.rows, m.k) catch |err| break :blk err;
                res_boxes[0] = outs[0];
                res_boxes[1] = outs[1];
                break :blk {};
            },
        };

        _ = std.c.pthread_mutex_lock(&group.mu);
        locked = true;
        mat_res catch |err| {
            group.in_progress = false;
            _ = std.c.pthread_cond_broadcast(&group.cond);
            return err;
        };

        group.out_boxes = res_boxes;
        const old_inp = group.input;
        group.input = null;
        group.materialized = true;
        group.in_progress = false;
        _ = std.c.pthread_cond_broadcast(&group.cond);
        const chosen = group.out_boxes[slot] orelse return ext.Error.InvalidShape;
        chosen.retain();
        _ = std.c.pthread_mutex_unlock(&group.mu);
        locked = false;
        if (old_inp) |oi| oi.release();
        return chosen;
    }
}

inline fn isCpuStream(s: mlx_stream) bool {
    return s.ctx == @as(?*anyopaque, @ptrCast(&g_cpu_stream_token));
}

fn allocHostF64BoxWithLayout(layout: TensorLayout) ext.Error!*LogicalBox {
    var t = try ext.Tensor.initContiguous(null, 0, null, layout.shapeSlice(), .uint64);
    t.strides = layout.strides;
    const nb = std.math.mul(usize, layout.data_size, 8) catch return ext.Error.OutOfMemory;
    var buf_ptr: [*]align(8) u8 = @ptrFromInt(8);
    if (nb > 0) {
        const slice = std.heap.c_allocator.alignedAlloc(u8, .@"8", nb) catch return ext.Error.OutOfMemory;
        buf_ptr = slice.ptr;
        t = t.withHost(slice.ptr);
    }
    const box = std.heap.c_allocator.create(ArrayBox) catch {
        if (nb > 0) std.heap.c_allocator.free(buf_ptr[0..nb]);
        return ext.Error.OutOfMemory;
    };
    box.* = .{
        ._tensor_raw = t,
        .storage = .{ .host_buf = .{ .ptr = buf_ptr, .len = nb } },
        .logical_dtype = .float64,
        .data_size = layout.data_size,
        .layout_flags = layout.flags,
    };
    box.assertDTypeInvariant();
    box.syncStridesU();
    return box.toLogical();
}

fn allocHostF64Box(dims: []const i32) ext.Error!*LogicalBox {
    const tmp = try ext.Tensor.initContiguous(null, 0, null, dims, .uint64);
    return allocHostF64BoxWithLayout(.{
        .ndim = tmp.ndim,
        .shape = tmp.shape,
        .strides = tmp.strides,
        .data_size = tmp.elemCount(),
        .flags = LayoutFlags.forContiguous(dims),
    });
}

fn stridedElemOffset(shape: []const i32, strides: []const i64, flat_idx: usize) i64 {
    var rem = flat_idx;
    var off: i64 = 0;
    var d = shape.len;
    while (d > 0) {
        d -= 1;
        const dim: usize = @intCast(shape[d]);
        const coord = rem % dim;
        rem /= dim;
        off += @as(i64, @intCast(coord)) * strides[d];
    }
    return off;
}

fn readElemAsF64(box: *const LogicalBox, elem_off: i64) f64 {
    const base = box.hostPtrAfterEnsure() orelse return 0.0;
    const dt = box.meta().dtype;
    const bs: i64 = @intCast(mlx_dtype_size(dt));
    const byte_off = elem_off * bs;
    const p: [*]const u8 = if (byte_off >= 0) base + @as(usize, @intCast(byte_off)) else base - @as(usize, @intCast(-byte_off));
    return switch (dt) {
        .float64 => @bitCast(std.mem.readInt(u64, p[0..8], .little)),
        .bool_ => if (p[0] != 0) 1.0 else 0.0,
        .uint8 => @floatFromInt(p[0]),
        .int8 => @floatFromInt(@as(i8, @bitCast(p[0]))),
        .uint16 => @floatFromInt(std.mem.readInt(u16, p[0..2], .little)),
        .int16 => @floatFromInt(std.mem.readInt(i16, p[0..2], .little)),
        .uint32 => @floatFromInt(std.mem.readInt(u32, p[0..4], .little)),
        .int32 => @floatFromInt(std.mem.readInt(i32, p[0..4], .little)),
        .uint64 => @floatFromInt(std.mem.readInt(u64, p[0..8], .little)),
        .int64 => @floatFromInt(std.mem.readInt(i64, p[0..8], .little)),
        .float16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[0..2], .little)))),
        .bfloat16 => @floatCast(ext.bf16ToF32(std.mem.readInt(u16, p[0..2], .little))),
        .float32 => @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, p[0..4], .little)))),
        .complex64 => 0.0,
    };
}

const libm = struct {
    extern "c" fn pow(x: f64, y: f64) f64;
    extern "c" fn _simd_pow_d2(x: @Vector(2, f64), y: @Vector(2, f64)) @Vector(2, f64);
};

fn writeElemFromF64(dst_ptr: [*]u8, idx: usize, dt: ext.DType, v: f64) void {
    // Match stock MLX ARM64 C++ `static_cast<DstT>(double)`: sub-64-bit integer targets convert
    // via 64-bit signed truncating conversion (`fcvtzs x0, d0`) and keep the low bits; uint64
    // converts via unsigned 64-bit truncating conversion (`fcvtzu x0, d0`).
    const i64_bits: u64 = @bitCast(safeFloatToInt(i64, v));
    switch (dt) {
        .bool_ => dst_ptr[idx] = if (v != 0.0) 1 else 0,
        .uint8 => dst_ptr[idx] = @truncate(i64_bits),
        .int8 => dst_ptr[idx] = @truncate(i64_bits),
        .uint16 => std.mem.writeInt(u16, dst_ptr[idx * 2 ..][0..2], @truncate(i64_bits), .little),
        .int16 => std.mem.writeInt(i16, dst_ptr[idx * 2 ..][0..2], @bitCast(@as(u16, @truncate(i64_bits))), .little),
        .uint32 => std.mem.writeInt(u32, dst_ptr[idx * 4 ..][0..4], @truncate(safeFloatToInt(u64, v)), .little),
        .int32 => std.mem.writeInt(i32, dst_ptr[idx * 4 ..][0..4], @bitCast(@as(u32, @truncate(i64_bits))), .little),
        .uint64 => std.mem.writeInt(u64, dst_ptr[idx * 8 ..][0..8], safeFloatToInt(u64, v), .little),
        .int64 => std.mem.writeInt(i64, dst_ptr[idx * 8 ..][0..8], @bitCast(i64_bits), .little),
        .float16 => std.mem.writeInt(u16, dst_ptr[idx * 2 ..][0..2], @bitCast(@as(f16, @floatCast(v))), .little),
        .bfloat16 => std.mem.writeInt(u16, dst_ptr[idx * 2 ..][0..2], ext.types.f32ToBf16(@floatCast(v)), .little),
        .float32 => std.mem.writeInt(u32, dst_ptr[idx * 4 ..][0..4], @bitCast(@as(f32, @floatCast(v))), .little),
    }
}

fn copyHostF64Contiguous(src: *LogicalBox) ext.Error!*LogicalBox {
    const out = try allocHostF64Box(src.meta().shapeSlice());
    errdefer out.release();
    const total = src.meta().elemCount();
    if (total == 0) return out;
    const dst_f64: [*]f64 = @ptrCast(@alignCast(out.hostPtrAfterEnsure().?));
    if (src.meta().flags.row_contiguous) {
        @memcpy(out.hostPtrAfterEnsure().?[0..out.meta().nbytes()], src.hostPtrAfterEnsure().?[0..out.meta().nbytes()]);
        return out;
    }
    const shp = src.meta().shapeSlice();
    const str = src.meta().stridesSlice();
    for (0..total) |i| {
        const off = stridedElemOffset(shp, str, i);
        dst_f64[i] = readElemAsF64(src, off);
    }
    return out;
}

/// Stock MLX `Copy::eval` (`mlx/backend/common/common.cpp:55`): shares the immutable host buffer
/// with exact `shape`, `strides`, `data_size`, and `flags` (does NOT densify broadcast layouts).
fn copyHostF64PreserveLayout(src: *LogicalBox) ext.Error!*LogicalBox {
    return makeLogicalView(src, src.layout());
}

fn assignResult(res: *mlx_array, out_box: *ArrayBox) void {
    if (rawBoxFromArr(res.*)) |old| old.release();
    res.* = arrFromBox(out_box);
}

fn assignRetained(res: *mlx_array, out_box: *ArrayBox) void {
    out_box.retain();
    if (rawBoxFromArr(res.*)) |old| old.release();
    res.* = arrFromBox(out_box);
}

fn assignLogicalResult(res: *mlx_array, out_box: *LogicalBox) void {
    if (rawBoxFromArr(res.*)) |old| old.release();
    res.* = arrFromLogical(out_box);
}

fn assignLogicalRetained(res: *mlx_array, out_box: *LogicalBox) void {
    out_box.retain();
    if (rawBoxFromArr(res.*)) |old| old.release();
    res.* = arrFromLogical(out_box);
}

const OutputSpec = struct {
    dims: []const i32,
    dt: ext.DType,
    /// Strides, data_size and flags stock MLX gives this output (its `set_*_output_data` rules). Null: row contiguous.
    /// Later kernel choices read them, so a wrong layout changes bits of a later float reduction.
    layout: ?TensorLayout = null,

    fn apply(self: OutputSpec, box: *ArrayBox) void {
        const l = self.layout orelse return;
        std.debug.assert(std.mem.eql(i32, l.shapeSlice(), self.dims) and l.data_size <= @max(l.elemCount(), 1));
        box.setOutputLayout(l);
    }
};

/// Encodes an op onto the active `ActiveSession` encoder or onto the primary `ActiveStream`
/// (adaptive CB cadence and asynchronous CB commits with ZERO host waits).
fn encodeOp(
    inputs: []const *ArrayBox,
    outputs: []const *ArrayBox,
    comptime body: anytype,
    args: anytype,
) ext.Error!void {
    return encodeOpImpl(false, inputs, outputs, &.{}, &.{}, null, body, args);
}

/// Allocates one output box (using `.timeline` when encoding into stream 0's timeline CB, or
/// `.idle`/arena in sessions) and encodes the op in the same call.
fn encodeOpAlloc1(
    inputs: []const *ArrayBox,
    spec: OutputSpec,
    comptime body: anytype,
    args: anytype,
) ext.Error!*ArrayBox {
    var outs: [1]*ArrayBox = undefined;
    try encodeOpImpl(true, inputs, &.{}, &.{spec}, &outs, null, body, args);
    return outs[0];
}

/// Allocates `N` output boxes (using `.timeline` when encoding into stream 0's timeline CB, or
/// `.idle`/arena in sessions) and encodes the op in the same call.
fn encodeOpAllocN(
    comptime N: usize,
    inputs: []const *ArrayBox,
    specs: [N]OutputSpec,
    comptime body: anytype,
    args: anytype,
) ext.Error![N]*ArrayBox {
    var outs: [N]*ArrayBox = undefined;
    try encodeOpImpl(true, inputs, &.{}, &specs, &outs, null, body, args);
    return outs;
}

fn encodeOpImpl(
    comptime has_alloc: bool,
    inputs: []const *ArrayBox,
    outputs: []const *ArrayBox,
    alloc_specs: []const OutputSpec,
    alloc_out: []*ArrayBox,
    work_elems_override: ?usize,
    comptime body: anytype,
    args: anytype,
) ext.Error!void {
    if (comptime has_alloc) {
        std.debug.assert(outputs.len == 0 and alloc_specs.len == alloc_out.len);
    }
    for (inputs) |ib| {
        _ = toQsDType(ib.logical_dtype) catch return ext.Error.InvalidDType;
        try ib.materializeIfLazy();
    }
    if (comptime !has_alloc) {
        for (outputs) |ob| {
            _ = toQsDType(ob.logical_dtype) catch return ext.Error.InvalidDType;
            try ob.materializeIfLazy();
        }
    }
    var n_alloc: usize = 0;
    errdefer if (comptime has_alloc) {
        for (alloc_out[0..n_alloc]) |ob| ob.release();
    };

    if (tls_session) |sess| {
        const rs = try resolveSessionRuntime(sess);
        defer rs.release();
        if (comptime has_alloc) {
            for (alloc_specs, 0..) |spec, i| {
                alloc_out[i] = try allocBoxWithPolicy(spec.dims, spec.dt, true);
                spec.apply(alloc_out[i]);
                n_alloc = i + 1;
            }
        }
        const eff_outputs: []const *ArrayBox = if (comptime has_alloc) alloc_out else outputs;
        if (sess.record_only) {
            recordCapturedExternalBoxes(sess, inputs, .read_only, false);
            recordCapturedExternalBoxes(sess, eff_outputs, .read_only, true);
        } else if (rs.wave_engine) |we| {
            wavePrepareOp(we, rs.enc, inputs, eff_outputs, .read_only);
        }
        if (!rs.ep.isNone()) {
            for (inputs) |ib| ib.markUsed(rs.ep);
            for (eff_outputs) |ob| ob.markWritten(rs.ep);
        }
        if (comptime has_alloc) {
            try @call(.auto, body, .{ rs.ctx, rs.enc, eff_outputs } ++ args);
        } else {
            try @call(.auto, body, .{ rs.ctx, rs.enc } ++ args);
        }
        if (!sess.record_only) {
            if (rs.stream) |dst| {
                try dst.maybeEarlyKickExternal(sess.direct_token);
            }
        }
        return;
    }

    const lease = try RuntimeOwner.acquireOrInit();
    defer lease.release();
    const rt = lease.rt;
    if (comptime has_alloc) {
        if (alloc_specs.len > 0) {
            for (alloc_specs, 0..) |spec, i| {
                const tmp_t = try ext.Tensor.initContiguous(null, 0, null, spec.dims, spec.dt);
                const need_bytes = pooledMinBytes(tmp_t.nbytes());
                const pb = try rt.pool.acquireForGpuTimeline(need_bytes);
                alloc_out[i] = try wrapPooledBox(rt, pb, spec.dims, spec.dt);
                spec.apply(alloc_out[i]);
                n_alloc = i + 1;
            }
        }
    }
    const eff_outputs: []const *ArrayBox = if (comptime has_alloc) alloc_out else outputs;
    const st = &rt.streams[0];
    _ = std.c.pthread_mutex_lock(&st.mu);
    defer _ = std.c.pthread_mutex_unlock(&st.mu);
    try st.openEagerLocked();
    const ep = st.openRuntimeEpochLocked();
    for (inputs) |ib| {
        st.noteBindLocked(ib, ep);
        ib.markUsed(ep);
    }
    for (eff_outputs) |ob| {
        st.noteBindLocked(ob, ep);
        ob.markWritten(ep);
        if (work_elems_override == null and root.flush_policy.isHeavyOp(ob.meta().elemCount())) {
            st.cb_has_heavy_op = true;
        }
    }
    if (work_elems_override) |we| {
        if (root.flush_policy.isHeavyOp(we)) {
            st.cb_has_heavy_op = true;
        }
    }
    const enc = st.activeEncoderLocked();
    wavePrepareOp(&st.wave_engine, enc, inputs, eff_outputs, .read_only);
    const before = enc.dispatch_count;
    if (comptime has_alloc) {
        try @call(.auto, body, .{ &rt.ctx, enc, eff_outputs } ++ args);
    } else {
        try @call(.auto, body, .{ &rt.ctx, enc } ++ args);
    }
    const added = enc.dispatch_count -| before;
    if (st.isEagerOpenLocked()) {
        st.pending_dispatches += @max(added, 1);
        if (st.shouldFlushEagerLocked()) {
            try st.flushEagerLocked();
        }
    }
}

fn boxIsCaptureRetained(box: *const ArrayBox) bool {
    const sess = tls_session orelse return false;
    if (!sess.record_only) return false;
    const ret_list = sess.capture_retained orelse return false;
    for (ret_list.items) |existing| {
        if (existing == box) return true;
    }
    return false;
}

/// Validate explicitly declared `write_inputs` custom-kernel inputs before allocating outputs,
/// copying non-contiguous inputs, or mutating session/wave-engine state (#813, #875).
///
/// 1. Always fail closed (`Error.ImmutableBuffer`) when a declared writable slot targets
///    immutable storage (`.managed_payload` or `.tiny_const`).
/// 2. Always fail closed (`Error.UnsupportedOperation`) when a declared writable slot targets
///    an inline-only tensor (`mtl_buf == null and inline_ptr != null`).
/// 3. Under `QUICKSILVER_STRICT_COW=1` (`root.types.resolveStrictCowForCustomWrites`), fail closed
///    (`Error.SharedBufferAlias`) when a declared writable slot or any ancestor along its
///    `.view_of` chain has another live CPU owner (via tear-free `Hold.cpuRefCount()`).
fn validateCustomWriteInputs(
    inputs: []const *ArrayBox,
    write_in_mask: u32,
    caller_retained_inputs: bool,
    strict_cow_env_default: bool,
) ext.Error!void {
    if (write_in_mask == 0) return;
    const strict_cow = root.types.resolveStrictCowForCustomWrites(strict_cow_env_default);
    for (inputs, 0..) |ib, idx| {
        if (!root.op_contract.isWriteInputSlot(write_in_mask, idx)) continue;
        const ibt = try ib.gpuTensor();
        if (ibt.mtlBuf() == null and ibt.inlinePtr() != null) {
            return ext.Error.UnsupportedOperation;
        }
        const rb = ib.rootBox();
        if (!ib.isWritable(.gpu)) return ext.Error.ImmutableBuffer;
        if (strict_cow) {
            const leaf_cpu_refs = ib.cpuRefCount();
            var direct_ib_in_count: u32 = 0;
            if (caller_retained_inputs) {
                for (inputs) |other| {
                    if (other == ib) direct_ib_in_count += 1;
                }
            }
            const leaf_cap_ret: u32 = @intFromBool(boxIsCaptureRetained(ib));
            const max_leaf_sole: u32 = 1 + direct_ib_in_count + leaf_cap_ret;
            if (leaf_cpu_refs > max_leaf_sole) {
                return ext.Error.SharedBufferAlias;
            }
            if (ib != rb) {
                var cur: *ArrayBox = switch (ib.storage) {
                    .view_of => |v| v.parent,
                    else => unreachable,
                };
                while (true) {
                    const anc_cpu_refs = cur.cpuRefCount();
                    const anc_cap_ret: u32 = @intFromBool(boxIsCaptureRetained(cur));
                    if (anc_cpu_refs > 1 + anc_cap_ret) {
                        return ext.Error.SharedBufferAlias;
                    }
                    switch (cur.storage) {
                        .view_of => |v| cur = v.parent,
                        else => break,
                    }
                }
            }
        }
    }
}

fn buildVerifyBindingsForCustomOp(
    inputs: []const *ArrayBox,
    outputs: []const *ArrayBox,
    reflected_write_inputs: u32,
    input_names: []const []const u8,
    out: *[ext.types.MAX_METAL_BUFFERS]ext.custom_kernel.VerifyBinding,
) usize {
    var n: usize = 0;
    for (inputs, 0..) |ib, idx| {
        const it = ib.outputTensor();
        const mb = it.mtlBuf() orelse continue;
        if (n >= out.len) break;
        const is_w = root.op_contract.isWriteInputSlot(reflected_write_inputs, idx);
        const nm: []const u8 = if (idx < input_names.len) input_names[idx] else "";
        out[n] = .{
            .mtl_buf = mb,
            .span_start = it.byteOffset(),
            .span_end = it.byteOffset() +| it.nbytes(),
            .is_write = is_w,
            .slot = @intCast(idx),
            .name = nm,
        };
        n += 1;
    }
    for (outputs, 0..) |ob, oi| {
        const ot = ob.outputTensor();
        const mb = ot.mtlBuf() orelse continue;
        if (n >= out.len) break;
        out[n] = .{
            .mtl_buf = mb,
            .span_start = ot.byteOffset(),
            .span_end = ot.byteOffset() +| ot.nbytes(),
            .is_write = true,
            .slot = @intCast(inputs.len + oi),
            .name = "",
        };
        n += 1;
    }
    return n;
}

/// Allocates custom-kernel outputs (using `.timeline` when encoding into stream 0's timeline CB,
/// or `.idle`/arena in sessions) and encodes the custom Metal kernel in the same call.
fn encodeCustomOp(
    inputs: []const *ArrayBox,
    out_specs: []const OutputSpec,
    alloc_out: []*ArrayBox,
    reflected_write_inputs: u32,
    kernel_name: []const u8,
    input_names: []const []const u8,
    comptime body: anytype,
    args: anytype,
) ext.Error!void {
    std.debug.assert(out_specs.len == alloc_out.len);
    for (inputs) |ib| try ib.materializeIfLazy();
    var n_alloc: usize = 0;
    errdefer for (alloc_out[0..n_alloc]) |ob| ob.release();
    const input_access: InputWriteAccess = .{ .custom_reflected = reflected_write_inputs };

    if (tls_session) |sess| {
        const rs = try resolveSessionRuntime(sess);
        defer rs.release();
        for (out_specs, 0..) |spec, i| {
            alloc_out[i] = try allocBoxWithPolicy(spec.dims, spec.dt, true);
            spec.apply(alloc_out[i]);
            n_alloc = i + 1;
        }
        const eff_outputs: []const *ArrayBox = alloc_out;
        if (sess.record_only) {
            recordCapturedExternalBoxes(sess, inputs, input_access, false);
            recordCapturedExternalBoxes(sess, eff_outputs, .read_only, true);
            if (reflected_write_inputs != 0) {
                if (sess.capture_in_specs) |in_specs| {
                    for (inputs, 0..) |ib, idx| {
                        if (!input_access.isWritten(idx)) continue;
                        if (ib.outputTensor().patchId()) |pid| {
                            if (pid < in_specs.items.len) {
                                in_specs.items[pid].explicit_custom_write = true;
                            }
                        }
                    }
                }
            }
        } else if (comptime ext.custom_kernel.VERIFY_READONLY_INPUTS) {
            for (inputs) |ib| ib.rootBox().ensureGpuResident();
            for (eff_outputs) |ob| ob.rootBox().ensureGpuResident();
            ext.device.Stream.flushResidencyForVerify(rs.ctx.queue.vt, rs.ctx.queue.raw);
            const vctx = try rs.enc.verifyFlushQueueForCustom();
            var reopened = false;
            errdefer if (!reopened) rs.enc.verifyReopenAfterCustom(vctx.queue_raw) catch {};
            var vbinds: [ext.types.MAX_METAL_BUFFERS]ext.custom_kernel.VerifyBinding = undefined;
            const n_vb = buildVerifyBindingsForCustomOp(inputs, eff_outputs, reflected_write_inputs, input_names, &vbinds);
            var before_hashes: [ext.types.MAX_METAL_BUFFERS]u64 = undefined;
            try ext.custom_kernel.snapshotReadOnlyHashes(vctx.queue_raw, vbinds[0..n_vb], &before_hashes);
            var iso_cb = try ext.encoder.CommandBuffer.beginIsolatedForVerify(rs.ctx.queue.vt, vctx.queue_raw, vctx.hold_ctx);
            defer iso_cb.release();
            var iso_enc = try iso_cb.beginCompute();
            try @call(.auto, body, .{ rs.ctx, &iso_enc, eff_outputs } ++ args);
            iso_enc.end();
            _ = try iso_cb.commitAndWait();
            try ext.custom_kernel.checkReadOnlyHashes(vctx.queue_raw, kernel_name, vbinds[0..n_vb], &before_hashes);
            try rs.enc.verifyReopenAfterCustom(vctx.queue_raw);
            reopened = true;
            return;
        } else if (rs.wave_engine) |we| {
            wavePrepareOp(we, rs.enc, inputs, eff_outputs, input_access);
        }
        if (!rs.ep.isNone()) {
            for (inputs, 0..) |ib, idx| {
                if (input_access.isWritten(idx)) {
                    ib.markWritten(rs.ep);
                } else {
                    ib.markUsed(rs.ep);
                }
            }
            for (eff_outputs) |ob| ob.markWritten(rs.ep);
        }
        try @call(.auto, body, .{ rs.ctx, rs.enc, eff_outputs } ++ args);
        if (!sess.record_only) {
            if (rs.stream) |dst| {
                try dst.maybeEarlyKickExternal(sess.direct_token);
            }
        }
        return;
    }

    const lease = try RuntimeOwner.acquireOrInit();
    defer lease.release();
    const rt = lease.rt;
    if (out_specs.len > 0) {
        for (out_specs, 0..) |spec, i| {
            const tmp_t = try ext.Tensor.initContiguous(null, 0, null, spec.dims, spec.dt);
            const need_bytes = pooledMinBytes(tmp_t.nbytes());
            const pb = try rt.pool.acquireForGpuTimeline(need_bytes);
            alloc_out[i] = try wrapPooledBox(rt, pb, spec.dims, spec.dt);
            spec.apply(alloc_out[i]);
            n_alloc = i + 1;
        }
    }
    const eff_outputs: []const *ArrayBox = alloc_out;
    const st = &rt.streams[0];
    _ = std.c.pthread_mutex_lock(&st.mu);
    defer _ = std.c.pthread_mutex_unlock(&st.mu);

    if (comptime ext.custom_kernel.VERIFY_READONLY_INPUTS) {
        if (st.isEagerOpenLocked()) {
            try st.flushEagerLocked();
        }
        for (inputs) |ib| ib.rootBox().ensureGpuResident();
        for (eff_outputs) |ob| ob.rootBox().ensureGpuResident();
        ext.device.Stream.flushResidencyForVerify(rt.ctx.queue.vt, rt.ctx.queue.raw);
        // Wait for all prior work on stream 0's FIFO Metal queue before hashing read-only inputs.
        {
            var fence_cb = try rt.ctx.beginCommandBuffer(false);
            defer fence_cb.release();
            _ = try fence_cb.commitAndWait();
        }
        const queue_raw = rt.ctx.queue.raw;
        var vbinds: [ext.types.MAX_METAL_BUFFERS]ext.custom_kernel.VerifyBinding = undefined;
        const n_vb = buildVerifyBindingsForCustomOp(inputs, eff_outputs, reflected_write_inputs, input_names, &vbinds);
        var before_hashes: [ext.types.MAX_METAL_BUFFERS]u64 = undefined;
        try ext.custom_kernel.snapshotReadOnlyHashes(queue_raw, vbinds[0..n_vb], &before_hashes);
        {
            var iso_cb = try ext.encoder.CommandBuffer.beginIsolatedForVerify(rt.ctx.queue.vt, queue_raw, rt.ctx.holdContext());
            defer iso_cb.release();
            var iso_enc = try iso_cb.beginCompute();
            try @call(.auto, body, .{ &rt.ctx, &iso_enc, eff_outputs } ++ args);
            iso_enc.end();
            _ = try iso_cb.commitAndWait();
        }
        try ext.custom_kernel.checkReadOnlyHashes(queue_raw, kernel_name, vbinds[0..n_vb], &before_hashes);
        return;
    }

    try st.openEagerLocked();
    const ep = st.openRuntimeEpochLocked();
    for (inputs, 0..) |ib, idx| {
        st.noteBindLocked(ib, ep);
        if (input_access.isWritten(idx)) {
            ib.markWritten(ep);
        } else {
            ib.markUsed(ep);
        }
    }
    for (eff_outputs) |ob| {
        st.noteBindLocked(ob, ep);
        ob.markWritten(ep);
        if (root.flush_policy.isHeavyOp(ob.meta().elemCount())) {
            st.cb_has_heavy_op = true;
        }
    }
    const enc = st.activeEncoderLocked();
    wavePrepareOp(&st.wave_engine, enc, inputs, eff_outputs, input_access);
    const before = enc.dispatch_count;
    try @call(.auto, body, .{ &rt.ctx, enc, eff_outputs } ++ args);
    const added = enc.dispatch_count -| before;
    if (st.isEagerOpenLocked()) {
        st.pending_dispatches += @max(added, 1);
        if (st.shouldFlushEagerLocked()) {
            try st.flushEagerLocked();
        }
    }
}

// ── Zero-libmlx Single-Queue `NativeDirectSession` & Record-Only `NativeGraph` ─

pub const DEFAULT_GRAPH_CAPTURE_ARENA_BYTES: usize = 512 * 1024 * 1024;
pub const DEFAULT_GRAPH_CONST_ARENA_BYTES: usize = 256 * 1024;

/// Lightweight handle to an exclusive `ActiveStream` external session on stream 0.
/// All open-slot state (`cb`, `enc`, `epoch`, `token`) lives inside `ActiveStream.open`;
/// ownership is determined solely by matching `token` against `ActiveStream.open.external.token`.
///
/// Holder contract (D1): while a thread holds a `NativeDirectSession`, other threads' eager or
/// external opens on stream 0 wait until the holder commits or aborts. A session holder must not
/// wait for another thread's `mlx_*` call while holding the session.
pub const NativeDirectSession = struct {
    rt_id: u64 = 0,
    token: u64 = 0,
    /// Heap-owned `ActiveSession` frame pushed onto `tls_session` (never lives inside `Runtime`,
    /// so `shutdown()` / `initBackend()` while open can never leave `tls_session` dangling, `#777` D2).
    session: ?*ActiveSession = null,
    last_dispatches: u32 = 0,
    last_barriers: u32 = 0,

    pub fn init() NativeDirectSession {
        return .{};
    }

    /// Acquire stream 0's exclusive external open slot and push the session onto the thread's
    /// LIFO session stack. Refuses nested same-thread sessions with `UnsupportedOperation` (S02).
    pub fn begin(self: *NativeDirectSession, arena: ?*ext.Arena) ext.Error!void {
        return self.beginWithOptions(arena, true);
    }

    /// Acquire stream 0's exclusive external open slot with explicit concurrent/serial encoder
    /// selection (`enable_concurrent = false` runs serial encoder for 0-ULP reference parity).
    pub fn beginWithOptions(self: *NativeDirectSession, arena: ?*ext.Arena, enable_concurrent: bool) ext.Error!void {
        if (self.token != 0 or self.session != null) return ext.Error.UnsupportedOperation;
        const lease = try RuntimeOwner.acquireOrInit();
        defer lease.release();
        const rt = lease.rt;
        const st = &rt.streams[0];
        const token = try st.openExternal(.session, enable_concurrent, null);
        errdefer st.abortExternal(token) catch {};

        const sess = std.heap.c_allocator.create(ActiveSession) catch return ext.Error.OutOfMemory;
        sess.* = .{
            .ctx = undefined, // Always resolved dynamically via `resolveSessionRuntime` / `activeContext` while `owner_rt_id != 0`.
            .arena = arena,
            .enc = undefined, // Always resolved dynamically via `resolveSessionRuntime` while `owner_rt_id != 0`.
            .record_only = false,
            .non_recordable = false,
            .wave_engine = null,
            .owner_rt_id = rt.ctx.id,
            .direct_token = token,
        };
        pushSession(sess);
        self.rt_id = rt.ctx.id;
        self.token = token;
        self.session = sess;
        self.last_dispatches = 0;
        self.last_barriers = 0;
    }

    pub fn dispatchCount(self: *const NativeDirectSession) u32 {
        if (self.token == 0 or self.rt_id == 0) return self.last_dispatches;
        const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return self.last_dispatches;
        defer lease.release();
        if (lease.rt.ctx.id != self.rt_id) return self.last_dispatches;
        return lease.rt.streams[0].externalDispatchCount(self.token, self.last_dispatches);
    }

    pub fn barrierCount(self: *const NativeDirectSession) u32 {
        if (self.token == 0 or self.rt_id == 0) return self.last_barriers;
        const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return self.last_barriers;
        defer lease.release();
        if (lease.rt.ctx.id != self.rt_id) return self.last_barriers;
        return lease.rt.streams[0].externalBarrierCount(self.token, self.last_barriers);
    }

    pub fn isConcurrent(self: *const NativeDirectSession) bool {
        if (self.token == 0 or self.rt_id == 0) return false;
        const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return false;
        defer lease.release();
        if (lease.rt.ctx.id != self.rt_id) return false;
        return lease.rt.streams[0].externalIsConcurrent(self.token);
    }

    /// End encoding, signal the timeline event, commit residency, submit asynchronously into
    /// `ActiveStream`'s inflight ring (ZERO host wait), and return the submitted epoch.
    /// Refuses if a nested capture sits on top of the session stack (S09) or Runtime changed.
    pub fn commitAsync(self: *NativeDirectSession) ext.Error!RuntimeEpoch {
        const sess = self.session orelse return ext.Error.CommandBufferCommitFailed;
        if (self.token == 0 or self.rt_id == 0) return ext.Error.CommandBufferCommitFailed;
        // S09: refuse committing if another session (e.g. NativeGraph capture) is on top of stack.
        try popSession(sess);
        const tok = self.token;
        const rid = self.rt_id;
        defer {
            std.heap.c_allocator.destroy(sess);
            self.session = null;
            self.token = 0;
            self.rt_id = 0;
        }
        const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return ext.Error.UnsupportedOperation;
        defer lease.release();
        if (lease.rt.ctx.id != rid) return ext.Error.UnsupportedOperation;
        const st = &lease.rt.streams[0];
        self.last_dispatches = st.externalDispatchCount(tok, self.last_dispatches);
        self.last_barriers = st.externalBarrierCount(tok, self.last_barriers);
        const res = try st.commitExternal(tok, false);
        return res.committed_epoch;
    }

    /// End encoding, signal the timeline event, commit residency, submit, and wait for completion.
    pub fn commitAndWait(self: *NativeDirectSession) ext.Error!ext.GpuTiming {
        const sess = self.session orelse return ext.Error.CommandBufferCommitFailed;
        if (self.token == 0 or self.rt_id == 0) return ext.Error.CommandBufferCommitFailed;
        try popSession(sess);
        const tok = self.token;
        const rid = self.rt_id;
        defer {
            std.heap.c_allocator.destroy(sess);
            self.session = null;
            self.token = 0;
            self.rt_id = 0;
        }
        const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return ext.Error.UnsupportedOperation;
        defer lease.release();
        if (lease.rt.ctx.id != rid) return ext.Error.UnsupportedOperation;
        const st = &lease.rt.streams[0];
        self.last_dispatches = st.externalDispatchCount(tok, self.last_dispatches);
        self.last_barriers = st.externalBarrierCount(tok, self.last_barriers);
        const res = try st.commitExternal(tok, true);
        return res.timing;
    }

    /// Abort/cleanup if returning early before commit: always unwinds and frees the heap-owned
    /// `ActiveSession`, then aborts the open slot if the owning `Runtime` is still alive (`#777` D2).
    pub fn deinit(self: *NativeDirectSession) void {
        if (self.session) |sess| {
            self.session = null;
            unwindSession(sess);
            std.heap.c_allocator.destroy(sess);
        }
        const tok = self.token;
        const rid = self.rt_id;
        self.token = 0;
        self.rt_id = 0;
        if (tok == 0 or rid == 0) return;
        const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return;
        defer lease.release();
        if (lease.rt.ctx.id != rid) return;
        lease.rt.streams[0].abortExternal(tok) catch {};
    }
};

/// Record-only Metal 4 concurrent capture & replay graph over `ext.replay.ReplayGraph`.
/// Captures `mlx_*` and `mlx_fast_metal_kernel_apply` ops WITHOUT committing, schedules
/// concurrent waves via `scheduleConcurrentGraphWithPatches()`, compacts scratch allocations via
/// `compactGraphArena()` into an exact-sized resident `exec_arena`, and replays inside a
/// SINGLE `MTLDispatchTypeConcurrent` encoder with fresh refcounted `SlabPool` output boxes
/// (zero `exec_arena` output aliasing across segments or rounds).
/// Refcounted GPU resources owned by a finalized `NativeGraph` and retained by every
/// command buffer that replays the graph. Freed in the last holder's drop (either
/// `NativeGraph.deinit` when idle, or the last replay CB's completion handler).
const GraphResources = struct {
    hold: ext.Hold,
    exec_arena: ?ext.Arena = null,
    const_arena: ?ext.Arena = null,
    retained_boxes: std.ArrayListUnmanaged(*ArrayBox) = .empty,

    fn dropHold(h: *ext.Hold) void {
        const self: *GraphResources = @fieldParentPtr("hold", h);
        for (self.retained_boxes.items) |rb| rb.release();
        self.retained_boxes.deinit(std.heap.c_allocator);
        if (self.exec_arena) |*ea| {
            ea.deinit();
        }
        if (self.const_arena) |*ca| {
            ca.deinit();
        }
        std.heap.c_allocator.destroy(self);
    }
};

pub const NativeGraph = struct {
    const CaptureState = struct {
        cap_arena: ext.Arena,
        const_arena: ?ext.Arena = null,
        rec_enc: ext.Encoder,
        allocs: std.ArrayListUnmanaged(ext.replay.ArenaAlloc) = .empty,
        in_tensors: std.ArrayListUnmanaged(ext.Tensor) = .empty,
        bound_templates: std.ArrayListUnmanaged(*ArrayBox) = .empty,
        retained: std.ArrayListUnmanaged(*ArrayBox) = .empty,
        session: ActiveSession = undefined,
        prev_session: ?*ActiveSession = null,
    };

    const InputSpec = struct {
        dtype: ext.DType,
        ndim: u8,
        shape: [ext.types.MAX_DIMS]i32,
        strides: [ext.types.MAX_DIMS]i64,
        explicit_custom_write: bool = false,
    };

    allocator: std.mem.Allocator,
    rt_id: u64 = 0,
    graph: ext.ReplayGraph,
    resources: ?*GraphResources = null,
    enable_concurrent: bool = true,
    finalized: bool = false,
    n_waves: u32 = 0,
    internal_barriers: u32 = 0,
    compacted_bytes: usize = 0,
    in_count: usize = 0,
    direct_out_count: usize = 0,
    input_is_write: std.ArrayListUnmanaged(bool) = .empty,
    in_specs: std.ArrayListUnmanaged(InputSpec) = .empty,
    out_specs: std.ArrayListUnmanaged(ext.Tensor) = .empty,
    out_patch_ids: std.ArrayListUnmanaged(?u16) = .empty,
    out_direct_patch_ids: std.ArrayListUnmanaged(?u16) = .empty,
    ext_write_bufs: std.ArrayListUnmanaged(*anyopaque) = .empty,
    mutable_retained_bufs: std.ArrayListUnmanaged(*anyopaque) = .empty,
    has_managed_retained: bool = false,
    ext_write_has_managed: bool = false,
    retained_is_write: std.ArrayListUnmanaged(bool) = .empty,
    cap_state: ?*CaptureState = null,
    /// Test-only: records the last `exec_arena.buf.raw` created inside `finalizeCapture` so
    /// T13 / G5 can probe `MTLResidencySet` membership directly with `residencyContainsForTest`.
    last_exec_arena_raw_for_test: if (@import("builtin").is_test) ?*anyopaque else void =
        if (@import("builtin").is_test) null else {},

    pub fn init(allocator: std.mem.Allocator) NativeGraph {
        return .{
            .allocator = allocator,
            .graph = ext.ReplayGraph.init(allocator),
            .enable_concurrent = true,
        };
    }

    pub fn initWithOptions(allocator: std.mem.Allocator, enable_concurrent: bool) NativeGraph {
        return .{
            .allocator = allocator,
            .graph = ext.ReplayGraph.init(allocator),
            .enable_concurrent = enable_concurrent,
        };
    }

    fn releaseResources(self: *NativeGraph) void {
        if (self.resources) |gr| {
            self.resources = null;
            gr.hold.release();
        }
        self.retained_is_write.clearRetainingCapacity();
    }

    pub fn deinit(self: *NativeGraph) void {
        self.abortCapture();
        self.releaseResources();
        self.retained_is_write.deinit(self.allocator);
        self.mutable_retained_bufs.deinit(self.allocator);
        self.input_is_write.deinit(self.allocator);
        self.in_specs.deinit(self.allocator);
        self.out_specs.deinit(self.allocator);
        self.out_patch_ids.deinit(self.allocator);
        self.out_direct_patch_ids.deinit(self.allocator);
        self.ext_write_bufs.deinit(self.allocator);
        self.graph.deinit();
    }

    pub fn cmdCount(self: *const NativeGraph) usize {
        return self.graph.cmdCount();
    }

    pub fn waveCount(self: *const NativeGraph) u32 {
        return self.n_waves;
    }

    pub fn compactedArenaBytes(self: *const NativeGraph) usize {
        return self.compacted_bytes;
    }

    pub fn isFinalized(self: *const NativeGraph) bool {
        return self.finalized;
    }

    pub fn beginCaptureDefault(self: *NativeGraph) ext.Error!void {
        return self.beginCapture(DEFAULT_GRAPH_CAPTURE_ARENA_BYTES, DEFAULT_GRAPH_CONST_ARENA_BYTES);
    }

    pub fn beginCapture(
        self: *NativeGraph,
        cap_arena_bytes: usize,
        const_arena_bytes: usize,
    ) ext.Error!void {
        if (self.cap_state != null or self.finalized) return ext.Error.UnsupportedOperation;
        const lease = try RuntimeOwner.acquireOrInit();
        defer lease.release();
        const rt = lease.rt;
        self.rt_id = rt.ctx.id;
        self.graph.clear();
        self.in_count = 0;
        self.direct_out_count = 0;
        self.internal_barriers = 0;
        self.in_specs.clearRetainingCapacity();
        self.n_waves = 0;
        self.compacted_bytes = 0;
        self.input_is_write.clearRetainingCapacity();
        self.out_specs.clearRetainingCapacity();
        self.out_patch_ids.clearRetainingCapacity();
        self.out_direct_patch_ids.clearRetainingCapacity();
        self.ext_write_bufs.clearRetainingCapacity();
        self.releaseResources();

        var const_ar = try rt.ctx.createArena(const_arena_bytes);
        errdefer const_ar.deinit();

        const cs = self.allocator.create(CaptureState) catch return ext.Error.OutOfMemory;
        errdefer self.allocator.destroy(cs);
        cs.* = .{
            .cap_arena = try rt.ctx.createArena(cap_arena_bytes),
            .const_arena = const_ar,
            .rec_enc = .{ .vt = rt.ctx.dev.vt, .raw = null },
        };
        try cs.rec_enc.attachRecorder(&self.graph);

        _ = cs.const_arena.?.buf.wire();

        const const_ar_ptr: *ext.Arena = &cs.const_arena.?;
        cs.session = .{
            .ctx = undefined, // Always resolved dynamically via `resolveSessionRuntime` / `activeContext` / `RuntimeOwner` while `owner_rt_id != 0`.
            .arena = &cs.cap_arena,
            .const_arena = const_ar_ptr,
            .enc = &cs.rec_enc,
            .record_only = true,
            .non_recordable = false,
            .owner_rt_id = rt.ctx.id,
            .capture_allocs = &cs.allocs,
            .capture_retained = &cs.retained,
            .capture_in_specs = &self.in_specs,
            .capture_allocator = std.heap.c_allocator,
        };
        pushSession(&cs.session);
        self.cap_state = cs;
    }

    /// Register a live dynamic buffer (KV cache, slot inputs, step indices, state buffers, or
    /// double-buffered output) for replay-time binding. Caller frees the returned proxy `mlx_array`
    /// after capture completes.
    pub fn bindDynamic(self: *NativeGraph, template: mlx_array) ext.Error!mlx_array {
        const cs = self.cap_state orelse return ext.Error.UnsupportedOperation;
        const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return ext.Error.UnsupportedOperation;
        defer lease.release();
        if (self.rt_id == 0 or lease.rt.ctx.id != self.rt_id) return ext.Error.UnsupportedOperation;
        const src = deviceBoxFromArr("bind_dynamic", template) orelse return ext.Error.InvalidShape;
        if (src.storage == .empty) return ext.Error.InvalidShape;
        const st = try src.gpuTensor();
        const pid: u16 = std.math.cast(u16, self.in_count) orelse return ext.Error.BufferSlotOverflow;

        // Retain `src` until `finalizeCapture`/`abortCapture` so dropping `template` early cannot
        // dangle `cs.in_tensors` (`#777` D2).
        src.retain();
        cs.bound_templates.append(self.allocator, src) catch {
            src.release();
            return ext.Error.OutOfMemory;
        };
        errdefer {
            if (cs.bound_templates.pop()) |bt| bt.release();
        }
        cs.in_tensors.append(self.allocator, st) catch return ext.Error.OutOfMemory;
        self.in_specs.append(self.allocator, .{
            .dtype = st.dtype,
            .ndim = st.ndim,
            .shape = st.shape,
            .strides = st.strides,
        }) catch {
            _ = cs.in_tensors.pop();
            return ext.Error.OutOfMemory;
        };

        const t = try st.withPatch(pid);

        const proxy = std.heap.c_allocator.create(ArrayBox) catch {
            _ = cs.in_tensors.pop();
            _ = self.in_specs.pop();
            return ext.Error.OutOfMemory;
        };
        proxy.* = .{
            .hold = ext.Hold.init(ArrayBox.dropHold, lease.rt.ctx.holdContext()),
            .has_hold = true,
            ._tensor_raw = t,
            .storage = .arena_ref,
            .logical_dtype = fromQsDType(t.dtype),
            .data_size = src.data_size,
            .layout_flags = src.layout_flags,
        };
        proxy.assertDTypeInvariant();
        proxy.syncStridesU();
        self.in_count += 1;
        return arrFromBox(proxy);
    }

    pub fn abortCapture(self: *NativeGraph) void {
        const cs = self.cap_state orelse return;
        self.cap_state = null;
        unwindSession(&cs.session);
        for (cs.bound_templates.items) |bt| bt.release();
        cs.bound_templates.deinit(self.allocator);
        for (cs.retained.items) |rb| rb.release();
        cs.retained.deinit(std.heap.c_allocator);
        cs.in_tensors.deinit(self.allocator);
        cs.allocs.deinit(std.heap.c_allocator);
        if (cs.const_arena) |*ca| {
            ca.deinit();
            cs.const_arena = null;
        }
        cs.cap_arena.deinit();
        self.allocator.destroy(cs);
        self.graph.clear();
        self.in_count = 0;
        self.direct_out_count = 0;
        self.internal_barriers = 0;
        self.in_specs.clearRetainingCapacity();
        self.out_direct_patch_ids.clearRetainingCapacity();
        self.ext_write_bufs.clearRetainingCapacity();
        self.mutable_retained_bufs.clearRetainingCapacity();
        self.has_managed_retained = false;
        self.ext_write_has_managed = false;
        self.retained_is_write.clearRetainingCapacity();
    }

    /// Finalize record-only capture: runs `scheduleConcurrentGraphWithPatches()` +
    /// direct output binding + `compactGraphArena()` into an exact-sized resident `exec_arena`
    /// and frees the capture arena. Fails with `ext.Error.UnsupportedOperation` if any op was
    /// non-recordable so callers cleanly fall back to `NativeDirectSession`.
    pub fn finalizeCapture(self: *NativeGraph, outputs: []const mlx_array) ext.Error!void {
        const cs = self.cap_state orelse return ext.Error.UnsupportedOperation;
        try popSession(&cs.session);
        self.cap_state = null;
        defer {
            for (cs.bound_templates.items) |bt| bt.release();
            cs.bound_templates.deinit(self.allocator);
            for (cs.retained.items) |rb| rb.release();
            cs.retained.deinit(std.heap.c_allocator);
            cs.in_tensors.deinit(self.allocator);
            cs.allocs.deinit(std.heap.c_allocator);
            if (cs.const_arena) |*ca| {
                ca.deinit();
                cs.const_arena = null;
            }
            cs.cap_arena.deinit();
            self.allocator.destroy(cs);
        }
        errdefer {
            self.graph.clear();
            self.in_count = 0;
            self.direct_out_count = 0;
            self.internal_barriers = 0;
            self.out_specs.clearRetainingCapacity();
            self.out_patch_ids.clearRetainingCapacity();
            self.out_direct_patch_ids.clearRetainingCapacity();
            self.ext_write_bufs.clearRetainingCapacity();
            self.mutable_retained_bufs.clearRetainingCapacity();
            self.has_managed_retained = false;
            self.ext_write_has_managed = false;
            self.input_is_write.clearRetainingCapacity();
            self.in_specs.clearRetainingCapacity();
            self.releaseResources();
        }

        if (cs.session.non_recordable or self.graph.cmdCount() == 0) {
            return ext.Error.UnsupportedOperation;
        }

        const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return ext.Error.UnsupportedOperation;
        defer lease.release();
        if (self.rt_id == 0 or lease.rt.ctx.id != self.rt_id) return ext.Error.UnsupportedOperation;
        const rt = lease.rt;
        const cap_raw = cs.cap_arena.buf.raw;

        self.out_specs.ensureTotalCapacity(self.allocator, outputs.len) catch return ext.Error.OutOfMemory;
        self.out_patch_ids.ensureTotalCapacity(self.allocator, outputs.len) catch return ext.Error.OutOfMemory;
        for (outputs) |out_arr| {
            const ob = deviceBoxFromArr("encodeCustomOp", out_arr) orelse return ext.Error.InvalidShape;
            if (ob.storage == .empty) return ext.Error.InvalidShape;
            var spec_t = try ob.gpuTensor();
            // Clear capture-arena owner so `out_specs` never retains a dangling pointer after `cap_arena.deinit()`.
            spec_t.owner = null;
            self.out_specs.appendAssumeCapacity(spec_t);
            self.out_patch_ids.appendAssumeCapacity(spec_t.patchId());
        }

        var sched = try self.graph.scheduleConcurrentGraphWithPatches(
            cs.allocs.items,
            cap_raw,
            cs.in_tensors.items,
            self.enable_concurrent,
        );
        defer sched.deinit(self.allocator);
        self.n_waves = sched.n_waves;

        var int_barriers: u32 = 0;
        for (self.graph.cmds.items) |cmd| {
            if (cmd.barrier_before) int_barriers += 1;
        }
        self.internal_barriers = int_barriers;

        // Direct output binding: convert eligible contiguous non-aliased `cap_raw` output
        // allocations into replay-time `.patch_tensor` slots (`in_count + k`) so the producing
        // kernels write directly into freshly-allocated `SlabPool` output boxes (eliminating
        // both the trailing barrier + `encodeTensorCopy` wave AND reserving 0 `exec_arena` bytes).
        self.out_direct_patch_ids.ensureTotalCapacity(self.allocator, self.out_specs.items.len) catch return ext.Error.OutOfMemory;
        for (0..self.out_specs.items.len) |_| self.out_direct_patch_ids.appendAssumeCapacity(null);
        self.direct_out_count = 0;

        for (self.out_specs.items, 0..) |*os, oi| {
            if (self.out_patch_ids.items[oi] != null) continue;
            if (os.mtlBuf() != cap_raw) continue;
            if (!os.isRowContiguous() or os.elemCount() == 0) continue;
            const ai = ext.replay.findArenaAlloc(cs.allocs.items, os.byteOffset()) orelse continue;
            const al = cs.allocs.items[ai];
            if (os.byteOffset() != al.old_off) continue;
            if (pooledMinBytes(os.nbytes()) != al.size) continue;

            var shared_out = false;
            for (self.out_specs.items, 0..) |other_os, oj| {
                if (oj == oi) continue;
                if (other_os.mtlBuf() == cap_raw) {
                    if (ext.replay.findArenaAlloc(cs.allocs.items, other_os.byteOffset())) |other_ai| {
                        if (other_ai == ai) {
                            shared_out = true;
                            break;
                        }
                    }
                }
            }
            if (shared_out) continue;

            var has_write_binding = false;
            for (self.graph.bindings.items) |b| {
                if (b.kind == .buffer and b.bind_buf == cap_raw and b.is_write) {
                    if (ext.replay.findArenaAlloc(cs.allocs.items, b.offset_or_len) == ai) {
                        has_write_binding = true;
                        break;
                    }
                }
            }
            if (!has_write_binding) continue;

            const next_pid = std.math.cast(u16, self.in_count + self.direct_out_count) orelse continue;
            self.out_direct_patch_ids.items[oi] = next_pid;
            self.direct_out_count += 1;

            const cap_base: ext.replay.SlotBinding.Base = .{
                .raw = cap_raw,
                .host_ptr = if (cs.cap_arena.buf.ptr) |p| p + al.old_off else null,
                .off = al.old_off,
            };
            for (self.graph.bindings.items) |*b| {
                if (b.kind == .buffer and b.bind_buf == cap_raw) {
                    if (ext.replay.findArenaAlloc(cs.allocs.items, b.offset_or_len) == ai) {
                        b.toPatch(next_pid, cap_base);
                    }
                }
            }
            os.* = os.clearBacking();
        }

        var dummy_sentinel: u8 = 0;
        const dummy_raw: *anyopaque = @ptrCast(&dummy_sentinel);
        var sizing_arena: ext.Arena = .{
            .buf = .{
                .vt = rt.ctx.dev.vt,
                .raw = dummy_raw,
                .ptr = null,
                .len = cs.cap_arena.capacity(),
                .domain = .unified_shared,
            },
        };
        const compacted_hw = try self.graph.compactGraphArena(
            self.out_specs.items,
            cs.allocs.items,
            sched.cmd_waves,
            cap_raw,
            &sizing_arena,
        );
        self.compacted_bytes = compacted_hw;

        self.input_is_write.ensureTotalCapacity(self.allocator, self.in_count) catch return ext.Error.OutOfMemory;
        for (0..self.in_count) |_| self.input_is_write.appendAssumeCapacity(false);
        for (self.graph.bindings.items) |b| {
            if (b.kind == .patch_tensor and b.is_write and b.patch_id < self.in_count) {
                self.input_is_write.items[b.patch_id] = true;
            }
        }

        const gr = std.heap.c_allocator.create(GraphResources) catch return ext.Error.OutOfMemory;
        gr.* = .{
            .hold = ext.Hold.init(GraphResources.dropHold, rt.ctx.holdContext()),
        };
        errdefer gr.hold.release();

        if (compacted_hw > 0) {
            var exec_ar = try rt.ctx.createArena(compacted_hw);
            if (comptime @import("builtin").is_test) {
                self.last_exec_arena_raw_for_test = exec_ar.buf.raw;
            }
            _ = exec_ar.buf.wire();
            gr.hold.ctx.commitResident();
            const real_raw = exec_ar.buf.raw;
            const real_ptr = exec_ar.buf.ptr;
            const dummy_base: ext.replay.SlotBinding.Base = .{ .raw = dummy_raw, .host_ptr = null, .off = 0 };
            const real_base: ext.replay.SlotBinding.Base = .{ .raw = real_raw, .host_ptr = real_ptr, .off = 0 };
            for (self.graph.bindings.items) |*b| {
                if (b.kind == .buffer and b.bind_buf == dummy_raw) {
                    b.relocate(dummy_base, real_base);
                }
            }
            for (self.out_specs.items) |*os| {
                if (os.mtlBuf() == dummy_raw) {
                    os.* = try os.rebindBuffer(real_raw, real_ptr, os.byteOffset(), os.owner);
                }
            }
            gr.exec_arena = exec_ar;
        } else {
            gr.hold.ctx.commitResident();
        }
        // Any non-null copy-out / constant output spec points into `GraphResources`-owned buffers.
        for (self.out_specs.items) |*os| {
            if (os.mtlBuf() != null) {
                os.owner = &gr.hold;
            }
        }

        // Collect unique external (non-exec_arena) buffers written by `.buffer` bindings so
        // `replayIntoOpenStream` enforces exact RAW/WAW/WAR barriers with surrounding stream ops.
        const exec_raw_opt: ?*anyopaque = if (gr.exec_arena) |ea| ea.buf.raw else null;
        for (self.graph.bindings.items) |b| {
            if (b.kind == .buffer and b.is_write) {
                if (b.bind_buf) |mb| {
                    if (exec_raw_opt == null or mb != exec_raw_opt.?) {
                        var seen = false;
                        for (self.ext_write_bufs.items) |ex| {
                            if (ex == mb) {
                                seen = true;
                                break;
                            }
                        }
                        if (!seen) {
                            self.ext_write_bufs.append(self.allocator, mb) catch return ext.Error.OutOfMemory;
                        }
                    }
                }
            }
        }

        // Precompute `retained_is_write` aligned with `cs.retained` and deduplicated
        // `mutable_retained_bufs` (excluding strictly immutable `.managed_payload` weights)
        // so `WaveEngine` skips O(N^2) weight scans and false cap overflows.
        self.retained_is_write.clearRetainingCapacity();
        self.retained_is_write.ensureTotalCapacity(self.allocator, cs.retained.items.len) catch return ext.Error.OutOfMemory;
        self.mutable_retained_bufs.clearRetainingCapacity();
        self.has_managed_retained = cs.session.capture_saw_managed_read or cs.session.capture_saw_managed_write;
        self.ext_write_has_managed = cs.session.capture_saw_managed_write;
        for (cs.retained.items) |rb| {
            var is_w = false;
            const is_managed = switch (rb.rootBox().storage) {
                .managed_payload => true,
                .borrowed => |bw| bw.read_only,
                else => false,
            };
            if (rb.outputTensor().mtlBuf()) |mb| {
                for (self.ext_write_bufs.items) |eb| {
                    if (eb == mb) {
                        is_w = true;
                        break;
                    }
                }
                if (is_managed) {
                    self.has_managed_retained = true;
                    if (is_w) self.ext_write_has_managed = true;
                } else {
                    var seen = false;
                    for (self.mutable_retained_bufs.items) |mrb| {
                        if (mrb == mb) {
                            seen = true;
                            break;
                        }
                    }
                    if (!seen) {
                        self.mutable_retained_bufs.append(self.allocator, mb) catch return ext.Error.OutOfMemory;
                    }
                }
            }
            self.retained_is_write.appendAssumeCapacity(is_w);
        }

        // Pre-bake flat C-ABI replay tables for single-call cached-IMP Metal encoding.
        try self.graph.bakeReplayBatch();

        // Transfer `const_arena` and retained boxes to `GraphResources` (held per replay CB).
        gr.const_arena = cs.const_arena;
        cs.const_arena = null;
        gr.retained_boxes = cs.retained;
        cs.retained = .empty;
        self.resources = gr;
        self.finalized = true;
    }

    fn resolvePatchTensors(
        self: *const NativeGraph,
        dynamic_inputs: []const mlx_array,
        strict_cow_env: bool,
        stack_buf: *[128]ext.Tensor,
        heap_buf: *?[]ext.Tensor,
        stack_boxes: *[128]*ArrayBox,
        heap_boxes: *?[]*ArrayBox,
    ) ext.Error!struct { pts: []ext.Tensor, in_boxes: []*ArrayBox } {
        if (!self.finalized) return ext.Error.UnsupportedOperation;
        if (dynamic_inputs.len != self.in_count) return ext.Error.InvalidShape;
        const total_pts = self.in_count + self.direct_out_count;
        const dst_slice: []ext.Tensor = if (total_pts <= stack_buf.len)
            stack_buf[0..total_pts]
        else blk: {
            const allocd = self.allocator.alloc(ext.Tensor, total_pts) catch return ext.Error.OutOfMemory;
            heap_buf.* = allocd;
            break :blk allocd;
        };
        const box_slice: []*ArrayBox = if (self.in_count <= stack_boxes.len)
            stack_boxes[0..self.in_count]
        else blk: {
            const allocd = self.allocator.alloc(*ArrayBox, self.in_count) catch return ext.Error.OutOfMemory;
            heap_boxes.* = allocd;
            break :blk allocd;
        };
        for (dynamic_inputs, 0..) |arr, i| {
            const b = deviceBoxFromArr("encodeCustomOp", arr) orelse return ext.Error.InvalidShape;
            if (b.storage == .empty) return ext.Error.InvalidShape;
            if (i < self.in_specs.items.len) {
                const spec = self.in_specs.items[i];
                if (b.meta().dtype != spec.dtype) return ext.Error.InvalidShape;
                if (b.meta().ndim != spec.ndim) return ext.Error.InvalidShape;
                for (0..spec.ndim) |d| {
                    if (b.meta().shape[d] != spec.shape[d]) return ext.Error.InvalidShape;
                    if (spec.shape[d] > 1 and b.meta().strides[d] != spec.strides[d]) {
                        return ext.Error.InvalidShape;
                    }
                }
                if (spec.explicit_custom_write) {
                    const one_box = [_]*ArrayBox{b};
                    try validateCustomWriteInputs(&one_box, 0b0001, false, strict_cow_env);
                }
            }
            // Replay writes into an input the captured graph wrote in place.
            if (self.input_is_write.items[i] and !b.isWritable(.gpu)) {
                recordError("ImmutableBuffer: [replay] a slot the graph writes holds mapped weights or a shared constant");
                return ext.Error.ImmutableBuffer;
            }
            dst_slice[i] = try b.gpuTensor();
            box_slice[i] = b;
        }
        return .{ .pts = dst_slice, .in_boxes = box_slice };
    }

    /// Replays this `NativeGraph` directly into `ActiveStream`'s already-open concurrent
    /// `MTLComputeCommandEncoder` with ZERO command-buffer splits and direct output binding
    /// into freshly-allocated refcounted `SlabPool` boxes (zero `encodeTensorCopy` wave for
    /// direct-bound outputs). Tracks exact entry/exit RAW/WAW/WAR barriers via
    /// `WaveEngine` (including `exec_arena` so back-to-back replays of the same
    /// graph in one CB are strictly serialized across scratch).
    pub fn replayIntoOpenStream(
        self: *NativeGraph,
        dynamic_inputs: []const mlx_array,
        out_arrays: []mlx_array,
    ) ext.Error!RuntimeEpoch {
        if (!self.finalized or self.rt_id == 0) return ext.Error.UnsupportedOperation;
        const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return ext.Error.UnsupportedOperation;
        defer lease.release();
        if (lease.rt.ctx.id != self.rt_id) return ext.Error.UnsupportedOperation;
        const rt = lease.rt;
        if (tls_session) |sess| {
            if (sess.record_only or sess.owner_rt_id != self.rt_id or sess.direct_token == 0) return ext.Error.UnsupportedOperation;
        }
        const n_outs = self.out_specs.items.len;
        if (out_arrays.len != n_outs) return ext.Error.InvalidShape;

        var stack_pts: [128]ext.Tensor = undefined;
        var heap_pts: ?[]ext.Tensor = null;
        defer if (heap_pts) |hp| self.allocator.free(hp);
        var stack_boxes: [128]*ArrayBox = undefined;
        var heap_boxes: ?[]*ArrayBox = null;
        defer if (heap_boxes) |hb| self.allocator.free(hb);
        const resolved = try self.resolvePatchTensors(dynamic_inputs, rt.ctx.dev.env.strict_cow, &stack_pts, &heap_pts, &stack_boxes, &heap_boxes);
        const pts = resolved.pts;
        const in_boxes = resolved.in_boxes;
        const early_mode: ext.ReplayGraph.BarrierMode = if (self.enable_concurrent) .scheduled else .every_cmd;
        try self.graph.checkLive(pts[0..self.in_count], early_mode, rt.ctx.dev.vt.kind);

        // Allocate fresh refcounted SlabPool boxes outside `rt.stream.mu` so callers NEVER receive
        // raw `exec_arena` pointers and `SlabPool` lock ordering stays strictly outside `stream.mu`.
        var stack_outs: [128]?*ArrayBox = @splat(null);
        var heap_outs: ?[]?*ArrayBox = null;
        defer if (heap_outs) |ho| self.allocator.free(ho);
        const fresh_outs: []?*ArrayBox = if (n_outs <= stack_outs.len)
            stack_outs[0..n_outs]
        else blk: {
            const allocd = self.allocator.alloc(?*ArrayBox, n_outs) catch return ext.Error.OutOfMemory;
            @memset(allocd, null);
            heap_outs = allocd;
            break :blk allocd;
        };
        defer {
            for (fresh_outs) |opt_b| {
                if (opt_b) |b| b.release();
            }
        }

        var any_copy_out = false;
        const on_timeline = (tls_session == null);
        for (self.out_specs.items, 0..) |*os, i| {
            if (self.out_patch_ids.items[i] == null) {
                const tmp_t = try ext.Tensor.initContiguous(null, 0, null, os.shapeSlice(), os.dtype);
                const need_bytes = pooledMinBytes(tmp_t.nbytes());
                const pb = if (on_timeline)
                    try rt.pool.acquireForGpuTimeline(need_bytes)
                else
                    try rt.pool.acquireForGpu(need_bytes);
                const fb = try wrapPooledBox(rt, pb, os.shapeSlice(), os.dtype);
                fresh_outs[i] = fb;
                if (self.out_direct_patch_ids.items[i]) |dpid| {
                    pts[dpid] = fb.outputTensor();
                } else if (os.elemCount() > 0) {
                    any_copy_out = true;
                }
            }
        }

        var ep: RuntimeEpoch = .none;
        {
            _ = std.c.pthread_mutex_lock(&rt.streams[0].mu);
            defer _ = std.c.pthread_mutex_unlock(&rt.streams[0].mu);

            try rt.streams[0].openEagerLocked();
            ep = rt.streams[0].openRuntimeEpochLocked();
            const enc = rt.streams[0].activeEncoderLocked();

            // Retain the graph's resources and all dynamic inputs/outputs on this command buffer.
            if (self.resources) |gr| {
                try enc.addGraphHold(&gr.hold);
                for (gr.retained_boxes.items, 0..) |rb, i| {
                    if (i < self.retained_is_write.items.len and self.retained_is_write.items[i]) {
                        rb.markWritten(ep);
                    } else {
                        rb.markUsed(ep);
                    }
                }
            }
            for (in_boxes, 0..) |ib, i| {
                if (self.input_is_write.items[i]) {
                    ib.markWritten(ep);
                } else {
                    ib.markUsed(ep);
                }
                if (ib.outputTensor().owner) |oh| try enc.addHoldForBuf(oh, ib.outputTensor().mtlBuf());
            }
            for (fresh_outs) |opt_fb| {
                if (opt_fb) |fb| {
                    fb.markWritten(ep);
                    if (fb.outputTensor().owner) |oh| try enc.addHoldForBuf(oh, fb.outputTensor().mtlBuf());
                    if (root.flush_policy.isHeavyOp(fb.meta().elemCount())) {
                        rt.streams[0].cb_has_heavy_op = true;
                    }
                }
            }

            const exec_raw: ?*anyopaque = if (self.resources) |gr| (if (gr.exec_arena) |ea| ea.buf.raw else null) else null;
            const bt_enabled = rt.streams[0].wave_engine.enabled;

            wavePrepareGraphReplay(
                &rt.streams[0].wave_engine,
                enc,
                in_boxes,
                self.input_is_write.items,
                fresh_outs,
                exec_raw,
                self.ext_write_bufs.items,
                self.mutable_retained_bufs.items,
                self.has_managed_retained,
                self.ext_write_has_managed,
            );

            const barrier_mode: ext.ReplayGraph.BarrierMode = if (!bt_enabled)
                .none
            else if (!self.enable_concurrent)
                .every_cmd
            else
                .scheduled;

            const before = enc.dispatch_count;
            if (comptime ext.custom_kernel.VERIFY_READONLY_INPUTS) {
                for (in_boxes) |ib| ib.rootBox().ensureGpuResident();
                for (fresh_outs) |opt_fb| {
                    if (opt_fb) |fb| fb.rootBox().ensureGpuResident();
                }
                ext.device.Stream.flushResidencyForVerify(rt.ctx.queue.vt, rt.ctx.queue.raw);
            }
            {
                // A graph's commands carry the backend's own table and their own barriers.
                const window = order_window.forEncoder(enc);
                if (window) |w| w.beginDirect(enc);
                defer if (window) |w| w.endDirect(enc);
                self.graph.replayWithMode(enc, pts, barrier_mode) catch |e| {
                    if (bt_enabled) {
                        enc.memoryBarrierBuffers();
                        rt.streams[0].wave_engine.barrier_count += 1;
                        rt.streams[0].wave_engine.reset();
                    }
                    return e;
                };

                if (any_copy_out) {
                    if (bt_enabled) enc.memoryBarrierBuffers();
                    for (self.out_specs.items, 0..) |os, i| {
                        if (self.out_direct_patch_ids.items[i] == null) {
                            if (fresh_outs[i]) |fb| {
                                if (os.elemCount() > 0) {
                                    encodeTensorCopy(&rt.ctx, enc, os, fb.outputTensor()) catch |e| {
                                        if (bt_enabled) {
                                            enc.memoryBarrierBuffers();
                                            rt.streams[0].wave_engine.barrier_count += 1;
                                            rt.streams[0].wave_engine.reset();
                                        }
                                        return e;
                                    };
                                }
                            }
                        }
                    }
                }
            }

            const graph_barriers: u32 = switch (barrier_mode) {
                .none => 0,
                .scheduled => self.internal_barriers,
                .every_cmd => @intCast(self.graph.cmds.items.len -| 1),
            };
            const copy_barriers: u32 = if (any_copy_out and bt_enabled) 1 else 0;
            waveFinishGraphReplay(
                &rt.streams[0].wave_engine,
                enc,
                graph_barriers + copy_barriers,
                in_boxes,
                self.input_is_write.items,
                fresh_outs,
                exec_raw,
                self.ext_write_bufs.items,
                self.mutable_retained_bufs.items,
                self.has_managed_retained,
                self.ext_write_has_managed,
            );

            const added = enc.dispatch_count -| before;
            if (rt.streams[0].isEagerOpenLocked()) {
                rt.streams[0].pending_dispatches += @max(added, 1);
                rt.streams[0].cb_has_graph_replay = true;
                if (rt.streams[0].shouldFlushEagerLocked()) {
                    try rt.streams[0].flushEagerLocked();
                }
            }
        }

        // Assign results outside `rt.stream.mu` so releasing any previous `out_arrays[i]` box
        // can never deadlock if it is a `.managed_payload` that calls `waitForEpoch`.
        for (self.out_specs.items, 0..) |os, i| {
            if (self.out_patch_ids.items[i]) |pid| {
                const in_box = in_boxes[pid];
                const in_t = try in_box.gpuTensor();
                const t = try os.resolvePatchView(in_t);
                const view = try makeViewBoxWithOffset(in_box, t, os.patchRelOffset());
                if (self.input_is_write.items[pid]) {
                    view.markWritten(ep);
                } else {
                    view.markUsed(ep);
                }
                assignResult(&out_arrays[i], view);
            } else {
                const fb = fresh_outs[i].?;
                fresh_outs[i] = null;
                assignResult(&out_arrays[i], fb);
            }
        }
        return ep;
    }

    /// Replays into the open stream and immediately commits the CB asynchronously under ONE
    /// scoped `RuntimeLease` (for explicit early-kick callers such as `HYBRID_KICK=1` Segment 0).
    pub fn replayIntoOpenStreamAndFlush(
        self: *NativeGraph,
        dynamic_inputs: []const mlx_array,
        out_arrays: []mlx_array,
    ) ext.Error!RuntimeEpoch {
        if (!self.finalized or self.rt_id == 0) return ext.Error.UnsupportedOperation;
        const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return ext.Error.UnsupportedOperation;
        defer lease.release();
        if (lease.rt.ctx.id != self.rt_id) return ext.Error.UnsupportedOperation;
        const ep = try self.replayIntoOpenStream(dynamic_inputs, out_arrays);
        try lease.rt.streams[0].flushAsyncIfRuntimeEpoch(ep);
        return ep;
    }

    fn replaySubmit(
        self: *NativeGraph,
        dynamic_inputs: []const mlx_array,
        out_arrays: []mlx_array,
        comptime wait: bool,
    ) ext.Error!(if (wait) ext.GpuTiming else RuntimeEpoch) {
        if (!self.finalized or self.rt_id == 0) return ext.Error.UnsupportedOperation;
        if (tls_session) |sess| {
            if (sess.record_only) return ext.Error.UnsupportedOperation;
        }
        const n_outs = self.out_specs.items.len;
        if (out_arrays.len != n_outs) return ext.Error.InvalidShape;
        const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return ext.Error.UnsupportedOperation;
        defer lease.release();
        if (lease.rt.ctx.id != self.rt_id) return ext.Error.UnsupportedOperation;
        const rt = lease.rt;

        var stack_pts: [128]ext.Tensor = undefined;
        var heap_pts: ?[]ext.Tensor = null;
        defer if (heap_pts) |hp| self.allocator.free(hp);
        var stack_boxes: [128]*ArrayBox = undefined;
        var heap_boxes: ?[]*ArrayBox = null;
        defer if (heap_boxes) |hb| self.allocator.free(hb);
        const resolved = try self.resolvePatchTensors(dynamic_inputs, rt.ctx.dev.env.strict_cow, &stack_pts, &heap_pts, &stack_boxes, &heap_boxes);
        const pts = resolved.pts;
        const in_boxes = resolved.in_boxes;
        const early_mode: ext.ReplayGraph.BarrierMode = if (self.enable_concurrent) .scheduled else .none;
        try self.graph.checkLive(pts[0..self.in_count], early_mode, rt.ctx.dev.vt.kind);

        // Allocate fresh refcounted SlabPool boxes for every non-pass-through output so callers
        // NEVER receive raw `exec_arena` pointers (eliminates cross-segment & cross-round aliasing).
        var stack_outs: [128]?*ArrayBox = @splat(null);
        var heap_outs: ?[]?*ArrayBox = null;
        defer if (heap_outs) |ho| self.allocator.free(ho);
        const fresh_outs: []?*ArrayBox = if (n_outs <= stack_outs.len)
            stack_outs[0..n_outs]
        else blk: {
            const allocd = self.allocator.alloc(?*ArrayBox, n_outs) catch return ext.Error.OutOfMemory;
            @memset(allocd, null);
            heap_outs = allocd;
            break :blk allocd;
        };
        defer {
            for (fresh_outs) |opt_b| {
                if (opt_b) |b| b.release();
            }
        }

        var any_copy_out = false;
        for (self.out_specs.items, 0..) |*os, i| {
            if (self.out_patch_ids.items[i] == null) {
                const fb = try allocFreshPooledBox(
                    rt,
                    os.shapeSlice(),
                    os.dtype,
                    true,
                );
                fresh_outs[i] = fb;
                if (self.out_direct_patch_ids.items[i]) |dpid| {
                    pts[dpid] = fb.outputTensor();
                } else if (os.elemCount() > 0) {
                    any_copy_out = true;
                }
            }
        }

        const use_concurrent = self.enable_concurrent;
        // Owner refuses nested same-thread external open (S02) and serializes cross-thread opens (D1).
        const token = try rt.streams[0].openExternal(.replay, use_concurrent, 0);
        var committed = false;
        errdefer if (!committed) {
            rt.streams[0].abortExternal(token) catch {};
        };

        var ep: RuntimeEpoch = .none;
        {
            _ = std.c.pthread_mutex_lock(&rt.streams[0].mu);
            defer _ = std.c.pthread_mutex_unlock(&rt.streams[0].mu);
            ep = rt.streams[0].openRuntimeEpochLocked();
            const enc = rt.streams[0].activeEncoderLocked();
            if (self.resources) |gr| {
                try enc.addGraphHold(&gr.hold);
            }
            for (in_boxes) |ib| {
                if (ib.outputTensor().owner) |oh| try enc.addHoldForBuf(oh, ib.outputTensor().mtlBuf());
            }
            for (fresh_outs) |opt_fb| {
                if (opt_fb) |fb| {
                    if (fb.outputTensor().owner) |oh| try enc.addHoldForBuf(oh, fb.outputTensor().mtlBuf());
                }
            }
            const barrier_mode: ext.ReplayGraph.BarrierMode = if (use_concurrent)
                .scheduled
            else
                .none;
            if (comptime ext.custom_kernel.VERIFY_READONLY_INPUTS) {
                for (in_boxes) |ib| ib.rootBox().ensureGpuResident();
                for (fresh_outs) |opt_fb| {
                    if (opt_fb) |fb| fb.rootBox().ensureGpuResident();
                }
                ext.device.Stream.flushResidencyForVerify(rt.ctx.queue.vt, rt.ctx.queue.raw);
            }
            try self.graph.replayWithMode(enc, pts, barrier_mode);
            if (any_copy_out) {
                // Single barrier after final graph wave so all output copies run concurrently in 1 wave.
                if (barrierTrackingEnabled(use_concurrent)) enc.memoryBarrierBuffers();
                for (self.out_specs.items, 0..) |os, i| {
                    if (self.out_direct_patch_ids.items[i] == null) {
                        if (fresh_outs[i]) |fb| {
                            if (os.elemCount() > 0) {
                                try encodeTensorCopy(&rt.ctx, enc, os, fb.outputTensor());
                            }
                        }
                    }
                }
            }
        }

        // Ensure first-touch dynamic inputs are registered in MTLResidencySet BEFORE
        // `commitExternal` calls `commitResidency()` and commits the command buffer.
        for (in_boxes) |ib| ib.rootBox().ensureGpuResident();

        committed = true;
        const commit_res = try rt.streams[0].commitExternal(token, wait);
        const submit_res = if (wait) commit_res.timing else commit_res.committed_epoch;

        for (in_boxes, 0..) |ib, i| {
            if (self.input_is_write.items[i]) {
                ib.markWritten(ep);
            } else {
                ib.markUsed(ep);
            }
        }
        if (self.resources) |gr| {
            for (gr.retained_boxes.items, 0..) |rb, i| {
                if (i < self.retained_is_write.items.len and self.retained_is_write.items[i]) {
                    rb.markWritten(ep);
                } else {
                    rb.markUsed(ep);
                }
            }
        }
        for (fresh_outs) |opt_fb| {
            if (opt_fb) |fb| fb.markWritten(ep);
        }

        for (self.out_specs.items, 0..) |os, i| {
            if (self.out_patch_ids.items[i]) |pid| {
                const in_box = in_boxes[pid];
                const in_t = try in_box.gpuTensor();
                const t = try os.resolvePatchView(in_t);
                const view = try makeViewBoxWithOffset(in_box, t, os.patchRelOffset());
                if (self.input_is_write.items[pid]) {
                    view.markWritten(ep);
                } else {
                    view.markUsed(ep);
                }
                assignResult(&out_arrays[i], view);
            } else {
                const fb = fresh_outs[i].?;
                fresh_outs[i] = null;
                assignResult(&out_arrays[i], fb);
            }
        }
        return submit_res;
    }

    pub fn replayAsync(
        self: *NativeGraph,
        dynamic_inputs: []const mlx_array,
        out_arrays: []mlx_array,
    ) ext.Error!RuntimeEpoch {
        return self.replayIntoOpenStream(dynamic_inputs, out_arrays);
    }

    pub fn replayAndWait(
        self: *NativeGraph,
        dynamic_inputs: []const mlx_array,
        out_arrays: []mlx_array,
    ) ext.Error!ext.GpuTiming {
        return self.replaySubmit(dynamic_inputs, out_arrays, true);
    }
};

inline fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

/// Single-owner elem kernel bundle pure in `(MathCaller, MathOrder)` (asserted by CPU test `mlx_* binding sites`).
pub fn elemBundle(fn_name_z: [:0]const u8, order: root.types.MathOrder, caller: root.types.MathCaller) error{FunctionNotFound}!ext.KernelBundle {
    const u = root.metal_units.elemUnitFor(fn_name_z) orelse return error.FunctionNotFound;
    return .{
        .fn_name_z = fn_name_z,
        .msl_source = u.source,
        .math_mode = root.types.resolveMode(caller, order, u.modes[0], u.modes[0]),
    };
}

pub fn elemBundleForTest(fn_name_z: [:0]const u8) ext.Error!ext.KernelBundle {
    if (comptime !@import("builtin").is_test) @compileError("elemBundleForTest is test-only");
    return elemBundle(fn_name_z, abi_order, abi_caller);
}

fn getElemPso(dev: ext.Device, cache: *ext.PipelineCache, fn_name_z: [:0]const u8) ext.Error!ext.Pipeline {
    return cache.getOrCompileBundle(dev, try elemBundle(fn_name_z, abi_order, abi_caller));
}

pub fn getElemPsoForTest(dev: ext.Device, cache: *ext.PipelineCache, fn_name_z: [:0]const u8) ext.Error!ext.Pipeline {
    if (comptime !@import("builtin").is_test) @compileError("getElemPsoForTest is test-only");
    return getElemPso(dev, cache, fn_name_z);
}

// ── Device, DeviceInfo, Stream, Memory & Cache API ───────────────────────────

pub fn mlx_metal_is_available(res: *bool) callconv(.c) c_int {
    if (comptime !builtin.os.tag.isDarwin()) {
        res.* = false;
        return 0;
    }
    const ac = activeContext() catch |err| {
        res.* = false;
        if (err == root.Error.InvalidEnvValue) return -1;
        return 0;
    };
    defer ac.release();
    res.* = (ac.ctx.dev.info.backend == .metal);
    return 0;
}

pub fn mlx_device_new() callconv(.c) mlx_device {
    return mlx_device_new_type(g_default_dev_type, 0);
}

pub fn mlx_device_new_type(dtype: mlx_device_type, index: c_int) callconv(.c) mlx_device {
    _ = index;
    return .{ .ctx = if (dtype == .gpu) @ptrCast(&g_gpu_device_token) else @ptrCast(&g_cpu_device_token) };
}

pub fn mlx_device_free(_: mlx_device) callconv(.c) c_int {
    return 0;
}

pub fn mlx_device_is_available(avail: *bool, dev: mlx_device) callconv(.c) c_int {
    if (dev.ctx == @as(?*anyopaque, @ptrCast(&g_cpu_device_token))) {
        avail.* = true;
        return 0;
    }
    return mlx_metal_is_available(avail);
}

pub fn mlx_device_get_type(dtype: *mlx_device_type, dev: mlx_device) callconv(.c) c_int {
    if (dev.ctx == @as(?*anyopaque, @ptrCast(&g_cpu_device_token))) {
        dtype.* = .cpu;
    } else {
        dtype.* = .gpu;
    }
    return 0;
}

pub fn mlx_get_default_device(dev: *mlx_device) callconv(.c) c_int {
    dev.* = mlx_device_new_type(g_default_dev_type, 0);
    return 0;
}

pub fn mlx_set_default_device(dev: mlx_device) callconv(.c) c_int {
    var dt: mlx_device_type = .gpu;
    _ = mlx_device_get_type(&dt, dev);
    g_default_dev_type = dt;
    return 0;
}

const DeviceInfoBox = struct {
    arch_buf: [128]u8 = @splat(0),
    name_buf: [128]u8 = @splat(0),
    max_buffer_length: usize = 0,
    max_recommended_working_set_size: usize = 0,
    max_threadgroup_memory_length: usize = 0,
};

pub fn mlx_device_info_new() callconv(.c) mlx_device_info {
    const info = std.heap.c_allocator.create(DeviceInfoBox) catch return .{ .ctx = null };
    info.* = .{};
    return .{ .ctx = @ptrCast(info) };
}

pub fn mlx_device_info_free(info: mlx_device_info) callconv(.c) c_int {
    const b: *DeviceInfoBox = @ptrCast(@alignCast(info.ctx orelse return 0));
    std.heap.c_allocator.destroy(b);
    return 0;
}

pub fn mlx_device_info_get(info: *mlx_device_info, dev: mlx_device) callconv(.c) c_int {
    _ = dev;
    if (info.ctx == null) info.* = mlx_device_info_new();
    const b: *DeviceInfoBox = @ptrCast(@alignCast(info.ctx orelse return -1));
    const ac = activeContext() catch return -1;
    defer ac.release();
    const ctx = ac.ctx;
    var tmp_arch: [128]u8 = @splat(0);
    const arch = ctx.deviceArchName(&tmp_arch);
    const alen = @min(arch.len, b.arch_buf.len - 1);
    @memcpy(b.arch_buf[0..alen], arch[0..alen]);
    b.arch_buf[alen] = 0;

    const nm = ctx.dev.info.name();
    const nlen = @min(nm.len, b.name_buf.len - 1);
    @memcpy(b.name_buf[0..nlen], nm[0..nlen]);
    b.name_buf[nlen] = 0;

    b.max_buffer_length = std.math.cast(usize, ctx.dev.info.max_buffer_bytes) orelse std.math.maxInt(usize);
    b.max_recommended_working_set_size = std.math.cast(usize, ctx.holdContext().budgetBytes()) orelse std.math.maxInt(usize);
    b.max_threadgroup_memory_length = ctx.dev.info.shared_mem_per_block_bytes;
    return 0;
}

pub fn mlx_device_info_get_string(res: *[*:0]const u8, info: mlx_device_info, key: [*:0]const u8) callconv(.c) c_int {
    const b: *DeviceInfoBox = @ptrCast(@alignCast(info.ctx orelse return -1));
    const k = std.mem.span(key);
    if (std.mem.eql(u8, k, "architecture")) {
        res.* = @ptrCast(&b.arch_buf);
        return 0;
    }
    if (std.mem.eql(u8, k, "device_name")) {
        res.* = @ptrCast(&b.name_buf);
        return 0;
    }
    return -1;
}

pub fn mlx_device_info_get_size(res: *usize, info: mlx_device_info, key: [*:0]const u8) callconv(.c) c_int {
    const b: *DeviceInfoBox = @ptrCast(@alignCast(info.ctx orelse return -1));
    const k = std.mem.span(key);
    if (std.mem.eql(u8, k, "max_buffer_length")) {
        res.* = b.max_buffer_length;
        return 0;
    }
    if (std.mem.eql(u8, k, "max_recommended_working_set_size") or std.mem.eql(u8, k, "memory_size") or std.mem.eql(u8, k, "total_memory")) {
        res.* = b.max_recommended_working_set_size;
        return 0;
    }
    if (std.mem.eql(u8, k, "max_threadgroup_memory_length")) {
        res.* = b.max_threadgroup_memory_length;
        return 0;
    }
    return -1;
}

pub fn mlx_default_gpu_stream_new() callconv(.c) mlx_stream {
    return .{ .ctx = @ptrCast(&g_gpu_stream_token) };
}

pub fn mlx_default_cpu_stream_new() callconv(.c) mlx_stream {
    return .{ .ctx = @ptrCast(&g_cpu_stream_token) };
}

pub fn mlx_stream_new() callconv(.c) mlx_stream {
    return mlx_default_gpu_stream_new();
}

pub fn mlx_stream_new_device(dev: mlx_device) callconv(.c) mlx_stream {
    if (dev.ctx == @as(?*anyopaque, @ptrCast(&g_cpu_device_token))) {
        return mlx_default_cpu_stream_new();
    }
    return mlx_default_gpu_stream_new();
}

pub fn mlx_stream_set(dst: *mlx_stream, src: mlx_stream) callconv(.c) c_int {
    dst.* = src;
    return 0;
}

pub fn mlx_stream_equal(lhs: mlx_stream, rhs: mlx_stream) callconv(.c) bool {
    return lhs.ctx == rhs.ctx;
}

pub fn mlx_stream_get_device(dev: *mlx_device, stream: mlx_stream) callconv(.c) c_int {
    if (stream.ctx == @as(?*anyopaque, @ptrCast(&g_cpu_stream_token))) {
        dev.* = mlx_device_new_type(.cpu, 0);
    } else {
        dev.* = mlx_device_new_type(.gpu, 0);
    }
    return 0;
}

pub fn mlx_stream_free(_: mlx_stream) callconv(.c) c_int {
    return 0;
}

pub const mlx_stream_thread_local = extern struct { ctx: ?*anyopaque = null };

/// Stock makes a distinct stream per thread. Quicksilver has one stream per device, so a
/// thread-local stream is that device's stream on every thread, as mlx_stream_new_device returns.
pub fn mlx_stream_thread_local_new(dev: mlx_device) callconv(.c) mlx_stream_thread_local {
    return .{ .ctx = mlx_stream_new_device(dev).ctx };
}

pub fn mlx_stream_thread_local_set(tls: *mlx_stream_thread_local, src: mlx_stream_thread_local) callconv(.c) c_int {
    tls.* = src;
    return 0;
}

pub fn mlx_stream_thread_local_free(_: mlx_stream_thread_local) callconv(.c) c_int {
    return 0;
}

pub fn mlx_stream_from_thread_local(res: *mlx_stream, tls: mlx_stream_thread_local) callconv(.c) c_int {
    if (tls.ctx == null) return failErr("[stream_from_thread_local] the thread-local stream handle is empty");
    res.* = .{ .ctx = tls.ctx };
    return 0;
}

pub fn noGpuBackend() bool {
    var avail: bool = false;
    _ = mlx_metal_is_available(&avail);
    return !avail;
}

pub fn streamOnGpuDevice(s: mlx_stream) bool {
    return s.ctx != @as(?*anyopaque, @ptrCast(&g_cpu_stream_token));
}

pub fn streamIsGpu(s: mlx_stream) bool {
    return streamOnGpuDevice(s) and !noGpuBackend();
}

pub fn gpuStream() mlx_stream {
    return if (noGpuBackend()) mlx_default_cpu_stream_new() else mlx_default_gpu_stream_new();
}

pub fn virtualGpu() bool {
    if (noGpuBackend()) return false;
    const ac = activeContext() catch return false;
    defer ac.release();
    var buf: [128]u8 = @splat(0);
    const arch = ac.ctx.deviceArchName(&buf);
    if (arch.len == 0) return false;
    return !std.mem.startsWith(u8, arch, "applegpu");
}

pub fn maxBufferLength() usize {
    const ac = activeContext() catch return 0;
    defer ac.release();
    return std.math.cast(usize, ac.ctx.dev.info.max_buffer_bytes) orelse std.math.maxInt(usize);
}

pub fn maxRecommendedWorkingSet() usize {
    const ac = activeContext() catch return 0;
    defer ac.release();
    return std.math.cast(usize, ac.ctx.holdContext().budgetBytes()) orelse std.math.maxInt(usize);
}

/// The highest pending write epoch per stream over the arrays in `vec`, or null when no array in
/// `vec` has a GPU write (empty arrays and host-only arrays have none). One owner for `mlx_eval` and
/// `mlx_async_eval`, which differ only in whether the host waits.
fn vecWriteEpochs(vec: mlx_vector_array) ?RuntimeEpochVec {
    const vb: *VecArrayBox = @ptrCast(@alignCast(vec.ctx orelse return null));
    var max_we: RuntimeEpochVec = ZERO_RT_EPOCHS;
    var any: bool = false;
    for (vb.items.items) |a| {
        const box = rawBoxFromArr(a) orelse continue;
        if (box.storage == .empty) continue;
        const rb = box.rootBox();
        inline for (0..MAX_GPU_STREAMS) |k| {
            const we = rb.write_epochs[k].load(.acquire);
            if (!we.isNone()) {
                max_we[k] = RuntimeEpoch.latest(max_we[k], we);
                any = true;
            }
        }
    }
    return if (any) max_we else null;
}

/// Stock MLX `eval`: returns only after every array in `vec` is computed. It commits the command
/// buffers that write those arrays, then blocks until their epochs succeeded, and returns -1 if one
/// failed or was aborted. `mlx_async_eval` is the non-blocking form.
pub fn mlx_eval(vec: mlx_vector_array) callconv(.c) c_int {
    if (tls_session != null) return 0;
    if (vec.ctx) |ctx_ptr| {
        const vb: *VecArrayBox = @ptrCast(@alignCast(ctx_ptr));
        for (vb.items.items) |a| {
            if (logicalBoxFromArr("mlx_eval", a)) |box| {
                box.raw().materializeIfLazy() catch |e| {
                    recordZigError(e);
                    return -1;
                };
            }
        }
    }
    const lease = RuntimeOwner.tryAcquireExisting() orelse return 0;
    defer lease.release();
    const eps = vecWriteEpochs(vec) orelse return 0;
    lease.rt.waitForEpochs(eps) catch |e| {
        if (e != error.CommandBufferExecutionFailed) recordZigError(e);
        return -1;
    };
    return 0;
}

/// Stock MLX `async_eval`: commits ONLY the stream(s) whose open command buffer wrote an array in
/// `vec`, with no host wait (e.g. flushing Stream 1 after `kickAttentionSplit2` without disturbing
/// Stream 0's concurrent `attn`/`gdn` encoding, and preserving `draft_overlap.dispatch` CB boundaries).
pub fn mlx_async_eval(vec: mlx_vector_array) callconv(.c) c_int {
    if (tls_session != null) return 0;
    if (vec.ctx) |ctx_ptr| {
        const vb: *VecArrayBox = @ptrCast(@alignCast(ctx_ptr));
        for (vb.items.items) |a| {
            if (logicalBoxFromArr("mlx_async_eval", a)) |box| {
                box.raw().materializeIfLazy() catch |e| {
                    recordZigError(e);
                    return -1;
                };
            }
        }
    }
    const lease = RuntimeOwner.tryAcquireExisting() orelse return 0;
    defer lease.release();
    const eps = vecWriteEpochs(vec) orelse return 0;
    lease.rt.flushEpochs(eps) catch |e| {
        recordZigError(e);
        return -1;
    };
    return 0;
}

pub fn mlx_array_eval(arr: mlx_array) callconv(.c) c_int {
    if (tls_session) |sess| {
        if (sess.record_only) return 0;
    }
    const box = logicalBoxFromArr("mlx_array_eval", arr) orelse return 0;
    if (box.isEmpty()) return 0;
    box.raw().materializeIfLazy() catch |e| {
        recordZigError(e);
        return -1;
    };
    if (tls_session) |sess| {
        if (sess.owner_rt_id == 0) {
            if (box.raw().rootBox().outputTensor().owner) |owner| {
                owner.waitForReuse() catch |e| {
                    recordZigError(e);
                    return -1;
                };
            }
            return 0;
        }
        const lease = RuntimeOwner.tryAcquireExisting() orelse return -1;
        defer lease.release();
        if (lease.rt.ctx.id != sess.owner_rt_id) return -1;
        const wes = box.raw().rootBox().snapshotWriteEpochs();
        var any = false;
        inline for (0..MAX_GPU_STREAMS) |k| {
            if (!wes[k].isNone()) any = true;
        }
        if (!any) return 0;
        lease.rt.waitForEpochs(wes) catch |e| {
            if (e != error.CommandBufferExecutionFailed) recordZigError(e);
            return -1;
        };
        return 0;
    }
    const lease = RuntimeOwner.tryAcquireExisting() orelse return 0;
    defer lease.release();
    const wes = box.raw().rootBox().snapshotWriteEpochs();
    var any = false;
    inline for (0..MAX_GPU_STREAMS) |k| {
        if (!wes[k].isNone()) any = true;
    }
    if (!any) return 0;
    // Fact 2 ("E succeeded"): flush if needed, wait until handled, and refuse failed/aborted epochs (S07, D2).
    lease.rt.waitForEpochs(wes) catch |e| {
        if (e != error.CommandBufferExecutionFailed) recordZigError(e);
        return -1;
    };
    return 0;
}

/// GPU synchronization: flushes open CB and waits for committed CBs on the GPU stream.
pub fn mlx_synchronize(s: mlx_stream) callconv(.c) c_int {
    _ = s;
    if (tls_session != null) return 0;
    if (RuntimeOwner.tryAcquireExisting()) |lease| {
        defer lease.release();
        lease.rt.syncAllStreams() catch |e| {
            if (e != error.CommandBufferExecutionFailed) recordZigError(e);
            return -1;
        };
        lease.rt.streams[0].noteSynchronized();
    }
    return 0;
}

/// What a clear in the middle of work leaves in the pool: at most 2 GiB, and 5% of the working set on small Macs.
pub fn clearCacheFloor(working_set: u64) usize {
    return std.math.lossyCast(usize, @min(2 << 30, working_set / 20));
}

/// After `mlx_synchronize`, frees every cached buffer. With work submitted since then, it only trims
/// the pool to `clearCacheFloor`: MLX is lazy, so its cache does not hold the buffers of layers it has not run yet,
/// but ours does, and the next layer needs them again.
pub fn mlx_clear_cache() callconv(.c) c_int {
    const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return 0;
    defer lease.release();
    const rt = lease.rt;
    if (rt.streams[0].idleSinceSynchronize()) {
        rt.pool.clearCache();
    } else {
        const hc = rt.ctx.holdContext();
        const in_use = g_active_bytes.load(.monotonic) +| hc.inflightDeadBytes();
        rt.pool.trimForMemoryLimit(in_use +| clearCacheFloor(hc.budgetBytes()));
    }
    return 0;
}

/// MLX's default memory limit: min(1.5 * recommended working set, 0.95 * physical memory).
fn defaultMemoryLimit(recommended: u64) usize {
    var limit = 1.5 * @as(f64, @floatFromInt(recommended));
    if (builtin.os.tag.isDarwin()) {
        var memsize: u64 = 0;
        var len: usize = @sizeOf(u64);
        if (std.c.sysctlbyname("hw.memsize", &memsize, &len, null, 0) == 0) {
            limit = @min(limit, 0.95 * @as(f64, @floatFromInt(memsize)));
        }
    }
    return std.math.lossyCast(usize, limit);
}

// The limit setters create the runtime, as MLX creates its allocator, so a limit set before the
// first array is kept and the previous value is always the one returned.
pub fn mlx_set_cache_limit(res: *usize, limit: usize) callconv(.c) c_int {
    const lease = RuntimeOwner.acquireOrInit() catch return failErr("mlx_set_cache_limit: no GPU runtime");
    defer lease.release();
    res.* = lease.rt.pool.setCacheLimit(limit);
    return 0;
}

pub fn mlx_set_memory_limit(res: *usize, limit: usize) callconv(.c) c_int {
    const lease = RuntimeOwner.acquireOrInit() catch return failErr("mlx_set_memory_limit: no GPU runtime");
    defer lease.release();
    res.* = lease.rt.memory_limit.swap(limit, .acq_rel);
    lease.rt.pool.trimForMemoryLimit(limit);
    return 0;
}

pub fn mlx_set_wired_limit(res: *usize, limit: usize) callconv(.c) c_int {
    const lease = RuntimeOwner.acquireOrInit() catch return failErr("mlx_set_wired_limit: no GPU runtime");
    defer lease.release();
    const rt = lease.rt;
    const hc = rt.ctx.holdContext();
    const led = hc.ledger orelse return failErr("[metal::set_wired_limit] No device memory ledger.");
    const limit_u64: u64 = @intCast(limit);
    // Update the single device ledger limit first so concurrent admissions cannot exceed `limit`
    // (returning the previous explicit limit, or `0` on first call, with zero shadow atomic on
    // `Runtime`), then unwire idle pooled slabs FIRST down to `limit` so live weights and arenas
    // are only unwired if idle pool residency eviction alone cannot reach the new ceiling;
    // finally sync HoldContext's tracked live allocations to the ledger limit (`#554`, `#1056`, `#1121`).
    const prev_u64 = led.setWiredLimitReturningExplicit(limit_u64) catch {
        return failErr("[metal::set_wired_limit] Setting a wired limit larger than the maximum working set size is not allowed.");
    };
    res.* = std.math.lossyCast(usize, prev_u64);
    rt.pool.trimResidencyToLimit(limit);
    hc.syncWiredToLedger();
    return 0;
}

pub fn mlx_get_active_memory(res: *usize) callconv(.c) c_int {
    res.* = g_active_bytes.load(.monotonic);
    return 0;
}

pub fn mlx_get_cache_memory(res: *usize) callconv(.c) c_int {
    if (RuntimeOwner.tryAcquireExistingNoWait()) |lease| {
        defer lease.release();
        res.* = lease.rt.pool.pooledBytes();
    } else {
        res.* = 0;
    }
    return 0;
}

pub fn mlx_get_peak_memory(res: *usize) callconv(.c) c_int {
    res.* = g_peak_bytes.load(.monotonic);
    return 0;
}

pub fn mlx_reset_peak_memory() callconv(.c) c_int {
    // Like MLX, start a new high-water interval at zero even with live arrays.
    g_peak_bytes.store(0, .monotonic);
    return 0;
}

/// Pre-allocate, page-fault, and register residency for the default balanced slab ladder
/// (`64 KiB .. 64 MiB`) in the active `quicksilver.mlx` runtime's `SlabPool`.
/// Initializes the runtime lazily if needed; returns total bytes warmed (or `0` on error).
pub fn prewarmPool(budget_bytes: usize) usize {
    if (budget_bytes == 0) return 0;
    const lease = RuntimeOwner.acquireOrInit() catch return 0;
    defer lease.release();
    return lease.rt.pool.warmBufferPool(budget_bytes);
}

/// Arm or disarm Quicksilver's dedicated wide-buffer reserve (`qsWideReserve`).
/// Reserve bytes count as active memory from arming until disarm, survive `mlx_clear_cache`
/// and `mlx_set_cache_limit(0)`, and serve `>= min_bytes` allocations from the smallest idle
/// resident buffer.
pub fn qsWideReserve(min_bytes: usize, sizes: ?[*]const usize, n: usize) callconv(.c) c_int {
    if (min_bytes == 0 or sizes == null or n == 0) {
        if (RuntimeOwner.tryAcquireExistingNoWait()) |lease| {
            defer lease.release();
            const res = lease.rt.pool.wideReserveSet(0, &.{});
            if (res.freed_bytes > 0) noteFreeBytes(res.freed_bytes);
        }
        return 0;
    }
    const lease = RuntimeOwner.acquireOrInit() catch |e| {
        recordZigError(e);
        return -1;
    };
    defer lease.release();
    const res = lease.rt.pool.wideReserveSet(min_bytes, sizes.?[0..n]);
    if (res.freed_bytes > 0) noteFreeBytes(res.freed_bytes);
    if (res.armed_bytes > 0) noteAllocBytes(res.armed_bytes);
    return res.rc;
}

/// Read Quicksilver's wide-buffer reserve counters:
/// `[floor, buffers, bytes, idle, hits, misses, missed_bytes]`.
pub fn qsWideReserveStats(out: ?[*]usize, n: usize) callconv(.c) void {
    if (n == 0) return;
    const dst = out orelse return;
    const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse {
        for (0..n) |i| dst[i] = 0;
        return;
    };
    defer lease.release();
    const st = lease.rt.pool.wideReserveStats();
    const vals = [_]usize{ st.floor, st.buffers, st.bytes, st.idle, st.hits, st.misses, st.missed_bytes };
    for (0..n) |i| {
        dst[i] = if (i < vals.len) vals[i] else 0;
    }
}

/// Pre-allocate, page-fault, and register residency for custom `WarmSpec` slab classes in
/// the active `quicksilver.mlx` runtime's `SlabPool`.
/// Initializes the runtime lazily if needed; returns total bytes warmed (or `0` on error).
pub fn prewarmPoolSpecs(specs: []const root.pool.WarmSpec, budget_bytes: usize) usize {
    if (budget_bytes == 0 or specs.len == 0) return 0;
    const lease = RuntimeOwner.acquireOrInit() catch return 0;
    defer lease.release();
    return lease.rt.pool.warmSpecs(specs, budget_bytes);
}

/// Top up each custom `WarmSpec` class in the active runtime's `SlabPool` ONLY by the deficit
/// above already-pooled slabs in that class, returning `{ bytes, slabs }` actually added.
pub fn topUpPoolSpecs(specs: []const root.pool.WarmSpec, budget_bytes: usize) root.pool.SlabPool.WarmStats {
    if (budget_bytes == 0 or specs.len == 0) return .{};
    const lease = RuntimeOwner.acquireOrInit() catch return .{};
    defer lease.release();
    return lease.rt.pool.topUpSpecs(specs, budget_bytes);
}

/// Inner implementation for the `qs_mlx_prewarm_pool` C-ABI export in `src/mlx_compat/c_abi.zig`.
/// Initializes the runtime lazily if needed; returns total bytes warmed (`0` when
/// `budget_bytes == 0`), or an `ext.Error` with a specific `ext.Err` diagnostic explaining
/// why zero bytes were warmed.
pub fn qs_mlx_prewarm_pool(budget_bytes: usize) ext.Error!usize {
    if (budget_bytes == 0) return 0;
    const lease = RuntimeOwner.acquireOrInit() catch |err| {
        if (err == ext.Error.InvalidEnvValue) {
            const diag = root.lastEnvError();
            if (diag.len > 0) {
                ext.Err.setFmtIfEmpty("qs_mlx_prewarm_pool: {s}", .{diag});
                return err;
            }
        }
        ext.Err.setFmtIfEmpty("qs_mlx_prewarm_pool: runtime init failed ({s})", .{@errorName(err)});
        return err;
    };
    defer lease.release();
    const rt = lease.rt;
    const warmed = rt.pool.warmBufferPool(budget_bytes);
    if (warmed > 0) return warmed;
    const cache_limit = rt.pool.cacheLimit();
    const pooled = rt.pool.pooledBytes();
    const min_slab_bytes = root.pool.MIN_DEFAULT_WARM_BYTES;
    if (cache_limit == 0) {
        ext.Err.set("qs_mlx_prewarm_pool: cache limit is 0 (pool warming disabled)");
        return ext.Error.MemoryBudgetExceeded;
    }
    if (pooled >= cache_limit) {
        ext.Err.setFmt(
            "qs_mlx_prewarm_pool: pool already at cache limit ({d}/{d} bytes)",
            .{ pooled, cache_limit },
        );
        return ext.Error.MemoryBudgetExceeded;
    }
    if (budget_bytes < min_slab_bytes) {
        ext.Err.setFmt(
            "qs_mlx_prewarm_pool: budget_bytes ({d}) is below minimum warm slab ({d} bytes)",
            .{ budget_bytes, min_slab_bytes },
        );
        return ext.Error.InvalidShape;
    }
    if (cache_limit - pooled < min_slab_bytes) {
        ext.Err.setFmt(
            "qs_mlx_prewarm_pool: remaining cache headroom ({d} bytes) is below minimum warm slab ({d} bytes)",
            .{ cache_limit - pooled, min_slab_bytes },
        );
        return ext.Error.MemoryBudgetExceeded;
    }
    ext.Err.setFmt(
        "qs_mlx_prewarm_pool: failed to allocate warm slabs for budget {d} bytes",
        .{budget_bytes},
    );
    return ext.Error.BufferAllocFailed;
}

/// Eagerly register an array's underlying `.managed_payload` GPU buffer into Metal's
/// `MTLResidencySet`, without waiting for first GPU dispatch. Follow with `commitResidency()`
/// once after registering model weights.
pub fn makeArrayResident(arr: mlx_array) void {
    const box = rawBoxFromArr(arr) orelse return;
    if (box.storage == .empty) return;
    box.rootBox().ensureGpuResident();
}

/// Commit any pending `MTLResidencySet` additions/evictions on the active primary GPU queue
/// and request residency immediately (2-ns no-op when clean). Calling this once at the end of
/// model load ensures the periodic residency refresh timer keeps all loaded weights, aligned
/// weight slabs, and prewarmed pool slabs wired across idle/cool gaps before Request #1.
pub fn commitResidency() void {
    if (RuntimeOwner.tryAcquireExistingNoWait()) |lease| {
        defer lease.release();
        lease.rt.ctx.holdContext().commitResident();
    }
}

/// Inner implementation for the `qs_mlx_commit_residency` C-ABI export in `src/mlx_compat/c_abi.zig`.
pub fn qs_mlx_commit_residency() void {
    commitResidency();
}

/// Adjust the primary GPU stream's eager CB dispatch threshold (`flush_policy.decode_dispatches`)
/// at runtime (e.g. lifting from `48` to `512` during `B >= 2` eager warmup/drain rounds so
/// 600-dispatch batched rounds are not fragmented into ~15 tiny command buffers).
/// Passing `0` or `48` restores the default: stock MLX's commit rule.
/// Returns the previous threshold (or `48` without persisting if called before runtime init).
pub fn setStreamCbDispatches(max_dispatches: u32) u32 {
    const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return root.FlushPolicy.defaults.decode_dispatches;
    defer lease.release();
    const st = &lease.rt.streams[0];
    _ = std.c.pthread_mutex_lock(&st.mu);
    defer _ = std.c.pthread_mutex_unlock(&st.mu);
    const prev = st.flush_policy.decode_dispatches;
    st.flush_policy = st.flush_policy.withDecodeOverride(max_dispatches) catch unreachable;
    return prev;
}

/// Inner implementation for the `qs_mlx_set_stream_cb_dispatches` C-ABI export in
/// `src/mlx_compat/c_abi.zig`. Returns `ext.Error.BackendUnavailable` when called before
/// runtime init so the C-ABI wrapper returns default `48` with a diagnostic.
pub fn qs_mlx_set_stream_cb_dispatches(max_dispatches: u32) ext.Error!u32 {
    const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return ext.Error.BackendUnavailable;
    defer lease.release();
    return setStreamCbDispatches(max_dispatches);
}

// ── String & Version API ─────────────────────────────────────────────────────

const StringBox = struct {
    data: [:0]u8,
};

pub fn mlx_string_new() callconv(.c) mlx_string {
    return mlx_string_new_data("");
}

pub fn mlx_string_new_data(data: [*:0]const u8) callconv(.c) mlx_string {
    const sb = std.heap.c_allocator.create(StringBox) catch return .{ .ctx = null };
    const dup = std.heap.c_allocator.dupeSentinel(u8, std.mem.span(data), 0) catch {
        std.heap.c_allocator.destroy(sb);
        return .{ .ctx = null };
    };
    sb.* = .{ .data = dup };
    return .{ .ctx = @ptrCast(sb) };
}

pub fn mlx_string_data(str: mlx_string) callconv(.c) [*:0]const u8 {
    const sb: *StringBox = @ptrCast(@alignCast(str.ctx orelse return ""));
    return sb.data.ptr;
}

pub fn mlx_string_free(str: mlx_string) callconv(.c) c_int {
    const sb: *StringBox = @ptrCast(@alignCast(str.ctx orelse return 0));
    std.heap.c_allocator.free(sb.data);
    std.heap.c_allocator.destroy(sb);
    return 0;
}

fn setString(dst: *mlx_string, value: [*:0]const u8) c_int {
    const copy = mlx_string_new_data(value);
    if (copy.ctx == null) return -1;
    _ = mlx_string_free(dst.*);
    dst.* = copy;
    return 0;
}

pub fn mlx_string_set(dst: *mlx_string, src: mlx_string) callconv(.c) c_int {
    return setString(dst, mlx_string_data(src));
}

pub fn mlx_version(str: *mlx_string) callconv(.c) c_int {
    return setString(str, "quicksilver-0.1.0");
}

/// Stock's array text (array_format.zig), read on the host through the view's strides once the
/// array's pending writes are done.
pub fn mlx_array_tostring(str: *mlx_string, arr: mlx_array) callconv(.c) c_int {
    const box = logicalBoxFromArr("mlx_array_tostring", arr) orelse return -1;
    if (box.isEmpty()) return failErr("[tostring] the array handle is empty");
    box.ensureHostReadable() catch return -1;
    const nothing = [_]u8{0};
    const base: [*]const u8 = box.hostPtrAfterEnsure() orelse if (box.meta().elemCount() == 0) &nothing else
        return failErr("[tostring] the array has no host-readable storage");
    const gpa = std.heap.c_allocator;
    var text: std.ArrayListUnmanaged(u8) = .empty;
    defer text.deinit(gpa);
    array_format.write(&text, gpa, .{
        .dtype = box.meta().dtype,
        .shape = box.meta().shapeSlice(),
        .strides = box.meta().stridesSlice(),
        .base = base,
    }) catch return -1;
    text.append(gpa, 0) catch return -1;
    return setString(str, text.items[0 .. text.items.len - 1 :0].ptr);
}

// ── Array Lifecycle & Inspection API ─────────────────────────────────────────

pub fn mlx_array_new() callconv(.c) mlx_array {
    const box = std.heap.c_allocator.create(ArrayBox) catch return .{ .ctx = null };
    box.* = .{ .logical_dtype = .float32 };
    box.assertDTypeInvariant();
    return arrFromBox(box);
}

pub fn mlx_array_free(arr: mlx_array) callconv(.c) c_int {
    if (rawBoxFromArr(arr)) |box| box.release();
    return 0;
}

pub fn mlx_array_set(dst: *mlx_array, src: mlx_array) callconv(.c) c_int {
    if (rawBoxFromArr(src)) |sb| sb.retain();
    if (rawBoxFromArr(dst.*)) |db| db.release();
    dst.* = src;
    return 0;
}

pub fn mlx_array_new_data(
    data: ?*const anyopaque,
    shape: ?[*]const c_int,
    dim: c_int,
    dtype: mlx_dtype,
) callconv(.c) mlx_array {
    if (dim < 0 or dim > ext.types.MAX_DIMS) return .{ .ctx = null };
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    const nd: usize = @intCast(dim);
    if (nd > 0) {
        const sp = shape orelse return .{ .ctx = null };
        for (0..nd) |i| {
            if (sp[i] < 0) return .{ .ctx = null };
            dims[i] = @intCast(sp[i]);
        }
    }
    const dt = toQsDType(dtype) catch {
        // Host-only IEEE double storage (`float64`); other unsupported dtypes (e.g. `complex64`)
        // preserve a non-NULL handle so downstream ops report InvalidDType rather than NULL.
        var elems: usize = 1;
        for (0..nd) |i| {
            elems = std.math.mul(usize, elems, @intCast(dims[i])) catch return .{ .ctx = null };
        }
        if (elems > 0 and data == null) return .{ .ctx = null };
        if (dtype == .float64) {
            const box = allocHostF64Box(dims[0..nd]) catch return .{ .ctx = null };
            const nb = box.meta().nbytes();
            if (nb > 0) {
                const src_p: [*]const u8 = @ptrCast(data.?);
                @memcpy(box.hostPtrAfterEnsure().?[0..nb], src_p[0..nb]);
            }
            return arrFromLogical(box);
        }
        const box = std.heap.c_allocator.create(ArrayBox) catch return .{ .ctx = null };
        box.* = .{
            ._tensor_raw = .{
                .ndim = @intCast(nd),
                .shape = dims,
            },
            .storage = .empty,
            .logical_dtype = dtype,
        };
        box.assertDTypeInvariant();
        return arrFromBox(box);
    };

    const tmp_t = ext.Tensor.initContiguous(null, 0, null, dims[0..nd], dt) catch return .{ .ctx = null };
    const nb = tmp_t.nbytes();
    const src_ptr: ?[*]const u8 = if (nb > 0) blk: {
        const dp = data orelse return .{ .ctx = null };
        break :blk @ptrCast(dp);
    } else null;

    // During record-only NativeGraph capture, store host constants in the graph's persistent `const_arena`
    // so freeing a temporary array during capture never recycles memory referenced by the replay graph.
    if (tls_session) |sess| {
        const rs = resolveSessionRuntime(sess) catch return .{ .ctx = null };
        defer rs.release();
        if (sess.record_only) {
            if (sess.const_arena) |ca| {
                if (ca.allocTensor(dims[0..nd], dt)) |ct| {
                    if (nb > 0) {
                        if (ct.hostPtr()) |hp| {
                            @memcpy(hp[0..nb], src_ptr.?[0..nb]);
                        }
                    }
                    const owner = ct.owner;
                    if (owner) |o| o.retain();
                    const box = std.heap.c_allocator.create(ArrayBox) catch {
                        if (owner) |o| o.release();
                        return .{ .ctx = null };
                    };
                    box.* = .{
                        .hold = ext.Hold.init(ArrayBox.dropHold, if (owner) |o| o.ctx else rs.ctx.holdContext()),
                        .has_hold = true,
                        ._tensor_raw = ct,
                        .storage = .{ .borrowed = .{ .owner = owner, .read_only = true } },
                        .logical_dtype = fromQsDType(dt),
                    };
                    box.initContiguousLayout();
                    box.assertDTypeInvariant();
                    box.syncStridesU();
                    return arrFromBox(box);
                } else |_| {
                    sess.non_recordable = true;
                }
            } else {
                sess.non_recordable = true;
            }
        }
    }

    // Fast path for host-created metadata arrays (tier 0 <= 256 B, tier 1 <= 4 KiB for B=64/128 QSA/DFlash2):
    // sub-allocate from pre-registered shared Metal `ConstRing`s (ZERO newBuffer/residency ioctls!).
    // Custom caller-owned `ActiveSession` (`owner_rt_id == 0`) skips `ConstRing` so it never
    // initializes or mixes buffers with `RuntimeOwner` (`#777` D4).
    const allow_tiny_ring = if (tls_session) |sess| (!sess.record_only and sess.owner_rt_id != 0 and sess.arena == null and !sess.currentEpoch().isNone()) else true;
    if (allow_tiny_ring and nb <= MED_CONST_MAX_BYTES) {
        if (RuntimeOwner.acquireOrInit()) |lease| {
            defer lease.release();
            const rt = lease.rt;
            const use_med = (nb > TINY_CONST_MAX_BYTES);
            const tier: u8 = if (use_med) 1 else 0;
            if (if (use_med) rt.med_ring else rt.tiny_ring) |ring| {
                if (ring.allocSlot()) |slot| {
                    if (ext.Tensor.initContiguous(slot.mtl_buf, slot.byte_offset, slot.host_ptr, dims[0..nd], dt)) |tt| {
                        if (nb > 0) {
                            @memcpy(slot.host_ptr[0..nb], src_ptr.?[0..nb]);
                        }
                        const box = std.heap.c_allocator.create(ArrayBox) catch {
                            ring.releaseSlot(slot.slot_idx);
                            return .{ .ctx = null };
                        };
                        box.* = .{
                            .hold = ext.Hold.init(ArrayBox.dropHold, rt.ctx.holdContext()),
                            .has_hold = true,
                            ._tensor_raw = tt,
                            .storage = .{ .tiny_const = .{ .slot_idx = slot.slot_idx, .tier = tier, .ring = ring } },
                            .logical_dtype = fromQsDType(dt),
                        };
                        box._tensor_raw.owner = &box.hold;
                        box.initContiguousLayout();
                        box.assertDTypeInvariant();
                        box.syncStridesU();
                        return arrFromBox(box);
                    } else |_| {
                        ring.releaseSlot(slot.slot_idx);
                    }
                }
            }
        } else |_| {}
    }

    // Route medium/large host-data copies (>= 64 KiB, e.g. dense model weights, scales, tables)
    // outside active capture/arena sessions to exact-sized unpooled buffers instead of `SlabPool`
    // size classes to avoid 1.0x/1.5x slab rounding bloat and avoid polluting the inference slab
    // cache. Inside an active session (`tls_session != null`), stay on `allocHostBox` so arena
    // tensors and `capture_allocs` tracking remain intact.
    const box = (if (tls_session == null and nb >= 64 * 1024)
        allocExactHostBox(dims[0..nd], dt)
    else
        allocHostBox(dims[0..nd], dt)) catch return .{ .ctx = null };
    if (nb > 0) {
        const src_bytes = src_ptr.?;
        if (box._tensor_raw.hostPtr()) |hp| {
            @memcpy(hp[0..nb], src_bytes[0..nb]);
        } else {
            const ac = activeContext() catch {
                box.release();
                return .{ .ctx = null };
            };
            defer ac.release();
            const ctx = ac.ctx;
            const dst_len: usize = switch (box.storage) {
                .pooled_buf => |entry| entry.pb.buf.len,
                .standalone_buf => |entry| entry.len,
                .arena_ref, .borrowed => if (tls_session) |sess| if (sess.arena) |ar| ar.buf.len else 0 else 0,
                else => 0,
            };
            ctx.dev.vt.copyH2D(ctx.queue.raw, box._tensor_raw.mtlBuf().?, null, dst_len, box._tensor_raw.byteOffset(), src_bytes[0..nb]) catch {
                box.release();
                return .{ .ctx = null };
            };
        }
    }
    return arrFromBox(box);
}

pub fn mlx_array_new_float(val: f32) callconv(.c) mlx_array {
    const v = val;
    const shape = [_]c_int{};
    return mlx_array_new_data(@ptrCast(&v), &shape, 0, .float32);
}

pub fn mlx_array_new_double(val: f64) callconv(.c) mlx_array {
    const v = val;
    const shape = [_]c_int{};
    return mlx_array_new_data(@ptrCast(&v), &shape, 0, .float64);
}

pub fn mlx_array_new_float64(val: f64) callconv(.c) mlx_array {
    return mlx_array_new_double(val);
}

pub fn mlx_array_new_int(val: c_int) callconv(.c) mlx_array {
    const v: i32 = @intCast(val);
    const shape = [_]c_int{};
    return mlx_array_new_data(@ptrCast(&v), &shape, 0, .int32);
}

pub fn mlx_array_new_bool(val: bool) callconv(.c) mlx_array {
    const v: u8 = if (val) 1 else 0;
    const shape = [_]c_int{};
    return mlx_array_new_data(@ptrCast(&v), &shape, 0, .bool_);
}

pub fn mlx_array_new_data_managed_payload(
    data: ?*anyopaque,
    shape: ?[*]const c_int,
    dim: c_int,
    dtype: mlx_dtype,
    payload: ?*anyopaque,
    dtor: ?*const fn (?*anyopaque) callconv(.c) void,
) callconv(.c) mlx_array {
    if (dim < 0 or dim > ext.types.MAX_DIMS) return .{ .ctx = null };
    const dt = toQsDType(dtype) catch return .{ .ctx = null };
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    const nd: usize = @intCast(dim);
    if (nd > 0) {
        const sp = shape orelse return .{ .ctx = null };
        for (0..nd) |i| {
            if (sp[i] < 0) return .{ .ctx = null };
            dims[i] = @intCast(sp[i]);
        }
    }

    var t = ext.Tensor.initContiguous(null, 0, if (data) |p| @ptrCast(p) else null, dims[0..nd], dt) catch return .{ .ctx = null };
    const tracked_bytes = t.nbytes();
    const ac = activeContext() catch return .{ .ctx = null };
    defer ac.release();
    const ctx = ac.ctx;

    var raw: ?*anyopaque = null;
    var wired_len: usize = 0;
    if (tracked_bytes > 0) {
        const dp = data orelse return .{ .ctx = null };
        const view = root.buffer.wrapHostRange(ctx.dev, dp, tracked_bytes, .round_out) catch return .{ .ctx = null };
        raw = view.mtl_buf;
        wired_len = view.wrapped_len;
        const page_base: [*]u8 = @ptrFromInt(@intFromPtr(dp) - view.byte_offset);
        t = t.rebindBuffer(view.mtl_buf, page_base, view.byte_offset, null) catch {
            ctx.dev.vt.bufferRelease(view.mtl_buf);
            return .{ .ctx = null };
        };
    }

    const box = std.heap.c_allocator.create(ArrayBox) catch {
        if (raw) |r| ctx.dev.vt.bufferRelease(r);
        return .{ .ctx = null };
    };
    const policy: root.lifecycle.hold.ResidencyPolicy = if (tracked_bytes == 0) .never else .allow;
    box.* = .{
        .has_hold = false,
        ._tensor_raw = t,
        .storage = .{ .managed_payload = .{
            .gpu_hold = root.buffer.GpuHold.initExternalInline(
                ctx.dev.vt,
                raw,
                wired_len,
                ctx.holdContext(),
                policy,
                @ptrCast(box),
                ArrayBox.invokeManagedDtor,
                ArrayBox.dropManagedContainer,
                @ptrCast(box),
            ),
            .tracked_bytes = tracked_bytes,
            .user_payload = payload,
            .user_dtor = dtor,
        } },
        .logical_dtype = fromQsDType(dt),
    };
    box._tensor_raw.owner = &box.storage.managed_payload.gpu_hold.hold;
    box.initContiguousLayout();
    box.assertDTypeInvariant();
    box.syncStridesU();
    if (tracked_bytes > 0) noteAllocBytes(tracked_bytes);
    return arrFromBox(box);
}

fn adviseDontNeedInteriorPages(ptr: [*]const u8, len: usize) void {
    // Only advise `MADV_DONTNEED` on macOS: on Linux `MADV_DONTNEED` on private/anonymous
    // mappings zero-fills caller-owned pages rather than merely hinting page-cache eviction.
    if (comptime builtin.os.tag != .macos) return;
    fsopen.adviseDontNeed(ptr, 0, len) catch {};
}

/// Creates a zero-MTLBuffer host-only `mmap` view backed by `dtor(payload)`.
/// Valid ONLY as an axis-0 `mlx_stack_axis` input (its `mtl_buf` is `null`, so passing it to
/// GPU ops returns an error). Intended for temporary weight shards stacked via
/// `mlx_stack_axis(axis=0)`: avoids creating persistent `newBufferWithBytesNoCopy` Metal buffers
/// and lets `mlx_stack_axis` copy directly from `mmap` into a single GPU bank.
pub fn qsArrayFromHostMmap(
    data: ?*anyopaque,
    shape: ?[*]const c_int,
    dim: c_int,
    dtype: mlx_dtype,
    payload: ?*anyopaque,
    dtor: ?*const fn (?*anyopaque) callconv(.c) void,
) mlx_array {
    if (dim < 0 or dim > ext.types.MAX_DIMS) return .{ .ctx = null };
    const dt = toQsDType(dtype) catch return .{ .ctx = null };
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    const nd: usize = @intCast(dim);
    if (nd > 0) {
        const sp = shape orelse return .{ .ctx = null };
        for (0..nd) |i| {
            if (sp[i] < 0) return .{ .ctx = null };
            dims[i] = @intCast(sp[i]);
        }
    }
    const t = ext.Tensor.initContiguous(null, 0, if (data) |p| @ptrCast(p) else null, dims[0..nd], dt) catch return .{ .ctx = null };
    if (t.nbytes() > 0 and data == null) return .{ .ctx = null };
    const ac = activeContext() catch return .{ .ctx = null };
    defer ac.release();
    const ctx = ac.ctx;

    const box = std.heap.c_allocator.create(ArrayBox) catch return .{ .ctx = null };
    box.* = .{
        .has_hold = false,
        ._tensor_raw = t,
        .storage = .{ .managed_payload = .{
            .gpu_hold = root.buffer.GpuHold.initExternalInline(
                ctx.dev.vt,
                null,
                0,
                ctx.holdContext(),
                .never,
                @ptrCast(box),
                ArrayBox.invokeManagedDtor,
                ArrayBox.dropManagedContainer,
                @ptrCast(box),
            ),
            .tracked_bytes = 0,
            .user_payload = payload,
            .user_dtor = dtor,
        } },
        .logical_dtype = fromQsDType(dt),
    };
    box._tensor_raw.owner = &box.storage.managed_payload.gpu_hold.hold;
    box.initContiguousLayout();
    box.assertDTypeInvariant();
    box.syncStridesU();
    return arrFromBox(box);
}

/// Allocates an uninitialized host-writable `mlx_array` backed by a pooled Metal `MTLBuffer`
/// (already GPU-idle), allowing CPU decoders to write directly into the destination buffer
/// without an intermediate `mmap` allocation + `@memcpy` + `munmap`.
pub fn qsArrayAllocUninitialized(
    shape: ?[*]const c_int,
    dim: c_int,
    dtype: mlx_dtype,
) mlx_array {
    if (dim < 0 or dim > ext.types.MAX_DIMS) return .{ .ctx = null };
    const dt = toQsDType(dtype) catch return .{ .ctx = null };
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    const nd: usize = @intCast(dim);
    if (nd > 0) {
        const sp = shape orelse return .{ .ctx = null };
        for (0..nd) |i| {
            if (sp[i] < 0) return .{ .ctx = null };
            dims[i] = @intCast(sp[i]);
        }
    }
    const box = allocHostBox(dims[0..nd], dt) catch return .{ .ctx = null };
    if (box.meta().nbytes() > 0 and box._tensor_raw.hostPtr() == null) {
        box.release();
        return .{ .ctx = null };
    }
    return arrFromBox(box);
}

pub fn mlx_array_dtype(arr: mlx_array) callconv(.c) mlx_dtype {
    const box = logicalBoxFromArr("mlx_array_dtype", arr) orelse return .float32;
    return box.meta().dtype;
}

pub fn mlx_array_ndim(arr: mlx_array) callconv(.c) usize {
    const box = logicalBoxFromArr("mlx_array_ndim", arr) orelse return 0;
    return box.meta().ndim;
}

pub fn mlx_array_size(arr: mlx_array) callconv(.c) usize {
    const box = logicalBoxFromArr("mlx_array_size", arr) orelse return 0;
    if (box.isEmpty()) return 0;
    return box.meta().elemCount();
}

pub fn mlx_array_itemsize(arr: mlx_array) callconv(.c) usize {
    const box = logicalBoxFromArr("mlx_array_itemsize", arr) orelse return 0;
    return box.meta().byteSize();
}

pub fn mlx_array_nbytes(arr: mlx_array) callconv(.c) usize {
    const box = logicalBoxFromArr("mlx_array_nbytes", arr) orelse return 0;
    if (box.isEmpty()) return 0;
    return box.meta().nbytes();
}

pub fn mlx_array_shape(arr: mlx_array) callconv(.c) [*]const c_int {
    const box = logicalBoxFromArr("mlx_array_shape", arr) orelse return @ptrCast(&[_]c_int{0});
    return box.shapePtr();
}

pub fn mlx_array_strides(arr: mlx_array) callconv(.c) [*]const usize {
    const box = logicalBoxFromArr("mlx_array_strides", arr) orelse return @ptrCast(&[_]usize{0});
    return box.stridesUPtr();
}

pub fn getShape(arr: mlx_array) []const c_int {
    const nd = mlx_array_ndim(arr);
    if (nd == 0) return &.{};
    return mlx_array_shape(arr)[0..nd];
}

pub fn _mlx_array_is_available(res: *bool, arr: mlx_array) callconv(.c) c_int {
    const box = logicalBoxFromArr("_mlx_array_is_available", arr) orelse {
        res.* = false;
        return 0;
    };
    if (box.isEmpty() or box.isLazy()) {
        res.* = false;
        return 0;
    }
    const wes = box.raw().rootBox().snapshotWriteEpochs();
    var any = false;
    inline for (0..MAX_GPU_STREAMS) |k| {
        if (!wes[k].isNone()) any = true;
    }
    if (!any) {
        res.* = true;
        return 0;
    }
    if (RuntimeOwner.tryAcquireExisting()) |lease| {
        defer lease.release();
        res.* = lease.rt.streams[0].isRuntimeEpochCompleted(wes[0]);
    } else {
        // No live runtime (after shutdown finished draining): any prior runtime's epoch is complete (#1317 D3).
        res.* = true;
    }
    return 0;
}

pub fn arrayIsAvailable(arr: mlx_array) bool {
    var avail = false;
    return _mlx_array_is_available(&avail, arr) == 0 and avail;
}

pub fn arrayStridesIfAvailable(arr: mlx_array) ?[*]const usize {
    if (!arrayIsAvailable(arr)) return null;
    return mlx_array_strides(arr);
}

/// Reads of an array's bytes go here; writes go through `mlx_array_data_raw`.
pub fn arrayDataReadOnly(arr: mlx_array) ?[*]const u8 {
    return arrayDataDeviceReadOnly("arrayDataReadOnly", arr);
}

fn arrayDataLogicalReadOnly(comptime op_name: []const u8, arr: mlx_array) ?[*]const u8 {
    const box = logicalBoxFromArr(op_name, arr) orelse return null;
    if (box.isEmpty()) return null;
    box.ensureHostReadable() catch return null;
    return box.hostPtrAfterEnsure();
}

fn arrayDataDeviceReadOnly(comptime op_name: []const u8, arr: mlx_array) ?[*]const u8 {
    const box = deviceBoxFromArr(op_name, arr) orelse return null;
    if (box.storage == .empty) return null;
    ensureHostReadable(box) catch return null;
    return box.hostPtrAfterEnsure();
}

pub fn mlx_array_data_raw(arr: mlx_array) callconv(.c) ?[*]u8 {
    const box = logicalBoxFromArr("mlx_array_data_raw", arr) orelse return null;
    if (box.isEmpty()) return null;
    if (!box.isWritable(.host)) {
        recordError("ImmutableBuffer: [data_raw] array storage is immutable (mapped weights)");
        return null;
    }
    box.ensureHostWritable() catch return null;
    return box.hostPtrAfterEnsure();
}

pub fn mlx_array_data_bool(arr: mlx_array) callconv(.c) ?[*]const bool {
    const p = arrayDataDeviceReadOnly("array_data_bool", arr) orelse return null;
    return @ptrCast(p);
}

pub fn mlx_array_data_float32(arr: mlx_array) callconv(.c) ?[*]const f32 {
    const p = arrayDataDeviceReadOnly("array_data_float32", arr) orelse return null;
    return @ptrCast(@alignCast(p));
}

pub fn mlx_array_data_float64(arr: mlx_array) callconv(.c) ?[*]const f64 {
    const p = arrayDataLogicalReadOnly("mlx_array_data_float64", arr) orelse return null;
    return @ptrCast(@alignCast(p));
}

pub fn mlx_array_data_float16(arr: mlx_array) callconv(.c) ?[*]const f16 {
    const p = arrayDataDeviceReadOnly("array_data_float16", arr) orelse return null;
    return @ptrCast(@alignCast(p));
}

pub fn mlx_array_data_int32(arr: mlx_array) callconv(.c) ?[*]const i32 {
    const p = arrayDataDeviceReadOnly("array_data_int32", arr) orelse return null;
    return @ptrCast(@alignCast(p));
}

pub fn mlx_array_data_int64(arr: mlx_array) callconv(.c) ?[*]const i64 {
    const p = arrayDataDeviceReadOnly("array_data_int64", arr) orelse return null;
    return @ptrCast(@alignCast(p));
}

pub fn _mlx_array_is_row_contiguous(res: *bool, arr: mlx_array) callconv(.c) c_int {
    const box = logicalBoxFromArr("_mlx_array_is_row_contiguous", arr) orelse {
        res.* = false;
        return 0;
    };
    res.* = box.meta().flags.row_contiguous;
    return 0;
}

pub fn mlx_array_data_uint16(arr: mlx_array) callconv(.c) ?[*]const u16 {
    const p = arrayDataDeviceReadOnly("array_data_uint16", arr) orelse return null;
    return @ptrCast(@alignCast(p));
}

pub fn mlx_array_data_bfloat16(arr: mlx_array) callconv(.c) ?[*]const u16 {
    const p = arrayDataDeviceReadOnly("array_data_bfloat16", arr) orelse return null;
    return @ptrCast(@alignCast(p));
}

pub fn mlx_array_data_int8(arr: mlx_array) callconv(.c) ?[*]const i8 {
    const p = arrayDataDeviceReadOnly("array_data_int8", arr) orelse return null;
    return @ptrCast(p);
}

pub fn mlx_array_data_uint8(arr: mlx_array) callconv(.c) ?[*]const u8 {
    return arrayDataLogicalReadOnly("mlx_array_data_uint8", arr);
}

pub fn mlx_array_data_uint32(arr: mlx_array) callconv(.c) ?[*]const u32 {
    const p = arrayDataDeviceReadOnly("array_data_uint32", arr) orelse return null;
    return @ptrCast(@alignCast(p));
}

pub fn mlx_array_data_uint64(arr: mlx_array) callconv(.c) ?[*]const u64 {
    const p = arrayDataDeviceReadOnly("array_data_uint64", arr) orelse return null;
    return @ptrCast(@alignCast(p));
}

fn readScalarF64(box: *LogicalBox) ext.Error!f64 {
    if (box.isEmpty() or box.meta().elemCount() != 1) return ext.Error.InvalidShape;
    try box.ensureHostReadable();
    const p = box.hostPtrAfterEnsure() orelse return ext.Error.InvalidShape;
    return switch (box.meta().dtype) {
        .float64 => @bitCast(std.mem.readInt(u64, p[0..8], .little)),
        .bool_ => if (p[0] != 0) 1.0 else 0.0,
        .uint8 => @floatFromInt(p[0]),
        .int8 => @floatFromInt(@as(i8, @bitCast(p[0]))),
        .uint16 => @floatFromInt(std.mem.readInt(u16, p[0..2], .little)),
        .int16 => @floatFromInt(std.mem.readInt(i16, p[0..2], .little)),
        .uint32 => @floatFromInt(std.mem.readInt(u32, p[0..4], .little)),
        .int32 => @floatFromInt(std.mem.readInt(i32, p[0..4], .little)),
        .uint64 => @floatFromInt(std.mem.readInt(u64, p[0..8], .little)),
        .int64 => @floatFromInt(std.mem.readInt(i64, p[0..8], .little)),
        .float16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[0..2], .little)))),
        .bfloat16 => @floatCast(ext.bf16ToF32(std.mem.readInt(u16, p[0..2], .little))),
        .float32 => @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, p[0..4], .little)))),
        .complex64 => return ext.Error.InvalidDType,
    };
}

pub fn mlx_array_item_float32(res: *f32, arr: mlx_array) callconv(.c) c_int {
    const box = logicalBoxFromArr("mlx_array_item_float32", arr) orelse return -1;
    if (box.meta().dtype == .float64) {
        if (box.isEmpty() or box.meta().elemCount() != 1) return -1;
        const p = box.hostPtrAfterEnsure() orelse return -1;
        @memcpy(std.mem.asBytes(res), p[0..4]);
        return 0;
    }
    const v = readScalarF64(box) catch return -1;
    res.* = @floatCast(v);
    return 0;
}

pub fn mlx_array_item_float64(res: *f64, arr: mlx_array) callconv(.c) c_int {
    const box = logicalBoxFromArr("mlx_array_item_float64", arr) orelse return -1;
    const v = readScalarF64(box) catch return -1;
    res.* = v;
    return 0;
}

fn safeFloatToInt(comptime T: type, v: f64) T {
    if (std.math.isNan(v)) return 0;
    const min_f: f64 = @floatFromInt(std.math.minInt(T));
    const max_f: f64 = @floatFromInt(std.math.maxInt(T));
    if (v <= min_f) return std.math.minInt(T);
    if (v >= max_f) return std.math.maxInt(T);
    return @intFromFloat(v);
}

pub fn mlx_array_item_int32(res: *i32, arr: mlx_array) callconv(.c) c_int {
    const box = logicalBoxFromArr("mlx_array_item_int32", arr) orelse return -1;
    if (box.isEmpty() or box.meta().elemCount() != 1) return -1;
    if (box.meta().dtype == .float64) {
        const p = box.hostPtrAfterEnsure() orelse return -1;
        @memcpy(std.mem.asBytes(res), p[0..4]);
        return 0;
    }
    box.ensureHostReadable() catch return -1;
    const p = box.hostPtrAfterEnsure() orelse return -1;
    const dt = toQsDType(box.meta().dtype) catch return -1;
    res.* = switch (dt) {
        .int32 => std.mem.readInt(i32, p[0..4], .little),
        .uint32 => @bitCast(std.mem.readInt(u32, p[0..4], .little)),
        .int64 => @truncate(std.mem.readInt(i64, p[0..8], .little)),
        .uint64 => @truncate(@as(i64, @bitCast(std.mem.readInt(u64, p[0..8], .little)))),
        else => safeFloatToInt(i32, readScalarF64(box) catch return -1),
    };
    return 0;
}

pub fn mlx_array_item_bool(res: *bool, arr: mlx_array) callconv(.c) c_int {
    const box = logicalBoxFromArr("mlx_array_item_bool", arr) orelse return -1;
    if (box.meta().dtype == .float64) {
        if (box.isEmpty() or box.meta().elemCount() != 1) return -1;
        const p = box.hostPtrAfterEnsure() orelse return -1;
        res.* = p[0] != 0;
        return 0;
    }
    const v = readScalarF64(box) catch return -1;
    res.* = (v != 0.0);
    return 0;
}

pub fn asTensor(arr: mlx_array) ext.Error!ext.Tensor {
    const box = deviceBoxFromArr("as_tensor", arr) orelse return ext.Error.InvalidShape;
    if (box.storage == .empty) return ext.Error.InvalidShape;
    return box.gpuTensor();
}

/// Wraps a read-only external `Tensor` (such as a `WrapCache` or `AlignedWeightArena` weight)
/// into an `mlx_array` while retaining `t.owner` until the last CPU handle and GPU command
/// buffer finish (`#777` D3). Fails closed (`Error.UnsupportedOperation`) when `t.owner == null`.
pub fn wrapBorrowedTensor(t: ext.Tensor) ext.Error!mlx_array {
    const owner = t.owner orelse return ext.Error.UnsupportedOperation;
    const box = try ArrayBox.initBorrowed(t, owner, true);
    return arrFromBox(box);
}

pub fn fromArenaTensor(t: ext.Tensor) ext.Error!mlx_array {
    if (t.owner) |o| o.retain();
    errdefer if (t.owner) |o| o.release();
    const box = std.heap.c_allocator.create(ArrayBox) catch return ext.Error.OutOfMemory;
    box.* = .{
        ._tensor_raw = t,
        .storage = .{ .borrowed = .{ .owner = t.owner, .read_only = false } },
        .logical_dtype = fromQsDType(t.dtype),
    };
    const lease_opt: ?RuntimeLease = if (t.owner == null) RuntimeOwner.tryAcquireExistingNoWait() else null;
    defer if (lease_opt) |l| l.release();
    const hc_opt: ?*root.lifecycle.hold.HoldContext = if (t.owner) |o|
        o.ctx
    else if (lease_opt) |l|
        l.rt.ctx.holdContext()
    else
        null;
    if (hc_opt) |hc| {
        box.hold = ext.Hold.init(ArrayBox.dropHold, hc);
        box.has_hold = true;
    }
    box.initContiguousLayout();
    box.assertDTypeInvariant();
    box.syncStridesU();
    return arrFromBox(box);
}

// ── Vector Containers, Closures & Maps ───────────────────────────────────────

const VecArrayBox = struct {
    items: std.ArrayListUnmanaged(mlx_array) = .empty,
};

const VecStringBox = struct {
    items: std.ArrayListUnmanaged([:0]u8) = .empty,
};

pub fn mlx_vector_array_new() callconv(.c) mlx_vector_array {
    const v = std.heap.c_allocator.create(VecArrayBox) catch return .{ .ctx = null };
    v.* = .{};
    return .{ .ctx = @ptrCast(v) };
}

pub fn mlx_vector_array_new_data(data: ?[*]const mlx_array, size: usize) callconv(.c) mlx_vector_array {
    const v = std.heap.c_allocator.create(VecArrayBox) catch return .{ .ctx = null };
    v.* = .{};
    if (size > 0) {
        const dp = data orelse {
            std.heap.c_allocator.destroy(v);
            return .{ .ctx = null };
        };
        v.items.ensureTotalCapacity(std.heap.c_allocator, size) catch {
            std.heap.c_allocator.destroy(v);
            return .{ .ctx = null };
        };
        for (0..size) |i| {
            if (rawBoxFromArr(dp[i])) |b| b.retain();
            v.items.appendAssumeCapacity(dp[i]);
        }
    }
    return .{ .ctx = @ptrCast(v) };
}

pub fn mlx_vector_array_new_value(val: mlx_array) callconv(.c) mlx_vector_array {
    const one = [_]mlx_array{val};
    return mlx_vector_array_new_data(&one, 1);
}

pub fn mlx_vector_array_append_value(vec: mlx_vector_array, val: mlx_array) callconv(.c) c_int {
    const v: *VecArrayBox = @ptrCast(@alignCast(vec.ctx orelse return -1));
    v.items.append(std.heap.c_allocator, val) catch return -1;
    if (rawBoxFromArr(val)) |b| b.retain();
    return 0;
}

pub fn mlx_vector_array_size(vec: mlx_vector_array) callconv(.c) usize {
    const v: *VecArrayBox = @ptrCast(@alignCast(vec.ctx orelse return 0));
    return v.items.items.len;
}

pub fn mlx_vector_array_get(res: *mlx_array, vec: mlx_vector_array, idx: usize) callconv(.c) c_int {
    const v: *VecArrayBox = @ptrCast(@alignCast(vec.ctx orelse return -1));
    if (idx >= v.items.items.len) return -1;
    return mlx_array_set(res, v.items.items[idx]);
}

pub fn mlx_vector_array_free(vec: mlx_vector_array) callconv(.c) c_int {
    const v: *VecArrayBox = @ptrCast(@alignCast(vec.ctx orelse return 0));
    for (v.items.items) |a| _ = mlx_array_free(a);
    v.items.deinit(std.heap.c_allocator);
    std.heap.c_allocator.destroy(v);
    return 0;
}

pub fn mlx_depends(res: *mlx_vector_array, inputs: mlx_vector_array, dependencies: mlx_vector_array) callconv(.c) c_int {
    _ = dependencies;
    const iv: *VecArrayBox = @ptrCast(@alignCast(inputs.ctx orelse return -1));
    const out_vec = mlx_vector_array_new_data(iv.items.items.ptr, iv.items.items.len);
    if (out_vec.ctx == null) return -1;
    if (res.ctx != null) _ = mlx_vector_array_free(res.*);
    res.* = out_vec;
    return 0;
}

pub fn mlx_vector_string_new() callconv(.c) mlx_vector_string {
    const v = std.heap.c_allocator.create(VecStringBox) catch return .{ .ctx = null };
    v.* = .{};
    return .{ .ctx = @ptrCast(v) };
}

pub fn mlx_vector_string_new_data(data: ?[*]const ?[*:0]const u8, size: usize) callconv(.c) mlx_vector_string {
    const v = std.heap.c_allocator.create(VecStringBox) catch return .{ .ctx = null };
    v.* = .{};
    if (size > 0) {
        const dp = data orelse {
            _ = mlx_vector_string_free(.{ .ctx = @ptrCast(v) });
            return .{ .ctx = null };
        };
        for (0..size) |i| {
            const s_ptr = dp[i] orelse {
                _ = mlx_vector_string_free(.{ .ctx = @ptrCast(v) });
                return .{ .ctx = null };
            };
            const dup = std.heap.c_allocator.dupeSentinel(u8, std.mem.span(s_ptr), 0) catch {
                _ = mlx_vector_string_free(.{ .ctx = @ptrCast(v) });
                return .{ .ctx = null };
            };
            v.items.append(std.heap.c_allocator, dup) catch {
                std.heap.c_allocator.free(dup);
                _ = mlx_vector_string_free(.{ .ctx = @ptrCast(v) });
                return .{ .ctx = null };
            };
        }
    }
    return .{ .ctx = @ptrCast(v) };
}

pub fn mlx_vector_string_free(vec: mlx_vector_string) callconv(.c) c_int {
    const v: *VecStringBox = @ptrCast(@alignCast(vec.ctx orelse return 0));
    for (v.items.items) |s| std.heap.c_allocator.free(s);
    v.items.deinit(std.heap.c_allocator);
    std.heap.c_allocator.destroy(v);
    return 0;
}

// Closures & compile (eager auto-pipelined execution executes closures directly on ActiveStream)
const ClosureFn = *const fn (*mlx_vector_array, mlx_vector_array, ?*anyopaque) callconv(.c) c_int;
const ClosureBox = struct {
    refcount: std.atomic.Value(u32) = .init(1),
    fun: ClosureFn,
    payload: ?*anyopaque,
    dtor: ?*const fn (?*anyopaque) callconv(.c) void,

    fn retain(self: *ClosureBox) void {
        _ = self.refcount.fetchAdd(1, .monotonic);
    }
    fn release(self: *ClosureBox) void {
        if (self.refcount.fetchSub(1, .acq_rel) == 1) {
            if (self.dtor) |d| d(self.payload);
            std.heap.c_allocator.destroy(self);
        }
    }
};

pub fn mlx_closure_new_func_payload(
    fun: ClosureFn,
    payload: ?*anyopaque,
    dtor: ?*const fn (?*anyopaque) callconv(.c) void,
) callconv(.c) mlx_closure {
    const cb = std.heap.c_allocator.create(ClosureBox) catch return .{ .ctx = null };
    cb.* = .{ .fun = fun, .payload = payload, .dtor = dtor };
    return .{ .ctx = @ptrCast(cb) };
}

pub fn mlx_closure_free(cls: mlx_closure) callconv(.c) c_int {
    const cb: *ClosureBox = @ptrCast(@alignCast(cls.ctx orelse return 0));
    cb.release();
    return 0;
}

pub fn mlx_closure_apply(res: *mlx_vector_array, cls: mlx_closure, input: mlx_vector_array) callconv(.c) c_int {
    const cb: *ClosureBox = @ptrCast(@alignCast(cls.ctx orelse return -1));
    return cb.fun(res, input, cb.payload);
}

pub fn mlx_compile(res: *mlx_closure, fun: mlx_closure, shapeless: bool) callconv(.c) c_int {
    _ = shapeless;
    const cb: *ClosureBox = @ptrCast(@alignCast(fun.ctx orelse return -1));
    cb.retain();
    if (res.ctx != null) _ = mlx_closure_free(res.*);
    res.* = fun;
    return 0;
}

pub fn mlx_detail_compile_clear_cache(cache: mlx_compile_cache) callconv(.c) c_int {
    // mlx-c refuses the empty handle, the only one a consumer can pass here.
    if (cache.ctx == null) return failErr("expected a non-empty mlx_compile_cache");
    return 0;
}

// String maps & Safetensors loader
const MapStrArrBox = struct {
    entries: std.StringHashMapUnmanaged(mlx_array) = .{},
    keys_z: std.ArrayListUnmanaged([:0]u8) = .empty,
};

const MapStrStrBox = struct {
    entries: std.StringHashMapUnmanaged([:0]u8) = .{},
    keys_z: std.ArrayListUnmanaged([:0]u8) = .empty,
};

pub fn mlx_map_string_to_array_new() callconv(.c) mlx_map_string_to_array {
    const m = std.heap.c_allocator.create(MapStrArrBox) catch return .{ .ctx = null };
    m.* = .{};
    return .{ .ctx = @ptrCast(m) };
}

pub fn mlx_map_string_to_array_free(map: mlx_map_string_to_array) callconv(.c) c_int {
    const m: *MapStrArrBox = @ptrCast(@alignCast(map.ctx orelse return 0));
    var it = m.entries.valueIterator();
    while (it.next()) |v| _ = mlx_array_free(v.*);
    m.entries.deinit(std.heap.c_allocator);
    for (m.keys_z.items) |k| std.heap.c_allocator.free(k);
    m.keys_z.deinit(std.heap.c_allocator);
    std.heap.c_allocator.destroy(m);
    return 0;
}

pub fn mlx_map_string_to_array_insert(map: mlx_map_string_to_array, key: [*:0]const u8, value: mlx_array) callconv(.c) c_int {
    const m: *MapStrArrBox = @ptrCast(@alignCast(map.ctx orelse return -1));
    const k_slice = std.mem.span(key);
    if (m.entries.getPtr(k_slice)) |existing| {
        return mlx_array_set(existing, value);
    }
    const k_dup = std.heap.c_allocator.dupeSentinel(u8, k_slice, 0) catch return -1;
    m.keys_z.append(std.heap.c_allocator, k_dup) catch {
        std.heap.c_allocator.free(k_dup);
        return -1;
    };
    if (rawBoxFromArr(value)) |b| b.retain();
    m.entries.put(std.heap.c_allocator, k_dup, value) catch {
        if (rawBoxFromArr(value)) |b| b.release();
        return -1;
    };
    return 0;
}

pub fn mlx_map_string_to_array_get(value: *mlx_array, map: mlx_map_string_to_array, key: [*:0]const u8) callconv(.c) c_int {
    const m: *MapStrArrBox = @ptrCast(@alignCast(map.ctx orelse return -1));
    const found = m.entries.get(std.mem.span(key)) orelse return -1;
    return mlx_array_set(value, found);
}

pub fn mlx_map_string_to_string_new() callconv(.c) mlx_map_string_to_string {
    const m = std.heap.c_allocator.create(MapStrStrBox) catch return .{ .ctx = null };
    m.* = .{};
    return .{ .ctx = @ptrCast(m) };
}

pub fn mlx_map_string_to_string_free(map: mlx_map_string_to_string) callconv(.c) c_int {
    const m: *MapStrStrBox = @ptrCast(@alignCast(map.ctx orelse return 0));
    var it = m.entries.valueIterator();
    while (it.next()) |v| std.heap.c_allocator.free(v.*);
    m.entries.deinit(std.heap.c_allocator);
    for (m.keys_z.items) |k| std.heap.c_allocator.free(k);
    m.keys_z.deinit(std.heap.c_allocator);
    std.heap.c_allocator.destroy(m);
    return 0;
}

pub fn mlx_map_string_to_string_insert(map: mlx_map_string_to_string, key: [*:0]const u8, value: [*:0]const u8) callconv(.c) c_int {
    const m: *MapStrStrBox = @ptrCast(@alignCast(map.ctx orelse return -1));
    const k_slice = std.mem.span(key);
    const v_dup = std.heap.c_allocator.dupeSentinel(u8, std.mem.span(value), 0) catch return -1;
    if (m.entries.getPtr(k_slice)) |existing| {
        std.heap.c_allocator.free(existing.*);
        existing.* = v_dup;
        return 0;
    }
    const k_dup = std.heap.c_allocator.dupeSentinel(u8, k_slice, 0) catch {
        std.heap.c_allocator.free(v_dup);
        return -1;
    };
    m.keys_z.append(std.heap.c_allocator, k_dup) catch {
        std.heap.c_allocator.free(k_dup);
        std.heap.c_allocator.free(v_dup);
        return -1;
    };
    m.entries.put(std.heap.c_allocator, k_dup, v_dup) catch {
        _ = m.keys_z.pop();
        std.heap.c_allocator.free(k_dup);
        std.heap.c_allocator.free(v_dup);
        return -1;
    };
    return 0;
}

pub fn mlx_map_string_to_string_get(value: *[*:0]const u8, map: mlx_map_string_to_string, key: [*:0]const u8) callconv(.c) c_int {
    const m: *MapStrStrBox = @ptrCast(@alignCast(map.ctx orelse return -1));
    const found = m.entries.get(std.mem.span(key)) orelse return -1;
    value.* = found.ptr;
    return 0;
}

fn safetensorsDTypeName(dt: ext.DType) []const u8 {
    return root.types.dtypeToTag(dt).name();
}

fn appendJsonEscaped(alloc: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), text: []const u8) !void {
    const hex = "0123456789abcdef";
    try out.append(alloc, '"');
    for (text) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(alloc, "\\\""),
            '\\' => try out.appendSlice(alloc, "\\\\"),
            0x08 => try out.appendSlice(alloc, "\\b"),
            0x0c => try out.appendSlice(alloc, "\\f"),
            '\n' => try out.appendSlice(alloc, "\\n"),
            '\r' => try out.appendSlice(alloc, "\\r"),
            '\t' => try out.appendSlice(alloc, "\\t"),
            0x00...0x07, 0x0b, 0x0e...0x1f => {
                const esc = [6]u8{ '\\', 'u', '0', '0', hex[ch >> 4], hex[ch & 0x0f] };
                try out.appendSlice(alloc, &esc);
            },
            else => try out.append(alloc, ch),
        }
    }
    try out.append(alloc, '"');
}

fn appendDecI32(alloc: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), val: i32) !void {
    var num_buf: [16]u8 = undefined;
    const s = std.fmt.bufPrint(&num_buf, "{d}", .{val}) catch unreachable;
    try out.appendSlice(alloc, s);
}

fn appendDecU64(alloc: std.mem.Allocator, out: *std.ArrayListUnmanaged(u8), val: u64) !void {
    var num_buf: [24]u8 = undefined;
    const s = std.fmt.bufPrint(&num_buf, "{d}", .{val}) catch unreachable;
    try out.appendSlice(alloc, s);
}

const SafetensorsTensorEntry = struct {
    key: []const u8,
    arr: mlx_array,
    cbox: ?*ArrayBox = null,
    itemsize: usize = 0,
    start: u64 = 0,
    end: u64 = 0,

    // Stock packs tensor payloads by descending element size, then ascending key (safetensors.cpp:227-235),
    // keeping each tensor aligned to its element size.
    fn dataOrderLessThan(_: void, a: SafetensorsTensorEntry, b: SafetensorsTensorEntry) bool {
        if (a.itemsize != b.itemsize) return a.itemsize > b.itemsize;
        return std.mem.lessThan(u8, a.key, b.key);
    }
};

const SafetensorsMetaEntry = struct {
    key: []const u8,
    val: []const u8,

    fn lessThan(_: void, a: SafetensorsMetaEntry, b: SafetensorsMetaEntry) bool {
        return std.mem.lessThan(u8, a.key, b.key);
    }
};

fn appendSafetensorsMetadata(alloc: std.mem.Allocator, hdr: *std.ArrayListUnmanaged(u8), metas: []const SafetensorsMetaEntry) !void {
    if (metas.len == 0) {
        try hdr.appendSlice(alloc, "\"__metadata__\":null");
        return;
    }
    try hdr.appendSlice(alloc, "\"__metadata__\":{");
    for (metas, 0..) |m_entry, i| {
        if (i > 0) try hdr.append(alloc, ',');
        try appendJsonEscaped(alloc, hdr, m_entry.key);
        try hdr.append(alloc, ':');
        try appendJsonEscaped(alloc, hdr, m_entry.val);
    }
    try hdr.append(alloc, '}');
}

fn saveSafetensorsImpl(file: [*:0]const u8, pm: *MapStrArrBox, mm: *MapStrStrBox) !void {
    const alloc = std.heap.c_allocator;

    const n_tensors = pm.entries.count();
    const tensors = try alloc.alloc(SafetensorsTensorEntry, n_tensors);
    for (tensors) |*t| t.* = .{ .key = "", .arr = .{ .ctx = null } };
    defer {
        for (tensors) |t| {
            if (t.cbox) |cb| cb.release();
        }
        alloc.free(tensors);
    }

    var has_metadata_tensor = false;
    var t_idx: usize = 0;
    var t_it = pm.entries.iterator();
    while (t_it.next()) |kv| {
        if (!std.unicode.utf8ValidateSlice(kv.key_ptr.*)) return error.InvalidUtf8;
        if (std.mem.eql(u8, kv.key_ptr.*, "__metadata__")) has_metadata_tensor = true;
        tensors[t_idx] = .{
            .key = kv.key_ptr.*,
            .arr = kv.value_ptr.*,
        };
        t_idx += 1;
    }

    const n_meta: usize = if (has_metadata_tensor) 0 else mm.entries.count();
    var empty_metas: [0]SafetensorsMetaEntry = .{};
    const metas: []SafetensorsMetaEntry = if (n_meta > 0) try alloc.alloc(SafetensorsMetaEntry, n_meta) else &empty_metas;
    defer if (metas.len > 0) alloc.free(metas);

    if (n_meta > 0) {
        var m_idx: usize = 0;
        var m_it = mm.entries.iterator();
        while (m_it.next()) |kv| {
            if (!std.unicode.utf8ValidateSlice(kv.key_ptr.*) or !std.unicode.utf8ValidateSlice(kv.value_ptr.*)) {
                return error.InvalidUtf8;
            }
            metas[m_idx] = .{
                .key = kv.key_ptr.*,
                .val = kv.value_ptr.*,
            };
            m_idx += 1;
        }
        std.mem.sort(SafetensorsMetaEntry, metas, {}, SafetensorsMetaEntry.lessThan);
    }

    for (tensors) |*t| {
        const box = deviceBoxFromArr("save_safetensors", t.arr) orelse return error.InvalidDType;
        if (box.storage == .empty) return error.InvalidArray;
        const cb = try ensureContiguousBox(box);
        t.cbox = cb;
        t.itemsize = cb.meta().dtype.byteSize();
    }

    // Pack data in descending element-size, then ascending key order (safetensors.cpp:227-235).
    std.mem.sort(SafetensorsTensorEntry, tensors, {}, SafetensorsTensorEntry.dataOrderLessThan);

    var cur_off: u64 = 0;
    for (tensors) |*t| {
        const cb = t.cbox.?;
        try ensureHostReadable(cb);
        const nb = cb.meta().nbytes();
        // Stock writes a zero-byte tensor as an empty span (equal offsets, no bytes).
        if (nb > 0 and cb.outputTensor().hostPtr() == null and cb.outputTensor().inlinePtr() == null) {
            return error.UnreadableBuffer;
        }
        const next_off = std.math.add(u64, cur_off, @as(u64, @intCast(nb))) catch return error.SizeOverflow;
        t.start = cur_off;
        t.end = next_off;
        cur_off = next_off;
    }

    // Top-level JSON header keys follow bytewise std::map order, including "__metadata__".
    var empty_order: [0]usize = .{};
    const hdr_order: []usize = if (n_tensors > 0) try alloc.alloc(usize, n_tensors) else &empty_order;
    defer if (hdr_order.len > 0) alloc.free(hdr_order);
    for (hdr_order, 0..) |*slot, i| slot.* = i;
    const HeaderOrderCtx = struct {
        entries: []const SafetensorsTensorEntry,
        fn lessThan(ctx: @This(), a: usize, b: usize) bool {
            return std.mem.lessThan(u8, ctx.entries[a].key, ctx.entries[b].key);
        }
    };
    std.mem.sort(usize, hdr_order, HeaderOrderCtx{ .entries = tensors }, HeaderOrderCtx.lessThan);

    var hdr: std.ArrayListUnmanaged(u8) = .empty;
    defer hdr.deinit(alloc);

    try hdr.append(alloc, '{');
    var first = true;
    var meta_emitted = has_metadata_tensor;

    for (hdr_order) |idx| {
        const t = tensors[idx];
        if (!meta_emitted and std.mem.lessThan(u8, "__metadata__", t.key)) {
            if (!first) try hdr.append(alloc, ',');
            first = false;
            try appendSafetensorsMetadata(alloc, &hdr, metas);
            meta_emitted = true;
        }
        const cb = t.cbox.?;
        if (!first) try hdr.append(alloc, ',');
        first = false;
        try appendJsonEscaped(alloc, &hdr, t.key);
        try hdr.appendSlice(alloc, ":{\"data_offsets\":[");
        try appendDecU64(alloc, &hdr, t.start);
        try hdr.append(alloc, ',');
        try appendDecU64(alloc, &hdr, t.end);
        try hdr.appendSlice(alloc, "],\"dtype\":\"");
        try hdr.appendSlice(alloc, safetensorsDTypeName(cb.meta().dtype));
        try hdr.appendSlice(alloc, "\",\"shape\":[");
        for (0..cb.meta().ndim) |d| {
            if (d > 0) try hdr.append(alloc, ',');
            try appendDecI32(alloc, &hdr, cb.meta().shape[d]);
        }
        try hdr.appendSlice(alloc, "]}");
    }
    if (!meta_emitted) {
        if (!first) try hdr.append(alloc, ',');
        try appendSafetensorsMetadata(alloc, &hdr, metas);
    }
    try hdr.append(alloc, '}');

    while ((hdr.items.len & 7) != 0) {
        try hdr.append(alloc, ' ');
    }

    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, @intCast(hdr.items.len), .little);

    var chunks: std.ArrayListUnmanaged([]const u8) = .empty;
    defer chunks.deinit(alloc);
    try chunks.ensureTotalCapacity(alloc, 2 + tensors.len);
    chunks.appendAssumeCapacity(&len_buf);
    chunks.appendAssumeCapacity(hdr.items);
    for (tensors) |t| {
        const cb = t.cbox.?;
        const nb = cb.meta().nbytes();
        if (nb == 0) continue;
        const ptr: [*]const u8 = cb.outputTensor().hostPtr() orelse @ptrCast(cb.outputTensor().inlinePtr().?);
        chunks.appendAssumeCapacity(ptr[0..nb]);
    }

    // Stock appends ".safetensors" when the name does not end in it (io/safetensors.cpp:299-302),
    // including empty path "" -> ".safetensors".
    const name = std.mem.span(file);
    const suffix = ".safetensors";
    const path = if (std.mem.endsWith(u8, name, suffix)) name else try std.mem.concat(alloc, u8, &.{ name, suffix });
    defer if (path.ptr != name.ptr) alloc.free(path);
    try fsopen.replaceFileChunks(alloc, fsopen.CWD, path, chunks.items, .{
        .source = .typed,
        .max_bytes = 0,
    });
}

pub fn mlx_save_safetensors(
    file: [*:0]const u8,
    param: mlx_map_string_to_array,
    metadata: mlx_map_string_to_string,
) callconv(.c) c_int {
    const pm: *MapStrArrBox = @ptrCast(@alignCast(param.ctx orelse {
        recordError("expected a non-empty mlx_map_string_to_array");
        return 1;
    }));
    const mm: *MapStrStrBox = @ptrCast(@alignCast(metadata.ctx orelse {
        recordError("expected a non-empty mlx_map_string_to_string");
        return 1;
    }));
    saveSafetensorsImpl(file, pm, mm) catch |err| {
        if (err == error.InvalidDType) {
            recordError("[save_safetensors] received invalid dtype.");
            return 1;
        }
        var msg_buf: [128]u8 = undefined;
        const msg = std.fmt.bufPrint(&msg_buf, "mlx_save_safetensors: {s}", .{@errorName(err)}) catch "mlx_save_safetensors failed";
        recordError(msg);
        return 1;
    };
    return 0;
}

/// Records `<what>: <error name>` and returns the failure code.
fn failWithError(comptime what: []const u8, err: anyerror) c_int {
    var msg_buf: [128]u8 = undefined;
    const msg = std.fmt.bufPrint(&msg_buf, what ++ ": {s}", .{@errorName(err)}) catch what ++ " failed";
    return failErr(msg);
}

// ── Map iterators (mlx-c map.h) ──────────────────────────────────────────────
// An iterator walks the map's owned keys in insertion order (`keys_z`); key pointers stay valid
// while the map lives. `next` returns 0 for an entry, 2 at the end and 1 on error, like mlx-c.
// Stock iterates its unordered_map in hash order; callers may not rely on either order.

const MapIterCursor = struct { next: usize = 0 };

fn newMapCursor(map_ctx: ?*anyopaque, comptime what: []const u8) ?*MapIterCursor {
    if (map_ctx == null) {
        _ = failErr("expected a non-empty " ++ what);
        return null;
    }
    const cur = std.heap.c_allocator.create(MapIterCursor) catch {
        _ = failErr(what ++ "_iterator_new: out of memory");
        return null;
    };
    cur.* = .{};
    return cur;
}

/// The next key of `keys` that owns a live entry of `entries` (an orphan key left by a failed
/// insert is skipped), advancing the cursor past it; null at the end.
fn nextMapKey(comptime V: type, cur: *MapIterCursor, keys: []const [:0]u8, entries: *const std.StringHashMapUnmanaged(V)) ?std.StringHashMapUnmanaged(V).Entry {
    while (cur.next < keys.len) {
        const k = keys[cur.next];
        cur.next += 1;
        const entry = entries.getEntry(k) orelse continue;
        if (@intFromPtr(entry.key_ptr.*.ptr) == @intFromPtr(k.ptr)) return entry;
    }
    return null;
}

pub fn mlx_map_string_to_array_iterator_new(map: mlx_map_string_to_array) callconv(.c) mlx_map_string_to_array_iterator {
    const cur = newMapCursor(map.ctx, "mlx_map_string_to_array") orelse return .{};
    return .{ .ctx = @ptrCast(cur), .map_ctx = map.ctx };
}

pub fn mlx_map_string_to_array_iterator_next(key: *?[*:0]const u8, value: *mlx_array, it: mlx_map_string_to_array_iterator) callconv(.c) c_int {
    const cur: *MapIterCursor = @ptrCast(@alignCast(it.ctx orelse {
        recordError("expected a non-empty mlx_map_string_to_array_iterator");
        return 1;
    }));
    const m: *MapStrArrBox = @ptrCast(@alignCast(it.map_ctx orelse {
        recordError("expected a non-empty mlx_map_string_to_array");
        return 1;
    }));
    const entry = nextMapKey(mlx_array, cur, m.keys_z.items, &m.entries) orelse return 2;
    key.* = m.keys_z.items[cur.next - 1].ptr;
    _ = mlx_array_set(value, entry.value_ptr.*);
    return 0;
}

pub fn mlx_map_string_to_array_iterator_free(it: mlx_map_string_to_array_iterator) callconv(.c) c_int {
    const cur: *MapIterCursor = @ptrCast(@alignCast(it.ctx orelse return 0));
    std.heap.c_allocator.destroy(cur);
    return 0;
}

pub fn mlx_map_string_to_string_iterator_new(map: mlx_map_string_to_string) callconv(.c) mlx_map_string_to_string_iterator {
    const cur = newMapCursor(map.ctx, "mlx_map_string_to_string") orelse return .{};
    return .{ .ctx = @ptrCast(cur), .map_ctx = map.ctx };
}

pub fn mlx_map_string_to_string_iterator_next(key: *?[*:0]const u8, value: *?[*:0]const u8, it: mlx_map_string_to_string_iterator) callconv(.c) c_int {
    const cur: *MapIterCursor = @ptrCast(@alignCast(it.ctx orelse {
        recordError("expected a non-empty mlx_map_string_to_string_iterator");
        return 1;
    }));
    const m: *MapStrStrBox = @ptrCast(@alignCast(it.map_ctx orelse {
        recordError("expected a non-empty mlx_map_string_to_string");
        return 1;
    }));
    const entry = nextMapKey([:0]u8, cur, m.keys_z.items, &m.entries) orelse return 2;
    key.* = m.keys_z.items[cur.next - 1].ptr;
    value.* = entry.value_ptr.*.ptr;
    return 0;
}

pub fn mlx_map_string_to_string_iterator_free(it: mlx_map_string_to_string_iterator) callconv(.c) c_int {
    const cur: *MapIterCursor = @ptrCast(@alignCast(it.ctx orelse return 0));
    std.heap.c_allocator.destroy(cur);
    return 0;
}

// ── Loading (mlx/io/load.cpp, mlx/io/safetensors.cpp) ────────────────────────
// Loaded arrays are views of a read-only file mapping, not copies: their pages come from the page
// cache when first touched, so a loaded file is never resident twice. Stock reads lazily too (a
// Load primitive reads the bytes at eval); Quicksilver checks every header field at load time.
// The mapping is private and read-only: a file truncated while arrays still view it faults on
// access, as with any mapping, and the host bytes of a loaded array cannot be written.

/// Maps an MLX-C caller-supplied input file read-only. An empty file is refused, as stock
/// refuses it when its first 8-byte read comes up short.
fn mapLoadInput(file: [*:0]const u8) !fsopen.MappedFile {
    const path = std.mem.span(file);
    if (path.len == 0) return error.InvalidPath;
    return fsopen.mapReadOnly(std.heap.c_allocator, fsopen.CWD, path, .{
        .source = .typed,
        .max_bytes = std.math.maxInt(usize),
    });
}

/// One read-only mapping of a loaded file, shared by every array one load made from it.
/// Ownership: the loader holds one reference while it builds the arrays and drops it when it
/// returns; each array that views the mapping holds one more, dropped by its `.managed_payload`
/// destructor after the array's device buffer is released (possibly on a GPU completion thread).
/// The last drop unmaps the file. So the mapping lives until the last array viewing it is freed,
/// whichever is freed first, the caller's handles or the maps that hold the arrays.
pub const LoadMapping = struct {
    file: fsopen.MappedFile,
    refs: std.atomic.Value(usize) = .init(1),

    /// Mappings not yet unmapped (read by tests through `loadMappingsLiveForTest`).
    var live: std.atomic.Value(usize) = .init(0);

    fn mapFile(file: [*:0]const u8) !*LoadMapping {
        var mapped = try mapLoadInput(file);
        errdefer mapped.close();
        const self = try std.heap.c_allocator.create(LoadMapping);
        self.* = .{ .file = mapped };
        _ = live.fetchAdd(1, .monotonic);
        return self;
    }

    fn retain(self: *LoadMapping) void {
        _ = self.refs.fetchAdd(1, .monotonic);
    }

    fn release(self: *LoadMapping) void {
        if (self.refs.fetchSub(1, .acq_rel) != 1) return;
        self.file.close();
        std.heap.c_allocator.destroy(self);
        _ = live.fetchSub(1, .monotonic);
    }

    /// The `.managed_payload` destructor of an array viewing the mapping.
    fn dropArrayRef(payload: ?*anyopaque) callconv(.c) void {
        const self: *LoadMapping = @ptrCast(@alignCast(payload orelse return));
        self.release();
    }

    /// Pure page-bounds check for `wrapsInPlace`. Fails closed (`false` -> copy path) when the
    /// host page size is unknown (`0`), non-power-of-two, or overflows.
    fn wrapsInPlaceWithPage(
        start: usize,
        file_len: usize,
        offset: usize,
        nbytes: usize,
        item: usize,
        page_u64: u64,
    ) bool {
        if (nbytes == 0 or item == 0 or offset % item != 0) return false;
        if (page_u64 == 0) return false;
        const page = std.math.cast(usize, page_u64) orelse return false;
        const ptr_addr = std.math.add(usize, start, offset) catch return false;
        const bounds = root.buffer.computePageBoundsWithPage(ptr_addr, nbytes, page) orelse return false;
        const file_end = std.math.add(usize, start, file_len) catch return false;
        const end = root.types.alignUpChecked(file_end, page) orelse return false;
        const bounds_end = std.math.add(usize, bounds.base, bounds.len) catch return false;
        return bounds.base >= start and bounds_end <= end;
    }

    /// Whether the device can wrap `nbytes` at file offset `offset` in place. Device buffer
    /// offsets must be a multiple of the element size, and the wrap covers whole host pages,
    /// which must lie inside the mapping's pages. Fails closed to the copy path when
    /// `quickdevice.hostPageSize()` returns `0`.
    fn wrapsInPlace(self: *const LoadMapping, offset: usize, nbytes: usize, item: usize) bool {
        return wrapsInPlaceWithPage(
            @intFromPtr(self.file.data.ptr),
            self.file.data.len,
            offset,
            nbytes,
            item,
            root.backend.quickdevice.hostPageSize(),
        );
    }

    /// The array whose `nbytes` bytes start at file offset `offset` (checked by the caller to lie
    /// in the file). It views the mapping when `wrapsInPlace`; otherwise its bytes are copied.
    /// Those copies are the named exceptions: a tensor whose file offset is not a multiple of its
    /// element size, and a wrap that would reach outside the mapping. Zero-byte arrays have no
    /// bytes to map.
    fn array(self: *LoadMapping, offset: usize, nbytes: usize, dims: *const [ext.types.MAX_DIMS]c_int, ndim: usize, dtype: mlx_dtype) !mlx_array {
        const bytes = self.file.data[offset..][0..nbytes];
        if (self.wrapsInPlace(offset, nbytes, mlx_dtype_size(dtype))) {
            self.retain();
            const arr = mlx_array_new_data_managed_payload(@ptrCast(@constCast(bytes.ptr)), dims, @intCast(ndim), dtype, self, dropArrayRef);
            if (arr.ctx == null) {
                self.release();
                return error.ArrayCreateFailed;
            }
            return arr;
        }
        const arr = mlx_array_new_data(@ptrCast(bytes.ptr), dims, @intCast(ndim), dtype);
        if (arr.ctx == null) return error.ArrayCreateFailed;
        return arr;
    }
};

pub const LoadMappingProbe = struct { bytes: []const u8, refs: usize };

/// Test-only: the file mapping `arr` views (its bytes and reference count), or null when the
/// array's bytes are not a load mapping (a copy).
pub fn loadMappingOfArrayForTest(arr: mlx_array) ?LoadMappingProbe {
    if (comptime !@import("builtin").is_test) @compileError("test-only");
    const box = deviceBoxFromArr("loadMappingOfArrayForTest", arr) orelse return null;
    const mp = switch (box.rootBoxConst().storage) {
        .managed_payload => |*p| p,
        else => return null,
    };
    const d = mp.user_dtor orelse return null;
    if (d != &LoadMapping.dropArrayRef) return null;
    const lm: *LoadMapping = @ptrCast(@alignCast(mp.user_payload orelse return null));
    return .{ .bytes = lm.file.data, .refs = lm.refs.load(.acquire) };
}

/// Test-only: the number of load mappings not yet unmapped.
pub fn loadMappingsLiveForTest() usize {
    if (comptime !@import("builtin").is_test) @compileError("test-only");
    return LoadMapping.live.load(.acquire);
}

/// Test-only: exercises `LoadMapping.wrapsInPlaceWithPage` directly (e.g. `page_u64 == 0` fail-closed).
pub fn loadMappingWrapsInPlaceWithPageForTest(
    start: usize,
    file_len: usize,
    offset: usize,
    nbytes: usize,
    item: usize,
    page_u64: u64,
) bool {
    if (comptime !@import("builtin").is_test) @compileError("test-only");
    return LoadMapping.wrapsInPlaceWithPage(start, file_len, offset, nbytes, item, page_u64);
}

/// mlx-c `set_` semantics: the caller's map is overwritten in place, or an empty handle gets the
/// new map. Takes ownership of `fresh`.
fn setMapStrArr(dst: *mlx_map_string_to_array, fresh: mlx_map_string_to_array) void {
    const old_ctx = dst.ctx orelse {
        dst.* = fresh;
        return;
    };
    const old: *MapStrArrBox = @ptrCast(@alignCast(old_ctx));
    const new: *MapStrArrBox = @ptrCast(@alignCast(fresh.ctx.?));
    std.mem.swap(MapStrArrBox, old, new);
    _ = mlx_map_string_to_array_free(fresh);
}

fn setMapStrStr(dst: *mlx_map_string_to_string, fresh: mlx_map_string_to_string) void {
    const old_ctx = dst.ctx orelse {
        dst.* = fresh;
        return;
    };
    const old: *MapStrStrBox = @ptrCast(@alignCast(old_ctx));
    const new: *MapStrStrBox = @ptrCast(@alignCast(fresh.ctx.?));
    std.mem.swap(MapStrStrBox, old, new);
    _ = mlx_map_string_to_string_free(fresh);
}

/// Stock refuses a JSON header length of 0 or of 100000000 bytes and more.
const MLX_SAFETENSORS_MAX_HEADER_BYTES: u64 = 100_000_000 - 1;

/// Stock MLX's Safetensors dtypes (`dtype_from_safetensor_str`): F8_E4M3 and F8_E8M0 load as
/// uint8; F8_E5M2 and F64 are refused. Stock also takes C64, which Quicksilver cannot store
/// (no complex64), so the format owner refuses it as an unknown tag.
fn mlxDTypeFromSafetensors(tag: qf.DTypeTag) ?mlx_dtype {
    return switch (tag) {
        .bool_ => .bool_,
        .uint8, .f8_e4m3, .f8_e8m0 => .uint8,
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
        .f8_e5m2, .float64 => null,
    };
}

fn loadSafetensorsImpl(file: [*:0]const u8, arrays: mlx_map_string_to_array, meta: mlx_map_string_to_string) !void {
    const alloc = std.heap.c_allocator;
    const mapping = try LoadMapping.mapFile(file);
    // The loader's reference; every array that views the mapping holds its own.
    defer mapping.release();
    const bytes = mapping.file.data;
    // Framing, JSON, dtype tags, shapes, data_offsets and `__metadata__` are the format owner's.
    var header = try qf.safetensors_meta.parseHeaderMax(alloc, bytes, MLX_SAFETENSORS_MAX_HEADER_BYTES);
    defer header.deinit();
    const base = std.math.cast(usize, header.data_base_offset) orelse return error.InvalidHeader;

    var mit = header.metadata.iterator();
    while (mit.next()) |kv| {
        const k = try alloc.dupeSentinel(u8, kv.key_ptr.*, 0);
        defer alloc.free(k);
        const v = try alloc.dupeSentinel(u8, kv.value_ptr.*, 0);
        defer alloc.free(v);
        if (mlx_map_string_to_string_insert(meta, k.ptr, v.ptr) != 0) return error.OutOfMemory;
    }

    for (header.tensors) |t| {
        const dt = mlxDTypeFromSafetensors(t.dtype) orelse return error.UnsupportedDType;
        if (t.shape.len > ext.types.MAX_DIMS) return error.TooManyDims;
        var dims: [ext.types.MAX_DIMS]c_int = @splat(0);
        for (t.shape, 0..) |d, i| dims[i] = std.math.cast(c_int, d) orelse return error.InvalidShape;
        // parseHeaderMax checked start <= end <= payload length, so the payload is in the file.
        const start = std.math.cast(usize, t.data_start) orelse return error.InvalidShape;
        const nbytes = std.math.cast(usize, t.byteLen()) orelse return error.InvalidShape;
        const arr = try mapping.array(base + start, nbytes, &dims, t.shape.len, dt);
        defer _ = mlx_array_free(arr);
        const name = try alloc.dupeSentinel(u8, t.name, 0);
        defer alloc.free(name);
        if (mlx_map_string_to_array_insert(arrays, name.ptr, arr) != 0) return error.OutOfMemory;
    }
}

pub fn mlx_load_safetensors(res_0: *mlx_map_string_to_array, res_1: *mlx_map_string_to_string, file: [*:0]const u8, _: mlx_stream) callconv(.c) c_int {
    const arrays = mlx_map_string_to_array_new();
    if (arrays.ctx == null) return failErr("mlx_load_safetensors: out of memory");
    const meta = mlx_map_string_to_string_new();
    if (meta.ctx == null) {
        _ = mlx_map_string_to_array_free(arrays);
        return failErr("mlx_load_safetensors: out of memory");
    }
    loadSafetensorsImpl(file, arrays, meta) catch |err| {
        _ = mlx_map_string_to_array_free(arrays);
        _ = mlx_map_string_to_string_free(meta);
        return failWithError("mlx_load_safetensors", err);
    };
    setMapStrArr(res_0, arrays);
    setMapStrStr(res_1, meta);
    return 0;
}

const NpyHeader = struct {
    dtype: mlx_dtype,
    big_endian: bool,
    fortran_order: bool,
    ndim: usize = 0,
    dims: [ext.types.MAX_DIMS]c_int = @splat(0),
    count: usize = 1,
    data_offset: usize,
};

/// Stock `dtype_from_array_protocol` on the last two characters of the descr: `V2` is bfloat16,
/// otherwise a kind letter and a byte size. float64 and complex64 parse here and are refused by
/// the loader, which cannot store them.
fn npyDType(kind: u8, size_char: u8) ?mlx_dtype {
    if (kind == 'V' and size_char == '2') return .bfloat16;
    const size = size_char -% '0';
    return switch (kind) {
        'b' => if (size == 1) .bool_ else null,
        'i' => switch (size) {
            1 => .int8,
            2 => .int16,
            4 => .int32,
            8 => .int64,
            else => null,
        },
        'u' => switch (size) {
            1 => .uint8,
            2 => .uint16,
            4 => .uint32,
            8 => .uint64,
            else => null,
        },
        'f' => switch (size) {
            2 => .float16,
            4 => .float32,
            8 => .float64,
            else => null,
        },
        'c' => if (size == 8) .complex64 else null,
        else => null,
    };
}

/// `std::stoi(text, &pos)`: optional C-locale white space, an optional sign and at least one
/// decimal digit; a value outside `int` is refused. Returns the value and the end of the digits.
fn stoiPrefix(text: []const u8) !struct { value: c_int, end: usize } {
    var i: usize = 0;
    while (i < text.len and std.mem.indexOfScalar(u8, " \t\n\x0b\x0c\r", text[i]) != null) i += 1;
    var negative = false;
    if (i < text.len and (text[i] == '+' or text[i] == '-')) {
        negative = text[i] == '-';
        i += 1;
    }
    const digits_start = i;
    var magnitude: i64 = 0;
    while (i < text.len and std.ascii.isDigit(text[i])) : (i += 1) {
        magnitude = std.math.mul(i64, magnitude, 10) catch return error.NpyDimOutOfRange;
        magnitude = std.math.add(i64, magnitude, text[i] - '0') catch return error.NpyDimOutOfRange;
    }
    if (i == digits_start) return error.InvalidNpyShape;
    const value = if (negative) -magnitude else magnitude;
    return .{ .value = std.math.cast(c_int, value) orelse return error.NpyDimOutOfRange, .end = i };
}

/// Stock MLX's `.npy` header reader (mlx/io/load.cpp `load`), check for check: magic, version 1
/// or 2, a u16 or u32 header length in host byte order, the descr at header[11..14] ('>' first
/// means big-endian), fortran_order from header[34], and the shape between the last '(' and the
/// last ')', read as `stoi` values each followed by two skipped characters.
fn parseNpyHeader(bytes: []const u8) !NpyHeader {
    if (bytes.len < 8 or !std.mem.eql(u8, bytes[0..6], "\x93NUMPY")) return error.InvalidNpyMagic;
    const version = bytes[6];
    if (version != 1 and version != 2) return error.UnsupportedNpyVersion;
    const len_size: usize = if (version == 1) 2 else 4;
    if (bytes.len < 8 + len_size) return error.TruncatedNpyHeader;
    const host = builtin.cpu.arch.endian();
    const header_len: usize = if (version == 1) std.mem.readInt(u16, bytes[8..10], host) else std.mem.readInt(u32, bytes[8..12], host);
    const header_start = 8 + len_size;
    if (bytes.len - header_start < header_len) return error.TruncatedNpyHeader;
    const header = bytes[header_start..][0..header_len];
    // header.at(34) throws on a shorter header.
    if (header.len < 35) return error.InvalidNpyHeader;
    const descr = header[11..14];
    var out: NpyHeader = .{
        .dtype = npyDType(descr[1], descr[2]) orelse return error.UnsupportedNpyDType,
        .big_endian = descr[0] == '>',
        .fortran_order = header[34] == 'T',
        .data_offset = header_start + header_len,
    };

    const first = if (std.mem.lastIndexOfScalar(u8, header, '(')) |p| p + 1 else 0;
    // substr(first, close - first): a missing ')' or one before the '(' leaves the rest of the header.
    var shape_text: []const u8 = header[first..];
    if (std.mem.lastIndexOfScalar(u8, header, ')')) |close| {
        if (close >= first) shape_text = header[first..close];
    }
    const max_count = std.math.maxInt(usize) / mlx_dtype_size(out.dtype);
    while (shape_text.len > 0) {
        const dim = try stoiPrefix(shape_text);
        if (dim.value < 0) return error.NegativeNpyDim;
        const d: usize = @intCast(dim.value);
        if (d != 0 and out.count > max_count / d) return error.NpyShapeTooLarge;
        out.count *= d;
        if (out.ndim == ext.types.MAX_DIMS) return error.TooManyDims;
        out.dims[out.ndim] = dim.value;
        out.ndim += 1;
        if (dim.end + 2 <= shape_text.len) {
            shape_text = shape_text[dim.end + 2 ..];
        } else {
            const rest = shape_text[dim.end..];
            if (rest.len != 0 and !std.mem.eql(u8, rest, " ") and !std.mem.eql(u8, rest, ",")) return error.InvalidNpyShape;
            shape_text = "";
        }
    }
    return out;
}

fn loadNpyImpl(file: [*:0]const u8, s: mlx_stream) !mlx_array {
    const mapping = try LoadMapping.mapFile(file);
    // The loader's reference; the array holds its own when it views the mapping.
    defer mapping.release();
    const bytes = mapping.file.data;
    const hdr = try parseNpyHeader(bytes);
    if (hdr.dtype == .float64) {
        if (!isCpuStream(s)) return error.Float64OnGpu;
        const nbytes = hdr.count * 8;
        if (bytes.len - hdr.data_offset < nbytes) return error.TruncatedNpyData;
        var dims = hdr.dims;
        if (hdr.fortran_order) std.mem.reverse(c_int, dims[0..hdr.ndim]);
        const box = try allocHostF64Box(dims[0..hdr.ndim]);
        if (nbytes > 0) {
            const dst = box.hostPtrAfterEnsure().?[0..nbytes];
            @memcpy(dst, bytes[hdr.data_offset..][0..nbytes]);
            if (hdr.big_endian != (builtin.cpu.arch.endian() == .big)) {
                var off: usize = 0;
                while (off < dst.len) : (off += 8) std.mem.reverse(u8, dst[off..][0..8]);
            }
        }
        const arr = arrFromLogical(box);
        if (!hdr.fortran_order) return arr;
        defer _ = mlx_array_free(arr);
        var out = mlx_array_new();
        if (mlx_transpose(&out, arr, s) != 0) {
            _ = mlx_array_free(out);
            return error.TransposeFailed;
        }
        return out;
    }
    // complex64 parses in stock; Quicksilver cannot store it.
    const dt = toQsDType(hdr.dtype) catch return error.UnsupportedDType;
    const item = dt.byteSize();
    const nbytes = hdr.count * item;
    // Stock refuses missing data bytes only when the array is evaluated.
    if (bytes.len - hdr.data_offset < nbytes) return error.TruncatedNpyData;

    var dims = hdr.dims;
    if (hdr.fortran_order) std.mem.reverse(c_int, dims[0..hdr.ndim]);

    // Data in the other byte order is the one load that must copy: it is swapped into new bytes.
    const arr = if (hdr.big_endian != (builtin.cpu.arch.endian() == .big) and item > 1) swap: {
        const buf = try std.heap.c_allocator.dupe(u8, bytes[hdr.data_offset..][0..nbytes]);
        defer std.heap.c_allocator.free(buf);
        var off: usize = 0;
        while (off < buf.len) : (off += item) std.mem.reverse(u8, buf[off..][0..item]);
        const copy = mlx_array_new_data(@ptrCast(buf.ptr), &dims, @intCast(hdr.ndim), hdr.dtype);
        if (copy.ctx == null) return error.ArrayCreateFailed;
        break :swap copy;
    } else try mapping.array(hdr.data_offset, nbytes, &dims, hdr.ndim, hdr.dtype);
    if (!hdr.fortran_order) return arr;
    defer _ = mlx_array_free(arr);
    var out = mlx_array_new();
    if (mlx_transpose(&out, arr, .{}) != 0) {
        _ = mlx_array_free(out);
        return error.TransposeFailed;
    }
    return out;
}

pub fn mlx_load(res: *mlx_array, file: [*:0]const u8, s: mlx_stream) callconv(.c) c_int {
    const arr = loadNpyImpl(file, s) catch |err| {
        if (err == error.Float64OnGpu) return failErr("[load] float64 is not supported on the GPU");
        return failWithError("mlx_load", err);
    };
    return replaceArray(res, arr);
}

// ── Internal Metal Param Structs (exact 8-byte alignment matching `qs_elem_ops.metal`) ─

const QsUnaryParams = extern struct {
    total: u32,
    ndim: u32,
    op: u32,
    is_contig: u32,
    aux_f: f32 = 0,
    aux_i: i32 = 0,
    shape: [8]i32 = @splat(0),
    strides: [8]i64 = @splat(0),
};

const QsWhereParams = extern struct {
    total: u32,
    ndim: u32,
    is_contig: u32,
    _pad: u32 = 0,
    shape: [8]i32 = @splat(0),
    c_strides: [8]i64 = @splat(0),
    a_strides: [8]i64 = @splat(0),
    b_strides: [8]i64 = @splat(0),
};

const QsPadParams = extern struct {
    total: u32,
    ndim: u32,
    mode: u32 = 0,
    _pad: u32 = 0,
    pad_bits: u64 = 0,
    out_shape: [8]i32 = @splat(0),
    in_shape: [8]i32 = @splat(0),
    low_pad: [8]i32 = @splat(0),
    in_strides: [8]i64 = @splat(0),
};

const QsDynSliceUpdateParams = extern struct {
    total: u32,
    ndim: u32,
    upd_shape: [8]i32 = @splat(0),
    out_shape: [8]i32 = @splat(0),
    axes_map: [8]i32 = @splat(-1),
    upd_strides: [8]i64 = @splat(0),
    out_strides: [8]i64 = @splat(0),
};

const QsTileGeneralParams = extern struct {
    total: u32,
    ndim: u32,
    out_shape: [8]i32 = @splat(0),
    in_shape: [8]i32 = @splat(0),
    in_strides: [8]i64 = @splat(0),
};

const QsTileVec16Params = extern struct {
    out_inner_v4: u32,
    outer_rows: u32,
    outer_ndim: u32,
    in_inner_v4: u32,
    out_shape: [8]i32 = @splat(0),
    in_shape: [8]i32 = @splat(0),
    in_strides_v4: [8]i64 = @splat(0),
};

const QsCumParams = extern struct {
    outer: u32,
    axis_len: u32,
    inner: u32,
    flags: u32,
};

const QsTakeAxisParams = extern struct {
    total: u32,
    outer: u32,
    axis_len: u32,
    idx_len: u32,
    inner: u32,
    idx_is_u32: u32,
};

/// `QsGatherParams` in `qs_elem_index_sort_quant.qk.hpp`.
const QsGatherParams = extern struct {
    src_strides: [ext.types.MAX_DIMS]i64 = @splat(0),
    idx_strides: [ext.types.MAX_DIMS * ext.types.MAX_DIMS]i64 = @splat(0),
    ax_stride: [ext.types.MAX_DIMS]i64 = @splat(0),
    b_dims: [ext.types.MAX_DIMS]i32 = @splat(1),
    slice_sizes: [ext.types.MAX_DIMS]i32 = @splat(1),
    ax_size: [ext.types.MAX_DIMS]i32 = @splat(0),
    idx_kind: [ext.types.MAX_DIMS]u32 = @splat(0),
    n_idx: i32,
    b_nd: i32,
    nd: i32,
    slice_total: u32,
    batch_total: u32,
    _pad0: u32 = 0,
};

const QsAlongAxisParams = extern struct {
    outer: u32,
    src_axis: u32,
    idx_axis: u32,
    inner: u32,
    idx_is_u32: u32,
    val_is_scalar: u32,
};

const QsRandomParams = extern struct {
    total: u32,
    mode: u32,
    dt: u32,
    flags: u32,
    loc: f32 = 0,
    scale: f32 = 1,
};

const QsCatParams = extern struct {
    outer: u32,
    axis_len: u32,
    inner: u32,
    is_bf16: u32,
};

const QsRopeParams = extern struct {
    B: u32,
    H: u32,
    S: u32,
    D: u32,
    dims: u32,
    traditional: u32,
    has_freqs: u32,
    is_dynamic: u32,
    offset: i32,
    base: f32,
    scale: f32,
    offset_stride_b: u32 = 0,
    sb: i64,
    sh: i64,
    ss: i64,
    sd: i64,
};

const QsMaskedSdpaParams = extern struct {
    B: u32,
    HQ: u32,
    HKV: u32,
    SQ: u32,
    SK: u32,
    D: u32,
    mask_kind: u32,
    has_sinks: u32,
    scale: f32,
    causal_offset: u32,
    n_splits: u32 = 0,
    window_size: u32 = 0,
    k_sb: i64,
    k_sh: i64,
    k_ss: i64,
    v_sb: i64,
    v_sh: i64,
    v_ss: i64,
    m_sb: i64,
    m_sh: i64,
    m_sq: i64,
    m_sk: i64,
};

// ── Internal Tensor Utilities (Contiguous Copy, Cast, Broadcast, Axis) ───────

fn normAxis(axis: c_int, ndim: usize) ?usize {
    if (ndim == 0) return null;
    const nd_i: c_int = @intCast(ndim);
    const norm = if (axis < 0) axis + nd_i else axis;
    if (norm < 0 or norm >= nd_i) return null;
    return @intCast(norm);
}

fn encodeTensorCopy(ctx: *root.Context, enc: *ext.Encoder, src_t: ext.Tensor, dst_t: ext.Tensor) ext.Error!void {
    const total = src_t.elemCount();
    if (total == 0) return;

    const ctype: stock_copy.CopyType = if (src_t.isRowContiguous() and dst_t.isRowContiguous())
        .Vector
    else if (dst_t.isRowContiguous())
        .General
    else
        .GeneralGeneral;
    const nd: usize = src_t.ndim;
    const plan = try stock_copy.planCopy(
        src_t.dtype,
        dst_t.dtype,
        src_t.shape[0..nd],
        src_t.strides[0..nd],
        dst_t.strides[0..nd],
        total,
        dst_t.elemCount(),
        ctype,
        false,
    );
    return stock_copy.encodeCopyInplace(ctx, enc, src_t, dst_t, &plan);
}

fn copyBoxContiguous(src: *ArrayBox) ext.Error!*ArrayBox {
    _ = toQsDType(src.logical_dtype) catch return ext.Error.InvalidDType;
    const total = src.meta().elemCount();
    if (total == 0) return allocOutputBox(src.meta().shapeSlice(), src.meta().dtype);

    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, st: ext.Tensor) ext.Error!void {
            return encodeTensorCopy(ctx, enc, st, outs[0].outputTensor());
        }
    };
    return encodeOpAlloc1(&.{src}, .{ .dims = src.meta().shapeSlice(), .dt = src.meta().dtype }, Runner.run, .{(try src.gpuTensor())});
}

fn ensureContiguousBox(src: *ArrayBox) ext.Error!*ArrayBox {
    if (src.meta().isRowContiguous()) {
        src.retain();
        return src;
    }
    return copyBoxContiguous(src);
}

fn copyLogicalContiguous(src: *LogicalBox) ext.Error!*LogicalBox {
    if (src.meta().dtype == .float64) return copyHostF64Contiguous(src);
    const dev = src.asDevice("copy") orelse return ext.Error.InvalidDType;
    return (try copyBoxContiguous(dev)).toLogical();
}

fn ensureContiguousLogical(src: *LogicalBox) ext.Error!*LogicalBox {
    if (src.meta().flags.row_contiguous) {
        src.retain();
        return src;
    }
    return copyLogicalContiguous(src);
}

var g_cast_any_dispatches_for_test: std.atomic.Value(u64) = .init(0);
var g_cast_box_dispatches_for_test: std.atomic.Value(u64) = .init(0);

pub fn castAnyDispatchCountForTest() u64 {
    comptime {
        if (!@import("builtin").is_test) @compileError("castAnyDispatchCountForTest is test-only");
    }
    return g_cast_any_dispatches_for_test.load(.monotonic);
}

pub fn castBoxDispatchCountForTest() u64 {
    comptime {
        if (!@import("builtin").is_test) @compileError("castBoxDispatchCountForTest is test-only");
    }
    return g_cast_box_dispatches_for_test.load(.monotonic);
}

fn castBox(src: *ArrayBox, target_dt: ext.DType) ext.Error!*ArrayBox {
    _ = toQsDType(src.logical_dtype) catch return ext.Error.InvalidDType;
    if (src.meta().dtype == target_dt) {
        src.retain();
        return src;
    }
    const total = src.meta().elemCount();
    if (total == 0) return allocOutputBox(src.meta().shapeSlice(), target_dt);

    const nd: usize = src.meta().ndim;
    const dst_tmp = try ext.Tensor.initContiguous(null, 0, null, src.meta().shapeSlice(), target_dt);
    const ctype: stock_copy.CopyType = if (src.meta().isRowContiguous()) .Vector else .General;
    const plan = try stock_copy.planCopy(
        src.meta().dtype,
        target_dt,
        src.meta().shape[0..nd],
        src.meta().strides[0..nd],
        dst_tmp.strides[0..nd],
        total,
        total,
        ctype,
        false,
    );
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, st: ext.Tensor, pl: stock_copy.CopyPlan) ext.Error!void {
            if (comptime @import("builtin").is_test) {
                _ = g_cast_box_dispatches_for_test.fetchAdd(1, .monotonic);
                _ = g_cast_any_dispatches_for_test.fetchAdd(1, .monotonic);
            }
            return stock_copy.encodeCopyInplace(ctx, enc, st, outs[0].outputTensor(), &pl);
        }
    };
    return encodeOpAlloc1(&.{src}, .{ .dims = src.meta().shapeSlice(), .dt = target_dt }, Runner.run, .{ (try src.gpuTensor()), plan });
}

const BcastInfo2 = struct {
    ndim: usize,
    shape: [ext.types.MAX_DIMS]i32 = @splat(0),
    a_strides: [ext.types.MAX_DIMS]i64 = @splat(0),
    b_strides: [ext.types.MAX_DIMS]i64 = @splat(0),
    is_contig: bool = false,
};

fn computeBroadcast2(a: TensorLayout, b: TensorLayout) ext.Error!BcastInfo2 {
    const out_nd: usize = @max(@as(usize, a.ndim), @as(usize, b.ndim));
    if (out_nd > ext.types.MAX_DIMS) return ext.Error.InvalidShape;
    var info: BcastInfo2 = .{ .ndim = out_nd };
    for (0..out_nd) |i| {
        const has_a = (i + a.ndim >= out_nd);
        const has_b = (i + b.ndim >= out_nd);
        const da: i32 = if (has_a) a.shape[i + a.ndim - out_nd] else 1;
        const db: i32 = if (has_b) b.shape[i + b.ndim - out_nd] else 1;
        if (da == db) {
            info.shape[i] = da;
            info.a_strides[i] = if (has_a) a.strides[i + a.ndim - out_nd] else 0;
            info.b_strides[i] = if (has_b) b.strides[i + b.ndim - out_nd] else 0;
        } else if (da == 1) {
            info.shape[i] = db;
            info.a_strides[i] = 0;
            info.b_strides[i] = if (has_b) b.strides[i + b.ndim - out_nd] else 0;
        } else if (db == 1) {
            info.shape[i] = da;
            info.a_strides[i] = if (has_a) a.strides[i + a.ndim - out_nd] else 0;
            info.b_strides[i] = 0;
        } else {
            return ext.Error.InvalidShape;
        }
    }
    info.is_contig = (a.ndim == out_nd and b.ndim == out_nd and a.isRowContiguous() and b.isRowContiguous() and
        std.mem.eql(i32, a.shape[0..a.ndim], info.shape[0..out_nd]) and
        std.mem.eql(i32, b.shape[0..b.ndim], info.shape[0..out_nd]));
    return info;
}

fn tryReshapeLayout(in: TensorLayout, new_dims: []const i32) ?TensorLayout {
    if (new_dims.len > ext.types.MAX_DIMS) return null;
    var new_total: usize = 1;
    for (new_dims) |d| {
        if (d < 0) return null;
        new_total = std.math.mul(usize, new_total, @intCast(d)) catch return null;
    }
    if (new_total != in.elemCount()) return null;

    var out_strides: [ext.types.MAX_DIMS]i64 = @splat(0);
    if (in.flags.row_contiguous or new_total == 0) {
        var st: i64 = 1;
        var i = new_dims.len;
        while (i > 0) {
            i -= 1;
            out_strides[i] = st;
            st *= new_dims[i];
        }
        return reshapeViewLayout(in, new_dims, out_strides[0..new_dims.len]);
    }
    if (in.ndim == 0) {
        return reshapeViewLayout(in, new_dims, out_strides[0..new_dims.len]);
    }

    var b_shape: [ext.types.MAX_DIMS]i64 = @splat(0);
    var b_stride: [ext.types.MAX_DIMS]i64 = @splat(0);
    var nb: usize = 0;
    for (0..in.ndim) |i| {
        const dim: i64 = in.shape[i];
        if (dim == 1) continue;
        const st: i64 = in.strides[i];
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

    var bi: usize = 0;
    var rem: i64 = b_shape[0];
    for (new_dims, 0..) |nd_i32, j| {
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
    return reshapeViewLayout(in, new_dims, out_strides[0..new_dims.len]);
}

// ── Shape, View & Movement Ops ───────────────────────────────────────────────

pub fn mlx_reshape(res: *mlx_array, a: mlx_array, shape: ?[*]const c_int, shape_num: usize, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_reshape", a) orelse return -1;
    if (src.isEmpty() or shape_num > ext.types.MAX_DIMS) return -1;
    if (src.meta().dtype == .complex64) return failErr("[reshape] complex64 is not supported");
    if (src.meta().dtype == .float64 and !isCpuStream(s)) return failErr("[reshape] float64 is not supported on the GPU");
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    var infer_idx: ?usize = null;
    var prod: usize = 1;
    if (shape_num > 0) {
        const sp = shape orelse return -1;
        for (0..shape_num) |i| {
            if (sp[i] == -1) {
                if (infer_idx != null) return -1;
                infer_idx = i;
            } else if (sp[i] < 0) {
                return -1;
            } else {
                dims[i] = @intCast(sp[i]);
                prod = std.math.mul(usize, prod, @intCast(sp[i])) catch return -1;
            }
        }
    }
    if (infer_idx) |ii| {
        const total = src.meta().elemCount();
        if (prod == 0 or (total % prod) != 0) return -1;
        dims[ii] = std.math.cast(i32, total / prod) orelse return -1;
    } else if (prod != src.meta().elemCount()) {
        return -1;
    }

    if (tryReshapeLayout(src.layout(), dims[0..shape_num])) |reshaped| {
        const view = makeLogicalView(src, reshaped) catch return -1;
        assignLogicalResult(res, view);
        return 0;
    }

    const base_box = ensureContiguousLogical(src) catch return -1;
    defer base_box.release();
    const reshaped = tryReshapeLayout(base_box.layout(), dims[0..shape_num]) orelse return -1;
    const view = makeLogicalView(base_box, reshaped) catch return -1;
    assignLogicalResult(res, view);
    return 0;
}

pub fn mlx_transpose_axes(res: *mlx_array, a: mlx_array, axes: ?[*]const c_int, axes_num: usize, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_transpose_axes", a) orelse return -1;
    if (src.isEmpty() or axes_num != src.meta().ndim) return -1;
    if (src.meta().dtype == .complex64) return failErr("[transpose] complex64 is not supported");
    if (src.meta().dtype == .float64 and !isCpuStream(s)) return failErr("[transpose] float64 is not supported on the GPU");
    var out_shape: [ext.types.MAX_DIMS]i32 = @splat(0);
    var out_strides: [ext.types.MAX_DIMS]i64 = @splat(0);
    var seen: [ext.types.MAX_DIMS]bool = @splat(false);
    if (axes_num > 0) {
        const ap = axes orelse return -1;
        for (0..axes_num) |i| {
            const ax = normAxis(ap[i], axes_num) orelse return -1;
            if (seen[ax]) return -1;
            seen[ax] = true;
            out_shape[i] = src.meta().shape[ax];
            out_strides[i] = src.meta().strides[ax];
        }
    }
    const new_layout = transposeLayout(src.layout(), out_shape[0..axes_num], out_strides[0..axes_num]);
    const view = makeLogicalView(src, new_layout) catch return -1;
    assignLogicalResult(res, view);
    return 0;
}

pub fn mlx_transpose(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_transpose", a) orelse return -1;
    if (src.isEmpty()) return -1;
    const nd = src.meta().ndim;
    var axes: [ext.types.MAX_DIMS]c_int = @splat(0);
    for (0..nd) |i| axes[i] = @intCast(nd - 1 - i);
    return mlx_transpose_axes(res, a, &axes, nd, s);
}

pub fn mlx_swapaxes(res: *mlx_array, a: mlx_array, axis1: c_int, axis2: c_int, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_swapaxes", a) orelse return -1;
    if (src.isEmpty()) return -1;
    const nd = src.meta().ndim;
    const a1 = normAxis(axis1, nd) orelse return -1;
    const a2 = normAxis(axis2, nd) orelse return -1;
    var axes: [ext.types.MAX_DIMS]c_int = @splat(0);
    for (0..nd) |i| axes[i] = @intCast(i);
    const tmp = axes[a1];
    axes[a1] = axes[a2];
    axes[a2] = tmp;
    return mlx_transpose_axes(res, a, &axes, nd, s);
}

/// mlx/ops.cpp `moveaxis`: both axes in [-ndim, ndim) (a 0-d array always refuses); equal axes
/// return the input itself, otherwise the transpose view with `source` moved to `destination`.
pub fn mlx_moveaxis(res: *mlx_array, a: mlx_array, source: c_int, destination: c_int, s: mlx_stream) callconv(.c) c_int {
    if (a.ctx == null) return failErr("[moveaxis] expected a non-empty mlx_array");
    const src = logicalBoxFromArr("mlx_moveaxis", a) orelse return -1;
    if (src.isEmpty()) return failErr("[moveaxis] expected a non-empty mlx_array");
    const nd = src.meta().ndim;
    const from = normAxis(source, nd) orelse return failErr("[moveaxis] Invalid source axis");
    const to = normAxis(destination, nd) orelse return failErr("[moveaxis] Invalid destination axis");
    if (from == to) return mlx_array_set(res, a);
    var axes: [ext.types.MAX_DIMS]c_int = @splat(0);
    var next: usize = 0;
    for (0..nd) |i| {
        if (i == to) {
            axes[i] = @intCast(from);
            continue;
        }
        if (next == from) next += 1;
        axes[i] = @intCast(next);
        next += 1;
    }
    return mlx_transpose_axes(res, a, &axes, nd, s);
}

/// The owner of expand_dims. As stock does, each axis is normalized against the result's rank,
/// the axes must name distinct positions, and each new axis is a size-1 view axis of stride 1.
pub fn mlx_expand_dims_axes(res: *mlx_array, a: mlx_array, axes: ?[*]const c_int, axes_num: usize, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_expand_dims_axes", a) orelse return -1;
    if (src.isEmpty()) return -1;
    if (src.meta().dtype == .complex64) return failErr("[expand_dims] complex64 is not supported");
    if (src.meta().dtype == .float64 and !isCpuStream(s)) return failErr("[expand_dims] float64 is not supported on the GPU");
    const in_nd: usize = src.meta().ndim;
    if (axes_num > ext.types.MAX_DIMS - in_nd) return failErr("[expand_dims] the result has more dimensions than Quicksilver stores");
    const out_nd: usize = in_nd + axes_num;
    var inserted: [ext.types.MAX_DIMS]bool = @splat(false);
    if (axes_num > 0) {
        const ap = axes orelse return -1;
        for (ap[0..axes_num]) |axis| {
            const ax = normAxis(axis, out_nd) orelse return failErr("[expand_dims] axis out of bounds for the result's rank");
            if (inserted[ax]) return failErr("[expand_dims] received duplicate axes");
            inserted[ax] = true;
        }
    }
    var new_layout = src.layout();
    new_layout.ndim = @intCast(out_nd);
    new_layout.shape = @splat(0);
    new_layout.strides = @splat(0);
    var si: usize = 0;
    for (0..out_nd) |i| {
        if (inserted[i]) {
            new_layout.shape[i] = 1;
            new_layout.strides[i] = 1;
        } else {
            new_layout.shape[i] = src.meta().shape[si];
            new_layout.strides[i] = src.meta().strides[si];
            si += 1;
        }
    }
    const view = makeLogicalView(src, new_layout) catch return -1;
    assignLogicalResult(res, view);
    return 0;
}

pub fn mlx_expand_dims(res: *mlx_array, a: mlx_array, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    return mlx_expand_dims_axes(res, a, &[_]c_int{axis}, 1, s);
}

/// The owner of squeeze. As stock does, each axis must be in range and of size 1, and no axis may
/// repeat; the view drops those axes and keeps the strides of the rest.
pub fn mlx_squeeze_axes(res: *mlx_array, a: mlx_array, axes: ?[*]const c_int, axes_num: usize, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_squeeze_axes", a) orelse return -1;
    if (src.isEmpty()) return -1;
    if (src.meta().dtype == .complex64) return failErr("[squeeze] complex64 is not supported");
    if (src.meta().dtype == .float64 and !isCpuStream(s)) return failErr("[squeeze] float64 is not supported on the GPU");
    const nd: usize = src.meta().ndim;
    var dropped: [ext.types.MAX_DIMS]bool = @splat(false);
    if (axes_num > 0) {
        const ap = axes orelse return -1;
        for (ap[0..axes_num]) |axis| {
            const ax = normAxis(axis, nd) orelse return failErr("[squeeze] axis out of bounds");
            if (src.meta().shape[ax] != 1) return failErr("[squeeze] cannot squeeze an axis whose size is not 1");
            if (dropped[ax]) return failErr("[squeeze] received duplicate axes");
            dropped[ax] = true;
        }
    }
    var new_layout = src.layout();
    new_layout.shape = @splat(0);
    new_layout.strides = @splat(0);
    var out_nd: usize = 0;
    for (0..nd) |i| {
        if (dropped[i]) continue;
        new_layout.shape[out_nd] = src.meta().shape[i];
        new_layout.strides[out_nd] = src.meta().strides[i];
        out_nd += 1;
    }
    new_layout.ndim = @intCast(out_nd);
    const view = makeLogicalView(src, new_layout) catch return -1;
    assignLogicalResult(res, view);
    return 0;
}

pub fn mlx_squeeze_axis(res: *mlx_array, a: mlx_array, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    return mlx_squeeze_axes(res, a, &[_]c_int{axis}, 1, s);
}

/// Squeezes every size-1 axis.
pub fn mlx_squeeze(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_squeeze", a) orelse return -1;
    var axes: [ext.types.MAX_DIMS]c_int = undefined;
    var n: usize = 0;
    for (src.meta().shapeSlice(), 0..) |d, i| {
        if (d != 1) continue;
        axes[n] = @intCast(i);
        n += 1;
    }
    return mlx_squeeze_axes(res, a, &axes, n, s);
}

/// The owner of broadcast views, with stock's layout: a target equal to the input's shape keeps
/// the input's strides; otherwise every new or size-1 input axis has stride 0 (also where the
/// target axis is 1), and an empty result has row-major strides.
pub fn mlx_broadcast_to(res: *mlx_array, a: mlx_array, shape: ?[*]const c_int, shape_num: usize, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_broadcast_to", a) orelse return -1;
    if (src.isEmpty()) return failErr("[broadcast_to] the array handle is empty");
    if (src.meta().dtype == .complex64) return failErr("[broadcast_to] complex64 is not supported");
    if (src.meta().dtype == .float64 and !isCpuStream(s)) return failErr("[broadcast_to] float64 is not supported on the GPU");
    if (shape_num > ext.types.MAX_DIMS) return failErr("[broadcast_to] the shape has more dimensions than Quicksilver stores");
    if (shape_num < src.meta().ndim) return failErr("[broadcast_to] cannot broadcast an array into a shape of fewer dimensions");
    var target_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    const lead = shape_num - src.meta().ndim;
    if (shape_num > 0) {
        const sp = shape orelse return failErr("[broadcast_to] the shape pointer is null");
        for (sp[0..shape_num], 0..) |target_d, i| {
            if (target_d < 0) return failErr("[broadcast_to] the shape has a negative dimension");
            target_dims[i] = target_d;
            if (i < lead) continue;
            const sd = src.meta().shape[i - lead];
            if (sd != target_d and sd != 1) return failErr("[broadcast_to] the array's shape cannot be broadcast into the shape");
        }
    }
    const new_layout = broadcastLayout(src.layout(), target_dims[0..shape_num]);
    const view = makeLogicalView(src, new_layout) catch return -1;
    assignLogicalResult(res, view);
    return 0;
}

/// Broadcasts every input to the inputs' common shape (computeBroadcast2's rule), each a view
/// from mlx_broadcast_to. No inputs give no outputs.
pub fn mlx_broadcast_arrays(res: *mlx_vector_array, inputs: mlx_vector_array, s: mlx_stream) callconv(.c) c_int {
    const vec: *VecArrayBox = @ptrCast(@alignCast(inputs.ctx orelse return failErr("[broadcast_arrays] the vector handle is empty")));
    const items = vec.items.items;
    var common: ?TensorLayout = null;
    for (items) |item| {
        const box = logicalBoxFromArr("mlx_broadcast_arrays", item) orelse return failErr("[broadcast_arrays] an input handle is empty");
        if (box.isEmpty()) return failErr("[broadcast_arrays] an input handle is empty");
        const acc = common orelse {
            common = box.layout();
            continue;
        };
        const info = computeBroadcast2(acc, box.layout()) catch return failErr("[broadcast_arrays] the shapes cannot be broadcast together");
        var next = acc;
        next.ndim = @intCast(info.ndim);
        next.shape = info.shape;
        common = next;
    }
    var dims: [ext.types.MAX_DIMS]c_int = @splat(0);
    var nd: usize = 0;
    if (common) |c| {
        nd = c.ndim;
        for (c.shape[0..nd], 0..) |d, i| dims[i] = d;
    }
    const out_vec = mlx_vector_array_new();
    if (out_vec.ctx == null) return -1;
    for (items) |item| {
        var view = mlx_array_new();
        defer _ = mlx_array_free(view);
        if (mlx_broadcast_to(&view, item, &dims, nd, s) != 0 or mlx_vector_array_append_value(out_vec, view) != 0) {
            _ = mlx_vector_array_free(out_vec);
            return -1;
        }
    }
    if (res.ctx != null) _ = mlx_vector_array_free(res.*);
    res.* = out_vec;
    return 0;
}

/// Stock's meshgrid (ops.cpp): reshapes each input to a 1-D axis in an N-D grid (swapping the
/// first two axes when indexing == "xy" and N > 1) and broadcasts when !sparse.
pub fn mlx_meshgrid(
    res: *mlx_vector_array,
    arrays: mlx_vector_array,
    sparse: bool,
    indexing: ?[*:0]const u8,
    s: mlx_stream,
) callconv(.c) c_int {
    const idx_ptr = indexing orelse return failErr("[meshgrid] indexing pointer is null");
    const idx_str = std.mem.span(idx_ptr);
    const is_xy = std.mem.eql(u8, idx_str, "xy");
    if (!is_xy and !std.mem.eql(u8, idx_str, "ij")) {
        return failErr("[meshgrid] Invalid indexing value. Valid values are 'xy' and 'ij'.");
    }
    const vec: *VecArrayBox = @ptrCast(@alignCast(arrays.ctx orelse return failErr("[meshgrid] the vector handle is empty")));
    const items = vec.items.items;
    const ndim = items.len;
    if (ndim > ext.types.MAX_DIMS) return failErr("[meshgrid] too many input arrays");

    const shaped_vec = mlx_vector_array_new();
    if (shaped_vec.ctx == null) return -1;
    if (ndim == 0) {
        if (res.ctx != null) _ = mlx_vector_array_free(res.*);
        res.* = shaped_vec;
        return 0;
    }

    for (items, 0..) |item, i| {
        const box = logicalBoxFromArr("mlx_meshgrid", item) orelse {
            _ = mlx_vector_array_free(shaped_vec);
            return -1;
        };
        if (box.isEmpty()) {
            _ = mlx_vector_array_free(shaped_vec);
            return failErr("[meshgrid] an input handle is empty");
        }
        if (box.meta().dtype == .complex64) {
            _ = mlx_vector_array_free(shaped_vec);
            return failErr("[meshgrid] complex64 is not supported");
        }
        if (box.meta().dtype == .float64 and !isCpuStream(s)) {
            _ = mlx_vector_array_free(shaped_vec);
            return failErr("[meshgrid] float64 is not supported on the GPU");
        }
        const elem_cnt = std.math.cast(c_int, box.meta().elemCount()) orelse {
            _ = mlx_vector_array_free(shaped_vec);
            return failErr("[meshgrid] input array size overflow");
        };
        var shp: [ext.types.MAX_DIMS]c_int = @splat(1);
        const target_ax: usize = if (is_xy and ndim > 1 and i == 0)
            1
        else if (is_xy and ndim > 1 and i == 1)
            0
        else
            i;
        shp[target_ax] = elem_cnt;
        var r = mlx_array_new();
        defer _ = mlx_array_free(r);
        if (mlx_reshape(&r, item, &shp, ndim, s) != 0 or mlx_vector_array_append_value(shaped_vec, r) != 0) {
            _ = mlx_vector_array_free(shaped_vec);
            return -1;
        }
    }

    if (sparse) {
        if (res.ctx != null) _ = mlx_vector_array_free(res.*);
        res.* = shaped_vec;
        return 0;
    }
    defer _ = mlx_vector_array_free(shaped_vec);
    return mlx_broadcast_arrays(res, shaped_vec, s);
}

fn sumRollShifts(shift: ?[*]const c_int, shift_num: usize) ?c_int {
    if (shift_num == 0) return 0;
    const sp = shift orelse return null;
    var total: i64 = 0;
    for (0..shift_num) |i| {
        total = std.math.add(i64, total, sp[i]) catch return null;
    }
    return std.math.cast(c_int, total);
}

/// Stock's roll (ops.cpp): circularly shifts elements along each axis in `axes` by the
/// corresponding entry in `shift` via two slices and concatenate.
pub fn mlx_roll_axes(
    res: *mlx_array,
    a: mlx_array,
    shift: ?[*]const c_int,
    shift_num: usize,
    axes: ?[*]const c_int,
    axes_num: usize,
    s: mlx_stream,
) callconv(.c) c_int {
    const src = deviceBoxFromArr("roll_axes", a) orelse return -1;
    if (src.storage == .empty) return failErr("[roll] the array handle is empty");
    if (axes_num == 0) return mlx_array_set(res, a);
    if (shift_num < axes_num) return failErr("[roll] At least one shift value per axis is required.");
    const ap = axes orelse return failErr("[roll] axes pointer is null");
    const sp = shift orelse return failErr("[roll] shift pointer is null");
    const nd: usize = src.meta().ndim;

    var cur = mlx_array_new();
    defer _ = mlx_array_free(cur);
    if (mlx_array_set(&cur, a) != 0) return -1;

    var base_stops: [ext.types.MAX_DIMS]c_int = @splat(0);
    for (0..nd) |d| base_stops[d] = @intCast(src.meta().shape[d]);
    const steps: [ext.types.MAX_DIMS]c_int = @splat(1);

    for (0..axes_num) |i| {
        const ax = normAxis(ap[i], nd) orelse return failErr("[roll] Invalid axis for array dimensions.");
        const size: i64 = src.meta().shape[ax];
        if (size == 0) continue;
        const sh64: i64 = sp[i];
        const split_index: i64 = if (sh64 < 0) @rem(-sh64, size) else size - @rem(sh64, size);
        if (split_index == 0 or split_index == size) continue;

        var starts: [ext.types.MAX_DIMS]c_int = @splat(0);
        var stops = base_stops;
        starts[ax] = @intCast(split_index);
        var tail = mlx_array_new();
        defer _ = mlx_array_free(tail);
        if (mlx_slice(&tail, cur, &starts, nd, &stops, nd, &steps, nd, s) != 0) return -1;

        starts[ax] = 0;
        stops[ax] = @intCast(split_index);
        var head = mlx_array_new();
        defer _ = mlx_array_free(head);
        if (mlx_slice(&head, cur, &starts, nd, &stops, nd, &steps, nd, s) != 0) return -1;

        const pair = [_]mlx_array{ tail, head };
        const vec = mlx_vector_array_new_data(&pair, 2);
        if (vec.ctx == null) return -1;
        defer _ = mlx_vector_array_free(vec);

        var next = mlx_array_new();
        if (mlx_concatenate_axis(&next, vec, @intCast(ax), s) != 0) {
            _ = mlx_array_free(next);
            return -1;
        }
        _ = mlx_array_free(cur);
        cur = next;
    }
    return mlx_array_set(res, cur);
}

pub fn mlx_roll_axis(
    res: *mlx_array,
    a: mlx_array,
    shift: ?[*]const c_int,
    shift_num: usize,
    axis: c_int,
    s: mlx_stream,
) callconv(.c) c_int {
    const total = sumRollShifts(shift, shift_num) orelse return failErr("[roll] invalid or overflowing shift");
    const shifts = [_]c_int{total};
    const axes = [_]c_int{axis};
    return mlx_roll_axes(res, a, &shifts, 1, &axes, 1, s);
}

pub fn mlx_roll(
    res: *mlx_array,
    a: mlx_array,
    shift: ?[*]const c_int,
    shift_num: usize,
    s: mlx_stream,
) callconv(.c) c_int {
    const src = deviceBoxFromArr("roll", a) orelse return -1;
    if (src.storage == .empty) return failErr("[roll] the array handle is empty");
    const total = sumRollShifts(shift, shift_num) orelse return failErr("[roll] invalid or overflowing shift");
    var orig_shape: [ext.types.MAX_DIMS]c_int = @splat(0);
    const orig_nd: usize = src.meta().ndim;
    for (0..orig_nd) |i| orig_shape[i] = @intCast(src.meta().shape[i]);

    var flat = mlx_array_new();
    defer _ = mlx_array_free(flat);
    if (mlx_flatten(&flat, a, 0, -1, s) != 0) return -1;

    const shifts = [_]c_int{total};
    const axes = [_]c_int{0};
    var rolled = mlx_array_new();
    defer _ = mlx_array_free(rolled);
    if (mlx_roll_axes(&rolled, flat, &shifts, 1, &axes, 1, s) != 0) return -1;
    return mlx_reshape(res, rolled, &orig_shape, orig_nd, s);
}

pub fn mlx_as_strided(
    res: *mlx_array,
    a: mlx_array,
    shape: ?[*]const c_int,
    shape_num: usize,
    strides: ?[*]const i64,
    strides_num: usize,
    offset: usize,
    s: mlx_stream,
) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_as_strided", a) orelse return -1;
    if (src.isEmpty() or shape_num > ext.types.MAX_DIMS or strides_num != shape_num) return -1;
    if (src.meta().dtype == .complex64) return failErr("[as_strided] complex64 is not supported");
    if (src.meta().dtype == .float64 and !isCpuStream(s)) return failErr("[as_strided] float64 is not supported on the GPU");
    const base_box = ensureContiguousLogical(src) catch return -1;
    defer base_box.release();
    const delta_bytes = std.math.mul(usize, offset, base_box.meta().byteSize()) catch return -1;
    var out_shape: [ext.types.MAX_DIMS]i32 = @splat(0);
    var out_strides: [ext.types.MAX_DIMS]i64 = @splat(0);
    if (shape_num > 0) {
        const sp = shape orelse return -1;
        const stp = strides orelse return -1;
        for (0..shape_num) |i| {
            out_shape[i] = @intCast(sp[i]);
            out_strides[i] = stp[i];
        }
    }
    const new_layout = asStridedViewLayout(base_box.layout(), out_shape[0..shape_num], out_strides[0..shape_num]);
    const view = makeLogicalViewWithOffset(base_box, new_layout, base_box.meta().dtype, delta_bytes) catch return -1;
    assignLogicalResult(res, view);
    return 0;
}

pub fn mlx_view(res: *mlx_array, a: mlx_array, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_view", a) orelse return -1;
    if (src.isEmpty()) return -1;
    if (src.meta().dtype == .complex64 or dtype == .complex64) return failErr("[view] complex64 is not supported");
    if (src.meta().dtype == .float64 or dtype == .float64) {
        if (!isCpuStream(s)) return failErr("[view] float64 is not supported on the GPU");
        const base_box = ensureContiguousLogical(src) catch return -1;
        defer base_box.release();
        base_box.ensureHostReadable() catch return -1;
        const old_bs = base_box.meta().byteSize();
        const new_bs = mlx_dtype_size(dtype);
        if (new_bs == 0) return -1;
        var dims = base_box.meta().shape;
        const nd = base_box.meta().ndim;
        if (nd == 0) {
            if (old_bs != new_bs) return failErr("[view] cannot reinterpret scalar of different byte size");
        } else {
            const last_bytes = @as(usize, @intCast(dims[nd - 1])) * old_bs;
            if ((last_bytes % new_bs) != 0) return failErr("[view] last dimension byte size is not divisible by target dtype size");
            dims[nd - 1] = @intCast(last_bytes / new_bs);
        }
        if (dtype == .float64) {
            const out = allocHostF64Box(dims[0..nd]) catch return -1;
            const nb = out.meta().nbytes();
            if (nb > 0) @memcpy(out.hostPtrAfterEnsure().?[0..nb], base_box.hostPtrAfterEnsure().?[0..nb]);
            assignLogicalResult(res, out);
            return 0;
        }
        const new_dt = toQsDType(dtype) catch return -1;
        const out = allocHostBox(dims[0..nd], new_dt) catch return -1;
        const nb = out.meta().nbytes();
        if (nb > 0) @memcpy(out.hostPtrAfterEnsure().?[0..nb], base_box.hostPtrAfterEnsure().?[0..nb]);
        assignResult(res, out);
        return 0;
    }
    const dev_src = src.asDevice("view") orelse return -1;
    const new_dt = toQsDType(dtype) catch return -1;
    const base_box = ensureContiguousBox(dev_src) catch return -1;
    defer base_box.release();
    const old_bs = base_box.meta().dtype.byteSize();
    const new_bs = new_dt.byteSize();
    var dims = base_box.meta().shape;
    const nd = base_box.meta().ndim;
    if (nd == 0) {
        if (old_bs != new_bs) return -1;
    } else {
        const last_bytes = @as(usize, @intCast(dims[nd - 1])) * old_bs;
        if ((last_bytes % new_bs) != 0) return -1;
        dims[nd - 1] = @intCast(last_bytes / new_bs);
    }
    const nt = base_box.viewBaseTensor().reinterpretDType(dims[0..nd], new_dt) catch return -1;
    const view = makeViewBox(base_box, nt) catch return -1;
    assignResult(res, view);
    return 0;
}

fn isColContiguousLayout(layout: TensorLayout) bool {
    if (layout.ndim == 0) return true;
    var expected: i64 = 1;
    for (0..layout.ndim) |d| {
        const dim: i64 = layout.shape[d];
        if (dim != 1 and layout.strides[d] != expected) return false;
        expected *= dim;
    }
    return true;
}

fn boxBufferBytes(box: *const LogicalBox) usize {
    const rb = box.rawConst().rootBoxConst();
    return switch (rb.storage) {
        .pooled_buf, .tiny_const, .arena_ref, .borrowed, .standalone_buf, .managed_payload, .lazy_init => rb.meta().nbytes(),
        .host_buf => |hb| hb.len,
        .empty, .view_of => 0,
    };
}

pub fn mlx_contiguous(res: *mlx_array, a: mlx_array, allow_col_major: bool, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_contiguous", a) orelse return -1;
    if (src.isEmpty()) return -1;
    if (src.meta().dtype == .complex64) return failErr("[contiguous] complex64 is not supported");
    if (src.meta().dtype == .float64 and !isCpuStream(s)) return failErr("[contiguous] float64 is not supported on the GPU");
    const extra_bytes: usize = 16384;
    const in_buf_len = boxBufferBytes(src);
    const out_nbytes = src.meta().nbytes();
    if (in_buf_len <= (out_nbytes +| extra_bytes) and
        (src.meta().flags.row_contiguous or (allow_col_major and (src.meta().flags.col_contiguous or isColContiguousLayout(src.layout())))))
    {
        return mlx_array_set(res, a);
    }
    const out = copyLogicalContiguous(src) catch return -1;
    assignLogicalResult(res, out);
    return 0;
}

pub fn mlx_copy(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_copy", a) orelse return -1;
    if (src.isEmpty()) return -1;
    if (src.meta().dtype == .complex64) return failErr("[copy] complex64 is not supported");
    if (src.meta().dtype == .float64) {
        if (!isCpuStream(s)) return failErr("[copy] float64 is not supported on the GPU");
        const out = copyHostF64PreserveLayout(src) catch return -1;
        assignLogicalResult(res, out);
        return 0;
    }
    const dev = src.asDevice("copy") orelse return -1;
    const out = copyBoxContiguous(dev) catch return -1;
    assignResult(res, out);
    return 0;
}

fn clampSliceIdx(idx: i64, dim: i64) i64 {
    var v = idx;
    if (v < 0) v += dim;
    return std.math.clamp(v, 0, dim);
}

pub fn mlx_slice(
    res: *mlx_array,
    a: mlx_array,
    start: ?[*]const c_int,
    start_num: usize,
    stop: ?[*]const c_int,
    stop_num: usize,
    strides: ?[*]const c_int,
    strides_num: usize,
    s: mlx_stream,
) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_slice", a) orelse return -1;
    if (src.isEmpty()) return -1;
    if (src.meta().dtype == .complex64) return failErr("[slice] complex64 is not supported");
    if (src.meta().dtype == .float64 and !isCpuStream(s)) return failErr("[slice] float64 is not supported on the GPU");
    const nd: usize = src.meta().ndim;
    if (start_num != nd or stop_num != nd or strides_num != nd) return -1;
    if (nd == 0) return mlx_array_set(res, a);
    const st_p = start orelse return -1;
    const sp_p = stop orelse return -1;
    const sr_p = strides orelse return -1;

    var out_shape: [ext.types.MAX_DIMS]i32 = @splat(0);
    var out_strides: [ext.types.MAX_DIMS]i64 = @splat(0);
    var elem_off: i64 = 0;
    var any_neg_step = false;
    var is_empty = false;
    for (0..nd) |d| {
        const dim: i64 = src.meta().shape[d];
        const step: i64 = sr_p[d];
        if (step == 0) return -1;
        if (step > 0) {
            const s0 = clampSliceIdx(st_p[d], dim);
            const s1 = clampSliceIdx(sp_p[d], dim);
            const len: i64 = if (s1 > s0) @divTrunc((s1 - s0) + step - 1, step) else 0;
            out_shape[d] = @intCast(len);
            out_strides[d] = src.meta().strides[d] * step;
            if (len == 0) {
                is_empty = true;
            } else {
                elem_off += s0 * src.meta().strides[d];
            }
        } else {
            any_neg_step = true;
            var s0: i64 = st_p[d];
            if (s0 < 0) s0 += dim;
            s0 = std.math.clamp(s0, -1, dim - 1);
            var s1: i64 = sp_p[d];
            if (s1 < 0) s1 += dim;
            s1 = std.math.clamp(s1, -1, dim - 1);
            const astep = -step;
            const len: i64 = if (s0 > s1) @divTrunc((s0 - s1) + astep - 1, astep) else 0;
            out_shape[d] = @intCast(len);
            out_strides[d] = src.meta().strides[d] * step;
            if (len == 0) {
                is_empty = true;
            } else {
                elem_off += s0 * src.meta().strides[d];
            }
        }
    }

    var byte_delta: usize = 0;
    if (!is_empty) {
        if (elem_off < 0) return -1;
        byte_delta = std.math.mul(usize, @as(usize, @intCast(elem_off)), src.meta().byteSize()) catch return -1;
    }

    const new_layout = sliceViewLayout(src.layout(), out_shape[0..nd], out_strides[0..nd]);
    const view = makeLogicalViewWithOffset(src, new_layout, src.meta().dtype, byte_delta) catch return -1;
    if (any_neg_step) {
        defer view.release();
        const mat = copyLogicalContiguous(view) catch return -1;
        assignLogicalResult(res, mat);
        return 0;
    }
    assignLogicalResult(res, view);
    return 0;
}

pub fn mlx_slice_update(
    res: *mlx_array,
    src_arr: mlx_array,
    update_arr: mlx_array,
    start: ?[*]const c_int,
    start_num: usize,
    stop: ?[*]const c_int,
    stop_num: usize,
    strides: ?[*]const c_int,
    strides_num: usize,
    s: mlx_stream,
) callconv(.c) c_int {
    // `a = slice_update(a, ...)`: assigning `res` ends the value `src_arr` holds, so its buffer can
    // take the update in place, as MLX donates it (SliceUpdate::eval).
    if (res.ctx != null and res.ctx == src_arr.ctx and
        sliceUpdateDonated(src_arr, update_arr, start, start_num, stop, stop_num, strides, strides_num, s)) return 0;
    const src = deviceBoxFromArr("slice_update", src_arr) orelse return -1;
    const upd_raw = deviceBoxFromArr("slice_update", update_arr) orelse return -1;
    if (src.storage == .empty or upd_raw.storage == .empty) return -1;
    const nd: usize = src.meta().ndim;
    if (start_num != nd or stop_num != nd or strides_num != nd or nd == 0) return -1;
    const st_p = start orelse return -1;
    const sp_p = stop orelse return -1;
    const sr_p = strides orelse return -1;

    var upd_owned: ?*ArrayBox = null;
    defer if (upd_owned) |u| u.release();
    const upd = if (upd_raw.meta().dtype == src.meta().dtype)
        upd_raw
    else blk: {
        const c = castBox(upd_raw, src.meta().dtype) catch return -1;
        upd_owned = c;
        break :blk c;
    };

    var slice_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    var starts_arr: [ext.types.MAX_DIMS]i64 = @splat(0);
    var steps_arr: [ext.types.MAX_DIMS]i64 = @splat(1);
    var total_elems: u64 = 1;
    var full_overwrite = true;
    for (0..nd) |d| {
        const dim: i64 = src.meta().shape[d];
        const step: i64 = sr_p[d];
        if (step == 0) {
            return -1;
        }
        var s0: i64 = undefined;
        var len: i64 = undefined;
        if (step > 0) {
            s0 = clampSliceIdx(st_p[d], dim);
            const s1 = clampSliceIdx(sp_p[d], dim);
            len = if (s1 > s0) @divTrunc((s1 - s0) + step - 1, step) else 0;
            if (step != 1 or s0 != 0 or len != dim) full_overwrite = false;
        } else {
            s0 = st_p[d];
            if (s0 < 0) s0 += dim;
            s0 = std.math.clamp(s0, -1, dim - 1);
            var s1: i64 = sp_p[d];
            if (s1 < 0) s1 += dim;
            s1 = std.math.clamp(s1, -1, dim - 1);
            const astep = -step;
            len = if (s0 > s1) @divTrunc((s0 - s1) + astep - 1, astep) else 0;
            full_overwrite = false;
        }
        const len_i32 = std.math.cast(i32, len) orelse return -1;
        slice_dims[d] = len_i32;
        starts_arr[d] = s0;
        steps_arr[d] = step;
        total_elems = std.math.mul(u64, total_elems, @intCast(len_i32)) catch return -1;
    }
    // Match stock ops.cpp:986 (`broadcast_to(astype(update), upd_shape)`): refuse when `update`
    // has more dims than the slice or any right-aligned dim cannot broadcast into `slice_dims`,
    // including on empty slices (`total_elems == 0`).
    if (!broadcastsInto(upd, slice_dims[0..nd])) {
        return failErr("[slice_update] cannot broadcast update into slice shape");
    }
    if (total_elems == 0) {
        const out_empty = copyBoxContiguous(src) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }
    // Broadcast `upd` to `slice_dims`
    var upd_bcast_strides: [ext.types.MAX_DIMS]i64 = @splat(0);
    for (0..nd) |d| {
        if (d + upd.meta().ndim >= nd) {
            const ui = d + upd.meta().ndim - nd;
            const ud = upd.meta().shape[ui];
            if (ud == slice_dims[d]) {
                upd_bcast_strides[d] = upd.meta().strides[ui];
            } else if (ud == 1) {
                upd_bcast_strides[d] = 0;
            } else {
                return -1;
            }
        } else {
            upd_bcast_strides[d] = 0;
        }
    }

    // Full-overwrite fast path: skip redundant copy of `src` when the slice covers the entire tensor.
    if (full_overwrite) {
        var ut_bcast = upd.gpuTensor() catch return -1;
        ut_bcast.ndim = @intCast(nd);
        ut_bcast.shape = slice_dims;
        ut_bcast.strides = upd_bcast_strides;
        const RunnerCopy = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, st: ext.Tensor) ext.Error!void {
                return encodeTensorCopy(ctx, enc, st, outs[0].outputTensor());
            }
        };
        const out_full = encodeOpAlloc1(&.{upd}, .{ .dims = src.meta().shapeSlice(), .dt = src.meta().dtype }, RunnerCopy.run, .{ut_bcast}) catch return -1;
        assignResult(res, out_full);
        return 0;
    }

    const out = copyBoxContiguous(src) catch return -1;
    defer out.release();

    // Stock MLX SliceUpdate::eval_gpu (`indexing.cpp:740-757`): prepare_slice + copy_gpu_inplace(GeneralGeneral).
    var out_elem_off: i64 = 0;
    var slice_out_strides: [ext.types.MAX_DIMS]i64 = @splat(0);
    for (0..nd) |d| {
        out_elem_off += starts_arr[d] * out.meta().strides[d];
        slice_out_strides[d] = out.meta().strides[d] * steps_arr[d];
    }
    if (out_elem_off < 0) return -1;
    const out_byte_off = std.math.mul(usize, @intCast(out_elem_off), out.meta().dtype.byteSize()) catch return -1;
    const dt = src.meta().dtype;
    const plan = stock_copy.planCopy(
        dt,
        dt,
        slice_dims[0..nd],
        upd_bcast_strides[0..nd],
        slice_out_strides[0..nd],
        upd.meta().elemCount(),
        out.meta().elemCount(),
        .GeneralGeneral,
        false,
    ) catch return -1;
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, ut: ext.Tensor, ot: ext.Tensor, off_b: usize, pl: stock_copy.CopyPlan) ext.Error!void {
            return stock_copy.encodeCopyInplace(ctx, enc, ut, try ot.advanceBytes(off_b), &pl);
        }
    };
    encodeOp(&.{upd}, &.{out}, Runner.run, .{ (upd.gpuTensor() catch return -1), out.outputTensor(), out_byte_off, plan }) catch {
        return -1;
    };
    assignRetained(res, out);
    return 0;
}

const SliceUpdateOp = enum { add, max, min, prod };

fn runSliceUpdateOp(
    comptime op_name: []const u8,
    res: *mlx_array,
    src_arr: mlx_array,
    update_arr: mlx_array,
    start: ?[*]const c_int,
    start_num: usize,
    stop: ?[*]const c_int,
    stop_num: usize,
    strides: ?[*]const c_int,
    strides_num: usize,
    comptime op: SliceUpdateOp,
    s: mlx_stream,
) c_int {
    const src = deviceBoxFromArr(op_name, src_arr) orelse return -1;
    const upd_raw = deviceBoxFromArr(op_name, update_arr) orelse return -1;
    if (src.storage == .empty or upd_raw.storage == .empty) return -1;
    const nd: usize = src.meta().ndim;
    if (start_num != nd or stop_num != nd or strides_num != nd or nd == 0) return -1;
    const st_p = start orelse return -1;
    const sp_p = stop orelse return -1;
    const sr_p = strides orelse return -1;

    var slice_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    var total: u32 = 1;
    var has_neg_strides = false;
    var full_slice = true;
    for (0..nd) |d| {
        const dim: i64 = src.meta().shape[d];
        const step: i64 = sr_p[d];
        if (step == 0) return -1;
        if (step < 0) has_neg_strides = true;
        const len: i64 = if (step > 0) blk_p: {
            const s0 = clampSliceIdx(st_p[d], dim);
            const s1 = clampSliceIdx(sp_p[d], dim);
            break :blk_p if (s1 > s0) @divTrunc((s1 - s0) + step - 1, step) else 0;
        } else blk_n: {
            var s0: i64 = st_p[d];
            if (s0 < 0) s0 += dim;
            s0 = std.math.clamp(s0, -1, dim - 1);
            var s1: i64 = sp_p[d];
            if (s1 < 0) s1 += dim;
            s1 = std.math.clamp(s1, -1, dim - 1);
            const astep = -step;
            break :blk_n if (s0 > s1) @divTrunc((s0 - s1) + astep - 1, astep) else 0;
        };
        const len_u32 = std.math.cast(u32, len) orelse return -1;
        slice_dims[d] = @intCast(len);
        if (slice_dims[d] != src.meta().shape[d]) full_slice = false;
        total = std.math.mul(u32, total, len_u32) catch return -1;
    }

    // Match stock ops.cpp:986 (`broadcast_to(astype(update), upd_shape)`): refuse when `update`
    // has more dims than the slice or any right-aligned dim cannot broadcast into `slice_dims`.
    if (!broadcastsInto(upd_raw, slice_dims[0..nd])) {
        return failErr("[" ++ op_name ++ "] cannot broadcast update into slice shape");
    }
    if (total == 0) {
        const out_empty = copyBoxContiguous(src) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }

    var upd_cast = mlx_array_new();
    defer _ = mlx_array_free(upd_cast);
    const src_mlx_dt = fromQsDType(src.meta().dtype);
    if (upd_raw.meta().dtype != src.meta().dtype) {
        if (mlx_astype(&upd_cast, update_arr, src_mlx_dt, s) != 0) return -1;
    } else {
        if (mlx_array_set(&upd_cast, update_arr) != 0) return -1;
    }

    var combined = mlx_array_new();
    defer _ = mlx_array_free(combined);
    {
        var cur = mlx_array_new();
        defer _ = mlx_array_free(cur);
        if (mlx_slice(&cur, src_arr, start, start_num, stop, stop_num, strides, strides_num, s) != 0) return -1;
        const bin_rc = switch (op) {
            .add => mlx_add(&combined, cur, upd_cast, s),
            .max => mlx_maximum(&combined, cur, upd_cast, s),
            .min => mlx_minimum(&combined, cur, upd_cast, s),
            .prod => mlx_multiply(&combined, cur, upd_cast, s),
        };
        if (bin_rc != 0) return -1;
    }
    // Match stock ops.cpp:988-1001 + reduction/ops.h Max/Min: full positive-stride slices run
    // binary maximum/minimum (preserving input NaN bits); partial or negative-stride slices run
    // SliceUpdate with reduction Max/Min, which canonicalizes any NaN result to quiet NaN.
    const is_full_pos_slice = !has_neg_strides and full_slice;
    if (!is_full_pos_slice and (op == .max or op == .min) and isFloatDType(src.meta().dtype)) {
        var is_nan = mlx_array_new();
        defer _ = mlx_array_free(is_nan);
        if (mlx_isnan(&is_nan, combined, s) != 0) return -1;
        const qnan = floatScalar(std.math.nan(f64), src.meta().dtype);
        if (qnan.ctx == null) return -1;
        defer _ = mlx_array_free(qnan);
        var canonical = mlx_array_new();
        defer _ = mlx_array_free(canonical);
        if (mlx_where(&canonical, is_nan, qnan, combined, s) != 0) return -1;
        if (mlx_array_set(&combined, canonical) != 0) return -1;
    }
    // `cur` is now released, so `mlx_slice_update` can still donate `src_arr` if `res.ctx == src_arr.ctx`.
    return mlx_slice_update(res, src_arr, combined, start, start_num, stop, stop_num, strides, strides_num, s);
}

pub fn mlx_slice_update_add(
    res: *mlx_array,
    src_arr: mlx_array,
    update_arr: mlx_array,
    start: ?[*]const c_int,
    start_num: usize,
    stop: ?[*]const c_int,
    stop_num: usize,
    strides: ?[*]const c_int,
    strides_num: usize,
    s: mlx_stream,
) callconv(.c) c_int {
    return runSliceUpdateOp("slice_update_add", res, src_arr, update_arr, start, start_num, stop, stop_num, strides, strides_num, .add, s);
}

pub fn mlx_slice_update_max(
    res: *mlx_array,
    src_arr: mlx_array,
    update_arr: mlx_array,
    start: ?[*]const c_int,
    start_num: usize,
    stop: ?[*]const c_int,
    stop_num: usize,
    strides: ?[*]const c_int,
    strides_num: usize,
    s: mlx_stream,
) callconv(.c) c_int {
    return runSliceUpdateOp("slice_update_max", res, src_arr, update_arr, start, start_num, stop, stop_num, strides, strides_num, .max, s);
}

pub fn mlx_slice_update_min(
    res: *mlx_array,
    src_arr: mlx_array,
    update_arr: mlx_array,
    start: ?[*]const c_int,
    start_num: usize,
    stop: ?[*]const c_int,
    stop_num: usize,
    strides: ?[*]const c_int,
    strides_num: usize,
    s: mlx_stream,
) callconv(.c) c_int {
    return runSliceUpdateOp("slice_update_min", res, src_arr, update_arr, start, start_num, stop, stop_num, strides, strides_num, .min, s);
}

pub fn mlx_slice_update_prod(
    res: *mlx_array,
    src_arr: mlx_array,
    update_arr: mlx_array,
    start: ?[*]const c_int,
    start_num: usize,
    stop: ?[*]const c_int,
    stop_num: usize,
    strides: ?[*]const c_int,
    strides_num: usize,
    s: mlx_stream,
) callconv(.c) c_int {
    return runSliceUpdateOp("slice_update_prod", res, src_arr, update_arr, start, start_num, stop, stop_num, strides, strides_num, .prod, s);
}

/// Fast in-place slice update: writes ONLY the `[start..stop]` slice directly into `dst`'s existing
/// GPU buffer (zero full-tensor allocation or copy — writes `update.elemCount()` elements instead of
/// `dst.elemCount()`, eliminating 670+ MB/step KV cache copies during decode).
pub fn mlx_slice_update_inplace(
    dst: mlx_array,
    update: mlx_array,
    start: [*]const c_int,
    start_num: usize,
    stop: [*]const c_int,
    stop_num: usize,
    strides: [*]const c_int,
    strides_num: usize,
    _: mlx_stream,
) callconv(.c) c_int {
    const dst_box = deviceBoxFromArr("slice_update_inplace", dst) orelse return -1;
    if (!dst_box.isWritable(.gpu)) return failErr("ImmutableBuffer: [slice_update_inplace] the destination holds mapped weights or a shared constant");
    const upd_raw = deviceBoxFromArr("slice_update_inplace", update) orelse return -1;
    if (dst_box.storage == .empty or upd_raw.storage == .empty) return -1;
    const nd: usize = dst_box.meta().ndim;
    if (start_num != nd or stop_num != nd or strides_num != nd or nd == 0) return -1;

    var upd_owned: ?*ArrayBox = null;
    defer if (upd_owned) |u| u.release();
    const upd = if (upd_raw.meta().dtype == dst_box.meta().dtype)
        upd_raw
    else blk: {
        const c = castBox(upd_raw, dst_box.meta().dtype) catch return -1;
        upd_owned = c;
        break :blk c;
    };

    var slice_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    var out_elem_off: i64 = 0;
    var slice_out_strides: [ext.types.MAX_DIMS]i64 = @splat(0);
    var total_elems: u64 = 1;
    for (0..nd) |d| {
        const dim: i64 = dst_box.meta().shape[d];
        const step: i64 = strides[d];
        if (step <= 0) return -1;
        const s0 = clampSliceIdx(start[d], dim);
        const s1 = clampSliceIdx(stop[d], dim);
        const len: i64 = if (s1 > s0) @divTrunc((s1 - s0) + step - 1, step) else 0;
        const len_i32 = std.math.cast(i32, len) orelse return -1;
        slice_dims[d] = len_i32;
        out_elem_off += s0 * dst_box.meta().strides[d];
        slice_out_strides[d] = dst_box.meta().strides[d] * step;
        total_elems = std.math.mul(u64, total_elems, @intCast(len_i32)) catch return -1;
    }
    // Match stock ops.cpp:986 (`broadcast_to(astype(update), upd_shape)`): refuse when `update`
    // has more dims than the slice or any right-aligned dim cannot broadcast into `slice_dims`,
    // including on empty slices (`total_elems == 0`) and donated `mlx_slice_update` paths.
    if (!broadcastsInto(upd, slice_dims[0..nd])) return -1;
    if (total_elems == 0) return 0;
    if (out_elem_off < 0) return -1;

    // Broadcast `upd` to `slice_dims`
    var upd_bcast_strides: [ext.types.MAX_DIMS]i64 = @splat(0);
    for (0..nd) |d| {
        if (d + upd.meta().ndim >= nd) {
            const ui = d + upd.meta().ndim - nd;
            const ud = upd.meta().shape[ui];
            if (ud == slice_dims[d]) {
                upd_bcast_strides[d] = upd.meta().strides[ui];
            } else if (ud == 1) {
                upd_bcast_strides[d] = 0;
            } else {
                return -1;
            }
        } else {
            upd_bcast_strides[d] = 0;
        }
    }

    const dt = dst_box.meta().dtype;
    const out_byte_off = std.math.mul(usize, @intCast(out_elem_off), dt.byteSize()) catch return -1;
    const plan = stock_copy.planCopy(
        dt,
        dt,
        slice_dims[0..nd],
        upd_bcast_strides[0..nd],
        slice_out_strides[0..nd],
        upd.meta().elemCount(),
        dst_box.meta().elemCount(),
        .GeneralGeneral,
        false,
    ) catch return -1;
    const RunnerInplace = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, ut: ext.Tensor, ot: ext.Tensor, off_b: usize, pl: stock_copy.CopyPlan) ext.Error!void {
            return stock_copy.encodeCopyInplace(ctx, enc, ut, try ot.advanceBytes(off_b), &pl);
        }
    };
    const est_threads: u32 = @intCast(@min(total_elems, std.math.maxInt(u32)));
    encodeOpImpl(false, &.{upd}, &.{dst_box}, &.{}, &.{}, est_threads, RunnerInplace.run, .{ (upd.gpuTensor() catch return -1), (dst_box.gpuTensor() catch return -1), out_byte_off, plan }) catch {
        return -1;
    };
    return 0;
}

pub fn mlx_slice_update_dynamic(
    res: *mlx_array,
    src_arr: mlx_array,
    update_arr: mlx_array,
    start_arr: mlx_array,
    axes: ?[*]const c_int,
    axes_num: usize,
    _: mlx_stream,
) callconv(.c) c_int {
    const src = deviceBoxFromArr("slice_update_dynamic", src_arr) orelse return -1;
    const upd_raw = deviceBoxFromArr("slice_update_dynamic", update_arr) orelse return -1;
    const st_raw = deviceBoxFromArr("slice_update_dynamic", start_arr) orelse return -1;
    if (src.storage == .empty or upd_raw.storage == .empty or st_raw.storage == .empty) return -1;
    const nd: usize = src.meta().ndim;
    if (nd == 0 or axes_num > nd) return -1;

    const upd = castBox(upd_raw, src.meta().dtype) catch return -1;
    defer upd.release();
    const st_i32 = castBox(st_raw, .int32) catch return -1;
    defer st_i32.release();
    const st_contig = ensureContiguousBox(st_i32) catch return -1;
    defer st_contig.release();

    const out = copyBoxContiguous(src) catch return -1;
    defer out.release();

    var params: QsDynSliceUpdateParams = .{
        .total = std.math.cast(u32, upd.meta().elemCount()) orelse {
            return -1;
        },
        .ndim = @intCast(nd),
        .out_shape = out.meta().shape,
        .out_strides = out.meta().strides,
    };
    if (params.total == 0) {
        assignRetained(res, out);
        return 0;
    }
    if (axes_num > 0) {
        const ap = axes orelse {
            return -1;
        };
        for (0..axes_num) |i| {
            const ax = normAxis(ap[i], nd) orelse {
                return -1;
            };
            params.axes_map[ax] = @intCast(i);
        }
    }
    for (0..nd) |d| {
        if (d + upd.meta().ndim >= nd) {
            const ui = d + upd.meta().ndim - nd;
            params.upd_shape[d] = upd.meta().shape[ui];
            params.upd_strides[d] = upd.meta().strides[ui];
        } else {
            params.upd_shape[d] = 1;
            params.upd_strides[d] = 0;
        }
    }

    const fn_name: [:0]const u8 = switch (src.meta().dtype.byteSize()) {
        1 => "qs_dyn_slice_update_u8",
        2 => "qs_dyn_slice_update_u16",
        4 => "qs_dyn_slice_update_u32",
        8 => "qs_dyn_slice_update_u64",
        else => {
            return -1;
        },
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, ut: ext.Tensor, st: ext.Tensor, ot: ext.Tensor, p: QsDynSliceUpdateParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(ut, 0);
            try enc.setTensorReadOnly(st, 1);
            try enc.setTensor(ot, 2);
            try enc.setValue(QsDynSliceUpdateParams, &p, 3);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    encodeOp(&.{ upd, st_contig }, &.{out}, Runner.run, .{ (upd.gpuTensor() catch return -1), (st_contig.gpuTensor() catch return -1), out.outputTensor(), params, fn_name }) catch {
        return -1;
    };
    assignRetained(res, out);
    return 0;
}

pub fn mlx_concatenate_axis(res: *mlx_array, arrays: mlx_vector_array, axis: c_int, _: mlx_stream) callconv(.c) c_int {
    const vec: *VecArrayBox = @ptrCast(@alignCast(arrays.ctx orelse return -1));
    if (vec.items.items.len == 0) return -1;
    const first = deviceBoxFromArr("concatenate_axis", vec.items.items[0]) orelse return -1;
    if (first.storage == .empty) return -1;
    const nd: usize = first.meta().ndim;
    const ax = normAxis(axis, nd) orelse return -1;

    var out_dt = first.meta().dtype;
    var out_dims = first.meta().shape;
    var sum_ax: i64 = 0;
    for (vec.items.items) |a| {
        const b = deviceBoxFromArr("concatenate_axis", a) orelse return -1;
        if (b.storage == .empty or b.meta().ndim != nd) return -1;
        out_dt = dtype_rules.promote(out_dt, b.meta().dtype);
        for (0..nd) |d| {
            if (d != ax and b.meta().shape[d] != out_dims[d]) return -1;
        }
        sum_ax += b.meta().shape[ax];
    }
    out_dims[ax] = std.math.cast(i32, sum_ax) orelse return -1;

    const out_tmp = ext.Tensor.initContiguous(null, 0, null, out_dims[0..nd], out_dt) catch return -1;
    if (out_tmp.elemCount() == 0) {
        const out_empty = allocOutputBox(out_dims[0..nd], out_dt) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }

    // Stock MLX concatenate_gpu (`slicing.cpp:14-37`): copy each input into its disjoint output
    // slice via `copy_gpu_inplace(..., GeneralGeneral)` in ONE concurrent wave (zero inter-slice
    // barriers). Keep exact unpooled allocation when concatenating read-only/unpooled weight banks.
    const n_in = vec.items.items.len;
    const CONCAT_FAST_MAX: usize = 256;
    if (n_in <= CONCAT_FAST_MAX) {
        var in_boxes: [CONCAT_FAST_MAX]*ArrayBox = undefined;
        var owned_casts: [CONCAT_FAST_MAX]?*ArrayBox = @splat(null);
        var in_tensors: [CONCAT_FAST_MAX]ext.Tensor = undefined;
        var n_prep: usize = 0;
        defer for (owned_casts[0..n_prep]) |opt_cb| {
            if (opt_cb) |cb| cb.release();
        };

        for (vec.items.items, 0..) |a, i| {
            const b_raw = deviceBoxFromArr("concatenate_axis", a).?;
            const b = if (b_raw.meta().dtype == out_dt)
                b_raw
            else blk: {
                const c = castBox(b_raw, out_dt) catch return -1;
                owned_casts[i] = c;
                break :blk c;
            };
            in_boxes[i] = b;
            in_tensors[i] = (b.gpuTensor() catch return -1);
            n_prep = i + 1;
        }
        var all_exact_weights = (tls_session == null and out_tmp.nbytes() >= 64 * 1024);
        if (all_exact_weights) {
            for (in_boxes[0..n_in]) |ib| {
                const rb = ib.rootBox();
                const is_exact_weight = switch (rb.storage) {
                    .managed_payload => true,
                    .borrowed => |bw| bw.read_only,
                    .pooled_buf => |p| p.pb.class_idx == root.pool.UNPOOLED_CLASS,
                    else => false,
                };
                if (!is_exact_weight) {
                    all_exact_weights = false;
                    break;
                }
            }
        }
        const encodeConcatWave = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, ins: []const ext.Tensor, ot: ext.Tensor, nd_u: usize, ax_u: usize) ext.Error!void {
                const dt = ot.dtype;
                const elem_bs = dt.byteSize();
                const ax_stride: usize = @intCast(ot.strides[ax_u]);
                const out_elems = ot.elemCount();
                var ax_off_b: usize = 0;
                for (ins) |st| {
                    const st_elems = st.elemCount();
                    if (st_elems > 0) {
                        const off_elems = std.math.mul(usize, ax_off_b, ax_stride) catch return ext.Error.InvalidShape;
                        const off_bytes = std.math.mul(usize, off_elems, elem_bs) catch return ext.Error.InvalidShape;
                        const plan = try stock_copy.planCopy(
                            dt,
                            dt,
                            st.shape[0..nd_u],
                            st.strides[0..nd_u],
                            ot.strides[0..nd_u],
                            st_elems,
                            out_elems,
                            .GeneralGeneral,
                            false,
                        );
                        try stock_copy.encodeCopyInplace(ctx, enc, st, try ot.advanceBytes(off_bytes), &plan);
                    }
                    ax_off_b += @intCast(st.shape[ax_u]);
                }
            }
        };
        if (all_exact_weights) {
            const RunnerExact = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, ins: []const ext.Tensor, ot: ext.Tensor, nd_u: usize, ax_u: usize) ext.Error!void {
                    return encodeConcatWave.run(ctx, enc, ins, ot, nd_u, ax_u);
                }
            };
            const out = allocExactHostBox(out_dims[0..nd], out_dt) catch return -1;
            encodeOp(in_boxes[0..n_in], &.{out}, RunnerExact.run, .{ in_tensors[0..n_in], out.outputTensor(), nd, ax }) catch {
                out.release();
                return -1;
            };
            assignResult(res, out);
            return 0;
        }
        const RunnerBatch = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, ins: []const ext.Tensor, nd_u: usize, ax_u: usize) ext.Error!void {
                return encodeConcatWave.run(ctx, enc, ins, outs[0].outputTensor(), nd_u, ax_u);
            }
        };
        const out = encodeOpAlloc1(in_boxes[0..n_in], .{ .dims = out_dims[0..nd], .dt = out_dt }, RunnerBatch.run, .{ in_tensors[0..n_in], nd, ax }) catch return -1;
        assignResult(res, out);
        return 0;
    }

    const RunnerFirst = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, st: ext.Tensor, off_b: usize, pl: stock_copy.CopyPlan) ext.Error!void {
            return stock_copy.encodeCopyInplace(ctx, enc, st, try outs[0].outputTensor().advanceBytes(off_b), &pl);
        }
    };
    const RunnerNext = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, st: ext.Tensor, ot: ext.Tensor, off_b: usize, pl: stock_copy.CopyPlan) ext.Error!void {
            return stock_copy.encodeCopyInplace(ctx, enc, st, try ot.advanceBytes(off_b), &pl);
        }
    };

    var out_opt: ?*ArrayBox = null;
    defer if (out_opt) |ob| ob.release();
    const ax_stride_fb: usize = @intCast(out_tmp.strides[ax]);
    const elem_bs_fb = out_dt.byteSize();
    const out_elems_fb = out_tmp.elemCount();
    var ax_off: usize = 0;
    for (vec.items.items) |a| {
        const b_raw = deviceBoxFromArr("concatenate_axis", a).?;
        var b_owned: ?*ArrayBox = null;
        defer if (b_owned) |bo| bo.release();
        const b = if (b_raw.meta().dtype == out_dt)
            b_raw
        else blk: {
            const c = castBox(b_raw, out_dt) catch return -1;
            b_owned = c;
            break :blk c;
        };
        const st_elems = b.meta().elemCount();
        if (st_elems > 0) {
            const off_elems = std.math.mul(usize, ax_off, ax_stride_fb) catch return -1;
            const off_bytes = std.math.mul(usize, off_elems, elem_bs_fb) catch return -1;
            const plan = stock_copy.planCopy(
                out_dt,
                out_dt,
                b.meta().shape[0..nd],
                b.meta().strides[0..nd],
                out_tmp.strides[0..nd],
                st_elems,
                out_elems_fb,
                .GeneralGeneral,
                false,
            ) catch return -1;
            if (out_opt) |out| {
                encodeOp(&.{b}, &.{out}, RunnerNext.run, .{ (b.gpuTensor() catch return -1), out.outputTensor(), off_bytes, plan }) catch return -1;
            } else {
                out_opt = encodeOpAlloc1(&.{b}, .{ .dims = out_dims[0..nd], .dt = out_dt }, RunnerFirst.run, .{ (b.gpuTensor() catch return -1), off_bytes, plan }) catch return -1;
            }
        }
        ax_off += @intCast(b.meta().shape[ax]);
    }
    const out = out_opt orelse (allocOutputBox(out_dims[0..nd], out_dt) catch return -1);
    if (out_opt != null) {
        assignRetained(res, out);
    } else {
        assignResult(res, out);
    }
    return 0;
}

/// Writes the update into `src_arr`'s own buffer and returns true when nothing else can see the
/// old value: `src_arr` is the only owner (`refCount == 1`, so no view and no second handle) of a
/// row-contiguous `.pooled_buf` with no foreign holds, and `update_arr` does not alias it.
/// Otherwise writes nothing and returns false.
fn sliceUpdateDonated(
    src_arr: mlx_array,
    update_arr: mlx_array,
    start: ?[*]const c_int,
    start_num: usize,
    stop: ?[*]const c_int,
    stop_num: usize,
    strides: ?[*]const c_int,
    strides_num: usize,
    s: mlx_stream,
) bool {
    const src = deviceBoxFromArr("slice_update", src_arr) orelse return false;
    const upd = deviceBoxFromArr("slice_update", update_arr) orelse return false;
    if (src.storage != .pooled_buf or src.refCount() != 1 or !src.meta().isRowContiguous()) return false;
    const st = src.outputTensor();
    if (upd.rootBox() == src) return false;
    if (!upd.isLazy() and st.mtlBuf() != null and upd.outputTensor().mtlBuf() == st.mtlBuf()) return false;
    if (st.owner) |own| if (own.foreignCount() > 0) return false;
    return mlx_slice_update_inplace(
        src_arr,
        update_arr,
        start orelse return false,
        start_num,
        stop orelse return false,
        stop_num,
        strides orelse return false,
        strides_num,
        s,
    ) == 0;
}

/// Slice update that may consume `src_arr`: donates its buffer when `sliceUpdateDonated` allows it
/// and retains `src_arr` into `res`; otherwise copies out like `mlx_slice_update`.
pub fn qsSliceUpdateDonate(
    res: *mlx_array,
    src_arr: mlx_array,
    update_arr: mlx_array,
    start: ?[*]const c_int,
    start_num: usize,
    stop: ?[*]const c_int,
    stop_num: usize,
    strides: ?[*]const c_int,
    strides_num: usize,
    s: mlx_stream,
) callconv(.c) c_int {
    if (sliceUpdateDonated(src_arr, update_arr, start, start_num, stop, stop_num, strides, strides_num, s)) {
        assignRetained(res, deviceBoxFromArr("qsSliceUpdateDonate", src_arr).?);
        return 0;
    }
    return mlx_slice_update(res, src_arr, update_arr, start, start_num, stop, stop_num, strides, strides_num, s);
}

pub fn mlx_stack_axis(res: *mlx_array, arrays: mlx_vector_array, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    const vec: *VecArrayBox = @ptrCast(@alignCast(arrays.ctx orelse return -1));
    if (vec.items.items.len == 0) return -1;

    // Host-mmap axis-0 stack fast path: engages STRICTLY when every input is a zero-MTLBuffer
    // `qsArrayFromHostMmap` view (zero change to non-mmap GPU-resident served paths).
    blk_fast: {
        if (tls_session != null) break :blk_fast;
        const first = deviceBoxFromArr("stack_axis", vec.items.items[0]) orelse break :blk_fast;
        if (first.storage == .empty) break :blk_fast;
        const nd: usize = first.meta().ndim;
        if (nd + 1 > ext.types.MAX_DIMS) break :blk_fast;
        const ax = normAxis(axis, nd + 1) orelse break :blk_fast;
        if (ax != 0) break :blk_fast;
        const dt = first.meta().dtype;
        const part_bytes = first.meta().nbytes();
        for (vec.items.items) |a| {
            const b = deviceBoxFromArr("stack_axis", a) orelse break :blk_fast;
            if (b.storage == .empty or b.meta().ndim != nd or b.meta().dtype != dt) break :blk_fast;
            if (!(b.rootBox().storage == .managed_payload and b.outputTensor().mtlBuf() == null)) break :blk_fast;
            if (!b.meta().isRowContiguous() or (part_bytes > 0 and b.hostPtrAfterEnsure() == null)) break :blk_fast;
            for (0..nd) |d| {
                if (b.meta().shape[d] != first.meta().shape[d]) break :blk_fast;
            }
        }
        const total_bytes = std.math.mul(usize, vec.items.items.len, part_bytes) catch break :blk_fast;

        var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
        out_dims[0] = std.math.cast(i32, vec.items.items.len) orelse return -1;
        for (0..nd) |d| out_dims[d + 1] = first.meta().shape[d];

        const out = if (total_bytes >= 1024 * 1024)
            allocExactHostBox(out_dims[0 .. nd + 1], dt) catch return -1
        else
            allocHostBox(out_dims[0 .. nd + 1], dt) catch return -1;
        defer out.release();
        const dst_ptr = out.hostPtrAfterEnsure() orelse break :blk_fast;
        if (part_bytes > 0) {
            for (vec.items.items, 0..) |a, idx| {
                const b = deviceBoxFromArr("stack_axis", a).?;
                const src_ptr = b.hostPtrAfterEnsure().?;
                @memcpy(dst_ptr[idx * part_bytes ..][0..part_bytes], src_ptr[0..part_bytes]);
                adviseDontNeedInteriorPages(src_ptr, part_bytes);
            }
        }
        assignRetained(res, out);
        return 0;
    }

    const expanded = mlx_vector_array_new();
    if (expanded.ctx == null) return -1;
    defer _ = mlx_vector_array_free(expanded);
    for (vec.items.items) |a| {
        var e = mlx_array_new();
        defer _ = mlx_array_free(e);
        if (mlx_expand_dims(&e, a, axis, s) != 0) return -1;
        if (mlx_vector_array_append_value(expanded, e) != 0) return -1;
    }
    return mlx_concatenate_axis(res, expanded, axis, s);
}

/// Stock's flatten (ops.cpp): axes from the end are counted back, then clamped to the array; one
/// axis gives the input and a 0-d array gives shape [1].
pub fn mlx_flatten(res: *mlx_array, a: mlx_array, start_axis: c_int, end_axis: c_int, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_flatten", a) orelse return -1;
    if (src.isEmpty()) return failErr("[flatten] the array handle is empty");
    if (src.meta().dtype == .complex64) return failErr("[flatten] complex64 is not supported");
    if (src.meta().dtype == .float64 and !isCpuStream(s)) return failErr("[flatten] float64 is not supported on the GPU");
    const nd: c_int = @intCast(src.meta().ndim);
    if (nd == 0) return mlx_reshape(res, a, &[_]c_int{1}, 1, s);
    const start = @max(0, start_axis + (if (start_axis < 0) nd else 0));
    const end = @min(nd - 1, end_axis + (if (end_axis < 0) nd else 0));
    if (end < start) return failErr("[flatten] start_axis must be less than or equal to end_axis");
    if (start >= nd) return failErr("[flatten] Invalid start_axis for the array's dimensions.");
    if (end < 0) return failErr("[flatten] Invalid end_axis for the array's dimensions.");
    if (start == end) return mlx_array_set(res, a);
    var dims: [ext.types.MAX_DIMS]c_int = undefined;
    var n: usize = 0;
    var d: c_int = 0;
    while (d < nd) : (d += 1) {
        const v: c_int = @intCast(src.meta().shape[@intCast(d)]);
        if (d > start and d <= end) {
            dims[n - 1] *= v;
        } else {
            dims[n] = v;
            n += 1;
        }
    }
    return mlx_reshape(res, a, &dims, n, s);
}

/// Stock's unflatten (ops.cpp, `Unflatten::output_shape`): one axis split into `shape`, where one entry may be -1.
pub fn mlx_unflatten(res: *mlx_array, a: mlx_array, axis: c_int, shape: ?[*]const c_int, shape_num: usize, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_unflatten", a) orelse return -1;
    if (src.isEmpty()) return failErr("[unflatten] the array handle is empty");
    if (shape_num == 0) return failErr("[unflatten] Shape to unflatten to cannot be empty.");
    const new = (shape orelse return failErr("[unflatten] the shape pointer is null"))[0..shape_num];
    const nd: usize = src.meta().ndim;
    const ax = normAxis(axis, nd) orelse return failErr("[unflatten] Invalid axes for the array's dimensions.");
    const len: i64 = src.meta().shape[ax];
    var known: i64 = 1;
    var infer: ?usize = null;
    for (new, 0..) |d, i| {
        if (d == -1) {
            if (infer != null) return failErr("[Unflatten] Can only infer one dimension.");
            infer = i;
        } else {
            known = std.math.mul(i64, known, d) catch return failErr("[Unflatten] the shape is too large");
        }
    }
    if (infer != null and known <= 0) return failErr("[Unflatten] Cannot infer a dimension when the known size is zero.");
    const inferred: i64 = if (infer != null) @divTrunc(len, known) else 1;
    if (known * inferred != len) return failErr("[Unflatten] Cannot unflatten the axis into the shape.");
    if (shape_num == 1) return mlx_array_set(res, a);
    if (nd - 1 + shape_num > ext.types.MAX_DIMS) return failErr("[unflatten] the result has too many dimensions");
    var dims: [ext.types.MAX_DIMS]c_int = undefined;
    var n: usize = 0;
    for (src.meta().shape[0..nd], 0..) |v, d| {
        if (d != ax) {
            dims[n] = v;
            n += 1;
        } else for (new) |e| {
            dims[n] = if (e == -1) @intCast(inferred) else e;
            n += 1;
        }
    }
    return mlx_reshape(res, a, &dims, n, s);
}

/// Stock's median (ops.cpp): the median axes move to the end and flatten, the last axis is
/// sorted, and the midpoint (the mean of the two middle values, as (lo + hi) * 0.5 in
/// at_least_float, for an even count) is taken; a NaN anywhere in a float row gives NaN.
pub fn mlx_median_axes(res: *mlx_array, a: mlx_array, axes: ?[*]const c_int, axes_num: usize, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    const src = deviceBoxFromArr("median_axes", a) orelse return -1;
    if (src.storage == .empty) return failErr("[median] the array handle is empty");
    const nd: usize = src.meta().ndim;
    // No axes: stock's flatten(transpose(a), ndim, ndim) refuses start after end.
    if (axes_num == 0 and nd > 0) return failErr("[flatten] start_axis must be less than or equal to end_axis");
    const ap: [*]const c_int = if (axes_num > 0) (axes orelse return failErr("[median] the axes pointer is null")) else undefined;
    var is_axis: [ext.types.MAX_DIMS]bool = @splat(false);
    for (0..axes_num) |i| {
        const ax = normAxis(ap[i], nd) orelse return failErr("[median] axis is out of bounds for the array's dimensions.");
        if (is_axis[ax]) return failErr("[median] Received duplicate axis.");
        is_axis[ax] = true;
    }
    const dt: ext.DType = if (isFloatDType(src.meta().dtype)) src.meta().dtype else .float32;
    var perm: [ext.types.MAX_DIMS]c_int = undefined;
    var flat_dims: [ext.types.MAX_DIMS]c_int = undefined;
    var keep_dims: [ext.types.MAX_DIMS]c_int = undefined;
    var n_kept: usize = 0;
    for (0..nd) |d| if (!is_axis[d]) {
        perm[n_kept] = @intCast(d);
        flat_dims[n_kept] = @intCast(src.meta().shape[d]);
        n_kept += 1;
    };
    var flat_size: c_int = 1;
    var p = n_kept;
    for (0..nd) |d| if (is_axis[d]) {
        perm[p] = @intCast(d);
        p += 1;
        flat_size *= @intCast(src.meta().shape[d]);
    };
    if (flat_size == 0) return failErr("[median] Cannot take median along empty axis.");
    flat_dims[n_kept] = flat_size;
    for (0..nd) |d| keep_dims[d] = if (is_axis[d]) 1 else @intCast(src.meta().shape[d]);

    var moved = mlx_array_new();
    defer _ = mlx_array_free(moved);
    if (mlx_transpose_axes(&moved, a, &perm, nd, s) != 0) return -1;
    var flat = mlx_array_new();
    defer _ = mlx_array_free(flat);
    if (mlx_reshape(&flat, moved, &flat_dims, n_kept + 1, s) != 0) return -1;
    var sorted = mlx_array_new();
    defer _ = mlx_array_free(sorted);
    if (mlx_sort_axis(&sorted, flat, -1, s) != 0) return -1;
    var starts: [ext.types.MAX_DIMS]c_int = @splat(0);
    var stops: [ext.types.MAX_DIMS]c_int = undefined;
    const steps: [ext.types.MAX_DIMS]c_int = @splat(1);
    for (0..n_kept + 1) |d| stops[d] = flat_dims[d];
    const mp = @divTrunc(flat_size, 2);
    starts[n_kept] = mp;
    stops[n_kept] = mp + 1;
    var hi = mlx_array_new();
    defer _ = mlx_array_free(hi);
    if (mlx_slice(&hi, sorted, &starts, n_kept + 1, &stops, n_kept + 1, &steps, n_kept + 1, s) != 0) return -1;
    var med = mlx_array_new();
    defer _ = mlx_array_free(med);
    if (mlx_astype(&med, hi, fromQsDType(dt), s) != 0) return -1;
    if (@rem(flat_size, 2) == 0) {
        starts[n_kept] = mp - 1;
        stops[n_kept] = mp;
        var lo = mlx_array_new();
        defer _ = mlx_array_free(lo);
        if (mlx_slice(&lo, sorted, &starts, n_kept + 1, &stops, n_kept + 1, &steps, n_kept + 1, s) != 0) return -1;
        var lo_c = mlx_array_new();
        defer _ = mlx_array_free(lo_c);
        if (mlx_astype(&lo_c, lo, fromQsDType(dt), s) != 0) return -1;
        var both = mlx_array_new();
        defer _ = mlx_array_free(both);
        if (mlx_add(&both, med, lo_c, s) != 0) return -1;
        const half_a = floatScalar(0.5, dt);
        if (half_a.ctx == null) return -1;
        defer _ = mlx_array_free(half_a);
        var halved = mlx_array_new();
        defer _ = mlx_array_free(halved);
        if (mlx_multiply(&halved, both, half_a, s) != 0) return -1;
        if (mlx_array_set(&med, halved) != 0) return -1;
    }
    if (isFloatDType(src.meta().dtype)) {
        var nan_mask = mlx_array_new();
        defer _ = mlx_array_free(nan_mask);
        if (mlx_isnan(&nan_mask, flat, s) != 0) return -1;
        var any_nan = mlx_array_new();
        defer _ = mlx_array_free(any_nan);
        if (mlx_any_axes(&any_nan, nan_mask, &[_]c_int{-1}, 1, true, s) != 0) return -1;
        const nan_a = floatScalar(std.math.nan(f64), dt);
        if (nan_a.ctx == null) return -1;
        defer _ = mlx_array_free(nan_a);
        var with_nan = mlx_array_new();
        defer _ = mlx_array_free(with_nan);
        if (mlx_where(&with_nan, any_nan, nan_a, med, s) != 0) return -1;
        if (mlx_array_set(&med, with_nan) != 0) return -1;
    }
    if (keepdims) return mlx_reshape(res, med, &keep_dims, nd, s);
    return mlx_reshape(res, med, &flat_dims, n_kept, s);
}

/// Stock's split(key, num) (random.cpp): bits of shape (num, 2), 4 bytes wide, from key.
pub fn mlx_random_split_num(res: *mlx_array, key: mlx_array, num: c_int, s: mlx_stream) callconv(.c) c_int {
    if (num < 0) return failErr("[random.split] num must not be negative");
    return mlx_random_bits(res, &[_]c_int{ num, 2 }, 2, 4, key, s);
}

/// Stock's clear_streams drops the compile cache and this thread's command encoders. QS compiles
/// nothing (mlx_compile is the identity) and keeps one stream per device for the life of the
/// process, so there is nothing to reset: queued work is kept and the next op runs on the same
/// stream.
pub fn mlx_clear_streams() callconv(.c) c_int {
    return 0;
}

/// Stock's split at indices (ops.cpp): part i runs from the previous index to indices[i] along
/// the axis, the last to the end, each a slice (so indices are normalized as slices are); no
/// indices give the input alone.
pub fn mlx_split_sections(res: *mlx_vector_array, a: mlx_array, indices: ?[*]const c_int, indices_num: usize, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_split_sections", a) orelse return -1;
    if (src.isEmpty()) return failErr("[split] the array handle is empty");
    const nd: usize = src.meta().ndim;
    const ax = normAxis(axis, nd) orelse return failErr("[split] axis out of bounds");
    const ip: [*]const c_int = if (indices_num > 0) (indices orelse return failErr("[split] the indices pointer is null")) else undefined;
    const out_vec = mlx_vector_array_new();
    if (out_vec.ctx == null) return -1;
    var starts: [ext.types.MAX_DIMS]c_int = @splat(0);
    var stops: [ext.types.MAX_DIMS]c_int = @splat(0);
    const steps: [ext.types.MAX_DIMS]c_int = @splat(1);
    for (0..nd) |d| stops[d] = @intCast(src.meta().shape[d]);
    for (0..indices_num + 1) |i| {
        stops[ax] = if (i < indices_num) ip[i] else @intCast(src.meta().shape[ax]);
        var part = mlx_array_new();
        defer _ = mlx_array_free(part);
        const ok = if (indices_num == 0) mlx_array_set(&part, a) == 0 else mlx_slice(&part, a, &starts, nd, &stops, nd, &steps, nd, s) == 0;
        if (!ok or mlx_vector_array_append_value(out_vec, part) != 0) {
            _ = mlx_vector_array_free(out_vec);
            return -1;
        }
        starts[ax] = stops[ax];
    }
    if (res.ctx != null) _ = mlx_vector_array_free(res.*);
    res.* = out_vec;
    return 0;
}

pub fn mlx_split(res: *mlx_vector_array, a: mlx_array, num_splits: c_int, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_split", a) orelse return -1;
    if (src.isEmpty() or num_splits <= 0) return -1;
    const nd: usize = src.meta().ndim;
    const ax = normAxis(axis, nd) orelse return -1;
    const dim = src.meta().shape[ax];
    if (@rem(dim, num_splits) != 0) return -1;
    const chunk: c_int = @divExact(dim, num_splits);

    const out_vec = mlx_vector_array_new();
    if (out_vec.ctx == null) return -1;

    var starts: [ext.types.MAX_DIMS]c_int = @splat(0);
    var stops: [ext.types.MAX_DIMS]c_int = @splat(0);
    var steps: [ext.types.MAX_DIMS]c_int = @splat(1);
    for (0..nd) |d| stops[d] = @intCast(src.meta().shape[d]);

    var i: c_int = 0;
    while (i < num_splits) : (i += 1) {
        starts[ax] = i * chunk;
        stops[ax] = (i + 1) * chunk;
        var part = mlx_array_new();
        defer _ = mlx_array_free(part);
        if (mlx_slice(&part, a, &starts, nd, &stops, nd, &steps, nd, s) != 0) {
            _ = mlx_vector_array_free(out_vec);
            return -1;
        }
        if (mlx_vector_array_append_value(out_vec, part) != 0) {
            _ = mlx_vector_array_free(out_vec);
            return -1;
        }
    }
    if (res.ctx != null) _ = mlx_vector_array_free(res.*);
    res.* = out_vec;
    return 0;
}

pub fn mlx_tile(res: *mlx_array, arr: mlx_array, reps: ?[*]const c_int, reps_num: usize, _: mlx_stream) callconv(.c) c_int {
    const src = deviceBoxFromArr("tile", arr) orelse return -1;
    if (src.storage == .empty or reps_num > ext.types.MAX_DIMS) return -1;
    const out_nd: usize = @max(@as(usize, src.meta().ndim), reps_num);
    if (out_nd == 0) return mlx_copy(res, arr, mlx_default_gpu_stream_new());
    if (out_nd > ext.types.MAX_DIMS) return -1;

    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(1);
    var in_dims: [ext.types.MAX_DIMS]i32 = @splat(1);
    var in_strides: [ext.types.MAX_DIMS]i64 = @splat(0);
    const rp = if (reps_num > 0) (reps orelse return -1) else null;

    for (0..out_nd) |d| {
        const rep: i32 = if (d + reps_num >= out_nd) @intCast(rp.?[d + reps_num - out_nd]) else 1;
        if (rep < 0) return -1;
        const id: i32 = if (d + src.meta().ndim >= out_nd) src.meta().shape[d + src.meta().ndim - out_nd] else 1;
        const ist: i64 = if (d + src.meta().ndim >= out_nd) src.meta().strides[d + src.meta().ndim - out_nd] else 0;
        in_dims[d] = id;
        in_strides[d] = ist;
        out_dims[d] = std.math.mul(i32, id, rep) catch return -1;
    }

    const out_tmp = ext.Tensor.initContiguous(null, 0, null, out_dims[0..out_nd], src.meta().dtype) catch return -1;
    const total: u32 = std.math.cast(u32, out_tmp.elemCount()) orelse return -1;
    if (total == 0) {
        const out_empty = allocOutputBox(out_dims[0..out_nd], src.meta().dtype) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }

    // Fast path: 128-bit coalesced `qs_tile_vec16` when last axis is contiguous and 16-byte aligned
    // across input inner width, offsets, and outer strides (supports `rep[last] >= 1`, e.g. `hcExpand`
    // `[1, S, 2048] -> [1, S, 8192]` with `reps=[1, 1, 4]`; 0-ULP raw byte copy).
    const src_t = src.gpuTensor() catch return -1;
    const elem_bytes: usize = src.meta().dtype.byteSize();
    if (out_nd >= 1 and elem_bytes > 0) blk_v16: {
        const last = out_nd - 1;
        if (in_strides[last] != 1) break :blk_v16;
        if ((src_t.byteOffset() & 15) != 0) break :blk_v16;
        const in_inner_elems: usize = @intCast(in_dims[last]);
        const out_inner_elems: usize = @intCast(out_dims[last]);
        const in_inner_bytes: usize = std.math.mul(usize, in_inner_elems, elem_bytes) catch break :blk_v16;
        const out_inner_bytes: usize = std.math.mul(usize, out_inner_elems, elem_bytes) catch break :blk_v16;
        if (in_inner_bytes == 0 or (in_inner_bytes & 15) != 0) break :blk_v16;
        if (out_inner_bytes == 0 or (out_inner_bytes & 15) != 0) break :blk_v16;
        const in_inner_v4: u32 = std.math.cast(u32, in_inner_bytes >> 4) orelse break :blk_v16;
        const out_inner_v4: u32 = std.math.cast(u32, out_inner_bytes >> 4) orelse break :blk_v16;
        const outer_rows: u32 = std.math.cast(u32, out_tmp.elemCount() / out_inner_elems) orelse break :blk_v16;
        if (outer_rows == 0) break :blk_v16;
        var strides_v4: [8]i64 = @splat(0);
        const eb_i64: i64 = @intCast(elem_bytes);
        for (0..last) |d| {
            const sb = std.math.mul(i64, in_strides[d], eb_i64) catch break :blk_v16;
            if (@rem(sb, 16) != 0) break :blk_v16;
            strides_v4[d] = @divExact(sb, 16);
        }
        var out_outer: [8]i32 = @splat(1);
        var in_outer: [8]i32 = @splat(1);
        for (0..last) |d| {
            out_outer[d] = out_dims[d];
            in_outer[d] = in_dims[d];
        }
        const v16_params: QsTileVec16Params = .{
            .out_inner_v4 = out_inner_v4,
            .outer_rows = outer_rows,
            .outer_ndim = @intCast(last),
            .in_inner_v4 = in_inner_v4,
            .out_shape = out_outer,
            .in_shape = in_outer,
            .in_strides_v4 = strides_v4,
        };
        const V16Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, st: ext.Tensor, p: QsTileVec16Params) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_tile_vec16");
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(st, 0);
                try enc.setTensor(outs[0].outputTensor(), 1);
                try enc.setValue(QsTileVec16Params, &p, 2);
                const tg_x: u32 = @min(p.out_inner_v4, 256);
                const tg_y: u32 = @min(p.outer_rows, @max(@as(u32, 1), 256 / tg_x));
                try enc.dispatchThreads(.{ p.out_inner_v4, p.outer_rows, 1 }, .{ tg_x, tg_y, 1 });
            }
        };
        const out = encodeOpAlloc1(&.{src}, .{ .dims = out_dims[0..out_nd], .dt = src.meta().dtype }, V16Runner.run, .{ (src.gpuTensor() catch return -1), v16_params }) catch return -1;
        assignResult(res, out);
        return 0;
    }

    const fn_name: [:0]const u8 = switch (src.meta().dtype.byteSize()) {
        1 => "qs_tile_general_u8",
        2 => "qs_tile_general_u16",
        4 => "qs_tile_general_u32",
        8 => "qs_tile_general_u64",
        else => {
            return -1;
        },
    };
    const params: QsTileGeneralParams = .{
        .total = total,
        .ndim = @intCast(out_nd),
        .out_shape = out_dims,
        .in_shape = in_dims,
        .in_strides = in_strides,
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, st: ext.Tensor, p: QsTileGeneralParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(st, 0);
            try enc.setTensor(outs[0].outputTensor(), 1);
            try enc.setValue(QsTileGeneralParams, &p, 2);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    const out = encodeOpAlloc1(&.{src}, .{ .dims = out_dims[0..out_nd], .dt = src.meta().dtype }, Runner.run, .{ (src.gpuTensor() catch return -1), params, fn_name }) catch return -1;
    assignResult(res, out);
    return 0;
}

pub fn mlx_repeat_axis(res: *mlx_array, arr: mlx_array, repeats: c_int, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    const src = deviceBoxFromArr("repeat_axis", arr) orelse return -1;
    if (src.storage == .empty or repeats < 0) return -1;
    const nd: usize = src.meta().ndim;
    const ax = normAxis(axis, nd) orelse return -1;
    if (repeats == 0) {
        var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
        for (0..nd) |i| out_dims[i] = src.meta().shape[i];
        out_dims[ax] = 0;
        const out_empty = allocOutputBox(out_dims[0..nd], src.meta().dtype) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }
    if (repeats == 1) return mlx_array_set(res, arr);
    var exp_arr = mlx_array_new();
    defer _ = mlx_array_free(exp_arr);
    if (mlx_expand_dims(&exp_arr, arr, @intCast(ax + 1), s) != 0) return -1;
    var b_shape: [ext.types.MAX_DIMS]c_int = @splat(0);
    for (0..nd + 1) |i| {
        if (i <= ax) b_shape[i] = @intCast(src.meta().shape[i]) else if (i == ax + 1) b_shape[i] = repeats else b_shape[i] = @intCast(src.meta().shape[i - 1]);
    }
    var bcast = mlx_array_new();
    defer _ = mlx_array_free(bcast);
    if (mlx_broadcast_to(&bcast, exp_arr, &b_shape, nd + 1, s) != 0) return -1;
    var out_shape: [ext.types.MAX_DIMS]c_int = @splat(0);
    for (0..nd) |i| out_shape[i] = @intCast(src.meta().shape[i]);
    out_shape[ax] = std.math.mul(c_int, out_shape[ax], repeats) catch return failErr("[repeat] output axis size overflow");
    return mlx_reshape(res, bcast, &out_shape, nd, s);
}

pub fn mlx_repeat(res: *mlx_array, arr: mlx_array, repeats: c_int, s: mlx_stream) callconv(.c) c_int {
    const src = deviceBoxFromArr("repeat", arr) orelse return -1;
    if (src.storage == .empty) return failErr("[repeat] the array handle is empty");
    if (repeats < 0) return failErr("[repeat] Number of repeats cannot be negative");
    var flat = mlx_array_new();
    defer _ = mlx_array_free(flat);
    if (mlx_flatten(&flat, arr, 0, -1, s) != 0) return -1;
    return mlx_repeat_axis(res, flat, repeats, 0, s);
}

fn fillBitsFromF64(dt: ext.DType, val_f64: f64) u64 {
    return switch (dt) {
        .bool_ => if (val_f64 != 0.0) 1 else 0,
        .uint8 => safeFloatToInt(u8, val_f64),
        .int8 => @as(u8, @bitCast(safeFloatToInt(i8, val_f64))),
        .uint16 => safeFloatToInt(u16, val_f64),
        .int16 => @as(u16, @bitCast(safeFloatToInt(i16, val_f64))),
        .float16 => @as(u16, @bitCast(@as(f16, @floatCast(val_f64)))),
        .bfloat16 => ext.f32ToBf16(@floatCast(val_f64)),
        .uint32 => safeFloatToInt(u32, val_f64),
        .int32 => @as(u32, @bitCast(safeFloatToInt(i32, val_f64))),
        .float32 => @as(u32, @bitCast(@as(f32, @floatCast(val_f64)))),
        .uint64 => safeFloatToInt(u64, val_f64),
        .int64 => @bitCast(safeFloatToInt(i64, val_f64)),
    };
}

fn makeLazyFillBox(dims: []const i32, dt: ext.DType, bits: u64) ext.Error!*ArrayBox {
    const tmp_t = try ext.Tensor.initContiguous(null, 0, null, dims, dt);
    _ = std.math.cast(u32, tmp_t.elemCount()) orelse return ext.Error.InvalidShape;
    const spec = std.heap.c_allocator.create(LazyInitSpec) catch return ext.Error.OutOfMemory;
    errdefer std.heap.c_allocator.destroy(spec);
    spec.* = .{ .op = .{ .fill = .{ .bits = bits } } };
    return makeLazyInitBox(dims, dt, spec);
}

fn allocFillBoxConstant(dims: []const i32, dt: ext.DType, val_f64: f64, raw_bits_opt: ?u64) ext.Error!*ArrayBox {
    const tmp_t = try ext.Tensor.initContiguous(null, 0, null, dims, dt);
    const total = tmp_t.elemCount();
    if (total == 0) return allocOutputBox(dims, dt);
    const bits: u64 = raw_bits_opt orelse fillBitsFromF64(dt, val_f64);
    const plan = try stock_copy.planCopy(dt, dt, dims, &.{}, &.{}, 1, total, .Scalar, false);

    const RunnerFill = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, b: u64, pl: stock_copy.CopyPlan) ext.Error!void {
            return stock_copy.encodeFillScalar(ctx, enc, b, outs[0].outputTensor(), &pl);
        }
    };
    return encodeOpAlloc1(&.{}, .{ .dims = dims, .dt = dt }, RunnerFill.run, .{ bits, plan });
}

/// Allocate an uninitialized pooled array with zero GPU fill dispatch.
/// Callers MUST overwrite every read element before exposing slices to consumers
/// (e.g. KV cache growth where `[0..stored]` is copied immediately and `[stored..cap]` is never read).
///
/// Option 0 host-writable staging contract (Epic #464 Rev 2.8 §4.5):
/// Outside a Zig `tls_session`, `mlx_empty` acquires a GPU-idle pooled slab (condition (b):
/// `open_holds == 0 and gpu_holds == 0`). Host scatter callers MUST obtain the writable pointer
/// via `mlx_array_data_raw` (which calls `ensureHostWritable` -> `Hold.waitForReuse()`) and MUST
/// NEVER cast a read-only typed accessor such as `mlx_array_data_uint8`. Warm bucket hits return
/// previous bytes verbatim (unspecified contents); callers must write every byte later read by GPU.
pub fn mlx_empty(res: *mlx_array, shape: ?[*]const c_int, shape_num: usize, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    _ = s;
    if (shape_num > ext.types.MAX_DIMS) return -1;
    const dt = toQsDType(dtype) catch return -1;
    if (shape_num == 0) {
        const zero_bytes: [8]u8 = @splat(0);
        const scalar_arr = mlx_array_new_data(&zero_bytes, shape, 0, dtype);
        if (scalar_arr.ctx == null) return -1;
        assignResult(res, deviceBoxFromArr("empty", scalar_arr).?);
        return 0;
    }
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    const sp = shape orelse return -1;
    for (0..shape_num) |i| {
        if (sp[i] < 0) return -1;
        dims[i] = @intCast(sp[i]);
    }
    const out = allocOutputBox(dims[0..shape_num], dt) catch return -1;
    assignResult(res, out);
    return 0;
}

pub fn mlx_zeros(res: *mlx_array, shape: ?[*]const c_int, shape_num: usize, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    if (shape_num > ext.types.MAX_DIMS) return -1;
    if (dtype == .float64) {
        if (!isCpuStream(s)) return failErr("[zeros] float64 is not supported on the GPU");
        var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
        if (shape_num > 0) {
            const sp = shape orelse return -1;
            for (0..shape_num) |i| {
                if (sp[i] < 0) return -1;
                dims[i] = @intCast(sp[i]);
            }
        }
        const out = allocHostF64Box(dims[0..shape_num]) catch return -1;
        const nb = out.meta().nbytes();
        if (nb > 0) @memset(out.hostPtrAfterEnsure().?[0..nb], 0);
        assignLogicalResult(res, out);
        return 0;
    }
    const dt = toQsDType(dtype) catch return -1;
    // Fast path for 0-d scalar zero (e.g. `materializedOwnedCopy`): use TinyConstRing / const_arena
    // with zero GPU fill dispatch and zero RAW barrier on the consumer.
    if (shape_num == 0) {
        const zero_bytes: [8]u8 = @splat(0);
        const scalar_arr = mlx_array_new_data(&zero_bytes, shape, 0, dtype);
        if (scalar_arr.ctx == null) return -1;
        assignResult(res, deviceBoxFromArr("zeros", scalar_arr).?);
        return 0;
    }
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    const sp = shape orelse return -1;
    for (0..shape_num) |i| dims[i] = @intCast(sp[i]);
    const out = (if (tls_session == null)
        makeLazyFillBox(dims[0..shape_num], dt, 0)
    else
        allocFillBoxConstant(dims[0..shape_num], dt, 0.0, 0)) catch return -1;
    assignResult(res, out);
    return 0;
}

/// Stock's zeros_like(a, dtype): zeros of a's shape in `dtype`.
pub fn mlx_zeros_like_dtype(res: *mlx_array, a: mlx_array, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    const ab = logicalBoxFromArr("mlx_zeros_like_dtype", a) orelse return -1;
    if (ab.isEmpty()) return failErr("[zeros_like] the array handle is empty");
    var dims: [ext.types.MAX_DIMS]c_int = undefined;
    for (ab.meta().shapeSlice(), 0..) |d, i| dims[i] = d;
    return mlx_zeros(res, &dims, ab.meta().ndim, dtype, s);
}

pub fn mlx_zeros_like(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const ab = logicalBoxFromArr("mlx_zeros_like", a) orelse return -1;
    if (ab.isEmpty()) return failErr("[zeros_like] the array handle is empty");
    return mlx_zeros_like_dtype(res, a, ab.meta().dtype, s);
}

/// Stock's linspace (ops.cpp): one sample is start cast to `dtype`; otherwise, in float64 when
/// `dtype == float64` (CPU-only) or float32, t = arange(num) / (endpoint ? num - 1 : num), and
/// the result is astype((1 - t) * start + t * stop).
pub fn mlx_linspace_endpoint(res: *mlx_array, start: f64, stop: f64, num: c_int, endpoint: bool, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    if (num < 0) return failErr("[linspace] number of samples must be non-negative.");
    if (dtype == .float64) {
        if (!isCpuStream(s)) return failErr("[linspace] float64 is not supported on the GPU");
        const dims = [_]i32{@intCast(num)};
        const out = allocHostF64Box(&dims) catch return -1;
        if (num == 0) {
            assignLogicalResult(res, out);
            return 0;
        }
        const dst: [*]f64 = @ptrCast(@alignCast(out.hostPtrAfterEnsure().?));
        if (num == 1) {
            // Match stock ops.cpp: `astype(array({start}), dtype)` where `array({start})`
            // defaults to float32 before casting to float64.
            dst[0] = @floatCast(@as(f32, @floatCast(start)));
            assignLogicalResult(res, out);
            return 0;
        }
        const denom: f64 = @floatFromInt(if (endpoint) num - 1 else num);
        for (0..@intCast(num)) |i| {
            const t = @as(f64, @floatFromInt(i)) / denom;
            const t_bar = 1.0 - t;
            dst[i] = (t_bar * start) + (t * stop);
        }
        assignLogicalResult(res, out);
        return 0;
    }
    const start_f: f32 = @floatCast(start);
    if (num == 1) {
        const one = mlx_array_new_data(@ptrCast(&start_f), &[_]c_int{1}, 1, .float32);
        defer _ = mlx_array_free(one);
        return mlx_astype(res, one, dtype, s);
    }
    var tmp: [4]mlx_array = @splat(.{});
    defer for (tmp) |t| {
        _ = mlx_array_free(t);
    };
    const denom: f32 = @floatFromInt(if (endpoint) num - 1 else num);
    const stop_f: f32 = @floatCast(stop);
    tmp[0] = mlx_array_new_float(denom);
    tmp[1] = mlx_array_new_float(1.0);
    tmp[2] = mlx_array_new_float(start_f);
    tmp[3] = mlx_array_new_float(stop_f);
    var ar = mlx_array_new();
    defer _ = mlx_array_free(ar);
    if (mlx_arange(&ar, 0, @floatFromInt(num), 1, .float32, s) != 0) return -1;
    var t = mlx_array_new();
    defer _ = mlx_array_free(t);
    if (mlx_divide(&t, ar, tmp[0], s) != 0) return -1;
    var t_bar = mlx_array_new();
    defer _ = mlx_array_free(t_bar);
    if (mlx_subtract(&t_bar, tmp[1], t, s) != 0) return -1;
    var lo = mlx_array_new();
    defer _ = mlx_array_free(lo);
    if (mlx_multiply(&lo, t_bar, tmp[2], s) != 0) return -1;
    var hi = mlx_array_new();
    defer _ = mlx_array_free(hi);
    if (mlx_multiply(&hi, t, tmp[3], s) != 0) return -1;
    var sum = mlx_array_new();
    defer _ = mlx_array_free(sum);
    if (mlx_add(&sum, lo, hi, s) != 0) return -1;
    return mlx_astype(res, sum, dtype, s);
}

pub fn mlx_linspace(res: *mlx_array, start: f64, stop: f64, num: c_int, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    return mlx_linspace_endpoint(res, start, stop, num, true, dtype, s);
}

pub fn mlx_ones(res: *mlx_array, shape: ?[*]const c_int, shape_num: usize, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    _ = s;
    if (shape_num > ext.types.MAX_DIMS) return -1;
    const dt = toQsDType(dtype) catch return -1;
    if (shape_num == 0) {
        var one_bytes: [8]u8 = @splat(0);
        switch (dt) {
            .bool_, .uint8, .int8 => one_bytes[0] = 1,
            .uint16, .int16 => std.mem.writeInt(u16, one_bytes[0..2], 1, .little),
            .float16 => std.mem.writeInt(u16, one_bytes[0..2], @bitCast(@as(f16, 1.0)), .little),
            .bfloat16 => std.mem.writeInt(u16, one_bytes[0..2], ext.f32ToBf16(1.0), .little),
            .uint32, .int32 => std.mem.writeInt(u32, one_bytes[0..4], 1, .little),
            .float32 => std.mem.writeInt(u32, one_bytes[0..4], @bitCast(@as(f32, 1.0)), .little),
            .uint64, .int64 => std.mem.writeInt(u64, one_bytes[0..8], 1, .little),
        }
        const scalar_arr = mlx_array_new_data(&one_bytes, shape, 0, dtype);
        if (scalar_arr.ctx == null) return -1;
        assignResult(res, deviceBoxFromArr("ones", scalar_arr).?);
        return 0;
    }
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    const sp = shape orelse return -1;
    for (0..shape_num) |i| dims[i] = @intCast(sp[i]);
    const out = (if (tls_session == null)
        makeLazyFillBox(dims[0..shape_num], dt, fillBitsFromF64(dt, 1.0))
    else
        allocFillBoxConstant(dims[0..shape_num], dt, 1.0, null)) catch return -1;
    assignResult(res, out);
    return 0;
}

pub fn mlx_ones_like_dtype(res: *mlx_array, a: mlx_array, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    const ab = deviceBoxFromArr("ones_like_dtype", a) orelse return -1;
    if (ab.storage == .empty) return failErr("[ones_like] the array handle is empty");
    var dims: [ext.types.MAX_DIMS]c_int = undefined;
    for (ab.meta().shapeSlice(), 0..) |d, i| dims[i] = d;
    return mlx_ones(res, &dims, ab.meta().ndim, dtype, s);
}

pub fn mlx_ones_like(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const ab = deviceBoxFromArr("ones_like", a) orelse return -1;
    if (ab.storage == .empty) return failErr("[ones_like] the array handle is empty");
    return mlx_ones_like_dtype(res, a, fromQsDType(ab.meta().dtype), s);
}

fn triIdxDType(start: i64, stop: i64) mlx_dtype {
    const min32: i64 = std.math.minInt(i32);
    const max32: i64 = std.math.maxInt(i32);
    return if (start >= min32 and start <= max32 and stop >= min32 and stop <= max32) .int32 else .int64;
}

/// Stock's matrix_transpose (ops.cpp): swaps the last two axes; refuses < 2-D inputs.
pub fn mlx_matrix_transpose(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_matrix_transpose", a) orelse return -1;
    if (src.isEmpty()) return failErr("[matrix_transpose] the array handle is empty");
    if (src.meta().dtype == .complex64) return failErr("[matrix_transpose] complex64 is not supported");
    if (src.meta().dtype == .float64 and !isCpuStream(s)) return failErr("[matrix_transpose] float64 is not supported on the GPU");
    const nd = src.meta().ndim;
    if (nd < 2) return failErr("[matrix_transpose] Input array must have at least 2 dimensions.");
    var axes: [ext.types.MAX_DIMS]c_int = @splat(0);
    for (0..nd) |i| axes[i] = @intCast(i);
    axes[nd - 2] = @intCast(nd - 1);
    axes[nd - 1] = @intCast(nd - 2);
    return mlx_transpose_axes(res, a, &axes, nd, s);
}

pub fn mlx_atleast_1d(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_atleast_1d", a) orelse return -1;
    if (src.isEmpty()) return failErr("[atleast_1d] the array handle is empty");
    if (src.meta().dtype == .complex64) return failErr("[atleast_1d] complex64 is not supported");
    if (src.meta().ndim == 0) {
        const shp = [_]c_int{1};
        return mlx_reshape(res, a, &shp, 1, s);
    }
    return mlx_array_set(res, a);
}

pub fn mlx_atleast_2d(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_atleast_2d", a) orelse return -1;
    if (src.isEmpty()) return failErr("[atleast_2d] the array handle is empty");
    if (src.meta().dtype == .complex64) return failErr("[atleast_2d] complex64 is not supported");
    return switch (src.meta().ndim) {
        0 => mlx_reshape(res, a, &[_]c_int{ 1, 1 }, 2, s),
        1 => mlx_reshape(res, a, &[_]c_int{ 1, @intCast(src.meta().shape[0]) }, 2, s),
        else => mlx_array_set(res, a),
    };
}

pub fn mlx_atleast_3d(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_atleast_3d", a) orelse return -1;
    if (src.isEmpty()) return failErr("[atleast_3d] the array handle is empty");
    if (src.meta().dtype == .complex64) return failErr("[atleast_3d] complex64 is not supported");
    return switch (src.meta().ndim) {
        0 => mlx_reshape(res, a, &[_]c_int{ 1, 1, 1 }, 3, s),
        1 => mlx_reshape(res, a, &[_]c_int{ 1, @intCast(src.meta().shape[0]), 1 }, 3, s),
        2 => mlx_reshape(res, a, &[_]c_int{ @intCast(src.meta().shape[0]), @intCast(src.meta().shape[1]), 1 }, 3, s),
        else => mlx_array_set(res, a),
    };
}

/// Stock's flip (ops.cpp): reverses order along every axis listed in `axes` via negative-stride slice.
/// Duplicate axes are idempotent (reversed once), matching stock's overwrite loop.
pub fn mlx_flip_axes(res: *mlx_array, a: mlx_array, axes: ?[*]const c_int, axes_num: usize, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_flip_axes", a) orelse return -1;
    if (src.isEmpty()) return failErr("[flip] the array handle is empty");
    if (src.meta().dtype == .complex64) return failErr("[flip] complex64 is not supported");
    if (src.meta().dtype == .float64 and !isCpuStream(s)) return failErr("[flip] float64 is not supported on the GPU");
    if (axes_num == 0) return mlx_array_set(res, a);
    const ap = axes orelse return failErr("[flip] axes pointer is null");
    const nd: usize = src.meta().ndim;
    var starts: [ext.types.MAX_DIMS]c_int = @splat(0);
    var stops: [ext.types.MAX_DIMS]c_int = @splat(0);
    var strides: [ext.types.MAX_DIMS]c_int = @splat(1);
    for (0..nd) |d| stops[d] = @intCast(src.meta().shape[d]);
    for (0..axes_num) |i| {
        const ax = normAxis(ap[i], nd) orelse return failErr("[flip] Invalid axis for array dimensions.");
        const dim: c_int = @intCast(src.meta().shape[ax]);
        starts[ax] = dim - 1;
        stops[ax] = -dim - 1;
        strides[ax] = -1;
    }
    return mlx_slice(res, a, &starts, nd, &stops, nd, &strides, nd, s);
}

pub fn mlx_flip_axis(res: *mlx_array, a: mlx_array, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_flip_axis", a) orelse return -1;
    if (src.isEmpty()) return failErr("[flip] the array handle is empty");
    if (src.meta().dtype == .complex64) return failErr("[flip] complex64 is not supported");
    if (src.meta().dtype == .float64 and !isCpuStream(s)) return failErr("[flip] float64 is not supported on the GPU");
    const ax = [_]c_int{axis};
    return mlx_flip_axes(res, a, &ax, 1, s);
}

pub fn mlx_flip(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_flip", a) orelse return -1;
    if (src.isEmpty()) return failErr("[flip] the array handle is empty");
    if (src.meta().dtype == .complex64) return failErr("[flip] complex64 is not supported");
    if (src.meta().dtype == .float64 and !isCpuStream(s)) return failErr("[flip] float64 is not supported on the GPU");
    const nd: usize = src.meta().ndim;
    var axes: [ext.types.MAX_DIMS]c_int = undefined;
    for (0..nd) |d| axes[d] = @intCast(d);
    return mlx_flip_axes(res, a, if (nd > 0) &axes else null, nd, s);
}

/// Stock's diff (ops.cpp): n-th discrete difference along `axis`.
pub fn mlx_diff(res: *mlx_array, a: mlx_array, n: c_int, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    const src = deviceBoxFromArr("diff", a) orelse return -1;
    if (src.storage == .empty) return failErr("[diff] the array handle is empty");
    const nd: usize = src.meta().ndim;
    const ax = normAxis(axis, nd) orelse return failErr("[diff] Axis is out of bounds for the array.");
    if (n < 0) return failErr("[diff] Order `n` must be non-negative.");
    if (n == 0) return mlx_array_set(res, a);

    var cur = mlx_array_new();
    defer _ = mlx_array_free(cur);
    if (mlx_array_set(&cur, a) != 0) return -1;

    var stops: [ext.types.MAX_DIMS]c_int = @splat(0);
    for (0..nd) |d| stops[d] = @intCast(src.meta().shape[d]);
    const strides: [ext.types.MAX_DIMS]c_int = @splat(1);
    var cur_len: c_int = stops[ax];

    var step_i: c_int = 0;
    while (step_i < n) : (step_i += 1) {
        if (cur_len == 0) break;
        var upper_starts: [ext.types.MAX_DIMS]c_int = @splat(0);
        upper_starts[ax] = 1;
        var upper_stops = stops;
        upper_stops[ax] = cur_len;
        var upper = mlx_array_new();
        defer _ = mlx_array_free(upper);
        if (mlx_slice(&upper, cur, &upper_starts, nd, &upper_stops, nd, &strides, nd, s) != 0) return -1;

        const lower_starts: [ext.types.MAX_DIMS]c_int = @splat(0);
        var lower_stops = stops;
        lower_stops[ax] = cur_len - 1;
        var lower = mlx_array_new();
        defer _ = mlx_array_free(lower);
        if (mlx_slice(&lower, cur, &lower_starts, nd, &lower_stops, nd, &strides, nd, s) != 0) return -1;

        var next = mlx_array_new();
        if (mlx_subtract(&next, upper, lower, s) != 0) {
            _ = mlx_array_free(next);
            return -1;
        }
        _ = mlx_array_free(cur);
        cur = next;
        cur_len -= 1;
    }
    return mlx_array_set(res, cur);
}

pub fn mlx_median_axis(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    const ax = [_]c_int{axis};
    return mlx_median_axes(res, a, &ax, 1, keepdims, s);
}

pub fn mlx_median(res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    const src = deviceBoxFromArr("median", a) orelse return -1;
    if (src.storage == .empty) return failErr("[median] the array handle is empty");
    const nd: usize = src.meta().ndim;
    var all_axes: [ext.types.MAX_DIMS]c_int = undefined;
    for (0..nd) |d| all_axes[d] = @intCast(d);
    return mlx_median_axes(res, a, if (nd > 0) &all_axes else null, nd, keepdims, s);
}

fn pr3IdxDType(start: i64, stop: i64) mlx_dtype {
    const min32: i64 = std.math.minInt(i32);
    const max32: i64 = std.math.maxInt(i32);
    return if (start >= min32 and start <= max32 and stop >= min32 and stop <= max32) .int32 else .int64;
}

/// Stock's tri (ops.cpp): N x M array with ones at and below the k-th diagonal and zeros elsewhere.
/// Negative n or m clamp to 0, matching stock's arange(n)/arange(-k, m-k).
pub fn mlx_tri(res: *mlx_array, n: c_int, m: c_int, k: c_int, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    _ = toQsDType(dtype) catch return -1;
    const rn: i64 = @max(@as(i64, n), 0);
    const rm: i64 = @max(@as(i64, m), 0);
    const k64: i64 = k;
    const dims = [_]c_int{ @intCast(rn), @intCast(rm) };
    if (rn == 0 or rm == 0 or k64 <= -rn) return mlx_zeros(res, &dims, 2, dtype, s);
    if (k64 >= rm - 1) return mlx_ones(res, &dims, 2, dtype, s);

    const r_start: i64 = -k64;
    const r_stop: i64 = rm - k64;
    const idx_dt = pr3IdxDType(r_start, r_stop);

    var l_1d = mlx_array_new();
    defer _ = mlx_array_free(l_1d);
    if (mlx_arange(&l_1d, 0.0, @floatFromInt(rn), 1.0, idx_dt, s) != 0) return -1;
    var l = mlx_array_new();
    defer _ = mlx_array_free(l);
    if (mlx_expand_dims(&l, l_1d, 1, s) != 0) return -1;

    var r_1d = mlx_array_new();
    defer _ = mlx_array_free(r_1d);
    if (mlx_arange(&r_1d, @floatFromInt(r_start), @floatFromInt(r_stop), 1.0, idx_dt, s) != 0) return -1;
    var r = mlx_array_new();
    defer _ = mlx_array_free(r);
    if (mlx_expand_dims(&r, r_1d, 0, s) != 0) return -1;

    var mask = mlx_array_new();
    defer _ = mlx_array_free(mask);
    if (mlx_greater_equal(&mask, l, r, s) != 0) return -1;
    if (dtype == .bool_) return mlx_array_set(res, mask);
    return mlx_astype(res, mask, dtype, s);
}

/// Stock's diagonal (ops.cpp): extracts diagonals along (axis1, axis2) with `offset`, placing
/// the diagonal dimension last after the remaining axes in their original order.
pub fn mlx_diagonal(res: *mlx_array, a: mlx_array, offset: c_int, axis1: c_int, axis2: c_int, s: mlx_stream) callconv(.c) c_int {
    const src = deviceBoxFromArr("diagonal", a) orelse return -1;
    if (src.storage == .empty) return failErr("[diagonal] the array handle is empty");
    const nd: usize = src.meta().ndim;
    if (nd < 2) return failErr("[diagonal] requires an array of at least two dimensions");
    const ax1 = normAxis(axis1, nd) orelse return failErr("[diagonal] Invalid axis1 for array dimensions.");
    const ax2 = normAxis(axis2, nd) orelse return failErr("[diagonal] Invalid axis2 for array dimensions.");
    if (ax1 == ax2) return failErr("[diagonal] axis1 and axis2 cannot be the same axis");

    const h: i64 = src.meta().shape[ax1];
    const w: i64 = src.meta().shape[ax2];
    const off64: i64 = offset;
    const off1: i64 = @max(-off64, 0);
    const off2: i64 = @max(off64, 0);
    const diag_size: i64 = @max(@as(i64, 0), @min(h - off1, w - off2));

    var perm: [ext.types.MAX_DIMS]c_int = undefined;
    var flat_dims: [ext.types.MAX_DIMS]c_int = undefined;
    var out_dims: [ext.types.MAX_DIMS]i32 = undefined;
    var k: usize = 0;
    for (0..nd) |d| {
        if (d == ax1 or d == ax2) continue;
        perm[k] = @intCast(d);
        flat_dims[k] = @intCast(src.meta().shape[d]);
        out_dims[k] = src.meta().shape[d];
        k += 1;
    }
    perm[k] = @intCast(ax1);
    perm[k + 1] = @intCast(ax2);
    out_dims[k] = std.math.cast(i32, diag_size) orelse return failErr("[diagonal] diagonal length overflow");

    if (diag_size == 0 or src.meta().elemCount() == 0) {
        const out_empty = allocOutputBox(out_dims[0 .. k + 1], src.meta().dtype) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }

    const hw = std.math.mul(i64, h, w) catch return failErr("[diagonal] matrix plane size overflow");
    flat_dims[k] = std.math.cast(c_int, hw) orelse return failErr("[diagonal] matrix plane size overflow");

    var moved = mlx_array_new();
    defer _ = mlx_array_free(moved);
    if (mlx_transpose_axes(&moved, a, &perm, nd, s) != 0) return -1;

    var flat_hw = mlx_array_new();
    defer _ = mlx_array_free(flat_hw);
    if (mlx_reshape(&flat_hw, moved, &flat_dims, k + 1, s) != 0) return -1;

    const start_idx: i64 = off1 * w + off2;
    const step_idx: i64 = w + 1;
    const stop_idx: i64 = start_idx + (diag_size - 1) * step_idx + 1;
    const idx_dt = pr3IdxDType(start_idx, stop_idx);

    var flat_idx = mlx_array_new();
    defer _ = mlx_array_free(flat_idx);
    if (mlx_arange(&flat_idx, @floatFromInt(start_idx), @floatFromInt(stop_idx), @floatFromInt(step_idx), idx_dt, s) != 0) return -1;
    return mlx_take_axis(res, flat_hw, flat_idx, -1, s);
}

/// Stock's diag (ops.cpp): extracts k-th diagonal from a 2-D array, or constructs an
/// (L + |k|) x (L + |k|) matrix with a 1-D array on its k-th diagonal.
pub fn mlx_diag(res: *mlx_array, a: mlx_array, k: c_int, s: mlx_stream) callconv(.c) c_int {
    const src = deviceBoxFromArr("diag", a) orelse return -1;
    if (src.storage == .empty) return failErr("[diag] the array handle is empty");
    const nd: usize = src.meta().ndim;
    if (nd == 2) return mlx_diagonal(res, a, k, 0, 1, s);
    if (nd != 1) return failErr("[diag] Input must be 1- or 2-d.");

    const len64: i64 = src.meta().shape[0];
    const k64: i64 = k;
    const abs_k: i64 = if (k64 < 0) -k64 else k64;
    const n64 = std.math.add(i64, len64, abs_k) catch return failErr("[diag] output matrix size overflow");
    const n_c = std.math.cast(c_int, n64) orelse return failErr("[diag] output matrix size overflow");
    const dt = fromQsDType(src.meta().dtype);
    if (len64 == 0) {
        const dims = [_]c_int{ n_c, n_c };
        return mlx_zeros(res, &dims, 2, dt, s);
    }

    const r_start: i64 = -k64;
    const r_stop: i64 = n64 - k64;
    const idx_dt = pr3IdxDType(r_start, r_stop);

    var rows_1d = mlx_array_new();
    defer _ = mlx_array_free(rows_1d);
    if (mlx_arange(&rows_1d, 0.0, @floatFromInt(n64), 1.0, idx_dt, s) != 0) return -1;
    var rows = mlx_array_new();
    defer _ = mlx_array_free(rows);
    if (mlx_expand_dims(&rows, rows_1d, 1, s) != 0) return -1;

    var cols_1d = mlx_array_new();
    defer _ = mlx_array_free(cols_1d);
    if (mlx_arange(&cols_1d, @floatFromInt(r_start), @floatFromInt(r_stop), 1.0, idx_dt, s) != 0) return -1;
    var cols = mlx_array_new();
    defer _ = mlx_array_free(cols);
    if (mlx_expand_dims(&cols, cols_1d, 0, s) != 0) return -1;

    var mask = mlx_array_new();
    defer _ = mlx_array_free(mask);
    if (mlx_equal(&mask, rows, cols, s) != 0) return -1;

    const r0: i64 = @max(-k64, 0);
    var raw_idx = mlx_array_new();
    defer _ = mlx_array_free(raw_idx);
    if (mlx_arange(&raw_idx, @floatFromInt(-r0), @floatFromInt(n64 - r0), 1.0, .int32, s) != 0) return -1;
    const lo_val: i32 = 0;
    const hi_val: i32 = @intCast(len64 - 1);
    const lo_arr = mlx_array_new_data(@ptrCast(&lo_val), &[_]c_int{}, 0, .int32);
    if (lo_arr.ctx == null) return -1;
    defer _ = mlx_array_free(lo_arr);
    const hi_arr = mlx_array_new_data(@ptrCast(&hi_val), &[_]c_int{}, 0, .int32);
    if (hi_arr.ctx == null) return -1;
    defer _ = mlx_array_free(hi_arr);
    var clamped_lo = mlx_array_new();
    defer _ = mlx_array_free(clamped_lo);
    if (mlx_maximum(&clamped_lo, raw_idx, lo_arr, s) != 0) return -1;
    var clamped = mlx_array_new();
    defer _ = mlx_array_free(clamped);
    if (mlx_minimum(&clamped, clamped_lo, hi_arr, s) != 0) return -1;
    var idx_col = mlx_array_new();
    defer _ = mlx_array_free(idx_col);
    if (mlx_expand_dims(&idx_col, clamped, 1, s) != 0) return -1;

    var vals = mlx_array_new();
    defer _ = mlx_array_free(vals);
    if (mlx_take_axis(&vals, a, idx_col, 0, s) != 0) return -1;

    var zero = mlx_array_new();
    defer _ = mlx_array_free(zero);
    if (mlx_zeros(&zero, null, 0, dt, s) != 0) return -1;
    return mlx_where(res, mask, vals, zero, s);
}

/// Stock's trace (ops.cpp): sum(astype(diagonal(a, offset, axis1, axis2), dtype), axis=-1).
pub fn mlx_trace_axes(res: *mlx_array, a: mlx_array, offset: c_int, axis1: c_int, axis2: c_int, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    _ = toQsDType(dtype) catch return -1;
    var diag_arr = mlx_array_new();
    defer _ = mlx_array_free(diag_arr);
    if (mlx_diagonal(&diag_arr, a, offset, axis1, axis2, s) != 0) return -1;
    var casted = mlx_array_new();
    defer _ = mlx_array_free(casted);
    if (mlx_astype(&casted, diag_arr, dtype, s) != 0) return -1;
    return mlx_sum_axis(res, casted, -1, false, s);
}

pub fn mlx_trace(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const src = deviceBoxFromArr("trace", a) orelse return -1;
    if (src.storage == .empty) return failErr("[trace] the array handle is empty");
    return mlx_trace_axes(res, a, 0, 0, 1, fromQsDType(src.meta().dtype), s);
}

fn runIsSignedInf(comptime op_name: []const u8, comptime negative: bool, res: *mlx_array, a: mlx_array, s: mlx_stream) c_int {
    const ab = deviceBoxFromArr(op_name, a) orelse return -1;
    if (ab.storage == .empty) return failErr("[" ++ op_name ++ "] the array handle is empty");
    if (!isFloatDType(ab.meta().dtype)) {
        var dims: [ext.types.MAX_DIMS]c_int = undefined;
        for (ab.meta().shapeSlice(), 0..) |d, i| dims[i] = d;
        return mlx_zeros(res, &dims, ab.meta().ndim, .bool_, s);
    }
    const inf_val: f64 = if (negative) -std.math.inf(f64) else std.math.inf(f64);
    const inf_arr = floatScalar(inf_val, ab.meta().dtype);
    if (inf_arr.ctx == null) return -1;
    defer _ = mlx_array_free(inf_arr);
    return mlx_equal(res, a, inf_arr, s);
}

pub fn mlx_isposinf(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    return runIsSignedInf("isposinf", false, res, a, s);
}

pub fn mlx_isneginf(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    return runIsSignedInf("isneginf", true, res, a, s);
}

pub fn mlx_isinf(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const ab = deviceBoxFromArr("isinf", a) orelse return -1;
    if (ab.storage == .empty) return failErr("[isinf] the array handle is empty");
    if (!isFloatDType(ab.meta().dtype)) {
        var dims: [ext.types.MAX_DIMS]c_int = undefined;
        for (ab.meta().shapeSlice(), 0..) |d, i| dims[i] = d;
        return mlx_zeros(res, &dims, ab.meta().ndim, .bool_, s);
    }
    var pos = mlx_array_new();
    defer _ = mlx_array_free(pos);
    if (mlx_isposinf(&pos, a, s) != 0) return -1;
    var neg = mlx_array_new();
    defer _ = mlx_array_free(neg);
    if (mlx_isneginf(&neg, a, s) != 0) return -1;
    return mlx_logical_or(res, pos, neg, s);
}

/// Stock's nan_to_num (ops.cpp): replaces NaN, +inf, -inf in floating-point arrays while
/// returning integer/bool arrays unchanged. Default posinf/neginf are +/- max finite value of dtype.
pub fn mlx_nan_to_num(
    res: *mlx_array,
    a: mlx_array,
    nan: f32,
    posinf: mlx_optional_float,
    neginf: mlx_optional_float,
    s: mlx_stream,
) callconv(.c) c_int {
    const ab = deviceBoxFromArr("nan_to_num", a) orelse return -1;
    if (ab.storage == .empty) return failErr("[nan_to_num] the array handle is empty");
    const dt = ab.meta().dtype;
    if (!isFloatDType(dt)) return mlx_array_set(res, a);

    const max_fin: f64 = switch (dt) {
        .float32 => @as(f64, std.math.floatMax(f32)),
        .float16 => @as(f64, std.math.floatMax(f16)),
        .bfloat16 => @as(f64, ext.types.bf16ToF32(0x7f7f)),
        else => unreachable,
    };
    const pos_val: f64 = if (posinf.has_value) @as(f64, posinf.value) else max_fin;
    const neg_val: f64 = if (neginf.has_value) @as(f64, neginf.value) else -max_fin;

    const nan_arr = floatScalar(@as(f64, nan), dt);
    if (nan_arr.ctx == null) return -1;
    defer _ = mlx_array_free(nan_arr);
    const pos_arr = floatScalar(pos_val, dt);
    if (pos_arr.ctx == null) return -1;
    defer _ = mlx_array_free(pos_arr);
    const neg_arr = floatScalar(neg_val, dt);
    if (neg_arr.ctx == null) return -1;
    defer _ = mlx_array_free(neg_arr);

    var m_nan = mlx_array_new();
    defer _ = mlx_array_free(m_nan);
    if (mlx_isnan(&m_nan, a, s) != 0) return -1;
    var step1 = mlx_array_new();
    defer _ = mlx_array_free(step1);
    if (mlx_where(&step1, m_nan, nan_arr, a, s) != 0) return -1;

    var m_pos = mlx_array_new();
    defer _ = mlx_array_free(m_pos);
    if (mlx_isposinf(&m_pos, a, s) != 0) return -1;
    var step2 = mlx_array_new();
    defer _ = mlx_array_free(step2);
    if (mlx_where(&step2, m_pos, pos_arr, step1, s) != 0) return -1;

    var m_neg = mlx_array_new();
    defer _ = mlx_array_free(m_neg);
    if (mlx_isneginf(&m_neg, a, s) != 0) return -1;
    return mlx_where(res, m_neg, neg_arr, step2, s);
}

/// Stock's eye (ops.cpp): N x M matrix with ones on the k-th diagonal (col - row == k) and zeros elsewhere.
pub fn mlx_eye(res: *mlx_array, n: c_int, m: c_int, k: c_int, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    if (n < 0 or m < 0) return failErr("[eye] N and M must be positive integers.");
    _ = toQsDType(dtype) catch return -1;
    const dims = [_]c_int{ n, m };
    const n64: i64 = n;
    const m64: i64 = m;
    const k64: i64 = k;
    if (n == 0 or m == 0 or k64 >= m64 or -k64 >= n64) {
        return mlx_zeros(res, &dims, 2, dtype, s);
    }
    const r_start: i64 = -k64;
    const r_stop: i64 = m64 - k64;
    const idx_dt = triIdxDType(r_start, r_stop);

    var rows_1d = mlx_array_new();
    defer _ = mlx_array_free(rows_1d);
    if (mlx_arange(&rows_1d, 0.0, @floatFromInt(n64), 1.0, idx_dt, s) != 0) return -1;
    var rows = mlx_array_new();
    defer _ = mlx_array_free(rows);
    if (mlx_expand_dims(&rows, rows_1d, 1, s) != 0) return -1;

    var cols_1d = mlx_array_new();
    defer _ = mlx_array_free(cols_1d);
    if (mlx_arange(&cols_1d, @floatFromInt(r_start), @floatFromInt(r_stop), 1.0, idx_dt, s) != 0) return -1;
    var cols = mlx_array_new();
    defer _ = mlx_array_free(cols);
    if (mlx_expand_dims(&cols, cols_1d, 0, s) != 0) return -1;

    var mask = mlx_array_new();
    defer _ = mlx_array_free(mask);
    if (mlx_equal(&mask, rows, cols, s) != 0) return -1;
    if (dtype == .bool_) return mlx_array_set(res, mask);
    return mlx_astype(res, mask, dtype, s);
}

fn runTriMask(comptime is_upper: bool, res: *mlx_array, x: mlx_array, k: c_int, s: mlx_stream) c_int {
    const op_name = if (is_upper) "triu" else "tril";
    const src = deviceBoxFromArr(op_name, x) orelse return -1;
    if (src.storage == .empty) return failErr("[" ++ op_name ++ "] the array handle is empty");
    const nd: usize = src.meta().ndim;
    if (nd < 2) return failErr("[" ++ op_name ++ "] array must be at least 2-D");
    if (src.meta().elemCount() == 0) return mlx_copy(res, x, s);

    const h: i64 = src.meta().shape[nd - 2];
    const w: i64 = src.meta().shape[nd - 1];
    const k64: i64 = k;
    if (!is_upper) {
        if (k64 >= w - 1) return mlx_copy(res, x, s);
        if (k64 <= -h) return mlx_zeros_like(res, x, s);
    } else {
        if (k64 <= -(h - 1)) return mlx_copy(res, x, s);
        if (k64 >= w) return mlx_zeros_like(res, x, s);
    }

    const r_start: i64 = -k64;
    const r_stop: i64 = w - k64;
    const idx_dt = triIdxDType(r_start, r_stop);

    var l_1d = mlx_array_new();
    defer _ = mlx_array_free(l_1d);
    if (mlx_arange(&l_1d, 0.0, @floatFromInt(h), 1.0, idx_dt, s) != 0) return -1;
    var l = mlx_array_new();
    defer _ = mlx_array_free(l);
    if (mlx_expand_dims(&l, l_1d, 1, s) != 0) return -1;

    var r_1d = mlx_array_new();
    defer _ = mlx_array_free(r_1d);
    if (mlx_arange(&r_1d, @floatFromInt(r_start), @floatFromInt(r_stop), 1.0, idx_dt, s) != 0) return -1;
    var r = mlx_array_new();
    defer _ = mlx_array_free(r);
    if (mlx_expand_dims(&r, r_1d, 0, s) != 0) return -1;

    var mask = mlx_array_new();
    defer _ = mlx_array_free(mask);
    const cmp_rc = if (is_upper) mlx_less_equal(&mask, l, r, s) else mlx_greater_equal(&mask, l, r, s);
    if (cmp_rc != 0) return -1;

    var zero = mlx_array_new();
    defer _ = mlx_array_free(zero);
    if (mlx_zeros(&zero, null, 0, fromQsDType(src.meta().dtype), s) != 0) return -1;
    return mlx_where(res, mask, x, zero, s);
}

pub fn mlx_tril(res: *mlx_array, x: mlx_array, k: c_int, s: mlx_stream) callconv(.c) c_int {
    return runTriMask(false, res, x, k, s);
}

pub fn mlx_triu(res: *mlx_array, x: mlx_array, k: c_int, s: mlx_stream) callconv(.c) c_int {
    return runTriMask(true, res, x, k, s);
}

fn isDynamicInRecordOnlySession(vb: *ArrayBox, sess: *const ActiveSession) bool {
    if (vb.isLazy()) return false;
    const rb = vb.rootBox();
    const in_cap_arena = if (sess.arena) |ar| (rb._tensor_raw.mtlBuf() == ar.buf.raw) else false;
    return in_cap_arena or rb._tensor_raw.patchId() != null or rb.hasWriteEpochInActiveRuntime();
}

/// Convert a 1-element scalar `LogicalBox` to raw target-dtype bits on CPU without launching a GPU
/// `castBox` dispatch (eliminates stale GPU memory reads inside `NativeDirectSession` and avoids
/// spurious `non_recordable` aborts inside `NativeGraph`).
fn readScalarBitsAsDType(vb: *LogicalBox, target_dt: ext.DType) ext.Error!u64 {
    if (vb.isEmpty() or vb.meta().elemCount() != 1) return ext.Error.InvalidShape;
    try vb.ensureHostReadable();
    const p = vb.hostPtrAfterEnsure() orelse return ext.Error.InvalidShape;
    if (vb.meta().dtype == .float64) {
        const v: f64 = @bitCast(std.mem.readInt(u64, p[0..8], .little));
        var out_buf: [8]u8 = @splat(0);
        writeElemFromF64(&out_buf, 0, target_dt, v);
        return std.mem.readInt(u64, &out_buf, .little);
    }
    const src_dt = try toQsDType(vb.meta().dtype);
    if (src_dt == target_dt) {
        var raw_bits: u64 = 0;
        const bs = target_dt.byteSize();
        for (0..bs) |i| raw_bits |= @as(u64, p[i]) << @intCast(i * 8);
        return raw_bits;
    }
    if (!isFloatDType(src_dt) and !isFloatDType(target_dt)) {
        const is_signed_src = (src_dt == .int8 or src_dt == .int16 or src_dt == .int32 or src_dt == .int64);
        if (is_signed_src) {
            const sv: i64 = switch (src_dt) {
                .int8 => @as(i8, @bitCast(p[0])),
                .int16 => std.mem.readInt(i16, p[0..2], .little),
                .int32 => std.mem.readInt(i32, p[0..4], .little),
                .int64 => std.mem.readInt(i64, p[0..8], .little),
                else => unreachable,
            };
            return switch (target_dt) {
                .bool_ => if (sv != 0) 1 else 0,
                .uint8 => @as(u8, @truncate(@as(u64, @bitCast(sv)))),
                .int8 => @as(u8, @bitCast(@as(i8, @truncate(sv)))),
                .uint16 => @as(u16, @truncate(@as(u64, @bitCast(sv)))),
                .int16 => @as(u16, @bitCast(@as(i16, @truncate(sv)))),
                .uint32 => @as(u32, @truncate(@as(u64, @bitCast(sv)))),
                .int32 => @as(u32, @bitCast(@as(i32, @truncate(sv)))),
                .uint64 => @as(u64, @bitCast(sv)),
                .int64 => @as(u64, @bitCast(sv)),
                else => unreachable,
            };
        } else {
            const uv: u64 = switch (src_dt) {
                .bool_ => if (p[0] != 0) 1 else 0,
                .uint8 => p[0],
                .uint16 => std.mem.readInt(u16, p[0..2], .little),
                .uint32 => std.mem.readInt(u32, p[0..4], .little),
                .uint64 => std.mem.readInt(u64, p[0..8], .little),
                else => unreachable,
            };
            return switch (target_dt) {
                .bool_ => if (uv != 0) 1 else 0,
                .uint8 => @as(u8, @truncate(uv)),
                .int8 => @as(u8, @truncate(uv)),
                .uint16 => @as(u16, @truncate(uv)),
                .int16 => @as(u16, @truncate(uv)),
                .uint32 => @as(u32, @truncate(uv)),
                .int32 => @as(u32, @truncate(uv)),
                .uint64 => uv,
                .int64 => uv,
                else => unreachable,
            };
        }
    }
    const vf: f64 = switch (src_dt) {
        .bool_ => if (p[0] != 0) 1.0 else 0.0,
        .uint8 => @floatFromInt(p[0]),
        .int8 => @floatFromInt(@as(i8, @bitCast(p[0]))),
        .uint16 => @floatFromInt(std.mem.readInt(u16, p[0..2], .little)),
        .int16 => @floatFromInt(std.mem.readInt(i16, p[0..2], .little)),
        .uint32 => @floatFromInt(std.mem.readInt(u32, p[0..4], .little)),
        .int32 => @floatFromInt(std.mem.readInt(i32, p[0..4], .little)),
        .uint64 => @floatFromInt(std.mem.readInt(u64, p[0..8], .little)),
        .int64 => @floatFromInt(std.mem.readInt(i64, p[0..8], .little)),
        .float16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[0..2], .little)))),
        .bfloat16 => @floatCast(ext.bf16ToF32(std.mem.readInt(u16, p[0..2], .little))),
        .float32 => @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, p[0..4], .little)))),
    };
    return switch (target_dt) {
        .bool_ => if (vf != 0.0) 1 else 0,
        .uint8 => if (std.math.isFinite(vf)) safeFloatToInt(u8, vf) else 0,
        .int8 => if (std.math.isFinite(vf)) @as(u8, @bitCast(safeFloatToInt(i8, vf))) else 0,
        .uint16 => if (std.math.isFinite(vf)) safeFloatToInt(u16, vf) else 0,
        .int16 => if (std.math.isFinite(vf)) @as(u16, @bitCast(safeFloatToInt(i16, vf))) else 0,
        .float16 => @as(u16, @bitCast(@as(f16, @floatCast(vf)))),
        .bfloat16 => ext.f32ToBf16(@floatCast(vf)),
        .uint32 => if (std.math.isFinite(vf)) safeFloatToInt(u32, vf) else 0,
        .int32 => if (std.math.isFinite(vf)) @as(u32, @bitCast(safeFloatToInt(i32, vf))) else 0,
        .float32 => @as(u32, @bitCast(@as(f32, @floatCast(vf)))),
        .uint64 => if (std.math.isFinite(vf)) safeFloatToInt(u64, vf) else 0,
        .int64 => if (std.math.isFinite(vf)) @as(u64, @bitCast(safeFloatToInt(i64, vf))) else 0,
    };
}

pub fn mlx_full(res: *mlx_array, shape: ?[*]const c_int, shape_num: usize, val: mlx_array, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    const vb = logicalBoxFromArr("mlx_full", val) orelse return -1;
    if (vb.isEmpty() or shape_num > ext.types.MAX_DIMS) return -1;
    if (vb.meta().dtype == .complex64 or dtype == .complex64) return failErr("[full] complex64 is not supported");
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    if (shape_num > 0) {
        const sp = shape orelse return -1;
        for (0..shape_num) |i| dims[i] = @intCast(sp[i]);
    }
    if (dtype == .float64) {
        if (!isCpuStream(s)) return failErr("[full] float64 is not supported on the GPU");
        if (vb.meta().elemCount() == 1) {
            const v = readScalarF64(vb) catch return -1;
            const out = allocHostF64Box(dims[0..shape_num]) catch return -1;
            const total = out.meta().elemCount();
            if (total > 0) {
                const dst: [*]f64 = @ptrCast(@alignCast(out.hostPtrAfterEnsure().?));
                @memset(dst[0..total], v);
            }
            assignLogicalResult(res, out);
            return 0;
        }
        var v_f64 = mlx_array_new();
        defer _ = mlx_array_free(v_f64);
        if (mlx_astype(&v_f64, val, .float64, s) != 0) return -1;
        var bcast = mlx_array_new();
        defer _ = mlx_array_free(bcast);
        if (mlx_broadcast_to(&bcast, v_f64, shape, shape_num, s) != 0) return -1;
        const bcast_box = logicalBoxFromArr("mlx_full", bcast) orelse return -1;
        const out = copyHostF64Contiguous(bcast_box) catch return -1;
        assignLogicalResult(res, out);
        return 0;
    }
    const dt = toQsDType(dtype) catch return -1;
    const can_cpu_scalar = (vb.meta().elemCount() == 1 and
        !(if (tls_session) |sess| (sess.record_only and isDynamicInRecordOnlySession(vb.raw(), sess)) else false) and
        (vb.isLazy() or vb.hostPtrAfterEnsure() != null));
    if (can_cpu_scalar) {
        const bits = readScalarBitsAsDType(vb, dt) catch return -1;
        const out = (if (tls_session == null and shape_num > 0)
            makeLazyFillBox(dims[0..shape_num], dt, bits)
        else
            allocFillBoxConstant(dims[0..shape_num], dt, 0.0, bits)) catch return -1;
        assignResult(res, out);
        return 0;
    }
    if (vb.meta().dtype == .float64) {
        var v_cast_arr = mlx_array_new();
        defer _ = mlx_array_free(v_cast_arr);
        if (mlx_astype(&v_cast_arr, val, dtype, mlx_default_cpu_stream_new()) != 0) return -1;
        var bcast = mlx_array_new();
        defer _ = mlx_array_free(bcast);
        if (mlx_broadcast_to(&bcast, v_cast_arr, shape, shape_num, mlx_default_gpu_stream_new()) != 0) return -1;
        return mlx_copy(res, bcast, mlx_default_gpu_stream_new());
    }
    // Non-scalar or GPU-dynamic scalar val: cast on GPU then broadcast + copy (100% recordable).
    const vb_dev = vb.asDevice("full") orelse return -1;
    const v_cast = castBox(vb_dev, dt) catch return -1;
    defer v_cast.release();
    var bcast = mlx_array_new();
    defer _ = mlx_array_free(bcast);
    if (mlx_broadcast_to(&bcast, arrFromBox(v_cast), shape, shape_num, mlx_default_gpu_stream_new()) != 0) return -1;
    return mlx_copy(res, bcast, mlx_default_gpu_stream_new());
}

fn materializeArange(dims: []const i32, dt: ext.DType, scalars: [2]u64, count: u32) ext.Error!*ArrayBox {
    if (count == 0) return allocOutputBox(dims, dt);
    const fn_name: [:0]const u8 = switch (dt) {
        .float32 => "qs_arange_f32",
        .bfloat16 => "qs_arange_bf16",
        .float16 => "qs_arange_f16",
        .int8 => "qs_arange_i8",
        .int16 => "qs_arange_i16",
        .int32 => "qs_arange_i32",
        .int64 => "qs_arange_i64",
        .uint8 => "qs_arange_u8",
        .uint16 => "qs_arange_u16",
        .uint32 => "qs_arange_u32",
        .uint64 => "qs_arange_u64",
        .bool_ => unreachable,
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, s: [2]u64, n: u32, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensor(outs[0].outputTensor(), 0);
            try enc.setValue(u64, &s[0], 1);
            try enc.setValue(u64, &s[1], 2);
            try enc.setValue(u32, &n, 3);
            try enc.dispatchThreads(.{ n, 1, 1 }, .{ @min(n, 256), 1, 1 });
        }
    };
    return encodeOpAlloc1(&.{}, .{ .dims = dims, .dt = dt }, Runner.run, .{ scalars, count, fn_name });
}

pub fn mlx_arange(res: *mlx_array, start: f64, stop: f64, step: f64, dtype: mlx_dtype, _: mlx_stream) callconv(.c) c_int {
    // Stock's checks and length (ops.cpp arange): an infinite step toward stop gives one element,
    // start; a length above INT_MAX is refused.
    const dt = toQsDType(dtype) catch return -1;
    if (dt == .bool_) return -1;
    if (!std.math.isFinite(start) or !std.math.isFinite(stop) or std.math.isNan(step) or step == 0.0) return -1;
    const toward_stop = (step > 0 and start < stop) or (step < 0 and start > stop);
    const one_step = std.math.isInf(step) and toward_stop;
    const real_size = if (one_step) 1.0 else @ceil((stop - start) / step);
    if (!(real_size <= std.math.maxInt(i32))) return -1;
    const count: u32 = if (real_size <= 0) 0 else @intFromFloat(real_size);
    const dims = [_]i32{@intCast(count)};
    const scalars = arangeScalars(dt, start, if (one_step) 0 else step);
    if (tls_session == null) {
        const spec = std.heap.c_allocator.create(LazyInitSpec) catch return -1;
        spec.* = .{ .op = .{ .arange = .{ .scalars = scalars, .count = count } } };
        const out = makeLazyInitBox(&dims, dt, spec) catch {
            spec.deinit();
            return -1;
        };
        assignResult(res, out);
        return 0;
    }
    const out = materializeArange(&dims, dt, scalars, count) catch return -1;
    assignResult(res, out);
    return 0;
}

/// Stock MLX's Arange scalars: start and start + step cast to the output dtype, and the step is
/// their difference in that dtype. Returns the bits of each, zero-extended to 8 bytes (the kernel
/// reads the low bytes).
fn arangeScalars(dt: ext.DType, start: f64, step: f64) [2]u64 {
    const next = start + step;
    return switch (dt) {
        .float32 => blk: {
            const s: f32 = @floatCast(start);
            const n: f32 = @floatCast(next);
            break :blk .{ @as(u32, @bitCast(s)), @as(u32, @bitCast(n - s)) };
        },
        .float16 => blk: {
            const s: f16 = @floatCast(start);
            const n: f16 = @floatCast(next);
            break :blk .{ @as(u16, @bitCast(s)), @as(u16, @bitCast(n - s)) };
        },
        .bfloat16 => blk: {
            // MLX's host bfloat16_t converts from float and subtracts in float.
            const s = ext.bf16ToF32(ext.f32ToBf16(@floatCast(start)));
            const n = ext.bf16ToF32(ext.f32ToBf16(@floatCast(next)));
            break :blk .{ ext.f32ToBf16(s), ext.f32ToBf16(n - s) };
        },
        // The integer kernels read the low bytes, so wrapping in 64 bits matches the
        // subtraction in the output dtype.
        else => blk: {
            const s = stockIntCast(dt, start);
            break :blk .{ s, stockIntCast(dt, next) -% s };
        },
    };
}

/// static_cast<T>(double) as stock's arm64 build runs it: int64 and uint64 saturate in 64 bits,
/// uint32 saturates as unsigned, and the narrower types and int32 saturate to int32 and keep the
/// low bytes. Returns the bits zero-extended to 8 bytes.
fn stockIntCast(dt: ext.DType, v: f64) u64 {
    return switch (dt) {
        .int64 => @bitCast(safeFloatToInt(i64, v)),
        .uint64 => safeFloatToInt(u64, v),
        .uint32 => safeFloatToInt(u32, v),
        else => @bitCast(@as(i64, safeFloatToInt(i32, v))),
    };
}

pub fn mlx_pad(
    res: *mlx_array,
    a: mlx_array,
    axes: ?[*]const c_int,
    axes_num: usize,
    low_pad: ?[*]const c_int,
    low_pad_num: usize,
    high_pad: ?[*]const c_int,
    high_pad_num: usize,
    pad_value: mlx_array,
    mode: ?[*:0]const u8,
    _: mlx_stream,
) callconv(.c) c_int {
    const src = deviceBoxFromArr("pad", a) orelse return -1;
    if (src.storage == .empty) return -1;
    const nd: usize = src.meta().ndim;
    if (axes_num != low_pad_num or axes_num != high_pad_num or axes_num > nd) return -1;

    var mode_id: u32 = 0;
    if (mode) |m| {
        const ms = std.mem.span(m);
        if (std.mem.eql(u8, ms, "edge")) mode_id = 1 else if (!std.mem.eql(u8, ms, "constant")) return -1;
    }

    var out_dims = src.meta().shape;
    var low_arr: [ext.types.MAX_DIMS]i32 = @splat(0);
    if (axes_num > 0) {
        const ap = axes orelse return -1;
        const lp = low_pad orelse return -1;
        const hp = high_pad orelse return -1;
        for (0..axes_num) |i| {
            const ax = normAxis(ap[i], nd) orelse return -1;
            const lo: i32 = @intCast(lp[i]);
            const hi: i32 = @intCast(hp[i]);
            if (lo < 0 or hi < 0) return -1;
            low_arr[ax] = lo;
            out_dims[ax] = src.meta().shape[ax] + lo + hi;
        }
    }

    var pad_bits: u64 = 0;
    if (logicalBoxFromArr("mlx_pad_scalar", pad_value)) |pvb| {
        if (!pvb.isEmpty()) {
            if (pvb.meta().elemCount() == 1 and (pvb.isLazy() or pvb.hostPtrAfterEnsure() != null)) {
                pad_bits = readScalarBitsAsDType(pvb, src.meta().dtype) catch return -1;
            } else {
                const pvb_dev = pvb.asDevice("pad") orelse return -1;
                const pv_cast = castBox(pvb_dev, src.meta().dtype) catch return -1;
                defer pv_cast.release();
                ensureHostReadable(pv_cast) catch return -1;
                if (pv_cast.hostPtrAfterEnsure()) |pp| {
                    for (0..src.meta().dtype.byteSize()) |i| pad_bits |= @as(u64, pp[i]) << @intCast(i * 8);
                }
            }
        }
    }

    const out_tmp = ext.Tensor.initContiguous(null, 0, null, out_dims[0..nd], src.meta().dtype) catch return -1;
    const total_u64 = out_tmp.elemCount();
    if (total_u64 == 0) {
        const out_empty = allocOutputBox(out_dims[0..nd], src.meta().dtype) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }

    // Stock MLX pad_gpu (`slicing.cpp:19-40`): constant mode uses fill_gpu + copy_gpu_inplace(GeneralGeneral).
    if (mode_id == 0) {
        const dt = src.meta().dtype;
        const fill_plan = stock_copy.planCopy(dt, dt, out_dims[0..nd], &.{}, &.{}, 1, total_u64, .Scalar, false) catch return -1;
        const src_elems = src.meta().elemCount();
        var low_off_elems: usize = 0;
        for (0..nd) |d| {
            low_off_elems = std.math.add(
                usize,
                low_off_elems,
                std.math.mul(usize, @intCast(low_arr[d]), @intCast(out_tmp.strides[d])) catch return -1,
            ) catch return -1;
        }
        const low_off_bytes = std.math.mul(usize, low_off_elems, dt.byteSize()) catch return -1;
        const copy_plan: ?stock_copy.CopyPlan = if (src_elems > 0)
            (stock_copy.planCopy(
                dt,
                dt,
                src.meta().shape[0..nd],
                src.meta().strides[0..nd],
                out_tmp.strides[0..nd],
                src_elems,
                total_u64,
                .GeneralGeneral,
                false,
            ) catch return -1)
        else
            null;
        const RunnerPadConst = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, st: ext.Tensor, bits: u64, fpl: stock_copy.CopyPlan, cpl_opt: ?stock_copy.CopyPlan, off_b: usize) ext.Error!void {
                const ot = outs[0].outputTensor();
                try stock_copy.encodeFillScalar(ctx, enc, bits, ot, &fpl);
                if (cpl_opt) |cpl| {
                    // Concurrent encoders require a buffer barrier between fill and interior overwrite.
                    enc.memoryBarrierBuffers();
                    try stock_copy.encodeCopyInplace(ctx, enc, st, try ot.advanceBytes(off_b), &cpl);
                }
            }
        };
        const out = encodeOpAlloc1(&.{src}, .{ .dims = out_dims[0..nd], .dt = dt }, RunnerPadConst.run, .{ (src.gpuTensor() catch return -1), pad_bits, fill_plan, copy_plan, low_off_bytes }) catch return -1;
        assignResult(res, out);
        return 0;
    }

    const total: u32 = std.math.cast(u32, total_u64) orelse return -1;
    const fn_name: [:0]const u8 = switch (src.meta().dtype.byteSize()) {
        1 => "qs_pad_u8",
        2 => "qs_pad_u16",
        4 => "qs_pad_u32",
        8 => "qs_pad_u64",
        else => return -1,
    };
    const params: QsPadParams = .{
        .total = total,
        .ndim = @intCast(nd),
        .mode = mode_id,
        .pad_bits = pad_bits,
        .out_shape = out_dims,
        .in_shape = src.meta().shape,
        .low_pad = low_arr,
        .in_strides = src.meta().strides,
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, st: ext.Tensor, p: QsPadParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(st, 0);
            try enc.setTensor(outs[0].outputTensor(), 1);
            try enc.setValue(QsPadParams, &p, 2);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    const out = encodeOpAlloc1(&.{src}, .{ .dims = out_dims[0..nd], .dt = src.meta().dtype }, Runner.run, .{ (src.gpuTensor() catch return -1), params, fn_name }) catch return -1;
    assignResult(res, out);
    return 0;
}

pub fn mlx_astype(res: *mlx_array, a: mlx_array, dtype: mlx_dtype, s: mlx_stream) callconv(.c) c_int {
    const ab = logicalBoxFromArr("mlx_astype", a) orelse return -1;
    if (ab.isEmpty()) return -1;
    if (ab.meta().dtype == .complex64 or dtype == .complex64) return failErr("[astype] complex64 is not supported");
    const src_f64 = ab.meta().dtype == .float64;
    const dst_f64 = dtype == .float64;
    if (src_f64 or dst_f64) {
        if (src_f64 and dst_f64) return mlx_array_set(res, a);
        if (!isCpuStream(s)) return failErr("[astype] float64 is not supported on the GPU");
        if (!src_f64) ab.ensureHostReadable() catch return -1;
        const total = ab.meta().elemCount();
        const shp = ab.meta().shapeSlice();
        const str = ab.meta().stridesSlice();
        if (dst_f64) {
            // Match stock `set_unary_output_data`: preserve contiguous layout (data_size/strides/flags).
            if (ab.meta().flags.contiguous) {
                const out = allocHostF64BoxWithLayout(ab.layout()) catch return -1;
                const ds = ab.meta().data_size;
                if (ds > 0) {
                    const dst: [*]f64 = @ptrCast(@alignCast(out.hostPtrAfterEnsure().?));
                    for (0..ds) |i| dst[i] = readElemAsF64(ab, @intCast(i));
                }
                assignLogicalResult(res, out);
                return 0;
            }
            const out = allocHostF64Box(shp) catch return -1;
            if (total > 0) {
                const dst: [*]f64 = @ptrCast(@alignCast(out.hostPtrAfterEnsure().?));
                for (0..total) |i| {
                    const off = stridedElemOffset(shp, str, i);
                    dst[i] = readElemAsF64(ab, off);
                }
            }
            assignLogicalResult(res, out);
            return 0;
        }
        const dt = toQsDType(dtype) catch return -1;
        const out = allocHostBox(shp, dt) catch return -1;
        if (total > 0) {
            const dst_ptr = out.hostPtrAfterEnsure() orelse {
                out.release();
                return -1;
            };
            const is_rc = ab.meta().flags.row_contiguous;
            for (0..total) |i| {
                const off: i64 = if (is_rc) @intCast(i) else stridedElemOffset(shp, str, i);
                writeElemFromF64(dst_ptr, i, dt, readElemAsF64(ab, off));
            }
        }
        assignResult(res, out);
        return 0;
    }
    const dev = ab.asDevice("astype") orelse return -1;
    const dt = toQsDType(dtype) catch return -1;
    const out = castBox(dev, dt) catch return -1;
    assignResult(res, out);
    return 0;
}

// ── Stock MLX Unary Ops (`qs_mlx_unary.metal`, all dtypes) ───────────────────

pub const computeUnaryV2Grid = stock_unary.computeUnaryV2Grid;

fn needsLargeIndex(m: TensorMeta) bool {
    if (m.elemCount() > std.math.maxInt(i32)) return true;
    var max_off: i128 = 0;
    var min_off: i128 = 0;
    for (0..m.ndim) |i| {
        const d: i128 = m.shape[i];
        if (d <= 1) continue;
        const delta = (d - 1) * @as(i128, m.strides[i]);
        if (delta >= 0) max_off += delta else min_off += delta;
    }
    return max_off > std.math.maxInt(i32) or min_off < std.math.minInt(i32);
}

/// Stock's unary primitives: `require_float` is `at_least_float` plus the cast of the input.
fn runStockUnary(comptime op_name: []const u8, op: stock_unary.UnaryOp, res: *mlx_array, a: mlx_array, require_float: bool) c_int {
    const ab_raw = deviceBoxFromArr(op_name, a) orelse return -1;
    if (ab_raw.storage == .empty) return -1;
    const target_dt: ext.DType = if (require_float and !isFloatDType(ab_raw.meta().dtype)) .float32 else ab_raw.meta().dtype;
    const ab = castBox(ab_raw, target_dt) catch return -1;
    defer ab.release();
    const m = ab.meta();
    if (m.elemCount() == 0) {
        const out_empty = allocOutputBox(m.shapeSlice(), target_dt) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }
    // Stock `set_unary_output_data` (`mlx/backend/common/unary.h:10-26`): a contiguous input is read in memory
    // order, and the output keeps its strides, data_size and flags.
    const in_layout = ab.layout();
    const contig = in_layout.flags.contiguous;
    const plan = stock_unary.planUnary(op, target_dt, m.shapeSlice(), m.stridesSlice(), m.elemCount(), in_layout.data_size, contig) catch
        return failErr("[" ++ op_name ++ "] MLX has no kernel for this input");
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, st: ext.Tensor, pl: stock_unary.UnaryPlan) ext.Error!void {
            return stock_unary.encodeUnary(ctx, enc, st, outs[0].outputTensor(), &pl);
        }
    };
    const out = encodeOpAlloc1(
        &.{ab},
        .{ .dims = m.shapeSlice(), .dt = target_dt, .layout = if (contig) in_layout else null },
        Runner.run,
        .{ (ab.gpuTensor() catch return -1), plan },
    ) catch return -1;
    assignResult(res, out);
    return 0;
}

pub fn mlx_exp(res: *mlx_array, a: mlx_array, _: mlx_stream) callconv(.c) c_int { return runStockUnary("exp", .Exp, res, a, true); }
pub fn mlx_log(res: *mlx_array, a: mlx_array, _: mlx_stream) callconv(.c) c_int { return runStockUnary("log", .Log, res, a, true); }
pub fn mlx_log1p(res: *mlx_array, a: mlx_array, _: mlx_stream) callconv(.c) c_int { return runStockUnary("log1p", .Log1p, res, a, true); }
pub fn mlx_tanh(res: *mlx_array, a: mlx_array, _: mlx_stream) callconv(.c) c_int { return runStockUnary("tanh", .Tanh, res, a, true); }
pub fn mlx_abs(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const ab = deviceBoxFromArr("abs", a) orelse return -1;
    if (ab.storage == .empty) return -1;
    if (ab.meta().dtype == .bool_) return mlx_copy(res, a, s);
    return runStockUnary("abs", .Abs, res, a, false);
}
pub fn mlx_sqrt(res: *mlx_array, a: mlx_array, _: mlx_stream) callconv(.c) c_int { return runStockUnary("sqrt", .Sqrt, res, a, true); }
pub fn mlx_rsqrt(res: *mlx_array, a: mlx_array, _: mlx_stream) callconv(.c) c_int { return runStockUnary("rsqrt", .Rsqrt, res, a, true); }
pub fn mlx_sign(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const ab = deviceBoxFromArr("sign", a) orelse return -1;
    if (ab.storage == .empty) return -1;
    if (ab.meta().dtype == .bool_) return mlx_copy(res, a, s);
    return runStockUnary("sign", .Sign, res, a, false);
}
pub fn mlx_negative(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const ab = logicalBoxFromArr("mlx_negative", a) orelse return -1;
    if (ab.isEmpty()) return -1;
    if (ab.meta().dtype == .complex64) return failErr("[negative] complex64 is not supported");
    if (ab.meta().dtype == .float64) {
        if (!isCpuStream(s)) return failErr("[negative] float64 is not supported on the GPU");
        if (ab.meta().flags.contiguous) {
            const out = allocHostF64BoxWithLayout(ab.layout()) catch return -1;
            const ds = ab.meta().data_size;
            if (ds > 0) {
                const src_p: [*]const f64 = @ptrCast(@alignCast(ab.hostPtrAfterEnsure().?));
                const dst_p: [*]f64 = @ptrCast(@alignCast(out.hostPtrAfterEnsure().?));
                for (0..ds) |i| dst_p[i] = -src_p[i];
            }
            assignLogicalResult(res, out);
            return 0;
        }
        const shp = ab.meta().shapeSlice();
        const str = ab.meta().stridesSlice();
        const out = allocHostF64Box(shp) catch return -1;
        const total = ab.meta().elemCount();
        if (total > 0) {
            const dst: [*]f64 = @ptrCast(@alignCast(out.hostPtrAfterEnsure().?));
            for (0..total) |i| {
                const off = stridedElemOffset(shp, str, i);
                dst[i] = -readElemAsF64(ab, off);
            }
        }
        assignLogicalResult(res, out);
        return 0;
    }
    const dev = ab.asDevice("negative") orelse return -1;
    if (dev.meta().dtype == .bool_) return failErr("[negative] Not supported for bool, use logical_not instead.");
    return runStockUnary("negative", .Negative, res, a, false);
}
pub fn mlx_cos(res: *mlx_array, a: mlx_array, _: mlx_stream) callconv(.c) c_int { return runStockUnary("cos", .Cos, res, a, true); }
pub fn mlx_sin(res: *mlx_array, a: mlx_array, _: mlx_stream) callconv(.c) c_int { return runStockUnary("sin", .Sin, res, a, true); }
pub fn mlx_square(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const ab = deviceBoxFromArr("square", a) orelse return -1;
    if (ab.storage == .empty) return -1;
    if (ab.meta().dtype == .bool_) return mlx_copy(res, a, s);
    return runStockUnary("square", .Square, res, a, false);
}
pub fn mlx_floor(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const ab = deviceBoxFromArr("floor", a) orelse return -1;
    if (ab.storage == .empty) return -1;
    if (!isFloatDType(ab.meta().dtype)) return mlx_copy(res, a, s);
    return runStockUnary("floor", .Floor, res, a, true);
}
pub fn mlx_ceil(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const ab = deviceBoxFromArr("ceil", a) orelse return -1;
    if (ab.storage == .empty) return -1;
    if (!isFloatDType(ab.meta().dtype)) return mlx_copy(res, a, s);
    return runStockUnary("ceil", .Ceil, res, a, true);
}
pub fn mlx_log2(res: *mlx_array, a: mlx_array, _: mlx_stream) callconv(.c) c_int { return runStockUnary("log2", .Log2, res, a, true); }
pub fn mlx_erf(res: *mlx_array, a: mlx_array, _: mlx_stream) callconv(.c) c_int { return runStockUnary("erf", .Erf, res, a, true); }
pub fn mlx_expm1(res: *mlx_array, a: mlx_array, _: mlx_stream) callconv(.c) c_int { return runStockUnary("expm1", .Expm1, res, a, true); }
/// Stock's erfinv: computed in float for every float dtype (unary_ops.h:170); integers give float32.
pub fn mlx_erfinv(res: *mlx_array, a: mlx_array, _: mlx_stream) callconv(.c) c_int { return runStockUnary("erfinv", .ErfInv, res, a, true); }

/// Stock's bitwise_invert: integers are inverted in their own dtype, bool is logical_not, and
/// floats are refused.
pub fn mlx_bitwise_invert(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const ab = deviceBoxFromArr("bitwise_invert", a) orelse return -1;
    if (ab.storage == .empty) return -1;
    if (isFloatDType(ab.meta().dtype)) return failErr("[bitwise_invert] Bitwise inverse only allowed on integer types.");
    if (ab.meta().dtype == .bool_) return mlx_logical_not(res, a, s);
    return runStockUnary("bitwise_invert", .BitwiseInvert, res, a, false);
}

/// Stock's isnan: false everywhere for integer and bool inputs, otherwise not_equal(a, a).
pub fn mlx_isnan(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const ab = deviceBoxFromArr("isnan", a) orelse return -1;
    if (ab.storage == .empty) return -1;
    if (!isFloatDType(ab.meta().dtype)) {
        var dims: [ext.types.MAX_DIMS]c_int = undefined;
        for (ab.meta().shapeSlice(), 0..) |d, i| dims[i] = d;
        return mlx_zeros(res, &dims, ab.meta().ndim, .bool_, s);
    }
    return mlx_not_equal(res, a, a, s);
}

/// Stock's stop_gradient: the same values, dtype and shape; the result shares the input's data.
pub fn mlx_stop_gradient(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const src = logicalBoxFromArr("mlx_stop_gradient", a) orelse return -1;
    if (src.isEmpty()) return -1;
    if (src.meta().dtype == .complex64) return failErr("[stop_gradient] complex64 is not supported");
    if (src.meta().dtype == .float64 and !isCpuStream(s)) return failErr("[stop_gradient] float64 is not supported on the GPU");
    const view = makeLogicalView(src, src.layout()) catch return -1;
    assignLogicalResult(res, view);
    return 0;
}

pub fn mlx_round(res: *mlx_array, a: mlx_array, decimals: c_int, s: mlx_stream) callconv(.c) c_int {
    const ab_raw = deviceBoxFromArr("round", a) orelse return -1;
    if (ab_raw.storage == .empty) return -1;
    if (decimals == 0) {
        if (!isFloatDType(ab_raw.meta().dtype)) return mlx_copy(res, a, s);
        return runStockUnary("round", .Round, res, a, true);
    }
    // Stock MLX 0.33.0 `mlx/ops.cpp:3729-3735`:
    //   auto dtype = at_least_float(a.dtype());
    //   float scale = std::pow(10, decimals);
    //   result = multiply(a, array(scale, dtype), s);
    //   result = round(result, 0, s);
    //   result = multiply(result, array(1 / scale, dtype), s);
    //   return astype(result, a.dtype(), s);
    const orig_dt = ab_raw.meta().dtype;
    const target_dt: ext.DType = if (!isFloatDType(orig_dt)) .float32 else orig_dt;
    const ab = castBox(ab_raw, target_dt) catch return -1;
    defer ab.release();
    const scale_f: f32 = @floatCast(std.math.pow(f64, 10.0, @floatFromInt(decimals)));
    const inv_scale_f: f32 = 1.0 / scale_f;
    var scale_f32 = mlx_array_new_float(scale_f);
    defer _ = mlx_array_free(scale_f32);
    var inv_scale_f32 = mlx_array_new_float(inv_scale_f);
    defer _ = mlx_array_free(inv_scale_f32);
    var scale_arr = mlx_array_new();
    defer _ = mlx_array_free(scale_arr);
    var inv_scale_arr = mlx_array_new();
    defer _ = mlx_array_free(inv_scale_arr);
    if (target_dt == .float32) {
        scale_arr = scale_f32;
        scale_f32 = mlx_array_new();
        inv_scale_arr = inv_scale_f32;
        inv_scale_f32 = mlx_array_new();
    } else {
        if (mlx_astype(&scale_arr, scale_f32, fromQsDType(target_dt), s) != 0) return -1;
        if (mlx_astype(&inv_scale_arr, inv_scale_f32, fromQsDType(target_dt), s) != 0) return -1;
    }
    var scaled = mlx_array_new();
    defer _ = mlx_array_free(scaled);
    var rounded = mlx_array_new();
    defer _ = mlx_array_free(rounded);
    if (mlx_multiply(&scaled, arrFromBox(ab), scale_arr, s) != 0) return -1;
    if (runStockUnary("round", .Round, &rounded, scaled, true) != 0) return -1;
    if (orig_dt == target_dt) {
        return mlx_multiply(res, rounded, inv_scale_arr, s);
    }
    var unscaled = mlx_array_new();
    defer _ = mlx_array_free(unscaled);
    if (mlx_multiply(&unscaled, rounded, inv_scale_arr, s) != 0) return -1;
    return mlx_astype(res, unscaled, fromQsDType(orig_dt), s);
}

pub fn mlx_logical_not(res: *mlx_array, a: mlx_array, s: mlx_stream) callconv(.c) c_int {
    _ = s;
    const ab_raw = deviceBoxFromArr("logical_not", a) orelse return -1;
    if (ab_raw.storage == .empty) return -1;
    const ab = castBox(ab_raw, .bool_) catch return -1;
    defer ab.release();
    return runStockUnary("logical_not", .LogicalNot, res, arrFromBox(ab), false);
}

pub fn mlx_sigmoid(res: *mlx_array, a: mlx_array, _: mlx_stream) callconv(.c) c_int {
    return runStockUnary("sigmoid", .Sigmoid, res, a, true);
}

pub fn mlx_isfinite(res: *mlx_array, a: mlx_array, _: mlx_stream) callconv(.c) c_int {
    const ab = deviceBoxFromArr("isfinite", a) orelse return -1;
    if (ab.storage == .empty) return -1;
    const total: u32 = std.math.cast(u32, ab.meta().elemCount()) orelse return -1;
    if (total == 0) {
        const out_empty = allocOutputBox(ab.meta().shapeSlice(), .bool_) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }
    if (!isFloatDType(ab.meta().dtype)) {
        const out = allocFillBoxConstant(ab.meta().shapeSlice(), .bool_, 1.0, 1) catch return -1;
        assignResult(res, out);
        return 0;
    }
    const fn_name: [:0]const u8 = switch (ab.meta().dtype) {
        .bfloat16 => "qs_isfinite_bf16",
        .float32 => "qs_isfinite_f32",
        .float16 => "qs_isfinite_f16",
        else => unreachable,
    };
    var shp = ab.meta().shape;
    var str = ab.meta().strides;
    var nd: u32 = ab.meta().ndim;
    if (nd == 0) {
        nd = 1;
        shp[0] = 1;
        str[0] = 1;
    }
    const params: QsUnaryParams = .{
        .total = total,
        .ndim = nd,
        .op = 0,
        .is_contig = if (ab.meta().isRowContiguous()) 1 else 0,
        .shape = shp,
        .strides = str,
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, st: ext.Tensor, p: QsUnaryParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(st, 0);
            try enc.setTensor(outs[0].outputTensor(), 1);
            try enc.setValue(QsUnaryParams, &p, 2);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    const out = encodeOpAlloc1(&.{ab}, .{ .dims = ab.meta().shapeSlice(), .dt = .bool_ }, Runner.run, .{ (ab.gpuTensor() catch |e| return failErr(@errorName(e))), params, fn_name }) catch return -1;
    assignResult(res, out);
    return 0;
}

/// Refuses bitwise and shift binary ops (10..14) on floating-point dtypes before allocation or
/// GPU dispatch. General op/dtype kernel-capability enforcement belongs to KA-3.
pub fn checkBinaryOpDType(op: u32, dt: ext.DType) ext.Error!void {
    if (op >= 10 and op <= 14 and isFloatDType(dt)) {
        return ext.Error.InvalidDType;
    }
}

fn binaryLayout(l: TensorLayout) stock_binary.ArrayLayout {
    return .{ .data_size = l.data_size, .contiguous = l.flags.contiguous, .row_contiguous = l.flags.row_contiguous, .col_contiguous = l.flags.col_contiguous };
}

fn binaryOutputLayout(bopt: stock_binary.BinaryOpType, a: TensorLayout, b: TensorLayout) ?TensorLayout {
    return switch (stock_binary.outputLayoutFrom(bopt)) {
        .a => a,
        .b => b,
        .row_contiguous => null,
    };
}

fn runBinaryOp(comptime op_name: []const u8, res: *mlx_array, a: mlx_array, b: mlx_array, op: u32, force_float: bool) c_int {
    const ab_raw = deviceBoxFromArr(op_name, a) orelse return -1;
    const bb_raw = deviceBoxFromArr(op_name, b) orelse return -1;
    if (ab_raw.storage == .empty or bb_raw.storage == .empty) return -1;

    // The result dtype is stock's per-op rule (mlx/ops.cpp): promote_types; at_least_float for
    // divide and logaddexp (force_float); uint8 for shifts of bools. The kernel computes in it.
    var dt = dtype_rules.promote(ab_raw.meta().dtype, bb_raw.meta().dtype);
    if (force_float and !isFloatDType(dt)) dt = .float32;
    checkBinaryOpDType(op, dt) catch {
        return failErr("mlx binary bitwise/shift op is unsupported for floating-point dtype");
    };
    if ((op == 12 or op == 13) and dt == .bool_) dt = .uint8;

    const ab = castBox(ab_raw, dt) catch return -1;
    defer ab.release();
    const bb = castBox(bb_raw, dt) catch return -1;
    defer bb.release();

    const bc = computeBroadcast2(ab.layout(), bb.layout()) catch return -1;
    const out_tmp = ext.Tensor.initContiguous(null, 0, null, bc.shape[0..bc.ndim], dt) catch return -1;
    const total: u32 = std.math.cast(u32, out_tmp.elemCount()) orelse return -1;
    if (total == 0) {
        const out_empty = allocOutputBox(bc.shape[0..bc.ndim], dt) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }

    const bin_op = stock_binary.BinaryOp.fromBinaryCode(op) orelse return -1;
    const la = broadcastLayout(ab.layout(), bc.shape[0..bc.ndim]);
    const lb = broadcastLayout(bb.layout(), bc.shape[0..bc.ndim]);
    const plan = stock_binary.planBinary(
        bin_op,
        dt,
        bc.ndim,
        bc.shape[0..bc.ndim],
        bc.a_strides[0..bc.ndim],
        bc.b_strides[0..bc.ndim],
        binaryLayout(la),
        binaryLayout(lb),
        total,
    ) orelse return -1;
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, at: ext.Tensor, bt: ext.Tensor, pl: stock_binary.BinaryPlan) ext.Error!void {
            return stock_binary.encodeBinary(ctx, enc, at, bt, outs[0].outputTensor(), pl);
        }
    };
    const out = encodeOpAlloc1(&.{ ab, bb }, .{ .dims = bc.shape[0..bc.ndim], .dt = dt, .layout = binaryOutputLayout(plan.bopt, la, lb) }, Runner.run, .{ (ab.gpuTensor() catch return -1), (bb.gpuTensor() catch return -1), plan }) catch return -1;
    assignResult(res, out);
    return 0;
}

const HostF64BinaryMode = enum {
    scalar_scalar,
    scalar_vector,
    vector_scalar,
    vector_vector,
    general,
};

inline fn opScalarF64(op: u32, va: f64, vb: f64) f64 {
    // Matches stock MLX base_simd.h:291-319 for scalar & tail positions.
    return switch (op) {
        0 => va + vb,
        1 => va - vb,
        2 => va * vb,
        3 => va / vb,
        5 => if (std.math.isNan(va)) va else if (va > vb) va else vb,
        6 => if (std.math.isNan(va)) va else if (va < vb) va else vb,
        8 => libm.pow(va, vb),
        else => unreachable,
    };
}

inline fn opSimdElemF64(op: u32, va: f64, vb: f64) f64 {
    // Matches stock MLX accelerate_simd.h:219-234 for 4-wide SIMD chunks.
    return switch (op) {
        0 => va + vb,
        1 => va - vb,
        2 => va * vb,
        3 => va / vb,
        5 => if (std.math.isNan(vb)) vb else if (std.math.isNan(va)) va else @max(va, vb),
        6 => if (std.math.isNan(vb)) vb else if (std.math.isNan(va)) va else @min(va, vb),
        else => unreachable,
    };
}

fn applyVecOpF64(op: u32, a_ptr: [*]const f64, b_ptr: [*]const f64, dst: [*]f64, len: usize, mode: HostF64BinaryMode) void {
    // Matches stock MLX binary.h VectorVector/VectorScalar/ScalarVector with simd::max_size<double> == 4.
    const simd_end = len & ~@as(usize, 3);
    var i: usize = 0;
    if (op == 8 and comptime builtin.os.tag == .macos) {
        while (i < simd_end) : (i += 2) {
            const a0 = if (mode == .scalar_vector) a_ptr[0] else a_ptr[i];
            const a1 = if (mode == .scalar_vector) a_ptr[0] else a_ptr[i + 1];
            const b0 = if (mode == .vector_scalar) b_ptr[0] else b_ptr[i];
            const b1 = if (mode == .vector_scalar) b_ptr[0] else b_ptr[i + 1];
            const r = libm._simd_pow_d2(.{ a0, a1 }, .{ b0, b1 });
            dst[i] = r[0];
            dst[i + 1] = r[1];
        }
    } else if (op == 8) {
        while (i < simd_end) : (i += 1) {
            const va = if (mode == .scalar_vector) a_ptr[0] else a_ptr[i];
            const vb = if (mode == .vector_scalar) b_ptr[0] else b_ptr[i];
            dst[i] = libm.pow(va, vb);
        }
    } else {
        while (i < simd_end) : (i += 1) {
            const va = if (mode == .scalar_vector) a_ptr[0] else a_ptr[i];
            const vb = if (mode == .vector_scalar) b_ptr[0] else b_ptr[i];
            dst[i] = opSimdElemF64(op, va, vb);
        }
    }
    while (i < len) : (i += 1) {
        const va = if (mode == .scalar_vector) a_ptr[0] else a_ptr[i];
        const vb = if (mode == .vector_scalar) b_ptr[0] else b_ptr[i];
        dst[i] = opScalarF64(op, va, vb);
    }
}

/// Stock MLX `get_binary_op_type` (`mlx/backend/common/binary.h:18-34`) on broadcast layouts.
fn getBinaryOpTypeHostF64(a: TensorLayout, b: TensorLayout) HostF64BinaryMode {
    if (a.data_size == 1 and b.data_size == 1) return .scalar_scalar;
    if (a.data_size == 1 and b.flags.contiguous) return .scalar_vector;
    if (b.data_size == 1 and a.flags.contiguous) return .vector_scalar;
    if ((a.flags.row_contiguous and b.flags.row_contiguous) or
        (a.flags.col_contiguous and b.flags.col_contiguous)) return .vector_vector;
    return .general;
}

fn ensureHostF64Box(box: *LogicalBox) ext.Error!*LogicalBox {
    if (box.meta().dtype == .float64) {
        box.retain();
        return box;
    }
    if (box.meta().dtype == .complex64) return ext.Error.InvalidDType;
    try box.ensureHostReadable();
    // Match stock `AsType::eval_cpu` (`set_unary_output_data`): preserve contiguous layout.
    if (box.meta().flags.contiguous) {
        const out = try allocHostF64BoxWithLayout(box.layout());
        errdefer out.release();
        const ds = box.meta().data_size;
        if (ds > 0) {
            const dst: [*]f64 = @ptrCast(@alignCast(out.hostPtrAfterEnsure().?));
            for (0..ds) |i| dst[i] = readElemAsF64(box, @intCast(i));
        }
        return out;
    }
    const shp = box.meta().shapeSlice();
    const out = try allocHostF64Box(shp);
    errdefer out.release();
    const total = out.meta().elemCount();
    if (total > 0) {
        const dst: [*]f64 = @ptrCast(@alignCast(out.hostPtrAfterEnsure().?));
        const str = box.meta().stridesSlice();
        for (0..total) |i| {
            const off = stridedElemOffset(shp, str, i);
            dst[i] = readElemAsF64(box, off);
        }
    }
    return out;
}

inline fn offsetF64Ptr(base: [*]const f64, elem_off: i64) [*]const f64 {
    return if (elem_off >= 0) base + @as(usize, @intCast(elem_off)) else base - @as(usize, @intCast(-elem_off));
}

fn runBinaryOpHostF64(res: *mlx_array, ab_raw: *LogicalBox, bb_raw: *LogicalBox, op: u32) c_int {
    switch (op) {
        0, 1, 2, 3, 5, 6, 8 => {},
        else => return failErr("[binary] float64 is not supported for this op"),
    }
    const ab = ensureHostF64Box(ab_raw) catch return -1;
    defer ab.release();
    const bb = ensureHostF64Box(bb_raw) catch return -1;
    defer bb.release();

    const bc = computeBroadcast2(ab.layout(), bb.layout()) catch return -1;
    const out_shape = bc.shape[0..bc.ndim];
    const a_bc = broadcastLayout(ab.layout(), out_shape);
    const b_bc = broadcastLayout(bb.layout(), out_shape);
    const total = a_bc.elemCount();
    if (total == 0) {
        const out_empty = allocHostF64Box(out_shape) catch return -1;
        assignLogicalResult(res, out_empty);
        return 0;
    }

    const a_ptr: [*]const f64 = @ptrCast(@alignCast(ab.hostPtrAfterEnsure().?));
    const b_ptr: [*]const f64 = @ptrCast(@alignCast(bb.hostPtrAfterEnsure().?));

    // Match stock MLX `get_binary_op_type` + `set_binary_op_output_data` (`mlx/backend/common/binary.h:18-88`).
    const bopt = getBinaryOpTypeHostF64(a_bc, b_bc);
    switch (bopt) {
        .scalar_scalar => {
            const out = allocHostF64BoxWithLayout(.{
                .ndim = a_bc.ndim,
                .shape = a_bc.shape,
                .strides = a_bc.strides,
                .data_size = 1,
                .flags = a_bc.flags,
            }) catch return -1;
            const dst: [*]f64 = @ptrCast(@alignCast(out.hostPtrAfterEnsure().?));
            dst[0] = opScalarF64(op, a_ptr[0], b_ptr[0]);
            assignLogicalResult(res, out);
            return 0;
        },
        .scalar_vector => {
            const out = allocHostF64BoxWithLayout(b_bc) catch return -1;
            const dst: [*]f64 = @ptrCast(@alignCast(out.hostPtrAfterEnsure().?));
            applyVecOpF64(op, a_ptr, b_ptr, dst, b_bc.data_size, .scalar_vector);
            assignLogicalResult(res, out);
            return 0;
        },
        .vector_scalar => {
            const out = allocHostF64BoxWithLayout(a_bc) catch return -1;
            const dst: [*]f64 = @ptrCast(@alignCast(out.hostPtrAfterEnsure().?));
            applyVecOpF64(op, a_ptr, b_ptr, dst, a_bc.data_size, .vector_scalar);
            assignLogicalResult(res, out);
            return 0;
        },
        .vector_vector => {
            const out = allocHostF64BoxWithLayout(a_bc) catch return -1;
            const dst: [*]f64 = @ptrCast(@alignCast(out.hostPtrAfterEnsure().?));
            applyVecOpF64(op, a_ptr, b_ptr, dst, a_bc.data_size, .vector_vector);
            assignLogicalResult(res, out);
            return 0;
        },
        .general => {},
    }

    const out = allocHostF64Box(out_shape) catch return -1;
    const dst: [*]f64 = @ptrCast(@alignCast(out.hostPtrAfterEnsure().?));

    // General path: collapse contiguous dimensions (stock collapse_contiguous_dims) and check for a
    // contiguous inner block of length >= 16 (stock cpu/binary.h:186-235).
    var c_shape: [ext.types.MAX_DIMS]i32 = undefined;
    var c_astr: [ext.types.MAX_DIMS]i64 = undefined;
    var c_bstr: [ext.types.MAX_DIMS]i64 = undefined;
    var c_ostr: [ext.types.MAX_DIMS]i64 = undefined;
    var c_nd: usize = 0;
    {
        const out_str = out.meta().stridesSlice();
        for (0..bc.ndim) |d| {
            const dim = bc.shape[d];
            if (dim == 1) continue;
            const as = a_bc.strides[d];
            const bs = b_bc.strides[d];
            const os = out_str[d];
            if (c_nd > 0 and
                c_astr[c_nd - 1] == as * dim and
                c_bstr[c_nd - 1] == bs * dim and
                c_ostr[c_nd - 1] == os * dim)
            {
                c_shape[c_nd - 1] *= dim;
                c_astr[c_nd - 1] = as;
                c_bstr[c_nd - 1] = bs;
                c_ostr[c_nd - 1] = os;
            } else {
                c_shape[c_nd] = dim;
                c_astr[c_nd] = as;
                c_bstr[c_nd] = bs;
                c_ostr[c_nd] = os;
                c_nd += 1;
            }
        }
    }
    if (c_nd == 0) {
        dst[0] = opScalarF64(op, a_ptr[0], b_ptr[0]);
        assignLogicalResult(res, out);
        return 0;
    }

    var a_rc_dim: usize = c_nd;
    while (a_rc_dim > 0 and c_astr[a_rc_dim - 1] == c_ostr[a_rc_dim - 1]) : (a_rc_dim -= 1) {}
    var b_rc_dim: usize = c_nd;
    while (b_rc_dim > 0 and c_bstr[b_rc_dim - 1] == c_ostr[b_rc_dim - 1]) : (b_rc_dim -= 1) {}
    var a_s_dim: usize = c_nd;
    while (a_s_dim > 0 and c_astr[a_s_dim - 1] == 0) : (a_s_dim -= 1) {}
    var b_s_dim: usize = c_nd;
    while (b_s_dim > 0 and c_bstr[b_s_dim - 1] == 0) : (b_s_dim -= 1) {}

    var inner_mode: HostF64BinaryMode = .general;
    var split_dim: usize = c_nd;
    if (@max(a_rc_dim, b_rc_dim) < c_nd) {
        inner_mode = .vector_vector;
        split_dim = @max(a_rc_dim, b_rc_dim);
    } else if (@max(a_rc_dim, b_s_dim) < c_nd) {
        inner_mode = .vector_scalar;
        split_dim = @max(a_rc_dim, b_s_dim);
    } else if (@max(a_s_dim, b_rc_dim) < c_nd) {
        inner_mode = .scalar_vector;
        split_dim = @max(a_s_dim, b_rc_dim);
    }
    if (split_dim == 0 or c_ostr[split_dim - 1] < 16) {
        inner_mode = .general;
        split_dim = c_nd;
    }

    if (inner_mode != .general) {
        const inner_len: usize = @intCast(c_ostr[split_dim - 1]);
        const outer_total: usize = total / inner_len;
        const o_shp = c_shape[0..split_dim];
        const o_ast = c_astr[0..split_dim];
        const o_bst = c_bstr[0..split_dim];
        for (0..outer_total) |oi| {
            const a_off = stridedElemOffset(o_shp, o_ast, oi);
            const b_off = stridedElemOffset(o_shp, o_bst, oi);
            applyVecOpF64(op, offsetF64Ptr(a_ptr, a_off), offsetF64Ptr(b_ptr, b_off), dst + oi * inner_len, inner_len, inner_mode);
        }
    } else {
        const shp = c_shape[0..c_nd];
        const ast = c_astr[0..c_nd];
        const bst = c_bstr[0..c_nd];
        for (0..total) |i| {
            const va = offsetF64Ptr(a_ptr, stridedElemOffset(shp, ast, i))[0];
            const vb = offsetF64Ptr(b_ptr, stridedElemOffset(shp, bst, i))[0];
            dst[i] = opScalarF64(op, va, vb);
        }
    }
    assignLogicalResult(res, out);
    return 0;
}

fn runBinaryOpLogical(comptime op_name: []const u8, res: *mlx_array, a: mlx_array, b: mlx_array, op: u32, force_float: bool, s: mlx_stream) c_int {
    const ab = logicalBoxFromArr(op_name, a) orelse return -1;
    const bb = logicalBoxFromArr(op_name, b) orelse return -1;
    if (ab.isEmpty() or bb.isEmpty()) return -1;
    if (ab.meta().dtype == .complex64 or bb.meta().dtype == .complex64) {
        recordUnsupportedDTypeError(op_name, .complex64);
        return -1;
    }
    if (ab.meta().dtype == .float64 or bb.meta().dtype == .float64) {
        if (!isCpuStream(s)) return failErr("[" ++ op_name ++ "] float64 is not supported on the GPU");
        return runBinaryOpHostF64(res, ab, bb, op);
    }
    return runBinaryOp(op_name, res, a, b, op, force_float);
}

pub fn mlx_add(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpLogical("mlx_add", res, a, b, 0, false, s); }
pub fn mlx_subtract(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpLogical("mlx_subtract", res, a, b, 1, false, s); }
pub fn mlx_multiply(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpLogical("mlx_multiply", res, a, b, 2, false, s); }

/// Stock's outer (ops.cpp): outer product of two 1-D arrays via reshape(a, (M, 1)) * b.
pub fn mlx_outer(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const ab = deviceBoxFromArr("outer", a) orelse return -1;
    const bb = deviceBoxFromArr("outer", b) orelse return -1;
    if (ab.storage == .empty or bb.storage == .empty) return failErr("[outer] the array handle is empty");
    if (ab.meta().ndim != 1 or bb.meta().ndim != 1) return failErr("[outer] Inputs must be 1-D arrays.");
    const a_shape = [_]c_int{ @intCast(ab.meta().shape[0]), 1 };
    var a_col = mlx_array_new();
    defer _ = mlx_array_free(a_col);
    if (mlx_reshape(&a_col, a, &a_shape, 2, s) != 0) return -1;
    return mlx_multiply(res, a_col, b, s);
}
pub fn mlx_divide(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpLogical("mlx_divide", res, a, b, 3, true, s); }
pub fn mlx_floor_divide(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runBinaryOp("floor_divide", res, a, b, 4, false); }
pub fn mlx_maximum(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpLogical("mlx_maximum", res, a, b, 5, false, s); }
pub fn mlx_minimum(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpLogical("mlx_minimum", res, a, b, 6, false, s); }
pub fn mlx_logaddexp(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runBinaryOp("logaddexp", res, a, b, 7, true); }
pub fn mlx_power(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int { return runBinaryOpLogical("mlx_power", res, a, b, 8, false, s); }
pub fn mlx_remainder(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runBinaryOp("remainder", res, a, b, 9, false); }
pub fn mlx_bitwise_and(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runBinaryOp("bitwise_and", res, a, b, 10, false); }
pub fn mlx_bitwise_xor(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runBinaryOp("bitwise_xor", res, a, b, 11, false); }
pub fn mlx_bitwise_or(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runBinaryOp("bitwise_or", res, a, b, 14, false); }
pub fn mlx_left_shift(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runBinaryOp("left_shift", res, a, b, 12, false); }
pub fn mlx_right_shift(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runBinaryOp("right_shift", res, a, b, 13, false); }

fn runCompareOp(comptime op_name: []const u8, res: *mlx_array, a: mlx_array, b: mlx_array, op: u32) c_int {
    const ab_raw = deviceBoxFromArr(op_name, a) orelse return -1;
    const bb_raw = deviceBoxFromArr(op_name, b) orelse return -1;
    if (ab_raw.storage == .empty or bb_raw.storage == .empty) return -1;
    var dt = dtype_rules.promote(ab_raw.meta().dtype, bb_raw.meta().dtype);
    if (dt == .int8 or dt == .int16 or dt == .uint16) dt = .int32;

    const ab = castBox(ab_raw, dt) catch return -1;
    defer ab.release();
    const bb = castBox(bb_raw, dt) catch return -1;
    defer bb.release();

    const bc = computeBroadcast2(ab.layout(), bb.layout()) catch return -1;
    const out_tmp = ext.Tensor.initContiguous(null, 0, null, bc.shape[0..bc.ndim], .bool_) catch return -1;
    const total: u32 = std.math.cast(u32, out_tmp.elemCount()) orelse return -1;
    if (total == 0) {
        const out_empty = allocOutputBox(bc.shape[0..bc.ndim], .bool_) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }

    const cmp_op = stock_binary.BinaryOp.fromCompareCode(op, dt) orelse return -1;
    const la = broadcastLayout(ab.layout(), bc.shape[0..bc.ndim]);
    const lb = broadcastLayout(bb.layout(), bc.shape[0..bc.ndim]);
    const plan = stock_binary.planBinary(
        cmp_op,
        dt,
        bc.ndim,
        bc.shape[0..bc.ndim],
        bc.a_strides[0..bc.ndim],
        bc.b_strides[0..bc.ndim],
        binaryLayout(la),
        binaryLayout(lb),
        total,
    ) orelse return -1;
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, at: ext.Tensor, bt: ext.Tensor, pl: stock_binary.BinaryPlan) ext.Error!void {
            return stock_binary.encodeBinary(ctx, enc, at, bt, outs[0].outputTensor(), pl);
        }
    };
    const out = encodeOpAlloc1(&.{ ab, bb }, .{ .dims = bc.shape[0..bc.ndim], .dt = .bool_, .layout = binaryOutputLayout(plan.bopt, la, lb) }, Runner.run, .{ (ab.gpuTensor() catch return -1), (bb.gpuTensor() catch return -1), plan }) catch return -1;
    assignResult(res, out);
    return 0;
}

pub fn mlx_equal(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runCompareOp("equal", res, a, b, 0); }
pub fn mlx_greater(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runCompareOp("greater", res, a, b, 1); }
pub fn mlx_greater_equal(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runCompareOp("greater_equal", res, a, b, 2); }
pub fn mlx_less(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runCompareOp("less", res, a, b, 3); }
pub fn mlx_less_equal(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runCompareOp("less_equal", res, a, b, 4); }
pub fn mlx_not_equal(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runCompareOp("not_equal", res, a, b, 5); }

pub fn mlx_array_equal(res: *mlx_array, a: mlx_array, b: mlx_array, equal_nan: bool, s: mlx_stream) callconv(.c) c_int {
    const ab = deviceBoxFromArr("array_equal", a) orelse return -1;
    const bb = deviceBoxFromArr("array_equal", b) orelse return -1;
    if (ab.storage == .empty or bb.storage == .empty) return -1;
    if (ab.meta().ndim != bb.meta().ndim or !std.mem.eql(i32, ab.meta().shapeSlice(), bb.meta().shapeSlice())) {
        const f_arr = mlx_array_new_bool(false);
        if (f_arr.ctx == null) return -1;
        assignResult(res, deviceBoxFromArr("array_equal", f_arr).?);
        return 0;
    }
    var eq = mlx_array_new();
    defer _ = mlx_array_free(eq);
    if (runCompareOp("array_equal", &eq, a, b, if (equal_nan) 6 else 0) != 0) return -1;
    return mlx_all(res, eq, false, s);
}

fn runLogicalOp(res: *mlx_array, a: mlx_array, b: mlx_array, op: u32) c_int {
    const ab_raw = deviceBoxFromArr("logical", a) orelse return -1;
    const bb_raw = deviceBoxFromArr("logical", b) orelse return -1;
    if (ab_raw.storage == .empty or bb_raw.storage == .empty) return -1;
    const ab = castBox(ab_raw, .bool_) catch return -1;
    defer ab.release();
    const bb = castBox(bb_raw, .bool_) catch return -1;
    defer bb.release();
    const bc = computeBroadcast2(ab.layout(), bb.layout()) catch return -1;
    const out_tmp = ext.Tensor.initContiguous(null, 0, null, bc.shape[0..bc.ndim], .bool_) catch return -1;
    const total: u32 = std.math.cast(u32, out_tmp.elemCount()) orelse return -1;
    if (total == 0) {
        const out_empty = allocOutputBox(bc.shape[0..bc.ndim], .bool_) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }
    const log_op = stock_binary.BinaryOp.fromLogicalCode(op) orelse return -1;
    const la = broadcastLayout(ab.layout(), bc.shape[0..bc.ndim]);
    const lb = broadcastLayout(bb.layout(), bc.shape[0..bc.ndim]);
    const plan = stock_binary.planBinary(
        log_op,
        .bool_,
        bc.ndim,
        bc.shape[0..bc.ndim],
        bc.a_strides[0..bc.ndim],
        bc.b_strides[0..bc.ndim],
        binaryLayout(la),
        binaryLayout(lb),
        total,
    ) orelse return -1;
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, at: ext.Tensor, bt: ext.Tensor, pl: stock_binary.BinaryPlan) ext.Error!void {
            return stock_binary.encodeBinary(ctx, enc, at, bt, outs[0].outputTensor(), pl);
        }
    };
    const out = encodeOpAlloc1(&.{ ab, bb }, .{ .dims = bc.shape[0..bc.ndim], .dt = .bool_, .layout = binaryOutputLayout(plan.bopt, la, lb) }, Runner.run, .{ (ab.gpuTensor() catch return -1), (bb.gpuTensor() catch return -1), plan }) catch return -1;
    assignResult(res, out);
    return 0;
}

pub fn mlx_logical_and(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runLogicalOp(res, a, b, 0); }
pub fn mlx_logical_or(res: *mlx_array, a: mlx_array, b: mlx_array, _: mlx_stream) callconv(.c) c_int { return runLogicalOp(res, a, b, 1); }

pub fn mlx_where(res: *mlx_array, condition: mlx_array, x: mlx_array, y: mlx_array, _: mlx_stream) callconv(.c) c_int {
    const cb_raw = deviceBoxFromArr("where", condition) orelse return -1;
    const xb_raw = deviceBoxFromArr("where", x) orelse return -1;
    const yb_raw = deviceBoxFromArr("where", y) orelse return -1;
    if (cb_raw.storage == .empty or xb_raw.storage == .empty or yb_raw.storage == .empty) return -1;

    const dt = dtype_rules.promote(xb_raw.meta().dtype, yb_raw.meta().dtype);
    const cb = castBox(cb_raw, .bool_) catch return -1;
    defer cb.release();
    const xb = castBox(xb_raw, dt) catch return -1;
    defer xb.release();
    const yb = castBox(yb_raw, dt) catch return -1;
    defer yb.release();

    const out_nd: usize = @max(@as(usize, cb.meta().ndim), @max(@as(usize, xb.meta().ndim), @as(usize, yb.meta().ndim)));
    if (out_nd > ext.types.MAX_DIMS) return -1;
    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    var c_st: [ext.types.MAX_DIMS]i64 = @splat(0);
    var a_st: [ext.types.MAX_DIMS]i64 = @splat(0);
    var b_st: [ext.types.MAX_DIMS]i64 = @splat(0);

    for (0..out_nd) |i| {
        const dc: i32 = if (i + cb.meta().ndim >= out_nd) cb.meta().shape[i + cb.meta().ndim - out_nd] else 1;
        const da: i32 = if (i + xb.meta().ndim >= out_nd) xb.meta().shape[i + xb.meta().ndim - out_nd] else 1;
        const db: i32 = if (i + yb.meta().ndim >= out_nd) yb.meta().shape[i + yb.meta().ndim - out_nd] else 1;
        const od = @max(dc, @max(da, db));
        if ((dc != 1 and dc != od) or (da != 1 and da != od) or (db != 1 and db != od)) return -1;
        out_dims[i] = od;
        c_st[i] = if (i + cb.meta().ndim >= out_nd and dc == od) cb.meta().strides[i + cb.meta().ndim - out_nd] else 0;
        a_st[i] = if (i + xb.meta().ndim >= out_nd and da == od) xb.meta().strides[i + xb.meta().ndim - out_nd] else 0;
        b_st[i] = if (i + yb.meta().ndim >= out_nd and db == od) yb.meta().strides[i + yb.meta().ndim - out_nd] else 0;
    }

    const out_tmp = ext.Tensor.initContiguous(null, 0, null, out_dims[0..out_nd], dt) catch return -1;
    const total: u32 = std.math.cast(u32, out_tmp.elemCount()) orelse return -1;
    if (total == 0) {
        const out_empty = allocOutputBox(out_dims[0..out_nd], dt) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }

    const fn_name: [:0]const u8 = switch (dt.byteSize()) {
        1 => "qs_where_u8",
        2 => "qs_where_u16",
        4 => "qs_where_u32",
        8 => "qs_where_u64",
        else => return -1,
    };
    var nd: u32 = @intCast(out_nd);
    if (nd == 0) {
        nd = 1;
        out_dims[0] = 1;
    }
    const is_contig = (cb.meta().ndim == out_nd and xb.meta().ndim == out_nd and yb.meta().ndim == out_nd and
        cb.meta().isRowContiguous() and xb.meta().isRowContiguous() and yb.meta().isRowContiguous() and
        std.mem.eql(i32, cb.meta().shapeSlice(), out_dims[0..out_nd]) and
        std.mem.eql(i32, xb.meta().shapeSlice(), out_dims[0..out_nd]) and
        std.mem.eql(i32, yb.meta().shapeSlice(), out_dims[0..out_nd]));

    const params: QsWhereParams = .{
        .total = total,
        .ndim = nd,
        .is_contig = if (is_contig) 1 else 0,
        .shape = out_dims,
        .c_strides = c_st,
        .a_strides = a_st,
        .b_strides = b_st,
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, ct: ext.Tensor, at: ext.Tensor, bt: ext.Tensor, p: QsWhereParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(ct, 0);
            try enc.setTensorReadOnly(at, 1);
            try enc.setTensorReadOnly(bt, 2);
            try enc.setTensor(outs[0].outputTensor(), 3);
            try enc.setValue(QsWhereParams, &p, 4);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    const out = encodeOpAlloc1(&.{ cb, xb, yb }, .{ .dims = out_dims[0..out_nd], .dt = dt }, Runner.run, .{ (cb.gpuTensor() catch return -1), (xb.gpuTensor() catch return -1), (yb.gpuTensor() catch return -1), params, fn_name }) catch return -1;
    assignResult(res, out);
    return 0;
}

pub fn mlx_clip(res: *mlx_array, a: mlx_array, a_min: mlx_array, a_max: mlx_array, s: mlx_stream) callconv(.c) c_int {
    var cur = mlx_array_new();
    defer _ = mlx_array_free(cur);
    if (mlx_array_set(&cur, a) != 0) return -1;
    if (deviceBoxFromArr("clip", a_min)) |mb| {
        if (mb.storage != .empty) {
            var tmp = mlx_array_new();
            defer _ = mlx_array_free(tmp);
            if (mlx_maximum(&tmp, cur, a_min, s) != 0) return -1;
            if (mlx_array_set(&cur, tmp) != 0) return -1;
        }
    }
    if (deviceBoxFromArr("clip", a_max)) |mb| {
        if (mb.storage != .empty) {
            var tmp = mlx_array_new();
            defer _ = mlx_array_free(tmp);
            if (mlx_minimum(&tmp, cur, a_max, s) != 0) return -1;
            if (mlx_array_set(&cur, tmp) != 0) return -1;
        }
    }
    return mlx_array_set(res, cur);
}

// ── Reductions, Softmax, ArgMax, CumSum & CumMax ─────────────────────────────

fn computeOuterAxisInner(shape: []const i32, ax: usize) struct { outer: u32, axis_len: u32, inner: u32 } {
    var outer: u32 = 1;
    for (0..ax) |i| outer *= @intCast(shape[i]);
    const axis_len: u32 = @intCast(shape[ax]);
    var inner: u32 = 1;
    for (ax + 1..shape.len) |i| inner *= @intCast(shape[i]);
    return .{ .outer = outer, .axis_len = axis_len, .inner = inner };
}

fn reduceOutputShape(shape: []const i32, ax: usize, keepdims: bool, out_dims: *[ext.types.MAX_DIMS]i32) usize {
    if (keepdims) {
        for (shape, 0..) |d, i| out_dims[i] = if (i == ax) 1 else d;
        return shape.len;
    }
    var n: usize = 0;
    for (shape, 0..) |d, i| {
        if (i != ax) {
            out_dims[n] = d;
            n += 1;
        }
    }
    return n;
}

fn buildStockReduceMeta(m: TensorMeta) stock_reduce.ArrayMeta {
    const size: u64 = m.elemCount();
    const row_c = m.isRowContiguous();
    var contiguous = row_c;
    var data_size: u64 = size;
    if (!row_c and size > 0) {
        const Pair = struct { shape: i32, stride: i64 };
        var dims: [ext.types.MAX_DIMS]Pair = undefined;
        var n_dims: usize = 0;
        var max_span: i128 = 0;
        var any_nonpos = false;
        for (0..m.ndim) |d| {
            if (m.shape[d] > 1) {
                if (m.strides[d] <= 0) any_nonpos = true;
                dims[n_dims] = .{ .shape = m.shape[d], .stride = m.strides[d] };
                n_dims += 1;
                max_span += @as(i128, m.shape[d] - 1) * @as(i128, m.strides[d]);
            }
        }
        if (!any_nonpos) {
            std.sort.insertion(Pair, dims[0..n_dims], {}, struct {
                fn lt(_: void, a: Pair, b: Pair) bool {
                    return a.stride < b.stride;
                }
            }.lt);
            var exp: i64 = 1;
            var ok = true;
            for (dims[0..n_dims]) |p| {
                if (p.stride != exp) {
                    ok = false;
                    break;
                }
                exp *= p.shape;
            }
            contiguous = ok;
        }
        if (!contiguous) {
            data_size = if (max_span >= 0) @intCast(max_span + 1) else size;
        }
    }
    return .{
        .ndim = m.ndim,
        .shape = m.shape,
        .strides = m.strides,
        .size = size,
        .data_size = data_size,
        .nbytes = m.nbytes(),
        .dtype = m.dtype,
        .contiguous = contiguous,
        .row_contiguous = row_c,
    };
}

fn hasNegativeNonSingletonStride(m: TensorMeta) bool {
    for (0..m.ndim) |d| {
        if (m.shape[d] > 1 and m.strides[d] < 0) return true;
    }
    return false;
}

/// Single owner for Stock MLX v0.33.0 reductions (`sum`, `prod`, `max`, `min`, `all`, `any`)
/// via `stock_reduce.zig` (`packages/groups/elem/kernels/qs_mlx_reduce_*.metal`, #1362 / #1369).
fn runStockReduceAxes(
    comptime op_name: []const u8,
    res: *mlx_array,
    a: mlx_array,
    axes: ?[*]const c_int,
    axes_num: usize,
    keepdims: bool,
    comptime op: stock_reduce.ReduceOp,
    s: mlx_stream,
) c_int {
    const src = deviceBoxFromArr(op_name, a) orelse return -1;
    if (src.storage == .empty) return failErr("[" ++ op_name ++ "] the array handle is empty");
    const nd: usize = src.meta().ndim;

    if (axes_num == 0) {
        if (op == .and_ or op == .or_) return mlx_astype(res, a, .bool_, s);
        return mlx_array_set(res, a);
    }

    const ap = axes orelse return failErr("[" ++ op_name ++ "] the axes pointer is null");
    var seen: [ext.types.MAX_DIMS]bool = @splat(false);
    var sorted_axes: [ext.types.MAX_DIMS]usize = undefined;
    for (ap[0..axes_num]) |axis| {
        const ax = normAxis(axis, nd) orelse return failErr("[" ++ op_name ++ "] axis out of bounds");
        if (seen[ax]) return failErr("[" ++ op_name ++ "] received duplicate axes");
        seen[ax] = true;
    }
    var n_sorted: usize = 0;
    for (0..nd) |d| {
        if (seen[d]) {
            sorted_axes[n_sorted] = d;
            n_sorted += 1;
        }
    }

    if (op == .min or op == .max) {
        for (sorted_axes[0..n_sorted]) |ax| {
            if (src.meta().shape[ax] == 0) {
                return failErr("[" ++ op_name ++ "] Cannot " ++ op_name ++ " reduce over axis with size 0.");
            }
        }
    }

    const out_dt = op.outputDType(src.meta().dtype);

    var full_out_shape: [ext.types.MAX_DIMS]i32 = @splat(1);
    var squeezed_shape: [ext.types.MAX_DIMS]i32 = @splat(1);
    var sq_nd: usize = 0;
    var is_noop = true;
    var out_size: u64 = 1;
    for (0..nd) |d| {
        const dim = src.meta().shape[d];
        if (seen[d]) {
            full_out_shape[d] = 1;
            if (dim != 1) is_noop = false;
        } else {
            full_out_shape[d] = dim;
            squeezed_shape[sq_nd] = dim;
            sq_nd += 1;
            out_size *= @intCast(dim);
        }
    }

    const final_shape: []const i32 = if (keepdims) full_out_shape[0..nd] else squeezed_shape[0..sq_nd];

    if (is_noop) {
        const casted = if (src.meta().dtype == out_dt) blk_ret: {
            src.retain();
            break :blk_ret src;
        } else (castBox(src, out_dt) catch return -1);
        defer casted.release();
        if (keepdims) {
            assignRetained(res, casted);
            return 0;
        }
        var sh_c: [ext.types.MAX_DIMS]c_int = @splat(0);
        for (final_shape, 0..) |d, i| sh_c[i] = @intCast(d);
        return mlx_reshape(res, arrFromBox(casted), if (final_shape.len > 0) &sh_c else null, final_shape.len, s);
    }

    if (out_size == 0) {
        const out_empty = allocOutputBox(final_shape, out_dt) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }

    var full_out_strides: [ext.types.MAX_DIMS]i64 = @splat(0);
    if (nd > 0) {
        var st: i64 = 1;
        var d = nd;
        while (d > 0) {
            d -= 1;
            full_out_strides[d] = st;
            st *= full_out_shape[d];
        }
    }

    // Empty input with non-empty output: initialize with Stock `init_reduce_*`.
    if (src.meta().elemCount() == 0) {
        const InitRunner = struct {
            fn run(
                ctx: *root.Context,
                enc: *ext.Encoder,
                outs: []const *ArrayBox,
                sh: [ext.types.MAX_DIMS]i32,
                st: [ext.types.MAX_DIMS]i64,
                r_nd: usize,
                o_sz: u64,
            ) ext.Error!void {
                return stock_reduce.encodeInitReduce(ctx, enc, op, outs[0].outputTensor(), sh[0..r_nd], st[0..r_nd], o_sz);
            }
        };
        const out = encodeOpAlloc1(&.{}, .{ .dims = final_shape, .dt = out_dt }, InitRunner.run, .{
            full_out_shape, full_out_strides, nd, out_size,
        }) catch return -1;
        assignResult(res, out);
        return 0;
    }

    // Materialize if any non-singleton stride is negative, or if Stock `get_reduction_plan` selects `GeneralReduce`.
    var work_src: *ArrayBox = if (hasNegativeNonSingletonStride(src.meta()))
        (ensureContiguousBox(src) catch return -1)
    else blk_keep: {
        src.retain();
        break :blk_keep src;
    };
    defer work_src.release();

    var in_meta = buildStockReduceMeta(work_src.meta());
    var plan = stock_reduce.get_reduction_plan(in_meta, sorted_axes[0..n_sorted]);
    if (plan.plan_type == .GeneralReduce) {
        const contig = ensureContiguousBox(work_src) catch return -1;
        work_src.release();
        work_src = contig;
        in_meta = buildStockReduceMeta(work_src.meta());
        plan = stock_reduce.get_reduction_plan(in_meta, sorted_axes[0..n_sorted]);
    }

    const dec = stock_reduce.decideReduce(op, in_meta, out_size, sorted_axes[0..n_sorted], plan);
    const in_t = work_src.gpuTensor() catch return -1;
    const out_spec: OutputSpec = .{ .dims = final_shape, .dt = out_dt };

    const ReduceRunner = struct {
        fn run(
            ctx: *root.Context,
            enc: *ext.Encoder,
            outs: []const *ArrayBox,
            d: stock_reduce.ReduceDecision,
            it: ext.Tensor,
            i_sz: u64,
            sh: [ext.types.MAX_DIMS]i32,
            st: [ext.types.MAX_DIMS]i64,
            r_nd: usize,
            o_sz: u64,
        ) ext.Error!void {
            const ot = if (outs.len == 2) outs[1].outputTensor() else outs[0].outputTensor();
            const sc: ?ext.Tensor = if (outs.len == 2) outs[0].outputTensor() else null;
            return stock_reduce.encodeReduce(ctx, enc, d, it, ot, sc, i_sz, sh[0..r_nd], st[0..r_nd], o_sz);
        }
    };

    const out: *ArrayBox = if (dec.scratch_elems > 0) blk_sc: {
        const sc_len = std.math.cast(i32, dec.scratch_elems) orelse return failErr("[" ++ op_name ++ "] scratch exceeds i32");
        const sc_dims = [_]i32{sc_len};
        const outs = encodeOpAllocN(2, &.{work_src}, .{
            .{ .dims = &sc_dims, .dt = dec.out_type },
            out_spec,
        }, ReduceRunner.run, .{
            dec, in_t, in_meta.size, full_out_shape, full_out_strides, nd, out_size,
        }) catch return -1;
        outs[0].release();
        break :blk_sc outs[1];
    } else encodeOpAlloc1(&.{work_src}, out_spec, ReduceRunner.run, .{
        dec, in_t, in_meta.size, full_out_shape, full_out_strides, nd, out_size,
    }) catch return -1;

    assignResult(res, out);
    return 0;
}

fn runStockReduceAll(
    comptime op_name: []const u8,
    res: *mlx_array,
    a: mlx_array,
    keepdims: bool,
    comptime op: stock_reduce.ReduceOp,
    s: mlx_stream,
) c_int {
    const src = deviceBoxFromArr(op_name, a) orelse return -1;
    if (src.storage == .empty) return failErr("[" ++ op_name ++ "] the array handle is empty");
    const nd: usize = src.meta().ndim;
    var all_axes: [ext.types.MAX_DIMS]c_int = undefined;
    for (0..nd) |d| all_axes[d] = @intCast(d);
    return runStockReduceAxes(op_name, res, a, if (nd > 0) &all_axes else null, nd, keepdims, op, s);
}

pub fn mlx_sum_axis(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    const ax = [_]c_int{axis};
    return runStockReduceAxes("sum", res, a, &ax, 1, keepdims, .sum, s);
}
pub fn mlx_prod_axis(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    const ax = [_]c_int{axis};
    return runStockReduceAxes("prod", res, a, &ax, 1, keepdims, .prod, s);
}
pub fn mlx_mean_axis(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    const ax = [_]c_int{axis};
    return mlx_mean_axes(res, a, &ax, 1, keepdims, s);
}
pub fn mlx_max_axis(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    const ax = [_]c_int{axis};
    return runStockReduceAxes("max", res, a, &ax, 1, keepdims, .max, s);
}
pub fn mlx_min_axis(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    const ax = [_]c_int{axis};
    return runStockReduceAxes("min", res, a, &ax, 1, keepdims, .min, s);
}
pub fn mlx_all_axis(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    const ax = [_]c_int{axis};
    return runStockReduceAxes("all", res, a, &ax, 1, keepdims, .and_, s);
}
pub fn mlx_any_axis(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    const ax = [_]c_int{axis};
    return runStockReduceAxes("any", res, a, &ax, 1, keepdims, .or_, s);
}
pub fn mlx_logsumexp_axis(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    const ax = [_]c_int{axis};
    return mlx_logsumexp_axes(res, a, &ax, 1, keepdims, s);
}

pub fn mlx_max_axes(res: *mlx_array, a: mlx_array, axes: ?[*]const c_int, axes_num: usize, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    return runStockReduceAxes("max", res, a, axes, axes_num, keepdims, .max, s);
}
pub fn mlx_min_axes(res: *mlx_array, a: mlx_array, axes: ?[*]const c_int, axes_num: usize, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    return runStockReduceAxes("min", res, a, axes, axes_num, keepdims, .min, s);
}
pub fn mlx_all_axes(res: *mlx_array, a: mlx_array, axes: ?[*]const c_int, axes_num: usize, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    return runStockReduceAxes("all", res, a, axes, axes_num, keepdims, .and_, s);
}
pub fn mlx_prod_axes(res: *mlx_array, a: mlx_array, axes: ?[*]const c_int, axes_num: usize, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    return runStockReduceAxes("prod", res, a, axes, axes_num, keepdims, .prod, s);
}

/// Stock's logsumexp(a, axes, keepdims) (ops.cpp): rejects empty arrays and non-empty axes on 0-d
/// arrays; routes contiguous trailing last-dim reductions (preceding axes of size 1) through the
/// single-pass logsumexp kernel and composes general multi-axis reductions as
/// where(isinf(maxval), maxval, log(sum(exp(a - maxval), axes)) + maxval).
pub fn mlx_logsumexp_axes(res: *mlx_array, a: mlx_array, axes: ?[*]const c_int, axes_num: usize, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    const src = deviceBoxFromArr("logsumexp_axes", a) orelse return -1;
    if (src.storage == .empty) return failErr("[logsumexp] the array handle is empty");
    if (src.meta().elemCount() == 0) return failErr("[logsumexp] Received empty array.");
    const nd: usize = src.meta().ndim;
    if (nd == 0 and axes_num > 0) return failErr("[logsumexp] Received non-empty axes for array with 0 dimensions.");
    const out_dt: ext.DType = if (isFloatDType(src.meta().dtype)) src.meta().dtype else .float32;
    if (axes_num == 0) return mlx_astype(res, a, fromQsDType(out_dt), s);
    const ap = axes orelse return failErr("[logsumexp] the axes pointer is null");
    var norm: [ext.types.MAX_DIMS]usize = undefined;
    var seen: [ext.types.MAX_DIMS]bool = @splat(false);
    for (0..axes_num) |i| {
        const ax = normAxis(ap[i], nd) orelse return failErr("[logsumexp] axis is out of bounds for the array's dimensions.");
        if (seen[ax]) return failErr("[logsumexp] Received duplicate axis.");
        seen[ax] = true;
        norm[i] = ax;
    }

    // Match stock ops.cpp: check raw caller axes (`axes[i] + 1 == axes[i + 1]`) so e.g.
    // `{0, -1}` on shape `1xN` takes the composed path just as stock does.
    var reduce_last_dim = (ap[axes_num - 1] == @as(c_int, @intCast(nd - 1)) or ap[axes_num - 1] == -1);
    if (reduce_last_dim and axes_num >= 2) {
        var i = axes_num - 1;
        while (i > 0) : (i -= 1) {
            if (ap[i - 1] + 1 != ap[i] or src.meta().shape[norm[i - 1]] != 1) {
                reduce_last_dim = false;
                break;
            }
        }
    }
    if (reduce_last_dim) {
        const src_cast = castBox(src, out_dt) catch return -1;
        defer src_cast.release();
        const src_c = ensureContiguousBox(src_cast) catch return -1;
        defer src_c.release();
        var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
        for (0..nd) |d| out_dims[d] = if (d == nd - 1) 1 else src_c.meta().shape[d];
        const RunnerLse = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, st: ext.Tensor) ext.Error!void {
                return ext.ops.mlx_abi.logsumexpLastDim(ctx.dev, &ctx.pipelines, enc, st, outs[0].outputTensor());
            }
        };
        const out_box = encodeOpAlloc1(
            &.{src_c},
            .{ .dims = out_dims[0..nd], .dt = out_dt },
            RunnerLse.run,
            .{src_c.gpuTensor() catch return -1},
        ) catch return -1;
        defer out_box.release();
        if (!keepdims) return mlx_squeeze_axes(res, arrFromBox(out_box), axes, axes_num, s);
        assignRetained(res, out_box);
        return 0;
    }

    var maxval = mlx_array_new();
    defer _ = mlx_array_free(maxval);
    if (mlx_max_axes(&maxval, a, axes, axes_num, true, s) != 0) return -1;
    if (isFloatDType(src.meta().dtype)) {
        // Stock's Max reduction propagates NaN (unlike Metal's fmax), so preserve NaN in maxval.
        var nan_mask = mlx_array_new();
        defer _ = mlx_array_free(nan_mask);
        if (mlx_isnan(&nan_mask, a, s) != 0) return -1;
        var any_nan = mlx_array_new();
        defer _ = mlx_array_free(any_nan);
        if (mlx_any_axes(&any_nan, nan_mask, axes, axes_num, true, s) != 0) return -1;
        const nan_s = floatScalar(std.math.nan(f64), src.meta().dtype);
        if (nan_s.ctx == null) return -1;
        defer _ = mlx_array_free(nan_s);
        var max_with_nan = mlx_array_new();
        defer _ = mlx_array_free(max_with_nan);
        if (mlx_where(&max_with_nan, any_nan, nan_s, maxval, s) != 0) return -1;
        if (mlx_array_set(&maxval, max_with_nan) != 0) return -1;
    }

    var diff = mlx_array_new();
    defer _ = mlx_array_free(diff);
    if (mlx_subtract(&diff, a, maxval, s) != 0) return -1;
    var ex = mlx_array_new();
    defer _ = mlx_array_free(ex);
    if (mlx_exp(&ex, diff, s) != 0) return -1;
    var summed = mlx_array_new();
    defer _ = mlx_array_free(summed);
    if (mlx_sum_axes(&summed, ex, axes, axes_num, keepdims, s) != 0) return -1;
    var logged = mlx_array_new();
    defer _ = mlx_array_free(logged);
    if (mlx_log(&logged, summed, s) != 0) return -1;

    const lb = deviceBoxFromArr("logsumexp_axes", logged) orelse return -1;
    var out_sh: [ext.types.MAX_DIMS]c_int = undefined;
    for (0..lb.meta().ndim) |d| out_sh[d] = @intCast(lb.meta().shape[d]);
    var max_r = mlx_array_new();
    defer _ = mlx_array_free(max_r);
    if (mlx_reshape(&max_r, maxval, &out_sh, lb.meta().ndim, s) != 0) return -1;
    var out = mlx_array_new();
    defer _ = mlx_array_free(out);
    if (mlx_add(&out, logged, max_r, s) != 0) return -1;

    if (!isFloatDType(src.meta().dtype)) return mlx_array_set(res, out);
    var is_fin = mlx_array_new();
    defer _ = mlx_array_free(is_fin);
    if (mlx_isfinite(&is_fin, max_r, s) != 0) return -1;
    var not_fin = mlx_array_new();
    defer _ = mlx_array_free(not_fin);
    if (mlx_logical_not(&not_fin, is_fin, s) != 0) return -1;
    var is_nan = mlx_array_new();
    defer _ = mlx_array_free(is_nan);
    if (mlx_isnan(&is_nan, max_r, s) != 0) return -1;
    var not_nan = mlx_array_new();
    defer _ = mlx_array_free(not_nan);
    if (mlx_logical_not(&not_nan, is_nan, s) != 0) return -1;
    var is_inf = mlx_array_new();
    defer _ = mlx_array_free(is_inf);
    if (mlx_logical_and(&is_inf, not_fin, not_nan, s) != 0) return -1;
    return mlx_where(res, is_inf, max_r, out, s);
}

pub fn mlx_logsumexp(res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    const src = deviceBoxFromArr("logsumexp", a) orelse return -1;
    if (src.storage == .empty) return failErr("[logsumexp] the array handle is empty");
    const nd: usize = src.meta().ndim;
    var all_axes: [ext.types.MAX_DIMS]c_int = undefined;
    for (0..nd) |d| all_axes[d] = @intCast(d);
    return mlx_logsumexp_axes(res, a, if (nd > 0) &all_axes else null, nd, keepdims, s);
}
pub fn mlx_sum(res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    return runStockReduceAll("sum", res, a, keepdims, .sum, s);
}
pub fn mlx_prod(res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    return runStockReduceAll("prod", res, a, keepdims, .prod, s);
}
pub fn mlx_sum_axes(res: *mlx_array, a: mlx_array, axes: ?[*]const c_int, axes_num: usize, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    return runStockReduceAxes("sum", res, a, axes, axes_num, keepdims, .sum, s);
}
pub fn mlx_mean(res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    const src = deviceBoxFromArr("mean", a) orelse return -1;
    if (src.storage == .empty) return failErr("[mean] the array handle is empty");
    const nd: usize = src.meta().ndim;
    var all_axes: [ext.types.MAX_DIMS]c_int = undefined;
    for (0..nd) |d| all_axes[d] = @intCast(d);
    return mlx_mean_axes(res, a, if (nd > 0) &all_axes else null, nd, keepdims, s);
}
pub fn mlx_max(res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    return runStockReduceAll("max", res, a, keepdims, .max, s);
}
pub fn mlx_min(res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    return runStockReduceAll("min", res, a, keepdims, .min, s);
}
pub fn mlx_all(res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    return runStockReduceAll("all", res, a, keepdims, .and_, s);
}
pub fn mlx_any(res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    return runStockReduceAll("any", res, a, keepdims, .or_, s);
}

pub fn mlx_mean_axes(res: *mlx_array, a: mlx_array, axes: ?[*]const c_int, axes_num: usize, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    const src = deviceBoxFromArr("mean_axes", a) orelse return -1;
    if (src.storage == .empty) return -1;
    const out_dt: ext.DType = if (isFloatDType(src.meta().dtype)) src.meta().dtype else .float32;
    if (axes_num == 0) {
        if (src.meta().dtype == out_dt) return mlx_copy(res, a, s);
        const casted = castBox(src, out_dt) catch return -1;
        assignResult(res, casted);
        return 0;
    }
    const ap = axes orelse return -1;
    const nd: usize = src.meta().ndim;
    if (axes_num > nd) return -1;
    var norm: [ext.types.MAX_DIMS]usize = @splat(0);
    for (0..axes_num) |i| norm[i] = normAxis(ap[i], nd) orelse return -1;
    std.sort.insertion(usize, norm[0..axes_num], {}, struct {
        fn gt(_: void, lhs: usize, rhs: usize) bool {
            return lhs > rhs;
        }
    }.gt);
    for (1..axes_num) |i| {
        if (norm[i] == norm[i - 1]) return -1;
    }

    // Match Stock MLX `ops.cpp:2402-2404`: `multiply(sum(a, axes, keepdims), normalizer)`
    // where `normalizer = scalar(1.0 / numel, at_least_float(a.dtype()))`.
    var numel_f64: f64 = 1.0;
    for (0..axes_num) |i| {
        numel_f64 *= @floatFromInt(src.meta().shape[norm[i]]);
    }

    var sum_arr = mlx_array_new();
    defer _ = mlx_array_free(sum_arr);
    if (mlx_sum_axes(&sum_arr, a, axes, axes_num, keepdims, s) != 0) return -1;

    const inv_f64: f64 = 1.0 / numel_f64;
    const norm_arr = floatScalar(inv_f64, out_dt);
    if (norm_arr.ctx == null) return -1;
    defer _ = mlx_array_free(norm_arr);
    return mlx_multiply(res, sum_arr, norm_arr, s);
}

pub fn mlx_any_axes(res: *mlx_array, a: mlx_array, axes: ?[*]const c_int, axes_num: usize, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    return runStockReduceAxes("any", res, a, axes, axes_num, keepdims, .or_, s);
}

/// Stock MLX 0.33.0 `var(a, axes, keepdims, ddof)` (`mlx/ops.cpp`):
///   mu = mean(a, axes, keepdims=true)
///   v  = square(subtract(a, mu))
///   if ddof == 0 and numel > 0: mean(v, axes, keepdims)
///   else: divide(sum(v, axes, keepdims), scalar(max(0, numel - ddof), out_dt))
pub fn mlx_var_axes(res: *mlx_array, a: mlx_array, axes: ?[*]const c_int, axes_num: usize, keepdims: bool, ddof: c_int, s: mlx_stream) callconv(.c) c_int {
    const src = deviceBoxFromArr("var", a) orelse return -1;
    if (src.storage == .empty) return failErr("[var] the array handle is empty");
    const nd: usize = src.meta().ndim;
    const out_dt: ext.DType = if (isFloatDType(src.meta().dtype)) src.meta().dtype else .float32;
    var numel: f64 = 1.0;
    if (axes_num > 0) {
        const ap = axes orelse return failErr("[var] the axes pointer is null");
        var seen: [ext.types.MAX_DIMS]bool = @splat(false);
        for (ap[0..axes_num]) |axis| {
            const ax = normAxis(axis, nd) orelse return failErr("[var] axis out of bounds");
            if (seen[ax]) return failErr("[var] received duplicate axes");
            seen[ax] = true;
            numel *= @floatFromInt(src.meta().shape[ax]);
        }
    }

    var mu = mlx_array_new();
    defer _ = mlx_array_free(mu);
    if (mlx_mean_axes(&mu, a, axes, axes_num, true, s) != 0) return -1;
    var diff = mlx_array_new();
    defer _ = mlx_array_free(diff);
    if (mlx_subtract(&diff, a, mu, s) != 0) return -1;
    var sq = mlx_array_new();
    defer _ = mlx_array_free(sq);
    if (mlx_square(&sq, diff, s) != 0) return -1;

    if (ddof == 0 and numel > 0.0) {
        return mlx_mean_axes(res, sq, axes, axes_num, keepdims, s);
    }
    var v_sum = mlx_array_new();
    defer _ = mlx_array_free(v_sum);
    if (mlx_sum_axes(&v_sum, sq, axes, axes_num, keepdims, s) != 0) return -1;
    // Match stock ops.cpp:2536-2544: round numel and ddof to `out_dt` first, then subtract
    // and clamp with `maximum(..., 0)` in `out_dt`.
    const numel_arr = floatScalar(numel, out_dt);
    if (numel_arr.ctx == null) return -1;
    defer _ = mlx_array_free(numel_arr);
    const ddof_arr = floatScalar(@floatFromInt(ddof), out_dt);
    if (ddof_arr.ctx == null) return -1;
    defer _ = mlx_array_free(ddof_arr);
    const zero_arr = floatScalar(0.0, out_dt);
    if (zero_arr.ctx == null) return -1;
    defer _ = mlx_array_free(zero_arr);
    var sub_denom = mlx_array_new();
    defer _ = mlx_array_free(sub_denom);
    if (mlx_subtract(&sub_denom, numel_arr, ddof_arr, s) != 0) return -1;
    var denom = mlx_array_new();
    defer _ = mlx_array_free(denom);
    if (mlx_maximum(&denom, sub_denom, zero_arr, s) != 0) return -1;
    return mlx_divide(res, v_sum, denom, s);
}

pub fn mlx_var_axis(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, ddof: c_int, s: mlx_stream) callconv(.c) c_int {
    const ax = [_]c_int{axis};
    return mlx_var_axes(res, a, &ax, 1, keepdims, ddof, s);
}

pub fn mlx_var(res: *mlx_array, a: mlx_array, keepdims: bool, ddof: c_int, s: mlx_stream) callconv(.c) c_int {
    const src = deviceBoxFromArr("var", a) orelse return -1;
    if (src.storage == .empty) return failErr("[var] the array handle is empty");
    const nd: usize = src.meta().ndim;
    var all_axes: [ext.types.MAX_DIMS]c_int = undefined;
    for (0..nd) |d| all_axes[d] = @intCast(d);
    return mlx_var_axes(res, a, if (nd > 0) &all_axes else null, nd, keepdims, ddof, s);
}

pub fn mlx_std_axes(res: *mlx_array, a: mlx_array, axes: ?[*]const c_int, axes_num: usize, keepdims: bool, ddof: c_int, s: mlx_stream) callconv(.c) c_int {
    var v = mlx_array_new();
    defer _ = mlx_array_free(v);
    if (mlx_var_axes(&v, a, axes, axes_num, keepdims, ddof, s) != 0) return -1;
    return mlx_sqrt(res, v, s);
}

pub fn mlx_std_axis(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, ddof: c_int, s: mlx_stream) callconv(.c) c_int {
    const ax = [_]c_int{axis};
    return mlx_std_axes(res, a, &ax, 1, keepdims, ddof, s);
}

pub fn mlx_std(res: *mlx_array, a: mlx_array, keepdims: bool, ddof: c_int, s: mlx_stream) callconv(.c) c_int {
    const src = deviceBoxFromArr("std", a) orelse return -1;
    if (src.storage == .empty) return failErr("[std] the array handle is empty");
    const nd: usize = src.meta().ndim;
    var all_axes: [ext.types.MAX_DIMS]c_int = undefined;
    for (0..nd) |d| all_axes[d] = @intCast(d);
    return mlx_std_axes(res, a, if (nd > 0) &all_axes else null, nd, keepdims, ddof, s);
}

fn softmaxLastDimKernel(res: *mlx_array, src_raw: *ArrayBox, precise: bool) c_int {
    const src_c = ensureContiguousBox(src_raw) catch return -1;
    defer src_c.release();
    const nd: usize = src_c.meta().ndim;
    if (nd == 0) return -1;

    // Match Stock MLX `at_least_float(a.dtype())`: preserve f16/bf16/f32 natively,
    // promote integer/bool inputs to f32.
    const work_dt: ext.DType = switch (src_c.meta().dtype) {
        .float16 => .float16,
        .bfloat16 => .bfloat16,
        else => .float32,
    };
    const src = castBox(src_c, work_dt) catch return -1;
    defer src.release();

    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, st: ext.Tensor, ax_u: usize, prec: bool) ext.Error!void {
            return ext.ops.mlx_abi.softmaxAxisPrecise(ctx.dev, &ctx.pipelines, enc, st, outs[0].outputTensor(), ax_u, prec, abi_order);
        }
    };
    const out = encodeOpAlloc1(&.{src}, .{ .dims = src.meta().shapeSlice(), .dt = work_dt }, Runner.run, .{ (src.gpuTensor() catch return -1), nd - 1, precise }) catch return -1;
    assignResult(res, out);
    return 0;
}

pub fn mlx_softmax_axis(res: *mlx_array, a: mlx_array, axis: c_int, precise: bool, s: mlx_stream) callconv(.c) c_int {
    const ax = [_]c_int{axis};
    return mlx_softmax_axes(res, a, &ax, 1, precise, s);
}

pub fn mlx_argmax_axis(res: *mlx_array, a: mlx_array, axis: c_int, keepdims: bool, _: mlx_stream) callconv(.c) c_int {
    const src_raw = deviceBoxFromArr("argmax_axis", a) orelse return -1;
    if (src_raw.storage == .empty) return -1;
    if (src_raw.meta().elemCount() == 0) {
        return failErr("[argmax] Cannot argmax reduce zero size array.");
    }
    const nd: usize = src_raw.meta().ndim;
    const ax = normAxis(axis, nd) orelse return -1;

    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    const out_nd = reduceOutputShape(src_raw.meta().shapeSlice(), ax, keepdims, &out_dims);
    const out_spec: OutputSpec = .{ .dims = out_dims[0..out_nd], .dt = .uint32 };

    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, st: ext.Tensor, ax_u: usize) ext.Error!void {
            return ext.ops.mlx_abi.argmaxAxis(ctx.dev, &ctx.pipelines, enc, st, outs[0].outputTensor(), ax_u);
        }
    };
    const st = src_raw.gpuTensor() catch return -1;
    const out = encodeOpAlloc1(&.{src_raw}, out_spec, Runner.run, .{ st, ax }) catch return -1;
    assignResult(res, out);
    return 0;
}

/// Stock's argmax (ops.cpp): flattens `a` to 1-D, reduces along axis 0, and preserves `a.ndim()`
/// singleton dims when `keepdims && a.ndim() > 0` (0-d always squeezes to 0-d).
pub fn mlx_argmax(res: *mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) callconv(.c) c_int {
    const src = deviceBoxFromArr("argmax", a) orelse return -1;
    if (src.storage == .empty) return failErr("[argmax] the array handle is empty");
    if (src.meta().elemCount() == 0) return failErr("[argmax] Cannot argmax reduce zero size array.");
    const nd: usize = src.meta().ndim;
    var flat = mlx_array_new();
    defer _ = mlx_array_free(flat);
    if (mlx_flatten(&flat, a, 0, -1, s) != 0) return -1;
    var idx = mlx_array_new();
    defer _ = mlx_array_free(idx);
    if (mlx_argmax_axis(&idx, flat, 0, true, s) != 0) return -1;
    if (keepdims and nd > 0) {
        var out_shape: [ext.types.MAX_DIMS]c_int = @splat(1);
        return mlx_reshape(res, idx, &out_shape, nd, s);
    }
    return mlx_squeeze(res, idx, s);
}

fn runCumAxis(res: *mlx_array, a: mlx_array, axis: c_int, reverse: bool, inclusive: bool, is_max: bool, is_prod: bool, out_dt_opt: mlx_optional_dtype) c_int {
    const src_raw = deviceBoxFromArr("runCumAxis", a) orelse return -1;
    if (src_raw.storage == .empty) return failErr("[cum] the array handle is empty");
    const src_c = ensureContiguousBox(src_raw) catch return -1;
    defer src_c.release();
    const nd: usize = src_c.meta().ndim;
    const ax = normAxis(axis, nd) orelse return failErr("[cum] axis out of bounds");
    const oai = computeOuterAxisInner(src_c.meta().shapeSlice(), ax);

    const cast_dt: ext.DType = if (out_dt_opt.has_value) (toQsDType(out_dt_opt.value) catch return -1) else src_c.meta().dtype;
    // Stock ops.cpp cumsum: `auto x = dtype ? astype(a, *dtype) : a; auto out_type = x.dtype() == bool_ ? int32 : x.dtype();`
    const target_dt: ext.DType = if (!is_max and !is_prod and cast_dt == .bool_) .int32 else cast_dt;
    if (oai.outer * oai.inner == 0 or oai.axis_len == 0) {
        const out_empty = allocOutputBox(src_c.meta().shapeSlice(), target_dt) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }

    const src_t = if (src_c.meta().dtype != cast_dt) (castBox(src_c, cast_dt) catch return -1) else blk: {
        src_c.retain();
        break :blk src_c;
    };
    defer src_t.release();

    const work_dt: ext.DType = switch (target_dt) {
        .bfloat16 => .bfloat16,
        .float32 => .float32,
        .float16 => if (is_prod) .float16 else .float32,
        .int32, .uint32, .bool_, .int8, .uint8, .int16, .uint16 => .int32,
        .int64 => .int64,
        .uint64 => .uint64,
    };
    const src = if (src_t.meta().dtype != work_dt) (castBox(src_t, work_dt) catch return -1) else blk: {
        src_t.retain();
        break :blk src_t;
    };
    defer src.release();

    const fn_name: [:0]const u8 = switch (work_dt) {
        .bfloat16 => "qs_cum_axis_bf16",
        .float32 => "qs_cum_axis_f32",
        .float16 => "qs_cum_axis_f16",
        .int32 => "qs_cum_axis_i32",
        .int64, .uint64 => "qs_cum_axis_u64",
        else => unreachable,
    };
    var flags: u32 = 0;
    if (reverse) flags |= 1;
    if (inclusive) flags |= 2;
    if (is_max) flags |= 4;
    if (is_prod) flags |= 8;
    if (target_dt == .int64) flags |= 16;
    const params: QsCumParams = .{ .outer = oai.outer, .axis_len = oai.axis_len, .inner = oai.inner, .flags = flags };
    const is_float_prod = is_prod and (work_dt == .float32 or work_dt == .bfloat16 or work_dt == .float16);
    const grid_x: u32 = if (is_float_prod and oai.inner == 1) oai.outer else oai.outer * oai.inner;
    const tg_x: u32 = if (is_float_prod) blk_tg: {
        if (oai.inner == 1) {
            const sz: u32 = oai.axis_len;
            const raw: u32 = if (sz <= 4096)
                ((sz + 127) / 128) * 32
            else if (sz <= 8192)
                ((sz / 2 + 127) / 128) * 32
            else
                1024;
            break :blk_tg @min(@max(raw, 32), 1024);
        } else {
            break :blk_tg 32;
        }
    } else 256;

    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, st: ext.Tensor, p: QsCumParams, nm: [:0]const u8, gx: u32, tx: u32) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(st, 0);
            try enc.setTensor(outs[0].outputTensor(), 1);
            try enc.setValue(QsCumParams, &p, 2);
            const max_tx = pso.max_tg_threads & ~@as(u32, 31);
            const eff_tx = if (max_tx > 0) @min(tx, max_tx) else tx;
            try enc.dispatchThreadgroups(.{ gx, 1, 1 }, .{ eff_tx, 1, 1 });
        }
    };
    const out = encodeOpAlloc1(&.{src}, .{ .dims = src.meta().shapeSlice(), .dt = work_dt }, Runner.run, .{ (src.gpuTensor() catch return -1), params, fn_name, grid_x, tg_x }) catch return -1;
    defer out.release();
    if (work_dt != target_dt) {
        const casted = castBox(out, target_dt) catch return -1;
        assignResult(res, casted);
        return 0;
    }
    assignRetained(res, out);
    return 0;
}

pub fn mlx_cumsum_axis(res: *mlx_array, a: mlx_array, axis: c_int, reverse: bool, inclusive: bool, dtype: mlx_optional_dtype, _: mlx_stream) callconv(.c) c_int {
    return runCumAxis(res, a, axis, reverse, inclusive, false, false, dtype);
}

pub fn mlx_cumsum(res: *mlx_array, a: mlx_array, reverse: bool, inclusive: bool, dtype: mlx_optional_dtype, s: mlx_stream) callconv(.c) c_int {
    var flat = mlx_array_new();
    defer _ = mlx_array_free(flat);
    if (mlx_flatten(&flat, a, 0, -1, s) != 0) return -1;
    return mlx_cumsum_axis(res, flat, 0, reverse, inclusive, dtype, s);
}

pub fn mlx_cumprod_axis(res: *mlx_array, a: mlx_array, axis: c_int, reverse: bool, inclusive: bool, dtype: mlx_optional_dtype, _: mlx_stream) callconv(.c) c_int {
    return runCumAxis(res, a, axis, reverse, inclusive, false, true, dtype);
}

pub fn mlx_cumprod(res: *mlx_array, a: mlx_array, reverse: bool, inclusive: bool, dtype: mlx_optional_dtype, s: mlx_stream) callconv(.c) c_int {
    var flat = mlx_array_new();
    defer _ = mlx_array_free(flat);
    if (mlx_flatten(&flat, a, 0, -1, s) != 0) return -1;
    return mlx_cumprod_axis(res, flat, 0, reverse, inclusive, dtype, s);
}

pub fn mlx_cummax_axis(res: *mlx_array, a: mlx_array, axis: c_int, reverse: bool, inclusive: bool, _: mlx_stream) callconv(.c) c_int {
    return runCumAxis(res, a, axis, reverse, inclusive, true, false, mlx_optional_dtype.none());
}

// ── Gather / Scatter Axis Ops (`take`, `take_along`, `put_along`, `scatter_add`) ─

pub fn mlx_take_axis(res: *mlx_array, table: mlx_array, ids: mlx_array, axis: c_int, _: mlx_stream) callconv(.c) c_int {
    const t_raw = deviceBoxFromArr("take_axis", table) orelse return -1;
    const id_raw = deviceBoxFromArr("take_axis", ids) orelse return -1;
    if (t_raw.storage == .empty or id_raw.storage == .empty) return -1;
    const nd: usize = t_raw.meta().ndim;
    const ax = normAxis(axis, nd) orelse return -1;

    // Fast path 1: vectorized 32B/thread (16 BF16 = 2x uint4) row gather along axis 0
    // Covers embedding lookup [V, 2048] and multi-dim PLE gathers [V, L, D] for int32/uint32 ids.
    if (ax == 0 and nd >= 2 and t_raw.meta().dtype == .bfloat16 and
        (id_raw.meta().dtype == .int32 or id_raw.meta().dtype == .uint32) and
        t_raw.meta().isRowContiguous() and id_raw.meta().isRowContiguous() and
        (t_raw.gpuTensor() catch return -1).mtlBuf() != null)
    {
        var inner_elems: usize = 1;
        var inner_ok = true;
        for (1..nd) |d| {
            inner_elems = std.math.mul(usize, inner_elems, @intCast(t_raw.meta().shape[d])) catch {
                inner_ok = false;
                break;
            };
        }
        const out_nd_v: usize = nd - 1 + id_raw.meta().ndim;
        if (inner_ok and inner_elems >= 16 and (inner_elems & 15) == 0 and out_nd_v <= ext.types.MAX_DIMS) {
            var out_dims_v: [ext.types.MAX_DIMS]i32 = @splat(0);
            var pos_v: usize = 0;
            for (0..id_raw.meta().ndim) |i| {
                out_dims_v[pos_v] = id_raw.meta().shape[i];
                pos_v += 1;
            }
            for (1..nd) |i| {
                out_dims_v[pos_v] = t_raw.meta().shape[i];
                pos_v += 1;
            }
            const RunnerVec16 = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, tbl_t: ext.Tensor, id_t: ext.Tensor) ext.Error!void {
                    return ext.ops.mlx_abi.takeAxisVec16Bf16(ctx.dev, &ctx.pipelines, enc, tbl_t, id_t, outs[0].outputTensor());
                }
            };
            const out_v = encodeOpAlloc1(&.{ t_raw, id_raw }, .{ .dims = out_dims_v[0..out_nd_v], .dt = .bfloat16 }, RunnerVec16.run, .{ (t_raw.gpuTensor() catch return -1), (id_raw.gpuTensor() catch return -1) }) catch return -1;
            assignResult(res, out_v);
            return 0;
        }
    }

    // Fast path 2: embedding lookup (table 2D, axis 0, int32 ids, bf16/f32)
    if (ax == 0 and nd == 2 and id_raw.meta().dtype == .int32 and
        t_raw.meta().isRowContiguous() and id_raw.meta().isRowContiguous() and
        (t_raw.meta().dtype == .bfloat16 or t_raw.meta().dtype == .float32))
    {
        if (@as(usize, id_raw.meta().ndim) + 1 > ext.types.MAX_DIMS) return -1;
        var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
        for (0..id_raw.meta().ndim) |i| out_dims[i] = id_raw.meta().shape[i];
        out_dims[id_raw.meta().ndim] = t_raw.meta().shape[1];
        const out_nd: usize = @as(usize, id_raw.meta().ndim) + 1;
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, tbl: ext.Tensor, id_t: ext.Tensor) ext.Error!void {
                return ext.ops.mlx_abi.embedTake(ctx.dev, &ctx.pipelines, enc, tbl, id_t, outs[0].outputTensor());
            }
        };
        const out = encodeOpAlloc1(&.{ t_raw, id_raw }, .{ .dims = out_dims[0..out_nd], .dt = t_raw.meta().dtype }, Runner.run, .{ (t_raw.gpuTensor() catch return -1), (id_raw.gpuTensor() catch return -1) }) catch return -1;
        assignResult(res, out);
        return 0;
    }

    const tbl = ensureContiguousBox(t_raw) catch return -1;
    defer tbl.release();
    const idx_dt: ext.DType = if (id_raw.meta().dtype == .uint32) .uint32 else .int32;
    const id_cast = castBox(id_raw, idx_dt) catch return -1;
    defer id_cast.release();
    const id_c = ensureContiguousBox(id_cast) catch return -1;
    defer id_c.release();

    const out_nd: usize = nd - 1 + id_c.meta().ndim;
    if (out_nd > ext.types.MAX_DIMS) return -1;
    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    var pos: usize = 0;
    for (0..ax) |i| { out_dims[pos] = tbl.meta().shape[i]; pos += 1; }
    for (0..id_c.meta().ndim) |i| { out_dims[pos] = id_c.meta().shape[i]; pos += 1; }
    for (ax + 1..nd) |i| { out_dims[pos] = tbl.meta().shape[i]; pos += 1; }

    const out_tmp = ext.Tensor.initContiguous(null, 0, null, out_dims[0..out_nd], tbl.meta().dtype) catch return -1;
    const total: u32 = std.math.cast(u32, out_tmp.elemCount()) orelse return -1;
    if (total == 0) {
        const out_empty = allocOutputBox(out_dims[0..out_nd], tbl.meta().dtype) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }

    const oai = computeOuterAxisInner(tbl.meta().shapeSlice(), ax);
    // Vectorized axis-0 BF16 gather after index cast / contiguity normalization (e.g. int64 ids).
    if (ax == 0 and nd >= 2 and tbl.meta().dtype == .bfloat16 and (tbl.gpuTensor() catch return -1).mtlBuf() != null and
        oai.inner >= 16 and (oai.inner & 15) == 0)
    {
        const RunnerVec16Post = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, tbl_t: ext.Tensor, id_t: ext.Tensor) ext.Error!void {
                return ext.ops.mlx_abi.takeAxisVec16Bf16(ctx.dev, &ctx.pipelines, enc, tbl_t, id_t, outs[0].outputTensor());
            }
        };
        const out = encodeOpAlloc1(&.{ tbl, id_c }, .{ .dims = out_dims[0..out_nd], .dt = tbl.meta().dtype }, RunnerVec16Post.run, .{ (tbl.gpuTensor() catch return -1), (id_c.gpuTensor() catch return -1) }) catch return -1;
        assignResult(res, out);
        return 0;
    }
    const params: QsTakeAxisParams = .{
        .total = total,
        .outer = oai.outer,
        .axis_len = oai.axis_len,
        .idx_len = @intCast(id_c.meta().elemCount()),
        .inner = oai.inner,
        .idx_is_u32 = if (idx_dt == .uint32) 1 else 0,
    };
    const fn_name: [:0]const u8 = switch (tbl.meta().dtype.byteSize()) {
        1 => "qs_take_axis_u8",
        2 => "qs_take_axis_u16",
        4 => "qs_take_axis_u32",
        8 => "qs_take_axis_u64",
        else => return -1,
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, st: ext.Tensor, it: ext.Tensor, p: QsTakeAxisParams, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(st, 0);
            try enc.setTensorReadOnly(it, 1);
            try enc.setTensor(outs[0].outputTensor(), 2);
            try enc.setValue(QsTakeAxisParams, &p, 3);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    const out = encodeOpAlloc1(&.{ tbl, id_c }, .{ .dims = out_dims[0..out_nd], .dt = tbl.meta().dtype }, Runner.run, .{ (tbl.gpuTensor() catch return -1), (id_c.gpuTensor() catch return -1), params, fn_name }) catch return -1;
    assignResult(res, out);
    return 0;
}

/// Fused embedding lookup + last-axis tile (`[V, H]` x `ids [M]` -> `out_dims` with `tile_copies`
/// copies of each row). 0-ULP exact raw byte gather+tile via `qs_embed_take_{bf16,f32}`, saving
/// the intermediate `[M, H]` buffer and dispatch barrier.
pub fn mlx_embed_take_tile(
    res: *mlx_array,
    table: mlx_array,
    ids: mlx_array,
    tile_copies: c_int,
    out_dims_ptr: [*]const c_int,
    out_ndim: usize,
    _: mlx_stream,
) callconv(.c) c_int {
    if (tile_copies < 1 or out_ndim == 0 or out_ndim > ext.types.MAX_DIMS) return -1;
    const t_raw = deviceBoxFromArr("embed_take_tile", table) orelse return -1;
    const id_raw = deviceBoxFromArr("embed_take_tile", ids) orelse return -1;
    if (t_raw.storage == .empty or id_raw.storage == .empty) return -1;
    if (t_raw.meta().ndim != 2 or !t_raw.meta().isRowContiguous()) return -1;
    if (t_raw.meta().dtype != .bfloat16 and t_raw.meta().dtype != .float32) return -1;
    if (id_raw.meta().dtype != .int32) return -1;

    const id_c = ensureContiguousBox(id_raw) catch return -1;
    defer id_c.release();
    if (id_c.meta().elemCount() > std.math.maxInt(u32)) return -1;

    const tc_u32: u32 = @intCast(tile_copies);
    const expected_elems = std.math.mul(
        usize,
        id_c.meta().elemCount(),
        std.math.mul(usize, @as(usize, tc_u32), @intCast(t_raw.meta().shape[1])) catch return -1,
    ) catch return -1;

    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    var out_elems: usize = 1;
    for (0..out_ndim) |i| {
        const d: i32 = @intCast(out_dims_ptr[i]);
        if (d < 0) return -1;
        dims[i] = d;
        out_elems = std.math.mul(usize, out_elems, @intCast(d)) catch return -1;
    }
    if (out_elems != expected_elems) return -1;

    if (out_elems == 0) {
        const out_empty = allocOutputBox(dims[0..out_ndim], t_raw.meta().dtype) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }

    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, tbl: ext.Tensor, id_t: ext.Tensor, tc: u32) ext.Error!void {
            return ext.ops.mlx_abi.embedTakeTile(ctx.dev, &ctx.pipelines, enc, tbl, id_t, outs[0].outputTensor(), tc);
        }
    };
    const out = encodeOpAlloc1(&.{ t_raw, id_c }, .{ .dims = dims[0..out_ndim], .dt = t_raw.meta().dtype }, Runner.run, .{ (t_raw.gpuTensor() catch return -1), (id_c.gpuTensor() catch return -1), tc_u32 }) catch return -1;
    assignResult(res, out);
    return 0;
}

/// Stock's gather (ops.cpp): the index arrays broadcast to a shape B, and
/// out[b, t] = a[start + t] with start[axes[k]] = indices[k][b] (negative signed indices count
/// from the end; out-of-range indices are undefined in stock and clamp to element 0 along that
/// axis here, matching `take_axis`) and 0 elsewhere, for t over slice_sizes; out's shape is B
/// followed by slice_sizes. Pure data movement, so the bits are a's. Contiguous whole-row axis-0
/// gathers with contiguous int32/uint32 indices use `take_axis`; every other case dispatches one
/// `qs_gather_u{8,16,32,64}` kernel reading all 8 integer index dtypes and arbitrary strides
/// directly.
pub fn mlx_gather(res: *mlx_array, a: mlx_array, indices: mlx_vector_array, axes: ?[*]const c_int, axes_num: usize, slice_sizes: ?[*]const c_int, slice_sizes_num: usize, s: mlx_stream) callconv(.c) c_int {
    const src = deviceBoxFromArr("gather", a) orelse return -1;
    if (src.storage == .empty) return failErr("[gather] the array handle is empty");
    const nd: usize = src.meta().ndim;
    const n_idx = mlx_vector_array_size(indices);
    if (n_idx > nd) return failErr("[gather] Too many index arrays.");
    const ap: [*]const c_int = if (axes_num > 0) (axes orelse return failErr("[gather] the axes pointer is null")) else undefined;
    var seen: [ext.types.MAX_DIMS]bool = @splat(false);
    for (0..axes_num) |i| {
        if (ap[i] < 0 or ap[i] >= nd) return failErr("[gather] Axes don't match array dimensions.");
        if (seen[@intCast(ap[i])]) return failErr("[gather] Repeat axes not allowed in gather.");
        seen[@intCast(ap[i])] = true;
    }
    if (n_idx != axes_num) return failErr("[gather] Number of index arrays does not match number of axes.");
    var idx: [ext.types.MAX_DIMS]mlx_array = undefined;
    var n_got: usize = 0;
    defer {
        for (idx[0..n_got]) |x| _ = mlx_array_free(x);
    }
    for (0..n_idx) |k| {
        idx[k] = mlx_array_new();
        n_got += 1;
        if (mlx_vector_array_get(&idx[k], indices, k) != 0) return -1;
        const ib = deviceBoxFromArr("gather", idx[k]) orelse return -1;
        if (ib.meta().dtype == .bool_) return failErr("[Gather] Boolean indices not supported.");
        if (isFloatDType(ib.meta().dtype)) return failErr("[gather] Got indices with invalid dtype. Indices must be integral.");
    }
    if (slice_sizes_num != nd) return failErr("[gather] Got slice_sizes with the wrong size for the array.");
    const sp: [*]const c_int = if (nd > 0) (slice_sizes orelse return failErr("[gather] the slice_sizes pointer is null")) else undefined;
    const a_size = src.meta().elemCount();
    var slice_total: usize = 1;
    for (0..nd) |d| {
        if (a_size != 0 and (sp[d] < 0 or sp[d] > src.meta().shape[d])) return failErr("[gather] Slice sizes must be in [0, a.shape(i)].");
        if (sp[d] < 0) return failErr("[gather] Slice sizes must be in [0, a.shape(i)].");
        slice_total *= @intCast(sp[d]);
    }

    var b_dims: [ext.types.MAX_DIMS]c_int = @splat(1);
    var b_nd: usize = 0;
    for (idx[0..n_idx]) |x| {
        const ib = deviceBoxFromArr("gather", x).?;
        const in_nd: usize = ib.meta().ndim;
        if (in_nd > b_nd) {
            const shift = in_nd - b_nd;
            var d = b_nd;
            while (d > 0) : (d -= 1) b_dims[d - 1 + shift] = b_dims[d - 1];
            for (0..shift) |j| b_dims[j] = 1;
            b_nd = in_nd;
        }
        for (0..in_nd) |j| {
            const bd = &b_dims[b_nd - in_nd + j];
            const v: c_int = @intCast(ib.meta().shape[j]);
            if (v == bd.* or v == 1) continue;
            if (bd.* != 1) return failErr("[gather] the index arrays do not broadcast together");
            bd.* = v;
        }
    }
    if (b_nd + nd > ext.types.MAX_DIMS) return failErr("[gather] the output has too many dimensions");
    var out_dims: [ext.types.MAX_DIMS]c_int = undefined;
    var b_size: usize = 1;
    for (0..b_nd) |d| {
        out_dims[d] = b_dims[d];
        b_size *= @intCast(b_dims[d]);
    }
    for (0..nd) |d| out_dims[b_nd + d] = sp[d];
    const out_nd = b_nd + nd;
    if (a_size == 0 and b_size != 0 and slice_total != 0)
        return failErr("[gather] If the input is empty, either the indices must be empty or the total slice size must be 0.");
    if (b_size == 0 or slice_total == 0) return mlx_zeros(res, &out_dims, out_nd, fromQsDType(src.meta().dtype), s);

    // Contiguous one-index axis-0 whole-row gather with contiguous int32/uint32 indices: take_axis
    // (1 dispatch, 1D coalesced grid), then the slice's axis of size 1. Non-contiguous or narrow/64-bit
    // index gathers go straight to qs_gather_* so they stay 1 dispatch with zero copy/cast.
    if (nd == 0) return mlx_copy(res, a, s); // no index arrays and an empty slice shape
    var whole_rows = n_idx == 1 and ap[0] == 0 and sp[0] == 1 and src.meta().isRowContiguous();
    if (whole_rows) {
        const ib0 = deviceBoxFromArr("gather", idx[0]) orelse return -1;
        if (!ib0.meta().isRowContiguous() or (ib0.meta().dtype != .int32 and ib0.meta().dtype != .uint32)) {
            whole_rows = false;
        }
    }
    if (whole_rows) {
        for (1..nd) |d| {
            if (sp[d] != src.meta().shape[d]) whole_rows = false;
        }
    }
    if (whole_rows) {
        var taken = mlx_array_new();
        defer _ = mlx_array_free(taken);
        if (mlx_take_axis(&taken, a, idx[0], 0, s) != 0) return -1;
        return mlx_reshape(res, taken, &out_dims, out_nd, s);
    }

    const dt = src.meta().dtype;
    const fn_name: [:0]const u8 = switch (dt.byteSize()) {
        1 => "qs_gather_u8",
        2 => "qs_gather_u16",
        4 => "qs_gather_u32",
        8 => "qs_gather_u64",
        else => return failErr("[gather] unsupported element width"),
    };
    const slice_n = std.math.cast(u32, slice_total) orelse return failErr("[gather] the slice is too large");
    const batch_n = std.math.cast(u32, b_size) orelse return failErr("[gather] the index arrays are too large");
    var p: QsGatherParams = .{
        .n_idx = @intCast(n_idx),
        .b_nd = @intCast(b_nd),
        .nd = @intCast(nd),
        .slice_total = slice_n,
        .batch_total = batch_n,
    };
    for (0..b_nd) |d| p.b_dims[d] = b_dims[d];
    for (0..nd) |d| {
        p.slice_sizes[d] = sp[d];
        p.src_strides[d] = src.meta().strides[d];
    }
    // The boxes the kernel reads: the source array, then each index array directly (zero cast/copy).
    var boxes: [1 + ext.types.MAX_DIMS]*ArrayBox = undefined;
    var in_tensors: [1 + ext.types.MAX_DIMS]ext.Tensor = undefined;
    boxes[0] = src;
    in_tensors[0] = src.gpuTensor() catch return -1;
    for (0..n_idx) |k| {
        const ib = deviceBoxFromArr("gather", idx[k]) orelse return -1;
        const kind: u32 = switch (ib.meta().dtype) {
            .int32 => 0,
            .uint32 => 1,
            .int64 => 2,
            .uint64 => 3,
            .int8 => 4,
            .uint8 => 5,
            .int16 => 6,
            .uint16 => 7,
            else => return failErr("[gather] Got indices with invalid dtype. Indices must be integral."),
        };
        boxes[1 + k] = ib;
        in_tensors[1 + k] = ib.gpuTensor() catch return -1;
        const it = ib.meta();
        // Broadcast to the batch shape: a missing or size-1 dimension has stride 0.
        for (0..it.ndim) |j| {
            if (it.shape[j] != 1) p.idx_strides[k * ext.types.MAX_DIMS + b_nd - it.ndim + j] = it.strides[j];
        }
        const ax: usize = @intCast(ap[k]);
        p.ax_size[k] = src.meta().shape[ax];
        p.ax_stride[k] = src.meta().strides[ax];
        p.idx_kind[k] = kind;
    }
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, tensors: []const ext.Tensor, params: QsGatherParams, n_slice: u32, n_batch: u32, nm: [:0]const u8) ext.Error!void {
            enc.setPipeline(try getElemPso(ctx.dev, &ctx.pipelines, nm));
            try enc.setTensorReadOnly(tensors[0], 0);
            try enc.setTensor(outs[0].outputTensor(), 1);
            try enc.setValue(QsGatherParams, &params, 2);
            // The kernel declares every index slot, so unused ones repeat the last bound input.
            for (0..ext.types.MAX_DIMS) |k| try enc.setTensorReadOnly(tensors[@min(1 + k, tensors.len - 1)], @intCast(3 + k));
            const tg_x = @min(n_slice, 256);
            try enc.dispatchThreads(.{ n_slice, n_batch, 1 }, .{ tg_x, @min(n_batch, 256 / tg_x), 1 });
        }
    };
    const in = boxes[0 .. 1 + n_idx];
    const in_t = in_tensors[0 .. 1 + n_idx];
    const out = encodeOpAlloc1(in, .{ .dims = out_dims[0..out_nd], .dt = dt }, Runner.run, .{ in_t, p, slice_n, batch_n, fn_name }) catch |e| {
        recordError(@errorName(e));
        return -1;
    };
    assignResult(res, out);
    return 0;
}

pub fn mlx_take(res: *mlx_array, a: mlx_array, indices: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const ab = deviceBoxFromArr("take", a) orelse return -1;
    if (ab.storage == .empty) return -1;
    const flat_sh = [_]c_int{@intCast(ab.meta().elemCount())};
    var flat = mlx_array_new();
    defer _ = mlx_array_free(flat);
    if (mlx_reshape(&flat, a, &flat_sh, 1, s) != 0) return -1;
    return mlx_take_axis(res, flat, indices, 0, s);
}

fn takeAlongAxisImpl(res: *mlx_array, a: mlx_array, indices: mlx_array, axis: c_int, bf16_sort_select: bool) c_int {
    const src_raw = deviceBoxFromArr("take_along_axis", a) orelse return -1;
    const idx_raw = deviceBoxFromArr("take_along_axis", indices) orelse return -1;
    if (src_raw.storage == .empty or idx_raw.storage == .empty) return -1;
    const src = ensureContiguousBox(src_raw) catch return -1;
    defer src.release();
    const nd: usize = src.meta().ndim;
    const ax = normAxis(axis, nd) orelse return -1;

    const idx_dt: ext.DType = if (idx_raw.meta().dtype == .uint32) .uint32 else .int32;
    const idx_cast = castBox(idx_raw, idx_dt) catch return -1;
    defer idx_cast.release();

    // Broadcast indices to match src on non-axis dims
    var idx_target_shape: [ext.types.MAX_DIMS]c_int = @splat(0);
    for (0..nd) |d| {
        const sd = src.meta().shape[d];
        const id = if (d + idx_cast.meta().ndim >= nd) idx_cast.meta().shape[d + idx_cast.meta().ndim - nd] else 1;
        idx_target_shape[d] = if (d == ax) @intCast(id) else @intCast(@max(sd, id));
    }
    var idx_bcast = mlx_array_new();
    defer _ = mlx_array_free(idx_bcast);
    if (mlx_broadcast_to(&idx_bcast, arrFromBox(idx_cast), &idx_target_shape, nd, mlx_default_gpu_stream_new()) != 0) return -1;
    const idx_c = ensureContiguousBox(deviceBoxFromArr("take_along_axis", idx_bcast).?) catch return -1;
    defer idx_c.release();

    const total: u32 = std.math.cast(u32, idx_c.meta().elemCount()) orelse return -1;
    if (total == 0) {
        const out_empty = allocOutputBox(idx_c.meta().shapeSlice(), src.meta().dtype) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }

    const oai = computeOuterAxisInner(src.meta().shapeSlice(), ax);
    const params: QsAlongAxisParams = .{
        .outer = oai.outer,
        .src_axis = oai.axis_len,
        .idx_axis = @intCast(idx_c.meta().shape[ax]),
        .inner = oai.inner,
        .idx_is_u32 = if (idx_dt == .uint32) 1 else 0,
        .val_is_scalar = 0,
    };
    const fn_name: [:0]const u8 = if (bf16_sort_select and src.meta().dtype == .bfloat16)
        "qs_take_along_bf16"
    else switch (src.meta().dtype.byteSize()) {
        1 => "qs_take_along_u8",
        2 => "qs_take_along_u16",
        4 => "qs_take_along_u32",
        8 => "qs_take_along_u64",
        else => return -1,
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, st: ext.Tensor, it: ext.Tensor, p: QsAlongAxisParams, tot: u32, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(st, 0);
            try enc.setTensorReadOnly(it, 1);
            try enc.setTensor(outs[0].outputTensor(), 2);
            try enc.setValue(QsAlongAxisParams, &p, 3);
            try enc.dispatchThreads(.{ tot, 1, 1 }, .{ @min(tot, 256), 1, 1 });
        }
    };
    const out = encodeOpAlloc1(&.{ src, idx_c }, .{ .dims = idx_c.meta().shapeSlice(), .dt = src.meta().dtype }, Runner.run, .{ (src.gpuTensor() catch return -1), (idx_c.gpuTensor() catch return -1), params, total, fn_name }) catch return -1;
    assignResult(res, out);
    return 0;
}

pub fn mlx_take_along_axis(res: *mlx_array, a: mlx_array, indices: mlx_array, axis: c_int, _: mlx_stream) callconv(.c) c_int {
    return takeAlongAxisImpl(res, a, indices, axis, false);
}

/// One thread per index element; on a repeated index the last position along the axis wins (see the
/// kernels). `claim` holds one word per destination, or a single unread word for a scalar value.
fn encodePutAlongAxis(idx: *ArrayBox, vals: *ArrayBox, out: *ArrayBox, params: QsAlongAxisParams, fn_name: [:0]const u8) ext.Error!void {
    const n_idx = std.math.cast(u32, idx.meta().elemCount()) orelse return ext.Error.InvalidShape;
    const n_out = std.math.cast(u32, out.meta().elemCount()) orelse return ext.Error.InvalidShape;
    const n_claim: u32 = if (params.val_is_scalar != 0) 1 else n_out;
    const claim = try allocOutputBox(&.{std.math.cast(i32, n_claim) orelse return ext.Error.InvalidShape}, .uint32);
    defer claim.release();
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, it: ext.Tensor, vt: ext.Tensor, ot: ext.Tensor, ct: ext.Tensor, p: QsAlongAxisParams, ni: u32, nc: u32, nm: [:0]const u8) ext.Error!void {
            if (p.val_is_scalar == 0) {
                enc.setPipeline(try getElemPso(ctx.dev, &ctx.pipelines, "qs_put_along_clear"));
                try enc.setTensor(ct, 0);
                try enc.dispatchThreads(.{ nc, 1, 1 }, .{ @min(nc, 256), 1, 1 });
                if (enc.recorder == null) enc.memoryBarrierBuffers();
                enc.setPipeline(try getElemPso(ctx.dev, &ctx.pipelines, "qs_put_along_claim"));
                try enc.setTensorReadOnly(it, 0);
                try enc.setTensor(ct, 1);
                try enc.setValue(QsAlongAxisParams, &p, 3);
                try enc.dispatchThreads(.{ ni, 1, 1 }, .{ @min(ni, 256), 1, 1 });
                if (enc.recorder == null) enc.memoryBarrierBuffers();
            }
            enc.setPipeline(try getElemPso(ctx.dev, &ctx.pipelines, nm));
            try enc.setTensorReadOnly(it, 0);
            try enc.setTensorReadOnly(vt, 1);
            try enc.setTensor(ot, 2);
            try enc.setValue(QsAlongAxisParams, &p, 3);
            try enc.setTensorReadOnly(ct, 4);
            try enc.dispatchThreads(.{ ni, 1, 1 }, .{ @min(ni, 256), 1, 1 });
        }
    };
    try encodeOp(&.{ idx, vals }, &.{ out, claim }, Runner.run, .{ try idx.gpuTensor(), try vals.gpuTensor(), out.outputTensor(), claim.outputTensor(), params, n_idx, n_claim, fn_name });
}

fn runPutOrScatterAlongAxis(res: *mlx_array, a: mlx_array, indices: mlx_array, values: mlx_array, axis: c_int, is_add: bool) c_int {
    const src_raw = deviceBoxFromArr("runPutOrScatterAlongAxis", a) orelse return -1;
    const idx_raw = deviceBoxFromArr("runPutOrScatterAlongAxis", indices) orelse return -1;
    const val_raw = deviceBoxFromArr("runPutOrScatterAlongAxis", values) orelse return -1;
    if (src_raw.storage == .empty or idx_raw.storage == .empty or val_raw.storage == .empty) return -1;
    const nd: usize = src_raw.meta().ndim;
    const ax = normAxis(axis, nd) orelse return -1;

    const out = copyBoxContiguous(src_raw) catch return -1;
    defer out.release();

    const idx_dt: ext.DType = if (idx_raw.meta().dtype == .uint32) .uint32 else .int32;
    const idx_cast = castBox(idx_raw, idx_dt) catch {
        return -1;
    };
    defer idx_cast.release();

    var idx_target_shape: [ext.types.MAX_DIMS]c_int = @splat(0);
    for (0..nd) |d| {
        const sd = out.meta().shape[d];
        const id = if (d + idx_cast.meta().ndim >= nd) idx_cast.meta().shape[d + idx_cast.meta().ndim - nd] else 1;
        idx_target_shape[d] = if (d == ax) @intCast(id) else @intCast(sd);
    }
    var idx_bcast = mlx_array_new();
    defer _ = mlx_array_free(idx_bcast);
    if (mlx_broadcast_to(&idx_bcast, arrFromBox(idx_cast), &idx_target_shape, nd, mlx_default_gpu_stream_new()) != 0) {
        return -1;
    }
    const idx_c = ensureContiguousBox(deviceBoxFromArr("runPutOrScatterAlongAxis", idx_bcast).?) catch {
        return -1;
    };
    defer idx_c.release();

    const val_cast = castBox(val_raw, out.meta().dtype) catch {
        return -1;
    };
    defer val_cast.release();
    const val_is_scalar = (val_cast.meta().elemCount() == 1);
    var val_box: *ArrayBox = undefined;
    if (val_is_scalar) {
        val_box = ensureContiguousBox(val_cast) catch {
            return -1;
        };
    } else {
        var vb_arr = mlx_array_new();
        defer _ = mlx_array_free(vb_arr);
        if (mlx_broadcast_to(&vb_arr, arrFromBox(val_cast), &idx_target_shape, nd, mlx_default_gpu_stream_new()) != 0) {
            return -1;
        }
        val_box = ensureContiguousBox(deviceBoxFromArr("runPutOrScatterAlongAxis", vb_arr).?) catch {
            return -1;
        };
    }
    defer val_box.release();

    const oai = computeOuterAxisInner(out.meta().shapeSlice(), ax);
    const lanes = oai.outer * oai.inner;
    const idx_axis: u32 = @intCast(idx_c.meta().shape[ax]);
    if (lanes == 0 or idx_axis == 0) {
        assignRetained(res, out);
        return 0;
    }

    const params: QsAlongAxisParams = .{
        .outer = oai.outer,
        .src_axis = oai.axis_len,
        .idx_axis = idx_axis,
        .inner = oai.inner,
        .idx_is_u32 = if (idx_dt == .uint32) 1 else 0,
        .val_is_scalar = if (val_is_scalar) 1 else 0,
    };
    const fn_name: [:0]const u8 = if (is_add) switch (out.meta().dtype) {
        .float32 => "qs_scatter_add_f32",
        .bfloat16 => "qs_scatter_add_bf16",
        .int32 => "qs_scatter_add_i32",
        else => {
            return -1;
        },
    } else switch (out.meta().dtype.byteSize()) {
        1 => "qs_put_along_u8",
        2 => "qs_put_along_u16",
        4 => "qs_put_along_u32",
        else => {
            return -1;
        },
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, it: ext.Tensor, vt: ext.Tensor, ot: ext.Tensor, p: QsAlongAxisParams, lns: u32, nm: [:0]const u8) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(it, 0);
            try enc.setTensorReadOnly(vt, 1);
            try enc.setTensor(ot, 2);
            try enc.setValue(QsAlongAxisParams, &p, 3);
            try enc.dispatchThreads(.{ lns, 1, 1 }, .{ @min(lns, 256), 1, 1 });
        }
    };
    if (!is_add) {
        encodePutAlongAxis(idx_c, val_box, out, params, fn_name) catch return -1;
        assignRetained(res, out);
        return 0;
    }
    encodeOp(&.{ idx_c, val_box }, &.{out}, Runner.run, .{ (idx_c.gpuTensor() catch return -1), (val_box.gpuTensor() catch return -1), out.outputTensor(), params, lanes, fn_name }) catch {
        return -1;
    };
    assignRetained(res, out);
    return 0;
}

pub fn mlx_put_along_axis(res: *mlx_array, a: mlx_array, indices: mlx_array, values: mlx_array, axis: c_int, _: mlx_stream) callconv(.c) c_int {
    return runPutOrScatterAlongAxis(res, a, indices, values, axis, false);
}

pub fn mlx_scatter_add_axis(res: *mlx_array, a: mlx_array, indices: mlx_array, values: mlx_array, axis: c_int, _: mlx_stream) callconv(.c) c_int {
    return runPutOrScatterAlongAxis(res, a, indices, values, axis, true);
}

// ── Deterministic Sort, ArgSort, ArgPartition & TopK ─────────────────────────

fn nextPow2(n: u32) u32 {
    if (n <= 1) return 1;
    var p: u32 = 1;
    while (p < n) p <<= 1;
    return p;
}

/// Single-owner CPU twin for `qs_f32_sort_key_mlx` (#922 K01-K03, #1190):
/// - Any NaN maps to `0xFFFF_FFFF` (sorts last, stably by index).
/// - `-0.0`, `+0.0`, and all f32 subnormals map to `0x8000_0000` via
///   `root.llm_ref.f32BitsToOrderKeyMlx` (stable by index, independent of host/GPU DAZ).
/// - All other values preserve IEEE-754 ascending order.
pub fn floatToSortKey(v: f32) u32 {
    const u: u32 = @bitCast(v);
    if ((u & 0x7FFF_FFFF) > 0x7F80_0000) return 0xFFFF_FFFF;
    return root.llm_ref.f32BitsToOrderKeyMlx(u);
}

/// Stock MLX v0.33.0 `gpu_merge_sort` (`mlx/backend/metal/sort.cpp:290-335`) backing
/// `mlx_sort_axis`, `mlx_argsort_axis`, and `mlx_argpartition_axis`.
fn runStockSortAxis(res: *mlx_array, a: mlx_array, axis: c_int, kth_opt: ?c_int, argsort: bool, s: mlx_stream) c_int {
    const src_raw = deviceBoxFromArr("runStockSortAxis", a) orelse return -1;
    if (src_raw.storage == .empty) return -1;
    const nd: usize = src_raw.meta().ndim;
    if (nd == 0) return -1;
    const ax = normAxis(axis, nd) orelse return -1;
    const axis_len: c_int = @intCast(src_raw.meta().shape[ax]);
    if (kth_opt) |kv| {
        const nk = if (kv < 0) kv + axis_len else kv;
        if (nk < 0 or nk >= axis_len) return -1;
    }

    const out_dt: ext.DType = if (argsort) .uint32 else src_raw.meta().dtype;
    if (src_raw.meta().elemCount() == 0) {
        const out = allocOutputBox(src_raw.meta().shapeSlice(), out_dt) catch return -1;
        assignResult(res, out);
        return 0;
    }

    // Stock `sort.cpp:39,138` passes `int` stride along `axis`; materialize contiguous if stride overflows i32.
    const need_contig_stride = std.math.cast(i32, src_raw.meta().strides[ax]) == null;
    const src = if (need_contig_stride) (ensureContiguousBox(src_raw) catch return -1) else blk: {
        src_raw.retain();
        break :blk src_raw;
    };
    defer src.release();

    const out_meta_tmp = ext.Tensor.initContiguous(null, 0, null, src.meta().shapeSlice(), out_dt) catch return -1;
    const plan = stock_sort.planSort(
        src.meta().dtype,
        src.meta().shapeSlice(),
        src.meta().strides[0..nd],
        out_meta_tmp.strides[0..nd],
        src.layout_flags.contiguous,
        ax,
        argsort,
    ) catch return -1;

    if (!plan.multi_block) {
        const RunnerSingle = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, st: ext.Tensor, pl: stock_sort.SortPlan) ext.Error!void {
                return stock_sort.encodeSingleBlockSort(ctx, enc, st, outs[0].outputTensor(), &pl);
            }
        };
        const out = encodeOpAlloc1(
            &.{src},
            .{ .dims = src.meta().shapeSlice(), .dt = out_dt },
            RunnerSingle.run,
            .{ (src.gpuTensor() catch return -1), plan },
        ) catch return -1;
        assignResult(res, out);
        return 0;
    }

    // Multi-block GPU merge sort (`sort.cpp:111-289`): 5 scratch/output buffers in 1 op.
    const mb_dims = [_]i32{ @intCast(plan.n_rows), plan.size_sorted_axis };
    const part_dims = [_]i32{ @intCast(plan.n_rows), @intCast(plan.n_blocks + 1) };
    const win_idx: usize = if (argsort)
        (if (plan.finalMultiBlockIsBuf1()) 3 else 2)
    else
        (if (plan.finalMultiBlockIsBuf1()) 1 else 0);
    const in_dt = src.meta().dtype;
    var specs = [5]OutputSpec{
        .{ .dims = &mb_dims, .dt = in_dt },
        .{ .dims = &mb_dims, .dt = in_dt },
        .{ .dims = &mb_dims, .dt = .uint32 },
        .{ .dims = &mb_dims, .dt = .uint32 },
        .{ .dims = &part_dims, .dt = .uint32 },
    };
    if (ax == nd - 1) {
        specs[win_idx].dims = src.meta().shapeSlice();
    }

    const RunnerMulti = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, st: ext.Tensor, pl: stock_sort.SortPlan) ext.Error!void {
            return stock_sort.encodeMultiBlockSort(
                ctx,
                enc,
                st,
                outs[0].outputTensor(),
                outs[1].outputTensor(),
                outs[2].outputTensor(),
                outs[3].outputTensor(),
                outs[4].outputTensor(),
                &pl,
            );
        }
    };
    const outs = encodeOpAllocN(
        5,
        &.{src},
        specs,
        RunnerMulti.run,
        .{ (src.gpuTensor() catch return -1), plan },
    ) catch return -1;

    const winner = outs[win_idx];
    for (0..5) |i| {
        if (i != win_idx) outs[i].release();
    }

    if (ax == nd - 1) {
        assignResult(res, winner);
        return 0;
    }

    // Non-last axis (`sort.cpp:271-286`): `winner` has contiguous shape [nc_dims..., size_sorted_axis].
    // Reshape to [nc_dims..., size_sorted_axis], permute axis (nd-1) -> ax, and materialize contiguous.
    defer winner.release();
    var rshape: [ext.types.MAX_DIMS]c_int = @splat(0);
    var ri: usize = 0;
    for (0..nd) |d| {
        if (d == ax) continue;
        rshape[ri] = @intCast(src.meta().shape[d]);
        ri += 1;
    }
    rshape[nd - 1] = @intCast(plan.size_sorted_axis);

    var reshaped = mlx_array_new();
    defer _ = mlx_array_free(reshaped);
    if (mlx_reshape(&reshaped, arrFromBox(winner), &rshape, nd, s) != 0) return -1;

    var perm: [ext.types.MAX_DIMS]c_int = @splat(0);
    var src_nc: usize = 0;
    for (0..nd) |d| {
        if (d == ax) {
            perm[d] = @intCast(nd - 1);
        } else {
            perm[d] = @intCast(src_nc);
            src_nc += 1;
        }
    }
    var transposed = mlx_array_new();
    defer _ = mlx_array_free(transposed);
    if (mlx_transpose_axes(&transposed, reshaped, &perm, nd, s) != 0) return -1;
    return mlx_contiguous(res, transposed, false, s);
}

pub fn mlx_argsort_axis(res: *mlx_array, a: mlx_array, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    return runStockSortAxis(res, a, axis, null, true, s);
}

pub fn mlx_argpartition_axis(res: *mlx_array, a: mlx_array, kth: c_int, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    return runStockSortAxis(res, a, axis, kth, true, s);
}

pub fn mlx_sort_axis(res: *mlx_array, a: mlx_array, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    return runStockSortAxis(res, a, axis, null, false, s);
}

pub fn mlx_topk_axis(res: *mlx_array, a: mlx_array, k: c_int, axis: c_int, s: mlx_stream) callconv(.c) c_int {
    const src = deviceBoxFromArr("topk_axis", a) orelse return -1;
    if (src.storage == .empty or k < 0) return -1;
    const nd: usize = src.meta().ndim;
    const ax = normAxis(axis, nd) orelse return -1;
    const dim: c_int = @intCast(src.meta().shape[ax]);
    if (k > dim) return -1;
    // Stock MLX `ops.cpp:3052`: return input early (unsorted) when k == dim.
    if (k == dim) {
        assignRetained(res, src);
        return 0;
    }
    var sorted = mlx_array_new();
    defer _ = mlx_array_free(sorted);
    if (mlx_sort_axis(&sorted, a, axis, s) != 0) return -1;
    var starts: [ext.types.MAX_DIMS]c_int = @splat(0);
    var stops: [ext.types.MAX_DIMS]c_int = @splat(0);
    var steps: [ext.types.MAX_DIMS]c_int = @splat(1);
    for (0..nd) |d| stops[d] = @intCast(src.meta().shape[d]);
    starts[ax] = dim - k;
    return mlx_slice(res, sorted, &starts, nd, &stops, nd, &steps, nd, s);
}

pub fn mlx_topk(res: *mlx_array, a: mlx_array, k: c_int, s: mlx_stream) callconv(.c) c_int {
    var flat: mlx_array = .{};
    defer _ = mlx_array_free(flat);
    if (mlx_reshape(&flat, a, &.{-1}, 1, s) != 0) return -1;
    return mlx_topk_axis(res, flat, k, 0, s);
}

// ── Quantize, Dequantize, Matmul, AddMM, QMM, GatherMM, GatherQMM, Conv1D ────

const QuantOp = enum { quantize, dequantize, quantized_matmul, gather_qmm };

/// One quantized call's arguments, as the C ABI passes them to quantAdmit.
const QuantArgs = struct {
    op: QuantOp,
    w: mlx_array,
    scales: mlx_array = .{ .ctx = null },
    biases: mlx_array = .{ .ctx = null },
    x: mlx_array = .{ .ctx = null },
    group_size: mlx_optional_int,
    bits: mlx_optional_int,
    mode: ?[*:0]const u8,
    transpose: bool = true,
    dtype: mlx_optional_dtype = mlx_optional_dtype.none(),
    has_indices: bool = false,
};

/// An admitted quantized call. Every kernel param and output dim of the call comes from here;
/// gather M comes from gatherBroadcastIndices. quantAdmit admits a call only when every dim fits
/// i32, and stores each in the type its consumers use: `*_len` and `*_rows` as u32 kernel params,
/// `*_dim` as i32 shape entries. Nothing outside quantAdmit casts or derives them (zigcheck QA-2).
const QuantDims = struct {
    bits: u32,
    group_size: u32,
    /// Unpacked length of the group axis: w.shape[-1] for quantize, w.shape[-1] * 32 / bits otherwise.
    k_len: u32,
    k_dim: i32,
    /// quantize's packed w.shape[-1]: K * bits / 32.
    packed_dim: i32,
    /// scales.shape[-1]: K / group_size.
    groups_dim: i32,
    /// Product of w.shape[:-1].
    w_rows: u32,
    /// w.shape[-2] for quantized_matmul and gather_qmm, `w_rows` otherwise.
    n_len: u32,
    n_dim: i32,
    /// w.shape[0] for gather_qmm, 1 otherwise.
    e_len: u32,
    e_dim: i32,
    /// Product of x.shape[:-1] for quantized_matmul and gather_qmm, 0 otherwise.
    x_rows: u32,
    x_rows_dim: i32,
    /// The dtype the call computes in, by stock's rule for the op: f32 for quantize, the scales
    /// dtype for dequantize. quantized_matmul and gather_qmm dequantize w in f32 and round it
    /// once to the result dtype, as stock's qmm loaders do (bf16 keeps the bf16 kernel), until the
    /// stock kernel port (gather-materialize G6) owns their rounding. Each compute dtype runs its
    /// own kernel.
    compute_dtype: ext.DType,
    /// The result dtype. A route computes in compute_dtype and casts only its result to this.
    out_dtype: ext.DType,

    /// The dims of `experts` gather_qmm experts taken out of w: experts * N rows to dequantize.
    /// experts < E, so the product stays within w_rows.
    fn expertRows(qd: QuantDims, experts: u32) QuantDims {
        var d = qd;
        d.e_len = experts;
        d.e_dim = @intCast(experts);
        d.w_rows = experts * qd.n_len;
        return d;
    }
};

/// A derived quantized dim, admitted only when it fits the i32 that shapes and kernel offsets use.
fn quantDim(v: u64) ?i32 {
    return std.math.cast(i32, v);
}

/// Rows QuantKernel.dequantize has dequantized in this process. Tests read it to see how many
/// experts gather_qmm's non-bf16 path dequantized.
pub var quant_dequantized_rows: std.atomic.Value(u64) = .init(0);

fn quantRefuse(op: QuantOp, msg: []const u8) ?QuantDims {
    var buf: [256]u8 = undefined;
    recordError(std.fmt.bufPrint(&buf, "mlx_{t}: {s}", .{ op, msg }) catch msg);
    return null;
}

/// The one admission rule for affine quantized calls (quantize, dequantize, quantized_matmul,
/// gather_qmm). It checks every argument before any cast or dispatch. Stricter than stock in
/// three places: scales and biases must have the exact shape w.shape[:-1] + [K / group_size],
/// the group axis must be nonzero, and 1-bit affine is refused.
fn quantAdmit(a: QuantArgs) ?QuantDims {
    if (a.mode) |m| {
        if (!std.mem.eql(u8, std.mem.span(m), "affine")) return quantRefuse(a.op, "only mode \"affine\" is supported");
    }
    const gs_c: c_int = if (a.group_size.has_value) a.group_size.value else 64;
    const bits_c: c_int = if (a.bits.has_value) a.bits.value else 4;
    if (gs_c != 32 and gs_c != 64 and gs_c != 128) return quantRefuse(a.op, "group_size must be 32, 64 or 128");
    switch (bits_c) {
        2, 3, 4, 5, 6, 8 => {},
        else => return quantRefuse(a.op, "bits must be 2, 3, 4, 5, 6 or 8"),
    }
    const gs: u32 = @intCast(gs_c);
    const bits: u32 = @intCast(bits_c);

    const wb = (optionalDeviceBox("quant", a.w) catch return quantRefuse(a.op, "unsupported dtype")) orelse return quantRefuse(a.op, "w is missing");
    const wt = wb.meta();
    switch (a.op) {
        .quantize, .dequantize => if (wt.ndim < 2) return quantRefuse(a.op, "w must have at least 2 dims"),
        .quantized_matmul => if (wt.ndim != 2) return quantRefuse(a.op, "w must be 2-D"),
        .gather_qmm => if (wt.ndim != 3) return quantRefuse(a.op, "w must be 3-D"),
    }
    const w_last: u64 = std.math.cast(u64, wt.shape[wt.ndim - 1]) orelse 0;
    if (w_last == 0) return quantRefuse(a.op, "w.shape[-1] must be positive");
    const rows = quantDim(@as(u64, wt.elemCount()) / w_last) orelse return quantRefuse(a.op, "w.size / w.shape[-1] must fit i32");

    // The unpacked group axis, in u64 so no product below can overflow before its range check.
    const K: u64 = if (a.op == .quantize) w_last else w_last * 32 / bits;
    if (a.op == .quantize) {
        if (!isFloatDType(wt.dtype)) return quantRefuse(a.op, "w must be floating");
        if (K % gs != 0) return quantRefuse(a.op, "w.shape[-1] must be a multiple of group_size");
    } else {
        if (wt.dtype != .uint32) return quantRefuse(a.op, "w must be uint32");
        if (w_last * 32 % (bits * gs) != 0) return quantRefuse(a.op, "w.shape[-1] * 32 / bits must be a multiple of group_size");
    }
    // One bound covers every i32 shape slot and every u32 product in the kernels (k * bits). It is
    // stricter than stock, whose int arithmetic overflows from w.shape[-1] = 2^26 on.
    if (quantDim(K * bits) == null) return quantRefuse(a.op, "K * bits must fit i32");
    const k_dim = quantDim(K) orelse return quantRefuse(a.op, "the group axis (w.shape[-1] * 32 / bits) must fit i32");
    var qd: QuantDims = .{
        .bits = bits,
        .group_size = gs,
        .k_len = @intCast(k_dim),
        .k_dim = k_dim,
        .packed_dim = quantDim(K * bits / 32) orelse return quantRefuse(a.op, "the packed width (w.shape[-1] * bits / 32) must fit i32"),
        .groups_dim = quantDim(K / gs) orelse return quantRefuse(a.op, "K / group_size must fit i32"),
        .w_rows = @intCast(rows),
        .n_len = @intCast(rows),
        .n_dim = rows,
        .e_len = 1,
        .e_dim = 1,
        .x_rows = 0,
        .x_rows_dim = 0,
        .compute_dtype = .float32,
        .out_dtype = .float32,
    };

    if (a.op == .quantize) {
        // Stock reads w directly in its dtype, computes in f32, and stores scales/biases in w.dtype (#1313).
        qd.compute_dtype = wt.dtype;
        qd.out_dtype = wt.dtype;
        return qd;
    }

    const sb = (optionalDeviceBox("quant", a.scales) catch return quantRefuse(a.op, "unsupported dtype")) orelse return quantRefuse(a.op, "scales are missing");
    const bb = (optionalDeviceBox("quant", a.biases) catch return quantRefuse(a.op, "unsupported dtype")) orelse return quantRefuse(a.op, "biases are missing");
    if (!isFloatDType(sb.meta().dtype) or !isFloatDType(bb.meta().dtype)) return quantRefuse(a.op, "scales and biases must be floating");
    var want_sb = wt.shape;
    want_sb[wt.ndim - 1] = qd.groups_dim;
    if (!std.mem.eql(i32, sb.meta().shape[0..sb.meta().ndim], want_sb[0..wt.ndim])) return quantRefuse(a.op, "scales must have shape w.shape[:-1] + [w.shape[-1] * 32 / bits / group_size]");
    if (!std.mem.eql(i32, bb.meta().shape[0..bb.meta().ndim], want_sb[0..wt.ndim])) return quantRefuse(a.op, "biases must have the shape of scales");

    if (a.op == .dequantize) {
        // Stock binds the biases buffer as scales.dtype without a cast, so mixed dtypes read garbage.
        if (bb.meta().dtype != sb.meta().dtype) return quantRefuse(a.op, "biases must have the dtype of scales");
        qd.compute_dtype = sb.meta().dtype;
        qd.out_dtype = if (a.dtype.has_value) (toQsDType(a.dtype.value) catch return quantRefuse(a.op, "unknown dtype")) else qd.compute_dtype;
        if (!isFloatDType(qd.out_dtype)) return quantRefuse(a.op, "the output dtype must be floating");
        return qd;
    }

    qd.n_dim = wt.shape[wt.ndim - 2];
    qd.n_len = @intCast(qd.n_dim);
    if (a.op == .gather_qmm) {
        if (wt.shape[0] == 0) return quantRefuse(a.op, "w.shape[0] must be positive");
        qd.e_dim = wt.shape[0];
        qd.e_len = @intCast(wt.shape[0]);
    }
    const xb = (optionalDeviceBox("quant", a.x) catch return quantRefuse(a.op, "unsupported dtype")) orelse return quantRefuse(a.op, "x is missing");
    const xt = xb.meta();
    if (xt.ndim < 2) return quantRefuse(a.op, "x must have at least 2 dims");
    if (a.transpose) {
        if (xt.shape[xt.ndim - 1] != qd.k_dim) return quantRefuse(a.op, "x.shape[-1] must equal w.shape[-1] * 32 / bits");
    } else {
        if (a.op == .gather_qmm) return quantRefuse(a.op, "transpose=false is unsupported");
        if (xt.shape[xt.ndim - 1] != qd.n_dim) return quantRefuse(a.op, "x.shape[-1] must equal w.shape[-2]");
    }
    if (a.op == .gather_qmm and xt.shape[xt.ndim - 2] != 1) {
        return quantRefuse(a.op, if (a.has_indices) "indexed gather_qmm requires x.shape[-2] == 1" else "gather_qmm without indices requires x.shape[-2] == 1 (batched w is unsupported)");
    }
    var x_rows: u64 = 1;
    for (xt.shape[0 .. xt.ndim - 1]) |d| {
        x_rows = std.math.mul(u64, x_rows, @intCast(d)) catch return quantRefuse(a.op, "x.size / x.shape[-1] must fit i32");
    }
    qd.x_rows_dim = quantDim(x_rows) orelse return quantRefuse(a.op, "x.size / x.shape[-1] must fit i32");
    qd.x_rows = @intCast(qd.x_rows_dim);
    qd.out_dtype = affineQmmDType(xt.dtype, sb.meta().dtype, bb.meta().dtype);
    qd.compute_dtype = if (qd.out_dtype == .bfloat16) .bfloat16 else .float32;
    return qd;
}

/// The one builder of quantized kernel params (zigcheck QA-1): every param comes from a QuantDims,
/// and for gather from the index owner.
const QuantKernel = struct {
    const QsGatherMmParams = ext.llm.QsGatherMmParams;

    fn gatherParams(qd: QuantDims, M: u32, gi: ?GatherIndices) QsGatherMmParams {
        return .{
            .M = M,
            .N = qd.n_len,
            .K = qd.k_len,
            .E = qd.e_len,
            .lhs_rows = qd.x_rows,
            .has_lhs_idx = @intFromBool(gi != null),
            .has_rhs_idx = @intFromBool(gi != null),
            .transpose_w = 1,
            .group_size = qd.group_size,
            .bits = qd.bits,
            .lhs_is_u32 = if (gi) |g| @intFromBool(g.lhs.meta().dtype == .uint32) else 0,
            .rhs_is_u32 = if (gi) |g| @intFromBool(g.rhs.meta().dtype == .uint32) else 0,
        };
    }

    fn stockAffineQuantName(dt: ext.DType, gs: u32, bits: u32, buf: *[64]u8) ext.Error![:0]const u8 {
        const t_str: []const u8 = switch (dt) {
            .float32 => "float",
            .float16 => "half",
            .bfloat16 => "bfloat16_t",
            else => return ext.Error.InvalidDType,
        };
        const printed = std.fmt.bufPrint(buf[0 .. buf.len - 1], "affine_quantize_{s}_gs_{d}_b_{d}_hgs_0", .{ t_str, gs, bits }) catch return ext.Error.InvalidShape;
        buf[printed.len] = 0;
        return buf[0..printed.len :0];
    }

    /// Returns w_q, scales and biases, allocated as `specs` gives them.
    /// Verbatim Stock MLX 0.33.0 `affine_quantize` (`quantized.cpp:203-305`):
    /// `per_thread = max(group_size / 32, 1)`, `nthreads = (rows * K) / per_thread`.
    fn quantize(qd: QuantDims, wb: *ArrayBox, specs: [3]OutputSpec) ext.Error![3]*ArrayBox {
        if (qd.w_rows == 0) {
            const wq = try allocOutputBox(specs[0].dims, specs[0].dt);
            errdefer wq.release();
            const sc = try allocOutputBox(specs[1].dims, specs[1].dt);
            errdefer sc.release();
            return .{ wq, sc, try allocOutputBox(specs[2].dims, specs[2].dt) };
        }
        var name_buf: [64]u8 = undefined;
        const fn_name = try stockAffineQuantName(wb.meta().dtype, qd.group_size, qd.bits, &name_buf);
        const dims = root.mlx_mxfp.stockQuantizeDims(qd.w_rows, qd.k_len, qd.group_size);
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, os: []const *ArrayBox, wt: ext.Tensor, rows: u32, nt_total: u64, gx_2d: u32, nm: [:0]const u8) ext.Error!void {
                const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                    .fn_name_z = nm,
                    .msl_source = root.metal_units.get(.kg_ops_quantize_mlx).source,
                    .math_mode = .mlx_stock,
                });
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(wt, 0);
                try enc.setTensor(os[0].outputTensor(), 1);
                try enc.setTensor(os[1].outputTensor(), 2);
                try enc.setTensor(os[2].outputTensor(), 3);
                if (nt_total <= std.math.maxInt(u32)) {
                    const nt: u32 = @intCast(nt_total);
                    const tg_x: u32 = @min(pso.maxTotalThreadsPerThreadgroup(), nt);
                    try enc.dispatchThreads(.{ nt, 1, 1 }, .{ tg_x, 1, 1 });
                } else {
                    const tg_x: u32 = @min(pso.maxTotalThreadsPerThreadgroup(), gx_2d);
                    try enc.dispatchThreads(.{ gx_2d, rows, 1 }, .{ tg_x, 1, 1 });
                }
            }
        };
        return encodeOpAllocN(3, &.{wb}, specs, Runner.run, .{ try wb.gpuTensor(), qd.w_rows, dims.nthreads, dims.gx_2d, fn_name });
    }

    fn stockAffineDequantName(dt: ext.DType, gs: u32, bits: u32, buf: *[64]u8) ext.Error![:0]const u8 {
        const t_str: []const u8 = switch (dt) {
            .float32 => "float",
            .float16 => "half",
            .bfloat16 => "bfloat16_t",
            else => return ext.Error.InvalidDType,
        };
        const printed = std.fmt.bufPrint(buf[0 .. buf.len - 1], "affine_dequantize_{s}_gs_{d}_b_{d}_hgs_0", .{ t_str, gs, bits }) catch return ext.Error.InvalidShape;
        buf[printed.len] = 0;
        return buf[0..printed.len :0];
    }

    fn dequantize(qd: QuantDims, wb: *ArrayBox, sb: *ArrayBox, bb: *ArrayBox, spec: OutputSpec) ext.Error!*ArrayBox {
        if (qd.w_rows == 0) return allocOutputBox(spec.dims, spec.dt);
        _ = quant_dequantized_rows.fetchAdd(qd.w_rows, .monotonic);
        var name_buf: [64]u8 = undefined;
        const fn_name = try stockAffineDequantName(spec.dt, qd.group_size, qd.bits, &name_buf);
        const dims = root.mlx_mxfp.stockDequantizeDims(qd.w_rows, qd.k_len, qd.bits);
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, qt: ext.Tensor, st: ext.Tensor, bt: ext.Tensor, rows: u32, nt_total: u64, gx_2d: u32, nm: [:0]const u8) ext.Error!void {
                const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
                    .fn_name_z = nm,
                    .msl_source = root.metal_units.get(.kg_ops_dequantize_mlx).source,
                    .math_mode = .mlx_stock,
                });
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(qt, 0);
                try enc.setTensorReadOnly(st, 1);
                try enc.setTensorReadOnly(bt, 2);
                try enc.setTensor(outs[0].outputTensor(), 3);
                if (nt_total <= std.math.maxInt(u32)) {
                    const nt: u32 = @intCast(nt_total);
                    const tg_x: u32 = @min(pso.maxTotalThreadsPerThreadgroup(), nt);
                    try enc.dispatchThreads(.{ nt, 1, 1 }, .{ tg_x, 1, 1 });
                } else {
                    const tg_x: u32 = @min(pso.maxTotalThreadsPerThreadgroup(), gx_2d);
                    try enc.dispatchThreads(.{ gx_2d, rows, 1 }, .{ tg_x, 1, 1 });
                }
            }
        };
        return encodeOpAlloc1(&.{ wb, sb, bb }, spec, Runner.run, .{ try wb.gpuTensor(), try sb.gpuTensor(), try bb.gpuTensor(), qd.w_rows, dims.nthreads, dims.gx_2d, fn_name });
    }

    /// bf16 gather_qmm: row m of out is x[gi.lhs[m]] times w[gi.rhs[m]]^T.
    fn gatherQmm(qd: QuantDims, gi: GatherIndices, xb: *ArrayBox, wb: *ArrayBox, sb: *ArrayBox, bb: *ArrayBox, spec: OutputSpec) ext.Error!*ArrayBox {
        if (gi.count == 0 or qd.n_len == 0) return allocOutputBox(spec.dims, spec.dt);
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, xt: ext.Tensor, wt: ext.Tensor, st: ext.Tensor, bt: ext.Tensor, l_t: ext.Tensor, r_t: ext.Tensor, p: QsGatherMmParams) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_gather_qmm_affine_bf16");
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(xt, 0);
                try enc.setTensorReadOnly(wt, 1);
                try enc.setTensorReadOnly(st, 2);
                try enc.setTensorReadOnly(bt, 3);
                try enc.setTensorReadOnly(l_t, 4);
                try enc.setTensorReadOnly(r_t, 5);
                try enc.setTensor(outs[0].outputTensor(), 6);
                try enc.setValue(QsGatherMmParams, &p, 7);
                try enc.dispatchThreadgroups(.{ p.M, ceilDiv(p.N, 8), 1 }, .{ 64, 1, 1 });
            }
        };
        return encodeOpAlloc1(&.{ xb, wb, sb, bb, gi.lhs, gi.rhs }, spec, Runner.run, .{ try xb.gpuTensor(), try wb.gpuTensor(), try sb.gpuTensor(), try bb.gpuTensor(), try gi.lhs.gpuTensor(), try gi.rhs.gpuTensor(), gatherParams(qd, gi.count, gi) });
    }
};

/// Dequantizes an admitted w with qd.compute_dtype's own kernel, then casts the result to
/// qd.out_dtype. Scales and biases are only ever widened to the compute dtype.
fn dequantizeAdmitted(qd: QuantDims, w: mlx_array, scales: mlx_array, biases: mlx_array) ext.Error!*ArrayBox {
    const work_dt = qd.compute_dtype;
    const wb = try ensureContiguousBox(deviceBoxFromArr("dequantizeAdmitted", w).?);
    defer wb.release();
    const sb_c = try ensureContiguousBox(deviceBoxFromArr("dequantizeAdmitted", scales).?);
    defer sb_c.release();
    const sb = try castBox(sb_c, work_dt);
    defer sb.release();
    const bb_c = try ensureContiguousBox(deviceBoxFromArr("dequantizeAdmitted", biases).?);
    defer bb_c.release();
    const bb = try castBox(bb_c, work_dt);
    defer bb.release();

    var out_dims = wb.meta().shape;
    out_dims[wb.meta().ndim - 1] = qd.k_dim;
    const out = try QuantKernel.dequantize(qd, wb, sb, bb, .{ .dims = out_dims[0..wb.meta().ndim], .dt = work_dt });
    defer out.release();
    return castBox(out, qd.out_dtype);
}

/// The experts gather_qmm's non-bf16 path dequantizes: the selected ones when fewer than E are
/// selected (decode), every expert once otherwise (prefill), so the peak is min(count, E) * N * K.
/// `b_sel` gets the selected experts' weights, gi.shape + [K, N], in qd.out_dtype.
fn gatherDequantizeSelected(qd: QuantDims, gi: GatherIndices, w: mlx_array, scales: mlx_array, biases: mlx_array, b_sel: *mlx_array, s: mlx_stream) c_int {
    const rhs = arrFromBox(gi.rhs);
    var wd_t = mlx_array_new();
    defer _ = mlx_array_free(wd_t);
    if (gi.count < qd.e_len) {
        var parts = [3]mlx_array{ mlx_array_new(), mlx_array_new(), mlx_array_new() };
        defer for (parts) |p| {
            _ = mlx_array_free(p);
        };
        for ([3]mlx_array{ w, scales, biases }, &parts) |src, *dst| {
            if (mlx_take_axis(dst, src, rhs, 0, s) != 0) return -1;
        }
        const wd = dequantizeAdmitted(qd.expertRows(gi.count), parts[0], parts[1], parts[2]) catch return -1;
        defer wd.release();
        return mlx_swapaxes(b_sel, arrFromBox(wd), -1, -2, s);
    }
    const wd = dequantizeAdmitted(qd, w, scales, biases) catch return -1;
    defer wd.release();
    if (mlx_swapaxes(&wd_t, arrFromBox(wd), -1, -2, s) != 0) return -1;
    return mlx_take_axis(b_sel, wd_t, rhs, 0, s);
}

fn materializeAffineQuantGroup(wb_raw: *ArrayBox, qd: QuantDims) ext.Error![3]*ArrayBox {
    const wb_c = try ensureContiguousBox(wb_raw);
    defer wb_c.release();

    const nd = wb_c.meta().ndim;
    var q_dims = wb_c.meta().shape;
    q_dims[nd - 1] = qd.packed_dim;
    var sb_dims = wb_c.meta().shape;
    sb_dims[nd - 1] = qd.groups_dim;

    return QuantKernel.quantize(qd, wb_c, .{
        .{ .dims = q_dims[0..nd], .dt = .uint32 },
        .{ .dims = sb_dims[0..nd], .dt = qd.out_dtype },
        .{ .dims = sb_dims[0..nd], .dt = qd.out_dtype },
    });
}

pub fn mlx_quantize(
    res: *mlx_vector_array,
    w: mlx_array,
    group_size: mlx_optional_int,
    bits: mlx_optional_int,
    mode: ?[*:0]const u8,
    global_scale: mlx_array,
    _: mlx_stream,
) callconv(.c) c_int {
    if (mode) |m_ptr| {
        if (root.mlx_mxfp.Mode.parse(std.mem.span(m_ptr))) |fp_mode| {
            return mxfpQuantize(res, w, group_size, bits, fp_mode, global_scale);
        }
    }
    if (deviceBoxFromArr("quantize", global_scale)) |gs_box| {
        if (gs_box.storage != .empty) return failErr("mlx_quantize: global_scale is unsupported");
    }
    const qd = quantAdmit(.{ .op = .quantize, .w = w, .group_size = group_size, .bits = bits, .mode = mode }) orelse return -1;

    const wb_raw = deviceBoxFromArr("quantize", w).?;
    if (tls_session == null and wb_raw.isLazy()) {
        const nd = wb_raw.meta().ndim;
        var q_dims = wb_raw.meta().shape;
        q_dims[nd - 1] = qd.packed_dim;
        var sb_dims = wb_raw.meta().shape;
        sb_dims[nd - 1] = qd.groups_dim;

        const group = std.heap.c_allocator.create(LazyQuantGroup) catch return -1;
        wb_raw.retain();
        group.* = .{
            .refs = .init(3),
            .input = wb_raw,
            .kind = .{ .affine = qd },
            .n_outs = 3,
        };
        const out_specs = [_]OutputSpec{
            .{ .dims = q_dims[0..nd], .dt = .uint32 },
            .{ .dims = sb_dims[0..nd], .dt = qd.out_dtype },
            .{ .dims = sb_dims[0..nd], .dt = qd.out_dtype },
        };
        var lazy_boxes: [3]?*ArrayBox = @splat(null);
        var built: usize = 0;
        errdefer {
            for (lazy_boxes[0..built]) |b_opt| {
                if (b_opt) |b| b.release();
            }
            for (built..3) |_| group.release();
        }
        for (0..3) |slot| {
            const spec = std.heap.c_allocator.create(LazyInitSpec) catch {
                for (lazy_boxes[0..built]) |b_opt| {
                    if (b_opt) |b| b.release();
                }
                for (built..3) |_| group.release();
                return -1;
            };
            spec.* = .{ .op = .{ .quant_out = .{ .group = group, .slot = @intCast(slot) } } };
            lazy_boxes[slot] = makeLazyInitBox(out_specs[slot].dims, out_specs[slot].dt, spec) catch {
                spec.deinit();
                for (lazy_boxes[0..built]) |b_opt| {
                    if (b_opt) |b| b.release();
                }
                for (built + 1..3) |_| group.release();
                return -1;
            };
            built += 1;
        }
        defer {
            for (lazy_boxes) |b_opt| b_opt.?.release();
        }
        const out_arrs = [_]mlx_array{
            arrFromBox(lazy_boxes[0].?),
            arrFromBox(lazy_boxes[1].?),
            arrFromBox(lazy_boxes[2].?),
        };
        const out_vec = mlx_vector_array_new_data(&out_arrs, 3);
        if (out_vec.ctx == null) return -1;
        if (res.ctx != null) _ = mlx_vector_array_free(res.*);
        res.* = out_vec;
        return 0;
    }

    const outs = materializeAffineQuantGroup(wb_raw, qd) catch return -1;
    defer {
        outs[0].release();
        outs[1].release();
        outs[2].release();
    }

    const out_arrs = [_]mlx_array{ arrFromBox(outs[0]), arrFromBox(outs[1]), arrFromBox(outs[2]) };
    const out_vec = mlx_vector_array_new_data(&out_arrs, 3);
    if (out_vec.ctx == null) return -1;
    if (res.ctx != null) _ = mlx_vector_array_free(res.*);
    res.* = out_vec;
    return 0;
}

pub fn mlx_dequantize(
    res: *mlx_array,
    w: mlx_array,
    scales: mlx_array,
    biases: mlx_array,
    group_size: mlx_optional_int,
    bits: mlx_optional_int,
    mode: ?[*:0]const u8,
    global_scale: mlx_array,
    dtype: mlx_optional_dtype,
    _: mlx_stream,
) callconv(.c) c_int {
    if (mode) |m_ptr| {
        if (root.mlx_mxfp.Mode.parse(std.mem.span(m_ptr))) |fp_mode| {
            if (deviceBoxFromArr("dequantize", biases)) |bb| {
                if (bb.storage != .empty) return failErr("mlx_dequantize: Biases must be null for quantization mode");
            }
            return mxfpDequantize(res, w, scales, group_size, bits, fp_mode, global_scale, dtype);
        }
    }
    if (deviceBoxFromArr("dequantize", global_scale)) |gs_box| {
        if (gs_box.storage != .empty) return failErr("mlx_dequantize: global_scale is unsupported");
    }
    const qd = quantAdmit(.{ .op = .dequantize, .w = w, .scales = scales, .biases = biases, .group_size = group_size, .bits = bits, .mode = mode, .dtype = dtype }) orelse return -1;
    const out = dequantizeAdmitted(qd, w, scales, biases) catch return -1;
    assignResult(res, out);
    return 0;
}

pub fn mlx_quantized_matmul(
    res: *mlx_array,
    x: mlx_array,
    w: mlx_array,
    scales: mlx_array,
    biases: mlx_array,
    transpose: bool,
    group_size: mlx_optional_int,
    bits: mlx_optional_int,
    mode: ?[*:0]const u8,
    s: mlx_stream,
) callconv(.c) c_int {
    if (mode) |m_ptr| {
        if (root.mlx_mxfp.Mode.parse(std.mem.span(m_ptr))) |fp_mode| {
            if (deviceBoxFromArr("quantized_matmul", biases)) |bb| {
                if (bb.storage != .empty) return failErr("mlx_quantized_matmul: Biases must be null for quantization mode");
            }
            return mxfpQuantizedMatmul(res, x, w, scales, transpose, group_size, bits, fp_mode, s);
        }
    }
    const qd = quantAdmit(.{ .op = .quantized_matmul, .x = x, .w = w, .scales = scales, .biases = biases, .group_size = group_size, .bits = bits, .mode = mode, .transpose = transpose }) orelse return -1;
    const dt = qd.out_dtype;
    const out_c_dt: mlx_dtype = switch (dt) {
        .float32 => .float32,
        .float16 => .float16,
        .bfloat16 => .bfloat16,
        else => return failErr("mlx_quantized_matmul: unsupported output dtype"),
    };
    const xb = ensureContiguousBox(deviceBoxFromArr("quantized_matmul", x).?) catch return -1;
    defer xb.release();
    var out_dims: [ext.types.MAX_DIMS]i32 = xb.meta().shape;
    const out_last = if (transpose) qd.n_dim else qd.k_dim;
    out_dims[xb.meta().ndim - 1] = out_last;
    const out_spec: OutputSpec = .{ .dims = out_dims[0..xb.meta().ndim], .dt = dt };
    if (qd.x_rows == 0 or out_last == 0) {
        var sh: [ext.types.MAX_DIMS]c_int = @splat(0);
        for (0..xb.meta().ndim) |i| sh[i] = @intCast(out_dims[i]);
        return mlx_zeros(res, &sh, xb.meta().ndim, out_c_dt, s);
    }
    const wb = ensureContiguousBox(deviceBoxFromArr("quantized_matmul", w).?) catch return -1;
    defer wb.release();
    const sb = ensureContiguousBox(deviceBoxFromArr("quantized_matmul", scales).?) catch return -1;
    defer sb.release();
    const bb = ensureContiguousBox(deviceBoxFromArr("quantized_matmul", biases).?) catch return -1;
    defer bb.release();
    const x_dt = castBox(xb, dt) catch return -1;
    defer x_dt.release();
    const s_dt = castBox(sb, dt) catch return -1;
    defer s_dt.release();
    const b_dt = castBox(bb, dt) catch return -1;
    defer b_dt.release();
    const out = (qmmStock(qd, transpose, x_dt, wb, s_dt, b_dt, out_spec, s) catch return -1) orelse return -1;
    assignResult(res, out);
    return 0;
}

/// quantized_matmul through stock MLX 0.33.0's kernels (NAX and non-NAX for affine; non-NAX for
/// mxfp8/mxfp4); returns null when `stock_route.routeQmm` selects `legacy_fallback`.
fn qmmStock(qd: QuantDims, transpose: bool, xb: *ArrayBox, wb: *ArrayBox, sb: *ArrayBox, bb: *ArrayBox, spec: OutputSpec, s: mlx_stream) ext.Error!?*ArrayBox {
    const n_len: u32 = if (transpose) qd.n_len else qd.k_len;
    const k_len: u32 = if (transpose) qd.k_len else qd.n_len;
    const n_dim: i32 = if (transpose) qd.n_dim else qd.k_dim;
    const k_dim: i32 = if (transpose) qd.k_dim else qd.n_dim;
    return qmmStockForMode(.affine, qd.bits, qd.group_size, qd.x_rows, qd.x_rows_dim, n_len, n_dim, k_len, k_dim, transpose, xb, wb, sb, bb, spec, s);
}

fn qmmStockForMode(
    mode: stock_route.QuantMode,
    bits: u32,
    group_size: u32,
    m_rows: u32,
    m_dim: i32,
    n_len: u32,
    n_dim: i32,
    k_len: u32,
    k_dim: i32,
    transpose: bool,
    xb: *ArrayBox,
    wb: *ArrayBox,
    sb: *ArrayBox,
    bb: *ArrayBox,
    spec: OutputSpec,
    s: mlx_stream,
) ext.Error!?*ArrayBox {
    const dtype = stock_route.FloatDType.fromDType(spec.dt) orelse return null;
    const x_off = (try xb.gpuTensor()).byteOffset();
    const w_off = (try wb.gpuTensor()).byteOffset();
    const plan = blk_route: {
        const ac = try activeContext();
        defer ac.release();
        const dev = ac.ctx.dev;
        break :blk_route switch (stock_route.routeQmm(.{
            .mode = mode,
            .dtype = dtype,
            .bits = bits,
            .group_size = group_size,
            .transpose = transpose,
            .m = m_rows,
            .n = n_len,
            .k = k_len,
            .x_offset = x_off,
            .w_offset = w_off,
            .supports_nax = dev.info.supportsNax(),
            .enable_tf32 = true,
            .arch_gen = root.capability.archGen(dev.info.observation),
            .arch_size = root.capability.archSuffix(dev.info.observation),
            .gpu_cores = dev.info.gpuCoreCount(),
        })) {
            .stock => |p| p,
            .legacy_fallback => return null,
        };
    };
    const x_in = if (plan.copy_x) try copyBoxContiguous(xb) else blk: {
        xb.retain();
        break :blk xb;
    };
    defer x_in.release();
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, pl: stock_route.QmmPlan, xt: ext.Tensor, wt: ext.Tensor, st: ext.Tensor, bt: ext.Tensor, m_: u32, n_: i32, k_: i32) ext.Error!void {
            const partials: ?ext.Tensor = if (outs.len == 2 or pl.isQvmSplitK()) outs[0].outputTensor() else null;
            return stock_route.encodeQmm(ctx, enc, pl, xt, wt, st, bt, partials, outs[outs.len - 1].outputTensor(), m_, n_, k_);
        }
    };
    const args = .{ plan, try x_in.gpuTensor(), try wb.gpuTensor(), try sb.gpuTensor(), try bb.gpuTensor(), m_rows, n_dim, k_dim };
    if (plan.usesExternalQvmSplitKReduce()) {
        // quantized.cpp:873, 890-945: pass 1 writes {split_k, M, N} partials, pass 2 sums axis 0.
        const inter_dims = [_]i32{ @intCast(plan.split_k), m_dim, n_dim };
        const inter = try encodeOpAlloc1(&.{ x_in, wb, sb, bb }, .{ .dims = &inter_dims, .dt = spec.dt }, Runner.run, args);
        defer inter.release();
        var summed = mlx_array_new();
        defer _ = mlx_array_free(summed);
        if (mlx_sum_axis(&summed, arrFromBox(inter), 0, false, s) != 0) return ext.Error.CommandBufferExecutionFailed;
        if (spec.dims.len == 2) {
            const out_box = deviceBoxFromArr("qmmStock", summed) orelse return ext.Error.CommandBufferExecutionFailed;
            out_box.retain();
            return out_box;
        }
        var sh: [ext.types.MAX_DIMS]c_int = @splat(0);
        for (0..spec.dims.len) |i| sh[i] = @intCast(spec.dims[i]);
        var reshaped = mlx_array_new();
        defer _ = mlx_array_free(reshaped);
        if (mlx_reshape(&reshaped, summed, &sh, spec.dims.len, s) != 0) return ext.Error.CommandBufferExecutionFailed;
        const out_box = deviceBoxFromArr("qmmStock", reshaped) orelse return ext.Error.CommandBufferExecutionFailed;
        out_box.retain();
        return out_box;
    }
    const partial_elems = try plan.scratchElems(m_rows, n_len);
    if (partial_elems == 0) return try encodeOpAlloc1(&.{ x_in, wb, sb, bb }, spec, Runner.run, args);
    const partial_dims = [_]i32{std.math.cast(i32, partial_elems) orelse return ext.Error.InvalidShape};
    const outs = try encodeOpAllocN(2, &.{ x_in, wb, sb, bb }, .{ .{ .dims = &partial_dims, .dt = plan.partialDType() }, spec }, Runner.run, args);
    outs[0].release();
    return outs[1];
}

const MatmulDevice = struct { supports_nax: bool, arch_gen: u32, arch_size: u8 };

fn matmulDevice() ext.Error!MatmulDevice {
    const ac = try activeContext();
    defer ac.release();
    const dev = ac.ctx.dev;
    if (dev.vt.kind != .metal) return ext.Error.UnsupportedOperation;
    return .{
        .supports_nax = dev.info.supportsNax(),
        .arch_gen = root.capability.archGen(dev.info.observation),
        .arch_size = root.capability.archSuffix(dev.info.observation),
    };
}

/// An operand of matmul as MLX's `ops.cpp` hands it to the kernel routes: the caller's array
/// with its last two axes a matrix and its batch axes broadcast. Strides are in elements and
/// match MLX's bit for bit, axes of size 1 included, because the routes read them.
const MatmulOperand = struct {
    box: *ArrayBox,
    nd: usize,
    shape: [ext.types.MAX_DIMS]i32,
    strides: [ext.types.MAX_DIMS]i64,

    fn init(box: *ArrayBox) MatmulOperand {
        const m = box.meta();
        return .{ .box = box, .nd = m.ndim, .shape = m.shape, .strides = m.strides };
    }

    /// `expand_dims`: the new axis has size 1 and stride 1.
    fn expand(self: *MatmulOperand, axis: usize) void {
        var i = self.nd;
        while (i > axis) : (i -= 1) {
            self.shape[i] = self.shape[i - 1];
            self.strides[i] = self.strides[i - 1];
        }
        self.shape[axis] = 1;
        self.strides[axis] = 1;
        self.nd += 1;
    }

    fn row(self: *const MatmulOperand) i32 {
        return self.shape[self.nd - 2];
    }

    fn col(self: *const MatmulOperand) i32 {
        return self.shape[self.nd - 1];
    }

    /// `Broadcast` over the batch axes. It leaves an operand of the right shape alone and
    /// otherwise zeroes the stride of every axis of size 1, matrix axes included.
    fn broadcastBatch(self: *MatmulOperand, batch: []const i32) void {
        const old = self.*;
        const lead = batch.len + 2 - old.nd;
        if (lead == 0 and std.mem.eql(i32, old.shape[0..batch.len], batch)) return;
        self.nd = batch.len + 2;
        for (0..self.nd) |i| {
            const in_unit = i < lead or old.shape[i - lead] == 1;
            self.strides[i] = if (in_unit) 0 else old.strides[i - lead];
            self.shape[i] = if (i < batch.len) batch[i] else old.shape[i - lead];
        }
    }

    /// Row-major strides, as a contiguous copy has them.
    fn setContiguousStrides(self: *MatmulOperand) void {
        var step: i64 = 1;
        var i = self.nd;
        while (i > 0) {
            i -= 1;
            self.strides[i] = step;
            step *= self.shape[i];
        }
    }

    /// Copies the operand, broadcast axes included, into a new row-contiguous array.
    fn copyContiguous(self: *MatmulOperand) ext.Error!void {
        var t = try self.box.gpuTensor();
        t.ndim = @intCast(self.nd);
        t.shape = self.shape;
        t.strides = self.strides;
        const view = try makeViewBox(self.box, t);
        defer view.release();
        const copy = try ensureContiguousBox(view);
        self.box.release();
        self.box = copy;
        self.setContiguousStrides();
    }

    const Layout = struct { transposed: bool, ld: i32 };

    /// `check_transpose` (`matmul.cpp:27-43`): the leading dimension when the kernels can read
    /// the matrix as it is, by rows or by columns; otherwise a contiguous copy.
    fn checkTranspose(self: *MatmulOperand, is_vector: bool) ext.Error!Layout {
        const stx = self.strides[self.nd - 2];
        const sty = self.strides[self.nd - 1];
        if (sty == 1 and stx >= 0 and (!is_vector or stx == self.col())) {
            return .{ .transposed = false, .ld = std.math.cast(i32, stx) orelse return ext.Error.InvalidShape };
        }
        if (stx == 1 and sty >= 0 and (!is_vector or sty == self.row())) {
            return .{ .transposed = true, .ld = std.math.cast(i32, sty) orelse return ext.Error.InvalidShape };
        }
        try self.copyContiguous();
        return .{ .transposed = false, .ld = self.col() };
    }
};

/// `alpha * (a @ b) + beta * c`, or `a @ b` without c, on MLX 0.33.0's own kernels chosen by
/// MLX's own rules: `Matmul::eval_gpu` and `AddMM::eval_gpu` (`matmul.cpp:1621-1945`).
/// `a`, `b` and `c` already have the same element type and batch shape, and no axis is empty.
fn matmulStock(
    a: *MatmulOperand,
    b: *MatmulOperand,
    c_opt: ?*MatmulOperand,
    dtype: stock_route.FloatDType,
    spec: OutputSpec,
    alpha: f32,
    beta: f32,
) ext.Error!*ArrayBox {
    const dev = try matmulDevice();
    var m = a.row();
    const n = b.col();
    const k = a.col();
    const at = try a.checkTranspose(m == 1);
    const bt = try b.checkTranspose(n == 1);
    if (c_opt) |c| {
        // The kernels take c's steps as they are, but only forwards.
        var readable = c.strides[c.nd - 2] >= 0 and c.strides[c.nd - 1] >= 0;
        for (c.strides[0 .. c.nd - 2]) |s| readable = readable and s >= 0;
        if (!readable) try c.copyContiguous();
    }

    const nb = a.nd - 2;
    var batch = stock_route.BatchDims.collapse(a.shape[0..nb], a.strides[0..nb], b.strides[0..nb], if (c_opt) |c| c.strides[0..nb] else null);
    var batch_size = batch.count() orelse return ext.Error.InvalidShape;

    // One b for a whole contiguous batch of a: the batch becomes more rows of one product.
    const bias: ?stock_route.AddMMBias = if (c_opt) |c| .{
        .ldc = std.math.cast(i32, c.strides[c.nd - 2]) orelse return ext.Error.InvalidShape,
        .fdc = std.math.cast(i32, c.strides[c.nd - 1]) orelse return ext.Error.InvalidShape,
        .alpha = alpha,
        .beta = beta,
    } else null;
    if (batch_size > 1 and !at.transposed and batch.ndim == 1 and at.ld == k and
        batch.a[0] == @as(i64, m) * k and batch.b[0] == 0 and
        (if (bias) |bi| batch.c[0] == @as(i64, m) * bi.ldc else true))
    {
        m = std.math.mul(i32, m, batch.shape[0]) catch return ext.Error.InvalidShape;
        batch_size = 1;
        batch = .one;
    }

    const args: stock_route.MatmulEncodeArgs = .{
        .batch = batch,
        .batch_size = batch_size,
        .m = m,
        .n = n,
        .k = k,
        .lda = at.ld,
        .ldb = bt.ld,
        .transpose_a = at.transposed,
        .transpose_b = bt.transposed,
        .bias = bias,
    };
    const a_t = try a.box.gpuTensor();
    const b_t = try b.box.gpuTensor();
    const c_t: ?ext.Tensor = if (c_opt) |c| try c.box.gpuTensor() else null;
    const all_inputs = [_]*ArrayBox{ a.box, b.box, if (c_opt) |c| c.box else a.box };
    const inputs: []const *ArrayBox = all_inputs[0..if (c_opt != null) 3 else 2];

    // `checkTranspose` leaves both vectors with a step of 1.
    if (c_opt == null and m == 1 and n == 1 and batch_size == 1) return dotStock(a.box, b.box, a_t, b_t, dtype, spec, @intCast(k));

    if (!at.transposed and bt.transposed) {
        if (stock_route.routeGemvWide(.{
            .dtype = dtype,
            .m = m,
            .n = n,
            .k = k,
            .batch = batch,
            .batch_size = batch_size,
            .ldb = bt.ld,
            .lda = at.ld,
            .b_offset = b_t.byteOffset(),
            .a_offset = a_t.byteOffset(),
            .arch_gen = dev.arch_gen,
            .has_c = c_opt != null,
        })) |plan| {
            const Runner = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, p: stock_route.GemvWidePlan, x: ext.Tensor, y: ext.Tensor, z: ?ext.Tensor, ea: stock_route.MatmulEncodeArgs) ext.Error!void {
                    return stock_route.encodeGemvWide(ctx, enc, p, x, y, z, outs[0].outputTensor(), ea);
                }
            };
            return encodeOpAlloc1(inputs, spec, Runner.run, .{ plan, a_t, b_t, c_t, args });
        }
    }

    if (m == 1 or n == 1) {
        const plan = stock_route.routeGemv(.{
            .dtype = dtype,
            .m = m,
            .n = n,
            .k = k,
            .batch_size = batch_size,
            .batch_ndim = batch.ndim,
            .transpose_a = at.transposed,
            .transpose_b = bt.transposed,
            .has_c = c_opt != null,
            .alpha = alpha,
            .beta = beta,
        }) orelse return ext.Error.InvalidShape;
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, p: stock_route.GemvPlan, x: ext.Tensor, y: ext.Tensor, z: ?ext.Tensor, ea: stock_route.MatmulEncodeArgs) ext.Error!void {
                return stock_route.encodeGemv(ctx, enc, p, x, y, z, outs[0].outputTensor(), ea);
            }
        };
        return encodeOpAlloc1(inputs, spec, Runner.run, .{ plan, a_t, b_t, c_t, args });
    }

    const route = stock_route.routeMatmul(.{
        .dtype = dtype,
        .m = m,
        .n = n,
        .k = k,
        .ldb = bt.ld,
        .batch_size_out = std.math.cast(i32, batch_size) orelse return ext.Error.InvalidShape,
        .batch_ndim = @intCast(batch.ndim),
        .transpose_a = at.transposed,
        .transpose_b = bt.transposed,
        .supports_nax = dev.supports_nax,
        .arch_size = dev.arch_size,
        .has_c = c_opt != null,
        .alpha = alpha,
        .beta = beta,
    });
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, r: stock_route.MatmulRoute, x: ext.Tensor, y: ext.Tensor, z: ?ext.Tensor, ea: stock_route.MatmulEncodeArgs) ext.Error!void {
            const partials: ?ext.Tensor = if (outs.len == 2) outs[0].outputTensor() else null;
            return stock_route.encodeMatmul(ctx, enc, r, x, y, z, partials, outs[outs.len - 1].outputTensor(), ea);
        }
    };
    switch (route) {
        .splitk, .splitk_nax => |plan| {
            const partial_dims = [_]i32{plan.scratchElems() orelse return ext.Error.InvalidShape};
            const outs = try encodeOpAllocN(2, inputs, .{ .{ .dims = &partial_dims, .dt = .float32 }, spec }, Runner.run, .{ route, a_t, b_t, c_t, args });
            outs[0].release();
            return outs[1];
        },
        .fused, .fused_nax, .thin_nax => return encodeOpAlloc1(inputs, spec, Runner.run, .{ route, a_t, b_t, c_t, args }),
        .invalid => return ext.Error.InvalidShape,
    }
}

/// `dot_product` (`matmul.cpp:1194-1248`): float32 partial sums, their sum, then the output type.
fn dotStock(a: *ArrayBox, b: *ArrayBox, a_t: ext.Tensor, b_t: ext.Tensor, dtype: stock_route.FloatDType, spec: OutputSpec, k: u32) ext.Error!*ArrayBox {
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, dt: stock_route.FloatDType, x: ext.Tensor, y: ext.Tensor, len: u32) ext.Error!void {
            return stock_route.encodeDot(ctx, enc, dt, x, y, outs[0].outputTensor(), len);
        }
    };
    const partial_dims = [_]i32{@intCast(stock_route.dotPartials(k))};
    const partials = try encodeOpAlloc1(&.{ a, b }, .{ .dims = &partial_dims, .dt = .float32 }, Runner.run, .{ dtype, a_t, b_t, k });
    defer partials.release();
    const s = mlx_default_gpu_stream_new();
    var total = mlx_array_new();
    defer _ = mlx_array_free(total);
    if (mlx_sum(&total, arrFromBox(partials), false, s) != 0) return ext.Error.CommandBufferExecutionFailed;
    const cast = try castBox(deviceBoxFromArr("matmul", total) orelse return ext.Error.CommandBufferExecutionFailed, spec.dt);
    defer cast.release();
    var out_sh: [ext.types.MAX_DIMS]c_int = @splat(1);
    for (spec.dims, 0..) |d, i| out_sh[i] = d;
    var shaped = mlx_array_new();
    defer _ = mlx_array_free(shaped);
    if (mlx_reshape(&shaped, arrFromBox(cast), &out_sh, spec.dims.len, s) != 0) return ext.Error.CommandBufferExecutionFailed;
    const out = deviceBoxFromArr("matmul", shaped) orelse return ext.Error.CommandBufferExecutionFailed;
    out.retain();
    return out;
}

/// `matmul` and `addmm` of `mlx/ops.cpp` (:3738 and :6154): checks, type promotion, 1-D
/// operands, broadcasting and the flattening of a, then `matmulStock`.
fn runMatmulImpl(res: *mlx_array, a: mlx_array, b: mlx_array, c_opt: ?mlx_array, alpha: f32, beta: f32) c_int {
    const max_dims = ext.types.MAX_DIMS;
    const gpu_s = mlx_default_gpu_stream_new();
    const a_in = deviceBoxFromArr("runMatmulImpl", a) orelse return -1;
    const b_in = deviceBoxFromArr("runMatmulImpl", b) orelse return -1;
    if (a_in.storage == .empty or b_in.storage == .empty) return failErr("[matmul] the array handle is empty");
    const a_nd: usize = a_in.meta().ndim;
    const b_nd: usize = b_in.meta().ndim;
    if (a_nd == 0 or b_nd == 0) return failErr("[matmul] Got 0 dimension input. Inputs must have at least one dimension.");
    var dt = dtype_rules.promote(a_in.meta().dtype, b_in.meta().dtype);
    const c_in: ?*ArrayBox = if (c_opt) |ca| blk: {
        const cb = deviceBoxFromArr("runMatmulImpl", ca) orelse return -1;
        if (cb.storage == .empty) return failErr("[addmm] the array handle is empty");
        dt = dtype_rules.promote(dt, cb.meta().dtype);
        break :blk cb;
    } else null;
    const dtype = stock_route.FloatDType.fromDType(dt) orelse
        return failErr("[matmul] Only real floating point types are supported.");
    if (@max(a_nd, b_nd, 2) > max_dims) return -1;

    var a_op = MatmulOperand.init(castBox(a_in, dt) catch return -1);
    defer a_op.box.release();
    var b_op = MatmulOperand.init(castBox(b_in, dt) catch return -1);
    defer b_op.box.release();
    if (a_nd == 1) a_op.expand(0);
    if (b_nd == 1) b_op.expand(1);
    if (a_op.col() != b_op.row()) {
        return failErr("[matmul] Last dimension of first input must match second to last dimension of second input.");
    }

    // The result's shape as the caller sees it, without the axes of size 1 that 1-D operands add.
    const c_nd: usize = if (c_in) |cb| cb.meta().ndim else 0;
    const flatten_a = a_op.nd > 2 and b_op.nd == 2 and (c_in == null or c_nd <= 1);
    const batch_nd = @max(a_op.nd, b_op.nd) - 2;
    var batch: [max_dims]i32 = @splat(1);
    for (0..batch_nd) |i| {
        const da: i32 = if (i + a_op.nd >= batch_nd + 2) a_op.shape[i + a_op.nd - batch_nd - 2] else 1;
        const db: i32 = if (i + b_op.nd >= batch_nd + 2) b_op.shape[i + b_op.nd - batch_nd - 2] else 1;
        if (da != db and da != 1 and db != 1) return failErr("[matmul] the batch dimensions do not broadcast");
        batch[i] = if (da == 1) db else da;
    }
    var out_dims: [max_dims]i32 = @splat(1);
    @memcpy(out_dims[0..batch_nd], batch[0..batch_nd]);
    var out_nd = batch_nd;
    if (a_nd > 1) {
        out_dims[out_nd] = a_op.row();
        out_nd += 1;
    }
    if (b_nd > 1) {
        out_dims[out_nd] = b_op.col();
        out_nd += 1;
    }
    const spec: OutputSpec = .{ .dims = out_dims[0..out_nd], .dt = dt };
    var out_sh: [max_dims]c_int = @splat(1);
    for (0..out_nd) |i| out_sh[i] = out_dims[i];

    var out_elems: u64 = 1;
    for (out_dims[0..out_nd]) |d| out_elems = std.math.mul(u64, out_elems, @intCast(d)) catch return -1;
    const k = a_op.col();
    if (c_in == null and out_elems != 0 and k == 0) return mlx_zeros(res, &out_sh, out_nd, fromQsDType(dt), gpu_s);

    if (flatten_a and out_elems != 0 and k != 0) {
        const rows = std.math.cast(c_int, a_op.box.meta().elemCount() / @as(usize, @intCast(k))) orelse return -1;
        const flat_sh = [2]c_int{ rows, k };
        var flat = mlx_array_new();
        defer _ = mlx_array_free(flat);
        if (mlx_reshape(&flat, arrFromBox(a_op.box), &flat_sh, 2, gpu_s) != 0) return -1;
        const flat_box = deviceBoxFromArr("runMatmulImpl", flat) orelse return -1;
        flat_box.retain();
        a_op.box.release();
        a_op = .init(flat_box);
    } else {
        a_op.broadcastBatch(batch[0..batch_nd]);
        b_op.broadcastBatch(batch[0..batch_nd]);
    }

    var c_op: ?MatmulOperand = null;
    defer if (c_op) |c| c.box.release();
    if (c_in) |cb| {
        const c_cast = castBox(cb, dt) catch return -1;
        defer c_cast.release();
        // c broadcasts to the output, or to a's flattened rows when a was flattened.
        var c_sh = out_sh;
        var c_sh_nd = out_nd;
        if (flatten_a) {
            const rows = std.math.cast(c_int, if (b_op.col() == 0) 0 else out_elems / @as(u64, @intCast(b_op.col()))) orelse return -1;
            c_sh[0] = rows;
            c_sh[1] = b_op.col();
            c_sh_nd = 2;
        }
        if (c_nd > c_sh_nd) return failErr("[addmm] input c must broadcast to the output shape");
        var c_bc = mlx_array_new();
        defer _ = mlx_array_free(c_bc);
        if (mlx_broadcast_to(&c_bc, arrFromBox(c_cast), &c_sh, c_sh_nd, gpu_s) != 0) return -1;
        const c_box = deviceBoxFromArr("runMatmulImpl", c_bc) orelse return -1;
        if (k == 0 and out_elems != 0) {
            var scaled = mlx_array_new();
            defer _ = mlx_array_free(scaled);
            if (beta == 1.0) {
                const copy = ensureContiguousBox(c_box) catch return -1;
                assignResult(&scaled, copy);
            } else {
                const beta_f32 = mlx_array_new_float(beta);
                defer _ = mlx_array_free(beta_f32);
                const beta_dt = castBox(deviceBoxFromArr("runMatmulImpl", beta_f32) orelse return -1, dt) catch return -1;
                defer beta_dt.release();
                if (mlx_multiply(&scaled, arrFromBox(c_box), arrFromBox(beta_dt), gpu_s) != 0) return -1;
            }
            return mlx_reshape(res, scaled, &out_sh, out_nd, gpu_s);
        }
        c_box.retain();
        var c = MatmulOperand.init(c_box);
        if (!flatten_a and out_elems != 0) {
            // The axes that 1-D operands add to c have size 1, so their stride is never stepped;
            // a column (1-D b) takes the row stride, as MLX's reshape gives it.
            if (b_nd == 1) {
                c.expand(c.nd);
                if (c.nd > 1) c.strides[c.nd - 1] = c.strides[c.nd - 2];
            }
            if (a_nd == 1) c.expand(c.nd - 1);
        }
        c_op = c;
    }

    if (out_elems == 0) {
        assignResult(res, allocOutputBox(spec.dims, dt) catch return -1);
        return 0;
    }
    const out = matmulStock(&a_op, &b_op, if (c_op) |*c| c else null, dtype, spec, alpha, beta) catch return -1;
    assignResult(res, out);
    return 0;
}

pub fn mlx_matmul(res: *mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) callconv(.c) c_int {
    _ = s;
    return runMatmulImpl(res, a, b, null, 1.0, 0.0);
}

pub fn mlx_addmm(res: *mlx_array, c: mlx_array, a: mlx_array, b: mlx_array, alpha: f32, beta: f32, s: mlx_stream) callconv(.c) c_int {
    _ = s;
    return runMatmulImpl(res, a, b, c, alpha, beta);
}

/// Result dtype of an affine quantized matmul, as stock computes it (ops.cpp
/// validate_mode_with_type, then promote_types with x).
fn affineQmmDType(x: ext.DType, scales: ext.DType, biases: ext.DType) ext.DType {
    return dtype_rules.promote(x, dtype_rules.promote(scales, biases));
}

/// The one admission rule for the bf16 matmul kernels (quantized_matmul's fast paths and
/// gather_mm). Stock casts every input to the op's result dtype and computes in
/// it, and the bf16 kernels match that only when the result dtype is bf16. Any other result
/// dtype runs in that dtype, so f32 and f16 inputs are never rounded to bf16.
fn bf16KernelAdmits(out_dt: ext.DType) bool {
    return out_dt == .bfloat16;
}

/// Gather matmul in the dtype of its inputs, for result dtypes the bf16 kernels refuse.
/// `a_rows` is [rows, 1, K] and `b_sel` is gi.shape + [K, N], already taken by gi.rhs.
/// gi.lhs carries gi.shape, so the result is gi.shape + [1, N] with no reshape.
fn gatherMatmulRows(res: *mlx_array, a_rows: mlx_array, b_sel: mlx_array, gi: GatherIndices, s: mlx_stream) c_int {
    var a_sel = mlx_array_new();
    defer _ = mlx_array_free(a_sel);
    if (mlx_take_axis(&a_sel, a_rows, arrFromBox(gi.lhs), 0, s) != 0) return -1;
    return mlx_matmul(res, a_sel, b_sel, s);
}

/// Batch indices for gather_mm and gather_qmm, built as stock builds them (ops.cpp
/// indices_or_default and the broadcast after it). `lhs` and `rhs` are contiguous arrays of
/// `count` elements in the row-major order of `shape`: int32 for signed input indices, so the
/// kernel's qs_read_idx wraps negatives, and uint32 otherwise.
const GatherIndices = struct {
    lhs: *ArrayBox,
    rhs: *ArrayBox,
    shape: [ext.types.MAX_DIMS]i32,
    ndim: usize,
    count: u32,

    fn release(self: GatherIndices) void {
        self.lhs.release();
        self.rhs.release();
    }
};

fn gatherIndexDType(dt: ext.DType) ?ext.DType {
    return switch (dt) {
        .uint8, .uint16, .uint32, .uint64 => .uint32,
        .int8, .int16, .int32, .int64 => .int32,
        .bool_, .float16, .float32, .bfloat16 => null,
    };
}

/// A given index array cast to int32 or uint32, or arange(prod(batch)) reshaped to `batch`
/// when absent.
fn gatherIndexOrDefault(given: ?*ArrayBox, batch: []const i32) ext.Error!*ArrayBox {
    if (given) |g| {
        const dt = gatherIndexDType(g.meta().dtype) orelse return ext.Error.InvalidDType;
        const gc = try ensureContiguousBox(g);
        defer gc.release();
        return castBox(gc, dt);
    }
    var total: usize = 1;
    for (batch) |d| total = std.math.mul(usize, total, @intCast(d)) catch return ext.Error.InvalidShape;
    var r = mlx_array_new();
    defer _ = mlx_array_free(r);
    if (mlx_arange(&r, 0, @floatFromInt(total), 1, .uint32, .{}) != 0) return ext.Error.InvalidShape;
    const flat = deviceBoxFromArr("gatherIndexOrDefault", r) orelse return ext.Error.InvalidShape;
    const t = flat.viewBaseTensor().tryReshapeView(batch) orelse return ext.Error.InvalidShape;
    return makeViewBox(flat, t);
}

/// Broadcasts lhs against rhs (each defaulted from its operand's batch shape) and materializes
/// both. Fails with InvalidShape when the shapes do not broadcast, as stock does.
fn gatherBroadcastIndices(lhs: ?*ArrayBox, rhs: ?*ArrayBox, a_batch: []const i32, b_batch: []const i32) ext.Error!GatherIndices {
    const l = try gatherIndexOrDefault(lhs, a_batch);
    defer l.release();
    const r = try gatherIndexOrDefault(rhs, b_batch);
    defer r.release();
    const bc = try computeBroadcast2(l.layout(), r.layout());
    var lt = l.viewBaseTensor();
    var rt = r.viewBaseTensor();
    lt.ndim = @intCast(bc.ndim);
    rt.ndim = @intCast(bc.ndim);
    lt.shape = bc.shape;
    rt.shape = bc.shape;
    lt.strides = bc.a_strides;
    rt.strides = bc.b_strides;
    const lv = try makeViewBox(l, lt);
    defer lv.release();
    const rv = try makeViewBox(r, rt);
    defer rv.release();
    const lc = try ensureContiguousBox(lv);
    errdefer lc.release();
    const rc = try ensureContiguousBox(rv);
    return .{
        .lhs = lc,
        .rhs = rc,
        .shape = bc.shape,
        .ndim = bc.ndim,
        .count = std.math.cast(u32, lc.meta().elemCount()) orelse {
            rc.release();
            return ext.Error.InvalidShape;
        },
    };
}

/// Normalizes a gather index array (`.uint32` or `.int32` from `gatherBroadcastIndices`) to
/// `.uint32` for stock `affine_gather_qmv{,_fast}`. Already-`uint32` arrays take a zero-copy
/// retain; signed `.int32` arrays match stock identically for all valid `>= 0` indices while
/// wrapping negative indices once by `dim` (preserving `mlx_compat.zig`'s safe negative-index
/// contract instead of unsigned wraparound).
fn normalizeGatherIndexU32(box: *ArrayBox, dim: i32, s: mlx_stream) ext.Error!*ArrayBox {
    if (box.meta().dtype == .uint32) {
        box.retain();
        return box;
    }
    const zero = mlx_array_new_int(0);
    defer _ = mlx_array_free(zero);
    const dim_arr = mlx_array_new_int(dim);
    defer _ = mlx_array_free(dim_arr);
    var is_neg = mlx_array_new();
    defer _ = mlx_array_free(is_neg);
    if (mlx_less(&is_neg, arrFromBox(box), zero, s) != 0) return ext.Error.InvalidShape;
    var shifted = mlx_array_new();
    defer _ = mlx_array_free(shifted);
    if (mlx_add(&shifted, arrFromBox(box), dim_arr, s) != 0) return ext.Error.InvalidShape;
    var wrapped = mlx_array_new();
    defer _ = mlx_array_free(wrapped);
    if (mlx_where(&wrapped, is_neg, shifted, arrFromBox(box), s) != 0) return ext.Error.InvalidShape;
    const wb_idx = deviceBoxFromArr("gather_qmm", wrapped) orelse return ext.Error.InvalidShape;
    return castBox(wb_idx, .uint32);
}

/// Output dims of a gather matmul with one row per batch entry: gi.shape + [1, N].
fn gatherOutDims(gi: GatherIndices, n_dim: i32) ?[ext.types.MAX_DIMS]i32 {
    if (gi.ndim + 2 > ext.types.MAX_DIMS) return null;
    var dims = gi.shape;
    dims[gi.ndim] = 1;
    dims[gi.ndim + 1] = n_dim;
    return dims;
}

pub fn mlx_gather_mm(
    res: *mlx_array,
    a: mlx_array,
    b: mlx_array,
    lhs_indices: mlx_array,
    rhs_indices: mlx_array,
    sorted_indices: bool,
    s: mlx_stream,
) callconv(.c) c_int {
    // Stock gathers only when an index array is given; otherwise it returns matmul(a, b).
    const lhs_opt = optionalDeviceBox("gather_mm", lhs_indices) catch return -1;
    const rhs_opt = optionalDeviceBox("gather_mm", rhs_indices) catch return -1;
    if (lhs_opt == null and rhs_opt == null) return runMatmulImpl(res, a, b, null, 1.0, 0.0);
    const ab_raw = deviceBoxFromArr("gather_mm", a) orelse return -1;
    const bb_raw = deviceBoxFromArr("gather_mm", b) orelse return -1;
    if (ab_raw.storage == .empty or bb_raw.storage == .empty) return -1;
    if (ab_raw.meta().ndim < 2 or bb_raw.meta().ndim < 2) return failErr("mlx_gather_mm: inputs must have ndim >= 2");
    const out_dt = dtype_rules.promote(ab_raw.meta().dtype, bb_raw.meta().dtype);
    const fdt = stock_matmul_ext.FloatDType.fromDType(out_dt) orelse return failErr("mlx_gather_mm: the result dtype must be a real floating type");

    const a_nd = ab_raw.meta().ndim;
    const b_nd = bb_raw.meta().ndim;
    const M_i32 = ab_raw.meta().shape[a_nd - 2];
    const K_i32 = ab_raw.meta().shape[a_nd - 1];
    const K_b = bb_raw.meta().shape[b_nd - 2];
    const N_i32 = bb_raw.meta().shape[b_nd - 1];
    if (K_i32 != K_b or M_i32 < 0 or K_i32 < 0 or N_i32 < 0) return failErr("mlx_gather_mm: incompatible matrix dimensions");

    const gi = gatherBroadcastIndices(lhs_opt, rhs_opt, ab_raw.meta().shape[0 .. a_nd - 2], bb_raw.meta().shape[0 .. b_nd - 2]) catch {
        return failErr("mlx_gather_mm: indices must be integer and broadcast together");
    };
    defer gi.release();
    if (gi.ndim + 2 > ext.types.MAX_DIMS) return failErr("mlx_gather_mm: output ndim exceeds MAX_DIMS");
    var out_dims = gi.shape;
    out_dims[gi.ndim] = M_i32;
    out_dims[gi.ndim + 1] = N_i32;
    const out_nd = gi.ndim + 2;

    const M: u32 = @intCast(M_i32);
    const K: u32 = @intCast(K_i32);
    const N: u32 = @intCast(N_i32);
    if (gi.count == 0 or M == 0 or N == 0) {
        assignResult(res, allocOutputBox(out_dims[0..out_nd], out_dt) catch return -1);
        return 0;
    }
    if (K == 0 or ab_raw.meta().elemCount() == 0 or bb_raw.meta().elemCount() == 0) {
        const zero_box = allocFillBoxConstant(out_dims[0..out_nd], out_dt, 0.0, null) catch return -1;
        assignResult(res, zero_box);
        return 0;
    }

    const ab_dt = if (ab_raw.meta().dtype == out_dt) blk: {
        ab_raw.retain();
        break :blk ab_raw;
    } else (castBox(ab_raw, out_dt) catch return -1);
    defer ab_dt.release();
    const bb_dt = if (bb_raw.meta().dtype == out_dt) blk: {
        bb_raw.retain();
        break :blk bb_raw;
    } else (castBox(bb_raw, out_dt) catch return -1);
    defer bb_dt.release();

    const a_batch_elems: i32 = std.math.cast(i32, ab_dt.meta().elemCount() / (@as(u64, M) * @as(u64, K))) orelse return -1;
    const b_batch_elems: i32 = std.math.cast(i32, bb_dt.meta().elemCount() / (@as(u64, K) * @as(u64, N))) orelse return -1;
    const lhs_u32 = normalizeGatherIndexU32(gi.lhs, a_batch_elems, s) catch return -1;
    defer lhs_u32.release();
    const rhs_u32 = normalizeGatherIndexU32(gi.rhs, b_batch_elems, s) catch return -1;
    defer rhs_u32.release();

    const ac = activeContext() catch return -1;
    defer ac.release();
    const dev = ac.ctx.dev;
    const arch_gen = root.capability.archGen(dev.info.observation);
    const arch_size = root.mlx_nax_sdpa.stockArchChar(dev.info);

    const out_elems: u64 = @as(u64, gi.count) * @as(u64, M) * @as(u64, N);

    // 1. Sorted RHS fast path (`matmul.cpp:2972-2980`): M == 1 && right_sorted (sorted_indices && !lhs_indices).
    const right_sorted = sorted_indices and (lhs_opt == null) and (rhs_opt != null);
    if (M == 1 and right_sorted) {
        const a_rhs: *ArrayBox = if (a_batch_elems == @as(i32, @intCast(gi.count)))
            (ensureContiguousBox(ab_dt) catch return -1)
        else blk_bc: {
            var a_bc_dims: [ext.types.MAX_DIMS]c_int = @splat(0);
            for (0..gi.ndim) |i| a_bc_dims[i] = @intCast(gi.shape[i]);
            a_bc_dims[gi.ndim] = 1;
            a_bc_dims[gi.ndim + 1] = @intCast(K);
            var a_bc = mlx_array_new();
            defer _ = mlx_array_free(a_bc);
            if (mlx_broadcast_to(&a_bc, arrFromBox(ab_dt), &a_bc_dims, @intCast(gi.ndim + 2), s) != 0) return -1;
            const a_bc_box = deviceBoxFromArr("gather_mm_rhs", a_bc) orelse return -1;
            break :blk_bc ensureContiguousBox(a_bc_box) catch return -1;
        };
        defer a_rhs.release();

        var b_op = MatmulOperand.init(bb_dt);
        bb_dt.retain();
        defer b_op.box.release();
        const b_lay = b_op.checkTranspose(false) catch return -1;
        const b_contig_batch = blk_cb: {
            if (b_op.nd <= 2) break :blk_cb true;
            const mat_stride = b_op.strides[b_op.nd - 3];
            var cur = mat_stride;
            var ok = true;
            var i = b_op.nd - 3;
            while (i > 0) : (i -= 1) {
                cur *= b_op.shape[i];
                if (b_op.strides[i - 1] != cur) {
                    ok = false;
                    break;
                }
            }
            break :blk_cb ok;
        };
        const b_trans: bool = if (b_contig_batch) b_lay.transposed else blk_fb: {
            b_op.copyContiguous() catch return -1;
            break :blk_fb false;
        };
        const ldb: i32 = if (b_contig_batch) b_lay.ld else b_op.col();
        const b_stride_batch: i64 = if (b_op.nd > 2) b_op.strides[b_op.nd - 3] else @intCast(b_op.box.meta().elemCount());
        const num_groups: u32 = @intCast(b_batch_elems);

        const plan = stock_matmul_ext.planGatherMmRhs(
            fdt,
            gi.count,
            N,
            K,
            num_groups,
            b_trans,
            dev.info.supportsNax(),
            true,
        );
        const off_dims = [_]i32{@intCast(num_groups)};
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, pl: stock_matmul_ext.GatherMmRhsPlan, dt_: stock_matmul_ext.FloatDType, at: ext.Tensor, bt: ext.Tensor, ri: ext.Tensor, mt: u32, n_: u32, k_: u32, ldb_: i32, bsb: i64, ng: u32) ext.Error!void {
                return stock_matmul_ext.encodeGatherMmRhs(ctx, enc, pl, dt_, at, bt, ri, outs[0].outputTensor(), outs[1].outputTensor(), mt, n_, k_, ldb_, bsb, ng);
            }
        };
        const outs = encodeOpAllocN(
            2,
            &.{ a_rhs, b_op.box, rhs_u32 },
            .{ .{ .dims = &off_dims, .dt = .int32 }, .{ .dims = out_dims[0..out_nd], .dt = out_dt } },
            Runner.run,
            .{ plan, fdt, (a_rhs.gpuTensor() catch return -1), (b_op.box.gpuTensor() catch return -1), (rhs_u32.gpuTensor() catch return -1), gi.count, N, K, ldb, b_stride_batch, num_groups },
        ) catch return -1;
        outs[0].release();
        assignResult(res, outs[1]);
        return 0;
    }

    var a_op = MatmulOperand.init(ab_dt);
    ab_dt.retain();
    defer a_op.box.release();
    var b_op = MatmulOperand.init(bb_dt);
    bb_dt.retain();
    defer b_op.box.release();

    const buildMeta = struct {
        fn f(ao: *const MatmulOperand, bo: *const MatmulOperand, lu: *ArrayBox, ru: *ArrayBox, od: [ext.types.MAX_DIMS]i32, ond: usize, bnd: usize) stock_matmul_ext.GatherBatchMeta {
            var meta: stock_matmul_ext.GatherBatchMeta = .{
                .batch_ndim = @intCast(bnd),
                .out_shape = od,
                .out_ndim = @intCast(ond),
                .lhs_idx_strides = @splat(0),
                .rhs_idx_strides = @splat(0),
                .a_ndim = @intCast(ao.nd),
                .a_shape = ao.shape,
                .a_strides = ao.strides,
                .b_ndim = @intCast(bo.nd),
                .b_shape = bo.shape,
                .b_strides = bo.strides,
            };
            for (0..bnd) |i| {
                meta.lhs_idx_strides[i] = lu.meta().strides[i];
                meta.rhs_idx_strides[i] = ru.meta().strides[i];
            }
            return meta;
        }
    }.f;

    // 2. Vector gather route (`matmul.cpp:2983-2990`): M == 1 or N == 1.
    if (M == 1 or N == 1) {
        const is_mv = (M != 1);
        const a_lay = a_op.checkTranspose(!is_mv or M == 1) catch return -1;
        const b_lay = b_op.checkTranspose(is_mv or N == 1) catch return -1;
        const mat_trans = if (is_mv) a_lay.transposed else b_lay.transposed;
        const mat_ld = if (is_mv) a_lay.ld else b_lay.ld;
        const out_vec_len = if (is_mv) M else N;
        const plan = stock_matmul_ext.planGatherMv(fdt, out_vec_len, K, gi.count, is_mv, mat_trans);
        const meta = buildMeta(&a_op, &b_op, lhs_u32, rhs_u32, out_dims, out_nd, gi.ndim);
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, pl: stock_matmul_ext.GatherMvPlan, dt_: stock_matmul_ext.FloatDType, at: ext.Tensor, bt: ext.Tensor, li: ext.Tensor, ri: ext.Tensor, mld: i32, oe: u64, mt: stock_matmul_ext.GatherBatchMeta) ext.Error!void {
                return stock_matmul_ext.encodeGatherMv(ctx, enc, pl, dt_, at, bt, li, ri, outs[0].outputTensor(), mld, oe, mt);
            }
        };
        const out = encodeOpAlloc1(
            &.{ a_op.box, b_op.box, lhs_u32, rhs_u32 },
            .{ .dims = out_dims[0..out_nd], .dt = out_dt },
            Runner.run,
            .{ plan, fdt, (a_op.box.gpuTensor() catch return -1), (b_op.box.gpuTensor() catch return -1), (lhs_u32.gpuTensor() catch return -1), (rhs_u32.gpuTensor() catch return -1), mat_ld, out_elems, meta },
        ) catch return -1;
        assignResult(res, out);
        return 0;
    }

    // 3. Wide gather route (`matmul.cpp:2993-2995`): b is transposed view (stride[-1] != 1, stride[-2] == 1).
    if (b_op.strides[b_op.nd - 1] != 1 and b_op.strides[b_op.nd - 2] == 1) {
        const a_direct = (a_op.strides[a_op.nd - 1] == 1);
        if (a_direct or a_op.strides[a_op.nd - 2] != 1) {
            const ldb_wide = std.math.cast(i32, b_op.strides[b_op.nd - 1]) orelse -1;
            const lda_wide: i32 = if (a_direct) (std.math.cast(i32, a_op.strides[a_op.nd - 2]) orelse -1) else a_op.col();
            if (ldb_wide >= 0 and lda_wide >= 0) {
                var a_bstr_wide: [ext.types.MAX_DIMS]i64 = @splat(0);
                if (a_direct) {
                    @memcpy(a_bstr_wide[0 .. a_op.nd - 2], a_op.strides[0 .. a_op.nd - 2]);
                } else {
                    var step: i64 = @as(i64, M) * @as(i64, K);
                    var i = a_op.nd - 2;
                    while (i > 0) {
                        i -= 1;
                        a_bstr_wide[i] = step;
                        step *= a_op.shape[i];
                    }
                }
                const a_off: usize = if (a_direct) (a_op.box.gpuTensor() catch return -1).byteOffset() else 0;
                const b_off: usize = (b_op.box.gpuTensor() catch return -1).byteOffset();
                if (stock_matmul_ext.planGatherMmWide(
                    fdt,
                    M,
                    N,
                    K,
                    gi.count,
                    ldb_wide,
                    lda_wide,
                    b_off,
                    a_off,
                    a_bstr_wide[0 .. a_op.nd - 2],
                    b_op.strides[0 .. b_op.nd - 2],
                    arch_gen,
                )) |wide_plan| {
                    if (!a_direct) a_op.copyContiguous() catch return -1;
                    const meta = buildMeta(&a_op, &b_op, lhs_u32, rhs_u32, out_dims, out_nd, gi.ndim);
                    const Runner = struct {
                        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, pl: stock_matmul_ext.GatherMmWidePlan, dt_: stock_matmul_ext.FloatDType, at: ext.Tensor, bt: ext.Tensor, li: ext.Tensor, ri: ext.Tensor, m_: u32, n_: u32, k_: u32, lda_: i32, ldb_: i32, oe: u64, mt: stock_matmul_ext.GatherBatchMeta) ext.Error!void {
                            return stock_matmul_ext.encodeGatherMmWide(ctx, enc, pl, dt_, at, bt, li, ri, outs[0].outputTensor(), m_, n_, k_, lda_, ldb_, oe, mt);
                        }
                    };
                    const out = encodeOpAlloc1(
                        &.{ a_op.box, b_op.box, lhs_u32, rhs_u32 },
                        .{ .dims = out_dims[0..out_nd], .dt = out_dt },
                        Runner.run,
                        .{ wide_plan, fdt, (a_op.box.gpuTensor() catch return -1), (b_op.box.gpuTensor() catch return -1), (lhs_u32.gpuTensor() catch return -1), (rhs_u32.gpuTensor() catch return -1), M, N, K, lda_wide, ldb_wide, out_elems, meta },
                    ) catch return -1;
                    assignResult(res, out);
                    return 0;
                }
            }
        }
    }

    // 4. General Steel gather_mm (`matmul.cpp:2998`).
    const a_lay = a_op.checkTranspose(false) catch return -1;
    const b_lay = b_op.checkTranspose(false) catch return -1;
    const plan = stock_matmul_ext.planGatherMmSteel(fdt, M, N, K, @intCast(gi.ndim), gi.count, a_lay.transposed, b_lay.transposed, arch_size);
    const meta = buildMeta(&a_op, &b_op, lhs_u32, rhs_u32, out_dims, out_nd, gi.ndim);
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, pl: stock_matmul_ext.GatherMmSteelPlan, dt_: stock_matmul_ext.FloatDType, at: ext.Tensor, bt: ext.Tensor, li: ext.Tensor, ri: ext.Tensor, m_: u32, n_: u32, k_: u32, lda_: i32, ldb_: i32, oe: u64, mt: stock_matmul_ext.GatherBatchMeta) ext.Error!void {
            return stock_matmul_ext.encodeGatherMmSteel(ctx, enc, pl, dt_, at, bt, li, ri, outs[0].outputTensor(), m_, n_, k_, lda_, ldb_, oe, mt);
        }
    };
    const out = encodeOpAlloc1(
        &.{ a_op.box, b_op.box, lhs_u32, rhs_u32 },
        .{ .dims = out_dims[0..out_nd], .dt = out_dt },
        Runner.run,
        .{ plan, fdt, (a_op.box.gpuTensor() catch return -1), (b_op.box.gpuTensor() catch return -1), (lhs_u32.gpuTensor() catch return -1), (rhs_u32.gpuTensor() catch return -1), M, N, K, a_lay.ld, b_lay.ld, out_elems, meta },
    ) catch return -1;
    assignResult(res, out);
    return 0;
}

pub fn mlx_gather_qmm(
    res: *mlx_array,
    x: mlx_array,
    w: mlx_array,
    scales: mlx_array,
    biases: mlx_array,
    lhs_indices: mlx_array,
    rhs_indices: mlx_array,
    transpose_w: bool,
    group_size: mlx_optional_int,
    bits: mlx_optional_int,
    mode: ?[*:0]const u8,
    global_scale: mlx_array,
    sorted_indices: bool,
    s: mlx_stream,
) callconv(.c) c_int {
    if (mode) |m_ptr| {
        if (root.mlx_mxfp.Mode.parse(std.mem.span(m_ptr))) |fp_mode| {
            if (deviceBoxFromArr("gather_qmm", biases)) |bb| {
                if (bb.storage != .empty) return failErr("mlx_gather_qmm: Biases must be null for quantization mode");
            }
            return mxfpGatherQmm(res, x, w, scales, lhs_indices, rhs_indices, transpose_w, group_size, bits, fp_mode, global_scale, sorted_indices, s);
        }
    }
    if (deviceBoxFromArr("gather_qmm", global_scale)) |gs_box| {
        if (gs_box.storage != .empty) return failErr("mlx_gather_qmm: global_scale is unsupported");
    }
    const lhs_q_opt = optionalDeviceBox("gather_qmm", lhs_indices) catch return -1;
    const rhs_q_opt = optionalDeviceBox("gather_qmm", rhs_indices) catch return -1;
    const has_lhs_idx = lhs_q_opt != null;
    const has_rhs_idx = rhs_q_opt != null;
    const qd = quantAdmit(.{
        .op = .gather_qmm,
        .x = x,
        .w = w,
        .scales = scales,
        .biases = biases,
        .group_size = group_size,
        .bits = bits,
        .mode = mode,
        .transpose = transpose_w,
        .has_indices = has_lhs_idx or has_rhs_idx,
    }) orelse return -1;

    const xb_c = ensureContiguousBox(deviceBoxFromArr("gather_qmm", x).?) catch return -1;
    defer xb_c.release();
    const xb = castBox(xb_c, qd.out_dtype) catch return -1;
    defer xb.release();

    const wt = deviceBoxFromArr("gather_qmm", w).?.meta();
    const gi = gatherBroadcastIndices(lhs_q_opt, rhs_q_opt, xb.meta().shape[0 .. xb.meta().ndim - 2], wt.shape[0..1]) catch {
        return failErr("mlx_gather_qmm: indices must be integer and broadcast together");
    };
    defer gi.release();
    const out_dims = gatherOutDims(gi, qd.n_dim) orelse return failErr("mlx_gather_qmm: output ndim exceeds MAX_DIMS");
    if (gi.count > 0 and qd.n_len > 0 and qd.x_rows == 0) return failErr("mlx_gather_qmm: indices select rows of an empty x");

    if (!bf16KernelAdmits(qd.out_dtype) and gi.count > 0 and qd.n_len > 0) {
        var b_sel = mlx_array_new();
        defer _ = mlx_array_free(b_sel);
        if (gatherDequantizeSelected(qd, gi, w, scales, biases, &b_sel, s) != 0) return -1;
        const rows_sh = [_]c_int{ qd.x_rows_dim, 1, qd.k_dim };
        var a_rows = mlx_array_new();
        defer _ = mlx_array_free(a_rows);
        if (mlx_reshape(&a_rows, arrFromBox(xb), &rows_sh, rows_sh.len, s) != 0) return -1;
        return gatherMatmulRows(res, a_rows, b_sel, gi, s);
    }

    const wb = ensureContiguousBox(deviceBoxFromArr("gather_qmm", w).?) catch return -1;
    defer wb.release();
    const sb_c = ensureContiguousBox(deviceBoxFromArr("gather_qmm", scales).?) catch return -1;
    defer sb_c.release();
    const sb = castBox(sb_c, .bfloat16) catch return -1;
    defer sb.release();
    const bb_c = ensureContiguousBox(deviceBoxFromArr("gather_qmm", biases).?) catch return -1;
    defer bb_c.release();
    const bb = castBox(bb_c, .bfloat16) catch return -1;
    defer bb.release();

    // Route-class (#579): single route owner selects stock MLX 0.33.0's grouped
    // `affine_gather_qmm_rhs_nax` (NAX) / `affine_gather_qmm_rhs` (non-NAX) when stock's
    // sorted condition holds, or `affine_gather_qmv{,_fast}` (Metal 3.2, both NAX and non-NAX)
    // for all other transposed bf16 affine M==1 gather_qmm calls. Like stock MLX,
    // `sorted_indices=true` on `.rhs` trusts the flag (`gather_mm_offsets` binary-searches
    // `rhs_indices`), so unsorted, negative, or out-of-range indices follow stock behavior.
    if (gi.count > 0 and qd.n_len > 0) blk_route: {
        const b_i32 = std.math.cast(i32, gi.count) orelse break :blk_route;
        const fdt = stock_route.FloatDType.fromDType(qd.out_dtype) orelse break :blk_route;
        {
            const supports_nax = blk_nax: {
                const ac = activeContext() catch return -1;
                defer ac.release();
                break :blk_nax ac.ctx.dev.info.supportsNax();
            };
            const route = stock_route.routeGatherQmm(.{
                .mode = .affine,
                .dtype = fdt,
                .bits = @intCast(qd.bits),
                .group_size = @intCast(qd.group_size),
                .transpose = transpose_w,
                .m = xb.meta().shape[xb.meta().ndim - 2],
                .b = b_i32,
                .e = qd.e_dim,
                .n = qd.n_dim,
                .k = qd.k_dim,
                .sorted_indices = sorted_indices,
                .has_lhs_indices = has_lhs_idx,
                .has_rhs_indices = has_rhs_idx,
                .supports_nax = supports_nax,
            });
            switch (route) {
                .rhs => |plan| {
                    // quantized.cpp:2139-2150: broadcast x with rhs_indices when batch counts differ.
                    // Deliberate divergence from stock quantized.cpp:2766 (which passes pre-broadcast
                    // M = x.size()/K and leaves remaining rows unwritten): we compute all B rows and
                    // select bm from B/E — do not change this branch to reproduce stock's partial write.
                    const x_rc = if (qd.x_rows == gi.count) blk_x: {
                        xb.retain();
                        break :blk_x xb;
                    } else blk_x: {
                        var bcast_x: [ext.types.MAX_DIMS]c_int = @splat(0);
                        for (0..gi.ndim) |i| bcast_x[i] = @intCast(gi.shape[i]);
                        bcast_x[gi.ndim] = xb.meta().shape[xb.meta().ndim - 2];
                        bcast_x[gi.ndim + 1] = qd.k_dim;
                        var xv = mlx_array_new();
                        defer _ = mlx_array_free(xv);
                        if (mlx_broadcast_to(&xv, arrFromBox(xb), &bcast_x, gi.ndim + 2, s) != 0) return -1;
                        const xvb = deviceBoxFromArr("gather_qmm", xv) orelse return -1;
                        break :blk_x ensureContiguousBox(xvb) catch return -1;
                    };
                    defer x_rc.release();

                    const rhs_u32 = castBox(gi.rhs, .uint32) catch return -1;
                    defer rhs_u32.release();

                    const m_rows: i32 = b_i32;
                    const e_dim: i32 = qd.e_dim;
                    const offset_dims = [_]i32{e_dim};
                    const Runner = struct {
                        fn run(
                            ctx: *root.Context,
                            enc: *ext.Encoder,
                            outs: []const *ArrayBox,
                            pl: stock_route.RhsPlan,
                            xt: ext.Tensor,
                            wt_: ext.Tensor,
                            st: ext.Tensor,
                            bt: ext.Tensor,
                            idx: ext.Tensor,
                            m_r: i32,
                            n_d: i32,
                            k_d: i32,
                            e_d: i32,
                        ) ext.Error!void {
                            try stock_route.encodeGatherQmmRhs(
                                ctx,
                                enc,
                                pl,
                                xt,
                                wt_,
                                st,
                                bt,
                                idx,
                                outs[0].outputTensor(),
                                outs[1].outputTensor(),
                                m_r,
                                n_d,
                                k_d,
                                e_d,
                            );
                        }
                    };
                    const x_t = x_rc.gpuTensor() catch return -1;
                    const w_t = wb.gpuTensor() catch return -1;
                    const s_t = sb.gpuTensor() catch return -1;
                    const b_t = bb.gpuTensor() catch return -1;
                    const idx_t = rhs_u32.gpuTensor() catch return -1;
                    const outs = encodeOpAllocN(
                        2,
                        &.{ x_rc, wb, sb, bb, rhs_u32 },
                        .{
                            .{ .dims = &offset_dims, .dt = .int32 },
                            .{ .dims = out_dims[0 .. gi.ndim + 2], .dt = qd.out_dtype },
                        },
                        Runner.run,
                        .{ plan, x_t, w_t, s_t, b_t, idx_t, m_rows, qd.n_dim, qd.k_dim, e_dim },
                    ) catch return -1;
                    outs[0].release();
                    defer outs[1].release();
                    assignRetained(res, outs[1]);
                    return 0;
                },
                .qmv => |plan| {
                    const lhs_u32 = normalizeGatherIndexU32(gi.lhs, qd.x_rows_dim, s) catch return -1;
                    defer lhs_u32.release();
                    const rhs_u32 = normalizeGatherIndexU32(gi.rhs, qd.e_dim, s) catch return -1;
                    defer rhs_u32.release();

                    const m_dim = xb.meta().shape[xb.meta().ndim - 2];
                    const RunnerQmv = struct {
                        fn run(
                            ctx: *root.Context,
                            enc: *ext.Encoder,
                            outs: []const *ArrayBox,
                            pl: stock_route.GatherQmvPlan,
                            xt: ext.Tensor,
                            wt_: ext.Tensor,
                            st: ext.Tensor,
                            bt: ext.Tensor,
                            lt: ext.Tensor,
                            rt_idx: ext.Tensor,
                            xr: i32,
                            m_d: i32,
                            b_d: i32,
                            e_d: i32,
                            n_d: i32,
                            k_d: i32,
                        ) ext.Error!void {
                            try stock_route.encodeGatherQmv(
                                ctx,
                                enc,
                                pl,
                                xt,
                                wt_,
                                st,
                                bt,
                                lt,
                                rt_idx,
                                outs[0].outputTensor(),
                                xr,
                                m_d,
                                b_d,
                                e_d,
                                n_d,
                                k_d,
                            );
                        }
                    };
                    const x_t = xb.gpuTensor() catch return -1;
                    const w_t = wb.gpuTensor() catch return -1;
                    const s_t = sb.gpuTensor() catch return -1;
                    const b_t = bb.gpuTensor() catch return -1;
                    const l_t = lhs_u32.gpuTensor() catch return -1;
                    const r_t = rhs_u32.gpuTensor() catch return -1;
                    const out_qmv = encodeOpAlloc1(
                        &.{ xb, wb, sb, bb, lhs_u32, rhs_u32 },
                        .{ .dims = out_dims[0 .. gi.ndim + 2], .dt = qd.out_dtype },
                        RunnerQmv.run,
                        .{ plan, x_t, w_t, s_t, b_t, l_t, r_t, qd.x_rows_dim, m_dim, b_i32, qd.e_dim, qd.n_dim, qd.k_dim },
                    ) catch return -1;
                    defer out_qmv.release();
                    assignRetained(res, out_qmv);
                    return 0;
                },
                .legacy_fallback => {},
            }
        }
    }

    const out = QuantKernel.gatherQmm(qd, gi, xb, wb, sb, bb, .{ .dims = out_dims[0 .. gi.ndim + 2], .dt = qd.out_dtype }) catch return -1;
    defer out.release();
    assignRetained(res, out);
    return 0;
}

fn encodeConv1dDepthwise1d(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: stock_conv1d.Depthwise1dPlan,
    x_t: ext.Tensor,
    w_t: ext.Tensor,
    y_out: ext.Tensor,
) ext.Error!void {
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = plan.kernel_name.sliceZ(),
        .msl_source = root.metal_units.get(.kg_ops_conv_mlx).source,
        .math_mode = .mlx_stock,
    });
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x_t, 0);
    try enc.setTensorReadOnly(w_t, 1);
    try enc.setTensor(y_out, 2);
    if (plan.large) {
        try enc.setValue([3]i64, &plan.strides_i64, 3);
    } else {
        try enc.setValue([3]i32, &plan.strides_i32, 3);
    }
    try enc.setValue(i32, &plan.k_w, 4);
    try enc.setValue(i32, &plan.l_in, 5);
    try enc.setValue(i32, &plan.padding, 6);
    const flip = false;
    try enc.setValue(bool, &flip, 7);
    try enc.dispatchThreads(plan.grid, plan.group_dims);
}

fn encodeConv1dDepthwise2d(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: stock_conv1d.Depthwise2dPlan,
    x_t: ext.Tensor,
    w_t: ext.Tensor,
    y_out: ext.Tensor,
) ext.Error!void {
    const fc = plan.fnConstants();
    const pso = try ctx.pipelines.getOrCompileStaticFc(
        ctx.dev,
        .msl,
        root.metal_units.get(.kg_ops_conv_mlx).source,
        plan.kernel_name.sliceZ(),
        .mlx_stock,
        &fc,
    );
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x_t, 0);
    try enc.setTensorReadOnly(w_t, 1);
    try enc.setTensor(y_out, 2);
    try enc.setValue(stock_conv1d.MLXConvParams2, &plan.conv_params, 3);
    try enc.dispatchThreadgroups(plan.grid, plan.group_dims);
}

fn encodeConv1dImplicit2d(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: stock_conv1d.Implicit2dPlan,
    x_t: ext.Tensor,
    w_t: ext.Tensor,
    y_out: ext.Tensor,
) ext.Error!void {
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = plan.kernel_name.sliceZ(),
        .msl_source = root.metal_units.get(.kg_ops_steel_conv_mlx).source,
        .math_mode = .mlx_stock,
    });
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x_t, 0);
    try enc.setTensorReadOnly(w_t, 1);
    try enc.setTensor(y_out, 2);
    try enc.setValue(stock_conv1d.MLXConvParams2, &plan.conv_params, 3);
    try enc.setValue(stock_conv1d.ImplicitGemmConv2DParams, &plan.gemm_params, 4);
    try enc.dispatchThreadgroups(plan.grid, plan.group_dims);
}

fn encodeConv1dImplicit2dGeneral(
    ctx: *root.Context,
    enc: *ext.Encoder,
    plan: stock_conv1d.Implicit2dGeneralPlan,
    x_t: ext.Tensor,
    w_t: ext.Tensor,
    y_out: ext.Tensor,
) ext.Error!void {
    const fc = plan.fnConstants();
    const pso = try ctx.pipelines.getOrCompileStaticFc(
        ctx.dev,
        .msl,
        root.metal_units.get(.kg_ops_steel_conv_general_mlx).source,
        plan.kernel_name.sliceZ(),
        .mlx_stock,
        &fc,
    );
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x_t, 0);
    try enc.setTensorReadOnly(w_t, 1);
    try enc.setTensor(y_out, 2);
    try enc.setValue(stock_conv1d.MLXConvParams2, &plan.conv_params, 3);
    try enc.setValue(stock_conv1d.ImplicitGemmConv2DParams, &plan.gemm_params, 4);
    try enc.setValue(stock_conv1d.Conv2DGeneralJumpParams, &plan.jump_params, 5);
    try enc.setValue(stock_conv1d.Conv2DGeneralBaseInfo, &plan.base_h, 6);
    try enc.setValue(stock_conv1d.Conv2DGeneralBaseInfo, &plan.base_w, 7);
    try enc.dispatchThreadgroups(plan.grid, plan.group_dims);
}

fn encodeConv1dNaiveUnfold1(
    ctx: *root.Context,
    enc: *ext.Encoder,
    kernel_name: stock_conv1d.KernelName,
    params: stock_conv1d.MLXConvParams1,
    row_offset: i32,
    tile_rows: i32,
    kernel_elems: i32,
    x_t: ext.Tensor,
    unfolded_out: ext.Tensor,
) ext.Error!void {
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = kernel_name.sliceZ(),
        .msl_source = root.metal_units.get(.kg_ops_conv_mlx).source,
        .math_mode = .mlx_stock,
    });
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x_t, 0);
    try enc.setTensor(unfolded_out, 1);
    try enc.setValue(stock_conv1d.MLXConvParams1, &params, 2);
    try enc.setValue(i32, &row_offset, 3);
    const launch = stock_conv1d.unfoldGridAndGroup(params.C, kernel_elems, tile_rows);
    try enc.dispatchThreads(launch.grid, launch.group);
}

fn encodeConv1dNaiveUnfold2(
    ctx: *root.Context,
    enc: *ext.Encoder,
    kernel_name: stock_conv1d.KernelName,
    params: stock_conv1d.MLXConvParams2,
    row_offset: i32,
    tile_rows: i32,
    kernel_elems: i32,
    x_t: ext.Tensor,
    unfolded_out: ext.Tensor,
) ext.Error!void {
    const pso = try ctx.pipelines.getOrCompileBundle(ctx.dev, .{
        .fn_name_z = kernel_name.sliceZ(),
        .msl_source = root.metal_units.get(.kg_ops_conv_mlx).source,
        .math_mode = .mlx_stock,
    });
    enc.setPipeline(pso);
    try enc.setTensorReadOnly(x_t, 0);
    try enc.setTensor(unfolded_out, 1);
    try enc.setValue(stock_conv1d.MLXConvParams2, &params, 2);
    try enc.setValue(i32, &row_offset, 3);
    const launch = stock_conv1d.unfoldGridAndGroup(params.C, kernel_elems, tile_rows);
    try enc.dispatchThreads(launch.grid, launch.group);
}

fn conv1dPadLastAxisZeros(box: *ArrayBox, extra_c: i32, dt: ext.DType, s: mlx_stream) ext.Error!*ArrayBox {
    var zero_arr = mlx_array_new();
    defer _ = mlx_array_free(zero_arr);
    const empty_shape = [_]c_int{};
    if (mlx_zeros(&zero_arr, &empty_shape, 0, fromQsDType(dt), s) != 0) return ext.Error.CommandBufferExecutionFailed;
    const axes = [_]c_int{2};
    const lo = [_]c_int{0};
    const hi = [_]c_int{extra_c};
    var padded = mlx_array_new();
    defer _ = mlx_array_free(padded);
    if (mlx_pad(&padded, arrFromBox(box), &axes, 1, &lo, 1, &hi, 1, zero_arr, "constant", s) != 0) {
        return ext.Error.CommandBufferExecutionFailed;
    }
    const pbox = deviceBoxFromArr("conv1d", padded) orelse return ext.Error.CommandBufferExecutionFailed;
    return ensureContiguousBox(pbox);
}

fn conv1dRunSteelMatmul(
    a_box: *ArrayBox,
    b_box: *ArrayBox,
    dtype: stock_route.FloatDType,
    out_dims: []const i32,
    out_dt: ext.DType,
    m: i32,
    n: i32,
    k: i32,
    lda: i32,
    ldb: i32,
    ldd: ?i32,
    batch_stride_d: ?i64,
    batch: stock_route.BatchDims,
    batch_size: u32,
    force_regular_non_nax: bool,
) ext.Error!*ArrayBox {
    const dev = try matmulDevice();
    const route = stock_route.routeMatmul(.{
        .dtype = dtype,
        .m = m,
        .n = n,
        .k = k,
        .ldb = ldb,
        .batch_size_out = std.math.cast(i32, batch_size) orelse return ext.Error.InvalidShape,
        .batch_ndim = @intCast(batch.ndim),
        .transpose_a = false,
        .transpose_b = true,
        .supports_nax = dev.supports_nax,
        .arch_size = dev.arch_size,
        .allow_unit_mn = true,
        .force_regular_non_nax = force_regular_non_nax,
    });
    const args: stock_route.MatmulEncodeArgs = .{
        .batch = batch,
        .batch_size = batch_size,
        .m = m,
        .n = n,
        .k = k,
        .lda = lda,
        .ldb = ldb,
        .ldd = ldd,
        .batch_stride_d = batch_stride_d,
        .transpose_a = false,
        .transpose_b = true,
    };
    const a_t = try a_box.gpuTensor();
    const b_t = try b_box.gpuTensor();
    const spec: OutputSpec = .{ .dims = out_dims, .dt = out_dt };
    const inputs = [_]*ArrayBox{ a_box, b_box };
    const Runner = struct {
        fn run(
            ctx: *root.Context,
            enc: *ext.Encoder,
            outs: []const *ArrayBox,
            r: stock_route.MatmulRoute,
            x: ext.Tensor,
            y: ext.Tensor,
            ea: stock_route.MatmulEncodeArgs,
        ) ext.Error!void {
            const partials: ?ext.Tensor = if (outs.len == 2) outs[0].outputTensor() else null;
            return stock_route.encodeMatmul(ctx, enc, r, x, y, null, partials, outs[outs.len - 1].outputTensor(), ea);
        }
    };
    switch (route) {
        .splitk, .splitk_nax => |plan| {
            const partial_dims = [_]i32{plan.scratchElems() orelse return ext.Error.InvalidShape};
            const outs = try encodeOpAllocN(2, &inputs, .{ .{ .dims = &partial_dims, .dt = .float32 }, spec }, Runner.run, .{ route, a_t, b_t, args });
            outs[0].release();
            return outs[1];
        },
        .fused, .fused_nax, .thin_nax => return encodeOpAlloc1(&inputs, spec, Runner.run, .{ route, a_t, b_t, args }),
        .invalid => return ext.Error.InvalidShape,
    }
}

pub fn mlx_conv1d(
    res: *mlx_array,
    input: mlx_array,
    weight: mlx_array,
    stride: c_int,
    padding: c_int,
    dilation: c_int,
    groups: c_int,
    s: mlx_stream,
) callconv(.c) c_int {
    if (stride <= 0 or dilation <= 0 or groups <= 0) return failErr("mlx_conv1d: stride, dilation, and groups must be positive");
    const xb_raw = deviceBoxFromArr("conv1d", input) orelse return -1;
    const wb_raw = deviceBoxFromArr("conv1d", weight) orelse return -1;
    if (xb_raw.storage == .empty or wb_raw.storage == .empty) return -1;
    if (xb_raw.meta().ndim != 3 or wb_raw.meta().ndim != 3) return failErr("mlx_conv1d: input and weight must be 3-D");

    const dt = dtype_rules.promote(xb_raw.meta().dtype, wb_raw.meta().dtype);
    const fdt = stock_route.FloatDType.fromDType(dt) orelse return failErr("mlx_conv1d: only float32, float16, and bfloat16 are supported");

    const N: i64 = xb_raw.meta().shape[0];
    var L_in: i64 = xb_raw.meta().shape[1];
    const C_in: i64 = xb_raw.meta().shape[2];
    const C_out: i64 = wb_raw.meta().shape[0];
    const K_w: i64 = wb_raw.meta().shape[1];
    const g64: i64 = groups;
    if (N < 0 or L_in < 0 or C_in < 0 or C_out < 0 or K_w < 0) return failErr("mlx_conv1d: invalid input or weight shape");
    if (@rem(C_in, g64) != 0 or @rem(C_out, g64) != 0) return failErr("mlx_conv1d: C_in and C_out must be divisible by groups");
    if (wb_raw.meta().shape[2] != @divExact(C_in, g64)) return failErr("mlx_conv1d: weight shape[2] must equal C_in / groups");

    // Negative padding (`ops.cpp:4884-4920`): slice the input spatial window.
    var eff_pad: i64 = padding;
    var only_padding = false;
    var xb_sliced_opt: ?*ArrayBox = null;
    defer if (xb_sliced_opt) |b| b.release();
    if (padding < 0) {
        const start: i64 = -@as(i64, padding);
        const stop: i64 = @max(L_in + @as(i64, padding), 0);
        if (stop <= start) {
            only_padding = true;
            eff_pad = L_in + 2 * @as(i64, padding);
            if (eff_pad < 0) return failErr("mlx_conv1d: output length is negative");
            L_in = 0;
        } else {
            const st = [_]c_int{ 0, @intCast(start), 0 };
            const sp = [_]c_int{ @intCast(N), @intCast(stop), @intCast(C_in) };
            const str = [_]c_int{ 1, 1, 1 };
            var sliced = mlx_array_new();
            defer _ = mlx_array_free(sliced);
            if (mlx_slice(&sliced, input, &st, 3, &sp, 3, &str, 3, s) != 0) return -1;
            const sb = deviceBoxFromArr("conv1d", sliced) orelse return -1;
            sb.retain();
            xb_sliced_opt = sb;
            L_in = stop - start;
            eff_pad = 0;
        }
    }

    const eff_k: i64 = if (K_w == 0) 0 else @as(i64, dilation) * (K_w - 1) + 1;
    const total_pad: i64 = if (only_padding) eff_pad else 2 * eff_pad;
    const numer: i64 = L_in + total_pad - eff_k;
    if (numer < 0) return failErr("mlx_conv1d: output length is negative");
    const L_out: i64 = @divFloor(numer, stride) + 1;

    const out_dims = [_]i32{
        std.math.cast(i32, N) orelse return failErr("mlx_conv1d: N exceeds i32"),
        std.math.cast(i32, L_out) orelse return failErr("mlx_conv1d: L_out exceeds i32"),
        std.math.cast(i32, C_out) orelse return failErr("mlx_conv1d: C_out exceeds i32"),
    };
    const out_dims_c = [_]c_int{ out_dims[0], out_dims[1], out_dims[2] };

    // Empty output (`conv.cpp:1750`): return empty array of out_shape.
    if (N == 0 or L_out == 0 or C_out == 0) {
        const empty_out = allocOutputBox(&out_dims, dt) catch return -1;
        assignResult(res, empty_out);
        return 0;
    }

    // Empty input or weight, or negative padding consuming all input (`conv.cpp:1756`, `ops.cpp:4920`): zeros.
    if (only_padding or L_in == 0 or C_in == 0 or K_w == 0) {
        return mlx_zeros(res, &out_dims_c, 3, fromQsDType(dt), s);
    }

    const xb_src = xb_sliced_opt orelse xb_raw;
    const xb_cast = castBox(xb_src, dt) catch return -1;
    defer xb_cast.release();
    const xb = ensureContiguousBox(xb_cast) catch return -1;
    defer xb.release();

    const wb_cast = castBox(wb_raw, dt) catch return -1;
    defer wb_cast.release();
    const wb = ensureContiguousBox(wb_cast) catch return -1;
    defer wb.release();

    const in_strides = [3]i64{ L_in * C_in, C_in, 1 };
    const wt_strides = [3]i64{ K_w * @divExact(C_in, g64), @divExact(C_in, g64), 1 };
    const out_strides = [3]i64{ L_out * C_out, C_out, 1 };

    const route = stock_conv1d.routeConv1d(.{
        .dtype = fdt,
        .n = out_dims[0],
        .l_in = std.math.cast(i32, L_in) orelse return failErr("mlx_conv1d: L_in exceeds i32"),
        .c_in = std.math.cast(i32, C_in) orelse return failErr("mlx_conv1d: C_in exceeds i32"),
        .c_out = out_dims[2],
        .k_w = std.math.cast(i32, K_w) orelse return failErr("mlx_conv1d: K_w exceeds i32"),
        .l_out = out_dims[1],
        .stride = @intCast(stride),
        .padding = @intCast(eff_pad),
        .dilation = @intCast(dilation),
        .groups = @intCast(groups),
        .in_strides = in_strides,
        .wt_strides = wt_strides,
        .out_strides = out_strides,
        .in_elem_count = N * L_in * C_in,
        .out_elem_count = N * L_out * C_out,
    });

    const out: *ArrayBox = switch (route) {
        .depthwise_1d => |plan| blk: {
            const Runner = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, p: stock_conv1d.Depthwise1dPlan, xt: ext.Tensor, wt: ext.Tensor) ext.Error!void {
                    return encodeConv1dDepthwise1d(ctx, enc, p, xt, wt, outs[0].outputTensor());
                }
            };
            const xt = xb.gpuTensor() catch return -1;
            const wt = wb.gpuTensor() catch return -1;
            break :blk encodeOpAlloc1(&.{ xb, wb }, .{ .dims = &out_dims, .dt = dt }, Runner.run, .{ plan, xt, wt }) catch return -1;
        },
        .depthwise_2d => |plan| blk: {
            const Runner = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, p: stock_conv1d.Depthwise2dPlan, xt: ext.Tensor, wt: ext.Tensor) ext.Error!void {
                    return encodeConv1dDepthwise2d(ctx, enc, p, xt, wt, outs[0].outputTensor());
                }
            };
            const xt = xb.gpuTensor() catch return -1;
            const wt = wb.gpuTensor() catch return -1;
            break :blk encodeOpAlloc1(&.{ xb, wb }, .{ .dims = &out_dims, .dt = dt }, Runner.run, .{ plan, xt, wt }) catch return -1;
        },
        .implicit_2d => |plan| blk: {
            const Runner = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, p: stock_conv1d.Implicit2dPlan, xt: ext.Tensor, wt: ext.Tensor) ext.Error!void {
                    return encodeConv1dImplicit2d(ctx, enc, p, xt, wt, outs[0].outputTensor());
                }
            };
            const xt = xb.gpuTensor() catch return -1;
            const wt = wb.gpuTensor() catch return -1;
            break :blk encodeOpAlloc1(&.{ xb, wb }, .{ .dims = &out_dims, .dt = dt }, Runner.run, .{ plan, xt, wt }) catch return -1;
        },
        .pad_in_channels_2d => |plan| blk: {
            const xb_pad = conv1dPadLastAxisZeros(xb, plan.extra_c, dt, s) catch return -1;
            defer xb_pad.release();
            const wb_pad = conv1dPadLastAxisZeros(wb, plan.extra_c, dt, s) catch return -1;
            defer wb_pad.release();
            const Runner = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, p: stock_conv1d.Implicit2dPlan, xt: ext.Tensor, wt: ext.Tensor) ext.Error!void {
                    return encodeConv1dImplicit2d(ctx, enc, p, xt, wt, outs[0].outputTensor());
                }
            };
            const xt = xb_pad.gpuTensor() catch return -1;
            const wt = wb_pad.gpuTensor() catch return -1;
            break :blk encodeOpAlloc1(&.{ xb_pad, wb_pad }, .{ .dims = &out_dims, .dt = dt }, Runner.run, .{ plan.inner, xt, wt }) catch return -1;
        },
        .implicit_2d_general => |plan| blk: {
            const Runner = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, p: stock_conv1d.Implicit2dGeneralPlan, xt: ext.Tensor, wt: ext.Tensor) ext.Error!void {
                    return encodeConv1dImplicit2dGeneral(ctx, enc, p, xt, wt, outs[0].outputTensor());
                }
            };
            const xt = xb.gpuTensor() catch return -1;
            const wt = wb.gpuTensor() catch return -1;
            break :blk encodeOpAlloc1(&.{ xb, wb }, .{ .dims = &out_dims, .dt = dt }, Runner.run, .{ plan, xt, wt }) catch return -1;
        },
        .explicit_nd2 => |plan| blk: {
            const unfold_dims = [_]i32{ plan.implicit_m, plan.implicit_k };
            const RunnerUnfold = struct {
                fn run(
                    ctx: *root.Context,
                    enc: *ext.Encoder,
                    outs: []const *ArrayBox,
                    nm: stock_conv1d.KernelName,
                    p: stock_conv1d.MLXConvParams2,
                    rows: i32,
                    kw: i32,
                    xt: ext.Tensor,
                ) ext.Error!void {
                    return encodeConv1dNaiveUnfold2(ctx, enc, nm, p, 0, rows, kw, xt, outs[0].outputTensor());
                }
            };
            const xt = xb.gpuTensor() catch return -1;
            const in_unfolded = encodeOpAlloc1(
                &.{xb},
                .{ .dims = &unfold_dims, .dt = dt },
                RunnerUnfold.run,
                .{ plan.unfold_kernel, plan.conv_params, plan.implicit_m, plan.conv_params.wS[0], xt },
            ) catch return -1;
            defer in_unfolded.release();
            break :blk conv1dRunSteelMatmul(
                in_unfolded,
                wb,
                fdt,
                &out_dims,
                dt,
                plan.implicit_m,
                plan.implicit_n,
                plan.implicit_k,
                plan.implicit_k,
                plan.implicit_k,
                null,
                null,
                .one,
                1,
                false,
            ) catch return -1;
        },
        .explicit_nd1 => |plan| blk: {
            const unfold_dims = [_]i32{ plan.implicit_m, plan.implicit_k };
            const RunnerUnfold = struct {
                fn run(
                    ctx: *root.Context,
                    enc: *ext.Encoder,
                    outs: []const *ArrayBox,
                    nm: stock_conv1d.KernelName,
                    p: stock_conv1d.MLXConvParams1,
                    rows: i32,
                    kw: i32,
                    xt: ext.Tensor,
                ) ext.Error!void {
                    return encodeConv1dNaiveUnfold1(ctx, enc, nm, p, 0, rows, kw, xt, outs[0].outputTensor());
                }
            };
            const xt = xb.gpuTensor() catch return -1;
            const in_unfolded = encodeOpAlloc1(
                &.{xb},
                .{ .dims = &unfold_dims, .dt = dt },
                RunnerUnfold.run,
                .{ plan.unfold_kernel, plan.conv_params, plan.implicit_m, plan.conv_params.wS[0], xt },
            ) catch return -1;
            defer in_unfolded.release();
            break :blk conv1dRunSteelMatmul(
                in_unfolded,
                wb,
                fdt,
                &out_dims,
                dt,
                plan.implicit_m,
                plan.implicit_n,
                plan.implicit_k,
                plan.implicit_k,
                plan.implicit_k,
                null,
                null,
                .one,
                1,
                false,
            ) catch return -1;
        },
        .explicit_group_nd1 => |plan| blk: {
            var wt_swapped = mlx_array_new();
            defer _ = mlx_array_free(wt_swapped);
            if (mlx_swapaxes(&wt_swapped, arrFromBox(wb), 1, 2, s) != 0) return -1;
            const wt_t_raw = deviceBoxFromArr("conv1d", wt_swapped) orelse return -1;
            const wt_t = ensureContiguousBox(wt_t_raw) catch return -1;
            defer wt_t.release();

            const unfold_cols = std.math.mul(i32, plan.implicit_k, plan.groups) catch return failErr("mlx_conv1d: unfold width overflow");
            const unfold_dims = [_]i32{ plan.implicit_m, unfold_cols };
            const RunnerUnfold = struct {
                fn run(
                    ctx: *root.Context,
                    enc: *ext.Encoder,
                    outs: []const *ArrayBox,
                    nm: stock_conv1d.KernelName,
                    p: stock_conv1d.MLXConvParams1,
                    rows: i32,
                    kw: i32,
                    xt: ext.Tensor,
                ) ext.Error!void {
                    return encodeConv1dNaiveUnfold1(ctx, enc, nm, p, 0, rows, kw, xt, outs[0].outputTensor());
                }
            };
            const xt = xb.gpuTensor() catch return -1;
            const in_unfolded = encodeOpAlloc1(
                &.{xb},
                .{ .dims = &unfold_dims, .dt = dt },
                RunnerUnfold.run,
                .{ plan.unfold_kernel, plan.conv_params, plan.implicit_m, plan.conv_params.wS[0], xt },
            ) catch return -1;
            defer in_unfolded.release();

            var batch: stock_route.BatchDims = .one;
            batch.ndim = 1;
            batch.shape[0] = plan.groups;
            batch.a[0] = plan.implicit_k;
            batch.b[0] = @as(i64, plan.o_per_group) * @as(i64, plan.implicit_k);
            break :blk conv1dRunSteelMatmul(
                in_unfolded,
                wt_t,
                fdt,
                &out_dims,
                dt,
                plan.implicit_m,
                plan.o_per_group,
                plan.implicit_k,
                unfold_cols,
                plan.implicit_k,
                plan.o_per_group * plan.groups,
                plan.o_per_group,
                batch,
                @intCast(plan.groups),
                true,
            ) catch return -1;
        },
        .invalid => return failErr("mlx_conv1d: invalid convolution shape"),
    };
    assignResult(res, out);
    return 0;
}

// ── Fast NN Ops: RMSNorm, LayerNorm, RoPE, RoPE Dynamic, SDPA ───────────────

pub const StockNormPlan = struct {
    kernel: [:0]const u8,
    tg_size: u32,
};

fn stockRmsNormKernelName(dt: ext.DType, axis_size: u32) ext.Error![:0]const u8 {
    const looped = axis_size > 4096; // RMS_LOOPED_LIMIT
    return switch (dt) {
        .float32 => if (looped) "rms_loopedfloat32" else "rmsfloat32",
        .float16 => if (looped) "rms_loopedfloat16" else "rmsfloat16",
        .bfloat16 => if (looped) "rms_loopedbfloat16" else "rmsbfloat16",
        else => ext.Error.InvalidDType,
    };
}

/// Stock MLX 0.33.0 `mlx/backend/metal/normalization.cpp:58-80` (`RMSNorm::eval_gpu`).
pub fn chooseStockRmsNorm(dt: ext.DType, axis_size: u32, max_tg_threads: u32) ext.Error!StockNormPlan {
    const simd_size: u32 = 32;
    const n_reads: u32 = 4; // RMS_N_READS
    const looped_limit: u32 = 4096; // RMS_LOOPED_LIMIT
    if (axis_size == 0 or max_tg_threads < simd_size) return ext.Error.InvalidShape;
    const kernel = try stockRmsNormKernelName(dt, axis_size);
    const tg_size: u32 = if (axis_size <= looped_limit) blk: {
        const tg_needed = ceilDiv(axis_size, n_reads);
        const simds_needed = ceilDiv(tg_needed, simd_size);
        const tg = simd_size * simds_needed;
        if (tg > max_tg_threads) return ext.Error.InvalidShape;
        break :blk tg;
    } else max_tg_threads;
    return .{ .kernel = kernel, .tg_size = tg_size };
}

fn stockLayerNormKernelName(dt: ext.DType, axis_size: u32) ext.Error![:0]const u8 {
    const looped = axis_size > 6656;
    return switch (dt) {
        .float32 => if (looped) "layer_norm_loopedfloat32" else "layer_normfloat32",
        .float16 => if (looped) "layer_norm_loopedfloat16" else "layer_normfloat16",
        .bfloat16 => if (looped) "layer_norm_loopedbfloat16" else "layer_normbfloat16",
        else => ext.Error.InvalidDType,
    };
}

/// Stock MLX 0.33.0 `mlx/backend/metal/normalization.cpp:278-310` (`LayerNorm::eval_gpu`).
pub fn chooseStockLayerNorm(dt: ext.DType, axis_size: u32, max_tg_threads: u32) ext.Error!StockNormPlan {
    const simd_size: u32 = 32;
    const n_reads: u32 = 8;
    const looped_limit: u32 = 6656;
    if (axis_size == 0 or max_tg_threads < simd_size) return ext.Error.InvalidShape;
    const kernel = try stockLayerNormKernelName(dt, axis_size);
    const tg_size: u32 = if (axis_size <= looped_limit) blk: {
        const tg_needed = ceilDiv(axis_size, n_reads);
        const simds_needed = ceilDiv(tg_needed, simd_size);
        const tg = simd_size * simds_needed;
        if (tg > max_tg_threads) return ext.Error.InvalidShape;
        break :blk tg;
    } else max_tg_threads;
    return .{ .kernel = kernel, .tg_size = tg_size };
}

const PreparedNormParam = struct {
    box: *ArrayBox,
    stride: u32,
};

fn prepareStockNormParam(raw: *ArrayBox, dt: ext.DType) ext.Error!PreparedNormParam {
    const casted = try castBox(raw, dt);
    const s0 = casted.meta().strides[0];
    if (s0 >= 0 and s0 <= std.math.maxInt(u32)) {
        return .{ .box = casted, .stride = @intCast(s0) };
    }
    defer casted.release();
    const dense = try ensureContiguousBox(casted);
    return .{ .box = dense, .stride = 1 };
}

fn bindStockNormParam(enc: *ext.Encoder, tensor_opt: ?ext.Tensor, dt: ext.DType, comptime is_one: bool, slot: u32) ext.Error!void {
    if (tensor_opt) |t| {
        return enc.setTensorReadOnly(t, slot);
    }
    switch (dt) {
        .float32 => {
            const v: u32 = if (is_one) 0x3F80_0000 else 0;
            return enc.setValue(u32, &v, slot);
        },
        .float16 => {
            const v = [2]u16{ if (is_one) 0x3C00 else 0, 0 };
            return enc.setValue([2]u16, &v, slot);
        },
        .bfloat16 => {
            const v = [2]u16{ if (is_one) 0x3F80 else 0, 0 };
            return enc.setValue([2]u16, &v, slot);
        },
        else => return ext.Error.InvalidDType,
    }
}

pub fn mlx_fast_rms_norm(res: *mlx_array, x: mlx_array, weight: mlx_array, eps: f32, s: mlx_stream) callconv(.c) c_int {
    const xb_raw = (optionalDeviceBox("rms_norm", x) catch return -1) orelse return -1;
    // Stock MLX fast.cpp:60-89: x must have rank >= 1; optional weight must be 1-D with size x.shape[-1];
    // result_type(x, weight) must be floating; empty x returns empty output of promoted dtype (#318).
    if (xb_raw.meta().ndim == 0) return failErr("mlx_fast_rms_norm: x must have at least 1 dimension");
    const last_dim = xb_raw.meta().shape[xb_raw.meta().ndim - 1];
    const wb_raw = optionalDeviceBox("rms_norm", weight) catch return -1;
    if (wb_raw) |w| {
        if (w.meta().ndim != 1 or w.meta().shape[0] != last_dim) {
            return failErr("mlx_fast_rms_norm: weight must be 1-D with size x.shape[-1]");
        }
    }
    const dt = if (wb_raw) |w| dtype_rules.promote(xb_raw.meta().dtype, w.meta().dtype) else xb_raw.meta().dtype;
    if (!isFloatDType(dt)) return failErr("mlx_fast_rms_norm: unsupported non-floating dtype");
    if (xb_raw.meta().elemCount() == 0) {
        return mlx_astype(res, x, fromQsDType(dt), s);
    }
    const axis_size: u32 = std.math.cast(u32, last_dim) orelse return failErr("mlx_fast_rms_norm: axis_size exceeds u32");
    const xc = castBox(xb_raw, dt) catch return -1;
    defer xc.release();
    const xb = ensureContiguousBox(xc) catch return -1;
    defer xb.release();
    const wp: ?PreparedNormParam = if (wb_raw) |w_raw|
        (prepareStockNormParam(w_raw, dt) catch return -1)
    else
        null;
    defer if (wp) |p| p.box.release();
    const w_tensor: ?ext.Tensor = if (wp) |p| (p.box.gpuTensor() catch return -1) else null;
    const w_stride: u32 = if (wp) |p| p.stride else 0;
    const n_rows: usize = xb.meta().elemCount() / @as(usize, axis_size);
    const xt = xb.gpuTensor() catch return -1;

    const Runner = struct {
        fn run(
            ctx: *root.Context,
            enc: *ext.Encoder,
            outs: []const *ArrayBox,
            in_x: ext.Tensor,
            in_w: ?ext.Tensor,
            out_dt: ext.DType,
            e: f32,
            ax: u32,
            ws: u32,
            rows: usize,
        ) ext.Error!void {
            const kernel = try stockRmsNormKernelName(out_dt, ax);
            const pso = try ctx.pipelines.getOrCompileStaticFc(
                ctx.dev,
                .msl,
                root.metal_units.get(.kg_ops_rms_norm_mlx).source,
                kernel,
                .mlx_stock,
                &.none,
            );
            const plan = try chooseStockRmsNorm(out_dt, ax, pso.max_tg_threads);
            enc.setPipeline(pso);
            try bindStockNormParam(enc, in_w, out_dt, true, 1);
            try enc.setValue(f32, &e, 3);
            try enc.setValue(u32, &ax, 4);
            try enc.setValue(u32, &ws, 5);
            const yt = outs[0].outputTensor();
            const row_bytes = std.math.mul(usize, @as(usize, ax), out_dt.byteSize()) catch return ext.Error.InvalidShape;
            var row: usize = 0;
            while (row < rows) {
                const chunk = @min(rows - row, @as(usize, std.math.maxInt(u32)));
                const row_off = std.math.mul(usize, row, row_bytes) catch return ext.Error.InvalidShape;
                try enc.setTensorReadOnly(try in_x.advanceBytes(row_off), 0);
                try enc.setTensor(try yt.advanceBytes(row_off), 2);
                try enc.dispatchThreadgroups(.{ @intCast(chunk), 1, 1 }, .{ plan.tg_size, 1, 1 });
                row += chunk;
            }
        }
    };
    const out = if (wp) |p|
        encodeOpAlloc1(&.{ xb, p.box }, .{ .dims = xb.meta().shapeSlice(), .dt = dt }, Runner.run, .{ xt, w_tensor, dt, eps, axis_size, w_stride, n_rows }) catch return -1
    else
        encodeOpAlloc1(&.{xb}, .{ .dims = xb.meta().shapeSlice(), .dt = dt }, Runner.run, .{ xt, w_tensor, dt, eps, axis_size, w_stride, n_rows }) catch return -1;
    assignResult(res, out);
    return 0;
}

fn stockRopeKernelName(dt: ext.DType, single: bool, with_freqs: bool, large: bool) [:0]const u8 {
    if (single) {
        return if (with_freqs) switch (dt) {
            .float16 => "rope_single_freqs_float16",
            .bfloat16 => "rope_single_freqs_bfloat16",
            else => "rope_single_freqs_float32",
        } else switch (dt) {
            .float16 => "rope_single_float16",
            .bfloat16 => "rope_single_bfloat16",
            else => "rope_single_float32",
        };
    }
    if (large) {
        return if (with_freqs) switch (dt) {
            .float16 => "rope_freqs_large_float16",
            .bfloat16 => "rope_freqs_large_bfloat16",
            else => "rope_freqs_large_float32",
        } else switch (dt) {
            .float16 => "rope_large_float16",
            .bfloat16 => "rope_large_bfloat16",
            else => "rope_large_float32",
        };
    }
    return if (with_freqs) switch (dt) {
        .float16 => "rope_freqs_float16",
        .bfloat16 => "rope_freqs_bfloat16",
        else => "rope_freqs_float32",
    } else switch (dt) {
        .float16 => "rope_float16",
        .bfloat16 => "rope_bfloat16",
        else => "rope_float32",
    };
}

fn runRopeImpl(
    res: *mlx_array,
    x: mlx_array,
    dims: c_int,
    traditional: bool,
    base: mlx_optional_float,
    scale: f32,
    static_offset: c_int,
    dyn_offset_opt: ?mlx_array,
    freqs: mlx_array,
) c_int {
    const xb_raw = deviceBoxFromArr("runRopeImpl", x) orelse return -1;
    if (xb_raw.storage == .empty or xb_raw.meta().ndim < 2 or dims <= 0 or @rem(dims, 2) != 0) return -1;
    const work_dt: ext.DType = switch (xb_raw.meta().dtype) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        else => .float32,
    };
    const xb = castBox(xb_raw, work_dt) catch return -1;
    defer xb.release();

    const nd = xb.meta().ndim;
    const B: u32 = if (nd >= 3) @intCast(xb.meta().shape[0]) else 1;
    var N: u32 = 1;
    if (nd > 3) {
        for (1..(nd - 2)) |i| N *= @intCast(xb.meta().shape[i]);
    }
    const T: u32 = @intCast(xb.meta().shape[nd - 2]);
    const D: u32 = @intCast(xb.meta().shape[nd - 1]);
    if (@as(u32, @intCast(dims)) > D) return -1;

    const fb_raw = optionalDeviceBox("rope", freqs) catch return -1;
    const has_freqs = (fb_raw != null);
    var fb_f32: ?*ArrayBox = null;
    defer if (fb_f32) |f| f.release();
    if (fb_raw) |fb| {
        // Stock MLX fast.cpp:527-532: freqs must be 1-D with exact size dims / 2 (#397).
        if (fb.meta().ndim != 1 or fb.meta().shape[0] != @divExact(dims, 2)) {
            return failErr("mlx_fast_rope: freqs must be 1-D with size dims/2");
        }
        fb_f32 = castBox(fb, .float32) catch return -1;
    }

    var off_i32: ?*ArrayBox = null;
    defer if (off_i32) |o| o.release();
    if (dyn_offset_opt) |da| {
        const ob = (optionalDeviceBox("rope", da) catch return -1) orelse return -1;
        // Stock MLX fast.cpp:486-502: offset must be an integer scalar or 1-D vector of length 1 or B.
        if (ob.meta().ndim > 1 or !integerIndex(ob)) {
            return failErr("mlx_fast_rope_dynamic: offset must be an integer scalar or 1-D vector");
        }
        const off_n = ob.meta().elemCount();
        if (off_n != 1 and off_n != B) {
            return failErr("mlx_fast_rope_dynamic: offset must have 1 or B elements");
        }
        const oc = castBox(ob, .int32) catch return -1;
        defer oc.release();
        off_i32 = ensureContiguousBox(oc) catch return -1;
    }

    const rope_spec: OutputSpec = .{ .dims = xb.meta().shapeSlice(), .dt = work_dt };
    if (xb.meta().elemCount() == 0) {
        const out_empty = allocOutputBox(rope_spec.dims, rope_spec.dt) catch return -1;
        assignResult(res, out_empty);
        return 0;
    }

    // Stock MLX 0.33.0 `RoPE::eval_gpu` (`rope.cpp:36-171`).
    const mat_size: i64 = @as(i64, T) * @as(i64, D);
    const large: bool = blk_lg: {
        if (xb.meta().elemCount() > std.math.maxInt(i32)) break :blk_lg true;
        var max_off: i128 = 0;
        var min_off: i128 = 0;
        for (0..nd) |i| {
            const dim_i: i128 = xb.meta().shape[i];
            if (dim_i <= 1) continue;
            const delta = (dim_i - 1) * @as(i128, xb.meta().strides[i]);
            if (delta >= 0) max_off += delta else min_off += delta;
        }
        break :blk_lg max_off > std.math.maxInt(i32) or min_off < std.math.minInt(i32);
    };
    var dispatch_ndim: u32 = nd;
    while (dispatch_ndim > 3 and xb.meta().shape[nd - dispatch_ndim] == 1) {
        dispatch_ndim -= 1;
    }

    const out_strides: [3]i64 = .{ mat_size, @intCast(D), 1 };
    var strides: [3]i64 = out_strides;
    var hs_transpose: bool = false;
    var src_owned: ?*ArrayBox = null;
    defer if (src_owned) |so| so.release();
    var prealloc_out: ?*ArrayBox = null;
    defer if (prealloc_out) |po| po.release();

    const src_box: *ArrayBox = if (@as(u32, @intCast(dims)) < D) blk_p: {
        // Partial RoPE: copy input to output so [dims..D) stay intact, then rotate [0..dims) from a read-only source.
        const sc = ensureContiguousBox(xb) catch return -1;
        src_owned = sc;
        prealloc_out = copyBoxContiguous(sc) catch return -1;
        break :blk_p sc;
    } else if (xb.meta().isRowContiguous()) blk_c: {
        break :blk_c xb;
    } else if (dispatch_ndim == 3 or nd == 2) blk_3d: {
        strides = if (nd == 2)
            .{ mat_size, xb.meta().strides[0], xb.meta().strides[1] }
        else
            .{ xb.meta().strides[nd - 3], xb.meta().strides[nd - 2], xb.meta().strides[nd - 1] };
        break :blk_3d xb;
    } else if (nd == 4 and
        xb.meta().strides[0] == @as(i64, T) * @as(i64, N) * @as(i64, D) and
        xb.meta().strides[1] == @as(i64, D) and
        xb.meta().strides[2] == @as(i64, N) * @as(i64, D))
    blk_hst: {
        hs_transpose = true;
        strides = .{ xb.meta().strides[1], xb.meta().strides[2], xb.meta().strides[3] };
        break :blk_hst xb;
    } else blk_gen: {
        const sc = copyBoxContiguous(xb) catch return -1;
        src_owned = sc;
        break :blk_gen sc;
    };

    const single: bool = !large and xb.meta().isRowContiguous() and T == 1 and
        (off_i32 == null or off_i32.?.meta().elemCount() == 1);
    const fn_name = stockRopeKernelName(work_dt, single, has_freqs, large);
    var fc: root.FnConstants = .{};
    fc.putBool(1, true) catch unreachable; // forward = true
    fc.putBool(2, traditional) catch unreachable;
    if (!single) fc.putBool(3, hs_transpose) catch unreachable;

    const base_f: f32 = if (base.has_value) base.value else 10000.0;
    const log2_base: f32 = @log2(base_f);
    const off_stride: i64 = if (off_i32) |ob| (if (ob.meta().ndim > 0 and ob.meta().elemCount() > 1) ob.meta().strides[0] else 0) else 0;
    const freq_stride: i64 = if (fb_f32) |fb| fb.meta().strides[0] else 0;
    const half_dims: u32 = @intCast(@divExact(dims, 2));
    const n_head_i32: i32 = @intCast(N);
    const static_off_i32: i32 = @intCast(static_offset);

    const xt = src_box.gpuTensor() catch |e| return failErr(@errorName(e));
    const off_t_opt: ?ext.Tensor = if (off_i32) |o| (o.gpuTensor() catch |e| return failErr(@errorName(e))) else null;
    const freq_t_opt: ?ext.Tensor = if (fb_f32) |f| (f.gpuTensor() catch |e| return failErr(@errorName(e))) else null;

    const RopeDispatch = struct {
        fn_name: [:0]const u8,
        fc: root.FnConstants,
        single: bool,
        scale: f32,
        log2_base: f32,
        static_off: i32,
        strides: [3]i64,
        out_strides: [3]i64,
        off_stride: i64,
        freq_stride: i64,
        n_head: i32,
        half_dims: u32,
        B: u32,
        N: u32,
        T: u32,
        xt: ext.Tensor,
        off_t: ?ext.Tensor,
        freq_t: ?ext.Tensor,

        fn runAlloc(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, d: @This()) ext.Error!void {
            return runWithOut(ctx, enc, outs[0].outputTensor(), d);
        }

        fn runPrealloc(ctx: *root.Context, enc: *ext.Encoder, out_t: ext.Tensor, d: @This()) ext.Error!void {
            return runWithOut(ctx, enc, out_t, d);
        }

        fn runWithOut(ctx: *root.Context, enc: *ext.Encoder, out_t: ext.Tensor, d: @This()) ext.Error!void {
            const pso = try ctx.pipelines.getOrCompileStaticFc(
                ctx.dev,
                .msl,
                root.metal_units.get(.kg_ops_rope_mlx).source,
                d.fn_name,
                .mlx_stock,
                &d.fc,
            );
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(d.xt, 0);
            try enc.setTensor(out_t, 1);
            if (d.off_t) |ot| {
                try enc.setTensorReadOnly(ot, 2);
            } else {
                try enc.setValue(i32, &d.static_off, 2);
            }
            try enc.setValue(f32, &d.scale, 3);
            if (d.freq_t) |ft| {
                try enc.setTensorReadOnly(ft, 10);
                try enc.setValue(i64, &d.freq_stride, 11);
            } else {
                try enc.setValue(f32, &d.log2_base, 10);
            }
            if (d.single) {
                try enc.setValue(i64, &d.out_strides[0], 4);
                const gx = d.half_dims;
                const gy = d.B * d.N;
                const tg_x: u32 = @min(gx, 64);
                const tg_y: u32 = @min(gy, @max(1, 256 / tg_x));
                try enc.dispatchThreads(.{ gx, gy, 1 }, .{ tg_x, tg_y, 1 });
            } else {
                try enc.setValue([3]i64, &d.strides, 4);
                try enc.setValue([3]i64, &d.out_strides, 5);
                try enc.setValue(i64, &d.off_stride, 6);
                try enc.setValue(i32, &d.n_head, 7);
                const gx = d.half_dims;
                const gy = d.T;
                const gz = d.B * ceilDiv(d.N, 4);
                const tg_x: u32 = @min(gx, 64);
                const tg_y: u32 = @min(gy, @max(1, 256 / tg_x));
                try enc.dispatchThreads(.{ gx, gy, gz }, .{ tg_x, tg_y, 1 });
            }
        }
    };

    const disp: RopeDispatch = .{
        .fn_name = fn_name,
        .fc = fc,
        .single = single,
        .scale = scale,
        .log2_base = log2_base,
        .static_off = static_off_i32,
        .strides = strides,
        .out_strides = out_strides,
        .off_stride = off_stride,
        .freq_stride = freq_stride,
        .n_head = n_head_i32,
        .half_dims = half_dims,
        .B = B,
        .N = N,
        .T = T,
        .xt = xt,
        .off_t = off_t_opt,
        .freq_t = freq_t_opt,
    };

    var ins_buf: [3]*ArrayBox = undefined;
    var n_ins: usize = 0;
    ins_buf[n_ins] = src_box;
    n_ins += 1;
    if (fb_f32) |f| {
        ins_buf[n_ins] = f;
        n_ins += 1;
    }
    if (off_i32) |o| {
        ins_buf[n_ins] = o;
        n_ins += 1;
    }

    const out: *ArrayBox = if (prealloc_out) |po| blk_po: {
        encodeOp(ins_buf[0..n_ins], &.{po}, RopeDispatch.runPrealloc, .{ po.outputTensor(), disp }) catch return -1;
        prealloc_out = null;
        break :blk_po po;
    } else encodeOpAlloc1(ins_buf[0..n_ins], rope_spec, RopeDispatch.runAlloc, .{disp}) catch return -1;
    defer out.release();

    if (work_dt != xb_raw.meta().dtype) {
        const casted = castBox(out, xb_raw.meta().dtype) catch return -1;
        assignResult(res, casted);
        return 0;
    }
    assignRetained(res, out);
    return 0;
}

pub fn mlx_fast_rope(
    res: *mlx_array,
    x: mlx_array,
    dims: c_int,
    traditional: bool,
    base: mlx_optional_float,
    scale: f32,
    offset: c_int,
    freqs: mlx_array,
    _: mlx_stream,
) callconv(.c) c_int {
    return runRopeImpl(res, x, dims, traditional, base, scale, offset, null, freqs);
}

pub fn mlx_fast_rope_dynamic(
    res: *mlx_array,
    x: mlx_array,
    dims: c_int,
    traditional: bool,
    base: mlx_optional_float,
    scale: f32,
    offset: mlx_array,
    freqs: mlx_array,
    _: mlx_stream,
) callconv(.c) c_int {
    return runRopeImpl(res, x, dims, traditional, base, scale, 0, offset, freqs);
}

fn makeSdpaScalarArray(dt: ext.DType, value: f32) mlx_array {
    const empty_shape = [_]c_int{};
    return switch (dt) {
        .bfloat16 => blk: {
            const bits: u16 = ext.types.f32ToBf16(value);
            break :blk mlx_array_new_data(@ptrCast(&bits), &empty_shape, 0, .bfloat16);
        },
        .float16 => blk: {
            const bits: u16 = @bitCast(@as(f16, @floatCast(value)));
            break :blk mlx_array_new_data(@ptrCast(&bits), &empty_shape, 0, .float16);
        },
        .float32 => mlx_array_new_data(@ptrCast(&value), &empty_shape, 0, .float32),
        else => mlx_array_new(),
    };
}

fn makeSdpaFiniteMinArray(dt: ext.DType) mlx_array {
    const empty_shape = [_]c_int{};
    return switch (dt) {
        .bfloat16 => blk: {
            const bits: u16 = 0xFF7F;
            break :blk mlx_array_new_data(@ptrCast(&bits), &empty_shape, 0, .bfloat16);
        },
        .float16 => blk: {
            const bits: u16 = 0xFBFF;
            break :blk mlx_array_new_data(@ptrCast(&bits), &empty_shape, 0, .float16);
        },
        .float32 => blk: {
            const v: f32 = -std.math.floatMax(f32);
            break :blk mlx_array_new_data(@ptrCast(&v), &empty_shape, 0, .float32);
        },
        else => mlx_array_new(),
    };
}

/// Exact Stock MLX unfused SDPA fallback (`mlx/fast.cpp:835-926`) across `bfloat16`, `float16`,
/// and `float32`:
/// `q_scaled = dt(scale) * q -> scores = q_scaled @ k^T -> causal/window/array mask ->
///  optional sinks concat -> softmax(precise=true) -> slice sinks -> @ v`.
fn runUnfusedSdpaMlx(
    res: *mlx_array,
    qb: *ArrayBox,
    kb: *ArrayBox,
    vb: *ArrayBox,
    scale: f32,
    is_causal: bool,
    window_size: c_int,
    mask_box_opt: ?*ArrayBox,
    sinks_box_opt: ?*ArrayBox,
) c_int {
    const s = mlx_default_gpu_stream_new();
    const dt = qb.meta().dtype;
    const B: c_int = @intCast(qb.meta().shape[0]);
    const HQ: c_int = @intCast(qb.meta().shape[1]);
    const SQ: c_int = @intCast(qb.meta().shape[2]);
    const D: c_int = @intCast(qb.meta().shape[3]);
    const HKV: c_int = @intCast(kb.meta().shape[1]);
    const SK: c_int = @intCast(kb.meta().shape[2]);
    const n_repeats: c_int = @divExact(HQ, HKV);

    const scale_arr = makeSdpaScalarArray(dt, scale);
    if (scale_arr.ctx == null) return failErr("mlx_fast_sdpa: failed to allocate unfused scale scalar");
    defer _ = mlx_array_free(scale_arr);

    var q_work = mlx_array_new();
    defer _ = mlx_array_free(q_work);
    if (mlx_multiply(&q_work, scale_arr, arrFromBox(qb), s) != 0) return failErr("mlx_fast_sdpa: unfused query scaling failed");

    var k_work = mlx_array_new();
    defer _ = mlx_array_free(k_work);
    var v_work = mlx_array_new();
    defer _ = mlx_array_free(v_work);
    if (n_repeats > 1) {
        const q_5d = [_]c_int{ B, HKV, n_repeats, SQ, D };
        var q_unflat = mlx_array_new();
        defer _ = mlx_array_free(q_unflat);
        if (mlx_reshape(&q_unflat, q_work, &q_5d, 5, s) != 0) return failErr("mlx_fast_sdpa: unfused query reshape failed");
        if (mlx_array_set(&q_work, q_unflat) != 0) return failErr("mlx_fast_sdpa: unfused query assign failed");
        if (mlx_expand_dims(&k_work, arrFromBox(kb), 2, s) != 0) return failErr("mlx_fast_sdpa: unfused key expand_dims failed");
        if (mlx_expand_dims(&v_work, arrFromBox(vb), 2, s) != 0) return failErr("mlx_fast_sdpa: unfused value expand_dims failed");
    } else {
        if (mlx_array_set(&k_work, arrFromBox(kb)) != 0) return failErr("mlx_fast_sdpa: unfused key assign failed");
        if (mlx_array_set(&v_work, arrFromBox(vb)) != 0) return failErr("mlx_fast_sdpa: unfused value assign failed");
    }

    var k_t = mlx_array_new();
    defer _ = mlx_array_free(k_t);
    if (mlx_swapaxes(&k_t, k_work, -1, -2, s) != 0) return failErr("mlx_fast_sdpa: unfused key transpose failed");

    var scores = mlx_array_new();
    defer _ = mlx_array_free(scores);
    if (mlx_matmul(&scores, q_work, k_t, s) != 0) return failErr("mlx_fast_sdpa: unfused Q@K^T matmul failed");

    const has_built_mask = is_causal or (window_size > 0);
    if (has_built_mask or mask_box_opt != null) {
        var mask_arr = mlx_array_new();
        defer _ = mlx_array_free(mask_arr);
        var mask_is_bool: bool = false;
        var mask_ndim: usize = 0;
        var mask_dim_m3: c_int = 1;

        if (has_built_mask) {
            const offset_i64: i64 = @as(i64, SK) - @as(i64, SQ);
            var q_idx_1d = mlx_array_new();
            defer _ = mlx_array_free(q_idx_1d);
            if (mlx_arange(&q_idx_1d, @floatFromInt(offset_i64), @floatFromInt(offset_i64 + @as(i64, SQ)), 1.0, .int32, s) != 0) return -1;

            var k_idx_1d = mlx_array_new();
            defer _ = mlx_array_free(k_idx_1d);
            if (mlx_arange(&k_idx_1d, 0.0, @floatFromInt(SK), 1.0, .int32, s) != 0) return -1;

            var q_idx = mlx_array_new();
            defer _ = mlx_array_free(q_idx);
            if (mlx_expand_dims(&q_idx, q_idx_1d, 1, s) != 0) return -1;

            var k_idx = mlx_array_new();
            defer _ = mlx_array_free(k_idx);
            if (mlx_expand_dims(&k_idx, k_idx_1d, 0, s) != 0) return -1;

            if (window_size > 0) {
                var diff_idx = mlx_array_new();
                defer _ = mlx_array_free(diff_idx);
                if (mlx_subtract(&diff_idx, q_idx, k_idx, s) != 0) return -1;
                var dist_idx = mlx_array_new();
                defer _ = mlx_array_free(dist_idx);
                if (mlx_abs(&dist_idx, diff_idx, s) != 0) return -1;
                const empty_shape = [_]c_int{};
                const win_i32: i32 = @intCast(window_size);
                const win_arr = mlx_array_new_data(@ptrCast(&win_i32), &empty_shape, 0, .int32);
                if (win_arr.ctx == null) return -1;
                defer _ = mlx_array_free(win_arr);
                if (mlx_less(&mask_arr, dist_idx, win_arr, s) != 0) return -1;
                if (is_causal) {
                    var causal_m = mlx_array_new();
                    defer _ = mlx_array_free(causal_m);
                    if (mlx_greater_equal(&causal_m, q_idx, k_idx, s) != 0) return -1;
                    var both_m = mlx_array_new();
                    defer _ = mlx_array_free(both_m);
                    if (mlx_logical_and(&both_m, mask_arr, causal_m, s) != 0) return -1;
                    if (mlx_array_set(&mask_arr, both_m) != 0) return -1;
                }
            } else {
                if (mlx_greater_equal(&mask_arr, q_idx, k_idx, s) != 0) return -1;
            }
            mask_is_bool = true;
            mask_ndim = 2;

            if (mask_box_opt) |mb| {
                const m_typed: *ArrayBox = if (mb.meta().dtype == .bool_ or mb.meta().dtype == dt) blk_mt: {
                    mb.retain();
                    break :blk_mt mb;
                } else (castBox(mb, dt) catch return -1);
                defer m_typed.release();
                var combined = mlx_array_new();
                defer _ = mlx_array_free(combined);
                if (m_typed.meta().dtype == .bool_) {
                    if (mlx_logical_and(&combined, mask_arr, arrFromBox(m_typed), s) != 0) return -1;
                    mask_is_bool = true;
                } else {
                    const min_arr = makeSdpaFiniteMinArray(dt);
                    if (min_arr.ctx == null) return failErr("mlx_fast_sdpa: unfused finite_min allocation failed");
                    defer _ = mlx_array_free(min_arr);
                    if (mlx_where(&combined, mask_arr, arrFromBox(m_typed), min_arr, s) != 0) return -1;
                    mask_is_bool = false;
                }
                if (mlx_array_set(&mask_arr, combined) != 0) return -1;
                mask_ndim = @max(@as(usize, 2), m_typed.meta().ndim);
                if (m_typed.meta().ndim >= 3) {
                    mask_dim_m3 = @intCast(m_typed.meta().shape[m_typed.meta().ndim - 3]);
                }
            }
        } else if (mask_box_opt) |mb| {
            const m_typed: *ArrayBox = if (mb.meta().dtype == .bool_ or mb.meta().dtype == dt) blk_mt2: {
                mb.retain();
                break :blk_mt2 mb;
            } else (castBox(mb, dt) catch return -1);
            defer m_typed.release();
            if (mlx_array_set(&mask_arr, arrFromBox(m_typed)) != 0) return -1;
            mask_is_bool = (m_typed.meta().dtype == .bool_);
            mask_ndim = m_typed.meta().ndim;
            if (mask_ndim >= 3) {
                mask_dim_m3 = @intCast(m_typed.meta().shape[mask_ndim - 3]);
            }
        }

        var mask_work = mlx_array_new();
        defer _ = mlx_array_free(mask_work);
        if (n_repeats > 1 and mask_ndim >= 3) {
            if (mask_dim_m3 == 1) {
                if (mlx_expand_dims(&mask_work, mask_arr, @as(c_int, @intCast(mask_ndim)) - 3, s) != 0) return -1;
            } else if (mask_ndim == 4) {
                const mb_dim0: c_int = if (mask_box_opt) |mb| (if (mb.meta().ndim == 4) @intCast(mb.meta().shape[0]) else 1) else 1;
                const mb_dim2: c_int = if (mask_box_opt) |mb| (if (mb.meta().ndim >= 2) @intCast(mb.meta().shape[mb.meta().ndim - 2]) else SQ) else SQ;
                const mb_dim3: c_int = if (mask_box_opt) |mb| (if (mb.meta().ndim >= 1) @intCast(mb.meta().shape[mb.meta().ndim - 1]) else SK) else SK;
                const m_5d = [_]c_int{ mb_dim0, HKV, n_repeats, mb_dim2, mb_dim3 };
                if (mlx_reshape(&mask_work, mask_arr, &m_5d, 5, s) != 0) return -1;
            } else {
                const mb_dim2: c_int = if (mask_box_opt) |mb| (if (mb.meta().ndim >= 2) @intCast(mb.meta().shape[mb.meta().ndim - 2]) else SQ) else SQ;
                const mb_dim3: c_int = if (mask_box_opt) |mb| (if (mb.meta().ndim >= 1) @intCast(mb.meta().shape[mb.meta().ndim - 1]) else SK) else SK;
                const m_4d = [_]c_int{ HKV, n_repeats, mb_dim2, mb_dim3 };
                if (mlx_reshape(&mask_work, mask_arr, &m_4d, 4, s) != 0) return -1;
            }
        } else {
            if (mlx_array_set(&mask_work, mask_arr) != 0) return -1;
        }

        var masked = mlx_array_new();
        defer _ = mlx_array_free(masked);
        if (mask_is_bool) {
            const min_arr = makeSdpaFiniteMinArray(dt);
            if (min_arr.ctx == null) return failErr("mlx_fast_sdpa: unfused mask finite_min allocation failed");
            defer _ = mlx_array_free(min_arr);
            if (mlx_where(&masked, mask_work, scores, min_arr, s) != 0) return failErr("mlx_fast_sdpa: unfused bool mask where failed");
        } else {
            if (mlx_add(&masked, scores, mask_work, s) != 0) return failErr("mlx_fast_sdpa: unfused additive mask add failed");
        }
        if (mlx_array_set(&scores, masked) != 0) return failErr("mlx_fast_sdpa: unfused masked assign failed");
    }

    if (sinks_box_opt) |sb| {
        const sb_cast = castBox(sb, dt) catch return -1;
        defer sb_cast.release();
        var sinks_rs = mlx_array_new();
        defer _ = mlx_array_free(sinks_rs);
        var sinks_bc = mlx_array_new();
        defer _ = mlx_array_free(sinks_bc);
        if (n_repeats > 1) {
            const s_5d = [_]c_int{ 1, HKV, n_repeats, 1, 1 };
            const bc_5d = [_]c_int{ B, HKV, n_repeats, SQ, 1 };
            if (mlx_reshape(&sinks_rs, arrFromBox(sb_cast), &s_5d, 5, s) != 0) return -1;
            if (mlx_broadcast_to(&sinks_bc, sinks_rs, &bc_5d, 5, s) != 0) return -1;
        } else {
            const s_4d = [_]c_int{ 1, HQ, 1, 1 };
            const bc_4d = [_]c_int{ B, HQ, SQ, 1 };
            if (mlx_reshape(&sinks_rs, arrFromBox(sb_cast), &s_4d, 4, s) != 0) return -1;
            if (mlx_broadcast_to(&sinks_bc, sinks_rs, &bc_4d, 4, s) != 0) return -1;
        }
        const cat_arrs = [_]mlx_array{ sinks_bc, scores };
        const cat_vec = mlx_vector_array_new_data(&cat_arrs, 2);
        defer _ = mlx_vector_array_free(cat_vec);
        var cat_scores = mlx_array_new();
        defer _ = mlx_array_free(cat_scores);
        if (mlx_concatenate_axis(&cat_scores, cat_vec, -1, s) != 0) return -1;
        if (mlx_array_set(&scores, cat_scores) != 0) return -1;
    }

    var probs = mlx_array_new();
    defer _ = mlx_array_free(probs);
    if (mlx_softmax_axis(&probs, scores, -1, true, s) != 0) return failErr("mlx_fast_sdpa: unfused softmax failed");

    if (sinks_box_opt != null) {
        var sliced = mlx_array_new();
        defer _ = mlx_array_free(sliced);
        if (n_repeats > 1) {
            const start = [_]c_int{ 0, 0, 0, 0, 1 };
            const stop = [_]c_int{ B, HKV, n_repeats, SQ, SK + 1 };
            const strides = [_]c_int{ 1, 1, 1, 1, 1 };
            if (mlx_slice(&sliced, probs, &start, 5, &stop, 5, &strides, 5, s) != 0) return -1;
        } else {
            const start = [_]c_int{ 0, 0, 0, 1 };
            const stop = [_]c_int{ B, HQ, SQ, SK + 1 };
            const strides = [_]c_int{ 1, 1, 1, 1 };
            if (mlx_slice(&sliced, probs, &start, 4, &stop, 4, &strides, 4, s) != 0) return -1;
        }
        if (mlx_array_set(&probs, sliced) != 0) return -1;
    }

    var out_arr = mlx_array_new();
    defer _ = mlx_array_free(out_arr);
    if (mlx_matmul(&out_arr, probs, v_work, s) != 0) return failErr("mlx_fast_sdpa: unfused probs@V matmul failed");

    if (n_repeats > 1) {
        const out_4d = [_]c_int{ B, HQ, SQ, D };
        if (mlx_reshape(res, out_arr, &out_4d, 4, s) != 0) return failErr("mlx_fast_sdpa: unfused output reshape failed");
        return 0;
    }
    if (mlx_array_set(res, out_arr) != 0) return failErr("mlx_fast_sdpa: unfused output assign failed");
    return 0;
}

/// Direct `steel_matmul` call (`mlx/backend/metal/matmul.cpp`) used by `runBlockedSdpaD512Mlx`
/// (`scaled_dot_product_attention.cpp:168-221`). Always routes through `stock_route.routeMatmul`
/// / `encodeMatmul` (with `allow_m1 = true` for trailing 1-row query tiles), never through
/// `mlx_matmul`'s `gemv_wide` or `gemv` branches (#1395).
fn steelMatmulDirect(
    a_box: *ArrayBox,
    b_box: *ArrayBox,
    m: i32,
    n: i32,
    k: i32,
    lda: i32,
    ldb: i32,
    transpose_b: bool,
    batch_shape: []const i32,
    a_batch_strides: []const i64,
    b_batch_strides: []const i64,
    dtype: stock_route.FloatDType,
    spec: OutputSpec,
) ext.Error!*ArrayBox {
    const dev = try matmulDevice();
    const batch = stock_route.BatchDims.collapse(batch_shape, a_batch_strides, b_batch_strides, null);
    const batch_size = batch.count() orelse return ext.Error.InvalidShape;
    const args: stock_route.MatmulEncodeArgs = .{
        .batch = batch,
        .batch_size = batch_size,
        .m = m,
        .n = n,
        .k = k,
        .lda = lda,
        .ldb = ldb,
        .transpose_a = false,
        .transpose_b = transpose_b,
        .bias = null,
    };
    const route = stock_route.routeMatmul(.{
        .dtype = dtype,
        .m = m,
        .n = n,
        .k = k,
        .ldb = ldb,
        .batch_size_out = std.math.cast(i32, batch_size) orelse return ext.Error.InvalidShape,
        .batch_ndim = @intCast(batch.ndim),
        .transpose_a = false,
        .transpose_b = transpose_b,
        .supports_nax = dev.supports_nax,
        .arch_size = dev.arch_size,
        .allow_m1 = true,
    });
    const a_t = try a_box.gpuTensor();
    const b_t = try b_box.gpuTensor();
    const inputs = [_]*ArrayBox{ a_box, b_box };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, r: stock_route.MatmulRoute, x: ext.Tensor, y: ext.Tensor, ea: stock_route.MatmulEncodeArgs) ext.Error!void {
            const partials: ?ext.Tensor = if (outs.len == 2) outs[0].outputTensor() else null;
            return stock_route.encodeMatmul(ctx, enc, r, x, y, null, partials, outs[outs.len - 1].outputTensor(), ea);
        }
    };
    return switch (route) {
        .splitk, .splitk_nax => |plan| blk: {
            const partial_dims = [_]i32{plan.scratchElems() orelse return ext.Error.InvalidShape};
            const outs = try encodeOpAllocN(2, &inputs, .{ .{ .dims = &partial_dims, .dt = .float32 }, spec }, Runner.run, .{ route, a_t, b_t, args });
            outs[0].release();
            break :blk outs[1];
        },
        .fused, .fused_nax, .thin_nax => encodeOpAlloc1(&inputs, spec, Runner.run, .{ route, a_t, b_t, args }),
        .invalid => ext.Error.InvalidShape,
    };
}

/// Non-NAX blocked causal D=512 SDPA matching Stock MLX 0.33.0 `sdpa_full_self_attention_blocked`
/// (`mlx/backend/metal/scaled_dot_product_attention.cpp:102-235`):
/// processes 256 query rows per tile (`M = gqa * rows`, `batch = B * kvH`) using `steel_matmul`
/// directly (`stock_route.routeMatmul` / `encodeMatmul`, never `gemv_wide`/`gemv`), `Limits<T>::finite_min`
/// causal masking, and `precise=true` softmax for `bfloat16` and `float16` (#1395).
fn runBlockedSdpaD512Mlx(
    res: *mlx_array,
    qb: *ArrayBox,
    kb: *ArrayBox,
    vb: *ArrayBox,
    scale: f32,
) c_int {
    const s = mlx_default_gpu_stream_new();
    const dt = qb.meta().dtype;
    const fdt = stock_route.FloatDType.fromDType(dt) orelse return failErr("mlx_fast_sdpa: blocked d512 requires floating-point dtype");
    const B: c_int = @intCast(qb.meta().shape[0]);
    const HQ: c_int = @intCast(qb.meta().shape[1]);
    const SQ: c_int = @intCast(qb.meta().shape[2]);
    const D: c_int = @intCast(qb.meta().shape[3]);
    const HKV: c_int = @intCast(kb.meta().shape[1]);
    const SK: c_int = @intCast(kb.meta().shape[2]);
    const gqa: c_int = @divExact(HQ, HKV);
    const block_rows: c_int = 256;

    // Ensure K and V have unit inner stride and non-negative outer strides for direct `steel_matmul`.
    const k_ok = kb.meta().strides[3] == 1 and kb.meta().strides[0] >= 0 and kb.meta().strides[1] >= 0 and kb.meta().strides[2] >= 0;
    const v_ok = vb.meta().strides[3] == 1 and vb.meta().strides[0] >= 0 and vb.meta().strides[1] >= 0 and vb.meta().strides[2] >= 0;
    const k_ready = if (k_ok) blk_kr: {
        kb.retain();
        break :blk_kr kb;
    } else (ensureContiguousBox(kb) catch return failErr("mlx_fast_sdpa: blocked d512 k contiguous copy failed"));
    defer k_ready.release();
    const v_ready = if (v_ok) blk_vr: {
        vb.retain();
        break :blk_vr vb;
    } else (ensureContiguousBox(vb) catch return failErr("mlx_fast_sdpa: blocked d512 v contiguous copy failed"));
    defer v_ready.release();

    const ldb_k = std.math.cast(i32, k_ready.meta().strides[2]) orelse return failErr("mlx_fast_sdpa: blocked d512 k stride overflow");
    const ldb_v = std.math.cast(i32, v_ready.meta().strides[2]) orelse return failErr("mlx_fast_sdpa: blocked d512 v stride overflow");
    const batch_shape = [_]i32{ @intCast(B), @intCast(HKV) };
    const k_batch_strides = [_]i64{ k_ready.meta().strides[0], k_ready.meta().strides[1] };
    const v_batch_strides = [_]i64{ v_ready.meta().strides[0], v_ready.meta().strides[1] };

    const scale_arr = makeSdpaScalarArray(dt, scale);
    if (scale_arr.ctx == null) return failErr("mlx_fast_sdpa: blocked d512 scale allocation failed");
    defer _ = mlx_array_free(scale_arr);
    const min_arr = makeSdpaFiniteMinArray(dt);
    if (min_arr.ctx == null) return failErr("mlx_fast_sdpa: blocked d512 finite_min allocation failed");
    defer _ = mlx_array_free(min_arr);

    const blocks_vec = mlx_vector_array_new();
    if (blocks_vec.ctx == null) return failErr("mlx_fast_sdpa: blocked d512 vector allocation failed");
    defer _ = mlx_vector_array_free(blocks_vec);

    var q_offset: c_int = 0;
    while (q_offset < SQ) : (q_offset += block_rows) {
        const rows: c_int = @min(block_rows, SQ - q_offset);
        const columns: c_int = @min(SK, SK - SQ + q_offset + rows);
        const ones4 = [_]c_int{ 1, 1, 1, 1 };

        // 1. Slice and scale query tile: [B, HQ, rows, D], matching `sdpa_blocked_scale_copy`.
        const q_start = [_]c_int{ 0, 0, q_offset, 0 };
        const q_stop = [_]c_int{ B, HQ, q_offset + rows, D };
        var q_slice = mlx_array_new();
        defer _ = mlx_array_free(q_slice);
        if (mlx_slice(&q_slice, arrFromBox(qb), &q_start, 4, &q_stop, 4, &ones4, 4, s) != 0) {
            return failErr("mlx_fast_sdpa: blocked d512 q slice failed");
        }
        var q_scaled = mlx_array_new();
        defer _ = mlx_array_free(q_scaled);
        if (mlx_multiply(&q_scaled, q_slice, scale_arr, s) != 0) {
            return failErr("mlx_fast_sdpa: blocked d512 q scale failed");
        }
        const q_scaled_box = deviceBoxFromArr("sdpa_b512_qs", q_scaled) orelse return failErr("mlx_fast_sdpa: blocked d512 q scaled box missing");
        const q_block_box = ensureContiguousBox(q_scaled_box) catch return failErr("mlx_fast_sdpa: blocked d512 q contiguous copy failed");
        defer q_block_box.release();

        // 2. Direct `steel_matmul` for Q @ K^T (`scaled_dot_product_attention.cpp:168-184`).
        const q_batch_strides = [_]i64{
            @as(i64, HQ) * @as(i64, rows) * @as(i64, D),
            @as(i64, gqa) * @as(i64, rows) * @as(i64, D),
        };
        const scores_dims = [_]i32{ @intCast(B), @intCast(HQ), @intCast(rows), @intCast(columns) };
        const scores_box = steelMatmulDirect(
            q_block_box,
            k_ready,
            @intCast(gqa * rows),
            @intCast(columns),
            @intCast(D),
            @intCast(D),
            ldb_k,
            true,
            &batch_shape,
            &q_batch_strides,
            &k_batch_strides,
            fdt,
            .{ .dims = &scores_dims, .dt = dt },
        ) catch return failErr("mlx_fast_sdpa: blocked d512 Q@K^T steel_matmul failed");
        defer scores_box.release();

        // 3. Apply causal mask on the trailing [rows, rows] triangle (`column > row` -> finite_min).
        const diag_off: i64 = @as(i64, columns) - @as(i64, rows);
        var q_idx_1d = mlx_array_new();
        defer _ = mlx_array_free(q_idx_1d);
        if (mlx_arange(&q_idx_1d, @floatFromInt(diag_off), @floatFromInt(diag_off + @as(i64, rows)), 1.0, .int32, s) != 0) {
            return failErr("mlx_fast_sdpa: blocked d512 q arange failed");
        }
        var k_idx_1d = mlx_array_new();
        defer _ = mlx_array_free(k_idx_1d);
        if (mlx_arange(&k_idx_1d, 0.0, @floatFromInt(columns), 1.0, .int32, s) != 0) {
            return failErr("mlx_fast_sdpa: blocked d512 k arange failed");
        }
        var q_idx = mlx_array_new();
        defer _ = mlx_array_free(q_idx);
        if (mlx_expand_dims(&q_idx, q_idx_1d, 1, s) != 0) return failErr("mlx_fast_sdpa: blocked d512 q expand_dims failed");
        var k_idx = mlx_array_new();
        defer _ = mlx_array_free(k_idx);
        if (mlx_expand_dims(&k_idx, k_idx_1d, 0, s) != 0) return failErr("mlx_fast_sdpa: blocked d512 k expand_dims failed");
        var mask = mlx_array_new();
        defer _ = mlx_array_free(mask);
        if (mlx_greater_equal(&mask, q_idx, k_idx, s) != 0) return failErr("mlx_fast_sdpa: blocked d512 causal compare failed");
        var scores_masked = mlx_array_new();
        defer _ = mlx_array_free(scores_masked);
        if (mlx_where(&scores_masked, mask, arrFromBox(scores_box), min_arr, s) != 0) {
            return failErr("mlx_fast_sdpa: blocked d512 causal where failed");
        }

        // 4. Precise softmax along keys, then direct `steel_matmul` for probs @ V (`cpp:204-220`).
        var probs_4d = mlx_array_new();
        defer _ = mlx_array_free(probs_4d);
        if (mlx_softmax_axis(&probs_4d, scores_masked, -1, true, s) != 0) {
            return failErr("mlx_fast_sdpa: blocked d512 softmax failed");
        }
        const probs_raw_box = deviceBoxFromArr("sdpa_b512_pr", probs_4d) orelse return failErr("mlx_fast_sdpa: blocked d512 probs box missing");
        const probs_box = ensureContiguousBox(probs_raw_box) catch return failErr("mlx_fast_sdpa: blocked d512 probs contiguous copy failed");
        defer probs_box.release();

        const scores_batch_strides = [_]i64{
            @as(i64, HQ) * @as(i64, rows) * @as(i64, columns),
            @as(i64, gqa) * @as(i64, rows) * @as(i64, columns),
        };
        const out_tile_dims = [_]i32{ @intCast(B), @intCast(HQ), @intCast(rows), @intCast(D) };
        const out_tile_box = steelMatmulDirect(
            probs_box,
            v_ready,
            @intCast(gqa * rows),
            @intCast(D),
            @intCast(columns),
            @intCast(columns),
            ldb_v,
            false,
            &batch_shape,
            &scores_batch_strides,
            &v_batch_strides,
            fdt,
            .{ .dims = &out_tile_dims, .dt = dt },
        ) catch return failErr("mlx_fast_sdpa: blocked d512 probs@V steel_matmul failed");
        defer out_tile_box.release();

        if (mlx_vector_array_append_value(blocks_vec, arrFromBox(out_tile_box)) != 0) {
            return failErr("mlx_fast_sdpa: blocked d512 tile append failed");
        }
    }

    if (mlx_concatenate_axis(res, blocks_vec, 2, s) != 0) {
        return failErr("mlx_fast_sdpa: blocked d512 tile concatenate failed");
    }
    return 0;
}

/// Test-only hook to exercise `runBlockedSdpaD512Mlx` directly on NAX hosts (#1395).
pub fn testRunBlockedSdpaD512(
    res: *mlx_array,
    queries: mlx_array,
    keys: mlx_array,
    values: mlx_array,
    scale: f32,
) c_int {
    comptime if (!builtin.is_test) @compileError("testRunBlockedSdpaD512 is test-only");
    const qb = deviceBoxFromArr("sdpa_b512_q", queries) orelse return failErr("mlx_fast_sdpa: invalid queries array");
    const kb = deviceBoxFromArr("sdpa_b512_k", keys) orelse return failErr("mlx_fast_sdpa: invalid keys array");
    const vb = deviceBoxFromArr("sdpa_b512_v", values) orelse return failErr("mlx_fast_sdpa: invalid values array");
    return runBlockedSdpaD512Mlx(res, qb, kb, vb, scale);
}

fn runStockSdpaF16F32(
    res: *mlx_array,
    ctx_sdpa: *root.Context,
    qb: *ArrayBox,
    kb: *ArrayBox,
    vb: *ArrayBox,
    work_dt: ext.DType,
    B: u32,
    HQ: u32,
    HKV: u32,
    SQ: u32,
    SK: u32,
    D: u32,
    scale: f32,
    window_size: c_int,
    is_causal: bool,
    mb_raw: ?*ArrayBox,
    sb_raw: ?*ArrayBox,
    force_fused: bool,
) c_int {
    const stock = root.mlx_sdpa_stock;
    const has_mask_arr = (mb_raw != null);
    const has_sinks = (sb_raw != null);
    const choice = stock.planStockSdpaF16F32(
        ctx_sdpa.dev.info,
        .{
            .B = B,
            .H = HQ,
            .kvH = HKV,
            .qL = SQ,
            .kL = SK,
            .D = D,
            .V_D = D,
            .dtype = work_dt,
        },
        is_causal,
        has_mask_arr,
        has_sinks,
        @intCast(window_size),
        force_fused,
        true,
    );

    const sdpa_spec: OutputSpec = .{ .dims = qb.meta().shapeSlice(), .dt = work_dt };

    switch (choice) {
        .refuse_force_fused => {
            return failErr("[scaled_dot_product_attention] force_fused=True but no fused kernel is available");
        },
        .unfused => {
            return runUnfusedSdpaMlx(res, qb, kb, vb, scale, is_causal, window_size, mb_raw, sb_raw);
        },
        .vector_1pass, .vector_2pass => {
            // Stock MLX `scaled_dot_product_attention.cpp:1895-1929`: ensure K/V batch stride matches
            // `HKV * head_stride` when `B > 1 && HKV > 1`, and mask batch stride matches `HQ * head_stride`.
            const k_use: *ArrayBox = if (B == 1 or HKV == 1 or kb.meta().strides[0] == @as(i64, @intCast(HKV)) * kb.meta().strides[1]) blk_ku: {
                kb.retain();
                break :blk_ku kb;
            } else (ensureContiguousBox(kb) catch return -1);
            defer k_use.release();
            const v_use: *ArrayBox = if (B == 1 or HKV == 1 or vb.meta().strides[0] == @as(i64, @intCast(HKV)) * vb.meta().strides[1]) blk_vu: {
                vb.retain();
                break :blk_vu vb;
            } else (ensureContiguousBox(vb) catch return -1);
            defer v_use.release();

            var mask_ready: ?*ArrayBox = null;
            defer if (mask_ready) |m| m.release();
            var vm_strides: stock.VectorMaskStrides = .{};
            var bool_mask = false;
            if (mb_raw) |mb| {
                const m_typed: *ArrayBox = if (mb.meta().dtype == .bool_ or mb.meta().dtype == work_dt) blk_mt: {
                    mb.retain();
                    break :blk_mt mb;
                } else (castBox(mb, work_dt) catch return -1);
                defer m_typed.release();
                bool_mask = (m_typed.meta().dtype == .bool_);

                const mm = m_typed.meta();
                const m_nd = mm.ndim;
                var raw_sk: i64 = 0;
                var raw_sq: i64 = 0;
                var raw_sh: i64 = 0;
                var raw_sb: i64 = 0;
                var has_neg = false;
                for (0..m_nd) |mi| {
                    if (mm.strides[mi] < 0) has_neg = true;
                }
                if (m_nd >= 1 and mm.shape[m_nd - 1] > 1) raw_sk = mm.strides[m_nd - 1];
                if (m_nd >= 2 and mm.shape[m_nd - 2] > 1) raw_sq = mm.strides[m_nd - 2];
                if (m_nd >= 3 and mm.shape[m_nd - 3] > 1) raw_sh = mm.strides[m_nd - 3];
                if (m_nd >= 4 and mm.shape[m_nd - 4] > 1) raw_sb = mm.strides[m_nd - 4];

                const bh_ok = (B == 1) or (HQ == 1) or (raw_sb == @as(i64, @intCast(HQ)) * raw_sh);
                const head_raw: i64 = if (m_nd >= 3 and mm.shape[m_nd - 3] > 1) raw_sh else if (m_nd >= 4 and mm.shape[m_nd - 4] > 1) raw_sb else 0;
                const fits_i32 = (std.math.cast(i32, raw_sk) != null) and (std.math.cast(i32, raw_sq) != null) and (std.math.cast(i32, head_raw) != null);
                if (!has_neg and bh_ok and fits_i32) {
                    m_typed.retain();
                    mask_ready = m_typed;
                    vm_strides = .{
                        .kv_seq = @intCast(raw_sk),
                        .q_seq = @intCast(raw_sq),
                        .head = @intCast(head_raw),
                    };
                } else {
                    const target_4d = [_]c_int{ @intCast(B), @intCast(HQ), @intCast(SQ), @intCast(SK) };
                    var bcast_arr = mlx_array_new();
                    defer _ = mlx_array_free(bcast_arr);
                    if (mlx_broadcast_to(&bcast_arr, arrFromBox(m_typed), &target_4d, 4, mlx_default_gpu_stream_new()) != 0) return -1;
                    const bc_box = deviceBoxFromArr("sdpa_vec_mask_bcast", bcast_arr) orelse return -1;
                    const mc = ensureContiguousBox(bc_box) catch return -1;
                    mask_ready = mc;
                    const mcm = mc.meta();
                    const ch_raw: i64 = if (mcm.shape[1] > 1) mcm.strides[1] else if (mcm.shape[0] > 1) mcm.strides[0] else 0;
                    vm_strides = .{
                        .kv_seq = if (mcm.shape[3] > 1) @intCast(mcm.strides[3]) else 0,
                        .q_seq = if (mcm.shape[2] > 1) @intCast(mcm.strides[2]) else 0,
                        .head = @intCast(ch_raw),
                    };
                }
            }

            var sinks_ready: ?*ArrayBox = null;
            defer if (sinks_ready) |sb| sb.release();
            if (sb_raw) |sb| {
                const sc = castBox(sb, work_dt) catch return -1;
                defer sc.release();
                sinks_ready = ensureContiguousBox(sc) catch return -1;
            }

            var ins: [5]*ArrayBox = undefined;
            var n_ins: usize = 0;
            ins[n_ins] = qb;
            n_ins += 1;
            ins[n_ins] = k_use;
            n_ins += 1;
            ins[n_ins] = v_use;
            n_ins += 1;
            if (mask_ready) |m| {
                ins[n_ins] = m;
                n_ins += 1;
            }
            if (sinks_ready) |sb| {
                ins[n_ins] = sb;
                n_ins += 1;
            }

            const qt = qb.gpuTensor() catch return -1;
            const kt = k_use.gpuTensor() catch return -1;
            const vt = v_use.gpuTensor() catch return -1;
            const mt_opt: ?ext.Tensor = if (mask_ready) |m| (m.gpuTensor() catch return -1) else null;
            const st_opt: ?ext.Tensor = if (sinks_ready) |sb| (sb.gpuTensor() catch return -1) else null;

            const use_1p: bool = switch (choice) {
                .vector_1pass => |v1| stock.vector1PassFits(
                    ctx_sdpa.dev,
                    &ctx_sdpa.pipelines,
                    work_dt,
                    D,
                    v1.csl,
                    has_mask_arr,
                    bool_mask,
                    has_sinks,
                    @intCast(window_size),
                    .mlx_abi,
                ) catch return -1,
                else => false,
            };

            if (use_1p) {
                const csl = choice.vector_1pass.csl;
                const RunnerVec1P = struct {
                    fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, q_t: ext.Tensor, k_t: ext.Tensor, v_t: ext.Tensor, m_t: ?ext.Tensor, s_t: ?ext.Tensor, sc: f32, csl_b: bool, win: i32, ms: stock.VectorMaskStrides) ext.Error!void {
                        return stock.dispatchVector1Pass(ctx.dev, &ctx.pipelines, enc, q_t, k_t, v_t, m_t, s_t, outs[0].outputTensor(), sc, csl_b, win, ms, .mlx_abi);
                    }
                };
                const out = encodeOpAlloc1(ins[0..n_ins], sdpa_spec, RunnerVec1P.run, .{ qt, kt, vt, mt_opt, st_opt, scale, csl, @as(i32, @intCast(window_size)), vm_strides }) catch return -1;
                defer out.release();
                assignRetained(res, out);
                return 0;
            }

            const csl: bool = switch (choice) {
                .vector_1pass => |v1| v1.csl,
                .vector_2pass => |v2| v2.csl,
                else => unreachable,
            };
            const blocks: u32 = switch (choice) {
                .vector_1pass => |v1| v1.fallback_2pass_blocks,
                .vector_2pass => |v2| v2.blocks,
                else => unreachable,
            };
            const use_gqa_p1: bool = switch (choice) {
                .vector_2pass => |v2| v2.use_gqa_p1,
                else => false,
            };
            const scr = stock.scratchFor2Pass(work_dt, B, HQ, SQ, blocks, D) catch return -1;
            const RunnerVec2P = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, q_t: ext.Tensor, k_t: ext.Tensor, v_t: ext.Tensor, m_t: ?ext.Tensor, s_t: ?ext.Tensor, sc: f32, csl_b: bool, blks: u32, gqa_p1: bool, win: i32, ms: stock.VectorMaskStrides) ext.Error!void {
                    return stock.dispatchVector2Pass(ctx.dev, &ctx.pipelines, enc, q_t, k_t, v_t, m_t, s_t, outs[0].outputTensor(), outs[1].outputTensor(), outs[2].outputTensor(), outs[3].outputTensor(), sc, csl_b, blks, gqa_p1, win, ms, .mlx_abi);
                }
            };
            const outs = encodeOpAllocN(4, ins[0..n_ins], .{
                .{ .dims = scr[0].shape(), .dt = scr[0].dtype },
                .{ .dims = scr[1].shape(), .dt = scr[1].dtype },
                .{ .dims = scr[2].shape(), .dt = scr[2].dtype },
                sdpa_spec,
            }, RunnerVec2P.run, .{ qt, kt, vt, mt_opt, st_opt, scale, csl, blocks, use_gqa_p1, @as(i32, @intCast(window_size)), vm_strides }) catch return -1;
            outs[0].release();
            outs[1].release();
            outs[2].release();
            defer outs[3].release();
            assignRetained(res, outs[3]);
            return 0;
        },
        .split_nax, .split_steel => {
            const is_nax = (choice == .split_nax);
            const blocks = if (is_nax) choice.split_nax.blocks else choice.split_steel.blocks;
            const split_blocks = if (is_nax) choice.split_nax.split_blocks else choice.split_steel.split_blocks;
            const row_groups = if (is_nax) choice.split_nax.row_groups else choice.split_steel.row_groups;
            const bq: u32 = if (is_nax) 16 else choice.split_steel.bq;
            const bk: u32 = if (is_nax) choice.split_nax.bk else choice.split_steel.bk;
            const wm: u32 = if (is_nax) 1 else choice.split_steel.wm;
            const wn: u32 = if (is_nax) choice.split_nax.wn else choice.split_steel.wn;

            const scr = stock.scratchForSplit(B, HQ, SQ, blocks, D) catch return -1;
            const RunnerSplit = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, q_t: ext.Tensor, k_t: ext.Tensor, v_t: ext.Tensor, sc: f32, caus: bool, nax_b: bool, blks: u32, sblks: u32, rg: u32, bq_v: u32, bk_v: u32, wm_v: u32, wn_v: u32) ext.Error!void {
                    return stock.dispatchSplit(ctx.dev, &ctx.pipelines, enc, q_t, k_t, v_t, outs[0].outputTensor(), outs[1].outputTensor(), outs[2].outputTensor(), outs[3].outputTensor(), sc, caus, nax_b, blks, sblks, rg, bq_v, bk_v, wm_v, wn_v, .mlx_abi);
                }
            };
            const outs = encodeOpAllocN(4, &.{ qb, kb, vb }, .{
                .{ .dims = scr[0].shape(), .dt = scr[0].dtype },
                .{ .dims = scr[1].shape(), .dt = scr[1].dtype },
                .{ .dims = scr[2].shape(), .dt = scr[2].dtype },
                sdpa_spec,
            }, RunnerSplit.run, .{
                (qb.gpuTensor() catch return -1),
                (kb.gpuTensor() catch return -1),
                (vb.gpuTensor() catch return -1),
                scale,
                is_causal,
                is_nax,
                blocks,
                split_blocks,
                row_groups,
                bq,
                bk,
                wm,
                wn,
            }) catch return -1;
            outs[0].release();
            outs[1].release();
            outs[2].release();
            defer outs[3].release();
            assignRetained(res, outs[3]);
            return 0;
        },
        .full_nax, .full_steel => {
            const is_nax = (choice == .full_nax);
            const bq: u32 = if (is_nax) choice.full_nax.bq else choice.full_steel.bq;
            const bk: u32 = if (is_nax) choice.full_nax.bk else choice.full_steel.bk;
            const wm: u32 = if (is_nax) choice.full_nax.wm else choice.full_steel.wm;
            const wn: u32 = if (is_nax) choice.full_nax.wn else choice.full_steel.wn;

            var mask_ready: ?*ArrayBox = null;
            defer if (mask_ready) |m| m.release();
            var m_strides: [3]i64 = .{ 0, 0, 0 };
            if (mb_raw) |mb| {
                const m_typed: *ArrayBox = if (mb.meta().dtype == .bool_ or mb.meta().dtype == work_dt) blk_mt: {
                    mb.retain();
                    break :blk_mt mb;
                } else (castBox(mb, work_dt) catch return -1);
                defer m_typed.release();

                const mm = m_typed.meta();
                const m_nd0 = mm.ndim;
                var neg_stride = false;
                for (0..m_nd0) |mi| {
                    if (mm.strides[mi] < 0) neg_stride = true;
                }
                const last_ok = m_nd0 >= 1 and mm.shape[m_nd0 - 1] == @as(i32, @intCast(SK)) and mm.strides[m_nd0 - 1] == 1 and !neg_stride;
                const mr: *ArrayBox = if (last_ok) blk_mr: {
                    m_typed.retain();
                    break :blk_mr m_typed;
                } else blk_mbc: {
                    const target_4d = [_]c_int{ @intCast(B), @intCast(HQ), @intCast(SQ), @intCast(SK) };
                    var bcast_arr = mlx_array_new();
                    defer _ = mlx_array_free(bcast_arr);
                    if (mlx_broadcast_to(&bcast_arr, arrFromBox(m_typed), &target_4d, 4, mlx_default_gpu_stream_new()) != 0) return -1;
                    const bc_box = deviceBoxFromArr("sdpa_full_mask_bcast", bcast_arr) orelse return -1;
                    break :blk_mbc ensureContiguousBox(bc_box) catch return -1;
                };
                mask_ready = mr;
                const mt_gpu = mr.gpuTensor() catch return -1;
                const m_nd = mt_gpu.ndim;
                const m_sq: i64 = if (m_nd >= 2 and mt_gpu.shape[m_nd - 2] == @as(i32, @intCast(SQ))) mt_gpu.strides[m_nd - 2] else 0;
                const m_sh: i64 = if (m_nd >= 3 and mt_gpu.shape[m_nd - 3] == @as(i32, @intCast(HQ))) mt_gpu.strides[m_nd - 3] else 0;
                const m_sb: i64 = if (m_nd >= 4 and mt_gpu.shape[m_nd - 4] == @as(i32, @intCast(B))) mt_gpu.strides[m_nd - 4] else 0;
                m_strides = .{ m_sb, m_sh, m_sq };
            }

            var sinks_ready: ?*ArrayBox = null;
            defer if (sinks_ready) |sb| sb.release();
            if (sb_raw) |sb| {
                const sc = castBox(sb, work_dt) catch return -1;
                defer sc.release();
                sinks_ready = ensureContiguousBox(sc) catch return -1;
            }

            var ins: [5]*ArrayBox = undefined;
            var n_ins: usize = 0;
            ins[n_ins] = qb;
            n_ins += 1;
            ins[n_ins] = kb;
            n_ins += 1;
            ins[n_ins] = vb;
            n_ins += 1;
            if (mask_ready) |m| {
                ins[n_ins] = m;
                n_ins += 1;
            }
            if (sinks_ready) |sb| {
                ins[n_ins] = sb;
                n_ins += 1;
            }

            const mt_opt: ?ext.Tensor = if (mask_ready) |m| (m.gpuTensor() catch return -1) else null;
            const st_opt: ?ext.Tensor = if (sinks_ready) |sb| (sb.gpuTensor() catch return -1) else null;

            const RunnerFull = struct {
                fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, q_t: ext.Tensor, k_t: ext.Tensor, v_t: ext.Tensor, m_t: ?ext.Tensor, ms: [3]i64, s_t: ?ext.Tensor, sc: f32, caus: bool, win: i32, nax_b: bool, bq_v: u32, bk_v: u32, wm_v: u32, wn_v: u32) ext.Error!void {
                    return stock.dispatchFull(ctx.dev, &ctx.pipelines, enc, q_t, k_t, v_t, m_t, ms, s_t, outs[0].outputTensor(), sc, caus, win, nax_b, bq_v, bk_v, wm_v, wn_v, .mlx_abi);
                }
            };
            const out = encodeOpAlloc1(ins[0..n_ins], sdpa_spec, RunnerFull.run, .{
                (qb.gpuTensor() catch return -1),
                (kb.gpuTensor() catch return -1),
                (vb.gpuTensor() catch return -1),
                mt_opt,
                m_strides,
                st_opt,
                scale,
                is_causal,
                @as(i32, @intCast(window_size)),
                is_nax,
                bq,
                bk,
                wm,
                wn,
            }) catch return -1;
            defer out.release();
            assignRetained(res, out);
            return 0;
        },
    }
}

pub fn mlx_fast_scaled_dot_product_attention(
    res: *mlx_array,
    queries: mlx_array,
    keys: mlx_array,
    values: mlx_array,
    scale: f32,
    mask_mode: ?[*:0]const u8,
    mask_arr: mlx_array,
    sinks: mlx_array,
    force_fused: bool,
    stream: mlx_stream,
) callconv(.c) c_int {
    return mlx_fast_scaled_dot_product_attention_window(res, queries, keys, values, scale, -1, mask_mode, mask_arr, sinks, force_fused, stream);
}

pub fn mlx_fast_scaled_dot_product_attention_window(
    res: *mlx_array,
    queries: mlx_array,
    keys: mlx_array,
    values: mlx_array,
    scale: f32,
    window_size: c_int,
    mask_mode: ?[*:0]const u8,
    mask_arr: mlx_array,
    sinks: mlx_array,
    force_fused: bool,
    _: mlx_stream,
) callconv(.c) c_int {
    if (window_size == 0 or window_size < -1) return failErr("mlx_fast_sdpa: invalid SDPA window_size (must be -1 or > 0)");
    const qb_raw = deviceBoxFromArr("fast_scaled_dot_product_attention_window", queries) orelse return failErr("mlx_fast_sdpa: invalid queries array");
    const kb_raw = deviceBoxFromArr("fast_scaled_dot_product_attention_window", keys) orelse return failErr("mlx_fast_sdpa: invalid keys array");
    const vb_raw = deviceBoxFromArr("fast_scaled_dot_product_attention_window", values) orelse return failErr("mlx_fast_sdpa: invalid values array");
    if (qb_raw.storage == .empty or kb_raw.storage == .empty or vb_raw.storage == .empty) {
        return failErr("mlx_fast_sdpa: queries, keys, and values must be non-empty");
    }
    if (qb_raw.meta().ndim != 4 or kb_raw.meta().ndim != 4 or vb_raw.meta().ndim != 4) {
        return failErr("mlx_fast_sdpa: queries, keys, and values must be 4-D tensors");
    }

    const raw_dt = qb_raw.meta().dtype;
    const promoted_dt = dtype_rules.promote(dtype_rules.promote(qb_raw.meta().dtype, kb_raw.meta().dtype), vb_raw.meta().dtype);
    const work_dt: ext.DType = switch (promoted_dt) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        else => .float32,
    };
    const B: u32 = @intCast(qb_raw.meta().shape[0]);
    const HQ: u32 = @intCast(qb_raw.meta().shape[1]);
    const SQ: u32 = @intCast(qb_raw.meta().shape[2]);
    const D: u32 = @intCast(qb_raw.meta().shape[3]);
    const HKV: u32 = @intCast(kb_raw.meta().shape[1]);
    const SK: u32 = @intCast(kb_raw.meta().shape[2]);
    if (D == 0 or HKV == 0 or (HQ % HKV) != 0) {
        return failErr("mlx_fast_sdpa: invalid head dimensions or GQA ratio (D and HKV must be > 0 and HQ divisible by HKV)");
    }
    if (kb_raw.meta().shape[0] != qb_raw.meta().shape[0] or vb_raw.meta().shape[0] != qb_raw.meta().shape[0] or
        kb_raw.meta().shape[1] != vb_raw.meta().shape[1] or kb_raw.meta().shape[2] != vb_raw.meta().shape[2] or
        kb_raw.meta().shape[3] != qb_raw.meta().shape[3] or vb_raw.meta().shape[3] != qb_raw.meta().shape[3])
    {
        return failErr("mlx_fast_sdpa: mismatched batch, sequence, or head dimensions between queries, keys, and values");
    }
    const m_str: []const u8 = if (mask_mode) |mm| std.mem.span(mm) else "";
    const is_causal = std.mem.eql(u8, m_str, "causal");
    if (!is_causal and m_str.len != 0 and !std.mem.eql(u8, m_str, "array")) {
        return failErr("mlx_fast_sdpa: unsupported mask_mode (expected \"\", \"causal\", or \"array\")");
    }
    const mb_raw = optionalDeviceBox("sdpa", mask_arr) catch return failErr("mlx_fast_sdpa: invalid mask_arr");
    // Stock MLX fast.cpp:749-767, 949-951: causal forbids mask_arr; array mask must have rank <= 4
    // and every right-aligned dimension must broadcast to [B, HQ, SQ, SK].
    if (is_causal and mb_raw != null) {
        return failErr("mlx_fast_sdpa: mask_arr must not be passed with mask_mode=\"causal\"");
    }
    const has_mask_arr = (mb_raw != null);
    const promo_dt: ext.DType = if (raw_dt == .bfloat16 or raw_dt == .float16) raw_dt else .float32;
    if (mb_raw) |mb| {
        const mt = mb.meta();
        // Stock MLX fast.cpp:942-946: array mask dtype must promote to the output dtype
        // (for bfloat16/float16 queries: bool, matching half type, and integer types).
        if (dtype_rules.promote(mt.dtype, promo_dt) != promo_dt) {
            return failErr("[scaled_dot_product_attention] Mask type must promote to output type.");
        }
        if (mt.ndim > 4) {
            return failErr("mlx_fast_sdpa: mask_arr must have rank <= 4");
        }
        const target_dims = [_]i32{ @intCast(B), @intCast(HQ), @intCast(SQ), @intCast(SK) };
        const offset = 4 - mt.ndim;
        for (0..mt.ndim) |i| {
            const md = mt.shape[i];
            const td = target_dims[offset + i];
            if (md != 1 and md != td) {
                return failErr("mlx_fast_sdpa: mask_arr shape is not broadcast-compatible with [B, HQ, SQ, SK]");
            }
        }
    }
    const sb_raw = optionalDeviceBox("sdpa", sinks) catch return failErr("mlx_fast_sdpa: invalid sinks array");
    const has_sinks = (sb_raw != null);
    if (sb_raw) |sb| {
        if ((work_dt == .float16 or work_dt == .float32) and dtype_rules.promote(sb.meta().dtype, work_dt) != work_dt) {
            return failErr("[scaled_dot_product_attention] Type of sinks must promote to output type.");
        }
        // Stock MLX fast.cpp:959-964: sinks must be 1-D with exact size HQ (kernels index sinks[hq]).
        if (sb.meta().ndim != 1 or sb.meta().shape[0] != @as(i32, @intCast(HQ))) {
            return failErr("mlx_fast_sdpa: sinks must be 1-D with size HQ");
        }
    }

    if (B == 0 or HQ == 0 or SQ == 0 or SK == 0) {
        const empty_out = allocOutputBox(qb_raw.meta().shapeSlice(), raw_dt) catch return failErr("mlx_fast_sdpa: failed to allocate empty output");
        assignResult(res, empty_out);
        return 0;
    }

    const ac_sdpa = activeContext() catch return failErr("mlx_fast_sdpa: failed to acquire active GPU context");
    defer ac_sdpa.release();
    const ctx_sdpa = ac_sdpa.ctx;

    // Head dimensions > 256 for float16 and float32 (#1395): follow Stock MLX's dtype-neutral
    // `stockSdpaChoice` directly in the native query dtype (no f16 -> f32 cast detour).
    if (D > 256 and raw_dt != .bfloat16) {
        if (window_size >= 0 or has_sinks) {
            return failErr("mlx_fast_sdpa: head dim > 256 with window_size or sinks is not supported");
        }
        const native_dt: ext.DType = if (raw_dt == .float16) .float16 else .float32;
        const qb_n_c = ensureContiguousBox(qb_raw) catch return failErr("mlx_fast_sdpa: failed to make queries contiguous");
        defer qb_n_c.release();
        const qb_n = castBox(qb_n_c, native_dt) catch return failErr("mlx_fast_sdpa: failed to cast queries");
        defer qb_n.release();
        const kb_n_c = castBox(kb_raw, native_dt) catch return failErr("mlx_fast_sdpa: failed to cast keys");
        defer kb_n_c.release();
        const vb_n_c = castBox(vb_raw, native_dt) catch return failErr("mlx_fast_sdpa: failed to cast values");
        defer vb_n_c.release();
        const shape_n: ext.ops.StockSdpaShape = .{
            .B = B,
            .H = HQ,
            .kvH = HKV,
            .qL = SQ,
            .kL = SK,
            .D = D,
            .V_D = D,
            .dtype = native_dt,
        };
        const kernel_n = ext.ops.sdpaMlxKernel(ctx_sdpa.dev.info, shape_n, is_causal, has_mask_arr, force_fused) orelse
            return failErr("mlx_fast_sdpa: unsupported SDPA shape");
        const rc_n: c_int = if (kernel_n == .blocked_d512)
            runBlockedSdpaD512Mlx(res, qb_n, kb_n_c, vb_n_c, scale)
        else
            runUnfusedSdpaMlx(res, qb_n, kb_n_c, vb_n_c, scale, is_causal, -1, if (has_mask_arr) mb_raw else null, null);
        if (rc_n != 0) return rc_n;
        if (native_dt != raw_dt) {
            const out_box = deviceBoxFromArr("sdpa_d512_out", res.*) orelse return failErr("mlx_fast_sdpa: missing output box");
            const casted = castBox(out_box, raw_dt) catch return failErr("mlx_fast_sdpa: failed to cast output");
            assignResult(res, casted);
        }
        return 0;
    }

    const qb_c = ensureContiguousBox(qb_raw) catch return failErr("mlx_fast_sdpa: failed to make queries contiguous");
    defer qb_c.release();
    const qb = castBox(qb_c, work_dt) catch return failErr("mlx_fast_sdpa: failed to cast queries");
    defer qb.release();

    const kb_cast = castBox(kb_raw, work_dt) catch return failErr("mlx_fast_sdpa: failed to cast keys");
    defer kb_cast.release();
    const vb_cast = castBox(vb_raw, work_dt) catch return failErr("mlx_fast_sdpa: failed to cast values");
    defer vb_cast.release();
    // Ensure last dim stride == 1 (and 4-element alignment when D == 256 for bfloat4 loads).
    const need_align4 = (work_dt == .bfloat16 and D == 256);
    const kb_strided_ok = kb_cast.meta().strides[3] == 1 and
        kb_cast.meta().strides[0] >= 0 and kb_cast.meta().strides[1] >= 0 and kb_cast.meta().strides[2] >= 0 and
        (!need_align4 or ((kb_cast.meta().strides[0] | kb_cast.meta().strides[1] | kb_cast.meta().strides[2]) & 3) == 0);
    const vb_strided_ok = vb_cast.meta().strides[3] == 1 and
        vb_cast.meta().strides[0] >= 0 and vb_cast.meta().strides[1] >= 0 and vb_cast.meta().strides[2] >= 0 and
        (!need_align4 or ((vb_cast.meta().strides[0] | vb_cast.meta().strides[1] | vb_cast.meta().strides[2]) & 3) == 0);
    const kb = if (kb_strided_ok) blk: {
        kb_cast.retain();
        break :blk kb_cast;
    } else (ensureContiguousBox(kb_cast) catch return failErr("mlx_fast_sdpa: failed to make keys contiguous"));
    defer kb.release();
    const vb = if (vb_strided_ok) blk: {
        vb_cast.retain();
        break :blk vb_cast;
    } else (ensureContiguousBox(vb_cast) catch return failErr("mlx_fast_sdpa: failed to make values contiguous"));
    defer vb.release();

    // Native float16 & float32 Stock MLX 0.33.0 SDPA (`#1345 PR 2`, `#1356`, `#1369`):
    // zero f16->f32 cast detour; calls #1374's single Layer-1 decision owner (`ops.stockSdpaChoice`)
    // via `mlx_sdpa_stock.planStockSdpaF16F32` and dispatches vendored Metal kernels.
    if (work_dt == .float16 or work_dt == .float32) {
        return runStockSdpaF16F32(res, ctx_sdpa, qb, kb, vb, work_dt, B, HQ, HKV, SQ, SK, D, scale, window_size, is_causal, mb_raw, sb_raw, force_fused);
    }

    const causal_offset: u32 = if (is_causal and SK >= SQ) SK - SQ else 0;

    // Single-owner BF16 SDPA routing (`ops.sdpaMlxBf16Kernel` / `ops.sdpaMlxBf16Scratch` / `ops.mlx_abi.sdpaMlxBf16`, #562/#1302/#1358/#1395):
    // ops decides the kernel and sizes/dispatches the fused ones (including masked/D=512 NAX full attention);
    // unfused stays once in `runUnfusedSdpaMlx` and non-NAX blocked D=512 in `runBlockedSdpaD512Mlx`.
    if (window_size < 0 and work_dt == .bfloat16 and !has_sinks) {
        if (ext.ops.sdpaMlxBf16Kernel(ctx_sdpa.dev.info, B, HQ, HKV, SQ, SK, D, is_causal, has_mask_arr, force_fused)) |kernel| {
            if (kernel == .unfused) {
                return runUnfusedSdpaMlx(res, qb, kb, vb, scale, is_causal, -1, if (has_mask_arr) mb_raw else null, null);
            }
            if (kernel == .blocked_d512) {
                return runBlockedSdpaD512Mlx(res, qb, kb, vb, scale);
            }
            const sdpa_spec: OutputSpec = .{ .dims = qb.meta().shapeSlice(), .dt = work_dt };
            const out: *ArrayBox = if (has_mask_arr) blk_nax_mask: {
                const mb = mb_raw.?;
                const m_typed: *ArrayBox = if (mb.meta().dtype == .bool_ or mb.meta().dtype == .bfloat16) blk_mt: {
                    mb.retain();
                    break :blk_mt mb;
                } else (castBox(mb, .bfloat16) catch return failErr("mlx_fast_sdpa: failed to cast mask to bfloat16"));
                defer m_typed.release();

                // Stock MLX `steel_attention_nax.h` loads mask rows with unit inner stride (`kL` stride == 1).
                // Materialize broadcast-along-SK, non-unit-inner-stride, or negative-stride masks to [B, HQ, SQ, SK].
                const m_meta0 = m_typed.meta();
                const m_nd0 = m_meta0.ndim;
                var neg_stride = false;
                for (0..m_nd0) |mi| {
                    if (m_meta0.strides[mi] < 0) neg_stride = true;
                }
                const last_ok = m_nd0 >= 1 and m_meta0.shape[m_nd0 - 1] == @as(i32, @intCast(SK)) and m_meta0.strides[m_nd0 - 1] == 1 and !neg_stride;
                const m_ready: *ArrayBox = if (last_ok) blk_mr: {
                    m_typed.retain();
                    break :blk_mr m_typed;
                } else blk_mbc: {
                    const target_4d = [_]c_int{ @intCast(B), @intCast(HQ), @intCast(SQ), @intCast(SK) };
                    var bcast_arr = mlx_array_new();
                    defer _ = mlx_array_free(bcast_arr);
                    if (mlx_broadcast_to(&bcast_arr, arrFromBox(m_typed), &target_4d, 4, mlx_default_gpu_stream_new()) != 0) {
                        return failErr("mlx_fast_sdpa: failed to broadcast mask_arr");
                    }
                    const bc_box = deviceBoxFromArr("sdpa_mask_bcast", bcast_arr) orelse return failErr("mlx_fast_sdpa: invalid broadcasted mask_arr");
                    break :blk_mbc ensureContiguousBox(bc_box) catch return failErr("mlx_fast_sdpa: failed to make mask_arr contiguous");
                };
                defer m_ready.release();

                const mt_gpu = m_ready.gpuTensor() catch return failErr("mlx_fast_sdpa: failed to resolve mask GPU tensor");
                const m_nd = mt_gpu.ndim;
                const m_sq: i64 = if (m_nd >= 2 and mt_gpu.shape[m_nd - 2] == @as(i32, @intCast(SQ))) mt_gpu.strides[m_nd - 2] else 0;
                const m_sh: i64 = if (m_nd >= 3 and mt_gpu.shape[m_nd - 3] == @as(i32, @intCast(HQ))) mt_gpu.strides[m_nd - 3] else 0;
                const m_sb: i64 = if (m_nd >= 4 and mt_gpu.shape[m_nd - 4] == @as(i32, @intCast(B))) mt_gpu.strides[m_nd - 4] else 0;
                const m_strides = [3]i64{ m_sb, m_sh, m_sq };

                const RunnerSdpaMlxMasked = struct {
                    fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, qt: ext.Tensor, kt: ext.Tensor, vt: ext.Tensor, m_t: ext.Tensor, ms: [3]i64, kern: ext.ops.SdpaMlxBf16Kernel, sc: f32, caus: bool) ext.Error!void {
                        return ext.ops.mlx_abi.sdpaMlxBf16Masked(ctx.dev, &ctx.pipelines, enc, kern, qt, kt, vt, .{ null, null, null }, outs[0].outputTensor(), m_t, ms, sc, caus, abi_order);
                    }
                };
                break :blk_nax_mask encodeOpAlloc1(&.{ qb, kb, vb, m_ready }, sdpa_spec, RunnerSdpaMlxMasked.run, .{
                    (qb.gpuTensor() catch return failErr("mlx_fast_sdpa: failed to resolve queries GPU tensor")),
                    (kb.gpuTensor() catch return failErr("mlx_fast_sdpa: failed to resolve keys GPU tensor")),
                    (vb.gpuTensor() catch return failErr("mlx_fast_sdpa: failed to resolve values GPU tensor")),
                    mt_gpu,
                    m_strides,
                    kernel,
                    scale,
                    is_causal,
                }) catch return failErr("mlx_fast_sdpa: masked fused SDPA dispatch failed");
            } else blk_unmasked: {
                const RunnerSdpaMlx = struct {
                    fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, qt: ext.Tensor, kt: ext.Tensor, vt: ext.Tensor, kern: ext.ops.SdpaMlxBf16Kernel, sc: f32, caus: bool) ext.Error!void {
                        const scratch: [3]?ext.Tensor = if (outs.len == 4) .{ outs[0].outputTensor(), outs[1].outputTensor(), outs[2].outputTensor() } else .{ null, null, null };
                        return ext.ops.mlx_abi.sdpaMlxBf16(ctx.dev, &ctx.pipelines, enc, kern, qt, kt, vt, scratch, outs[outs.len - 1].outputTensor(), sc, caus, abi_order);
                    }
                };
                const args = .{
                    (qb.gpuTensor() catch return failErr("mlx_fast_sdpa: failed to resolve queries GPU tensor")),
                    (kb.gpuTensor() catch return failErr("mlx_fast_sdpa: failed to resolve keys GPU tensor")),
                    (vb.gpuTensor() catch return failErr("mlx_fast_sdpa: failed to resolve values GPU tensor")),
                    kernel,
                    scale,
                    is_causal,
                };
                const scr_opt = ext.ops.sdpaMlxBf16Scratch(kernel, B, HQ, SQ, D) catch return failErr("mlx_fast_sdpa: failed to compute SDPA scratch shape");
                break :blk_unmasked if (scr_opt) |scr| blk_scr: {
                    const outs = encodeOpAllocN(4, &.{ qb, kb, vb }, .{
                        .{ .dims = scr[0].shape(), .dt = scr[0].dtype },
                        .{ .dims = scr[1].shape(), .dt = scr[1].dtype },
                        .{ .dims = scr[2].shape(), .dt = scr[2].dtype },
                        sdpa_spec,
                    }, RunnerSdpaMlx.run, args) catch return failErr("mlx_fast_sdpa: fused SDPA dispatch with scratch failed");
                    outs[0].release();
                    outs[1].release();
                    outs[2].release();
                    break :blk_scr outs[3];
                } else encodeOpAlloc1(&.{ qb, kb, vb }, sdpa_spec, RunnerSdpaMlx.run, args) catch return failErr("mlx_fast_sdpa: fused SDPA dispatch failed");
            };
            defer out.release();
            if (raw_dt != .bfloat16) {
                const casted = castBox(out, raw_dt) catch return failErr("mlx_fast_sdpa: failed to cast output");
                assignResult(res, casted);
                return 0;
            }
            assignRetained(res, out);
            return 0;
        }
    }

    if (D > 256) {
        return failErr("mlx_fast_sdpa: head dim > 256 with window_size or sinks is not supported");
    }

    const gen_sdpa_spec: OutputSpec = .{ .dims = qb.meta().shapeSlice(), .dt = work_dt };

    // General masked / sinks / f32 SDPA path (e.g. DFlash2 tree mask!)
    var mask_kind: u32 = if (is_causal) 1 else 0;
    var m_sb: i64 = 0;
    var m_sh: i64 = 0;
    var m_sq: i64 = 0;
    var m_sk: i64 = 0;
    var mask_box: ?*ArrayBox = null;
    defer if (mask_box) |m| m.release();
    if (has_mask_arr) {
        const mb = mb_raw.?;
        if (mb.meta().dtype == .bool_) {
            mask_kind = 2;
            mb.retain();
            mask_box = mb;
        } else if (mb.meta().dtype == .bfloat16) {
            mask_kind = 4;
            mb.retain();
            mask_box = mb;
        } else {
            mask_kind = 3;
            mask_box = castBox(mb, .float32) catch return failErr("mlx_fast_sdpa: failed to cast mask to float32");
        }
        const mt = (mask_box.?.gpuTensor() catch return failErr("mlx_fast_sdpa: failed to resolve mask GPU tensor"));
        const m_nd = mt.ndim;
        if (m_nd >= 1) m_sk = if (mt.shape[m_nd - 1] == @as(i32, @intCast(SK))) mt.strides[m_nd - 1] else 0;
        if (m_nd >= 2) m_sq = if (mt.shape[m_nd - 2] == @as(i32, @intCast(SQ))) mt.strides[m_nd - 2] else 0;
        if (m_nd >= 3) m_sh = if (mt.shape[m_nd - 3] == @as(i32, @intCast(HQ))) mt.strides[m_nd - 3] else 0;
        if (m_nd >= 4) m_sb = if (mt.shape[m_nd - 4] == @as(i32, @intCast(B))) mt.strides[m_nd - 4] else 0;
    }

    var sink_box: ?*ArrayBox = null;
    defer if (sink_box) |s_b| s_b.release();
    if (has_sinks) {
        const sc = castBox(sb_raw.?, .float32) catch return failErr("mlx_fast_sdpa: failed to cast sinks to float32");
        defer sc.release();
        sink_box = ensureContiguousBox(sc) catch return failErr("mlx_fast_sdpa: failed to make sinks contiguous");
    }

    const params: QsMaskedSdpaParams = .{
        .B = B,
        .HQ = HQ,
        .HKV = HKV,
        .SQ = SQ,
        .SK = SK,
        .D = D,
        .mask_kind = mask_kind,
        .window_size = @intCast(@max(window_size, 0)),
        .has_sinks = if (sink_box != null) 1 else 0,
        .scale = scale,
        .causal_offset = causal_offset,
        .k_sb = kb.meta().strides[0],
        .k_sh = kb.meta().strides[1],
        .k_ss = kb.meta().strides[2],
        .v_sb = vb.meta().strides[0],
        .v_sh = vb.meta().strides[1],
        .v_ss = vb.meta().strides[2],
        .m_sb = m_sb,
        .m_sh = m_sh,
        .m_sq = m_sq,
        .m_sk = m_sk,
    };
    const use_mlx_masked = work_dt == .bfloat16 or (work_dt == .float32 and SQ <= 8);
    const mt = if (mask_box) |m| (m.gpuTensor() catch return failErr("mlx_fast_sdpa: failed to resolve mask GPU tensor")) else (qb.gpuTensor() catch return failErr("mlx_fast_sdpa: failed to resolve queries GPU tensor"));
    const st = if (sink_box) |sb| (sb.gpuTensor() catch return failErr("mlx_fast_sdpa: failed to resolve sinks GPU tensor")) else (qb.gpuTensor() catch return failErr("mlx_fast_sdpa: failed to resolve queries GPU tensor"));
    var ins_buf: [5]*ArrayBox = undefined;
    var n_ins: usize = 0;
    ins_buf[n_ins] = qb; n_ins += 1;
    ins_buf[n_ins] = kb; n_ins += 1;
    ins_buf[n_ins] = vb; n_ins += 1;
    if (mask_box) |m| { ins_buf[n_ins] = m; n_ins += 1; }
    if (sink_box) |sb| { ins_buf[n_ins] = sb; n_ins += 1; }

    // Match Stock MLX `scaled_dot_product_attention.cpp:1934-1936`: use 2-pass vector attention
    // for masked/sinks BF16 SDPA when `SQ <= 8` and `SK >= 1024` (Max/Ultra) or `HKV < HQ && SK >= 4096`.
    const out: *ArrayBox = if (work_dt == .bfloat16 and use_mlx_masked and SQ <= 8 and root.mlx_nax_sdpa.shouldUseMlxSdpa2Pass(ctx_sdpa.dev.info, HQ, HKV, SK)) blk_m2p: {
        const gqa_factor: u32 = HQ / HKV;
        const blocks = root.mlx_nax_sdpa.stockSdpa2PassBlocks(root.mlx_nax_sdpa.stockArchChar(ctx_sdpa.dev.info), gqa_factor, SQ, SK, window_size, is_causal);
        var params_2p = params;
        params_2p.n_splits = blocks;
        const pm_dims = [_]i32{ @intCast(B * HQ), @intCast(SQ), @intCast(blocks) };
        const po_dims = [_]i32{ @intCast(B * HQ), @intCast(SQ), @intCast(blocks), @intCast(D) };
        const RunnerMasked2P1 = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, qt: ext.Tensor, kt: ext.Tensor, vt: ext.Tensor, m_t: ext.Tensor, s_t: ext.Tensor, p: QsMaskedSdpaParams) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_sdpa_masked_mlx_2pass_1_bf16");
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(qt, 0);
                try enc.setTensorReadOnly(kt, 1);
                try enc.setTensorReadOnly(vt, 2);
                try enc.setTensorReadOnly(m_t, 3);
                try enc.setTensorReadOnly(s_t, 4);
                try enc.setTensor(outs[0].outputTensor(), 5);
                try enc.setTensor(outs[1].outputTensor(), 6);
                try enc.setTensor(outs[2].outputTensor(), 7);
                try enc.setValue(QsMaskedSdpaParams, &p, 8);
                const gqa_u = p.HQ / p.HKV;
                const tg_y: u32 = @min(gqa_u, 8);
                const gx = ceilDiv(p.HQ, tg_y);
                try enc.dispatchThreadgroups(.{ gx, p.B * p.SQ, p.n_splits }, .{ 32, tg_y, 1 });
            }
        };
        const RunnerMasked2P2 = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, pot: ext.Tensor, pmt: ext.Tensor, plt: ext.Tensor, p: QsMaskedSdpaParams) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_sdpa_masked_mlx_2pass_2_bf16");
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(pot, 0);
                try enc.setTensorReadOnly(pmt, 1);
                try enc.setTensorReadOnly(plt, 2);
                try enc.setTensor(outs[0].outputTensor(), 3);
                try enc.setValue(QsMaskedSdpaParams, &p, 4);
                try enc.dispatchThreadgroups(.{ p.SQ, p.HQ, p.B }, .{ 1024, 1, 1 });
            }
        };
        const p1_outs = encodeOpAllocN(3, ins_buf[0..n_ins], .{
            .{ .dims = &po_dims, .dt = .bfloat16 },
            .{ .dims = &pm_dims, .dt = .float32 },
            .{ .dims = &pm_dims, .dt = .float32 },
        }, RunnerMasked2P1.run, .{
            (qb.gpuTensor() catch return failErr("mlx_fast_sdpa: failed to resolve queries GPU tensor")),
            (kb.gpuTensor() catch return failErr("mlx_fast_sdpa: failed to resolve keys GPU tensor")),
            (vb.gpuTensor() catch return failErr("mlx_fast_sdpa: failed to resolve values GPU tensor")),
            mt,
            st,
            params_2p,
        }) catch return failErr("mlx_fast_sdpa: masked 2-pass stage 1 dispatch failed");
        defer {
            p1_outs[0].release();
            p1_outs[1].release();
            p1_outs[2].release();
        }
        break :blk_m2p encodeOpAlloc1(&.{ p1_outs[0], p1_outs[1], p1_outs[2] }, gen_sdpa_spec, RunnerMasked2P2.run, .{ p1_outs[0].outputTensor(), p1_outs[1].outputTensor(), p1_outs[2].outputTensor(), params_2p }) catch return failErr("mlx_fast_sdpa: masked 2-pass stage 2 dispatch failed");
    } else blk_m1p: {
        const fn_name: [:0]const u8 = if (use_mlx_masked and work_dt == .float32) "qs_sdpa_masked_mlx_f32" else if (use_mlx_masked) "qs_sdpa_masked_mlx_bf16" else if (work_dt == .bfloat16) "qs_sdpa_masked_bf16" else "qs_sdpa_masked_f32";
        const tg_x: u32 = if (use_mlx_masked) 1024 else 32;
        const RunnerMasked = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, qt: ext.Tensor, kt: ext.Tensor, vt: ext.Tensor, m_t: ext.Tensor, s_t: ext.Tensor, p: QsMaskedSdpaParams, nm: [:0]const u8, tgx: u32) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, nm);
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(qt, 0);
                try enc.setTensorReadOnly(kt, 1);
                try enc.setTensorReadOnly(vt, 2);
                try enc.setTensorReadOnly(m_t, 3);
                try enc.setTensorReadOnly(s_t, 4);
                try enc.setTensor(outs[0].outputTensor(), 5);
                try enc.setValue(QsMaskedSdpaParams, &p, 6);
                try enc.dispatchThreadgroups(.{ p.SQ, p.HQ, p.B }, .{ tgx, 1, 1 });
            }
        };
        break :blk_m1p encodeOpAlloc1(ins_buf[0..n_ins], gen_sdpa_spec, RunnerMasked.run, .{
            (qb.gpuTensor() catch return failErr("mlx_fast_sdpa: failed to resolve queries GPU tensor")),
            (kb.gpuTensor() catch return failErr("mlx_fast_sdpa: failed to resolve keys GPU tensor")),
            (vb.gpuTensor() catch return failErr("mlx_fast_sdpa: failed to resolve values GPU tensor")),
            mt,
            st,
            params,
            fn_name,
            tg_x,
        }) catch return failErr("mlx_fast_sdpa: masked SDPA dispatch failed");
    };
    defer out.release();

    if (work_dt != qb_raw.meta().dtype) {
        const casted = castBox(out, qb_raw.meta().dtype) catch return failErr("mlx_fast_sdpa: failed to cast output");
        assignResult(res, casted);
        return 0;
    }
    assignRetained(res, out);
    return 0;
}

// ── Deterministic Threefry2x32-20 PRNG API ────────────────────────────────────

fn splitRandomKey(key: [2]u32) [4]u32 {
    const rotations = [_]u5{ 13, 15, 26, 6, 17, 29, 16, 24 };
    const keys = [_]u32{ key[0], key[1], key[0] ^ key[1] ^ 0x1bd11bda };
    var result: [4]u32 = undefined;
    for (0..2) |lane| {
        var x = key[0] +% @as(u32, @intCast(lane));
        var y = key[1] +% @as(u32, @intCast(lane + 2));
        for (0..20) |round| {
            x +%= y;
            y = std.math.rotl(u32, y, rotations[round % 8]) ^ x;
            if (round % 4 == 3) {
                const step = round / 4 + 1;
                x +%= keys[step % 3];
                y +%= keys[(step + 1) % 3] +% @as(u32, @intCast(step));
            }
        }
        result[lane] = x;
        result[lane + 2] = y;
    }
    return result;
}

fn resolveRandomKey(key: mlx_array) ext.Error!*ArrayBox {
    if (deviceBoxFromArr("resolveRandomKey", key)) |kb| {
        if (kb.storage != .empty) {
            if (kb.meta().dtype != .uint32 or kb.meta().ndim != 1 or kb.meta().shape[0] != 2) return ext.Error.InvalidShape;
            return ensureContiguousBox(kb);
        }
    }
    var current = g_rng_seed.load(.monotonic);
    const words = while (true) {
        const keys = splitRandomKey(.{ @truncate(current >> 32), @truncate(current) });
        const next = (@as(u64, keys[0]) << 32) | keys[1];
        current = g_rng_seed.cmpxchgWeak(current, next, .monotonic, .monotonic) orelse break [_]u32{ keys[2], keys[3] };
    };
    const sh = [_]c_int{2};
    const a = mlx_array_new_data(&words, &sh, 1, .uint32);
    return deviceBoxFromArr("resolveRandomKey", a) orelse ext.Error.OutOfMemory;
}

pub fn mlx_random_seed(seed: u64) callconv(.c) c_int {
    g_rng_seed.store(seed, .monotonic);
    return 0;
}

pub fn mlx_random_key(res: *mlx_array, seed: u64) callconv(.c) c_int {
    const words = [_]u32{ @truncate(seed >> 32), @truncate(seed) };
    const sh = [_]c_int{2};
    const arr = mlx_array_new_data(&words, &sh, 1, .uint32);
    if (arr.ctx == null) return -1;
    assignResult(res, deviceBoxFromArr("random_key", arr).?);
    return 0;
}

pub fn mlx_random_split(res_0: *mlx_array, res_1: *mlx_array, key: mlx_array, _: mlx_stream) callconv(.c) c_int {
    const kb = resolveRandomKey(key) catch return -1;
    defer kb.release();
    ensureHostReadable(kb) catch return -1;
    const p = kb.hostPtrAfterEnsure() orelse return -1;
    const k0 = std.mem.readInt(u32, p[0..4], .little);
    const k1 = std.mem.readInt(u32, p[4..8], .little);
    const out4 = splitRandomKey(.{ k0, k1 });
    const sh = [_]c_int{2};
    const a0 = mlx_array_new_data(&[_]u32{ out4[0], out4[1] }, &sh, 1, .uint32);
    if (a0.ctx == null) return -1;
    const a1 = mlx_array_new_data(&[_]u32{ out4[2], out4[3] }, &sh, 1, .uint32);
    if (a1.ctx == null) {
        _ = mlx_array_free(a0);
        return -1;
    }
    assignResult(res_0, deviceBoxFromArr("random_split", a0).?);
    assignResult(res_1, deviceBoxFromArr("random_split", a1).?);
    return 0;
}

pub fn mlx_random_bits(res: *mlx_array, shape: ?[*]const c_int, shape_num: usize, width: c_int, key: mlx_array, _: mlx_stream) callconv(.c) c_int {
    if (shape_num > ext.types.MAX_DIMS) return -1;
    const dt: ext.DType = switch (width) {
        1 => .uint8,
        2 => .uint16,
        4 => .uint32,
        else => return -1,
    };
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    if (shape_num > 0) {
        const sp = shape orelse return -1;
        for (0..shape_num) |i| {
            if (sp[i] < 0) return -1;
            dims[i] = sp[i];
        }
    }
    const kb = resolveRandomKey(key) catch return -1;
    defer kb.release();
    const out_tmp = ext.Tensor.initContiguous(null, 0, null, dims[0..shape_num], dt) catch return -1;
    const total: u32 = std.math.cast(u32, out_tmp.elemCount()) orelse return -1;
    const out: *ArrayBox = if (total > 0) blk: {
        const params: QsRandomParams = .{ .total = total, .mode = 0, .dt = @intFromEnum(dt), .flags = 0 };
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, kt: ext.Tensor, p: QsRandomParams) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_threefry_gen");
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(kt, 0);
                try enc.setTensorReadOnly(kt, 1);
                try enc.setTensorReadOnly(kt, 2);
                try enc.setTensor(outs[0].outputTensor(), 3);
                try enc.setValue(QsRandomParams, &p, 4);
                try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
            }
        };
        break :blk encodeOpAlloc1(&.{kb}, .{ .dims = dims[0..shape_num], .dt = dt }, Runner.run, .{ (kb.gpuTensor() catch return -1), params }) catch return -1;
    } else allocOutputBox(dims[0..shape_num], dt) catch return -1;
    assignResult(res, out);
    return 0;
}

fn captureRandomKey(key: mlx_array) ext.Error!LazyKey {
    if (deviceBoxFromArr("captureRandomKey", key)) |kb| {
        if (kb.storage != .empty) {
            const km = kb.meta();
            if (km.dtype != .uint32 or km.ndim != 1 or km.shape[0] != 2) return ext.Error.InvalidShape;
            if (!kb.isLazy() and km.isRowContiguous() and !kb.rootBox().hasWriteEpochInActiveRuntime()) {
                if (kb.hostPtrAfterEnsure()) |p| {
                    return .{ .words = .{
                        std.mem.readInt(u32, p[0..4], .little),
                        std.mem.readInt(u32, p[4..8], .little),
                    } };
                }
            }
            kb.retain();
            return .{ .box = kb };
        }
    }
    var current = g_rng_seed.load(.monotonic);
    const words = while (true) {
        const keys = splitRandomKey(.{ @truncate(current >> 32), @truncate(current) });
        const next = (@as(u64, keys[0]) << 32) | keys[1];
        current = g_rng_seed.cmpxchgWeak(current, next, .monotonic, .monotonic) orelse break [_]u32{ keys[2], keys[3] };
    };
    return .{ .words = words };
}

fn canBroadcastInto(src_meta: TensorMeta, target_dims: []const i32) bool {
    if (src_meta.ndim > target_dims.len) return false;
    const lead = target_dims.len - src_meta.ndim;
    for (0..src_meta.ndim) |i| {
        const sd = src_meta.shape[i];
        const td = target_dims[lead + i];
        if (sd != td and sd != 1) return false;
    }
    return true;
}

fn captureUniformBound(bound: *ArrayBox, target_dt: ext.DType, target_ndim: usize) ext.Error!LazyUniformBound {
    if (bound.meta().elemCount() == 1 and
        bound.meta().ndim <= target_ndim and
        !bound.isLazy() and
        !bound.rootBox().hasWriteEpochInActiveRuntime() and
        bound.hostPtrAfterEnsure() != null)
    {
        const bits = try readScalarBitsAsDType(bound.toLogical(), target_dt);
        return .{ .scalar_bits = bits };
    }
    bound.retain();
    return .{ .box = bound };
}

fn materializeLazyKeyBox(key: LazyKey) ext.Error!*ArrayBox {
    switch (key) {
        .words => |w| {
            const sh = [_]c_int{2};
            const a = mlx_array_new_data(&w, &sh, 1, .uint32);
            return deviceBoxFromArr("materializeLazyKeyBox", a) orelse ext.Error.OutOfMemory;
        },
        .box => |b| return ensureContiguousBox(b),
    }
}

fn materializeUniformBoundBox(
    bound: LazyUniformBound,
    dims: []const i32,
    dt: ext.DType,
    scalar_flag: u32,
    flags: *u32,
) ext.Error!*ArrayBox {
    switch (bound) {
        .scalar_bits => |bits| {
            flags.* |= scalar_flag;
            return allocFillBoxConstant(&.{}, dt, 0.0, bits);
        },
        .box => |b| {
            const b_t = try castBox(b, dt);
            defer b_t.release();
            if (b_t.meta().elemCount() == 1 and b_t.meta().ndim <= dims.len) {
                flags.* |= scalar_flag;
                return ensureContiguousBox(b_t);
            }
            var b_b = mlx_array_new();
            defer _ = mlx_array_free(b_b);
            if (mlx_broadcast_to(&b_b, arrFromBox(b_t), @ptrCast(dims.ptr), dims.len, gpuStream()) != 0) {
                return ext.Error.InvalidShape;
            }
            return ensureContiguousBox(deviceBoxFromArr("materializeUniformBoundBox", b_b).?);
        },
    }
}

fn materializeRandomUniform(
    dims: []const i32,
    dt: ext.DType,
    key: LazyKey,
    low: LazyUniformBound,
    high: LazyUniformBound,
) ext.Error!*ArrayBox {
    const out_tmp = try ext.Tensor.initContiguous(null, 0, null, dims, dt);
    const total: u32 = std.math.cast(u32, out_tmp.elemCount()) orelse return ext.Error.InvalidShape;
    if (total == 0) return allocOutputBox(dims, dt);

    const kb = try materializeLazyKeyBox(key);
    defer kb.release();
    var flags: u32 = 0;
    const lo_c = try materializeUniformBoundBox(low, dims, dt, 1, &flags);
    defer lo_c.release();
    const hi_c = try materializeUniformBoundBox(high, dims, dt, 2, &flags);
    defer hi_c.release();

    const params: QsRandomParams = .{ .total = total, .mode = 1, .dt = @intFromEnum(dt), .flags = flags };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, kt: ext.Tensor, lot: ext.Tensor, hit: ext.Tensor, p: QsRandomParams) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_threefry_gen");
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(kt, 0);
            try enc.setTensorReadOnly(lot, 1);
            try enc.setTensorReadOnly(hit, 2);
            try enc.setTensor(outs[0].outputTensor(), 3);
            try enc.setValue(QsRandomParams, &p, 4);
            try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
        }
    };
    return encodeOpAlloc1(&.{ kb, lo_c, hi_c }, .{ .dims = dims, .dt = dt }, Runner.run, .{
        try kb.gpuTensor(),
        try lo_c.gpuTensor(),
        try hi_c.gpuTensor(),
        params,
    });
}

fn materializeRandomNormal(
    dims: []const i32,
    dt: ext.DType,
    key: LazyKey,
    loc: f32,
    scale: f32,
) ext.Error!*ArrayBox {
    const out_tmp = try ext.Tensor.initContiguous(null, 0, null, dims, dt);
    const total: u32 = std.math.cast(u32, out_tmp.elemCount()) orelse return ext.Error.InvalidShape;
    if (total == 0) return allocOutputBox(dims, dt);

    const kb = try materializeLazyKeyBox(key);
    defer kb.release();

    const sqrt2_f32: f32 = 1.4142135623730951;
    const has_loc: bool = (loc != 0.0);
    const has_scale: bool = (scale != 1.0);
    // Stock MLX random.h:107-110 + random.cpp:222-230:
    // Round loc and scale in target dtype T and compute applied_scale = T(sqrt(2)) * T(scale) in T.
    const loc_t: f32 = switch (dt) {
        .bfloat16 => ext.types.bf16ToF32(ext.types.f32ToBf16(loc)),
        .float16 => @floatCast(@as(f16, @floatCast(loc))),
        else => loc,
    };
    const applied_scale_t: f32 = switch (dt) {
        .bfloat16 => blk_s: {
            const s2 = ext.types.bf16ToF32(ext.types.f32ToBf16(sqrt2_f32));
            if (!has_scale) break :blk_s s2;
            const sc = ext.types.bf16ToF32(ext.types.f32ToBf16(scale));
            break :blk_s ext.types.bf16ToF32(ext.types.f32ToBf16(s2 * sc));
        },
        .float16 => blk_s: {
            const s2: f16 = @floatCast(sqrt2_f32);
            if (!has_scale) break :blk_s @floatCast(s2);
            const sc: f16 = @floatCast(scale);
            break :blk_s @floatCast(@as(f16, @floatCast(@as(f32, @floatCast(s2)) * @as(f32, @floatCast(sc)))));
        },
        else => if (has_scale) sqrt2_f32 * scale else sqrt2_f32,
    };
    const params: QsRandomParams = .{
        .total = total,
        .mode = 2,
        .dt = @intFromEnum(dt),
        .flags = if (has_loc) 1 else 0,
        .loc = loc_t,
        .scale = applied_scale_t,
    };
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, kt: ext.Tensor, p: QsRandomParams, n_samples: u32) ext.Error!void {
            const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_threefry_gen");
            enc.setPipeline(pso);
            try enc.setTensorReadOnly(kt, 0);
            try enc.setTensorReadOnly(kt, 1);
            try enc.setTensorReadOnly(kt, 2);
            try enc.setTensor(outs[0].outputTensor(), 3);
            try enc.setValue(QsRandomParams, &p, 4);
            try enc.dispatchThreads(.{ n_samples, 1, 1 }, .{ @min(n_samples, 256), 1, 1 });
        }
    };
    return encodeOpAlloc1(&.{kb}, .{ .dims = dims, .dt = dt }, Runner.run, .{ try kb.gpuTensor(), params, total });
}

pub fn mlx_random_uniform(
    res: *mlx_array,
    low: mlx_array,
    high: mlx_array,
    shape: ?[*]const c_int,
    shape_num: usize,
    dtype: mlx_dtype,
    key: mlx_array,
    _: mlx_stream,
) callconv(.c) c_int {
    if (shape_num > ext.types.MAX_DIMS) return -1;
    const dt = toQsDType(dtype) catch return -1;
    if (!isFloatDType(dt)) return -1;
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    if (shape_num > 0) {
        const sp = shape orelse return -1;
        for (0..shape_num) |i| {
            if (sp[i] < 0) return -1;
            dims[i] = sp[i];
        }
    }
    const lo_raw = deviceBoxFromArr("random_uniform", low) orelse return -1;
    const hi_raw = deviceBoxFromArr("random_uniform", high) orelse return -1;
    if (lo_raw.storage == .empty or hi_raw.storage == .empty) return -1;
    const out_tmp = ext.Tensor.initContiguous(null, 0, null, dims[0..shape_num], dt) catch return -1;
    const total: u32 = std.math.cast(u32, out_tmp.elemCount()) orelse return -1;
    if (total > 0 and (!canBroadcastInto(lo_raw.meta(), dims[0..shape_num]) or
        !canBroadcastInto(hi_raw.meta(), dims[0..shape_num])))
    {
        return -1;
    }

    const key_cap = captureRandomKey(key) catch return -1;
    const lo_cap = captureUniformBound(lo_raw, dt, shape_num) catch {
        key_cap.deinit();
        return -1;
    };
    const hi_cap = captureUniformBound(hi_raw, dt, shape_num) catch {
        lo_cap.deinit();
        key_cap.deinit();
        return -1;
    };

    if (tls_session == null) {
        const spec = std.heap.c_allocator.create(LazyInitSpec) catch {
            hi_cap.deinit();
            lo_cap.deinit();
            key_cap.deinit();
            return -1;
        };
        spec.* = .{ .op = .{ .uniform = .{ .key = key_cap, .low = lo_cap, .high = hi_cap } } };
        const out = makeLazyInitBox(dims[0..shape_num], dt, spec) catch {
            spec.deinit();
            return -1;
        };
        assignResult(res, out);
        return 0;
    }

    defer {
        hi_cap.deinit();
        lo_cap.deinit();
        key_cap.deinit();
    }
    const out = materializeRandomUniform(dims[0..shape_num], dt, key_cap, lo_cap, hi_cap) catch return -1;
    assignResult(res, out);
    return 0;
}

/// Stock normal's float32 erfinv samples via main's qs_threefry_gen mode 2 (scale=1, flags=0).
fn normalSamplesF32FromKeyBox(res: *mlx_array, dims: []const i32, kb: *ArrayBox) ext.Error!void {
    const out_tmp = try ext.Tensor.initContiguous(null, 0, null, dims, .float32);
    const total: u32 = std.math.cast(u32, out_tmp.elemCount()) orelse return ext.Error.InvalidShape;
    const out: *ArrayBox = if (total > 0) blk: {
        const params: QsRandomParams = .{ .total = total, .mode = 2, .dt = @intFromEnum(ext.DType.float32), .flags = 0, .loc = 0.0, .scale = 1.0 };
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, kt: ext.Tensor, p: QsRandomParams) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_threefry_gen");
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(kt, 0);
                try enc.setTensorReadOnly(kt, 1);
                try enc.setTensorReadOnly(kt, 2);
                try enc.setTensor(outs[0].outputTensor(), 3);
                try enc.setValue(QsRandomParams, &p, 4);
                try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
            }
        };
        break :blk try encodeOpAlloc1(&.{kb}, .{ .dims = dims, .dt = .float32 }, Runner.run, .{ try kb.gpuTensor(), params });
    } else try allocOutputBox(dims, .float32);
    assignResult(res, out);
}

fn materializeRandomNormalBroadcast(
    dims: []const i32,
    dt: ext.DType,
    key: LazyKey,
    loc_box: ?*ArrayBox,
    scale_box: ?*ArrayBox,
) ext.Error!*ArrayBox {
    const s = gpuStream();
    const mlx_dt = fromQsDType(dt);
    const kb = try materializeLazyKeyBox(key);
    defer kb.release();

    var raw = mlx_array_new();
    defer _ = mlx_array_free(raw);
    try normalSamplesF32FromKeyBox(&raw, dims, kb);
    var samples = mlx_array_new();
    defer _ = mlx_array_free(samples);
    if (mlx_astype(&samples, raw, mlx_dt, s) != 0) return ext.Error.InvalidShape;
    var applied = floatScalar(std.math.sqrt2, dt);
    if (applied.ctx == null) return ext.Error.OutOfMemory;
    defer _ = mlx_array_free(applied);
    if (scale_box) |sb| {
        var sc = mlx_array_new();
        defer _ = mlx_array_free(sc);
        if (mlx_astype(&sc, arrFromBox(sb), mlx_dt, s) != 0) return ext.Error.InvalidShape;
        var prod = mlx_array_new();
        defer _ = mlx_array_free(prod);
        if (mlx_multiply(&prod, applied, sc, s) != 0) return ext.Error.InvalidShape;
        if (mlx_array_set(&applied, prod) != 0) return ext.Error.InvalidShape;
    }
    var out_arr = mlx_array_new();
    defer _ = mlx_array_free(out_arr);
    if (loc_box) |lb| {
        var scaled = mlx_array_new();
        defer _ = mlx_array_free(scaled);
        if (mlx_multiply(&scaled, applied, samples, s) != 0) return ext.Error.InvalidShape;
        var lc = mlx_array_new();
        defer _ = mlx_array_free(lc);
        if (mlx_astype(&lc, arrFromBox(lb), mlx_dt, s) != 0) return ext.Error.InvalidShape;
        if (mlx_add(&out_arr, lc, scaled, s) != 0) return ext.Error.InvalidShape;
    } else {
        if (mlx_multiply(&out_arr, applied, samples, s) != 0) return ext.Error.InvalidShape;
    }
    const out_box = deviceBoxFromArr("materializeRandomNormalBroadcast", out_arr) orelse return ext.Error.InvalidShape;
    out_box.retain();
    return out_box;
}

/// A 0-d array of v in a float dtype, rounded as stock's array(v, dtype) rounds (bfloat16 through
/// float32).
fn floatScalar(v: f64, dt: ext.DType) mlx_array {
    const empty_sh = [_]c_int{};
    return switch (dt) {
        .bfloat16 => blk: {
            const bits: u16 = ext.types.f32ToBf16(@floatCast(v));
            break :blk mlx_array_new_data(@ptrCast(&bits), &empty_sh, 0, .bfloat16);
        },
        .float16 => blk: {
            const h: f16 = @floatCast(v);
            break :blk mlx_array_new_data(@ptrCast(&h), &empty_sh, 0, .float16);
        },
        else => blk: {
            const f: f32 = @floatCast(v);
            break :blk mlx_array_new_data(@ptrCast(&f), &empty_sh, 0, .float32);
        },
    };
}

/// stock's broadcast_shapes(shape, b) == shape: b has no more dimensions than shape, and each of
/// its dimensions, aligned right, is 1 or equal.
fn broadcastsInto(b: *const ArrayBox, dims: []const i32) bool {
    return canBroadcastInto(b.meta(), dims);
}

/// Stock's normal (random.cpp), the one owner of normal sampling: the float32 samples cast to
/// dtype, times sqrt(2) in dtype (times scale cast to dtype, when given), plus loc cast to dtype
/// (when given). Each step is one op rounding to dtype, as in stock. loc and scale must broadcast
/// into shape.
pub fn mlx_random_normal_broadcast(
    res: *mlx_array,
    shape: ?[*]const c_int,
    shape_num: usize,
    dtype: mlx_dtype,
    loc: mlx_array,
    scale: mlx_array,
    key: mlx_array,
    s: mlx_stream,
) callconv(.c) c_int {
    if (shape_num > ext.types.MAX_DIMS) return failErr("[normal] the shape has too many dimensions");
    const dt = toQsDType(dtype) catch return failErr("[normal] float64 and complex64 samples are not supported on the GPU");
    if (!isFloatDType(dt)) return failErr("[normal] Only floating point and complex64 types are supported.");
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    if (shape_num > 0) {
        const sp = shape orelse return failErr("[normal] the shape pointer is null");
        for (0..shape_num) |i| {
            if (sp[i] < 0) return failErr("[normal] the shape has a negative dimension");
            dims[i] = sp[i];
        }
    }
    const loc_box: ?*ArrayBox = if (deviceBoxFromArr("random_normal_broadcast", loc)) |b| (if (b.storage == .empty) null else b) else null;
    const scale_box: ?*ArrayBox = if (deviceBoxFromArr("random_normal_broadcast", scale)) |b| (if (b.storage == .empty) null else b) else null;
    if (loc_box) |b| if (!broadcastsInto(b, dims[0..shape_num])) return failErr("[normal] Cannot generate random values of the shape from the broadcasted shape of loc");
    if (scale_box) |b| if (!broadcastsInto(b, dims[0..shape_num])) return failErr("[normal] Cannot generate random values of the shape from the broadcasted shape of scale");

    if (loc_box == null and scale_box == null) {
        return mlx_random_normal(res, shape, shape_num, dtype, 0.0, 1.0, key, s);
    }

    const out_tmp = ext.Tensor.initContiguous(null, 0, null, dims[0..shape_num], dt) catch return -1;
    _ = std.math.cast(u32, out_tmp.elemCount()) orelse return -1;

    const key_cap = captureRandomKey(key) catch return -1;
    if (tls_session == null) {
        const spec = std.heap.c_allocator.create(LazyInitSpec) catch {
            key_cap.deinit();
            return -1;
        };
        if (loc_box) |b| b.retain();
        if (scale_box) |b| b.retain();
        spec.* = .{ .op = .{ .normal = .{ .key = key_cap, .loc_box = loc_box, .scale_box = scale_box } } };
        const out = makeLazyInitBox(dims[0..shape_num], dt, spec) catch {
            spec.deinit();
            return -1;
        };
        assignResult(res, out);
        return 0;
    }

    defer key_cap.deinit();
    const out = materializeRandomNormalBroadcast(dims[0..shape_num], dt, key_cap, loc_box, scale_box) catch return -1;
    assignResult(res, out);
    return 0;
}

/// Stock's float overload (random.h): loc 0 and scale 1 are absent, others are 0-d arrays in dtype.
pub fn mlx_random_normal(
    res: *mlx_array,
    shape: ?[*]const c_int,
    shape_num: usize,
    dtype: mlx_dtype,
    loc: f32,
    scale: f32,
    key: mlx_array,
    _: mlx_stream,
) callconv(.c) c_int {
    if (shape_num > ext.types.MAX_DIMS) return failErr("[normal] the shape has too many dimensions");
    const dt = toQsDType(dtype) catch return failErr("[normal] float64 and complex64 samples are not supported on the GPU");
    if (!isFloatDType(dt)) return failErr("[normal] Only floating point and complex64 types are supported.");
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    if (shape_num > 0) {
        const sp = shape orelse return failErr("[normal] the shape pointer is null");
        for (0..shape_num) |i| {
            if (sp[i] < 0) return failErr("[normal] the shape has a negative dimension");
            dims[i] = sp[i];
        }
    }
    const out_tmp = ext.Tensor.initContiguous(null, 0, null, dims[0..shape_num], dt) catch return -1;
    _ = std.math.cast(u32, out_tmp.elemCount()) orelse return -1;

    const key_cap = captureRandomKey(key) catch return -1;
    if (tls_session == null) {
        const spec = std.heap.c_allocator.create(LazyInitSpec) catch {
            key_cap.deinit();
            return -1;
        };
        spec.* = .{ .op = .{ .normal = .{ .key = key_cap, .loc = loc, .scale = scale } } };
        const out = makeLazyInitBox(dims[0..shape_num], dt, spec) catch {
            spec.deinit();
            return -1;
        };
        assignResult(res, out);
        return 0;
    }

    defer key_cap.deinit();
    const out = materializeRandomNormal(dims[0..shape_num], dt, key_cap, loc, scale) catch return -1;
    assignResult(res, out);
    return 0;
}

pub fn mlx_random_randint(
    res: *mlx_array,
    low: mlx_array,
    high: mlx_array,
    shape: ?[*]const c_int,
    shape_num: usize,
    dtype: mlx_dtype,
    key: mlx_array,
    _: mlx_stream,
) callconv(.c) c_int {
    if (shape_num > ext.types.MAX_DIMS) return -1;
    const dt = toQsDType(dtype) catch return -1;
    if (dt != .int32 and dt != .uint32) return -1;
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    if (shape_num > 0) {
        const sp = shape orelse return -1;
        for (0..shape_num) |i| {
            if (sp[i] < 0) return -1;
            dims[i] = sp[i];
        }
    }
    const kb = resolveRandomKey(key) catch return -1;
    defer kb.release();
    const lo_raw = deviceBoxFromArr("random_randint", low) orelse return -1;
    const hi_raw = deviceBoxFromArr("random_randint", high) orelse return -1;
    const lo_i = castBox(lo_raw, .int32) catch return -1;
    defer lo_i.release();
    const hi_i = castBox(hi_raw, .int32) catch return -1;
    defer hi_i.release();
    const lo_c = ensureContiguousBox(lo_i) catch return -1;
    defer lo_c.release();
    const hi_c = ensureContiguousBox(hi_i) catch return -1;
    defer hi_c.release();

    const out_tmp = ext.Tensor.initContiguous(null, 0, null, dims[0..shape_num], dt) catch return -1;
    const total: u32 = std.math.cast(u32, out_tmp.elemCount()) orelse return -1;
    const out: *ArrayBox = if (total > 0) blk: {
        if ((lo_c.meta().elemCount() != 1 and lo_c.meta().elemCount() != total) or
            (hi_c.meta().elemCount() != 1 and hi_c.meta().elemCount() != total)) return -1;
        var flags: u32 = 0;
        if (lo_c.meta().elemCount() == 1) flags |= 1;
        if (hi_c.meta().elemCount() == 1) flags |= 2;
        const params: QsRandomParams = .{ .total = total, .mode = 3, .dt = @intFromEnum(dt), .flags = flags };
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, kt: ext.Tensor, lot: ext.Tensor, hit: ext.Tensor, p: QsRandomParams) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_threefry_gen");
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(kt, 0);
                try enc.setTensorReadOnly(lot, 1);
                try enc.setTensorReadOnly(hit, 2);
                try enc.setTensor(outs[0].outputTensor(), 3);
                try enc.setValue(QsRandomParams, &p, 4);
                try enc.dispatchThreads(.{ p.total, 1, 1 }, .{ @min(p.total, 256), 1, 1 });
            }
        };
        break :blk encodeOpAlloc1(&.{ kb, lo_c, hi_c }, .{ .dims = dims[0..shape_num], .dt = dt }, Runner.run, .{ (kb.gpuTensor() catch return -1), (lo_c.gpuTensor() catch return -1), (hi_c.gpuTensor() catch return -1), params }) catch return -1;
    } else allocOutputBox(dims[0..shape_num], dt) catch return -1;
    assignResult(res, out);
    return 0;
}

pub fn mlx_random_categorical(res: *mlx_array, logits: mlx_array, axis: c_int, key: mlx_array, _: mlx_stream) callconv(.c) c_int {
    const lb_raw = deviceBoxFromArr("random_categorical", logits) orelse return -1;
    if (lb_raw.storage == .empty or lb_raw.meta().ndim == 0) return -1;
    const lb_c = ensureContiguousBox(lb_raw) catch return -1;
    defer lb_c.release();
    const work_dt: ext.DType = if (lb_c.meta().dtype == .bfloat16) .bfloat16 else .float32;
    const lb = castBox(lb_c, work_dt) catch return -1;
    defer lb.release();
    const kb = resolveRandomKey(key) catch return -1;
    defer kb.release();

    const nd: usize = lb.meta().ndim;
    const ax = normAxis(axis, nd) orelse return -1;
    const oai = computeOuterAxisInner(lb.meta().shapeSlice(), ax);
    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    const out_nd = reduceOutputShape(lb.meta().shapeSlice(), ax, false, &out_dims);

    const out: *ArrayBox = if (oai.outer * oai.inner > 0 and oai.axis_len > 0) blk: {
        const params: QsCatParams = .{
            .outer = oai.outer,
            .axis_len = oai.axis_len,
            .inner = oai.inner,
            .is_bf16 = if (work_dt == .bfloat16) 1 else 0,
        };
        const Runner = struct {
            fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, lt: ext.Tensor, kt: ext.Tensor, p: QsCatParams) ext.Error!void {
                const pso = try getElemPso(ctx.dev, &ctx.pipelines, "qs_random_categorical");
                enc.setPipeline(pso);
                try enc.setTensorReadOnly(lt, 0);
                try enc.setTensorReadOnly(kt, 1);
                try enc.setTensor(outs[0].outputTensor(), 2);
                try enc.setValue(QsCatParams, &p, 3);
                try enc.dispatchThreadgroups(.{ p.outer * p.inner, 1, 1 }, .{ 256, 1, 1 });
            }
        };
        break :blk encodeOpAlloc1(&.{ lb, kb }, .{ .dims = out_dims[0..out_nd], .dt = .uint32 }, Runner.run, .{ (lb.gpuTensor() catch return -1), (kb.gpuTensor() catch return -1), params }) catch return -1;
    } else allocOutputBox(out_dims[0..out_nd], .uint32) catch return -1;
    assignResult(res, out);
    return 0;
}

// ── Custom Metal Kernel Drop-In ABI (`mlx_fast_metal_kernel*`) ───────────────

const KernelPsoKey = struct {
    ctx_id: u64,
    spec_key: u64,
};

const KernelPsoEntry = struct {
    ctx_id: u64,
    key: u64,
    pipe: ext.device.Pipeline,
};

const KernelBox = struct {
    name: []u8,
    input_names: [][]u8,
    output_names: [][]u8,
    source: []u8,
    header: []u8,
    ensure_row_contiguous: bool,
    atomic_outputs: bool,
    write_inputs: u32 = 0,
    applied: bool = false,
    shape_infos: [ext.types.MAX_METAL_BUFFERS]ext.custom_kernel.ShapeInfo = @splat(.{}),
    pso_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    pso_cache: std.AutoHashMapUnmanaged(KernelPsoKey, *const KernelPsoEntry) = .empty,
    fast_pso: std.atomic.Value(?*const KernelPsoEntry) = .init(null),
};

const OutSpec = struct {
    shape: [ext.types.MAX_DIMS]i32 = @splat(0),
    ndim: u8 = 0,
    dtype: ext.DType = .bfloat16,
};

const ConfigBox = struct {
    grid: [3]u32 = .{ 1, 1, 1 },
    tg: [3]u32 = .{ 1, 1, 1 },
    outputs: std.ArrayListUnmanaged(OutSpec) = .empty,
    templates: std.ArrayListUnmanaged(ext.custom_kernel.TemplateBinding) = .empty,
    template_names: std.ArrayListUnmanaged([]u8) = .empty,
    init_value: ?f32 = null,
    verbose: bool = false,
};

pub fn mlx_fast_metal_kernel_new(
    name: [*:0]const u8,
    input_names: mlx_vector_string,
    output_names: mlx_vector_string,
    source: [*:0]const u8,
    header: ?[*:0]const u8,
    ensure_row_contiguous: bool,
    atomic_outputs: bool,
) callconv(.c) mlx_fast_metal_kernel {
    const a = std.heap.c_allocator;
    const iv: *VecStringBox = @ptrCast(@alignCast(input_names.ctx orelse return .{ .ctx = null }));
    const ov: *VecStringBox = @ptrCast(@alignCast(output_names.ctx orelse return .{ .ctx = null }));

    const nm = a.dupe(u8, std.mem.span(name)) catch return .{ .ctx = null };
    const src = a.dupe(u8, std.mem.span(source)) catch {
        a.free(nm);
        return .{ .ctx = null };
    };
    const hdr = a.dupe(u8, if (header) |h| std.mem.span(h) else "") catch {
        a.free(src);
        a.free(nm);
        return .{ .ctx = null };
    };
    const in_names = a.alloc([]u8, iv.items.items.len) catch {
        a.free(hdr);
        a.free(src);
        a.free(nm);
        return .{ .ctx = null };
    };
    var in_got: usize = 0;
    for (iv.items.items, 0..) |s, i| {
        in_names[i] = a.dupe(u8, s) catch {
            for (in_names[0..in_got]) |x| a.free(x);
            a.free(in_names);
            a.free(hdr);
            a.free(src);
            a.free(nm);
            return .{ .ctx = null };
        };
        in_got = i + 1;
    }
    const out_names = a.alloc([]u8, ov.items.items.len) catch {
        for (in_names) |x| a.free(x);
        a.free(in_names);
        a.free(hdr);
        a.free(src);
        a.free(nm);
        return .{ .ctx = null };
    };
    var out_got: usize = 0;
    for (ov.items.items, 0..) |s, i| {
        out_names[i] = a.dupe(u8, s) catch {
            for (out_names[0..out_got]) |x| a.free(x);
            a.free(out_names);
            for (in_names) |x| a.free(x);
            a.free(in_names);
            a.free(hdr);
            a.free(src);
            a.free(nm);
            return .{ .ctx = null };
        };
        out_got = i + 1;
    }
    const kb = a.create(KernelBox) catch {
        for (out_names) |x| a.free(x);
        a.free(out_names);
        for (in_names) |x| a.free(x);
        a.free(in_names);
        a.free(hdr);
        a.free(src);
        a.free(nm);
        return .{ .ctx = null };
    };
    kb.* = .{
        .name = nm,
        .input_names = in_names,
        .output_names = out_names,
        .source = src,
        .header = hdr,
        .ensure_row_contiguous = ensure_row_contiguous,
        .atomic_outputs = atomic_outputs,
    };
    var in_const: [ext.types.MAX_METAL_BUFFERS][]const u8 = undefined;
    const n_in_info = @min(in_names.len, in_const.len);
    for (in_names[0..n_in_info], 0..) |s, i| in_const[i] = s;
    ext.custom_kernel.computeShapeInfosWithHeader(hdr, src, in_const[0..n_in_info], kb.shape_infos[0..n_in_info]);
    return .{ .ctx = @ptrCast(kb) };
}

/// Explicitly declare the writable-input bitmask on a `mlx_fast_metal_kernel` handle (`KernelBox`).
/// - `0xFFFF_FFFF` maps to `0` ("writes no inputs", matching undeclared MLX semantics).
/// - Otherwise every set bit must be `< input_names.len` and `< MAX_METAL_BUFFERS` (bit 31 is
///   always refused).
/// - Refuses calls after the kernel has been applied (`Error.UnsupportedOperation`).
pub fn setFastMetalKernelWriteMask(kernel_ctx: ?*anyopaque, write_in_mask: u32) ext.Error!void {
    const raw = kernel_ctx orelse return ext.Error.InvalidShape;
    const kb: *KernelBox = @ptrCast(@alignCast(raw));
    _ = std.c.pthread_mutex_lock(&kb.pso_mu);
    defer _ = std.c.pthread_mutex_unlock(&kb.pso_mu);
    if (kb.applied) return ext.Error.UnsupportedOperation;
    if (write_in_mask == 0xFFFF_FFFF) {
        kb.write_inputs = 0;
        return;
    }
    try ext.custom_kernel.checkDeclaredWriteInputs(write_in_mask, kb.input_names.len);
    kb.write_inputs = write_in_mask;
}

/// Read the declared writable-input bitmask on a `mlx_fast_metal_kernel` handle (`0` when
/// undeclared; for unit tests).
pub fn getFastMetalKernelWriteMask(kernel_ctx: ?*anyopaque) ext.Error!u32 {
    const raw = kernel_ctx orelse return ext.Error.InvalidShape;
    const kb: *KernelBox = @ptrCast(@alignCast(raw));
    _ = std.c.pthread_mutex_lock(&kb.pso_mu);
    defer _ = std.c.pthread_mutex_unlock(&kb.pso_mu);
    return kb.write_inputs;
}

/// Read the declared writable-input mask (`0` = writes no inputs; for unit tests).
pub fn getFastMetalKernelDeclaredWriteInputs(kernel_ctx: ?*anyopaque) ext.Error!u32 {
    return getFastMetalKernelWriteMask(kernel_ctx);
}

/// Test-only helper: mark a `KernelBox` as applied to exercise post-apply declaration refusal
/// without requiring a Metal GPU device.
pub fn markFastMetalKernelAppliedForTest(kernel_ctx: ?*anyopaque) ext.Error!void {
    const raw = kernel_ctx orelse return ext.Error.InvalidShape;
    const kb: *KernelBox = @ptrCast(@alignCast(raw));
    _ = std.c.pthread_mutex_lock(&kb.pso_mu);
    defer _ = std.c.pthread_mutex_unlock(&kb.pso_mu);
    kb.applied = true;
}

pub fn mlx_fast_metal_kernel_free(k: mlx_fast_metal_kernel) callconv(.c) c_int {
    const kb: *KernelBox = @ptrCast(@alignCast(k.ctx orelse return 0));
    const a = std.heap.c_allocator;
    var it = kb.pso_cache.valueIterator();
    while (it.next()) |ep| a.destroy(ep.*);
    kb.pso_cache.deinit(a);
    _ = std.c.pthread_mutex_destroy(&kb.pso_mu);
    a.free(kb.name);
    for (kb.input_names) |s| a.free(s);
    a.free(kb.input_names);
    for (kb.output_names) |s| a.free(s);
    a.free(kb.output_names);
    a.free(kb.source);
    a.free(kb.header);
    a.destroy(kb);
    return 0;
}

pub fn mlx_fast_metal_kernel_config_new() callconv(.c) mlx_fast_metal_kernel_config {
    const cfg = std.heap.c_allocator.create(ConfigBox) catch return .{ .ctx = null };
    cfg.* = .{};
    return .{ .ctx = @ptrCast(cfg) };
}

pub fn mlx_fast_metal_kernel_config_free(c: mlx_fast_metal_kernel_config) callconv(.c) c_int {
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return 0));
    const a = std.heap.c_allocator;
    cfg.outputs.deinit(a);
    cfg.templates.deinit(a);
    for (cfg.template_names.items) |s| a.free(s);
    cfg.template_names.deinit(a);
    a.destroy(cfg);
    return 0;
}

pub fn mlx_fast_metal_kernel_config_set_grid(c: mlx_fast_metal_kernel_config, x: c_int, y: c_int, z: c_int) callconv(.c) c_int {
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return -1));
    if (x <= 0 or y <= 0 or z <= 0) return -1;
    cfg.grid = .{ @intCast(x), @intCast(y), @intCast(z) };
    return 0;
}

pub fn mlx_fast_metal_kernel_config_set_thread_group(c: mlx_fast_metal_kernel_config, x: c_int, y: c_int, z: c_int) callconv(.c) c_int {
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return -1));
    if (x <= 0 or y <= 0 or z <= 0) return -1;
    cfg.tg = .{ @intCast(x), @intCast(y), @intCast(z) };
    return 0;
}

pub fn mlx_fast_metal_kernel_config_set_init_value(c: mlx_fast_metal_kernel_config, val: f32) callconv(.c) c_int {
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return -1));
    cfg.init_value = val;
    return 0;
}

pub fn mlx_fast_metal_kernel_config_set_verbose(c: mlx_fast_metal_kernel_config, verbose: bool) callconv(.c) c_int {
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return -1));
    cfg.verbose = verbose;
    return 0;
}

pub fn mlx_fast_metal_kernel_config_add_output_arg(
    c: mlx_fast_metal_kernel_config,
    shape: ?[*]const c_int,
    dim: usize,
    dtype: mlx_dtype,
) callconv(.c) c_int {
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return -1));
    if (dim > ext.types.MAX_DIMS) return -1;
    var spec: OutSpec = .{
        .ndim = @intCast(dim),
        .dtype = toQsDType(dtype) catch return -1,
    };
    if (dim > 0) {
        const sp = shape orelse return -1;
        for (0..dim) |i| spec.shape[i] = @intCast(sp[i]);
    }
    cfg.outputs.append(std.heap.c_allocator, spec) catch return -1;
    return 0;
}

pub fn mlx_fast_metal_kernel_config_add_template_arg_int(c: mlx_fast_metal_kernel_config, name: [*:0]const u8, val: c_int) callconv(.c) c_int {
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return -1));
    const nm = std.heap.c_allocator.dupe(u8, std.mem.span(name)) catch return -1;
    cfg.template_names.append(std.heap.c_allocator, nm) catch {
        std.heap.c_allocator.free(nm);
        return -1;
    };
    cfg.templates.append(std.heap.c_allocator, .{ .name = nm, .value = .{ .int = @intCast(val) } }) catch return -1;
    return 0;
}

pub fn mlx_fast_metal_kernel_config_add_template_arg_bool(c: mlx_fast_metal_kernel_config, name: [*:0]const u8, val: bool) callconv(.c) c_int {
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return -1));
    const nm = std.heap.c_allocator.dupe(u8, std.mem.span(name)) catch return -1;
    cfg.template_names.append(std.heap.c_allocator, nm) catch {
        std.heap.c_allocator.free(nm);
        return -1;
    };
    cfg.templates.append(std.heap.c_allocator, .{ .name = nm, .value = .{ .bool_ = val } }) catch return -1;
    return 0;
}

pub fn mlx_fast_metal_kernel_config_add_template_arg_dtype(c: mlx_fast_metal_kernel_config, name: [*:0]const u8, dt: mlx_dtype) callconv(.c) c_int {
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return -1));
    const qdt = toQsDType(dt) catch return -1;
    const nm = std.heap.c_allocator.dupe(u8, std.mem.span(name)) catch return -1;
    cfg.template_names.append(std.heap.c_allocator, nm) catch {
        std.heap.c_allocator.free(nm);
        return -1;
    };
    cfg.templates.append(std.heap.c_allocator, .{ .name = nm, .value = .{ .dtype = qdt } }) catch return -1;
    return 0;
}

pub fn mlx_fast_metal_kernel_apply(
    res: *mlx_vector_array,
    k: mlx_fast_metal_kernel,
    inputs: mlx_vector_array,
    c: mlx_fast_metal_kernel_config,
    s: mlx_stream,
) callconv(.c) c_int {
    _ = s;
    const kb: *KernelBox = @ptrCast(@alignCast(k.ctx orelse return -1));
    const cfg: *ConfigBox = @ptrCast(@alignCast(c.ctx orelse return -1));
    const iv: *VecArrayBox = @ptrCast(@alignCast(inputs.ctx orelse return -1));

    var orig_boxes: [ext.types.MAX_METAL_BUFFERS]*ArrayBox = undefined;
    var in_tensors: [ext.types.MAX_METAL_BUFFERS]ext.Tensor = undefined;
    var in_boxes: [ext.types.MAX_METAL_BUFFERS]*ArrayBox = undefined;
    var is_temp_copy: [ext.types.MAX_METAL_BUFFERS]bool = @splat(false);
    var out_specs: [16]OutputSpec = undefined;
    var out_boxes: [16]*ArrayBox = undefined;
    if (iv.items.items.len != kb.input_names.len or cfg.outputs.items.len != kb.output_names.len or
        iv.items.items.len > in_tensors.len or cfg.outputs.items.len > out_specs.len) return -1;

    const n_orig = iv.items.items.len;
    for (iv.items.items, 0..) |a, i| {
        const b = deviceBoxFromArr("fast_metal_kernel_apply", a) orelse return -1;
        if (b.storage == .empty) return -1;
        orig_boxes[i] = b;
    }

    const ac_ck = activeContext() catch return -1;
    defer ac_ck.release();
    const pso_ctx = ac_ck.ctx;
    _ = std.c.pthread_mutex_lock(&kb.pso_mu);
    kb.applied = true;
    const write_inputs = kb.write_inputs;
    _ = std.c.pthread_mutex_unlock(&kb.pso_mu);

    // Validate original inputs ONCE before any `copyBoxContiguous` copy or output allocation (#813, #875).
    // Refuses declared writes to `.managed_payload`, `.tiny_const`, inline-only inputs, and
    // (under `QUICKSILVER_STRICT_COW=1`) shared CPU-owned inputs.
    validateCustomWriteInputs(orig_boxes[0..n_orig], write_inputs, true, pso_ctx.dev.env.strict_cow) catch |e| {
        recordError(@errorName(e));
        return -1;
    };

    var n_in: usize = 0;
    defer for (in_boxes[0..n_in], is_temp_copy[0..n_in]) |ib, owned| {
        if (owned) ib.release();
    };
    for (orig_boxes[0..n_orig], 0..) |b, i| {
        // Match MLX semantics: `ensure_row_contiguous` materializes non-contiguous inputs!
        if (kb.ensure_row_contiguous and !b.meta().isRowContiguous()) {
            in_boxes[i] = copyBoxContiguous(b) catch |e| {
                recordError(@errorName(e));
                return -1;
            };
            is_temp_copy[i] = true;
        } else {
            // Borrow directly from `iv.items` (which already retains `b` for the call duration).
            in_boxes[i] = b;
            is_temp_copy[i] = false;
        }
        n_in = i + 1;
        in_tensors[i] = in_boxes[i].gpuTensor() catch |e| {
            recordError(@errorName(e));
            return -1;
        };
    }

    const n_alloc = cfg.outputs.items.len;
    var dummy_out_tensors: [16]ext.Tensor = undefined;
    for (cfg.outputs.items, 0..) |*spec, i| {
        out_specs[i] = .{ .dims = spec.shape[0..spec.ndim], .dt = spec.dtype };
        dummy_out_tensors[i] = ext.Tensor.initContiguous(null, 0, null, spec.shape[0..spec.ndim], spec.dtype) catch |e| {
            recordError(@errorName(e));
            return -1;
        };
    }

    var in_name_slices: [ext.types.MAX_METAL_BUFFERS][]const u8 = undefined;
    var out_name_slices: [16][]const u8 = undefined;
    for (kb.input_names, 0..) |nm, i| in_name_slices[i] = nm;
    for (kb.output_names, 0..) |nm, i| out_name_slices[i] = nm;

    const desc: ext.custom_kernel.KernelDesc = .{
        .name = kb.name,
        .input_names = in_name_slices[0..kb.input_names.len],
        .output_names = out_name_slices[0..kb.output_names.len],
        .source = kb.source,
        .header = kb.header,
        .atomic_outputs = kb.atomic_outputs,
        .math_mode = .mlx_safe,
        .write_inputs = write_inputs,
    };

    // Fast O(1) specialization cache on KernelBox: skips 30 KB MSL source generation & scanning on hit!
    var h = std.hash.Wyhash.init(0x9e3779b97f4a7c15);
    const mm_val: c_int = @intFromEnum(desc.math_mode);
    h.update(std.mem.asBytes(&mm_val));
    for (cfg.templates.items) |ta| {
        h.update(ta.name);
        switch (ta.value) {
            .int => |v| {
                const tag_b = [_]u8{1};
                h.update(&tag_b);
                h.update(std.mem.asBytes(&v));
            },
            .bool_ => |b| {
                const tag_b = [_]u8{ 2, @intFromBool(b) };
                h.update(&tag_b);
            },
            .dtype => |dt| {
                const tag_b = [_]u8{ 3, @intFromEnum(dt) };
                h.update(&tag_b);
            },
        }
    }
    for (in_tensors[0..n_in], 0..) |in_t, i| {
        const is_w = root.op_contract.isWriteInputSlot(write_inputs, i);
        const flags: u8 = (@as(u8, @intFromBool(in_t.ndim == 0)) << 1) |
            @as(u8, @intFromBool(!is_w and in_t.ndim > 0 and in_t.elemCount() < ext.custom_kernel.MAX_CONSTANT_ARRAY_SIZE));
        const b2 = [_]u8{ @intFromEnum(in_t.dtype), flags };
        h.update(&b2);
    }
    for (out_specs[0..n_alloc]) |os| {
        const b1 = [_]u8{@intFromEnum(os.dt)};
        h.update(&b1);
    }
    const spec_key = h.final();

    // Fetch/compile the pipeline BEFORE `encodeCustomOp` so epoch marks, wave barriers, capture
    // flags, and verify-mode hashing read the compiled pipeline's Metal reflection (`written_slots`).
    // Keyed by `(pso_ctx.id, spec_key)` (`#777` D2) so `shutdown()` / `initBackend()` or distinct
    // `ActiveSession` contexts never dereference a destroyed `PipelineCache`'s pipeline handle.
    const pso_ctx_id = pso_ctx.id;
    const pso: ext.device.Pipeline = blk_pso: {
        if (pso_ctx_id != 0) {
            if (kb.fast_pso.load(.acquire)) |fe| {
                if (fe.ctx_id == pso_ctx_id and fe.key == spec_key) break :blk_pso fe.pipe;
            }
            const cache_key: KernelPsoKey = .{ .ctx_id = pso_ctx_id, .spec_key = spec_key };
            _ = std.c.pthread_mutex_lock(&kb.pso_mu);
            const cached_opt = kb.pso_cache.get(cache_key);
            _ = std.c.pthread_mutex_unlock(&kb.pso_mu);
            if (cached_opt) |ep| {
                kb.fast_pso.store(ep, .release);
                break :blk_pso ep.pipe;
            }
        }
        var gen = ext.custom_kernel.generateSource(
            std.heap.c_allocator,
            desc,
            in_tensors[0..n_in],
            dummy_out_tensors[0..n_alloc],
            cfg.templates.items,
        ) catch |e| {
            recordError(@errorName(e));
            return -1;
        };
        defer gen.deinit(std.heap.c_allocator);
        const compiled = ext.custom_kernel.compileGenerated(pso_ctx.dev, &pso_ctx.pipelines, &gen, desc.math_mode) catch |e| {
            var err_buf: [512]u8 = undefined;
            return failErr(ext.custom_kernel.formatCompileError(&err_buf, e, pso_ctx.dev));
        };
        if (pso_ctx_id == 0) break :blk_pso compiled;
        const cache_key: KernelPsoKey = .{ .ctx_id = pso_ctx_id, .spec_key = spec_key };
        _ = std.c.pthread_mutex_lock(&kb.pso_mu);
        defer _ = std.c.pthread_mutex_unlock(&kb.pso_mu);
        if (kb.pso_cache.get(cache_key)) |existing| {
            kb.fast_pso.store(existing, .release);
            break :blk_pso existing.pipe;
        }
        const entry = std.heap.c_allocator.create(KernelPsoEntry) catch break :blk_pso compiled;
        entry.* = .{ .ctx_id = pso_ctx_id, .key = spec_key, .pipe = compiled };
        kb.pso_cache.put(std.heap.c_allocator, cache_key, entry) catch {
            std.heap.c_allocator.destroy(entry);
            break :blk_pso compiled;
        };
        kb.fast_pso.store(entry, .release);
        break :blk_pso compiled;
    };

    const reflected_write_inputs = ext.custom_kernel.writtenInputsFromPipeline(
        pso,
        in_tensors[0..n_in],
        kb.shape_infos[0..n_in],
    ) catch |e| {
        recordError(@errorName(e));
        return -1;
    };

    const Runner = struct {
        fn run(
            ctx: *root.Context,
            enc: *ext.Encoder,
            out_bs: []const *ArrayBox,
            kbox: *KernelBox,
            compiled_pso: ext.device.Pipeline,
            ins: []const ext.Tensor,
            in_names: []const []const u8,
            grid: [3]u32,
            tg: [3]u32,
            init_v: ?f32,
        ) ext.Error!void {
            var out_ts: [16]ext.Tensor = undefined;
            for (out_bs, 0..) |ob, i| out_ts[i] = ob.outputTensor();
            const outs = out_ts[0..out_bs.len];
            return ext.custom_kernel.dispatchPsoRwNamed(
                ctx.dev,
                &ctx.pipelines,
                enc,
                compiled_pso,
                kbox.shape_infos[0..ins.len],
                ins,
                outs,
                grid,
                tg,
                init_v,
                in_names,
            );
        }
    };

    encodeCustomOp(
        in_boxes[0..n_in],
        out_specs[0..n_alloc],
        out_boxes[0..n_alloc],
        reflected_write_inputs,
        kb.name,
        in_name_slices[0..n_in],
        Runner.run,
        .{
            kb,
            pso,
            in_tensors[0..n_in],
            in_name_slices[0..n_in],
            cfg.grid,
            cfg.tg,
            cfg.init_value,
        },
    ) catch |e| {
        recordError(@errorName(e));
        return -1;
    };

    var out_arrs: [16]mlx_array = undefined;
    for (out_boxes[0..n_alloc], 0..) |ob, i| out_arrs[i] = arrFromBox(ob);
    const out_vec = mlx_vector_array_new_data(&out_arrs, n_alloc);
    for (out_boxes[0..n_alloc]) |ob| ob.release();
    if (out_vec.ctx == null) return -1;
    if (res.ctx != null) _ = mlx_vector_array_free(res.*);
    res.* = out_vec;
    return 0;
}

// Additional MLX-C entry points. Replace destinations only after construction succeeds.
pub fn mlx_array_new_data_managed(data: ?*anyopaque, shape: ?[*]const c_int, dim: c_int, dtype: mlx_dtype, dtor: ?*const fn (?*anyopaque) callconv(.c) void) callconv(.c) mlx_array {
    return mlx_array_new_data_managed_payload(data, shape, dim, dtype, data, dtor);
}

pub fn mlx_array_dim(arr: mlx_array, axis: c_int) callconv(.c) c_int {
    const dims = getShape(arr);
    return dims[normAxis(axis, dims.len) orelse return 0];
}

pub fn mlx_dtype_size(dtype: mlx_dtype) callconv(.c) usize {
    return switch (dtype) {
        .complex64, .float64 => 8,
        else => (toQsDType(dtype) catch return 0).byteSize(),
    };
}

fn replaceArray(dst: *mlx_array, owned: mlx_array) c_int {
    if (owned.ctx == null) return -1;
    _ = mlx_array_free(dst.*);
    dst.* = owned;
    return 0;
}

pub fn mlx_array_set_data(dst: *mlx_array, data: ?*const anyopaque, shape: ?[*]const c_int, dim: c_int, dtype: mlx_dtype) callconv(.c) c_int {
    return replaceArray(dst, mlx_array_new_data(data, shape, dim, dtype));
}

pub fn mlx_array_new_float32(value: f32) callconv(.c) mlx_array {
    return mlx_array_new_float(value);
}

pub fn mlx_array_data_int16(arr: mlx_array) callconv(.c) ?[*]const i16 {
    return @ptrCast(@alignCast(arrayDataDeviceReadOnly("array_data_int16", arr) orelse return null));
}

fn scalarBits(comptime op_name: []const u8, comptime T: type, res: *T, arr: mlx_array, dtype: mlx_dtype) c_int {
    const box = logicalBoxFromArr(op_name, arr) orelse return -1;
    if (box.isEmpty() or box.meta().elemCount() != 1) return -1;
    const is_f64 = box.meta().dtype == .float64;
    if (!is_f64 and box.meta().dtype != dtype) return -1;
    if (is_f64 and @sizeOf(T) > 8) return -1;
    box.ensureHostReadable() catch return -1;
    const bytes = box.hostPtrAfterEnsure() orelse return -1;
    @memcpy(std.mem.asBytes(res), bytes[0..@sizeOf(T)]);
    return 0;
}

pub fn mlx_device_equal(a: mlx_device, b: mlx_device) callconv(.c) bool {
    return a.ctx == b.ctx;
}

pub fn mlx_device_set(dst: *mlx_device, src: mlx_device) callconv(.c) c_int {
    dst.* = src;
    return 0;
}

pub fn mlx_device_get_index(index: *c_int, device: mlx_device) callconv(.c) c_int {
    if (device.ctx == null) return -1;
    index.* = 0;
    return 0;
}

pub fn mlx_device_count(count: *c_int, dtype: mlx_device_type) callconv(.c) c_int {
    var available: bool = false;
    if (mlx_device_is_available(&available, mlx_device_new_type(dtype, 0)) != 0) return -1;
    count.* = @intFromBool(available);
    return 0;
}

pub fn mlx_array_set_int(dst: *mlx_array, value: c_int) callconv(.c) c_int {
    return replaceArray(dst, mlx_array_new_int(value));
}

pub fn mlx_array_set_bool(dst: *mlx_array, value: bool) callconv(.c) c_int {
    return replaceArray(dst, mlx_array_new_bool(value));
}

pub fn mlx_array_set_float(dst: *mlx_array, value: f32) callconv(.c) c_int {
    return replaceArray(dst, mlx_array_new_float(value));
}

pub fn mlx_array_set_float32(dst: *mlx_array, value: f32) callconv(.c) c_int {
    return replaceArray(dst, mlx_array_new_float32(value));
}

pub fn mlx_array_item_int8(res: *i8, arr: mlx_array) callconv(.c) c_int {
    return scalarBits("mlx_array_item_int8", i8, res, arr, .int8);
}

pub fn mlx_array_item_int16(res: *i16, arr: mlx_array) callconv(.c) c_int {
    return scalarBits("mlx_array_item_int16", i16, res, arr, .int16);
}

pub fn mlx_array_item_int64(res: *i64, arr: mlx_array) callconv(.c) c_int {
    return scalarBits("mlx_array_item_int64", i64, res, arr, .int64);
}

pub fn mlx_array_item_uint8(res: *u8, arr: mlx_array) callconv(.c) c_int {
    return scalarBits("mlx_array_item_uint8", u8, res, arr, .uint8);
}

pub fn mlx_array_item_uint16(res: *u16, arr: mlx_array) callconv(.c) c_int {
    return scalarBits("mlx_array_item_uint16", u16, res, arr, .uint16);
}

pub fn mlx_array_item_uint32(res: *u32, arr: mlx_array) callconv(.c) c_int {
    return scalarBits("mlx_array_item_uint32", u32, res, arr, .uint32);
}

pub fn mlx_array_item_uint64(res: *u64, arr: mlx_array) callconv(.c) c_int {
    return scalarBits("mlx_array_item_uint64", u64, res, arr, .uint64);
}

pub fn mlx_array_item_float16(res: *f16, arr: mlx_array) callconv(.c) c_int {
    return scalarBits("mlx_array_item_float16", f16, res, arr, .float16);
}

pub fn mlx_array_item_bfloat16(res: *u16, arr: mlx_array) callconv(.c) c_int {
    return scalarBits("mlx_array_item_bfloat16", u16, res, arr, .bfloat16);
}

// The plugin kit consumes an integer status. Pinned MLX-C declares a void destructor.
pub fn mlx_fast_metal_kernel_free_c(kernel: mlx_fast_metal_kernel) callconv(.c) void {
    _ = mlx_fast_metal_kernel_free(kernel);
}

// The plugin kit consumes an integer status. Pinned MLX-C declares a void destructor.
pub fn mlx_fast_metal_kernel_config_free_c(config: mlx_fast_metal_kernel_config) callconv(.c) void {
    _ = mlx_fast_metal_kernel_config_free(config);
}

// Metal inference compatibility operations.
pub fn mlx_get_default_stream(out: *mlx_stream, device: mlx_device) callconv(.c) c_int {
    if (device.ctx == null) return -1;
    if (device.ctx == @as(?*anyopaque, @ptrCast(&g_cpu_device_token))) {
        out.* = mlx_default_cpu_stream_new();
    } else {
        out.* = mlx_default_gpu_stream_new();
    }
    return 0;
}

/// Stock makes the stream its device's default. Quicksilver has one stream per device, which
/// mlx_get_default_stream returns, so setting one checks it: the handle must be one of those
/// streams, and as in stock a GPU stream needs a GPU backend.
pub fn mlx_set_default_stream(stream: mlx_stream) callconv(.c) c_int {
    const cpu: ?*anyopaque = @ptrCast(&g_cpu_stream_token);
    const gpu: ?*anyopaque = @ptrCast(&g_gpu_stream_token);
    if (stream.ctx != cpu and stream.ctx != gpu) return failErr("[set_default_stream] not a Quicksilver stream");
    if (streamOnGpuDevice(stream) and noGpuBackend()) return failErr("[set_default_stream] Cannot set gpu stream without gpu backend.");
    return 0;
}

pub fn mlx_synchronize_default() callconv(.c) c_int {
    return mlx_synchronize(.{ .ctx = null });
}

pub fn mlx_metal_is_nax_available(out: *bool) callconv(.c) c_int {
    out.* = false;
    if (comptime !builtin.os.tag.isDarwin()) return 0;
    const ac = activeContext() catch return 0;
    defer ac.release();
    out.* = ac.ctx.dev.info.backend == .metal and ac.ctx.dev.info.supportsNax();
    return 0;
}

fn optionalDeviceBox(comptime op_name: []const u8, a: mlx_array) ext.Error!?*ArrayBox {
    const b = rawBoxFromArr(a) orelse return null;
    _ = toQsDType(b.logical_dtype) catch {
        recordUnsupportedDTypeError(op_name, b.logical_dtype);
        return ext.Error.InvalidDType;
    };
    return if (b.storage == .empty) null else b;
}

pub fn mlx_fast_layer_norm(out: *mlx_array, a: mlx_array, weight: mlx_array, bias: mlx_array, eps: f32, s: mlx_stream) callconv(.c) c_int {
    const x_raw = (optionalDeviceBox("layer_norm", a) catch return -1) orelse return -1;
    // Stock MLX fast.cpp:299-344: x rank >= 1; optional weight/bias 1-D with size x.shape[-1];
    // out_type = has_weight ? (has_bias ? promote(x, w, b) : promote(x, w)) : x.dtype; must be floating.
    if (x_raw.meta().ndim == 0) return failErr("mlx_fast_layer_norm: x must have at least 1 dimension");
    const last_dim = x_raw.meta().shape[x_raw.meta().ndim - 1];
    const w_raw = optionalDeviceBox("layer_norm", weight) catch return -1;
    const b_raw = optionalDeviceBox("layer_norm", bias) catch return -1;
    var dt = x_raw.meta().dtype;
    if (w_raw) |w| {
        if (w.meta().ndim != 1 or w.meta().shape[0] != last_dim) {
            return failErr("mlx_fast_layer_norm: weight must be 1-D with size x.shape[-1]");
        }
        dt = dtype_rules.promote(dt, w.meta().dtype);
    }
    if (b_raw) |b| {
        if (b.meta().ndim != 1 or b.meta().shape[0] != last_dim) {
            return failErr("mlx_fast_layer_norm: bias must be 1-D with size x.shape[-1]");
        }
        if (w_raw != null) dt = dtype_rules.promote(dt, b.meta().dtype);
    }
    if (!isFloatDType(dt)) return failErr("mlx_fast_layer_norm: unsupported non-floating dtype");
    if (x_raw.meta().elemCount() == 0) return mlx_astype(out, a, fromQsDType(dt), s);
    const axis_size: u32 = std.math.cast(u32, last_dim) orelse return failErr("mlx_fast_layer_norm: axis_size exceeds u32");

    const xc = castBox(x_raw, dt) catch return -1;
    defer xc.release();
    const xb = ensureContiguousBox(xc) catch return -1;
    defer xb.release();
    const wp: ?PreparedNormParam = if (w_raw) |w| (prepareStockNormParam(w, dt) catch return -1) else null;
    defer if (wp) |p| p.box.release();
    const bp: ?PreparedNormParam = if (b_raw) |b| (prepareStockNormParam(b, dt) catch return -1) else null;
    defer if (bp) |p| p.box.release();

    const xt = xb.gpuTensor() catch return -1;
    const wt: ?ext.Tensor = if (wp) |p| (p.box.gpuTensor() catch return -1) else null;
    const bt: ?ext.Tensor = if (bp) |p| (p.box.gpuTensor() catch return -1) else null;
    const w_stride: u32 = if (wp) |p| p.stride else 0;
    const b_stride: u32 = if (bp) |p| p.stride else 0;
    const n_rows: usize = xb.meta().elemCount() / @as(usize, axis_size);

    var ins_buf: [3]*ArrayBox = undefined;
    var ins_len: usize = 0;
    ins_buf[ins_len] = xb;
    ins_len += 1;
    if (wp) |p| {
        ins_buf[ins_len] = p.box;
        ins_len += 1;
    }
    if (bp) |p| {
        ins_buf[ins_len] = p.box;
        ins_len += 1;
    }

    const Runner = struct {
        fn run(
            ctx: *root.Context,
            enc: *ext.Encoder,
            outs: []const *ArrayBox,
            in_x: ext.Tensor,
            in_w: ?ext.Tensor,
            in_b: ?ext.Tensor,
            out_dt: ext.DType,
            e: f32,
            ax: u32,
            ws: u32,
            bs: u32,
            rows: usize,
        ) ext.Error!void {
            const kernel = try stockLayerNormKernelName(out_dt, ax);
            const pso = try ctx.pipelines.getOrCompileStaticFc(
                ctx.dev,
                .msl,
                root.metal_units.get(.kg_ops_layer_norm_mlx).source,
                kernel,
                .mlx_stock,
                &.none,
            );
            const plan = try chooseStockLayerNorm(out_dt, ax, pso.max_tg_threads);
            enc.setPipeline(pso);
            try bindStockNormParam(enc, in_w, out_dt, true, 1);
            try bindStockNormParam(enc, in_b, out_dt, false, 2);
            try enc.setValue(f32, &e, 4);
            try enc.setValue(u32, &ax, 5);
            try enc.setValue(u32, &ws, 6);
            try enc.setValue(u32, &bs, 7);
            const yt = outs[0].outputTensor();
            const row_bytes = std.math.mul(usize, @as(usize, ax), out_dt.byteSize()) catch return ext.Error.InvalidShape;
            var row: usize = 0;
            while (row < rows) {
                const chunk = @min(rows - row, @as(usize, std.math.maxInt(u32)));
                const row_off = std.math.mul(usize, row, row_bytes) catch return ext.Error.InvalidShape;
                try enc.setTensorReadOnly(try in_x.advanceBytes(row_off), 0);
                try enc.setTensor(try yt.advanceBytes(row_off), 3);
                try enc.dispatchThreadgroups(.{ @intCast(chunk), 1, 1 }, .{ plan.tg_size, 1, 1 });
                row += chunk;
            }
        }
    };
    const res_box = encodeOpAlloc1(
        ins_buf[0..ins_len],
        .{ .dims = xb.meta().shapeSlice(), .dt = dt },
        Runner.run,
        .{ xt, wt, bt, dt, eps, axis_size, w_stride, b_stride, n_rows },
    ) catch return -1;
    assignResult(out, res_box);
    return 0;
}

pub fn mlx_softmax(out: *mlx_array, a: mlx_array, precise: bool, s: mlx_stream) callconv(.c) c_int {
    var axes: [ext.types.MAX_DIMS]c_int = undefined;
    const n = mlx_array_ndim(a);
    for (0..n) |i| axes[i] = @intCast(i);
    return mlx_softmax_axes(out, a, if (n > 0) &axes else null, n, precise, s);
}

pub fn mlx_softmax_axes(out: *mlx_array, a: mlx_array, axes: ?[*]const c_int, n: usize, precise: bool, s: mlx_stream) callconv(.c) c_int {
    const src_raw = deviceBoxFromArr("softmax", a) orelse return -1;
    if (src_raw.storage == .empty) return -1;
    if (src_raw.meta().elemCount() == 0) return mlx_array_set(out, a);
    const shape = src_raw.meta().shapeSlice();
    if (shape.len == 0 and n > 0) {
        return failErr("[softmax] Received non-empty axes for array with 0 dimensions.");
    }
    if (n > shape.len) return -1;

    // Match Stock MLX 0.33.0 (`mlx/ops.cpp:softmax`): dispatch the verbatim Metal Softmax kernel
    // iff `axes` is non-empty, ends at the last dim (`nd - 1` or `-1`), and any preceding axes in
    // `axes` are contiguous with unit extent (`shape[axes[i]] == 1`).
    var reduce_last_dim = false;
    if (n > 0) {
        const list = axes orelse return -1;
        var seen: [ext.types.MAX_DIMS]bool = @splat(false);
        for (list[0..n]) |axis| {
            const d = normAxis(axis, shape.len) orelse return -1;
            if (seen[d]) return -1;
            seen[d] = true;
        }
        reduce_last_dim = (list[n - 1] == @as(c_int, @intCast(shape.len - 1)) or list[n - 1] == -1);
        if (reduce_last_dim and n >= 2) {
            var i: usize = n - 1;
            while (i > 0) {
                i -= 1;
                const d_i = normAxis(list[i], shape.len) orelse unreachable;
                if (list[i] + 1 != list[i + 1] or shape[d_i] != 1) {
                    reduce_last_dim = false;
                    break;
                }
            }
        }
    }
    if (reduce_last_dim) return softmaxLastDimKernel(out, src_raw, precise);

    // General path (`mlx/ops.cpp:softmax`): `astype(divide(ex, sum(ex, axes, keepdims=true)), a.dtype())`.
    const orig_dt = src_raw.meta().dtype;
    const orig_mlx_dt = fromQsDType(orig_dt);
    const upcast = precise and orig_dt != .float32;
    var work = mlx_array_new();
    defer _ = mlx_array_free(work);
    if (upcast) {
        if (mlx_astype(&work, a, .float32, s) != 0) return -1;
    } else {
        if (mlx_array_set(&work, a) != 0) return -1;
    }
    var parts: [5]mlx_array = @splat(.{});
    defer for (parts) |part| {
        _ = mlx_array_free(part);
    };
    if (mlx_max_axes(&parts[0], work, axes, n, true, s) != 0 or
        mlx_subtract(&parts[1], work, parts[0], s) != 0 or
        mlx_exp(&parts[2], parts[1], s) != 0 or
        mlx_sum_axes(&parts[3], parts[2], axes, n, true, s) != 0 or
        mlx_divide(&parts[4], parts[2], parts[3], s) != 0) return -1;
    if (mlx_array_dtype(parts[4]) != orig_mlx_dt) return mlx_astype(out, parts[4], orig_mlx_dt, s);
    return mlx_array_set(out, parts[4]);
}

pub fn mlx_random_categorical_shape(out: *mlx_array, logits: mlx_array, axis: c_int, shape: ?[*]const c_int, n: usize, key: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const dims = getShape(logits);
    const ax = normAxis(axis, dims.len) orelse return -1;
    if (n >= ext.types.MAX_DIMS or n + 1 < dims.len or dims[ax] <= 0) return -1;
    const insert = n + 1 - dims.len + ax;
    var expanded: [ext.types.MAX_DIMS]i32 = undefined;
    expanded[insert] = dims[ax];
    if (n > 0) {
        const sp = shape orelse return -1;
        for (sp[0..n], 0..) |d, i| expanded[if (i < insert) i else i + 1] = d;
    }
    var view: mlx_array = .{};
    defer _ = mlx_array_free(view);
    if (mlx_broadcast_to(&view, logits, &expanded, n + 1, s) != 0) return -1;
    return mlx_random_categorical(out, view, @intCast(insert), key, s);
}

pub fn mlx_random_categorical_num_samples(out: *mlx_array, logits: mlx_array, axis: c_int, samples: c_int, key: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const dims = getShape(logits);
    const ax = normAxis(axis, dims.len) orelse return -1;
    if (samples < 0 or dims.len >= ext.types.MAX_DIMS) return -1;
    var shape: [ext.types.MAX_DIMS]i32 = undefined;
    for (dims, 0..) |d, i| {
        if (i != ax) shape[if (i < ax) i else i - 1] = d;
    }
    shape[dims.len - 1] = samples;
    var view: mlx_array = .{};
    defer _ = mlx_array_free(view);
    if (mlx_expand_dims(&view, logits, -1, s) != 0) return -1;
    return mlx_random_categorical_shape(out, view, @intCast(ax), &shape, dims.len, key, s);
}

// Shared bindings for the inference kernels. Use encodeOpAllocN so replay and async
// submission see every read and write, including optional state tensors.
const InferenceParams = [16]u32;
fn dispatchInferenceAlloc(comptime N: usize, name: [:0]const u8, inputs: []const *ArrayBox, out_specs: [N]OutputSpec, p: InferenceParams, total: usize) ext.Error![N]*ArrayBox {
    for (inputs) |item| if (item.meta().elemCount() > std.math.maxInt(u32)) return ext.Error.InvalidShape;
    for (out_specs) |spec| {
        const tmp_t = try ext.Tensor.initContiguous(null, 0, null, spec.dims, spec.dt);
        if (tmp_t.elemCount() > std.math.maxInt(u32)) return ext.Error.InvalidShape;
    }
    if (total == 0) {
        var outs: [N]*ArrayBox = undefined;
        var n_done: usize = 0;
        errdefer for (outs[0..n_done]) |ob| ob.release();
        for (out_specs, 0..) |spec, i| {
            outs[i] = try allocOutputBox(spec.dims, spec.dt);
            n_done = i + 1;
        }
        return outs;
    }
    const count = std.math.cast(u32, total) orelse return ext.Error.InvalidShape;
    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, kernel: [:0]const u8, ins: []const *ArrayBox, params: InferenceParams, threads: u32) ext.Error!void {
            enc.setPipeline(try getElemPso(ctx.dev, &ctx.pipelines, kernel));
            for (ins, 0..) |item, i| try enc.setTensorReadOnly(item.outputTensor(), @intCast(i));
            for (outs, 0..) |item, i| try enc.setTensor(item.outputTensor(), @intCast(ins.len + i));
            try enc.setValue(InferenceParams, &params, @intCast(ins.len + outs.len));
            try enc.dispatchThreads(.{ threads, 1, 1 }, .{ 128, 1, 1 });
        }
    };
    return encodeOpAllocN(N, inputs, out_specs, Runner.run, .{ name, inputs, p, count });
}

fn denseAs(a: *ArrayBox, dt: ext.DType) ext.Error!*ArrayBox {
    const dense = try ensureContiguousBox(a);
    defer dense.release();
    return castBox(dense, dt);
}

fn finishFloat(out: *mlx_array, value: *ArrayBox, dt: ext.DType) c_int {
    const cast = castBox(value, dt) catch return -1;
    assignResult(out, cast);
    return 0;
}

pub fn mlx_to_fp8(out: *mlx_array, a: mlx_array, _: mlx_stream) callconv(.c) c_int {
    const x = (optionalDeviceBox("to_fp8", a) catch return -1) orelse return -1;
    if (!isFloatDType(x.meta().dtype)) return -1;
    const src = denseAs(x, .float32) catch return -1;
    defer src.release();
    const outs = dispatchInferenceAlloc(1, "qs_encode_fp8", &.{src}, .{.{ .dims = src.meta().shapeSlice(), .dt = .uint8 }}, @splat(0), src.meta().elemCount()) catch return -1;
    assignResult(out, outs[0]);
    return 0;
}

pub fn mlx_from_fp8(out: *mlx_array, a: mlx_array, dtype: mlx_dtype, _: mlx_stream) callconv(.c) c_int {
    const x = (optionalDeviceBox("from_fp8", a) catch return -1) orelse return -1;
    const dt = toQsDType(dtype) catch return -1;
    if (!isFloatDType(dt) or x.meta().dtype != .uint8) return -1;
    const src = ensureContiguousBox(x) catch return -1;
    defer src.release();
    const outs = dispatchInferenceAlloc(1, "qs_decode_fp8", &.{src}, .{.{ .dims = src.meta().shapeSlice(), .dt = .float32 }}, @splat(0), src.meta().elemCount()) catch return -1;
    defer outs[0].release();
    return finishFloat(out, outs[0], dt);
}

fn hasDims(x: *ArrayBox, expected: []const i32) bool {
    return std.mem.eql(i32, x.meta().shapeSlice(), expected);
}

pub fn mlx_fast_gated_delta_update(out: *mlx_vector_array, q: mlx_array, k: mlx_array, v: mlx_array, gates: mlx_array, beta: mlx_array, initial: mlx_array, mask: mlx_array, _: mlx_stream) callconv(.c) c_int {
    const qb = (optionalDeviceBox("gated_delta_update", q) catch return -1) orelse return -1;
    const kb = (optionalDeviceBox("gated_delta_update", k) catch return -1) orelse return -1;
    const vb = (optionalDeviceBox("gated_delta_update", v) catch return -1) orelse return -1;
    const gb = (optionalDeviceBox("gated_delta_update", gates) catch return -1) orelse return -1;
    const bb = (optionalDeviceBox("gated_delta_update", beta) catch return -1) orelse return -1;
    const init_box = optionalDeviceBox("gated_delta_update", initial) catch return -1;
    const mb = optionalDeviceBox("gated_delta_update", mask) catch return -1;
    const qs_dims = qb.meta().shapeSlice();
    const vs = vb.meta().shapeSlice();
    if (qs_dims.len != 4 or vs.len != 4 or !hasDims(kb, qs_dims) or
        !std.mem.eql(i32, qs_dims[0..2], vs[0..2])) return -1;
    const hk = qs_dims[2];
    const dk = qs_dims[3];
    const hv = vs[2];
    const dv = vs[3];
    if (hk <= 0 or hv <= 0 or @rem(hv, hk) != 0 or dv <= 0 or dk <= 0 or vs[1] == 0) return -1;
    const state_shape = [_]i32{ vs[0], hv, dv, dk };
    if (!hasDims(bb, vs[0..3]) or (!hasDims(gb, vs[0..3]) and !hasDims(gb, &.{ vs[0], vs[1], hv, dk }))) return -1;
    if (init_box) |ib| if (!hasDims(ib, &state_shape)) return -1;
    if (mb) |m| if (!hasDims(m, vs[0..2])) return -1;
    const promoted = dtype_rules.promote(qb.meta().dtype, kb.meta().dtype);
    const dtype: ext.DType = if (isFloatDType(promoted)) promoted else .float32;
    var inputs: [7]*ArrayBox = undefined;
    var used: usize = 0;
    defer for (inputs[0..used]) |item| item.release();
    for ([_]*ArrayBox{ qb, kb, vb, gb, bb, init_box orelse qb, mb orelse qb }, 0..) |item, i| {
        const typed = castBox(item, if (i < 3) dtype else if (i == 6 and mb != null) .bool_ else item.meta().dtype) catch return -1;
        defer typed.release();
        inputs[i] = denseAs(typed, .float32) catch return -1;
        used += 1;
    }
    var p: InferenceParams = @splat(0);
    for ([_]i32{ vs[1], hk, dk, hv, dv }, 0..) |dim, i| p[i] = @intCast(dim);
    p[5] = @intFromBool(gb.meta().ndim == 4);
    p[6] = @intFromBool(init_box != null);
    p[7] = @intFromBool(mb != null);
    const state_tmp = ext.Tensor.initContiguous(null, 0, null, &state_shape, .float32) catch return -1;
    const outs = dispatchInferenceAlloc(2, "qs_gated_delta", &inputs, .{
        .{ .dims = vs, .dt = .float32 },
        .{ .dims = &state_shape, .dt = .float32 },
    }, p, state_tmp.elemCount() / p[2]) catch return -1;
    const y = outs[0];
    defer y.release();
    const state = outs[1];
    defer state.release();
    const cast = castBox(y, dtype) catch return -1;
    defer cast.release();
    const pair = [_]mlx_array{ arrFromBox(cast), arrFromBox(state) };
    const result = mlx_vector_array_new_data(&pair, 2);
    if (result.ctx == null) return -1;
    _ = mlx_vector_array_free(out.*);
    out.* = result;
    return 0;
}

const MatrixShape = [ext.types.MAX_DIMS]c_int;

fn matrixBatch(buf: *MatrixShape, a: []const c_int, b: []const c_int) ?usize {
    const rank = @max(a.len, b.len);
    if (rank + 2 > buf.len) return null;
    for (0..rank) |i| {
        const l = if (i + a.len >= rank) a[i + a.len - rank] else 1;
        const r = if (i + b.len >= rank) b[i + b.len - rank] else 1;
        if (l != r and l != 1 and r != 1) return null;
        buf[i] = if (l == 1) r else l;
    }
    return rank;
}

fn matrixView(a: mlx_array, shape: []const c_int, dt: ext.DType, s: mlx_stream) ?*ArrayBox {
    var view: mlx_array = .{};
    defer _ = mlx_array_free(view);
    if (mlx_broadcast_to(&view, a, shape.ptr, shape.len, s) != 0) return null;
    return denseAs(deviceBoxFromArr("matrixView", view) orelse return null, dt) catch null;
}

fn integerIndex(x: *ArrayBox) bool {
    return x.meta().dtype != .bool_ and !isFloatDType(x.meta().dtype);
}

pub fn mlx_segmented_mm(out: *mlx_array, a: mlx_array, b: mlx_array, segments: mlx_array, _: mlx_stream) callconv(.c) c_int {
    const x = (optionalDeviceBox("segmented_mm", a) catch return -1) orelse return -1;
    const w = (optionalDeviceBox("segmented_mm", b) catch return -1) orelse return -1;
    const idx = (optionalDeviceBox("segmented_mm", segments) catch return -1) orelse return -1;
    const l = getShape(a);
    const r = getShape(b);
    const ranges = getShape(segments);
    const dt = dtype_rules.promote(x.meta().dtype, w.meta().dtype);
    const fdt = stock_matmul_ext.FloatDType.fromDType(dt) orelse return -1;
    if (l.len != 2 or r.len != 2 or l[1] != r[0] or !integerIndex(idx)) return -1;
    if (ranges.len == 0 or ranges.len >= ext.types.MAX_DIMS or ranges[ranges.len - 1] != 2) return -1;

    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    var batch_size_u64: u64 = 1;
    for (0 .. ranges.len - 1) |i| {
        if (ranges[i] < 0) return -1;
        out_dims[i] = @intCast(ranges[i]);
        batch_size_u64 *= @as(u64, @intCast(ranges[i]));
    }
    const M_i32: i32 = @intCast(l[0]);
    const K_i32: i32 = @intCast(l[1]);
    const N_i32: i32 = @intCast(r[1]);
    out_dims[ranges.len - 1] = M_i32;
    out_dims[ranges.len] = N_i32;
    const out_nd = ranges.len + 1;

    if (batch_size_u64 == 0 or M_i32 == 0 or N_i32 == 0) {
        assignResult(out, allocOutputBox(out_dims[0..out_nd], dt) catch return -1);
        return 0;
    }
    if (K_i32 == 0) {
        assignResult(out, allocFillBoxConstant(out_dims[0..out_nd], dt, 0.0, null) catch return -1);
        return 0;
    }

    const a_dt = if (x.meta().dtype == dt) blk: {
        x.retain();
        break :blk x;
    } else (castBox(x, dt) catch return -1);
    defer a_dt.release();
    const b_dt = if (w.meta().dtype == dt) blk: {
        w.retain();
        break :blk w;
    } else (castBox(w, dt) catch return -1);
    defer b_dt.release();

    var a_op = MatmulOperand.init(a_dt);
    a_dt.retain();
    defer a_op.box.release();
    var b_op = MatmulOperand.init(b_dt);
    b_dt.retain();
    defer b_op.box.release();
    const a_lay = a_op.checkTranspose(false) catch return -1;
    const b_lay = b_op.checkTranspose(false) catch return -1;

    // `check_segments_layout` (`matmul.cpp:3021-3043`): preserve contiguous or stride[-1]==stride[-2]==1 view.
    const seg_dt_box: *ArrayBox = if (idx.meta().dtype == .uint32 or idx.meta().dtype == .int32) blk: {
        idx.retain();
        break :blk idx;
    } else (castBox(idx, .uint32) catch return -1);
    defer seg_dt_box.release();
    const seg_m = seg_dt_box.meta();
    var seg_contig: bool = seg_m.isRowContiguous();
    const seg_box: *ArrayBox = if (seg_contig) blk: {
        seg_dt_box.retain();
        break :blk seg_dt_box;
    } else blk: {
        var rc = (seg_m.strides[seg_m.ndim - 1] == 1);
        if (seg_m.ndim > 1) rc = rc and (seg_m.strides[seg_m.ndim - 2] == 1);
        if (seg_m.ndim > 2) {
            for (0 .. seg_m.ndim - 2) |i| {
                rc = rc and (seg_m.strides[i + 1] * seg_m.shape[i] == seg_m.strides[i] or seg_m.shape[i] == 1);
            }
        }
        if (rc) {
            seg_contig = false;
            seg_dt_box.retain();
            break :blk seg_dt_box;
        }
        seg_contig = true;
        break :blk ensureContiguousBox(seg_dt_box) catch return -1;
    };
    defer seg_box.release();

    const batch_size = std.math.cast(u32, batch_size_u64) orelse return -1;
    const M: u32 = @intCast(M_i32);
    const N: u32 = @intCast(N_i32);
    const K: u32 = @intCast(K_i32);

    const ac = activeContext() catch return -1;
    defer ac.release();
    const dev = ac.ctx.dev;
    const plan = stock_matmul_ext.planSegmentedMm(.{
        .dtype = fdt,
        .m = M,
        .n = N,
        .k = K,
        .batch_size_out = batch_size,
        .transpose_a = a_lay.transposed,
        .transpose_b = b_lay.transposed,
        .segments_contiguous = seg_contig,
        .supports_nax = dev.info.supportsNax(),
        .enable_tf32 = true,
        .arch_size = root.mlx_nax_sdpa.stockArchChar(dev.info),
    });

    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, pl: stock_matmul_ext.SegmentedMmPlan, dt_: stock_matmul_ext.FloatDType, at: ext.Tensor, bt: ext.Tensor, st: ext.Tensor, m_: u32, n_: u32, k_: u32, lda_: i32, ldb_: i32, bs_: u32) ext.Error!void {
            return stock_matmul_ext.encodeSegmentedMm(ctx, enc, pl, dt_, at, bt, st, outs[0].outputTensor(), m_, n_, k_, lda_, ldb_, bs_);
        }
    };
    const res_box = encodeOpAlloc1(
        &.{ a_op.box, b_op.box, seg_box },
        .{ .dims = out_dims[0..out_nd], .dt = dt },
        Runner.run,
        .{ plan, fdt, (a_op.box.gpuTensor() catch return -1), (b_op.box.gpuTensor() catch return -1), (seg_box.gpuTensor() catch return -1), M, N, K, a_lay.ld, b_lay.ld, batch_size },
    ) catch return -1;
    assignResult(out, res_box);
    return 0;
}

pub fn mlx_block_masked_mm(out: *mlx_array, a: mlx_array, b: mlx_array, block: c_int, om: mlx_array, lm: mlx_array, rm: mlx_array, s: mlx_stream) callconv(.c) c_int {
    const x = (optionalDeviceBox("block_masked_mm", a) catch return -1) orelse return -1;
    const w = (optionalDeviceBox("block_masked_mm", b) catch return -1) orelse return -1;
    const om_opt = optionalDeviceBox("block_masked_mm", om) catch return -1;
    const lm_opt = optionalDeviceBox("block_masked_mm", lm) catch return -1;
    const rm_opt = optionalDeviceBox("block_masked_mm", rm) catch return -1;
    if (om_opt == null and lm_opt == null and rm_opt == null) return mlx_matmul(out, a, b, s);
    const dt = dtype_rules.promote(x.meta().dtype, w.meta().dtype);
    const fdt = stock_matmul_ext.FloatDType.fromDType(dt) orelse return -1;
    if (block != 32 and block != 64) return -1;
    const bs: u32 = @intCast(block);

    const l = getShape(a);
    const r = getShape(b);
    if (l.len == 0 or r.len == 0) return -1;
    const a_was_1d = (l.len == 1);
    const b_was_1d = (r.len == 1);
    const M_i32: i32 = if (a_was_1d) 1 else @intCast(l[l.len - 2]);
    const K_i32: i32 = @intCast(l[l.len - 1]);
    const K_b: i32 = @intCast(r[if (b_was_1d) 0 else r.len - 2]);
    const N_i32: i32 = if (b_was_1d) 1 else @intCast(r[r.len - 1]);
    if (K_i32 != K_b or M_i32 < 0 or K_i32 < 0 or N_i32 < 0) return -1;

    // Broadcast batch dims across a, b, and all supplied masks.
    const a_b_nd = if (a_was_1d) 0 else l.len - 2;
    const b_b_nd = if (b_was_1d) 0 else r.len - 2;
    var batch_shape: [ext.types.MAX_DIMS]i32 = @splat(1);
    var batch_nd: usize = @max(a_b_nd, b_b_nd);
    const mask_opts = [_]?*ArrayBox{ om_opt, lm_opt, rm_opt };
    const mask_1d_drop = [_]usize{
        @as(usize, @intFromBool(!a_was_1d)) + @as(usize, @intFromBool(!b_was_1d)),
        @as(usize, @intFromBool(!a_was_1d)) + 1,
        1 + @as(usize, @intFromBool(!b_was_1d)),
    };
    for (mask_opts, mask_1d_drop) |m_opt, mat_nd| {
        if (m_opt) |mb| {
            if (mb.meta().ndim > mat_nd) batch_nd = @max(batch_nd, mb.meta().ndim - mat_nd);
        }
    }
    if (batch_nd + 2 > ext.types.MAX_DIMS) return -1;

    const mergeBatch = struct {
        fn f(dst: *[ext.types.MAX_DIMS]i32, bnd: usize, src: []const i32) bool {
            const lead = bnd - src.len;
            for (src, 0..) |d, i| {
                const cur = dst[lead + i];
                if (cur == 1) {
                    dst[lead + i] = d;
                } else if (d != 1 and d != cur) {
                    return false;
                }
            }
            return true;
        }
    }.f;

    if (!mergeBatch(&batch_shape, batch_nd, x.meta().shape[0..a_b_nd])) return -1;
    if (!mergeBatch(&batch_shape, batch_nd, w.meta().shape[0..b_b_nd])) return -1;
    for (mask_opts, mask_1d_drop) |m_opt, mat_nd| {
        if (m_opt) |mb| {
            const mb_bnd = if (mb.meta().ndim > mat_nd) mb.meta().ndim - mat_nd else 0;
            if (!mergeBatch(&batch_shape, batch_nd, mb.meta().shape[0..mb_bnd])) return -1;
        }
    }

    var batch_size_u64: u64 = 1;
    for (0..batch_nd) |i| batch_size_u64 *= @as(u64, @intCast(batch_shape[i]));

    // Internal 2-D-tailed output shape `[batch..., M, N]`, plus user output shape (dropping 1-D axes).
    var out2d_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    for (0..batch_nd) |i| out2d_dims[i] = batch_shape[i];
    out2d_dims[batch_nd] = M_i32;
    out2d_dims[batch_nd + 1] = N_i32;
    const out2d_nd = batch_nd + 2;

    var user_dims: [ext.types.MAX_DIMS]c_int = @splat(0);
    var user_nd: usize = 0;
    for (0..batch_nd) |i| {
        user_dims[user_nd] = @intCast(batch_shape[i]);
        user_nd += 1;
    }
    if (!a_was_1d) {
        user_dims[user_nd] = @intCast(M_i32);
        user_nd += 1;
    }
    if (!b_was_1d) {
        user_dims[user_nd] = @intCast(N_i32);
        user_nd += 1;
    }

    const M: u32 = @intCast(M_i32);
    const N: u32 = @intCast(N_i32);
    const K: u32 = @intCast(K_i32);
    if (batch_size_u64 == 0 or M == 0 or N == 0 or K == 0) {
        var u_i32: [ext.types.MAX_DIMS]i32 = @splat(0);
        for (0..user_nd) |i| u_i32[i] = @intCast(user_dims[i]);
        const zb = if (batch_size_u64 == 0 or M == 0 or N == 0)
            (allocOutputBox(u_i32[0..user_nd], dt) catch return -1)
        else
            (allocFillBoxConstant(u_i32[0..user_nd], dt, 0.0, null) catch return -1);
        assignResult(out, zb);
        return 0;
    }

    const a_dt = if (x.meta().dtype == dt) blk: {
        x.retain();
        break :blk x;
    } else (castBox(x, dt) catch return -1);
    defer a_dt.release();
    const b_dt = if (w.meta().dtype == dt) blk: {
        w.retain();
        break :blk w;
    } else (castBox(w, dt) catch return -1);
    defer b_dt.release();

    var a_op = MatmulOperand.init(a_dt);
    a_dt.retain();
    defer a_op.box.release();
    if (a_was_1d) a_op.expand(0);
    a_op.broadcastBatch(batch_shape[0..batch_nd]);
    const a_lay = a_op.checkTranspose(M == 1) catch return -1;

    var b_op = MatmulOperand.init(b_dt);
    b_dt.retain();
    defer b_op.box.release();
    if (b_was_1d) b_op.expand(b_op.nd);
    b_op.broadcastBatch(batch_shape[0..batch_nd]);
    const b_lay = b_op.checkTranspose(N == 1) catch return -1;

    // Prepare masks: cast non-bool masks to `dt`, synthesize broadcast 1-element mask when only one of lm/rm is given.
    const has_op_mask = (lm_opt != null or rm_opt != null);
    const op_mask_dt: ?ext.DType = if (!has_op_mask) null else blk_od: {
        const l_bool = if (lm_opt) |mb| mb.meta().dtype == .bool_ else true;
        const r_bool = if (rm_opt) |mb| mb.meta().dtype == .bool_ else true;
        break :blk_od if (l_bool and r_bool) .bool_ else dt;
    };
    const out_mask_dt: ?ext.DType = if (om_opt) |mb| (if (mb.meta().dtype == .bool_) .bool_ else dt) else null;

    const MaskView = struct {
        box: *ArrayBox,
        bstrides: [ext.types.MAX_DIMS]i64,
        mat_strides: [2]i64,

        fn deinit(self: @This()) void {
            self.box.release();
        }
    };
    const prepMask = struct {
        fn f(opt: ?*ArrayBox, target_dt: ext.DType, bnd: usize, bsh: [ext.types.MAX_DIMS]i32, want_r: i32, want_c: i32, drop_r: bool, drop_c: bool) ext.Error!MaskView {
            var bstr: [ext.types.MAX_DIMS]i64 = @splat(0);
            if (opt == null) {
                const one_dims = [_]i32{1};
                const sb = try allocFillBoxConstant(&one_dims, target_dt, 1.0, null);
                return .{ .box = sb, .bstrides = bstr, .mat_strides = .{ 0, 0 } };
            }
            const raw = opt.?;
            const cast_b: *ArrayBox = if (raw.meta().dtype == target_dt) blk: {
                raw.retain();
                break :blk raw;
            } else try castBox(raw, target_dt);
            errdefer cast_b.release();

            var op = MatmulOperand.init(cast_b);
            if (drop_r) op.expand(op.nd -| 1);
            if (drop_c) op.expand(op.nd);
            const r_in = op.shape[op.nd - 2];
            const c_in = op.shape[op.nd - 1];
            if ((r_in != 1 and r_in != want_r) or (c_in != 1 and c_in != want_c)) return ext.Error.InvalidShape;
            const sr: i64 = if (r_in == 1) 0 else op.strides[op.nd - 2];
            const sc: i64 = if (c_in == 1) 0 else op.strides[op.nd - 1];
            op.broadcastBatch(bsh[0..bnd]);
            if (bnd > 0) @memcpy(bstr[0..bnd], op.strides[0..bnd]);
            return .{ .box = op.box, .bstrides = bstr, .mat_strides = .{ sr, sc } };
        }
    }.f;

    const bm_r: i32 = @intCast(ceilDiv(M, bs));
    const bm_c: i32 = @intCast(ceilDiv(N, bs));
    const bk_b: i32 = @intCast(ceilDiv(K, bs));

    const om_v: ?MaskView = if (out_mask_dt) |odt| (prepMask(om_opt, odt, batch_nd, batch_shape, bm_r, bm_c, a_was_1d, b_was_1d) catch return -1) else null;
    defer if (om_v) |v| v.deinit();
    const lm_v: ?MaskView = if (op_mask_dt) |opdt| (prepMask(lm_opt, opdt, batch_nd, batch_shape, bm_r, bk_b, a_was_1d, false) catch return -1) else null;
    defer if (lm_v) |v| v.deinit();
    const rm_v: ?MaskView = if (op_mask_dt) |opdt| (prepMask(rm_opt, opdt, batch_nd, batch_shape, bk_b, bm_c, false, b_was_1d) catch return -1) else null;
    defer if (rm_v) |v| v.deinit();

    const eff_batch_nd: u32 = if (batch_nd > 0) @intCast(batch_nd) else 1;
    var eff_bsh: [ext.types.MAX_DIMS]i32 = @splat(1);
    var a_bstr: [ext.types.MAX_DIMS]i64 = @splat(0);
    var b_bstr: [ext.types.MAX_DIMS]i64 = @splat(0);
    if (batch_nd > 0) {
        @memcpy(eff_bsh[0..batch_nd], batch_shape[0..batch_nd]);
        @memcpy(a_bstr[0..batch_nd], a_op.strides[0..batch_nd]);
        @memcpy(b_bstr[0..batch_nd], b_op.strides[0..batch_nd]);
    }

    const batch_size = std.math.cast(u32, batch_size_u64) orelse return -1;
    const plan = stock_matmul_ext.planBlockMaskedMm(.{
        .dtype = fdt,
        .block_size = bs,
        .out_mask = stock_matmul_ext.MaskKind.fromOptDType(out_mask_dt) orelse return -1,
        .op_mask = stock_matmul_ext.MaskKind.fromOptDType(op_mask_dt) orelse return -1,
        .m = M,
        .n = N,
        .k = K,
        .transpose_a = a_lay.transposed,
        .transpose_b = b_lay.transposed,
        .batch_ndim = eff_batch_nd,
        .batch_size_out = batch_size,
    });

    var ea: stock_matmul_ext.BlockMaskedEncodeArgs = .{
        .dtype = fdt,
        .m = M,
        .n = N,
        .k = K,
        .lda = a_lay.ld,
        .ldb = b_lay.ld,
        .batch_ndim = eff_batch_nd,
        .batch_size_out = batch_size,
        .batch_shape = eff_bsh,
        .a_bstrides = a_bstr,
        .b_bstrides = b_bstr,
        .out_mask_bstrides = if (om_v) |v| v.bstrides else @splat(0),
        .lhs_mask_bstrides = if (lm_v) |v| v.bstrides else @splat(0),
        .rhs_mask_bstrides = if (rm_v) |v| v.bstrides else @splat(0),
    };
    if (om_v) |v| ea.out_mask_mat_strides = .{ @intCast(v.mat_strides[1]), @intCast(v.mat_strides[0]) };
    if (lm_v) |v| ea.lhs_mask_mat_strides = .{ @intCast(v.mat_strides[1]), @intCast(v.mat_strides[0]) };
    if (rm_v) |v| ea.rhs_mask_mat_strides = .{ @intCast(v.mat_strides[1]), @intCast(v.mat_strides[0]) };

    if (plan == .gemv_masked) {
        const gp = plan.gemv_masked;
        var idx_ms: usize = 0;
        if (om_v) |v| {
            if (gp.transpose_mat) {
                ea.gemv_mask_strides[idx_ms] = @intCast(if (M == 1) v.mat_strides[1] else v.mat_strides[0]);
                ea.gemv_mask_strides[idx_ms + 1] = @intCast(if (M == 1) v.mat_strides[0] else v.mat_strides[1]);
            } else {
                ea.gemv_mask_strides[idx_ms] = @intCast(if (N == 1) v.mat_strides[1] else v.mat_strides[0]);
                ea.gemv_mask_strides[idx_ms + 1] = @intCast(if (N == 1) v.mat_strides[0] else v.mat_strides[1]);
            }
            idx_ms += 2;
        }
        if (has_op_mask) {
            const mat_mv = if (gp.is_b_matrix) rm_v.? else lm_v.?;
            const vec_mv = if (gp.is_b_matrix) lm_v.? else rm_v.?;
            const vec_row_is_1 = if (gp.is_b_matrix) (M == 1) else (K == 1);
            const vec_col_is_1 = if (gp.is_b_matrix) (K == 1) else (N == 1);
            if (gp.transpose_mat) {
                ea.gemv_mask_strides[idx_ms] = @intCast(if (!gp.is_b_matrix) mat_mv.mat_strides[0] else mat_mv.mat_strides[1]);
                ea.gemv_mask_strides[idx_ms + 1] = @intCast(if (!gp.is_b_matrix) mat_mv.mat_strides[1] else mat_mv.mat_strides[0]);
                ea.gemv_mask_strides[idx_ms + 2] = @intCast(if (vec_row_is_1) vec_mv.mat_strides[1] else vec_mv.mat_strides[0]);
                ea.gemv_mask_strides[idx_ms + 3] = @intCast(if (vec_row_is_1) vec_mv.mat_strides[0] else vec_mv.mat_strides[1]);
            } else {
                ea.gemv_mask_strides[idx_ms] = @intCast(if (gp.is_b_matrix) mat_mv.mat_strides[0] else mat_mv.mat_strides[1]);
                ea.gemv_mask_strides[idx_ms + 1] = @intCast(if (gp.is_b_matrix) mat_mv.mat_strides[1] else mat_mv.mat_strides[0]);
                ea.gemv_mask_strides[idx_ms + 2] = @intCast(if (vec_col_is_1) vec_mv.mat_strides[1] else vec_mv.mat_strides[0]);
                ea.gemv_mask_strides[idx_ms + 3] = @intCast(if (vec_col_is_1) vec_mv.mat_strides[0] else vec_mv.mat_strides[1]);
            }
            idx_ms += 4;
        }
        ea.gemv_mask_strides_len = idx_ms;
    }

    var deps_buf: [5]*ArrayBox = undefined;
    var n_deps: usize = 0;
    deps_buf[n_deps] = a_op.box;
    n_deps += 1;
    deps_buf[n_deps] = b_op.box;
    n_deps += 1;
    if (om_v) |v| {
        deps_buf[n_deps] = v.box;
        n_deps += 1;
    }
    if (lm_v) |v| {
        deps_buf[n_deps] = v.box;
        n_deps += 1;
    }
    if (rm_v) |v| {
        deps_buf[n_deps] = v.box;
        n_deps += 1;
    }

    const Runner = struct {
        fn run(ctx: *root.Context, enc: *ext.Encoder, outs: []const *ArrayBox, pl: stock_matmul_ext.BlockMaskedPlan, at: ext.Tensor, bt: ext.Tensor, omt: ?ext.Tensor, lmt: ?ext.Tensor, rmt: ?ext.Tensor, ea_: stock_matmul_ext.BlockMaskedEncodeArgs) ext.Error!void {
            return stock_matmul_ext.encodeBlockMaskedMm(ctx, enc, pl, at, bt, omt, lmt, rmt, outs[0].outputTensor(), ea_);
        }
    };
    const res2d = encodeOpAlloc1(
        deps_buf[0..n_deps],
        .{ .dims = out2d_dims[0..out2d_nd], .dt = dt },
        Runner.run,
        .{
            plan,
            (a_op.box.gpuTensor() catch return -1),
            (b_op.box.gpuTensor() catch return -1),
            if (om_v) |v| (v.box.gpuTensor() catch return -1) else null,
            if (lm_v) |v| (v.box.gpuTensor() catch return -1) else null,
            if (rm_v) |v| (v.box.gpuTensor() catch return -1) else null,
            ea,
        },
    ) catch return -1;
    if (!a_was_1d and !b_was_1d) {
        assignResult(out, res2d);
        return 0;
    }
    defer res2d.release();
    return mlx_reshape(out, arrFromBox(res2d), &user_dims, @intCast(user_nd), s);
}

fn qqGroups(input: *ArrayBox, scales: ?*ArrayBox, global: ?*ArrayBox, size: u32, bits: u32, dt: ext.DType) ?*ArrayBox {
    const data = denseAs(input, if (scales != null) .uint32 else .float32) catch return null;
    defer data.release();
    const codes = ensureContiguousBox(scales orelse data) catch return null;
    defer codes.release();
    const gain = ensureContiguousBox(global orelse data) catch return null;
    defer gain.release();
    const len = data.meta().elemCount() * (if (scales != null) 32 / bits else 1);
    const out_dims = [_]i32{std.math.cast(i32, len) orelse return null};
    var p: InferenceParams = @splat(0);
    p[0] = size;
    p[1] = bits;
    p[2] = @intFromBool(scales != null);
    p[3] = @intFromBool(global != null);
    p[4] = @backingInt(dt);
    const outs = dispatchInferenceAlloc(1, "qs_qq_groups", &.{ data, codes, gain }, .{.{ .dims = &out_dims, .dt = .float32 }}, p, len / size) catch return null;
    return outs[0];
}

fn qqIndex(index: mlx_array, batch: []const c_int, shape: []const c_int, s: mlx_stream) ?*ArrayBox {
    const idx_opt = optionalDeviceBox("qqmm", index) catch return null;
    if (idx_opt) |idx| {
        if (!integerIndex(idx)) return null;
        return matrixView(index, shape, .uint32, s);
    }
    var len: usize = 1;
    for (batch) |d| len *= @intCast(d);
    var ids: mlx_array = .{};
    defer _ = mlx_array_free(ids);
    var view: mlx_array = .{};
    defer _ = mlx_array_free(view);
    if (mlx_arange(&ids, 0, @floatFromInt(len), 1, .uint32, s) != 0 or
        mlx_reshape(&view, ids, batch.ptr, batch.len, s) != 0) return null;
    return matrixView(view, shape, .uint32, s);
}

fn qqProduct(out: *mlx_array, a: mlx_array, b: mlx_array, scales: mlx_array, li: mlx_array, ri: mlx_array, group: mlx_optional_int, bits: mlx_optional_int, mode: ?[*:0]const u8, gx: mlx_array, gw: mlx_array, gather: bool, s: mlx_stream) c_int {
    const x = (optionalDeviceBox("qqmm", a) catch return -1) orelse return -1;
    const w = (optionalDeviceBox("qqmm", b) catch return -1) orelse return -1;
    const sc = optionalDeviceBox("qqmm", scales) catch return -1;
    const name = if (mode) |str| std.mem.span(str) else "nvfp4";
    const nv = std.mem.eql(u8, name, "nvfp4");
    const eight = std.mem.eql(u8, name, "mxfp8");
    if (!nv and !eight and !std.mem.eql(u8, name, "mxfp4")) return -1;
    const size: u32 = if (nv) 16 else 32;
    const nb: u32 = if (eight) 8 else 4;
    if ((group.has_value and group.value != size) or (bits.has_value and bits.value != nb)) return -1;
    const gx_opt = optionalDeviceBox("qqmm", gx) catch return -1;
    const gw_opt = optionalDeviceBox("qqmm", gw) catch return -1;
    if ((gx_opt == null) != (gw_opt == null)) return -1;
    for ([_]?*ArrayBox{ gx_opt, gw_opt }) |opt_g| {
        if (opt_g) |g| {
            if (!nv or g.meta().dtype != .float32 or g.meta().elemCount() != 1) return -1;
        }
    }
    const l = getShape(a);
    const r = getShape(b);
    if (!isFloatDType(x.meta().dtype) or l.len == 0 or r.len < 2 or
        (gather and l.len < 2) or (!gather and r.len != 2)) return -1;
    const k: u32 = @intCast(l[l.len - 1]);
    const n: u32 = @intCast(r[r.len - 2]);
    if (k == 0 or n == 0 or k % size != 0 or x.meta().elemCount() == 0 or w.meta().elemCount() == 0) return -1;
    if (sc) |scale| {
        const dims = getShape(scales);
        if (w.meta().dtype != .uint32 or scale.meta().dtype != .uint8 or dims.len != r.len or
            !std.mem.eql(i32, dims[0 .. dims.len - 1], r[0 .. r.len - 1]) or dims[dims.len - 1] != k / size or r[r.len - 1] != k / (32 / nb)) return -1;
    } else if (!isFloatDType(w.meta().dtype) or r[r.len - 1] != k) return -1;
    const m = std.math.cast(u32, if (gather) @as(usize, @intCast(l[l.len - 2])) else x.meta().elemCount() / k) orelse return -1;
    const lb = l[0..l.len -| 2];
    const rb = r[0 .. r.len - 2];
    var shape: MatrixShape = undefined;
    var len: usize = l.len;
    var lhs: ?*ArrayBox = null;
    defer if (lhs) |item| item.release();
    var rhs: ?*ArrayBox = null;
    defer if (rhs) |item| item.release();
    if (gather) {
        const li_opt = optionalDeviceBox("qqmm", li) catch return -1;
        const ri_opt = optionalDeviceBox("qqmm", ri) catch return -1;
        const rank = matrixBatch(&shape, if (li_opt != null) getShape(li) else lb, if (ri_opt != null) getShape(ri) else rb) orelse return -1;
        lhs = qqIndex(li, lb, shape[0..rank], s) orelse return -1;
        rhs = qqIndex(ri, rb, shape[0..rank], s) orelse return -1;
        shape[rank] = @intCast(m);
        len = rank + 2;
    } else @memcpy(shape[0..len], l);
    shape[len - 1] = @intCast(n);
    const dt = x.meta().dtype;
    const left = qqGroups(x, null, gx_opt, size, nb, dt) orelse return -1;
    defer left.release();
    const right = qqGroups(w, sc, gw_opt, size, nb, dt) orelse return -1;
    defer right.release();
    var p: InferenceParams = @splat(0);
    p[0] = m;
    p[1] = n;
    p[2] = k;
    p[3] = @intFromBool(gather);
    p[4] = @intCast(left.meta().elemCount() / m / k);
    p[5] = @intCast(right.meta().elemCount() / n / k);
    const y_tmp = ext.Tensor.initContiguous(null, 0, null, shape[0..len], .float32) catch return -1;
    const outs = dispatchInferenceAlloc(1, "qs_qq_dot", &.{ left, right, lhs orelse left, rhs orelse right }, .{.{ .dims = shape[0..len], .dt = .float32 }}, p, y_tmp.elemCount()) catch return -1;
    defer outs[0].release();
    return finishFloat(out, outs[0], dt);
}

pub fn mlx_qqmm(out: *mlx_array, a: mlx_array, b: mlx_array, scales: mlx_array, group: mlx_optional_int, bits: mlx_optional_int, mode: ?[*:0]const u8, gx: mlx_array, gw: mlx_array, s: mlx_stream) callconv(.c) c_int {
    return qqProduct(out, a, b, scales, .{}, .{}, group, bits, mode, gx, gw, false, s);
}

pub fn mlx_gather_qqmm(out: *mlx_array, a: mlx_array, b: mlx_array, scales: mlx_array, li: mlx_array, ri: mlx_array, group: mlx_optional_int, bits: mlx_optional_int, mode: ?[*:0]const u8, gx: mlx_array, gw: mlx_array, _: bool, s: mlx_stream) callconv(.c) c_int {
    return qqProduct(out, a, b, scales, li, ri, group, bits, mode, gx, gw, true, s);
}

/// Test-only harness exposing `ActiveStream`'s open-slot, wait-table, and completion-handler
/// state machine for unit and TSan tests in `src/slice_a_epoch_tests.zig`.
pub const slice_a_test = struct {
    pub const EpochStream = ActiveStream;
    pub const Kind = ExternalKind;
    pub const EPOCH_NONE_VAL: u64 = EPOCH_NONE;
    pub const EPOCH_UNBOUNDED_VAL: u64 = EPOCH_UNBOUNDED;
    pub const RING_LEN: usize = INFLIGHT_RING_LEN;

    var test_ledger = root.MemoryLedger.init(std.math.maxInt(u64));

    pub fn initInPlace(self: *EpochStream, queue: ext.Stream, event: ext.Event) ext.Error!void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        const hc = try ext.HoldContext.createForQueue(
            queue.raw,
            queue.vt.residencyAdd,
            queue.vt.residencyRemove,
            queue.vt.residencyCommit,
            &test_ledger,
        );
        self.initInPlace(queue, null, event, false, hc, .defaults);
        self.owns_test_hold_ctx = true;
    }

    pub fn initInPlaceWithHoldContext(self: *EpochStream, queue: ext.Stream, event: ext.Event, hold_ctx: ?*ext.HoldContext) ext.Error!void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        if (hold_ctx) |hc| {
            self.initInPlace(queue, null, event, false, hc, .defaults);
        } else {
            const hc = try ext.HoldContext.createForQueue(
                queue.raw,
                queue.vt.residencyAdd,
                queue.vt.residencyRemove,
                queue.vt.residencyCommit,
                &test_ledger,
            );
            self.initInPlace(queue, null, event, false, hc, .defaults);
            self.owns_test_hold_ctx = true;
        }
    }

    pub fn initInPlaceWithResidency(
        self: *EpochStream,
        queue: ext.Stream,
        residency_stream: ?ext.Stream,
        event: ext.Event,
    ) ext.Error!void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        const hc = try ext.HoldContext.createForQueue(
            queue.raw,
            queue.vt.residencyAdd,
            queue.vt.residencyRemove,
            queue.vt.residencyCommit,
            &test_ledger,
        );
        self.initInPlace(queue, residency_stream, event, false, hc, .defaults);
        self.owns_test_hold_ctx = true;
    }

    pub fn exerciseConstRingForTest(ctx: *root.Context) bool {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        const ring = ConstRingCore.create(ctx, 256, 8) orelse return false;
        ring.deinit(ctx);
        return true;
    }

    pub fn createConstRingCoreForTest(ctx: *root.Context, slot_bytes: usize, num_slots: usize) ?*ConstRingCore {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        return ConstRingCore.create(ctx, slot_bytes, num_slots);
    }

    pub fn allocConstRingSlotForTest(core: *ConstRingCore) ?u16 {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        const s = core.allocSlot() orelse return null;
        return s.slot_idx;
    }

    pub fn releaseConstRingSlotForTest(core: *ConstRingCore, slot_idx: u16) void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        core.releaseSlot(slot_idx);
    }

    pub fn closeConstRingCoreForTest(core: *ConstRingCore, ctx: *root.Context) void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        core.deinit(ctx);
    }

    pub fn exerciseRuntimeInitResidencyForTest(ctx_val: root.Context) ext.Error!?ext.Stream {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        const rt = std.heap.c_allocator.create(Runtime) catch return ext.Error.OutOfMemory;
        try rt.initInPlace(ctx_val);
        const res = rt.streams[0].residency_stream;
        rt.deinitInPlace();
        rt.destroyHeap();
        return res;
    }

    pub fn createHeadlessRuntimeForTest(ctx_val: root.Context) ext.Error!*Runtime {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        const rt = std.heap.c_allocator.create(Runtime) catch return ext.Error.OutOfMemory;
        errdefer std.heap.c_allocator.destroy(rt);
        try rt.initInPlace(ctx_val);
        return rt;
    }

    pub fn installGlobalHeadlessRuntimeForTest(ctx_val: root.Context) ext.Error!*Runtime {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        return RuntimeOwner.installForTest(ctx_val);
    }

    pub fn destroyHeadlessRuntimeForTest(rt: *Runtime) void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        rt.deinitInPlace();
        rt.destroyHeap();
    }

    pub fn runtimePoolForTest(rt: *Runtime) *root.pool.SlabPool {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        return rt.pool;
    }

    /// Headless Rule-2 (V2) verification: invokes the real `wrapPooledBox` and binds
    /// `box.tensor` onto `enc` so headless CI tests can verify `box.release()` returns the slab
    /// to MemPool immediately while the CB retains `pb.buf.ownerHold()` (kills mutant v5).
    pub fn wrapPooledBoxAndBindForTest(
        rt: *Runtime,
        pb: root.pool.PooledBuf,
        enc: *root.Encoder,
    ) ext.Error!*ArrayBox {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        const box = try wrapPooledBox(rt, pb, &.{16}, .float32);
        errdefer box.release();
        try enc.setTensor(try box.gpuTensor(), 0);
        return box;
    }

    pub fn releaseArrayBoxForTest(box: *ArrayBox) void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        box.release();
    }

    pub fn deinit(self: *EpochStream) void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        self.syncTerminal();
        const hc = self.hold_ctx;
        const owns_hc = self.owns_test_hold_ctx;
        hc.waitForInflightHandlers();
        ActiveStream.deinit(self);
        if (owns_hc) hc.destroy();
    }

    pub fn openEager(self: *EpochStream) ext.Error!u64 {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        try self.openEagerLocked();
        return self.currentOpenEpochFast();
    }

    pub fn addHoldInOpenEager(self: *EpochStream, hold: *ext.Hold) ext.Error!void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        switch (self.open) {
            .eager => |*h| try h.enc.addHold(hold),
            .none, .external => return ext.Error.EncoderBeginFailed,
        }
    }

    pub fn openExternal(self: *EpochStream, kind: Kind, early_kick_dispatches: u32) ext.Error!struct { token: u64, epoch: u64 } {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        const token = try self.openExternal(kind, false, early_kick_dispatches);
        return .{ .token = token, .epoch = self.currentOpenEpochFast() };
    }

    pub fn recordSessionDispatch(self: *EpochStream, count: u32) void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        switch (self.open) {
            .external => |*e| e.h.enc.dispatch_count += count,
            .eager => |*h| {
                h.enc.dispatch_count += count;
                self.pending_dispatches += count;
            },
            .none => {},
        }
    }

    pub fn maybeEarlyKick(self: *EpochStream, token: u64) ext.Error!void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        try self.maybeEarlyKickExternal(token);
    }

    pub fn flushInSession(self: *EpochStream, token: u64) ext.Error!void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        try self.flushInSessionExternal(token);
    }

    pub fn commitExternal(self: *EpochStream, token: u64, wait_completed: bool) ext.Error!u64 {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        const r = try self.commitExternal(token, wait_completed);
        return self.openRuntimeEpoch(r.committed_epoch);
    }

    pub fn abortExternal(self: *EpochStream, token: u64) ext.Error!void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        try self.abortExternal(token);
    }

    pub fn flushAsync(self: *EpochStream) ext.Error!void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        try self.flushAsync();
    }

    pub fn sync(self: *EpochStream) ext.Error!void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        try self.sync();
    }

    pub fn syncTerminal(self: *EpochStream) void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        self.syncTerminal();
    }

    pub fn waitForEpoch(self: *EpochStream, ep: u64) ext.Error!void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        try self.waitForEpoch(ep);
    }

    pub fn waitForEpochTerminal(self: *EpochStream, ep: u64) void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        self.waitForEpochTerminal(ep);
    }

    pub fn waitForCommittedEpoch(self: *EpochStream, ep: u64) void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        self.waitForCommittedEpoch(ep);
    }

    pub fn isTerminal(self: *EpochStream, ep: u64) bool {
        return self.isEpochTerminal(ep);
    }

    pub fn isSucceeded(self: *EpochStream, ep: u64) bool {
        return self.isEpochSucceeded(ep);
    }

    pub fn isFailed(self: *EpochStream, ep: u64) bool {
        return self.isEpochFailed(ep);
    }

    pub fn currentOpenEpoch(self: *const EpochStream) u64 {
        return self.currentOpenEpochFast();
    }

    pub fn completedEpoch(self: *const EpochStream) u64 {
        return self.completedEpochFast();
    }

    pub fn submittedEpoch(self: *const EpochStream) u64 {
        return self.submitted_epoch.load(.acquire);
    }

    pub fn handledThrough(self: *const EpochStream) u64 {
        return self.handled_through.load(.acquire);
    }

    pub const TestRuntime = Runtime;

    pub fn initRuntimeWithContext(rt: *Runtime, ctx_val: root.Context) ext.Error!void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        try rt.initInPlace(ctx_val);
    }

    pub fn runtimeOpenAndFlushStream0(rt: *Runtime) ext.Error!u64 {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        const st = &rt.streams[0];
        {
            _ = std.c.pthread_mutex_lock(&st.mu);
            defer _ = std.c.pthread_mutex_unlock(&st.mu);
            try st.openEagerLocked();
        }
        const ep = st.currentOpenEpochFast();
        try st.flushAsync();
        return ep;
    }

    /// Opens an eager epoch on stream 0 WITHOUT flushing it and returns its epoch number.
    pub fn runtimeOpenStream0Unflushed(rt: *Runtime) ext.Error!u64 {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        const st = &rt.streams[0];
        _ = std.c.pthread_mutex_lock(&st.mu);
        defer _ = std.c.pthread_mutex_unlock(&st.mu);
        try st.openEagerLocked();
        return st.currentOpenEpochFast();
    }

    pub fn runtimeFlushStream0(rt: *Runtime) ext.Error!void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        try rt.streams[0].flushAsync();
    }

    pub fn runtimeSyncAll(rt: *Runtime) ext.Error!void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        try rt.syncAllStreams();
    }

    pub fn runtimeContextId(rt: *Runtime) u64 {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        return rt.ctx.id;
    }

    /// Marks `arr` as written at stream 0's currently open epoch (going through production `markWritten`).
    pub fn runtimeMarkWrittenOpenStream0(rt: *Runtime, arr: mlx_array) ext.Error!void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        const box = deviceBoxFromArr("runtimeMarkWrittenOpenStream0", arr) orelse return ext.Error.InvalidShape;
        const st = &rt.streams[0];
        _ = std.c.pthread_mutex_lock(&st.mu);
        defer _ = std.c.pthread_mutex_unlock(&st.mu);
        const ep = st.openRuntimeEpochLocked();
        if (ep.isNone()) return ext.Error.UnsupportedOperation;
        box.markWritten(ep);
    }

    /// Calls production `noteBindLocked` + `markUsed` on stream 0's open epoch and returns `pending_elems`.
    pub fn runtimeNoteBindAndMarkUsedOpenStream0(rt: *Runtime, arr: mlx_array) ext.Error!u64 {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        const box = deviceBoxFromArr("runtimeNoteBindAndMarkUsedOpenStream0", arr) orelse return ext.Error.InvalidShape;
        const st = &rt.streams[0];
        _ = std.c.pthread_mutex_lock(&st.mu);
        defer _ = std.c.pthread_mutex_unlock(&st.mu);
        const ep = st.openRuntimeEpochLocked();
        if (ep.isNone()) return ext.Error.UnsupportedOperation;
        st.noteBindLocked(box, ep);
        box.markUsed(ep);
        return st.pending_elems;
    }

    pub fn runtimeSetMlxFlushRuleForTest(rt: *Runtime) void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        const st = &rt.streams[0];
        _ = std.c.pthread_mutex_lock(&st.mu);
        defer _ = std.c.pthread_mutex_unlock(&st.mu);
        st.flush_policy = root.FlushPolicy.forChip(true);
    }

    pub fn deinitRuntime(rt: *Runtime) void {
        if (comptime !@import("builtin").is_test) @compileError("test-only");
        rt.deinitInPlace();
    }

    pub fn openTag(self: *EpochStream) enum { none, eager, external } {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return switch (self.open) {
            .none => .none,
            .eager => .eager,
            .external => .external,
        };
    }

    pub fn barrierTracking(use_concurrent: bool) bool {
        return barrierTrackingEnabled(use_concurrent);
    }

    pub fn setAfterFlushHook(hook: ?TestAfterFlushHook) void {
        setTestAfterFlushHookForTest(hook);
    }

    pub fn setAfterHandlerUnlockHook(hook: ?TestAfterHandlerUnlockHook) void {
        setTestAfterHandlerUnlockHookForTest(hook);
    }

    pub fn sessionEpoch(ds: *const NativeDirectSession) RuntimeEpoch {
        if (ds.token == 0 or ds.rt_id == 0) return .none;
        const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return .none;
        defer lease.release();
        if (lease.rt.ctx.id != ds.rt_id) return .none;
        return lease.rt.streams[0].currentOpenRuntimeEpochFast();
    }
};

/// Test-only helper: returns stream 0's monotonic `submitted_epoch` count (number of CBs committed).
pub fn streamSubmittedEpochForTest() u64 {
    if (comptime !@import("builtin").is_test) @compileError("test-only");
    const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return 0;
    defer lease.release();
    return lease.rt.streams[0].submitted_epoch.load(.acquire);
}

/// Test-only helper: true when every GPU write to `arr` (its root box) is terminal on stream 0,
/// read without waiting and without flushing.
pub fn arrayWritesTerminalForTest(arr: mlx_array) bool {
    if (comptime !@import("builtin").is_test) @compileError("test-only");
    const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return true;
    defer lease.release();
    const box = rawBoxFromArr(arr) orelse return true;
    if (box.storage == .empty) return true;
    const wes = box.rootBox().snapshotWriteEpochs();
    if (wes[0].isNone()) return true;
    return lease.rt.streams[0].isRuntimeEpochTerminal(wes[0]);
}

/// Test-only helper: returns the backing `Tensor` (with `mtl_buf` and `owner` hold) of `arr`.
pub fn arrayTensorForTest(arr: mlx_array) ?ext.Tensor {
    if (comptime !@import("builtin").is_test) @compileError("test-only");
    const box = rawBoxFromArr(arr) orelse return null;
    if (box.storage == .empty) return null;
    return box._tensor_raw;
}

/// Test-only helper: reports whether `arr`'s root box is marked GPU-resident (`P18` test).
pub fn arrayIsResidentForTest(arr: mlx_array) bool {
    if (comptime !@import("builtin").is_test) @compileError("test-only");
    const box = rawBoxFromArr(arr) orelse return false;
    return switch (box.rootBox().storage) {
        .managed_payload => |*m| m.gpu_hold.isWired(),
        else => false,
    };
}

/// Test-only helper: reports the active Runtime's tracked `MemoryLedger.wiredBytes()` (`#554`, `#1056`).
pub fn runtimeResidentBytesForTest() usize {
    if (comptime !@import("builtin").is_test) @compileError("test-only");
    const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return 0;
    defer lease.release();
    return std.math.lossyCast(usize, lease.rt.ctx.holdContext().wiredBytes());
}

/// Test-only helper: reports the active Runtime's `MemoryLedger.wiredLimit()` (`#554`, `#1056`).
pub fn runtimeResidencyBudgetForTest() usize {
    if (comptime !@import("builtin").is_test) @compileError("test-only");
    const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return 0;
    defer lease.release();
    return std.math.lossyCast(usize, lease.rt.ctx.holdContext().wiredLimit());
}

/// Test-only helper: reports the active Runtime's `MemoryLedger.budgetBytes()` (`#554`, `#1056`).
pub fn runtimeRecommendedWorkingSetForTest() usize {
    if (comptime !@import("builtin").is_test) @compileError("test-only");
    const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return 0;
    defer lease.release();
    return std.math.lossyCast(usize, lease.rt.ctx.holdContext().budgetBytes());
}

/// Test-only helper: returns the active Runtime's `Stream` (for residency probes).
pub fn runtimeQueueForTest() ?ext.Stream {
    if (comptime !@import("builtin").is_test) @compileError("test-only");
    const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return null;
    defer lease.release();
    return lease.rt.ctx.queue;
}

/// Test-only helper: returns the active Runtime's `Device` (for residency capability probes).
pub fn runtimeDeviceForTest() ?ext.Device {
    if (comptime !@import("builtin").is_test) @compileError("test-only");
    const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return null;
    defer lease.release();
    return lease.rt.ctx.dev;
}

/// Test-only helper: flushes cached MemPool buckets on the active Runtime.
pub fn clearPoolCacheForTest() void {
    if (comptime !@import("builtin").is_test) @compileError("test-only");
    const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return;
    defer lease.release();
    lease.rt.pool.clearCache();
}

/// Test-only helper: returns the `TinyConstRing` slot index for a tier-0 `.tiny_const` array.
pub fn tinyConstSlotIdxForTest(arr: mlx_array) ?u16 {
    if (comptime !@import("builtin").is_test) @compileError("test-only");
    const box = rawBoxFromArr(arr) orelse return null;
    return switch (box.storage) {
        .tiny_const => |tc| if (tc.tier == 0) tc.slot_idx else null,
        else => null,
    };
}

/// Test-only helper: validates explicit `write_in_mask` custom-kernel inputs against the
/// immutable-buffer and strict-COW guards (`#813`).
pub fn validateCustomWriteInputsForTest(
    arrs: []const mlx_array,
    write_inputs: u32,
    caller_retained_inputs: bool,
) ext.Error!void {
    if (comptime !@import("builtin").is_test) @compileError("test-only");
    var boxes: [ext.types.MAX_METAL_BUFFERS]*ArrayBox = undefined;
    if (arrs.len > boxes.len) return ext.Error.InvalidShape;
    for (arrs, 0..) |a, i| {
        const b = rawBoxFromArr(a) orelse return ext.Error.InvalidShape;
        boxes[i] = b;
    }
    const env_default = if (RuntimeOwner.tryAcquireExistingNoWait()) |lease| blk: {
        defer lease.release();
        break :blk lease.rt.ctx.dev.env.strict_cow;
    } else (try root.config.strictCowCustomWrites());
    return validateCustomWriteInputs(boxes[0..arrs.len], write_inputs, caller_retained_inputs, env_default);
}

/// Test-only helper: reports whether a `TinyConstRing` slot is currently pinned in use.
pub fn isTinyConstSlotInUseForTest(slot_idx: u16) bool {
    if (comptime !@import("builtin").is_test) @compileError("test-only");
    const lease = RuntimeOwner.tryAcquireExistingNoWait() orelse return false;
    defer lease.release();
    const ring = lease.rt.tiny_ring orelse return false;
    _ = std.c.pthread_mutex_lock(&ring.mu);
    defer _ = std.c.pthread_mutex_unlock(&ring.mu);
    return if (slot_idx < ring.num_slots) ring.slot_in_use[slot_idx] else false;
}

/// Test-only helper (`#777` D1): acquires a scoped `RuntimeLease` (no wait) for headless T1/benchmark tests.
pub fn acquireRuntimeLeaseNoWaitForTest() ?RuntimeLease {
    if (comptime !@import("builtin").is_test) @compileError("test-only");
    return RuntimeOwner.tryAcquireExistingNoWait();
}

/// Test-only helper (`#777` D1): acquires a scoped synchronizing `RuntimeLease` for headless T1 tests.
pub fn acquireRuntimeLeaseExistingForTest() ?RuntimeLease {
    if (comptime !@import("builtin").is_test) @compileError("test-only");
    return RuntimeOwner.tryAcquireExisting();
}

// ── MXFP8 / MXFP4 / NVFP4, Row-Invariant QMV, Uninit Alloc, Widening NT GEMM ──

fn materializeMxfpQuantGroup(
    wb_raw: *ArrayBox,
    mode: root.mlx_mxfp.Mode,
    rows: u32,
    K: u32,
) ext.Error![2]*ArrayBox {
    const wb = try ensureContiguousBox(wb_raw);
    defer wb.release();

    const gs: u32 = mode.groupSize();
    const b: u32 = mode.bits();
    const pack: u32 = 32 / b;
    const ng: u32 = K / gs;
    const nd = wb.meta().ndim;

    var q_dims = wb.meta().shape;
    q_dims[nd - 1] = @intCast(K / pack);
    var sc_dims = wb.meta().shape;
    sc_dims[nd - 1] = @intCast(ng);

    const wq = try allocOutputBox(q_dims[0..nd], .uint32);
    errdefer wq.release();
    const sc = try allocOutputBox(sc_dims[0..nd], .uint8);
    errdefer sc.release();

    if (rows > 0) {
        const Runner = struct {
            fn run(
                ctx: *root.Context,
                enc: *ext.Encoder,
                m: root.mlx_mxfp.Mode,
                xt: ext.Tensor,
                qt: ext.Tensor,
                st: ext.Tensor,
                r: u32,
                k: u32,
            ) ext.Error!void {
                return root.mlx_mxfp.mlx_abi.quant(ctx.dev, &ctx.pipelines, enc, m, xt, qt, st, r, k, abi_order);
            }
        };
        try encodeOp(&.{wb}, &.{ wq, sc }, Runner.run, .{ mode, try wb.gpuTensor(), wq.outputTensor(), sc.outputTensor(), rows, K });
    }
    return .{ wq, sc };
}

fn mxfpQuantize(
    res: *mlx_vector_array,
    w: mlx_array,
    group_size: mlx_optional_int,
    bits: mlx_optional_int,
    mode: root.mlx_mxfp.Mode,
    global_scale: mlx_array,
) c_int {
    if (deviceBoxFromArr("mxfpQuantize", global_scale)) |gs_box| {
        if (gs_box.storage != .empty) return failErr("mlx_quantize: global_scale is unsupported");
    }
    const gs: u32 = mode.groupSize();
    const b: u32 = mode.bits();
    if (group_size.has_value and group_size.value != @as(c_int, @intCast(gs))) return failErr("mlx_quantize: invalid mxfp group_size");
    if (bits.has_value and bits.value != @as(c_int, @intCast(b))) return failErr("mlx_quantize: invalid mxfp bits");

    const wb_raw = deviceBoxFromArr("mxfpQuantize", w) orelse return failErr("mlx_quantize: null input");
    if (wb_raw.storage == .empty or wb_raw.meta().ndim < 2 or !isFloatDType(wb_raw.meta().dtype)) return failErr("mlx_quantize: mxfp requires rank >= 2 floating-point input");

    const nd = wb_raw.meta().ndim;
    const K: u32 = std.math.cast(u32, wb_raw.meta().shape[nd - 1]) orelse return failErr("mlx_quantize: invalid K");
    if (K == 0 or (K % gs) != 0) return failErr("mlx_quantize: K must be positive and divisible by group_size");
    const rows: u32 = std.math.cast(u32, wb_raw.meta().elemCount() / K) orelse return failErr("mlx_quantize: row count overflow");
    const pack: u32 = 32 / b;
    const ng: u32 = K / gs;

    if (tls_session == null and wb_raw.isLazy()) {
        var q_dims = wb_raw.meta().shape;
        q_dims[nd - 1] = @intCast(K / pack);
        var sc_dims = wb_raw.meta().shape;
        sc_dims[nd - 1] = @intCast(ng);

        const group = std.heap.c_allocator.create(LazyQuantGroup) catch return failErr("mlx_quantize: OutOfMemory");
        wb_raw.retain();
        group.* = .{
            .refs = .init(2),
            .input = wb_raw,
            .kind = .{ .mxfp = .{ .mode = mode, .rows = rows, .k = K } },
            .n_outs = 2,
        };
        const out_specs = [_]OutputSpec{
            .{ .dims = q_dims[0..nd], .dt = .uint32 },
            .{ .dims = sc_dims[0..nd], .dt = .uint8 },
        };
        var lazy_boxes: [2]?*ArrayBox = @splat(null);
        var built: usize = 0;
        for (0..2) |slot| {
            const spec = std.heap.c_allocator.create(LazyInitSpec) catch {
                for (lazy_boxes[0..built]) |b_opt| {
                    if (b_opt) |lb| lb.release();
                }
                for (built..2) |_| group.release();
                return failErr("mlx_quantize: OutOfMemory");
            };
            spec.* = .{ .op = .{ .quant_out = .{ .group = group, .slot = @intCast(slot) } } };
            lazy_boxes[slot] = makeLazyInitBox(out_specs[slot].dims, out_specs[slot].dt, spec) catch {
                spec.deinit();
                for (lazy_boxes[0..built]) |b_opt| {
                    if (b_opt) |lb| lb.release();
                }
                for (built + 1..2) |_| group.release();
                return failErr("mlx_quantize: OutOfMemory");
            };
            built += 1;
        }
        defer {
            for (lazy_boxes) |b_opt| b_opt.?.release();
        }
        const out_arrs = [_]mlx_array{ arrFromBox(lazy_boxes[0].?), arrFromBox(lazy_boxes[1].?) };
        const out_vec = mlx_vector_array_new_data(&out_arrs, 2);
        if (out_vec.ctx == null) return failErr("mlx_quantize: OutOfMemory");
        if (res.ctx != null) _ = mlx_vector_array_free(res.*);
        res.* = out_vec;
        return 0;
    }

    const outs = materializeMxfpQuantGroup(wb_raw, mode, rows, K) catch |e| return failErr(@errorName(e));
    defer {
        outs[0].release();
        outs[1].release();
    }

    const out_arrs = [_]mlx_array{ arrFromBox(outs[0]), arrFromBox(outs[1]) };
    const out_vec = mlx_vector_array_new_data(&out_arrs, 2);
    if (out_vec.ctx == null) return failErr("mlx_quantize: OutOfMemory");
    if (res.ctx != null) _ = mlx_vector_array_free(res.*);
    res.* = out_vec;
    return 0;
}

fn mxfpDequantize(
    res: *mlx_array,
    w: mlx_array,
    scales: mlx_array,
    group_size: mlx_optional_int,
    bits: mlx_optional_int,
    mode: root.mlx_mxfp.Mode,
    global_scale: mlx_array,
    dtype: mlx_optional_dtype,
) c_int {
    const gs: u32 = mode.groupSize();
    const b: u32 = mode.bits();
    if (group_size.has_value and group_size.value != @as(c_int, @intCast(gs))) return failErr("mlx_dequantize: invalid mxfp group_size");
    if (bits.has_value and bits.value != @as(c_int, @intCast(b))) return failErr("mlx_dequantize: invalid mxfp bits");

    var gs_c: ?*ArrayBox = null;
    defer if (gs_c) |gb| gb.release();
    if (deviceBoxFromArr("mxfpDequantize", global_scale)) |gs_box| {
        if (gs_box.storage != .empty) {
            if (mode != .nvfp4 or gs_box.meta().dtype != .float32 or gs_box.meta().elemCount() != 1) {
                return failErr("mlx_dequantize: global_scale requires nvfp4 float32 scalar");
            }
            gs_c = ensureContiguousBox(gs_box) catch |e| return failErr(@errorName(e));
        }
    }

    const wb_raw = deviceBoxFromArr("mxfpDequantize", w) orelse return failErr("mlx_dequantize: null weight");
    const sb_raw = deviceBoxFromArr("mxfpDequantize", scales) orelse return failErr("mlx_dequantize: null scales");
    if (wb_raw.storage == .empty or sb_raw.storage == .empty) return failErr("mlx_dequantize: empty input");
    if (wb_raw.meta().ndim < 2 or sb_raw.meta().ndim != wb_raw.meta().ndim or sb_raw.meta().dtype != .uint8) return failErr("mlx_dequantize: invalid weight/scales rank or dtype");

    const nd = wb_raw.meta().ndim;
    const K = root.mlx_mxfp.computeWeightK(mode, wb_raw.meta().dtype, wb_raw.meta().shape[nd - 1]) catch |e| return failErr(@errorName(e));
    const ng: i32 = @intCast(K / gs);
    for (0..nd - 1) |i| {
        if (sb_raw.meta().shape[i] != wb_raw.meta().shape[i]) return failErr("mlx_dequantize: scales shape mismatch");
    }
    if (sb_raw.meta().shape[nd - 1] != ng) return failErr("mlx_dequantize: scales group dim mismatch");

    // Match Stock MLX 0.33.0 `validate_mode_with_type`: non-affine modes default to `bfloat16`.
    const out_dt: ext.DType = if (dtype.has_value) (toQsDType(dtype.value) catch |e| return failErr(@errorName(e))) else .bfloat16;
    if (!isFloatDType(out_dt)) return failErr("mlx_dequantize: output dtype must be floating-point");

    const wb = ensureContiguousBox(wb_raw) catch |e| return failErr(@errorName(e));
    defer wb.release();
    const sb = ensureContiguousBox(sb_raw) catch |e| return failErr(@errorName(e));
    defer sb.release();

    const w_last: usize = @intCast(wb.meta().shape[nd - 1]);
    const rows: u32 = std.math.cast(u32, wb.meta().elemCount() / w_last) orelse return failErr("mlx_dequantize: row count overflow");
    var out_dims = wb.meta().shape;
    out_dims[nd - 1] = @intCast(K);

    const out = allocOutputBox(out_dims[0..nd], out_dt) catch |e| return failErr(@errorName(e));
    defer out.release();

    if (rows > 0) {
        const gs_t: ?ext.Tensor = if (gs_c) |gb| (gb.gpuTensor() catch |e| return failErr(@errorName(e))) else null;
        const Runner = struct {
            fn run(
                ctx: *root.Context,
                enc: *ext.Encoder,
                m: root.mlx_mxfp.Mode,
                wt: ext.Tensor,
                st: ext.Tensor,
                gt: ?ext.Tensor,
                ot: ext.Tensor,
                r: u32,
                k: u32,
            ) ext.Error!void {
                return root.mlx_mxfp.mlx_abi.dequant(ctx.dev, &ctx.pipelines, enc, m, wt, st, gt, ot, r, k, abi_order);
            }
        };
        if (gs_c) |gb| {
            encodeOp(&.{ wb, sb, gb }, &.{out}, Runner.run, .{ mode, (wb.gpuTensor() catch |e| return failErr(@errorName(e))), (sb.gpuTensor() catch |e| return failErr(@errorName(e))), gs_t, out.outputTensor(), rows, K }) catch |e| return failErr(@errorName(e));
        } else {
            encodeOp(&.{ wb, sb }, &.{out}, Runner.run, .{ mode, (wb.gpuTensor() catch |e| return failErr(@errorName(e))), (sb.gpuTensor() catch |e| return failErr(@errorName(e))), null, out.outputTensor(), rows, K }) catch |e| return failErr(@errorName(e));
        }
    }

    assignRetained(res, out);
    return 0;
}

fn mxfpQuantizedMatmul(
    res: *mlx_array,
    x: mlx_array,
    w: mlx_array,
    scales: mlx_array,
    transpose: bool,
    group_size: mlx_optional_int,
    bits: mlx_optional_int,
    mode: root.mlx_mxfp.Mode,
    s: mlx_stream,
) c_int {
    const gs: u32 = mode.groupSize();
    const b: u32 = mode.bits();
    if (group_size.has_value and group_size.value != @as(c_int, @intCast(gs))) return failErr("mlx_quantized_matmul: invalid mxfp group_size");
    if (bits.has_value and bits.value != @as(c_int, @intCast(b))) return failErr("mlx_quantized_matmul: invalid mxfp bits");

    const xb_raw = deviceBoxFromArr("mxfpQuantizedMatmul", x) orelse return failErr("mlx_quantized_matmul: null x");
    const wb_raw = deviceBoxFromArr("mxfpQuantizedMatmul", w) orelse return failErr("mlx_quantized_matmul: null w");
    const sb_raw = deviceBoxFromArr("mxfpQuantizedMatmul", scales) orelse return failErr("mlx_quantized_matmul: null scales");
    if (xb_raw.storage == .empty or wb_raw.storage == .empty or sb_raw.storage == .empty) return failErr("mlx_quantized_matmul: empty input");
    if (!isFloatDType(xb_raw.meta().dtype) or sb_raw.meta().dtype != .uint8) return failErr("mlx_quantized_matmul: invalid x/scales dtype");

    const stock_fp_mode: ?stock_route.QuantMode = switch (mode) {
        .mxfp8 => .mxfp8,
        .mxfp4 => .mxfp4,
        .nvfp4 => null,
    };

    if (!transpose) {
        // Non-NAX 2-D plain MXFP8 / MXFP4 non-transposed quantized_matmul via stock MLX 0.33.0 (#1000).
        if (stock_fp_mode) |sm| blk_nt_stock: {
            const x_nd_nt = xb_raw.meta().ndim;
            const w_nd_nt = wb_raw.meta().ndim;
            if (x_nd_nt < 2 or w_nd_nt != 2 or sb_raw.meta().ndim != 2) break :blk_nt_stock;
            const n_unpacked = root.mlx_mxfp.computeWeightK(mode, wb_raw.meta().dtype, wb_raw.meta().shape[1]) catch break :blk_nt_stock;
            const k_dim_nt = wb_raw.meta().shape[0];
            if (k_dim_nt <= 0 or xb_raw.meta().shape[x_nd_nt - 1] != k_dim_nt) break :blk_nt_stock;
            const ng_nt: i32 = @intCast(n_unpacked / gs);
            if (sb_raw.meta().shape[0] != k_dim_nt or sb_raw.meta().shape[1] != ng_nt) break :blk_nt_stock;
            const k_len_nt: u32 = @intCast(k_dim_nt);
            const m_nt = std.math.cast(u32, xb_raw.meta().elemCount() / k_len_nt) orelse break :blk_nt_stock;
            const m_dim_nt = std.math.cast(i32, m_nt) orelse break :blk_nt_stock;
            const n_dim_nt = std.math.cast(i32, n_unpacked) orelse break :blk_nt_stock;
            if (m_nt == 0 or n_unpacked == 0) break :blk_nt_stock;
            const xb_nt = ensureContiguousBox(xb_raw) catch |e| return failErr(@errorName(e));
            defer xb_nt.release();
            const wb_nt = ensureContiguousBox(wb_raw) catch |e| return failErr(@errorName(e));
            defer wb_nt.release();
            const sb_nt = ensureContiguousBox(sb_raw) catch |e| return failErr(@errorName(e));
            defer sb_nt.release();
            var out_dims_nt: [ext.types.MAX_DIMS]i32 = xb_nt.meta().shape;
            out_dims_nt[x_nd_nt - 1] = n_dim_nt;
            const out_nt = qmmStockForMode(sm, b, gs, m_nt, m_dim_nt, n_unpacked, n_dim_nt, k_len_nt, k_dim_nt, false, xb_nt, wb_nt, sb_nt, sb_nt, .{ .dims = out_dims_nt[0..x_nd_nt], .dt = xb_nt.meta().dtype }, s) catch |e| return failErr(@errorName(e));
            if (out_nt) |out_box| {
                assignResult(res, out_box);
                return 0;
            }
        }
        const mode_cstr: [*:0]const u8 = switch (mode) {
            .mxfp8 => "mxfp8",
            .mxfp4 => "mxfp4",
            .nvfp4 => "nvfp4",
        };
        var wd = mlx_array_new();
        defer _ = mlx_array_free(wd);
        const dt_opt = mlx_optional_dtype.some(fromQsDType(xb_raw.meta().dtype));
        if (mlx_dequantize(&wd, w, scales, .{ .ctx = null }, group_size, bits, mode_cstr, .{ .ctx = null }, dt_opt, s) != 0) return -1;
        return mlx_matmul(res, x, wd, s);
    }

    const x_nd = xb_raw.meta().ndim;
    const w_nd = wb_raw.meta().ndim;
    if (x_nd < 2 or (w_nd != 2 and w_nd != 3) or sb_raw.meta().ndim != w_nd) return failErr("mlx_quantized_matmul: invalid operand ranks");

    const K = root.mlx_mxfp.computeWeightK(mode, wb_raw.meta().dtype, wb_raw.meta().shape[w_nd - 1]) catch |e| return failErr(@errorName(e));
    if (xb_raw.meta().shape[x_nd - 1] != @as(i32, @intCast(K))) return failErr("mlx_quantized_matmul: K dimension mismatch");
    const ng: i32 = @intCast(K / gs);

    var B: u32 = 1;
    var M: u32 = 0;
    var N: u32 = 0;
    var out_dims: [ext.types.MAX_DIMS]i32 = xb_raw.meta().shape;

    if (w_nd == 2) {
        if (wb_raw.meta().shape[0] < 0) return failErr("mlx_quantized_matmul: negative N");
        N = @intCast(wb_raw.meta().shape[0]);
        if (sb_raw.meta().shape[0] != wb_raw.meta().shape[0] or sb_raw.meta().shape[1] != ng) return failErr("mlx_quantized_matmul: scales shape mismatch");
        M = std.math.cast(u32, xb_raw.meta().elemCount() / K) orelse return failErr("mlx_quantized_matmul: M overflow");
        out_dims[x_nd - 1] = @intCast(N);
    } else {
        if (x_nd != 3 or wb_raw.meta().shape[0] < 0 or wb_raw.meta().shape[1] < 0 or xb_raw.meta().shape[1] < 0) return failErr("mlx_quantized_matmul: invalid 3D shape");
        if (xb_raw.meta().shape[0] != wb_raw.meta().shape[0]) return failErr("mlx_quantized_matmul: batch dim mismatch");
        if (sb_raw.meta().shape[0] != wb_raw.meta().shape[0] or sb_raw.meta().shape[1] != wb_raw.meta().shape[1] or sb_raw.meta().shape[2] != ng) return failErr("mlx_quantized_matmul: 3D scales shape mismatch");
        B = @intCast(wb_raw.meta().shape[0]);
        M = @intCast(xb_raw.meta().shape[1]);
        N = @intCast(wb_raw.meta().shape[1]);
        out_dims[2] = @intCast(N);
    }

    const x_can_strided = (M <= 10) and !xb_raw.meta().isRowContiguous() and
        ((w_nd == 3 and x_nd == 3 and xb_raw.meta().strides[2] == 1 and
            xb_raw.meta().strides[0] > 0 and xb_raw.meta().strides[1] > 0 and
            xb_raw.meta().strides[0] <= std.math.maxInt(i32) and xb_raw.meta().strides[1] <= std.math.maxInt(i32)) or
            (w_nd == 2 and x_nd == 2 and xb_raw.meta().strides[1] == 1 and
                xb_raw.meta().strides[0] > 0 and xb_raw.meta().strides[0] <= std.math.maxInt(i32)));
    const xb = if (x_can_strided) blk: {
        xb_raw.retain();
        break :blk xb_raw;
    } else (ensureContiguousBox(xb_raw) catch |e| return failErr(@errorName(e)));
    defer xb.release();
    const wb = ensureContiguousBox(wb_raw) catch |e| return failErr(@errorName(e));
    defer wb.release();
    const sb = ensureContiguousBox(sb_raw) catch |e| return failErr(@errorName(e));
    defer sb.release();

    // Non-NAX 2-D plain MXFP8 / MXFP4 transposed quantized_matmul via stock MLX 0.33.0 (#1000).
    if (B == 1 and M > 0 and N > 0 and w_nd == 2) {
        if (stock_fp_mode) |sm| {
            const m_dim = std.math.cast(i32, M) orelse return failErr("mlx_quantized_matmul: M overflow");
            const n_dim = std.math.cast(i32, N) orelse return failErr("mlx_quantized_matmul: N overflow");
            const k_dim = std.math.cast(i32, K) orelse return failErr("mlx_quantized_matmul: K overflow");
            const xb_c = ensureContiguousBox(xb) catch |e| return failErr(@errorName(e));
            defer xb_c.release();
            const stock_out = qmmStockForMode(sm, b, gs, M, m_dim, N, n_dim, K, k_dim, true, xb_c, wb, sb, sb, .{ .dims = out_dims[0..x_nd], .dt = xb_c.meta().dtype }, s) catch |e| return failErr(@errorName(e));
            if (stock_out) |out_box| {
                assignResult(res, out_box);
                return 0;
            }
        }
    }

    const out = allocOutputBox(out_dims[0..x_nd], xb.meta().dtype) catch |e| return failErr(@errorName(e));
    defer out.release();

    if (B > 0 and M > 0 and N > 0) {
        const Runner = struct {
            fn run(
                ctx: *root.Context,
                enc: *ext.Encoder,
                m: root.mlx_mxfp.Mode,
                xt: ext.Tensor,
                wt: ext.Tensor,
                st: ext.Tensor,
                ot: ext.Tensor,
                bv: u32,
                mv: u32,
                nv: u32,
                kv: u32,
            ) ext.Error!void {
                return root.mlx_mxfp.mlx_abi.qmm(ctx.dev, &ctx.pipelines, enc, m, xt, wt, st, null, ot, bv, mv, nv, kv, abi_order);
            }
        };
        encodeOp(&.{ xb, wb, sb }, &.{out}, Runner.run, .{ mode, (xb.gpuTensor() catch |e| return failErr(@errorName(e))), (wb.gpuTensor() catch |e| return failErr(@errorName(e))), (sb.gpuTensor() catch |e| return failErr(@errorName(e))), out.outputTensor(), B, M, N, K }) catch |e| return failErr(@errorName(e));
    }

    assignRetained(res, out);
    return 0;
}

fn prepareGatherIndexBox(arr: mlx_array, bcast_shape: ?[]const c_int, s: mlx_stream) ?*ArrayBox {
    const raw = deviceBoxFromArr("prepareGatherIndexBox", arr) orelse return null;
    if (raw.storage == .empty or !integerIndex(raw)) return null;
    const target_dt: ext.DType = switch (raw.meta().dtype) {
        .int32, .uint32 => raw.meta().dtype,
        .int64, .int16, .int8 => .int32,
        else => .uint32,
    };
    if (bcast_shape) |shp| {
        const cur = getShape(arr);
        if (!std.mem.eql(c_int, cur, shp)) {
            var view: mlx_array = .{};
            defer _ = mlx_array_free(view);
            if (mlx_broadcast_to(&view, arr, shp.ptr, shp.len, s) != 0) return null;
            const vb = deviceBoxFromArr("prepareGatherIndexBox", view) orelse return null;
            const vc = ensureContiguousBox(vb) catch return null;
            defer vc.release();
            return castBox(vc, target_dt) catch null;
        }
    }
    const c = ensureContiguousBox(raw) catch return null;
    defer c.release();
    return castBox(c, target_dt) catch null;
}

fn mxfpGatherQmm(
    res: *mlx_array,
    x: mlx_array,
    w: mlx_array,
    scales: mlx_array,
    lhs_indices: mlx_array,
    rhs_indices: mlx_array,
    transpose_w: bool,
    group_size: mlx_optional_int,
    bits: mlx_optional_int,
    mode: root.mlx_mxfp.Mode,
    global_scale: mlx_array,
    sorted_indices: bool,
    s: mlx_stream,
) c_int {
    if (!transpose_w) return failErr("mlx_gather_qmm: mxfp requires transpose=true");
    const gs: u32 = mode.groupSize();
    const b: u32 = mode.bits();
    if (group_size.has_value and group_size.value != @as(c_int, @intCast(gs))) return failErr("mlx_gather_qmm: invalid mxfp group_size");
    if (bits.has_value and bits.value != @as(c_int, @intCast(b))) return failErr("mlx_gather_qmm: invalid mxfp bits");

    const xb_raw = deviceBoxFromArr("mxfpGatherQmm", x) orelse return failErr("mlx_gather_qmm: null x");
    const wb_raw = deviceBoxFromArr("mxfpGatherQmm", w) orelse return failErr("mlx_gather_qmm: null w");
    const sb_raw = deviceBoxFromArr("mxfpGatherQmm", scales) orelse return failErr("mlx_gather_qmm: null scales");
    if (xb_raw.storage == .empty or wb_raw.storage == .empty or sb_raw.storage == .empty) return failErr("mlx_gather_qmm: empty input");
    if (!isFloatDType(xb_raw.meta().dtype) or wb_raw.meta().ndim != 3 or sb_raw.meta().ndim != 3 or sb_raw.meta().dtype != .uint8) return failErr("mlx_gather_qmm: invalid operand rank/dtype");

    var gs_c: ?*ArrayBox = null;
    defer if (gs_c) |gb| gb.release();
    if (deviceBoxFromArr("mxfpGatherQmm", global_scale)) |gs_box| {
        if (gs_box.storage != .empty) {
            // Match Stock MLX 0.33.0 `gather_qmm`: per-expert float32 scale with shape `w.shape[:-2]`.
            if (mode != .nvfp4 or gs_box.meta().dtype != .float32 or gs_box.meta().ndim != 1 or gs_box.meta().shape[0] != wb_raw.meta().shape[0]) {
                return failErr("mlx_gather_qmm: global_scale requires nvfp4 float32 shape w.shape[:-2]");
            }
            gs_c = ensureContiguousBox(gs_box) catch |e| return failErr(@errorName(e));
        }
    }

    if (wb_raw.meta().shape[0] <= 0 or wb_raw.meta().shape[1] < 0) return failErr("mlx_gather_qmm: invalid expert dims");
    const E: u32 = @intCast(wb_raw.meta().shape[0]);
    const N: u32 = @intCast(wb_raw.meta().shape[1]);
    const K = root.mlx_mxfp.computeWeightK(mode, wb_raw.meta().dtype, wb_raw.meta().shape[2]) catch |e| return failErr(@errorName(e));
    const ng: i32 = @intCast(K / gs);
    if (sb_raw.meta().shape[0] != wb_raw.meta().shape[0] or sb_raw.meta().shape[1] != wb_raw.meta().shape[1] or sb_raw.meta().shape[2] != ng) return failErr("mlx_gather_qmm: scales shape mismatch");

    const x_nd = xb_raw.meta().ndim;
    if (x_nd < 2 or xb_raw.meta().shape[x_nd - 1] != @as(i32, @intCast(K)) or xb_raw.meta().shape[x_nd - 2] < 0) return failErr("mlx_gather_qmm: x shape mismatch");
    const R: u32 = @intCast(xb_raw.meta().shape[x_nd - 2]);
    const lhs_batches: u32 = if (R > 0) (std.math.cast(u32, xb_raw.meta().elemCount() / (@as(usize, R) * @as(usize, K))) orelse return failErr("mlx_gather_qmm: lhs_batches overflow")) else 0;

    const lhs_b_raw = deviceBoxFromArr("mxfpGatherQmm", lhs_indices);
    const rhs_b_raw = deviceBoxFromArr("mxfpGatherQmm", rhs_indices);
    const has_lhs = (lhs_b_raw != null and lhs_b_raw.?.storage != .empty);
    const has_rhs = (rhs_b_raw != null and rhs_b_raw.?.storage != .empty);

    var out_dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    var batch_nd: usize = 0;
    var lhs_c: ?*ArrayBox = null;
    defer if (lhs_c) |l| l.release();
    var rhs_c: ?*ArrayBox = null;
    defer if (rhs_c) |r| r.release();

    if (has_lhs and has_rhs) {
        var bcast: MatrixShape = undefined;
        batch_nd = matrixBatch(&bcast, getShape(lhs_indices), getShape(rhs_indices)) orelse return failErr("mlx_gather_qmm: index broadcast mismatch");
        if (batch_nd + 2 > ext.types.MAX_DIMS) return failErr("mlx_gather_qmm: output ndim exceeds MAX_DIMS");
        for (0..batch_nd) |i| out_dims[i] = bcast[i];
        lhs_c = prepareGatherIndexBox(lhs_indices, bcast[0..batch_nd], s) orelse return failErr("mlx_gather_qmm: invalid lhs_indices");
        rhs_c = prepareGatherIndexBox(rhs_indices, bcast[0..batch_nd], s) orelse return failErr("mlx_gather_qmm: invalid rhs_indices");
    } else if (has_rhs) {
        var x_batch_c: [ext.types.MAX_DIMS]c_int = @splat(0);
        for (0..x_nd - 2) |i| x_batch_c[i] = @intCast(xb_raw.meta().shape[i]);
        var bcast: MatrixShape = undefined;
        batch_nd = matrixBatch(&bcast, x_batch_c[0 .. x_nd - 2], getShape(rhs_indices)) orelse return failErr("mlx_gather_qmm: index broadcast mismatch");
        if (batch_nd + 2 > ext.types.MAX_DIMS) return failErr("mlx_gather_qmm: output ndim exceeds MAX_DIMS");
        for (0..batch_nd) |i| out_dims[i] = bcast[i];
        rhs_c = prepareGatherIndexBox(rhs_indices, bcast[0..batch_nd], s) orelse return failErr("mlx_gather_qmm: invalid rhs_indices");
    } else if (has_lhs) {
        lhs_c = prepareGatherIndexBox(lhs_indices, null, s) orelse return failErr("mlx_gather_qmm: invalid lhs_indices");
        batch_nd = lhs_c.?.meta().ndim;
        if (batch_nd + 2 > ext.types.MAX_DIMS) return failErr("mlx_gather_qmm: output ndim exceeds MAX_DIMS");
        for (0..batch_nd) |i| out_dims[i] = lhs_c.?.meta().shape[i];
    } else {
        batch_nd = x_nd - 2;
        for (0..batch_nd) |i| out_dims[i] = xb_raw.meta().shape[i];
    }
    out_dims[batch_nd] = @intCast(R);
    out_dims[batch_nd + 1] = @intCast(N);
    const out_nd: usize = batch_nd + 2;

    const M_batch: u32 = if (rhs_c) |rc|
        (std.math.cast(u32, rc.meta().elemCount()) orelse return failErr("mlx_gather_qmm: M_batch overflow"))
    else if (lhs_c) |lc|
        (std.math.cast(u32, lc.meta().elemCount()) orelse return failErr("mlx_gather_qmm: M_batch overflow"))
    else
        lhs_batches;

    // Stock MLX 0.33.0 single route owner (#1337, #579) for bf16 MXFP8/MXFP4 R==1 gather_qmm:
    // - sorted grouped `{mxfp8,mxfp4}_gather_qmm_rhs_nax` (NAX, bm 32/64) or `{mxfp8,mxfp4}_gather_qmm_rhs`
    //   (non-NAX, bm 16) when `B >= 16 && sorted_indices && !has_lhs && has_rhs && B/E >= 4`;
    // - Metal 3.2 `{mxfp8,mxfp4}_gather_qmv{,_fast}` otherwise (both NAX and non-NAX).
    if ((mode == .mxfp8 or mode == .mxfp4) and M_batch > 0 and R == 1 and N > 0 and gs_c == null and xb_raw.meta().dtype == .bfloat16) blk_mxfp_route: {
        if (lhs_batches == 0) return failErr("mlx_gather_qmm: zero lhs_batches");
        const b_i32 = std.math.cast(i32, M_batch) orelse break :blk_mxfp_route;
        const e_i32 = std.math.cast(i32, E) orelse break :blk_mxfp_route;
        const n_i32 = std.math.cast(i32, N) orelse break :blk_mxfp_route;
        const k_i32 = std.math.cast(i32, K) orelse break :blk_mxfp_route;
        const x_rows_i32 = std.math.cast(i32, lhs_batches) orelse break :blk_mxfp_route;
        const supports_nax = blk_nax: {
            const ac = activeContext() catch |e| return failErr(@errorName(e));
            defer ac.release();
            break :blk_nax ac.ctx.dev.info.supportsNax();
        };
        const route = stock_route.routeGatherQmm(.{
            .mode = if (mode == .mxfp8) .mxfp8 else .mxfp4,
            .dtype = .bfloat16,
            .bits = @intCast(b),
            .group_size = 32,
            .transpose = transpose_w,
            .m = 1,
            .b = b_i32,
            .e = e_i32,
            .n = n_i32,
            .k = k_i32,
            .sorted_indices = sorted_indices,
            .has_lhs_indices = has_lhs,
            .has_rhs_indices = has_rhs,
            .supports_nax = supports_nax,
        });
        switch (route) {
            .rhs => |plan| {
                const wb_s = ensureContiguousBox(wb_raw) catch |e| return failErr(@errorName(e));
                defer wb_s.release();
                const sb_s = ensureContiguousBox(sb_raw) catch |e| return failErr(@errorName(e));
                defer sb_s.release();
                const x_rc = if (lhs_batches == M_batch)
                    (ensureContiguousBox(xb_raw) catch |e| return failErr(@errorName(e)))
                else blk_x: {
                    var bcast_x: [ext.types.MAX_DIMS]c_int = @splat(0);
                    for (0..batch_nd) |i| bcast_x[i] = @intCast(out_dims[i]);
                    bcast_x[batch_nd] = 1;
                    bcast_x[batch_nd + 1] = k_i32;
                    var xv = mlx_array_new();
                    defer _ = mlx_array_free(xv);
                    if (mlx_broadcast_to(&xv, x, &bcast_x, batch_nd + 2, s) != 0) return failErr("mlx_gather_qmm: x broadcast failed");
                    const xvb = deviceBoxFromArr("mxfpGatherQmm", xv) orelse return failErr("mlx_gather_qmm: null x_view");
                    break :blk_x ensureContiguousBox(xvb) catch |e| return failErr(@errorName(e));
                };
                defer x_rc.release();

                const rhs_u32 = castBox(rhs_c.?, .uint32) catch |e| return failErr(@errorName(e));
                defer rhs_u32.release();

                const offset_dims = [_]i32{e_i32};
                const RunnerRhs = struct {
                    fn run(
                        ctx: *root.Context,
                        enc: *ext.Encoder,
                        outs: []const *ArrayBox,
                        pl: stock_route.RhsPlan,
                        xt: ext.Tensor,
                        wt_: ext.Tensor,
                        st: ext.Tensor,
                        idx: ext.Tensor,
                        m_r: i32,
                        n_d: i32,
                        k_d: i32,
                        e_d: i32,
                    ) ext.Error!void {
                        try stock_route.encodeGatherQmmRhs(
                            ctx,
                            enc,
                            pl,
                            xt,
                            wt_,
                            st,
                            null,
                            idx,
                            outs[0].outputTensor(),
                            outs[1].outputTensor(),
                            m_r,
                            n_d,
                            k_d,
                            e_d,
                        );
                    }
                };
                const x_t = x_rc.gpuTensor() catch |e| return failErr(@errorName(e));
                const w_t = wb_s.gpuTensor() catch |e| return failErr(@errorName(e));
                const s_t = sb_s.gpuTensor() catch |e| return failErr(@errorName(e));
                const idx_t = rhs_u32.gpuTensor() catch |e| return failErr(@errorName(e));
                const outs = encodeOpAllocN(
                    2,
                    &.{ x_rc, wb_s, sb_s, rhs_u32 },
                    .{
                        .{ .dims = &offset_dims, .dt = .int32 },
                        .{ .dims = out_dims[0..out_nd], .dt = .bfloat16 },
                    },
                    RunnerRhs.run,
                    .{ plan, x_t, w_t, s_t, idx_t, b_i32, n_i32, k_i32, e_i32 },
                ) catch |e| return failErr(@errorName(e));
                outs[0].release();
                defer outs[1].release();
                assignRetained(res, outs[1]);
                return 0;
            },
            .qmv => |plan| {
                const xb_s = ensureContiguousBox(xb_raw) catch |e| return failErr(@errorName(e));
                defer xb_s.release();
                const wb_s = ensureContiguousBox(wb_raw) catch |e| return failErr(@errorName(e));
                defer wb_s.release();
                const sb_s = ensureContiguousBox(sb_raw) catch |e| return failErr(@errorName(e));
                defer sb_s.release();

                const lhs_q_opt: ?*ArrayBox = if (has_lhs) lhs_b_raw else null;
                const rhs_q_opt: ?*ArrayBox = if (has_rhs) rhs_b_raw else null;
                const gi = gatherBroadcastIndices(lhs_q_opt, rhs_q_opt, xb_s.meta().shape[0 .. x_nd - 2], wb_s.meta().shape[0..1]) catch {
                    return failErr("mlx_gather_qmm: indices must be integer and broadcast together");
                };
                defer gi.release();
                const lhs_u32 = normalizeGatherIndexU32(gi.lhs, x_rows_i32, s) catch |e| return failErr(@errorName(e));
                defer lhs_u32.release();
                const rhs_u32 = normalizeGatherIndexU32(gi.rhs, e_i32, s) catch |e| return failErr(@errorName(e));
                defer rhs_u32.release();

                const RunnerQmv = struct {
                    fn run(
                        ctx: *root.Context,
                        enc: *ext.Encoder,
                        outs: []const *ArrayBox,
                        pl: stock_route.GatherQmvPlan,
                        xt: ext.Tensor,
                        wt_: ext.Tensor,
                        st: ext.Tensor,
                        lt: ext.Tensor,
                        rt_idx: ext.Tensor,
                        xr: i32,
                        b_d: i32,
                        e_d: i32,
                        n_d: i32,
                        k_d: i32,
                    ) ext.Error!void {
                        try stock_route.encodeGatherQmv(
                            ctx,
                            enc,
                            pl,
                            xt,
                            wt_,
                            st,
                            null,
                            lt,
                            rt_idx,
                            outs[0].outputTensor(),
                            xr,
                            1,
                            b_d,
                            e_d,
                            n_d,
                            k_d,
                        );
                    }
                };
                const x_t = xb_s.gpuTensor() catch |e| return failErr(@errorName(e));
                const w_t = wb_s.gpuTensor() catch |e| return failErr(@errorName(e));
                const s_t = sb_s.gpuTensor() catch |e| return failErr(@errorName(e));
                const l_t = lhs_u32.gpuTensor() catch |e| return failErr(@errorName(e));
                const r_t = rhs_u32.gpuTensor() catch |e| return failErr(@errorName(e));
                const out_qmv = encodeOpAlloc1(
                    &.{ xb_s, wb_s, sb_s, lhs_u32, rhs_u32 },
                    .{ .dims = out_dims[0..out_nd], .dt = .bfloat16 },
                    RunnerQmv.run,
                    .{ plan, x_t, w_t, s_t, l_t, r_t, x_rows_i32, b_i32, e_i32, n_i32, k_i32 },
                ) catch |e| return failErr(@errorName(e));
                defer out_qmv.release();
                assignRetained(res, out_qmv);
                return 0;
            },
            .legacy_fallback => {},
        }
    }

    var xb: *ArrayBox = undefined;
    var eff_lhs_batches: u32 = lhs_batches;
    var needs_x_bcast = false;
    if (lhs_c == null and rhs_c != null and M_batch > lhs_batches and lhs_batches > 1) {
        const x_bnd = x_nd - 2;
        if ((M_batch % lhs_batches) != 0 or x_bnd != batch_nd) {
            needs_x_bcast = true;
        } else {
            var seen_bcast = false;
            for (0..x_bnd) |di| {
                const xd = xb_raw.meta().shape[di];
                const rd = rhs_c.?.meta().shape[di];
                if (xd == rd) {
                    if (seen_bcast and xd != 1) {
                        needs_x_bcast = true;
                        break;
                    }
                } else if (xd == 1) {
                    seen_bcast = true;
                } else {
                    needs_x_bcast = true;
                    break;
                }
            }
        }
    }
    if (needs_x_bcast) {
        var bcast_x_dims: [ext.types.MAX_DIMS]c_int = @splat(0);
        for (0..batch_nd) |i| bcast_x_dims[i] = @intCast(out_dims[i]);
        bcast_x_dims[batch_nd] = @intCast(R);
        bcast_x_dims[batch_nd + 1] = @intCast(K);
        var x_view: mlx_array = .{};
        defer _ = mlx_array_free(x_view);
        if (mlx_broadcast_to(&x_view, x, &bcast_x_dims, batch_nd + 2, s) != 0) return failErr("mlx_gather_qmm: x broadcast failed");
        const xvb = deviceBoxFromArr("mxfpGatherQmm", x_view) orelse return failErr("mlx_gather_qmm: null x_view");
        xb = ensureContiguousBox(xvb) catch |e| return failErr(@errorName(e));
        eff_lhs_batches = M_batch;
    } else {
        xb = ensureContiguousBox(xb_raw) catch |e| return failErr(@errorName(e));
    }
    defer xb.release();
    const wb = ensureContiguousBox(wb_raw) catch |e| return failErr(@errorName(e));
    defer wb.release();
    const sb = ensureContiguousBox(sb_raw) catch |e| return failErr(@errorName(e));
    defer sb.release();

    const out = allocOutputBox(out_dims[0..out_nd], xb.meta().dtype) catch |e| return failErr(@errorName(e));
    defer out.release();

    if (M_batch > 0 and R > 0 and N > 0) {
        if (eff_lhs_batches == 0) return failErr("mlx_gather_qmm: zero lhs_batches");
        const io_dt = root.mlx_mxfp.dtypeCode(xb.meta().dtype) catch |e| return failErr(@errorName(e));
        const has_lhs_mode: u32 = if (lhs_c != null)
            1
        else if (M_batch > eff_lhs_batches and (M_batch % eff_lhs_batches) == 0)
            2
        else
            0;
        const params: root.mlx_mxfp.QsMxfpGatherQmmParams = .{
            .M_batch = M_batch,
            .R = R,
            .N = N,
            .K = K,
            .E = E,
            .lhs_batches = eff_lhs_batches,
            .has_lhs_idx = has_lhs_mode,
            .has_rhs_idx = if (rhs_c != null) 1 else 0,
            .lhs_is_u32 = if (lhs_c != null and lhs_c.?.meta().dtype == .uint32) 1 else 0,
            .rhs_is_u32 = if (rhs_c != null and rhs_c.?.meta().dtype == .uint32) 1 else 0,
            .io_dtype = io_dt,
            .has_global_scale = if (mode == .nvfp4 and gs_c != null) 1 else 0,
        };
        const lt: ?ext.Tensor = if (lhs_c) |lc| (lc.gpuTensor() catch return -1) else null;
        const rt_t: ?ext.Tensor = if (rhs_c) |rc| (rc.gpuTensor() catch return -1) else null;
        const gs_t: ?ext.Tensor = if (gs_c) |gb| (gb.gpuTensor() catch return -1) else null;
        const Runner = struct {
            fn run(
                ctx: *root.Context,
                enc: *ext.Encoder,
                m: root.mlx_mxfp.Mode,
                xt: ext.Tensor,
                wt: ext.Tensor,
                st: ext.Tensor,
                l_opt: ?ext.Tensor,
                r_opt: ?ext.Tensor,
                g_opt: ?ext.Tensor,
                ot: ext.Tensor,
                p: root.mlx_mxfp.QsMxfpGatherQmmParams,
            ) ext.Error!void {
                return root.mlx_mxfp.mlx_abi.gatherQmm(ctx.dev, &ctx.pipelines, enc, m, xt, wt, st, l_opt, r_opt, g_opt, ot, p, abi_order);
            }
        };
        var ins_buf: [6]*ArrayBox = undefined;
        var n_ins: usize = 0;
        ins_buf[n_ins] = xb;
        n_ins += 1;
        ins_buf[n_ins] = wb;
        n_ins += 1;
        ins_buf[n_ins] = sb;
        n_ins += 1;
        if (lhs_c) |lc| {
            ins_buf[n_ins] = lc;
            n_ins += 1;
        }
        if (rhs_c) |rc| {
            ins_buf[n_ins] = rc;
            n_ins += 1;
        }
        if (gs_c) |gb| {
            ins_buf[n_ins] = gb;
            n_ins += 1;
        }
        encodeOp(ins_buf[0..n_ins], &.{out}, Runner.run, .{ mode, (xb.gpuTensor() catch return -1), (wb.gpuTensor() catch return -1), (sb.gpuTensor() catch return -1), lt, rt_t, gs_t, out.outputTensor(), params }) catch |e| return failErr(@errorName(e));
    }

    assignRetained(res, out);
    return 0;
}

/// Row-invariant QMV for 2D `[M, K]` or 3D `[B, M, K]` (`M <= 16`, `bf16` input):
/// supports `"affine"` (`bits=8`, `bf16` scales/biases) and `"mxfp8"`/`"mxfp4"`/`"nvfp4"`.
pub fn qsRowQmv(
    res: *mlx_array,
    x: mlx_array,
    w: mlx_array,
    scales: mlx_array,
    biases: mlx_array,
    group_size: c_int,
    bits: c_int,
    mode: [*:0]const u8,
    _: mlx_stream,
) c_int {
    const xb_raw = deviceBoxFromArr("qsRowQmv", x) orelse return failErr("qsRowQmv: null x");
    const wb_raw = deviceBoxFromArr("qsRowQmv", w) orelse return failErr("qsRowQmv: null w");
    const sb_raw = deviceBoxFromArr("qsRowQmv", scales) orelse return failErr("qsRowQmv: null scales");
    if (xb_raw.storage == .empty or wb_raw.storage == .empty or sb_raw.storage == .empty) return failErr("qsRowQmv: empty input");
    if (xb_raw.meta().dtype != .bfloat16) return failErr("qsRowQmv: x must be bfloat16");

    const x_nd = xb_raw.meta().ndim;
    const w_nd = wb_raw.meta().ndim;
    if (!((x_nd == 2 and w_nd == 2) or (x_nd == 3 and w_nd == 3 and xb_raw.meta().shape[0] == wb_raw.meta().shape[0]))) return failErr("qsRowQmv: invalid operand ranks");
    if (sb_raw.meta().ndim != w_nd) return failErr("qsRowQmv: scales rank mismatch");

    const B_i: i32 = if (x_nd == 3) xb_raw.meta().shape[0] else 1;
    const M_i: i32 = xb_raw.meta().shape[x_nd - 2];
    const K_x: i32 = xb_raw.meta().shape[x_nd - 1];
    const N_i: i32 = wb_raw.meta().shape[w_nd - 2];
    if (B_i < 0 or M_i < 0 or M_i > 16 or K_x <= 0 or N_i < 0) return failErr("qsRowQmv: invalid dimensions");
    if (x_nd == 3 and sb_raw.meta().shape[0] != B_i) return failErr("qsRowQmv: scales batch mismatch");
    if (sb_raw.meta().shape[w_nd - 2] != N_i) return failErr("qsRowQmv: scales N mismatch");

    const B: u32 = @intCast(B_i);
    const M: u32 = @intCast(M_i);
    const N: u32 = @intCast(N_i);
    const mode_span = std.mem.span(mode);

    var out_dims: [ext.types.MAX_DIMS]i32 = xb_raw.meta().shape;
    out_dims[x_nd - 1] = N_i;

    if (std.mem.eql(u8, mode_span, "affine")) {
        if (bits != 8 or group_size < 8 or @rem(group_size, 8) != 0) return failErr("qsRowQmv: affine requires bits=8 and group_size%8==0");
        if (wb_raw.meta().dtype != .uint32 or sb_raw.meta().dtype != .bfloat16) return failErr("qsRowQmv: affine requires uint32 weights and bf16 scales");
        const bb_raw = deviceBoxFromArr("qsRowQmv", biases) orelse return failErr("qsRowQmv: affine requires biases");
        if (bb_raw.storage == .empty or bb_raw.meta().dtype != .bfloat16 or bb_raw.meta().ndim != w_nd) return failErr("qsRowQmv: invalid affine biases");

        const w_last: i32 = wb_raw.meta().shape[w_nd - 1];
        if (w_last <= 0) return failErr("qsRowQmv: invalid weight K");
        const K: u32 = std.math.mul(u32, @intCast(w_last), 4) catch return failErr("qsRowQmv: K overflow");
        const gs: u32 = @intCast(group_size);
        if (K != @as(u32, @intCast(K_x)) or (K % gs) != 0) return failErr("qsRowQmv: K mismatch");
        const ng: i32 = @intCast(K / gs);
        if (sb_raw.meta().shape[w_nd - 1] != ng) return failErr("qsRowQmv: scales group count mismatch");
        for (0..w_nd) |i| {
            if (bb_raw.meta().shape[i] != sb_raw.meta().shape[i]) return failErr("qsRowQmv: biases shape mismatch");
        }

        const xb = ensureContiguousBox(xb_raw) catch |e| return failErr(@errorName(e));
        defer xb.release();
        const wb = ensureContiguousBox(wb_raw) catch |e| return failErr(@errorName(e));
        defer wb.release();
        const sb = ensureContiguousBox(sb_raw) catch |e| return failErr(@errorName(e));
        defer sb.release();
        const bb = ensureContiguousBox(bb_raw) catch |e| return failErr(@errorName(e));
        defer bb.release();

        const out = allocOutputBox(out_dims[0..x_nd], .bfloat16) catch |e| return failErr(@errorName(e));
        defer out.release();

        if (B > 0 and M > 0 and N > 0) {
            const RunnerAff = struct {
                fn run(
                    ctx: *root.Context,
                    enc: *ext.Encoder,
                    xt: ext.Tensor,
                    wt: ext.Tensor,
                    st: ext.Tensor,
                    bt: ext.Tensor,
                    ot: ext.Tensor,
                    bv: u32,
                    mv: u32,
                    nv: u32,
                    kv: u32,
                    gsv: u32,
                ) ext.Error!void {
                    return root.mlx_mxfp.mlx_abi.affineQmvRowInv(ctx.dev, &ctx.pipelines, enc, xt, wt, st, bt, ot, bv, mv, nv, kv, gsv, abi_order);
                }
            };
            encodeOp(&.{ xb, wb, sb, bb }, &.{out}, RunnerAff.run, .{ (xb.gpuTensor() catch |e| return failErr(@errorName(e))), (wb.gpuTensor() catch |e| return failErr(@errorName(e))), (sb.gpuTensor() catch |e| return failErr(@errorName(e))), (bb.gpuTensor() catch |e| return failErr(@errorName(e))), out.outputTensor(), B, M, N, K, gs }) catch |e| return failErr(@errorName(e));
        }
        assignRetained(res, out);
        return 0;
    }

    const fp_mode = root.mlx_mxfp.Mode.parse(mode_span) orelse return failErr("qsRowQmv: unsupported mode");
    if (bits != @as(c_int, @intCast(fp_mode.bits())) or group_size != @as(c_int, @intCast(fp_mode.groupSize()))) return failErr("qsRowQmv: invalid mxfp bits/group_size");
    if (sb_raw.meta().dtype != .uint8) return failErr("qsRowQmv: mxfp requires uint8 scales");
    const K = root.mlx_mxfp.computeWeightK(fp_mode, wb_raw.meta().dtype, wb_raw.meta().shape[w_nd - 1]) catch |e| return failErr(@errorName(e));
    if (K != @as(u32, @intCast(K_x))) return failErr("qsRowQmv: K mismatch");
    const ng: i32 = @intCast(K / fp_mode.groupSize());
    if (sb_raw.meta().shape[w_nd - 1] != ng) return failErr("qsRowQmv: scales group count mismatch");

    const x_can_strided = (M <= 10) and !xb_raw.meta().isRowContiguous() and
        ((w_nd == 3 and x_nd == 3 and xb_raw.meta().strides[2] == 1 and
            xb_raw.meta().strides[0] > 0 and xb_raw.meta().strides[1] > 0 and
            xb_raw.meta().strides[0] <= std.math.maxInt(i32) and xb_raw.meta().strides[1] <= std.math.maxInt(i32)) or
            (w_nd == 2 and x_nd == 2 and xb_raw.meta().strides[1] == 1 and
                xb_raw.meta().strides[0] > 0 and xb_raw.meta().strides[0] <= std.math.maxInt(i32)));
    const xb = if (x_can_strided) blk: {
        xb_raw.retain();
        break :blk xb_raw;
    } else (ensureContiguousBox(xb_raw) catch |e| return failErr(@errorName(e)));
    defer xb.release();
    const wb = ensureContiguousBox(wb_raw) catch |e| return failErr(@errorName(e));
    defer wb.release();
    const sb = ensureContiguousBox(sb_raw) catch |e| return failErr(@errorName(e));
    defer sb.release();

    const out = allocOutputBox(out_dims[0..x_nd], .bfloat16) catch |e| return failErr(@errorName(e));
    defer out.release();

    if (B > 0 and M > 0 and N > 0) {
        const RunnerFp = struct {
            fn run(
                ctx: *root.Context,
                enc: *ext.Encoder,
                m: root.mlx_mxfp.Mode,
                xt: ext.Tensor,
                wt: ext.Tensor,
                st: ext.Tensor,
                ot: ext.Tensor,
                bv: u32,
                mv: u32,
                nv: u32,
                kv: u32,
            ) ext.Error!void {
                return root.mlx_mxfp.mlx_abi.qmv(ctx.dev, &ctx.pipelines, enc, m, xt, wt, st, null, ot, bv, mv, nv, kv, abi_order);
            }
        };
        encodeOp(&.{ xb, wb, sb }, &.{out}, RunnerFp.run, .{ fp_mode, (xb.gpuTensor() catch return -1), (wb.gpuTensor() catch return -1), (sb.gpuTensor() catch return -1), out.outputTensor(), B, M, N, K }) catch |e| return failErr(@errorName(e));
    }

    assignRetained(res, out);
    return 0;
}

/// Allocate an uninitialized pooled/arena GPU array with zero GPU fill dispatch.
pub fn qsAllocUninit(res: *mlx_array, shape: ?[*]const c_int, ndim: usize, dtype: mlx_dtype) c_int {
    if (ndim > ext.types.MAX_DIMS) return failErr("qsAllocUninit: ndim exceeds MAX_DIMS");
    const dt = toQsDType(dtype) catch |e| return failErr(@errorName(e));
    if (ndim == 0) {
        const zero_bytes: [8]u8 = @splat(0);
        const scalar_arr = mlx_array_new_data(&zero_bytes, null, 0, dtype);
        if (scalar_arr.ctx == null) return failErr("qsAllocUninit: OutOfMemory");
        assignResult(res, deviceBoxFromArr("qsAllocUninit", scalar_arr).?);
        return 0;
    }
    const sp = shape orelse return failErr("qsAllocUninit: null shape");
    var dims: [ext.types.MAX_DIMS]i32 = @splat(0);
    for (0..ndim) |i| {
        if (sp[i] < 0) return failErr("qsAllocUninit: negative dim");
        dims[i] = @intCast(sp[i]);
    }
    const out = allocOutputBox(dims[0..ndim], dt) catch |e| return failErr(@errorName(e));
    assignResult(res, out);
    return 0;
}

/// Hand-written Metal 4 NAX widening NT GEMM:
/// `y f32 [M, N] = a [M, K] @ b [N, K]^T` (`bf16`/`f16`/`f32` inputs, `f32` output, optional `kblk`).
pub fn qsGemmNtWiden(res: *mlx_array, a: mlx_array, b: mlx_array, kblk: u32, _: mlx_stream) c_int {
    const ab_raw = deviceBoxFromArr("qsGemmNtWiden", a) orelse return failErr("qsGemmNtWiden: null a");
    const bb_raw = deviceBoxFromArr("qsGemmNtWiden", b) orelse return failErr("qsGemmNtWiden: null b");
    if (ab_raw.storage == .empty or bb_raw.storage == .empty) return failErr("qsGemmNtWiden: empty input");
    if (ab_raw.meta().ndim != 2 or bb_raw.meta().ndim != 2) return failErr("qsGemmNtWiden: requires 2D inputs");
    if (!isFloatDType(ab_raw.meta().dtype) or !isFloatDType(bb_raw.meta().dtype)) return failErr("qsGemmNtWiden: requires floating-point inputs");

    const M_i: i32 = ab_raw.meta().shape[0];
    const K_i: i32 = ab_raw.meta().shape[1];
    const N_i: i32 = bb_raw.meta().shape[0];
    if (M_i < 0 or N_i < 0 or K_i < 0 or bb_raw.meta().shape[1] != K_i) return failErr("qsGemmNtWiden: shape mismatch");

    const ab = ensureContiguousBox(ab_raw) catch |e| return failErr(@errorName(e));
    defer ab.release();
    const bb = ensureContiguousBox(bb_raw) catch |e| return failErr(@errorName(e));
    defer bb.release();

    const out_dims = [_]i32{ M_i, N_i };
    const out = allocOutputBox(&out_dims, .float32) catch |e| return failErr(@errorName(e));
    defer out.release();

    if (M_i > 0 and N_i > 0) {
        const M: u32 = @intCast(M_i);
        const N: u32 = @intCast(N_i);
        const K: u32 = @intCast(K_i);
        const Runner = struct {
            fn run(
                ctx: *root.Context,
                enc: *ext.Encoder,
                at: ext.Tensor,
                bt: ext.Tensor,
                ot: ext.Tensor,
                mv: u32,
                nv: u32,
                kv: u32,
                kb: u32,
            ) ext.Error!void {
                return root.mlx_mxfp.mlx_abi.gemmNtWiden(ctx.dev, &ctx.pipelines, enc, at, bt, ot, mv, nv, kv, kb, abi_order);
            }
        };
        encodeOp(&.{ ab, bb }, &.{out}, Runner.run, .{ (ab.gpuTensor() catch |e| return failErr(@errorName(e))), (bb.gpuTensor() catch |e| return failErr(@errorName(e))), out.outputTensor(), M, N, K, kblk }) catch |e| return failErr(@errorName(e));
    }

    assignRetained(res, out);
    return 0;
}
