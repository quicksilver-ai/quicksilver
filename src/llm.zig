//! Composable model operations. All views borrow their backing storage.
//! Keep the context, inputs and exclusive scratch arena alive through completion.
const std = @import("std");
const qs = @import("root.zig");
const ops = qs.ops;
const fused = qs.ext.llm;
const kv_pool_mod = @import("kv/pool.zig");
const kv_ledger = @import("kv/ledger.zig");
const Tensor = qs.Tensor;
const Error = qs.Error;

pub const KvPool = kv_pool_mod.KvPool;
pub const KvPoolConfig = kv_pool_mod.KvPoolConfig;
pub const KvLease = kv_pool_mod.KvLease;
pub const KvError = kv_pool_mod.KvError;
pub const RopeConfig = kv_pool_mod.RopeConfig;
pub const PagedAttnConfig = kv_pool_mod.PagedAttnConfig;
pub const BindItem = kv_ledger.BindItem;

var g_next_step_token: std.atomic.Value(u64) = .init(0);

pub const Weight = fused.QuantWeight;
pub const Activation = enum { silu, gelu };
pub const Op = enum { gather, rms_norm, linear, gated, add, rope, attention, append_kv, top_k, grouped_linear, combine, recurrent, cast };

pub const StateMode = enum { none, contiguous_kv, paged_kv, recurrent };

/// Fixed-capacity shape descriptor for preflight requirements.
pub const Shape = struct {
    dims: [qs.types.MAX_DIMS]i32 = @splat(0),
    ndim: u8 = 0,

    /// Build a shape from positive dimensions (at most `types.MAX_DIMS`).
    pub fn from(dims_in: []const i32) Error!Shape {
        if (dims_in.len > qs.types.MAX_DIMS) return error.InvalidShape;
        var s: Shape = .{};
        for (dims_in, 0..) |d, i| {
            if (d <= 0) return error.InvalidShape;
            s.dims[i] = d;
        }
        s.ndim = @intCast(dims_in.len);
        return s;
    }

    pub fn slice(self: *const Shape) []const i32 {
        return self.dims[0..self.ndim];
    }
};

pub const PreflightReason = enum {
    unsupported_backend,
    unsupported_op,
    unsupported_dtype,
    unsupported_math_order,
    unsupported_weight_format,
    unsupported_state_mode,
    shape_exceeds_limit,
};

/// First unsupported requirement reported by `preflight`. `detail` is a static diagnostic.
pub const PreflightError = struct {
    layer: u32,
    op: Op,
    reason: PreflightReason,
    backend: qs.BackendKind,
    detail: []const u8 = "",
};

pub const Requirement = struct {
    layer: u32 = 0,
    op: Op,
    dtype: qs.DType = .bfloat16,
    weight_format: ?fused.QuantFormat = null,
    state_mode: StateMode = .none,
    max_shape: Shape = .{},
};

fn preflightOne(backend: qs.BackendKind, order: qs.MathOrder, r: Requirement) ?PreflightError {
    const fail = struct {
        fn f(req: Requirement, be: qs.BackendKind, reason: PreflightReason, detail: []const u8) ?PreflightError {
            return .{ .layer = req.layer, .op = req.op, .reason = reason, .backend = be, .detail = detail };
        }
    }.f;

    switch (backend) {
        .hip, .rdna4_hsa => return fail(r, backend, .unsupported_backend, "no native LLM operations are implemented on this backend"),
        .cuda => {
            if (order != .fast_lossless) return fail(r, backend, .unsupported_math_order, "CUDA LLM operations require fast_lossless math order");
            if (r.op != .rms_norm and r.op != .gated) return fail(r, backend, .unsupported_op, "operation is not implemented on CUDA");
            if (r.op == .rms_norm and r.dtype != .float32 and r.dtype != .bfloat16) return fail(r, backend, .unsupported_dtype, "CUDA rms_norm supports only float32 and bfloat16");
            if (r.op == .gated and r.dtype != .bfloat16) return fail(r, backend, .unsupported_dtype, "CUDA gated supports only bfloat16");
            if (r.weight_format != null) return fail(r, backend, .unsupported_weight_format, "weight formats are not implemented on CUDA");
            if (r.state_mode == .recurrent) return fail(r, backend, .unsupported_state_mode, "recurrent state is not implemented on CUDA");
        },
        .metal => {
            const dtype_ok = switch (r.op) {
                .gather, .rms_norm, .cast, .rope => r.dtype == .bfloat16 or r.dtype == .float32,
                else => r.dtype == .bfloat16,
            };
            if (!dtype_ok) return fail(r, backend, .unsupported_dtype, "activation dtype is not supported for this operation on Metal");
            if (r.weight_format) |wf| {
                if (r.op != .linear and r.op != .grouped_linear) {
                    return fail(r, backend, .unsupported_weight_format, "operation does not consume a weight format");
                }
                if (wf != .bf16_nt and wf != .bf16_nn and wf != .q4_g64_affine) {
                    return fail(r, backend, .unsupported_weight_format, "weight format is not supported on Metal");
                }
            }
            const state_ok = switch (r.op) {
                .attention, .append_kv => r.state_mode == .none or r.state_mode == .contiguous_kv or r.state_mode == .paged_kv,
                .recurrent => r.state_mode == .none or r.state_mode == .recurrent,
                else => r.state_mode == .none,
            };
            if (!state_ok) return fail(r, backend, .unsupported_state_mode, "state mode is not supported for this operation on Metal");
        },
    }

    if (r.max_shape.ndim > 0) {
        if (r.max_shape.ndim > qs.types.MAX_DIMS) return fail(r, backend, .shape_exceeds_limit, "shape rank exceeds the maximum dimension count");
        var elems: u64 = 1;
        for (r.max_shape.slice()) |d| {
            if (d <= 0) return fail(r, backend, .shape_exceeds_limit, "shape dimensions must be positive");
            elems = std.math.mul(u64, elems, @intCast(d)) catch return fail(r, backend, .shape_exceeds_limit, "shape element count overflows");
            if (elems > std.math.maxInt(u32)) return fail(r, backend, .shape_exceeds_limit, "shape element count exceeds the 32-bit kernel index limit");
        }
    }
    return null;
}

/// Validate every model requirement against a backend and math order, returning the first
/// unsupported `(layer, op, reason, backend, detail)` without touching a device or allocating.
pub fn preflight(backend: qs.BackendKind, order: qs.MathOrder, required: []const Requirement) ?PreflightError {
    for (required) |r| {
        if (preflightOne(backend, order, r)) |err| return err;
    }
    return null;
}

/// Compatibility wrapper: index of the first unsupported requirement, or `null` when all pass.
pub fn firstUnsupported(backend: qs.BackendKind, order: qs.MathOrder, required: []const Requirement) ?usize {
    for (required, 0..) |r, i| {
        if (preflightOne(backend, order, r) != null) return i;
    }
    return null;
}

/// Zero-copy view of `t` with new dimensions. Succeeds only when the new shape is representable
/// without a copy (contiguous reshape or coalescable strided split); otherwise returns `InvalidShape`.
fn viewTensor(t: Tensor, dims: []const i32) Error!Tensor {
    if (dims.len == 0 or dims.len > qs.types.MAX_DIMS) return error.InvalidShape;
    for (dims) |d| if (d < 0) return error.InvalidShape;
    return t.tryReshapeView(dims) orelse error.InvalidShape;
}

fn sliceTensor(t: Tensor, start: usize, count: usize) Error!Tensor {
    return t.sliceDim0(start, count);
}

/// Zero-copy view of `t` with new dimensions. Succeeds only when the new shape is representable
/// without a copy (contiguous reshape or coalescable strided split); otherwise returns `InvalidShape`.
pub fn view(t: Tensor, dims: []const i32) Error!Tensor {
    return viewTensor(t, dims);
}

/// Zero-copy slice along the leading dimension (`[start .. start + count, ...]`).
pub fn slice(t: Tensor, start: usize, count: usize) Error!Tensor {
    return sliceTensor(t, start, count);
}

fn dense(t: Tensor) Error!void {
    if (t.ndim == 0 or t.ndim > qs.types.MAX_DIMS or !t.isRowContiguous()) return error.InvalidShape;
    var count: u32 = 1;
    for (t.shapeSlice()) |d| {
        if (d <= 0) return error.InvalidShape;
        count = std.math.mul(u32, count, @intCast(d)) catch return error.InvalidShape;
    }
}

fn same(a: Tensor, b: Tensor) Error!void {
    try dense(a);
    try dense(b);
    if (a.dtype != b.dtype) return error.InvalidDType;
    if (!std.mem.eql(i32, a.shapeSlice(), b.shapeSlice())) return error.InvalidShape;
}

/// Validate the physical layout without touching weight bytes or opening a device.
pub fn outputWidth(w: Weight, k: i32) Error!i32 {
    const t = w.weight;
    try dense(t);
    if (t.ndim != 2 or k <= 0) return error.InvalidShape;
    switch (w.format) {
        .bf16_nt, .bf16_nn => {
            if (t.dtype != .bfloat16) return error.InvalidDType;
            if (w.scales != null or w.biases != null) return error.InvalidShape;
            const axis: usize = if (w.format == .bf16_nt) 1 else 0;
            if (t.shape[axis] != k) return error.InvalidShape;
            return t.shape[1 - axis];
        },
        .q4_g64_affine => {
            if (t.dtype != .uint32) return error.InvalidDType;
            if (@mod(k, 64) != 0 or t.shape[1] != @divExact(k, 8)) return error.InvalidShape;
            const scales = w.scales orelse return error.InvalidShape;
            try same(scales, w.biases orelse return error.InvalidShape);
            if (scales.dtype != .bfloat16) return error.InvalidDType;
            if (scales.ndim != 2 or scales.shape[0] != t.shape[0] or scales.shape[1] != @divExact(k, 64)) return error.InvalidShape;
            return t.shape[0];
        },
    }
}

const OpaqueStep = opaque {};

/// File-private execution state owned solely by `Step`. Keeps `cmd` and bound KV lease
/// records unreachable outside `src/llm.zig` (`D01`/`P03`).
const StepImpl = struct {
    cmd: qs.CommandBuffer,
    leases: std.ArrayListUnmanaged(*kv_pool_mod.OpaqueLease) = .empty,
    submitted_ever: bool = false,
    step_token: u64,

    fn asOpaque(self: *StepImpl) *OpaqueStep {
        return @ptrCast(self);
    }

    fn fromOpaque(ptr: *OpaqueStep) *StepImpl {
        return @ptrCast(@alignCast(ptr));
    }

    fn fromOpaqueConst(ptr: *const OpaqueStep) *const StepImpl {
        return @ptrCast(@alignCast(ptr));
    }
};

pub const Step = struct {
    ctx: *qs.Context,
    scratch: *qs.Arena,
    mark: qs.ArenaMark,
    enc: qs.Encoder,
    phase: enum { recording, submitted, complete, failed, closed } = .recording,
    _state: ?*OpaqueStep,

    fn statePtr(self: *Step) ?*StepImpl {
        const ptr = self._state orelse return null;
        return StepImpl.fromOpaque(ptr);
    }

    fn stateConstPtr(self: *const Step) ?*const StepImpl {
        const ptr = self._state orelse return null;
        return StepImpl.fromOpaqueConst(ptr);
    }

    pub fn begin(ctx: *qs.Context, scratch: *qs.Arena) Error!Step {
        if (ctx.dev.vt != scratch.buf.vt) return error.UnsupportedOperation;
        const st = ctx.allocator.create(StepImpl) catch return error.OutOfMemory;
        errdefer ctx.allocator.destroy(st);
        var cmd = try ctx.beginCommandBuffer(false);
        errdefer cmd.release();
        const enc = try cmd.beginCompute();
        const token = g_next_step_token.fetchAdd(1, .monotonic) + 1;
        st.* = .{
            .cmd = cmd,
            .step_token = token,
        };
        return .{
            .ctx = ctx,
            .scratch = scratch,
            .mark = scratch.mark(),
            .enc = enc,
            ._state = st.asOpaque(),
        };
    }

    fn completeAllLeases(st: *StepImpl, outcome: kv_ledger.LeaseOutcome) void {
        if (outcome == .cancelled) {
            // Cancel newest-first so multiple binds on the same sequence within one
            // unsubmitted Step roll back cleanly in LIFO tail order.
            var i: usize = st.leases.items.len;
            while (i > 0) {
                i -= 1;
                kv_pool_mod.step_internal.completeAndDestroy(st.leases.items[i], .cancelled);
            }
        } else {
            for (st.leases.items) |rec| {
                kv_pool_mod.step_internal.completeAndDestroy(rec, outcome);
            }
        }
        st.leases.clearRetainingCapacity();
    }

    fn resolveLease(self: *const Step, lease: KvLease) KvError!*const kv_pool_mod.OpaqueLease {
        const st = self.stateConstPtr() orelse return kv_ledger.Error.InvalidLease;
        if (lease.step_token != st.step_token) return kv_ledger.Error.InvalidLease;
        if (lease.lease_index >= st.leases.items.len) return kv_ledger.Error.InvalidLease;
        const rec = st.leases.items[lease.lease_index];
        const meta = kv_pool_mod.step_internal.leaseMeta(rec);
        if (meta.completed or meta.lease_id != lease.lease_id or meta.pool_opaque != lease.pool_opaque) {
            return kv_ledger.Error.InvalidLease;
        }
        return rec;
    }

    /// Two-phase all-or-nothing KV bind:
    /// - Phase 1 validates handles and queue affinity, binds the lease in `pool`'s ledger, and
    ///   allocates/stages dedicated lease-owned GPU table memory (`S09`) with zero GPU work.
    ///   Any error in Phase 1 rolls back cleanly and keeps the step `.recording`.
    /// - Phase 2 uploads non-host-mapped tables (if any) and encodes copy-on-write page copies
    ///   across all layers. Any error in Phase 2 transitions the step to `.failed`, and `Step.deinit`
    ///   cancels and releases the lease exactly once.
    pub fn bindKv(self: *Step, pool: *KvPool, items: []const kv_ledger.BindItem) KvError!KvLease {
        if (self.phase != .recording) return Error.EncoderBeginFailed;
        const st = self.statePtr() orelse return Error.EncoderBeginFailed;
        if (items.len == 0) return kv_ledger.Error.InvalidArgument;

        // Phase 1: reserve list capacity + bind ledger + prepare lease-owned GPU tables (zero GPU work).
        st.leases.ensureUnusedCapacity(self.ctx.allocator, 1) catch return Error.OutOfMemory;
        const lease_rec = try kv_pool_mod.step_internal.bindPhase1(pool, self.ctx.dev, self.ctx.queue, items, .{});

        // Transfer sole ownership of `lease_rec` into `st.leases` immediately (cannot fail after
        // `ensureUnusedCapacity`), so Phase 2 errors are cleaned up exactly once in `Step.deinit`.
        const lease_index: u32 = @intCast(st.leases.items.len);
        st.leases.appendAssumeCapacity(lease_rec);

        // Phase 2: upload staged tables (discrete VRAM) and encode COW prefix copies.
        kv_pool_mod.step_internal.encodePhase2(lease_rec, self.ctx.queue, &self.ctx.pipelines, &self.enc) catch |err| {
            self.phase = .failed;
            return err;
        };

        const meta = kv_pool_mod.step_internal.leaseMeta(lease_rec);
        return .{
            .lease_index = lease_index,
            .lease_id = meta.lease_id,
            .pool_opaque = meta.pool_opaque,
            .step_token = st.step_token,
            .batch_size = meta.batch_size,
            .total_appends = meta.total_appends,
            .max_pages = meta.max_pages,
        };
    }

    /// Appends `k` and `v` (`[M, HKV, D]` BF16, `M == lease.totalAppends()`) into `layer` using
    /// only the lease's slot mapping and pool-private buffers.
    pub fn pagedAppend(self: *Step, lease: KvLease, layer: u32, k: Tensor, v: Tensor) KvError!void {
        if (self.phase != .recording) return Error.EncoderBeginFailed;
        const rec = try self.resolveLease(lease);
        try dense(k);
        try dense(v);
        errdefer self.phase = .failed;
        try kv_pool_mod.step_internal.encodePagedAppend(rec, &self.ctx.pipelines, &self.enc, layer, k, v);
    }

    /// Fused QK-RMSNorm + RoPE + paged KV append for `layer`.
    /// When `positions` is `null`, uses the lease-derived logical positions (`start_pos + offset`).
    /// Returns rotated queries `q_out [M, cfg.hq, cfg.head_dim]` allocated from `self.scratch`.
    pub fn ropePagedAppend(
        self: *Step,
        lease: KvLease,
        layer: u32,
        qkv: Tensor,
        q_norm_w: ?Tensor,
        k_norm_w: ?Tensor,
        positions: ?Tensor,
        cfg: RopeConfig,
    ) KvError!Tensor {
        if (self.phase != .recording) return Error.EncoderBeginFailed;
        const rec = try self.resolveLease(lease);
        const meta = kv_pool_mod.step_internal.leaseMeta(rec);
        if (meta.total_appends == 0) return Error.InvalidShape;
        try dense(qkv);
        if (q_norm_w) |qw| try dense(qw);
        if (k_norm_w) |kw| try dense(kw);
        if (positions) |pos| try dense(pos);
        const q_out = try self.scratch.allocTensor(
            &.{ @intCast(meta.total_appends), @intCast(cfg.hq), @intCast(cfg.head_dim) },
            .bfloat16,
        );
        errdefer self.phase = .failed;
        try kv_pool_mod.step_internal.encodeRopePagedAppend(
            rec,
            &self.ctx.pipelines,
            &self.enc,
            layer,
            qkv,
            q_norm_w,
            k_norm_w,
            positions,
            q_out,
            cfg,
        );
        return q_out;
    }

    /// Deterministic paged GQA attention for `layer` reading only the sequences and lengths
    /// governed by `lease`. Returns `out [B, SQ, HQ, D]` allocated from `self.scratch`.
    pub fn pagedAttention(
        self: *Step,
        lease: KvLease,
        layer: u32,
        q: Tensor,
        cfg: PagedAttnConfig,
    ) KvError!Tensor {
        if (self.phase != .recording) return Error.EncoderBeginFailed;
        const rec = try self.resolveLease(lease);
        try dense(q);
        const out = try self.scratch.allocTensor(q.shapeSlice(), q.dtype);
        errdefer self.phase = .failed;
        try kv_pool_mod.step_internal.encodePagedAttention(rec, &self.ctx.pipelines, &self.enc, layer, q, out, cfg);
        return out;
    }

    /// Submit once. This step remains the owner of the completion handle and all bound KV leases.
    pub fn submit(self: *Step) Error!void {
        if (self.phase != .recording) return error.CommandBufferCommitFailed;
        const st = self.statePtr() orelse return error.CommandBufferCommitFailed;
        self.enc.end();
        errdefer self.phase = .failed;
        try st.cmd.commitAsync();
        st.submitted_ever = true;
        self.phase = .submitted;
    }

    /// Atomically encodes timeline wait/signal events, commits asynchronously, and transfers
    /// ownership of the submitted `Step` (and all bound KV leases) to `DoubleBufferedScheduler`.
    /// Marks the caller's source `Step` closed so `defer step.deinit()` keeps all pins alive
    /// until `DoubleBufferedScheduler.waitSlot()` calls `wait()`.
    pub fn submitAndTransferToScheduler(
        self: *Step,
        wait_event: ?qs.Event,
        wait_value: u64,
        signal_event: qs.Event,
        signal_value: u64,
    ) Error!Step {
        if (self.phase != .recording) return error.CommandBufferCommitFailed;
        const st = self.statePtr() orelse return error.CommandBufferCommitFailed;
        if (st.cmd.raw == null) return error.CommandBufferCommitFailed;
        self.enc.end();
        errdefer self.phase = .failed;
        if (wait_event) |wev| {
            if (wait_value > 0) {
                try st.cmd.waitSharedEvent(wev, wait_value);
            }
        }
        try st.cmd.signalSharedEvent(signal_event, signal_value);
        try st.cmd.commitAsync();
        st.submitted_ever = true;
        self.phase = .submitted;

        const moved = self.*;
        self._state = null;
        self.enc.raw = null;
        self.phase = .closed;
        return moved;
    }

    /// Test-only hook simulating an unqueryable command buffer (lost handle after submit)
    /// to verify fail-safe pin retention.
    pub fn dropCommandHandleForTest(self: *Step) void {
        if (!@import("builtin").is_test) @compileError("dropCommandHandleForTest is test-only");
        if (self.statePtr()) |st| {
            st.cmd.raw = null;
        }
    }

    pub fn wait(self: *Step) Error!qs.GpuTiming {
        if (self.phase != .submitted) return error.CommandBufferExecutionFailed;
        const st = self.statePtr() orelse return error.CommandBufferExecutionFailed;
        // A Step that cannot query its command buffer MUST keep its KV pins (fail safe).
        if (st.cmd.raw == null) {
            self.phase = .failed;
            return error.CommandBufferExecutionFailed;
        }
        const timing = st.cmd.wait() catch |err| {
            self.phase = .failed;
            // CommandBufferExecutionFailed means the GPU command buffer finished with an error
            // status, so the GPU is done accessing pages and leases complete as `.failed` (`D02`).
            // Any other error means command buffer completion could not be queried: keep pins.
            if (err == error.CommandBufferExecutionFailed) {
                completeAllLeases(st, .failed);
            }
            return err;
        };
        completeAllLeases(st, .ok);
        self.phase = .complete;
        return timing;
    }

    /// Cancels unsubmitted work (newest-first). A submitted step drains before arena reuse and
    /// completes leases; an unqueryable submitted step preserves KV pins fail-safe.
    pub fn deinit(self: *Step) void {
        if (self.phase == .closed) return;
        const st = self.statePtr() orelse {
            self.phase = .closed;
            return;
        };
        if (self.phase == .submitted) {
            if (self.wait()) |_| {} else |_| {}
        }
        if (!st.submitted_ever) {
            completeAllLeases(st, .cancelled);
        } else if (st.leases.items.len > 0) {
            // Submitted step could not query command buffer completion: keep ledger pins & GPU
            // table buffers alive fail-safe, releasing only host wrapper structs.
            for (st.leases.items) |rec| {
                kv_pool_mod.step_internal.abandonKeepPins(rec);
            }
            st.leases.clearRetainingCapacity();
        }
        st.leases.deinit(self.ctx.allocator);
        self.enc.end();
        st.cmd.release();
        self.ctx.allocator.destroy(st);
        self._state = null;
        self.scratch.restore(self.mark);
        self.phase = .closed;
    }

    fn check(self: *Step, op: Op, x: Tensor) Error!void {
        if (self.phase != .recording) return error.EncoderBeginFailed;
        try dense(x);
        if (firstUnsupported(self.ctx.dev.vt.kind, qs.getMathOrder(), &.{.{ .op = op, .dtype = x.dtype }}) != null) return error.UnsupportedOperation;
    }

    /// Zero-copy strided view of a tensor recorded in this step (no device work).
    pub fn view(self: *Step, t: Tensor, dims: []const i32) Error!Tensor {
        if (self.phase != .recording) return error.EncoderBeginFailed;
        return viewTensor(t, dims);
    }

    /// Zero-copy leading-dimension slice recorded in this step (no device work).
    pub fn slice(self: *Step, t: Tensor, start: usize, count: usize) Error!Tensor {
        if (self.phase != .recording) return error.EncoderBeginFailed;
        return sliceTensor(t, start, count);
    }

    fn resized(self: *Step, x: Tensor, width: i32) Error!Tensor {
        var dims = x.shape;
        dims[x.ndim - 1] = width;
        return self.scratch.allocTensor(dims[0..x.ndim], x.dtype);
    }

    pub fn rmsNorm(self: *Step, x: Tensor, weight: ?Tensor, eps: f32) Error!Tensor {
        try self.check(.rms_norm, x);
        if (!std.math.isFinite(eps) or eps < 0) return error.InvalidShape;
        if (weight) |w| {
            try dense(w);
            if (w.ndim != 1 or w.shape[0] != x.shape[x.ndim - 1]) return error.InvalidShape;
            if (w.dtype != x.dtype) return error.InvalidDType;
        }
        const y = try self.scratch.allocTensor(x.shapeSlice(), x.dtype);
        errdefer self.phase = .failed;
        try ops.rmsNorm(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, weight, y, eps);
        return y;
    }

    pub fn linear(self: *Step, x: Tensor, w: Weight) Error!Tensor {
        try self.check(.linear, x);
        const width = try outputWidth(w, x.shape[x.ndim - 1]);
        const input = if (x.ndim == 1) try x.reshape(&.{ 1, x.shape[0] }) else x;
        const y = try self.resized(x, width);
        errdefer self.phase = .failed;
        try fused.quantLinear(self.ctx.dev, &self.ctx.pipelines, &self.enc, input, w, y);
        return y;
    }

    pub fn gated(self: *Step, pair: Tensor, activation: Activation) Error!Tensor {
        try self.check(.gated, pair);
        const width = pair.shape[pair.ndim - 1];
        if (@mod(width, 2) != 0) return error.InvalidShape;
        const y = try self.resized(pair, @divExact(width, 2));
        errdefer self.phase = .failed;
        try fused.fusedGateUp(self.ctx.dev, &self.ctx.pipelines, &self.enc, pair, y, if (activation == .silu) .swiglu else .geglu);
        return y;
    }

    pub fn add(self: *Step, a: Tensor, b: Tensor) Error!Tensor {
        try self.check(.add, a);
        try same(a, b);
        const y = try self.scratch.allocTensor(a.shapeSlice(), a.dtype);
        errdefer self.phase = .failed;
        try ops.elemwiseBf16(self.ctx.dev, &self.ctx.pipelines, &self.enc, a, b, y, .add);
        return y;
    }

    pub fn gather(self: *Step, table: Tensor, ids: Tensor) Error!Tensor {
        try self.check(.gather, table);
        try dense(ids);
        if (ids.dtype != .int32) return error.InvalidDType;
        if (table.ndim != 2 or ids.ndim >= qs.types.MAX_DIMS) return error.InvalidShape;
        var dims = ids.shape;
        dims[ids.ndim] = table.shape[1];
        const out = try self.scratch.allocTensor(dims[0 .. ids.ndim + 1], table.dtype);
        errdefer self.phase = .failed;
        try ops.embedTake(self.ctx.dev, &self.ctx.pipelines, &self.enc, table, ids, out);
        return out;
    }

    pub fn cast(self: *Step, x: Tensor, dtype: qs.DType) Error!Tensor {
        try self.check(.cast, x);
        if (x.dtype == dtype) return x;
        if (dtype != .bfloat16 and dtype != .float32) return error.InvalidDType;
        const out = try self.scratch.allocTensor(x.shapeSlice(), dtype);
        errdefer self.phase = .failed;
        try ops.cast(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, out);
        return out;
    }

    pub fn rope(self: *Step, x: Tensor, config: Rope) Error!Tensor {
        try self.check(.rope, x);
        if (!std.math.isFinite(config.base) or config.base <= 0 or !std.math.isFinite(config.scale)) return error.InvalidShape;
        const out = try self.scratch.allocTensor(x.shapeSlice(), x.dtype);
        errdefer self.phase = .failed;
        try ops.rope(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, out, config.dims, config.traditional, config.base, config.scale, config.offset);
        return out;
    }

    /// [tokens, K] or [tokens, routes, K] times a bank of expert weights.
    /// ids are token-major expert indices returned by topK for that bank.
    pub fn groupedLinear(self: *Step, x: Tensor, bank: Weight, ids: Tensor) Error!Tensor {
        try self.check(.grouped_linear, x);
        try dense(ids);
        if (ids.dtype != .int32) return error.InvalidDType;
        if (ids.ndim != 2 or (x.ndim != 2 and x.ndim != 3) or x.shape[0] != ids.shape[0] or (x.ndim == 3 and x.shape[1] != ids.shape[1])) return error.InvalidShape;
        const experts = bank.weight.shape[0];
        const k = x.shape[x.ndim - 1];
        var sample = bank;
        inline for (.{ "weight", "scales", "biases" }) |name| {
            const t: ?Tensor = @field(bank, name);
            if (t) |v| {
                try dense(v);
                if (v.ndim != 3 or v.shape[0] != experts) return error.InvalidShape;
                @field(sample, name) = try (try v.sliceDim0(0, 1)).reshape(v.shape[1..3]);
            }
        }
        const n = try outputWidth(sample, k);
        if (ids.elemCount() > std.math.maxInt(u32) / @as(u32, @intCast(n))) return error.InvalidShape;
        const out = try self.scratch.allocTensor(&.{ ids.shape[0], ids.shape[1], n }, .bfloat16);
        errdefer self.phase = .failed;
        try fused.dispatchGrouped(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, bank, ids, out);
        return out;
    }

    pub fn combine(self: *Step, x: Tensor, weights: Tensor) Error!Tensor {
        try self.check(.combine, x);
        try dense(weights);
        if (weights.dtype != .float32) return error.InvalidDType;
        if (x.ndim != 3 or !std.mem.eql(i32, x.shape[0..2], weights.shapeSlice())) return error.InvalidShape;
        const out = try self.scratch.allocTensor(&.{ x.shape[0], x.shape[2] }, x.dtype);
        errdefer self.phase = .failed;
        try fused.dispatchCombine(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, weights, out);
        return out;
    }

    pub fn topK(self: *Step, logits: Tensor, bias: ?Tensor, config: fused.MoeRouteConfig) Error!Routes {
        try self.check(.top_k, logits);
        if (logits.ndim != 2 or config.top_k == 0 or config.top_k > 16 or config.top_k > logits.shape[1]) return error.InvalidShape;
        const dims = [_]i32{ logits.shape[0], @intCast(config.top_k) };
        const ids = try self.scratch.allocTensor(&dims, .int32);
        const weights = try self.scratch.allocTensor(&dims, .float32);
        errdefer self.phase = .failed;
        try fused.moeRouteTopK(self.ctx.dev, &self.ctx.pipelines, &self.enc, logits, bias, ids, weights, config);
        return .{ .ids = ids, .weights = weights };
    }

    /// Explicit in-place recurrent update. Discard the state on failed execution.
    pub fn recurrent(self: *Step, q: Tensor, k: Tensor, v: Tensor, decay: Tensor, beta: Tensor, state: Tensor) Error!Tensor {
        try self.check(.recurrent, q);
        try same(q, k);
        for ([_]Tensor{ v, decay, beta, state }) |t| try dense(t);
        if (state.mtl_buf == null) return error.InvalidShape;
        for ([_]Tensor{ q, k, v, decay, beta }) |t| if (overlap(t, state)) return error.InvalidShape;
        const out = try self.scratch.allocTensor(v.shapeSlice(), v.dtype);
        errdefer self.phase = .failed;
        try fused.gdnStep(self.ctx.dev, &self.ctx.pipelines, &self.enc, q, k, v, decay, beta, state, out);
        return out;
    }
};

pub const Rope = struct { dims: u32, offset: i32, traditional: bool = false, base: f32 = 10000, scale: f32 = 1 };
pub const Routes = struct { ids: Tensor, weights: Tensor };

fn overlap(a: Tensor, b: Tensor) bool {
    if (a.mtl_buf == null or a.mtl_buf != b.mtl_buf) return false;
    return a.byte_offset < b.byte_offset +| b.nbytes() and b.byte_offset < a.byte_offset +| a.nbytes();
}
