//! Native composable LLM interface (`quicksilver.llm`).
//!
//! ## Contract Summary
//! - **Tensor strides & layout**: Every `Step` compute operation expects positive-dimension,
//!   row-contiguous (`strides[ndim - 1] == 1`, packed outer strides) tensors, with one deliberate
//!   exception: `Step.attention(q, k, v, config)` accepts strided prefix views for `k` and `v`
//!   (`shape[2] == kv_len`, preserving backing capacity strides with `strides[3] == 1`).
//!   `view` / `slice` (and `Step.view` / `Step.slice`) are zero-copy strided views and return
//!   `Error.InvalidShape` if a copy would be required.
//! - **Ownership & lifetimes**: `Tensor` values are non-owning views. Callers own immutable model
//!   weights and persistent KV (`qs.kv.KvPool` + `qs.kv.Ledger`) or recurrent state buffers, and
//!   must keep `Context`, inputs, weights, and persistent state alive until GPU completion.
//!   A `Step` borrows `*qs.Context` and an exclusive `*qs.Arena` scratch allocator; every returned
//!   tensor borrows step scratch and becomes invalid once `Step.finish()` or `Step.deinit()`
//!   restores the arena mark. Copy retained outputs (such as logits) before step teardown.
//! - **Dtype conversions**: `Step.cast` converts between `bfloat16` and `float32` (identity when
//!   `x.dtype == dtype`). BF16 projections, norms, and attention accumulate in FP32 and convert
//!   outputs back to BF16 using round-to-nearest-even. `nax_int8` fused linear kernels accept
//!   `int8` activations with block-256 FP32 scales (`.prologue = .{ .int8_scales = s }`) or
//!   unquantized BF16 activations (`.prologue = .none`) and produce BF16 outputs.
//! - **Streams & execution**: One `Step` records all operations onto a single command buffer on
//!   `ctx.queue` (`Stream`). It does not implicitly synchronize with external streams or producers;
//!   use `Step.beginWithWait` to order against an external `qs.Event`. Call `Step.submit()` once
//!   and `Step.wait()` before host readback.
//! - **Cache lifetime & cancellation**: Discarding an unsubmitted `Step` via `Step.deinit()`
//!   releases the command buffer, cancels any bound KV lease without publishing appended lengths,
//!   and restores the scratch arena mark. `Step.recurrent` mutates caller-owned state in place;
//!   discard or restore that state from a snapshot if execution fails. `KvPool.close()` and
//!   `KvPool.deinitChecked()` refuse teardown while any `Step` holds an active KV lease.
//! - **Preflight & errors**: Call `preflight` (or `preflightWithDeviceProfile`) at model open
//!   before allocating persistent weights, KV caches, or scratch arenas. Unsupported backends,
//!   operators, dtypes, weight formats, state modes, or fused linear prologue/epilogue
//!   combinations fail closed with `Error.UnsupportedOperation` (never a silent slow path) and
//!   allocate zero persistent or scratch state.
const std = @import("std");
const qs = @import("root.zig");
const kv = qs.kv;
const ops = qs.ops;
const fused = qs.ext.llm;
const Tensor = qs.Tensor;
const Error = qs.Error;

const fusion = @import("llm_fusion.zig");
pub const FusionRuleId = fusion.FusionRuleId;
pub const FusionSlot = fusion.FusionSlot;
pub const FusionRefusalReason = fusion.FusionRefusalReason;
pub const FusionDiagnostic = fusion.FusionDiagnostic;
pub const FusionStats = fusion.FusionStats;
pub const MapOp = fusion.MapOp;

pub const linear_mod = @import("llm_linear.zig");
pub const LinearPrologueKind = linear_mod.LinearPrologueKind;
pub const LinearRmsNormPrologue = linear_mod.LinearRmsNormPrologue;
pub const LinearPrologue = linear_mod.LinearPrologue;
pub const LinearEpilogueKind = linear_mod.LinearEpilogueKind;
pub const LinearEpilogue = linear_mod.LinearEpilogue;
pub const LinearOptions = linear_mod.LinearOptions;
pub const LinearKernelGroup = linear_mod.LinearKernelGroup;
pub const KgdagLinearId = linear_mod.KgdagLinearId;
pub const LinearKernelMeta = linear_mod.LinearKernelMeta;
pub const KGDAG_LINEAR_KERNELS = linear_mod.KGDAG_LINEAR_KERNELS;
pub const resolveLinearKernel = linear_mod.resolveLinearKernel;
pub const lookupLinearKernel = linear_mod.lookupLinearKernel;

pub const preflight_mod = @import("llm_preflight.zig");
pub const LLM_CONTRACT_VERSION = preflight_mod.LLM_CONTRACT_VERSION;
pub const opId = preflight_mod.opId;
pub const mathOrderBit = preflight_mod.mathOrderBit;
pub const weightFormatBit = preflight_mod.weightFormatBit;
pub const stateModeBit = preflight_mod.stateModeBit;
pub const registerBuiltinKernels = preflight_mod.registerBuiltinKernels;
pub const preflightWithRegistry = preflight_mod.preflightWithRegistry;
pub const preflightWithDeviceProfile = preflight_mod.preflightWithDeviceProfile;
pub const preflightBuiltinChecked = preflight_mod.preflightBuiltinChecked;

pub const Weight = fused.QuantWeight;
pub const RopeLayout = fused.RopeLayoutKind;
pub const RopePositions = fused.RopePositionsConfig;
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
    linear_prologue: LinearPrologueKind = .none,
    linear_epilogue: LinearEpilogueKind = .none,
};

/// Validate every model requirement against the frozen built-in kernel registry for `backend`
/// and `order`, returning the first unsupported `(layer, op, reason, backend, detail)` without
/// touching a GPU device.
pub fn preflight(backend: qs.BackendKind, order: qs.MathOrder, required: []const Requirement) ?PreflightError {
    return preflight_mod.preflightBuiltin(backend, order, required);
}

/// Compatibility wrapper: index of the first unsupported requirement, or `null` when all pass.
pub fn firstUnsupported(backend: qs.BackendKind, order: qs.MathOrder, required: []const Requirement) ?usize {
    for (required, 0..) |r, i| {
        if (preflight_mod.preflightBuiltin(backend, order, &.{r}) != null) return i;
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
            if (w.scales != null or w.biases != null or w.mscales != null) return error.InvalidShape;
            const axis: usize = if (w.format == .bf16_nt) 1 else 0;
            if (t.shape[axis] != k) return error.InvalidShape;
            return t.shape[1 - axis];
        },
        .q4_g64_affine => {
            if (t.dtype != .uint32) return error.InvalidDType;
            if (w.mscales != null) return error.InvalidShape;
            if (@mod(k, 64) != 0 or t.shape[1] != @divExact(k, 8)) return error.InvalidShape;
            const scales = w.scales orelse return error.InvalidShape;
            try same(scales, w.biases orelse return error.InvalidShape);
            if (scales.dtype != .bfloat16) return error.InvalidDType;
            if (scales.ndim != 2 or scales.shape[0] != t.shape[0] or scales.shape[1] != @divExact(k, 64)) return error.InvalidShape;
            return t.shape[0];
        },
        .int8_b256f => {
            if (t.dtype != .int8) return error.InvalidDType;
            if (w.biases != null or w.mscales != null) return error.InvalidShape;
            if (@mod(k, 256) != 0 or t.shape[1] != k) return error.InvalidShape;
            const scales = w.scales orelse return error.InvalidShape;
            if (scales.dtype != .float32) return error.InvalidDType;
            if (scales.ndim != 2 or scales.shape[0] != @divExact(k, 256) or scales.shape[1] != t.shape[0]) return error.InvalidShape;
            return t.shape[0];
        },
        .hint4l_g16_h256 => {
            if (t.dtype != .uint8) return error.InvalidDType;
            if (w.biases != null) return error.InvalidShape;
            if (@mod(k, 256) != 0 or t.shape[1] != @divExact(k, 2)) return error.InvalidShape;
            const mscales = w.mscales orelse return error.InvalidShape;
            const scales = w.scales orelse return error.InvalidShape;
            if (mscales.dtype != .uint64 or scales.dtype != .float32) return error.InvalidDType;
            const nb = @divExact(k, 256);
            if (mscales.ndim != 2 or mscales.shape[0] != t.shape[0] or mscales.shape[1] != nb) return error.InvalidShape;
            if (scales.ndim != 2 or scales.shape[0] != nb or scales.shape[1] != t.shape[0]) return error.InvalidShape;
            return t.shape[0];
        },
    }
}

const PendingOp = union(enum) {
    none,
    add: struct {
        a: Tensor,
        b: Tensor,
        out: Tensor,
    },
};

pub const RmsNormResidualOut = struct {
    sum: Tensor,
    normed: Tensor,
};

const StepKvLease = struct {
    pool: *kv.KvPool,
    ledger: *kv.Ledger,
    /// `null` only for capture-mode dummy table bindings (no live ledger lease to complete).
    token: ?kv.LeaseToken,
    tables: kv.pool.LeaseGpuTables,
};

pub const Step = struct {
    ctx: *qs.Context,
    scratch: *qs.Arena,
    mark: ?qs.ArenaMark,
    /// Owned command buffer (private to `src/llm.zig`, enforced by `zigcheck` `KV-1`).
    step_cmd: qs.CommandBuffer,
    enc: qs.Encoder,
    /// The process default order (`QUICKSILVER_MATH_ORDER` / `qs_ext_set_math_order`), read once
    /// here; every op of the step uses it.
    order: qs.MathOrder,
    fusion_enabled: bool,
    pending: PendingOp,
    stats: FusionStats,
    /// Owned KV lease (private to `src/llm.zig`, enforced by `zigcheck` `KV-1`).
    step_kv_lease: ?StepKvLease = null,
    /// Attached capture graph for `Step.beginCapture` (`null` for live steps; private via `KV-1`).
    capture_graph: ?*qs.ReplayGraph = null,
    capture_active: bool = false,

    pub fn begin(ctx: *qs.Context, scratch: *qs.Arena) Error!Step {
        return beginWithWait(ctx, scratch, null, 0);
    }

    /// Begin a step that waits on `wait_ev` at `wait_val` on the GPU timeline before its compute
    /// pass (e.g. `DoubleBufferedScheduler` round overlap when `ticket.wait_value > 0`).
    pub fn beginWithWait(
        ctx: *qs.Context,
        scratch: *qs.Arena,
        wait_ev: ?qs.Event,
        wait_val: u64,
    ) Error!Step {
        if (ctx.dev.vt != scratch.buf.vt) return error.UnsupportedOperation;
        if (scratch.ownerHold()) |h| {
            if (h.openCount() > 0) return error.Busy;
        }
        var cmd = try ctx.beginCommandBuffer(false);
        errdefer cmd.release();
        if (wait_ev) |ev| {
            if (wait_val > 0) try cmd.waitSharedEvent(ev, wait_val);
        }
        return .{
            .ctx = ctx,
            .scratch = scratch,
            .mark = scratch.mark(),
            .step_cmd = cmd,
            .enc = try cmd.beginCompute(),
            .order = ctx.dev.defaultOrder(),
            .fusion_enabled = false,
            .pending = .none,
            .stats = FusionStats.empty,
            .step_kv_lease = null,
        };
    }

    /// Begin a step with Layer 2 automatic peephole fusion enabled at step recording.
    /// Selects strictly from prebuilt / cached kernels with zero compilation on the token path.
    pub fn beginFused(ctx: *qs.Context, scratch: *qs.Arena) Error!Step {
        var s = try begin(ctx, scratch);
        s.fusion_enabled = true;
        return s;
    }

    pub fn fusionStats(self: *const Step) FusionStats {
        return self.stats;
    }

    /// Begin a recorder-only capture `Step` writing dispatches into `graph` (`#225` Lane B).
    /// Capture steps do not submit to the GPU; call `Step.bindKvForCapture` to reserve KV table
    /// patch slots, record ops normally, and finish with `step.finish()` (leaving `scratch`
    /// allocations intact for `ReplayGraph.compactGraphArena`).
    pub fn beginCapture(ctx: *qs.Context, scratch: *qs.Arena, graph: *qs.ReplayGraph) Error!Step {
        if (ctx.dev.vt != scratch.buf.vt) return error.UnsupportedOperation;
        if (scratch.ownerHold()) |h| {
            if (h.openCount() > 0) return error.Busy;
        }
        var enc: qs.Encoder = .{ .vt = ctx.dev.vt, .raw = null };
        try enc.attachRecorder(graph);
        return .{
            .ctx = ctx,
            .scratch = scratch,
            .mark = null,
            .step_cmd = .{ .vt = ctx.dev.vt, .raw = null },
            .enc = enc,
            .order = ctx.dev.defaultOrder(),
            .fusion_enabled = false,
            .pending = .none,
            .stats = FusionStats.empty,
            .step_kv_lease = null,
            .capture_graph = graph,
            .capture_active = true,
        };
    }

    /// True if this step was created by `Step.beginCapture`.
    pub fn isCapture(self: *const Step) bool {
        return self.capture_graph != null;
    }

    fn isEncoding(self: *const Step) bool {
        return if (self.capture_graph != null) self.capture_active else (self.step_cmd.phase() == .encoding);
    }

    /// Read-only lifecycle phase of this step's underlying command buffer (or capture encoder).
    pub fn phase(self: *const Step) ?qs.encoder.Phase {
        if (self.capture_graph != null) {
            return if (self.capture_active) .encoding else null;
        }
        return self.step_cmd.phase();
    }

    /// Bind dummy KV table tensors tagged with reserved patch IDs `[base, base + 3)` for a
    /// capture step (`#225` Lane B). Records `KvCaptureMeta` on the target `ReplayGraph` without
    /// mutating `pool.ledger`.
    pub fn bindKvForCapture(
        self: *Step,
        pool: *kv.KvPool,
        shape: kv.CaptureShape,
    ) (Error || kv.Error)!kv.KvLease {
        const graph = self.capture_graph orelse return error.UnsupportedOperation;
        if (!self.capture_active) return error.EncoderBeginFailed;
        if (self.step_kv_lease != null) return kv.Error.ActiveLease;
        if (graph.kv_capture != null) return error.UnsupportedOperation;
        if (pool.closed) return kv.Error.InvalidState;
        if (pool.ctx.queueId() != self.ctx.queueId()) return kv.Error.WrongQueue;
        const sm: StateMode = if (pool.isContiguousMode()) .contiguous_kv else .paged_kv;
        if (preflight(self.ctx.dev.vt.kind, self.order, &.{
            .{ .op = .append_kv, .dtype = pool.dtype, .state_mode = sm },
            .{ .op = .attention, .dtype = pool.dtype, .state_mode = sm },
        }) != null) return error.UnsupportedOperation;
        try pool.ledger.checkOwnerThread();
        try self.flushPending();
        if (graph.hasPatchIdAtOrAbove(shape.reserved_patch_base)) return error.InvalidShape;

        const tables = try kv.pool.KvPool.prepareCaptureTables(self.ctx, shape);
        pool.retainStepBinding();
        self.step_kv_lease = .{
            .pool = pool,
            .ledger = pool.ledger,
            .token = null,
            .tables = tables,
        };
        graph.kv_capture = .{
            .pool_id = pool.id,
            .batch_size = shape.batch_size,
            .slot_mapping_len = shape.slot_mapping_len,
            .max_pages = shape.max_pages,
            .block_tables_patch_id = shape.reserved_patch_base,
            .slot_mapping_patch_id = shape.reserved_patch_base + 1,
            .seq_lens_patch_id = shape.reserved_patch_base + 2,
        };
        return .{
            .id = 0,
            .pool = pool,
            .view = .{
                .id = 0,
                .entries = &.{},
                .block_tables = &.{},
                .slot_mapping = &.{},
                .seq_lens = &.{},
                .cow_copies = &.{},
                .max_pages = shape.max_pages,
                .pinned_pages = &.{},
            },
        };
    }

    const PaddedReplayTarget = struct {
        target_batch_size: u32,
        target_slot_mapping_len: u32,
    };

    fn bindKvInternal(
        self: *Step,
        pool: *kv.KvPool,
        items: []const kv.BindItem,
        opts: kv.BindOptions,
        padded: ?PaddedReplayTarget,
    ) (Error || kv.Error)!kv.KvLease {
        if (self.capture_graph != null) return error.UnsupportedOperation;
        if (self.step_cmd.phase() != .encoding) return error.EncoderBeginFailed;
        if (self.step_kv_lease != null) return kv.Error.ActiveLease;
        if (pool.closed) return kv.Error.InvalidState;
        if (pool.ctx.queueId() != self.ctx.queueId()) return kv.Error.WrongQueue;
        const sm: StateMode = if (pool.isContiguousMode()) .contiguous_kv else .paged_kv;
        if (preflight(self.ctx.dev.vt.kind, self.order, &.{
            .{ .op = .append_kv, .dtype = pool.dtype, .state_mode = sm },
            .{ .op = .attention, .dtype = pool.dtype, .state_mode = sm },
        }) != null) return error.UnsupportedOperation;

        const p1 = blk: {
            const token = try pool.ledger.bind(self.ctx.queueId(), items, opts);
            errdefer pool.ledger.complete(token, .cancelled) catch |err| {
                if (std.debug.runtime_safety) {
                    std.debug.panic("llm.Step.bindKv: Phase 1 KV lease cancel rollback failed ({s})", .{@errorName(err)});
                }
            };
            const lv = pool.ledger.leaseView(token.id).?;
            var tables = if (padded) |p|
                try kv.pool.KvPool.preparePaddedLeaseTables(
                    self.ctx,
                    pool.allocator,
                    lv,
                    p.target_batch_size,
                    p.target_slot_mapping_len,
                    opts.pad_max_pages,
                )
            else
                try kv.pool.KvPool.prepareLeaseTables(self.ctx, lv);
            errdefer tables.deinit();
            break :blk .{ .token = token, .view = lv, .tables = tables };
        };

        pool.retainStepBinding();
        self.step_kv_lease = .{
            .pool = pool,
            .ledger = pool.ledger,
            .token = p1.token,
            .tables = p1.tables,
        };
        errdefer self.abortRecording();
        if (p1.view.cow_copies.len > 0) {
            try self.flushPending();
            try pool.encodeCowCopies(self.ctx, &self.enc, p1.view);
        }
        return .{ .id = p1.token.id, .pool = pool, .view = p1.view };
    }

    /// Bind a KV execution lease to this `Step` through `pool` (`#225` Lane A).
    ///
    /// Phase 1 (zero encoding, full rollback on error): validates queue affinity and pool state,
    /// calls `pool.ledger.bind(...)`, and allocates/uploads lease-owned GPU table buffers
    /// (`block_tables`, `slot_mapping`, `seq_lens`, never in `self.scratch`).
    /// Phase 2: encodes GPU copy-on-write page prefix copies across all layers; any error aborts
    /// this `Step`, cancels the lease, and frees the lease-owned table buffers.
    pub fn bindKv(
        self: *Step,
        pool: *kv.KvPool,
        items: []const kv.BindItem,
        opts: kv.BindOptions,
    ) (Error || kv.Error)!kv.KvLease {
        return self.bindKvInternal(pool, items, opts, null);
    }

    /// `KvPool.replay`-only Phase 1/2 bind helper allocating padded replay tables (`#225` Lane B).
    /// Confined to `src/llm.zig` and `src/kv/pool.zig` by `zigcheck` `KV-2`.
    pub fn bindKvPaddedForReplay(
        self: *Step,
        pool: *kv.KvPool,
        items: []const kv.BindItem,
        opts: kv.BindOptions,
        target_batch_size: u32,
        target_slot_mapping_len: u32,
    ) (Error || kv.Error)!*const kv.pool.LeaseGpuTables {
        _ = try self.bindKvInternal(pool, items, opts, .{
            .target_batch_size = target_batch_size,
            .target_slot_mapping_len = target_slot_mapping_len,
        });
        return &self.step_kv_lease.?.tables;
    }

    /// `KvPool.replay`-only replay execution helper (`#225` Lane B).
    /// Confined to `src/llm.zig` and `src/kv/pool.zig` by `zigcheck` `KV-2`.
    pub fn replayEncodedKvGraph(
        self: *Step,
        pool: *const kv.KvPool,
        graph: *const qs.ReplayGraph,
        all_patches: []const Tensor,
        barrier_mode: qs.ReplayGraph.BarrierMode,
    ) Error!void {
        if (self.capture_graph != null) return error.UnsupportedOperation;
        if (self.step_cmd.phase() != .encoding) return error.EncoderBeginFailed;
        errdefer self.abortRecording();
        try self.flushPending();
        for (pool.k_layers) |*b| {
            if (b.ownerHold()) |own| try self.enc.addHoldForBuf(own, b.raw);
        }
        for (pool.v_layers) |*b| {
            if (b.ownerHold()) |own| try self.enc.addHoldForBuf(own, b.raw);
        }
        try graph.replayWithModeForKvPool(&self.enc, all_patches, barrier_mode);
    }

    /// Borrow read-only dispatch tables for this step's currently active KV lease, if any.
    pub fn kvLeaseView(self: *const Step) ?kv.LeaseView {
        const kl = self.step_kv_lease orelse return null;
        const tok = kl.token orelse return null;
        return kl.ledger.leaseView(tok.id);
    }

    /// True while this step holds an uncompleted live KV lease token.
    pub fn hasKvLease(self: *const Step) bool {
        const kl = self.step_kv_lease orelse return false;
        return kl.token != null;
    }

    fn activeKvLease(self: *const Step, lease: kv.KvLease) Error!*const StepKvLease {
        if (!self.isEncoding()) return error.EncoderBeginFailed;
        const kl = &(self.step_kv_lease orelse return error.InvalidShape);
        if (kl.pool != lease.pool) return error.InvalidShape;
        if (kl.pool.closed) return error.UnsupportedOperation;
        if (kl.token) |tok| {
            if (tok.id != lease.id) return error.InvalidShape;
        } else {
            if (lease.id != 0) return error.InvalidShape;
        }
        return kl;
    }

    fn completeKvLease(self: *Step, wait_res: ?(Error!qs.GpuTiming)) kv.Error!void {
        const kl = self.step_kv_lease orelse return;
        if (kl.token) |tok| {
            const res: kv.Error!void = if (wait_res) |wr| blk: {
                if (wr) |_| {
                    break :blk kl.ledger.complete(tok, .ok);
                } else |_| {
                    self.ctx.holdContext().waitForInflightHandlers();
                    if (self.ctx.holdContext().isFaulted()) {
                        break :blk kl.ledger.abandonFaulted();
                    }
                    break :blk kl.ledger.complete(tok, .failed);
                }
            } else kl.ledger.complete(tok, .cancelled);
            try res;
        }
        const bound_pool = kl.pool;
        self.step_kv_lease.?.tables.deinit();
        self.step_kv_lease = null;
        bound_pool.releaseStepBinding();
    }

    fn releaseCaptureKvTables(self: *Step) void {
        if (self.step_kv_lease) |*kl| {
            std.debug.assert(kl.token == null);
            const bound_pool = kl.pool;
            kl.tables.deinit();
            self.step_kv_lease = null;
            bound_pool.releaseStepBinding();
        }
    }

    fn abortRecording(self: *Step) void {
        self.pending = .none;
        if (self.capture_graph) |g| {
            self.capture_active = false;
            self.enc.attachRecorder(null) catch unreachable;
            g.clear();
            self.releaseCaptureKvTables();
            return;
        }
        self.enc.end();
        self.step_cmd.release();
        self.completeKvLease(null) catch |err| {
            if (std.debug.runtime_safety) {
                std.debug.panic("llm.Step.abortRecording: KV lease cancel failed ({s})", .{@errorName(err)});
            }
        };
    }

    /// Flush any deferred peephole op into the command encoder in exact program order.
    pub fn flushPending(self: *Step) Error!void {
        switch (self.pending) {
            .none => {},
            .add => |p| {
                self.pending = .none;
                errdefer self.abortRecording();
                try ops.elemwiseBf16(self.ctx.dev, &self.ctx.pipelines, &self.enc, p.a, p.b, p.out, .add);
                self.stats.recordUnfused(1);
            },
        }
    }

    /// Submit once. This step remains the owner of the completion handle.
    pub fn submit(self: *Step) Error!void {
        if (self.capture_graph != null) return error.UnsupportedOperation;
        if (self.step_cmd.phase() != .encoding) return error.CommandBufferCommitFailed;
        try self.flushPending();
        self.enc.end();
        try self.step_cmd.commitAsync();
    }

    /// True if this step's underlying command buffer currently holds `h` (used by
    /// `DoubleBufferedScheduler` K20 cross-slot arena guard without exposing `Step.cmd`).
    pub fn hasHold(self: *const Step, h: *qs.Hold) bool {
        if (self.capture_graph != null) return false;
        return self.step_cmd.hasHold(h);
    }

    /// Attach a graph-level `Hold` covering static `.buffer` bindings (e.g. a compacted
    /// replay `exec_arena` or model weights) before invoking `KvPool.replay` on this live step.
    pub fn addGraphHold(self: *Step, h: *qs.Hold) Error!void {
        if (self.capture_graph != null) return error.UnsupportedOperation;
        if (self.step_cmd.phase() != .encoding) return error.EncoderBeginFailed;
        try self.enc.addGraphHold(h);
    }

    /// Pre-check owner-thread affinity for any bound KV lease before `DoubleBufferedScheduler`
    /// pops an in-flight slot to wait on it.
    pub fn checkWaitOwner(self: *const Step) Error!void {
        if (self.step_kv_lease) |kl| {
            if (kl.token != null) {
                kl.ledger.checkOwnerThread() catch return error.Busy;
            }
        }
    }

    /// Submit this step for `DoubleBufferedScheduler`, optionally signaling `signal_ev` at
    /// `signal_val`, and transfer ownership into the returned `Step` (`#225` D01).
    /// Leaves `self` in an empty moved-from state so caller `defer step.deinit()` is a no-op;
    /// clears `mark = null` on the returned in-flight `Step` because `DoubleBufferedScheduler`
    /// owns its ping-pong arena's reset cadence on the next `beginRound()`.
    pub fn submitAndTakeForScheduler(self: *Step, signal_ev: ?qs.Event, signal_val: u64) Error!Step {
        if (self.capture_graph != null) return error.UnsupportedOperation;
        if (self.step_cmd.phase() != .encoding) return error.CommandBufferCommitFailed;
        try self.flushPending();
        self.enc.end();
        if (signal_ev) |ev| {
            self.step_cmd.signalSharedEvent(ev, signal_val) catch |e| {
                self.abortRecording();
                return e;
            };
        }
        self.step_cmd.commitAsync() catch |e| {
            self.abortRecording();
            return e;
        };
        const moved: Step = .{
            .ctx = self.ctx,
            .scratch = self.scratch,
            .mark = null,
            .step_cmd = self.step_cmd.take(),
            .enc = self.enc,
            .order = self.order,
            .fusion_enabled = self.fusion_enabled,
            .pending = .none,
            .stats = self.stats,
            .step_kv_lease = self.step_kv_lease,
        };
        self.mark = null;
        self.pending = .none;
        self.step_kv_lease = null;
        return moved;
    }

    pub fn wait(self: *Step) Error!qs.GpuTiming {
        if (self.capture_graph != null) return error.UnsupportedOperation;
        if (self.step_cmd.phase() != .committed) return error.CommandBufferExecutionFailed;
        if (self.step_kv_lease) |kl| {
            if (kl.token != null) {
                kl.ledger.checkOwnerThread() catch return error.Busy;
            }
        }
        const wait_res = self.step_cmd.wait();
        self.completeKvLease(wait_res) catch |err| switch (err) {
            error.WrongThread => return error.Busy,
            else => {
                if (std.debug.runtime_safety) {
                    std.debug.panic("llm.Step.wait: KV lease completion failed ({s})", .{@errorName(err)});
                }
            },
        };
        return wait_res;
    }

    /// Checked teardown: drains any submitted command buffer, ends/releases the step's
    /// encoder and command buffer, completes any held KV lease on the owner thread, and
    /// restores the scratch arena mark. Returns `Error.Busy` (preserving `self.mark` and
    /// `self.step_kv_lease`) if called off the ledger's owner thread or if another uncommitted
    /// command buffer still holds `scratch`.
    pub fn finish(self: *Step) Error!void {
        if (self.capture_graph) |g| {
            if (self.capture_active) {
                self.flushPending() catch |err| {
                    self.abortRecording();
                    return err;
                };
                self.capture_active = false;
                self.enc.attachRecorder(null) catch unreachable;
                if (g.kv_capture != null) {
                    g.checkKvReservedPatches() catch |err| {
                        g.clear();
                        self.releaseCaptureKvTables();
                        return err;
                    };
                }
            }
            self.releaseCaptureKvTables();
            return;
        }
        if (self.step_kv_lease) |kl| {
            if (kl.token != null) {
                kl.ledger.checkOwnerThread() catch return error.Busy;
            }
        }
        self.pending = .none;
        const was_committed = (self.step_cmd.phase() == .committed);
        const wait_res: ?(Error!qs.GpuTiming) = if (was_committed) self.step_cmd.wait() else null;
        self.enc.end();
        self.step_cmd.release();
        self.completeKvLease(wait_res) catch |err| switch (err) {
            error.WrongThread => return error.Busy,
            else => {
                if (std.debug.runtime_safety) {
                    std.debug.panic("llm.Step.finish: KV lease completion failed ({s})", .{@errorName(err)});
                }
            },
        };
        if (self.mark) |m| {
            try self.scratch.restore(m);
            self.mark = null;
        }
    }

    /// Cancels unsubmitted work. A submitted step must drain before arena reuse.
    /// Panics in safety builds on `Error.Busy` (caller bug: off-owner-thread KV lease
    /// teardown or restoring while an uncommitted command buffer still holds `scratch`).
    /// Swallows `Error.CommandBufferExecutionFailed` because teardown of a lost context
    /// is best-effort (call `finish()` when explicit error reporting is needed).
    pub fn deinit(self: *Step) void {
        self.finish() catch |err| switch (err) {
            error.Busy => {
                if (std.debug.runtime_safety) {
                    std.debug.panic("llm.Step.deinit: finish failed (Busy: off-owner KV lease or scratch arena held)", .{});
                }
            },
            else => {},
        };
    }

    fn check(self: *Step, op: Op, x: Tensor) Error!void {
        if (!self.isEncoding()) return error.EncoderBeginFailed;
        try dense(x);
        if (firstUnsupported(self.ctx.dev.vt.kind, self.order, &.{.{ .op = op, .dtype = x.dtype }}) != null) return error.UnsupportedOperation;
    }

    /// Zero-copy strided view of a tensor recorded in this step (no device work).
    pub fn view(self: *Step, t: Tensor, dims: []const i32) Error!Tensor {
        if (!self.isEncoding()) return error.EncoderBeginFailed;
        try self.flushPending();
        return viewTensor(t, dims);
    }

    /// Zero-copy leading-dimension slice recorded in this step (no device work).
    pub fn slice(self: *Step, t: Tensor, start: usize, count: usize) Error!Tensor {
        if (!self.isEncoding()) return error.EncoderBeginFailed;
        try self.flushPending();
        return sliceTensor(t, start, count);
    }

    fn resized(self: *Step, x: Tensor, width: i32) Error!Tensor {
        var dims = x.shape;
        dims[x.ndim - 1] = width;
        return self.scratch.allocTensor(dims[0..x.ndim], x.dtype);
    }

    /// Layer 1 explicit single-launch Add-Residual + RMSNorm returning both updated residual (`sum`)
    /// and normalized output (`normed`). Fails closed when the contract does not match without
    /// consuming scratch memory.
    pub fn rmsNormResidual(self: *Step, x: Tensor, residual: Tensor, weight: ?Tensor, eps: f32) Error!RmsNormResidualOut {
        try self.flushPending();
        try self.check(.rms_norm, x);
        if (self.ctx.dev.vt.kind != .metal) {
            self.stats.recordRefusal(.{
                .rule = .add_rms_norm_residual,
                .slot = .map_chain,
                .reason = .unsupported_backend,
                .detail = "fused rmsnorm_residual requires Metal backend",
            });
            return error.UnsupportedOperation;
        }
        if (self.order == .mlx) {
            self.stats.recordRefusal(.{
                .rule = .add_rms_norm_residual,
                .slot = .map_chain,
                .reason = .unsupported_math_order,
                .detail = "fused rmsnorm_residual uses fast_lossless reduction tree; unfused path required for MathOrder.mlx",
            });
            return error.UnsupportedOperation;
        }
        const pre_mark = self.scratch.mark();
        errdefer self.scratch.restore(pre_mark) catch {};
        const sum_out = try self.scratch.allocTensor(x.shapeSlice(), x.dtype);
        const normed_out = try self.scratch.allocTensor(x.shapeSlice(), x.dtype);
        switch (fusion.matchAddRmsNormResidual(self.ctx.dev.vt.kind, self.order, x, residual, weight, sum_out, normed_out, eps, .map_chain)) {
            .matched => |m| {
                errdefer self.abortRecording();
                try fused.rmsNormResidual(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, residual, weight, sum_out, normed_out, eps);
                self.stats.recordFused(m.launches_before, m.launches_after);
                return .{ .sum = sum_out, .normed = normed_out };
            },
            .refused => |diag| {
                self.stats.recordRefusal(diag);
                return switch (diag.reason) {
                    .unsupported_dtype => error.InvalidDType,
                    .unsupported_shape, .aliasing_tensors, .invalid_parameter => error.InvalidShape,
                    else => error.UnsupportedOperation,
                };
            },
        }
    }

    pub fn rmsNorm(self: *Step, x: Tensor, weight: ?Tensor, eps: f32) Error!Tensor {
        try self.check(.rms_norm, x);
        if (!std.math.isFinite(eps) or eps < 0) return error.InvalidShape;
        if (weight) |w| {
            try dense(w);
            if (w.ndim != 1 or w.shape[0] != x.shape[x.ndim - 1]) return error.InvalidShape;
            if (w.dtype != x.dtype) return error.InvalidDType;
        }
        // Allocate output BEFORE inspecting/clearing `self.pending` so an arena OOM never drops
        // a deferred `add` silently.
        const y = try self.scratch.allocTensor(x.shapeSlice(), x.dtype);

        // Layer 2 peephole: `add(a, b) -> rmsNorm(sum, w, eps)` fuses into one
        // `rmsNormResidual(a, b, w, sum, y, eps)` launch writing BOTH `sum` and `y`,
        // bit-exact with unfused `add` + `rmsNorm`.
        if (self.fusion_enabled and self.pending == .add and fusion.isSameView(self.pending.add.out, x)) {
            const p = self.pending.add;
            switch (fusion.matchAddRmsNormResidual(self.ctx.dev.vt.kind, self.order, p.a, p.b, weight, p.out, y, eps, .step_peephole)) {
                .matched => |m| {
                    self.pending = .none;
                    errdefer self.abortRecording();
                    try fused.rmsNormResidual(self.ctx.dev, &self.ctx.pipelines, &self.enc, p.a, p.b, weight, p.out, y, eps);
                    self.stats.recordFused(m.launches_before, m.launches_after);
                    return y;
                },
                .refused => |diag| {
                    self.stats.recordRefusal(diag);
                },
            }
        }
        try self.flushPending();
        errdefer self.abortRecording();
        try ops.rmsNorm(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, weight, y, eps, self.order);
        self.stats.recordUnfused(1);
        return y;
    }

    /// Linear projection `x @ W^T` (or `x @ W` for `.bf16_nn`) with optional compile-time
    /// resolved KGDAG prologue and epilogue (`opts = .{ .prologue = ..., .epilogue = ... }`).
    ///
    /// - Pass `.{}` (no prologue, no epilogue) for a plain linear projection.
    /// - Supported fused KGDAG compositions (`nax_bf16`, `nax_int8`):
    ///   - `bf16_nt`: `.epilogue = .{ .residual_add = r }` or `.{ .bias_add = b }`
    ///   - `q4_g64_affine`: `.epilogue = .{ .residual_add = r }` or `.silu`
    ///   - `int8_b256f`: `.prologue = .{ .int8_scales = x_s }` (+ `.none` or `.{ .bias_add = b }`), or `.prologue = .none` (W8A16)
    ///   - `hint4l_g16_h256`: `.prologue = .{ .int8_scales = x_s }` or `.none` (+ `.none` or `.{ .residual_add = r }`)
    /// - Any unsupported `(format, prologue, epilogue)` combination, non-NAX device, or
    ///   unsupported math order fails closed with `Error.UnsupportedOperation` without
    ///   allocating scratch memory or falling back to an unfused slow path.
    pub fn linear(self: *Step, x: Tensor, w: Weight, opts: anytype) Error!Tensor {
        const parsed = linear_mod.parseLinearOptions(opts);
        const ct_tags = comptime linear_mod.comptimeOptionTags(@TypeOf(opts));
        if (comptime ct_tags.prologue != null and ct_tags.epilogue != null) {
            if (comptime !linear_mod.hasKernelForOptions(ct_tags.prologue.?, ct_tags.epilogue.?)) {
                if (!self.isEncoding()) return error.EncoderBeginFailed;
                try self.flushPending();
                self.stats.recordRefusal(.{
                    .rule = .linear_kgdag,
                    .slot = .linear_options,
                    .reason = .no_prebuilt_kernel,
                    .detail = "no fused KGDAG linear kernel supports this (prologue, epilogue) combination",
                });
                return error.UnsupportedOperation;
            }
        }

        if (!self.isEncoding()) return error.EncoderBeginFailed;
        try self.flushPending();

        const pro_kind = std.meta.activeTag(parsed.prologue);
        const epi_kind = std.meta.activeTag(parsed.epilogue);
        const use_kgdag = pro_kind != .none or epi_kind != .none or
            w.format == .int8_b256f or w.format == .hint4l_g16_h256;

        if (!use_kgdag) {
            try self.check(.linear, x);
            if (preflight(self.ctx.dev.vt.kind, self.order, &.{.{
                .layer = 0,
                .op = .linear,
                .dtype = x.dtype,
                .weight_format = w.format,
            }}) != null) return error.UnsupportedOperation;
            const width = try outputWidth(w, x.shape[x.ndim - 1]);
            const input = if (x.ndim == 1) try x.reshape(&.{ 1, x.shape[0] }) else x;
            const pre_mark = self.scratch.mark();
            errdefer self.scratch.restore(pre_mark) catch {};
            const y = try self.resized(x, width);
            errdefer self.abortRecording();
            try fused.quantLinear(self.ctx.dev, &self.ctx.pipelines, &self.enc, input, w, y, self.order);
            self.stats.recordUnfused(1);
            return y;
        }

        // Fail-closed KGDAG pre-checks BEFORE allocating output scratch.
        if (x.ndim == 0 or x.ndim > qs.types.MAX_DIMS) return error.InvalidShape;
        const k_dim = x.shape[x.ndim - 1];
        const total_x = x.elemCount();
        if (k_dim <= 0 or total_x == 0) return error.InvalidShape;
        const m_u64 = total_x / @as(u64, @intCast(k_dim));
        const m_i32 = std.math.cast(i32, m_u64) orelse return error.InvalidShape;
        const prefer_narrow = m_u64 <= 16;

        if (linear_mod.lookupLinearKernel(w.format, pro_kind, epi_kind, prefer_narrow) == null) {
            self.stats.recordRefusal(.{
                .rule = .linear_kgdag,
                .slot = .linear_options,
                .reason = .no_prebuilt_kernel,
                .detail = "no fused KGDAG linear kernel matches this (weight_format, prologue, epilogue) combination",
            });
            return error.UnsupportedOperation;
        }
        if (self.ctx.dev.vt.kind != .metal or !self.ctx.dev.info.supportsNax()) {
            self.stats.recordRefusal(.{
                .rule = .linear_kgdag,
                .slot = .linear_options,
                .reason = .unsupported_backend,
                .detail = "fused KGDAG linear kernels require Metal with Apple10+ NAX support",
            });
            return error.UnsupportedOperation;
        }
        if (self.order != .fast_lossless) {
            self.stats.recordRefusal(.{
                .rule = .linear_kgdag,
                .slot = .linear_options,
                .reason = .unsupported_math_order,
                .detail = "fused KGDAG linear kernels require MathOrder.fast_lossless",
            });
            return error.UnsupportedOperation;
        }

        const width = try outputWidth(w, k_dim);
        const x_2d = x.tryReshapeView(&.{ m_i32, k_dim }) orelse return error.InvalidShape;

        var y_dims = x.shape;
        y_dims[x.ndim - 1] = width;
        const epi_2d: ?Tensor = switch (parsed.epilogue) {
            .none, .silu => null,
            .residual_add => |r| blk: {
                if (r.ndim != x.ndim or !std.mem.eql(i32, r.shapeSlice(), y_dims[0..x.ndim])) return error.InvalidShape;
                break :blk r.tryReshapeView(&.{ m_i32, width }) orelse return error.InvalidShape;
            },
            .bias_add => |b| b,
        };

        const pre_mark = self.scratch.mark();
        errdefer self.scratch.restore(pre_mark) catch {};
        const y = try self.scratch.allocTensor(y_dims[0..x.ndim], .bfloat16);
        const y_2d = y.tryReshapeView(&.{ m_i32, width }) orelse return error.InvalidShape;
        errdefer self.abortRecording();
        try linear_mod.dispatchKgdagLinear(
            self.ctx.dev,
            &self.ctx.pipelines,
            &self.enc,
            self.order,
            &self.stats,
            x_2d,
            w,
            parsed,
            epi_2d,
            y_2d,
            prefer_narrow,
        );
        return y;
    }

    /// Layer 1 explicit single-pass elementwise `map` chain.
    /// Executes either a single op or a prebuilt fused pair (`add` + `rms_norm`) in one launch;
    /// fails closed on empty or unmatched multi-op chains with zero runtime fallback.
    pub fn map(self: *Step, x: Tensor, chain: []const MapOp) Error!Tensor {
        try self.flushPending();
        switch (fusion.planMapChain(chain)) {
            .refused => |diag| {
                self.stats.recordRefusal(diag);
                return if (diag.reason == .empty_chain) error.InvalidShape else error.UnsupportedOperation;
            },
            .fused_add_rms_norm => |pair| {
                const out = try self.rmsNormResidual(x, pair.residual, pair.weight, pair.eps);
                return out.normed;
            },
            .single => |op| return switch (op) {
                .add => |b| try self.add(x, b),
                .mul => |b| try self.elemwiseBinary(x, b, .mul),
                .silu_mul => |b| try self.elemwiseBinary(x, b, .silu_mul),
                .rms_norm => |rn| try self.rmsNorm(x, rn.weight, rn.eps),
                .gated => |act| try self.gated(x, act),
            },
        }
    }

    fn elemwiseBinary(self: *Step, a: Tensor, b: Tensor, op: enum { mul, silu_mul }) Error!Tensor {
        try self.flushPending();
        try self.check(.add, a);
        if (a.dtype != b.dtype) return error.InvalidDType;
        try self.check(.add, b);
        if (a.ndim != b.ndim or !std.mem.eql(i32, a.shapeSlice(), b.shapeSlice())) return error.InvalidShape;
        const y = try self.scratch.allocTensor(a.shapeSlice(), a.dtype);
        errdefer self.abortRecording();
        try ops.elemwiseBf16(self.ctx.dev, &self.ctx.pipelines, &self.enc, a, b, y, switch (op) {
            .mul => .mul,
            .silu_mul => .silu_mul,
        });
        self.stats.recordUnfused(1);
        return y;
    }

    pub fn gated(self: *Step, pair: Tensor, activation: Activation) Error!Tensor {
        try self.flushPending();
        try self.check(.gated, pair);
        const width = pair.shape[pair.ndim - 1];
        if (@mod(width, 2) != 0) return error.InvalidShape;
        const y = try self.resized(pair, @divExact(width, 2));
        errdefer self.abortRecording();
        try fused.fusedGateUp(self.ctx.dev, &self.ctx.pipelines, &self.enc, pair, y, if (activation == .silu) .swiglu else .geglu);
        self.stats.recordUnfused(1);
        return y;
    }

    pub fn add(self: *Step, a: Tensor, b: Tensor) Error!Tensor {
        try self.flushPending();
        try self.check(.add, a);
        try same(a, b);
        const y = try self.scratch.allocTensor(a.shapeSlice(), a.dtype);
        if (self.fusion_enabled and fusion.canDeferAdd(self.ctx.dev.vt.kind, self.order, a, b)) {
            self.pending = .{ .add = .{ .a = a, .b = b, .out = y } };
            return y;
        }
        errdefer self.abortRecording();
        try ops.elemwiseBf16(self.ctx.dev, &self.ctx.pipelines, &self.enc, a, b, y, .add);
        self.stats.recordUnfused(1);
        return y;
    }

    pub fn gather(self: *Step, table: Tensor, ids: Tensor) Error!Tensor {
        try self.flushPending();
        try self.check(.gather, table);
        try dense(ids);
        if (ids.dtype != .int32) return error.InvalidDType;
        if (table.ndim != 2 or ids.ndim >= qs.types.MAX_DIMS) return error.InvalidShape;
        var dims = ids.shape;
        dims[ids.ndim] = table.shape[1];
        const out = try self.scratch.allocTensor(dims[0 .. ids.ndim + 1], table.dtype);
        errdefer self.abortRecording();
        try ops.embedTake(self.ctx.dev, &self.ctx.pipelines, &self.enc, table, ids, out);
        self.stats.recordUnfused(1);
        return out;
    }

    pub fn cast(self: *Step, x: Tensor, dtype: qs.DType) Error!Tensor {
        try self.flushPending();
        try self.check(.cast, x);
        if (x.dtype == dtype) return x;
        if (dtype != .bfloat16 and dtype != .float32) return error.InvalidDType;
        const out = try self.scratch.allocTensor(x.shapeSlice(), dtype);
        errdefer self.abortRecording();
        try ops.cast(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, out);
        self.stats.recordUnfused(1);
        return out;
    }

    pub fn rope(self: *Step, x: Tensor, config: Rope) Error!Tensor {
        try self.flushPending();
        try self.check(.rope, x);
        if (!std.math.isFinite(config.base) or config.base <= 0 or !std.math.isFinite(config.scale)) return error.InvalidShape;
        const out = try self.scratch.allocTensor(x.shapeSlice(), x.dtype);
        errdefer self.abortRecording();
        try ops.rope(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, out, config.dims, config.traditional, config.base, config.scale, config.offset, self.order);
        self.stats.recordUnfused(1);
        return out;
    }

    /// Apply RoPE with explicit per-token `positions` (`[S]` or `[B, S]` int32).
    pub fn ropePositions(self: *Step, x: Tensor, positions: Tensor, config: RopePositions) Error!Tensor {
        try self.flushPending();
        try self.check(.rope, x);
        try dense(positions);
        if (positions.dtype != .int32) return error.InvalidDType;
        if (!std.math.isFinite(config.base) or config.base <= 0 or !std.math.isFinite(config.scale)) return error.InvalidShape;
        if (x.ndim < 2 or x.ndim > 4) return error.InvalidShape;
        const d: u32 = @intCast(x.shape[x.ndim - 1]);
        if (config.dims > d or (config.dims & 1) != 0) return error.InvalidShape;
        const out = try self.scratch.allocTensor(x.shapeSlice(), x.dtype);
        errdefer self.abortRecording();
        try fused.ropePositions(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, positions, out, config);
        self.stats.recordUnfused(1);
        return out;
    }

    /// Attend to explicit `[B, HKV, SK, D]` BF16 K/V tensors (preserving physical capacity strides
    /// when K/V are prefix views). Supports causal masking, sliding window (`window_size > 0`;
    /// requires `causal` or `SQ == 1`), and logit softcap (`softcap > 0`).
    pub fn attention(self: *Step, q: Tensor, k: Tensor, v: Tensor, config: Attention) Error!Tensor {
        try self.flushPending();
        try self.check(.attention, q);
        if (k.dtype != .bfloat16 or v.dtype != .bfloat16) return error.InvalidDType;
        if (q.ndim != 4 or k.ndim != 4 or v.ndim != 4) return error.InvalidShape;
        if (!std.mem.eql(i32, k.shape[0..4], v.shape[0..4])) return error.InvalidShape;
        if (k.mtlBuf() == null or v.mtlBuf() == null) return error.InvalidShape;
        if (try qs.op_contract.overlaps(k.facts(), v.facts())) return error.InvalidShape;
        const kv_len: u32 = @intCast(k.shape[2]);
        if (kv_len == 0 or !std.math.isFinite(config.scale) or
            !std.math.isFinite(config.softcap) or config.softcap < 0)
        {
            return error.InvalidShape;
        }
        const rows: u32 = @intCast(q.shape[2]);
        if (config.causal and rows > kv_len) return error.InvalidShape;
        if (!config.causal and config.window_size > 0 and rows > 1) return error.InvalidShape;
        const offset = if (config.causal) kv_len - rows else 0;
        const out = try self.scratch.allocTensor(q.shapeSlice(), q.dtype);
        errdefer self.abortRecording();
        if (config.window_size == 0 and config.softcap == 0.0) {
            try ops.sdpa(self.ctx.dev, &self.ctx.pipelines, &self.enc, q, k, v, out, config.scale, config.causal, offset, self.order);
        } else {
            try fused.denseGqaAttention(self.ctx.dev, &self.ctx.pipelines, &self.enc, q, k, v, out, .{
                .scale = config.scale,
                .is_causal = config.causal,
                .causal_offset = offset,
                .window_size = config.window_size,
                .softcap = config.softcap,
            });
        }
        self.stats.recordUnfused(1);
        return out;
    }

    /// Direct paged KV append into `layer` using `lease`'s ledger-owned slot mapping (`#225` Lane A).
    /// `k` and `v` are `[M, HKV, D]` row-contiguous BF16 tensors where `M == lease.view.slot_mapping.len`.
    pub fn pagedAppend(self: *Step, lease: kv.KvLease, layer: u32, k: Tensor, v: Tensor) Error!void {
        const kl = try self.activeKvLease(lease);
        try self.flushPending();
        try self.check(.append_kv, k);
        if (v.dtype != k.dtype) return error.InvalidDType;
        if (k.ndim != 3 or v.ndim != 3 or !std.mem.eql(i32, k.shape[0..3], v.shape[0..3])) return error.InvalidShape;
        if (@as(u32, @intCast(k.shape[0])) != kl.tables.slot_mapping_len) return error.InvalidShape;
        if (layer >= kl.pool.num_layers) return error.InvalidShape;
        errdefer self.abortRecording();
        try kl.pool.encodePagedAppend(self.ctx, &self.enc, &kl.tables, layer, k, v);
        self.stats.recordUnfused(1);
    }

    /// Fused QK-RMSNorm + RoPE + paged KV append into `layer` using `lease`'s slot mapping (`#225` Lane A).
    /// Returns `[M, cfg.hq, pool.head_dim]` BF16 rotated query tensor allocated from `self.scratch`.
    pub fn ropePagedAppend(
        self: *Step,
        lease: kv.KvLease,
        layer: u32,
        qkv: Tensor,
        q_norm_w: ?Tensor,
        k_norm_w: ?Tensor,
        positions: Tensor,
        cfg: kv.RopeAppendConfig,
    ) Error!Tensor {
        const kl = try self.activeKvLease(lease);
        try self.flushPending();
        try self.check(.append_kv, qkv);
        if (positions.dtype != .int32) return error.InvalidDType;
        const m_u64 = positions.elemCount();
        if (m_u64 != kl.tables.slot_mapping_len) return error.InvalidShape;
        if (cfg.hq == 0 or layer >= kl.pool.num_layers) return error.InvalidShape;
        const m_i32 = std.math.cast(i32, m_u64) orelse return error.InvalidShape;
        const hq_i32 = std.math.cast(i32, cfg.hq) orelse return error.InvalidShape;
        const d_i32 = std.math.cast(i32, kl.pool.head_dim) orelse return error.InvalidShape;
        const out = try self.scratch.allocTensor(&.{ m_i32, hq_i32, d_i32 }, .bfloat16);
        errdefer self.abortRecording();
        try kl.pool.encodeRopePagedAppend(self.ctx, &self.enc, &kl.tables, layer, qkv, q_norm_w, k_norm_w, positions, out, cfg);
        self.stats.recordUnfused(1);
        return out;
    }

    /// Paged GQA FlashAttention against `layer` using `lease`'s block tables and `seq_lens` (`#225` Lane A).
    /// `q` is `[B, SQ, HQ, D]` row-contiguous BF16 where `B == lease.view.entries.len`.
    pub fn pagedAttention(
        self: *Step,
        lease: kv.KvLease,
        layer: u32,
        q: Tensor,
        cfg: kv.PagedAttentionConfig,
    ) Error!Tensor {
        const kl = try self.activeKvLease(lease);
        try self.flushPending();
        try self.check(.attention, q);
        if (q.ndim != 4 or q.shape[0] != @as(i32, @intCast(kl.tables.batch_size))) return error.InvalidShape;
        if (layer >= kl.pool.num_layers) return error.InvalidShape;
        const out = try self.scratch.allocTensor(q.shapeSlice(), q.dtype);
        errdefer self.abortRecording();
        try kl.pool.encodePagedAttention(self.ctx, &self.enc, &kl.tables, layer, q, out, cfg);
        self.stats.recordUnfused(1);
        return out;
    }

    /// [tokens, K] or [tokens, routes, K] times a bank of expert weights.
    /// ids are token-major expert indices returned by topK for that bank.
    pub fn groupedLinear(self: *Step, x: Tensor, bank: Weight, ids: Tensor) Error!Tensor {
        try self.flushPending();
        try self.check(.grouped_linear, x);
        if (preflight(self.ctx.dev.vt.kind, self.order, &.{.{
            .layer = 0,
            .op = .grouped_linear,
            .dtype = x.dtype,
            .weight_format = bank.format,
        }}) != null) return error.UnsupportedOperation;
        try dense(ids);
        if (ids.dtype != .int32) return error.InvalidDType;
        if (ids.ndim != 2 or (x.ndim != 2 and x.ndim != 3) or x.shape[0] != ids.shape[0] or (x.ndim == 3 and x.shape[1] != ids.shape[1])) return error.InvalidShape;
        if (bank.format == .int8_b256f or bank.format == .hint4l_g16_h256) return error.UnsupportedOperation;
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
        const pre_mark = self.scratch.mark();
        errdefer self.scratch.restore(pre_mark) catch {};
        const out = try self.scratch.allocTensor(&.{ ids.shape[0], ids.shape[1], n }, .bfloat16);
        errdefer self.abortRecording();
        try fused.dispatchGrouped(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, bank, ids, out);
        self.stats.recordUnfused(1);
        return out;
    }

    pub fn combine(self: *Step, x: Tensor, weights: Tensor) Error!Tensor {
        try self.flushPending();
        try self.check(.combine, x);
        try dense(weights);
        if (weights.dtype != .float32) return error.InvalidDType;
        if (x.ndim != 3 or !std.mem.eql(i32, x.shape[0..2], weights.shapeSlice())) return error.InvalidShape;
        const out = try self.scratch.allocTensor(&.{ x.shape[0], x.shape[2] }, x.dtype);
        errdefer self.abortRecording();
        try fused.dispatchCombine(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, weights, out);
        self.stats.recordUnfused(1);
        return out;
    }

    pub fn topK(self: *Step, logits: Tensor, bias: ?Tensor, config: fused.MoeRouteConfig) Error!Routes {
        try self.flushPending();
        try self.check(.top_k, logits);
        if (logits.ndim != 2 or config.top_k == 0 or config.top_k > 16 or config.top_k > logits.shape[1]) return error.InvalidShape;
        const dims = [_]i32{ logits.shape[0], @intCast(config.top_k) };
        const ids = try self.scratch.allocTensor(&dims, .int32);
        const weights = try self.scratch.allocTensor(&dims, .float32);
        errdefer self.abortRecording();
        try fused.moeRouteTopK(self.ctx.dev, &self.ctx.pipelines, &self.enc, logits, bias, ids, weights, config);
        self.stats.recordUnfused(1);
        return .{ .ids = ids, .weights = weights };
    }

    /// Explicit in-place recurrent update. Discard the state on failed execution.
    pub fn recurrent(self: *Step, q: Tensor, k: Tensor, v: Tensor, decay: Tensor, beta: Tensor, state: Tensor) Error!Tensor {
        try self.flushPending();
        try self.check(.recurrent, q);
        try same(q, k);
        for ([_]Tensor{ v, decay, beta, state }) |t| try dense(t);
        if (state.mtlBuf() == null) return error.InvalidShape;
        for ([_]Tensor{ q, k, v, decay, beta }) |t| if (overlap(t, state)) return error.InvalidShape;
        const out = try self.scratch.allocTensor(v.shapeSlice(), v.dtype);
        errdefer self.abortRecording();
        try fused.gdnStep(self.ctx.dev, &self.ctx.pipelines, &self.enc, q, k, v, decay, beta, state, out);
        self.stats.recordUnfused(1);
        return out;
    }
};

pub const Rope = struct { dims: u32, offset: i32, traditional: bool = false, base: f32 = 10000, scale: f32 = 1 };
pub const Attention = struct {
    scale: f32,
    causal: bool = true,
    window_size: u32 = 0,
    softcap: f32 = 0.0,
};
pub const Routes = struct { ids: Tensor, weights: Tensor };

fn overlap(a: Tensor, b: Tensor) bool {
    if (a.mtlBuf() == null or a.mtlBuf() != b.mtlBuf()) return false;
    return a.byteOffset() < b.byteOffset() +| b.nbytes() and b.byteOffset() < a.byteOffset() +| a.nbytes();
}
