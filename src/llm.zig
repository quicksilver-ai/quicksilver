//! Composable model operations. All views borrow their backing storage.
//! Keep the context, inputs and exclusive scratch arena alive through completion.
const std = @import("std");
const op_contract = @import("op_contract");
const qs = @import("root.zig");
const ops = qs.ops;
const fused = qs.ext.llm;
const Tensor = qs.Tensor;
const Error = qs.Error;

pub const fusion = @import("llm_fusion.zig");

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
            if (elems > op_contract.index_limit) return fail(r, backend, .shape_exceeds_limit, "shape element count exceeds the 32-bit kernel index limit");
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

pub const Step = struct {
    ctx: *qs.Context,
    scratch: *qs.Arena,
    mark: ?qs.ArenaMark,
    cmd: qs.CommandBuffer,
    enc: qs.Encoder,
    fusion_enabled: bool = false,
    pending: PendingOp = .none,
    stats: fusion.FusionStats = fusion.FusionStats.empty,

    pub fn begin(ctx: *qs.Context, scratch: *qs.Arena) Error!Step {
        if (ctx.dev.vt != scratch.buf.vt) return error.UnsupportedOperation;
        var cmd = try ctx.beginCommandBuffer(false);
        errdefer cmd.release();
        return .{ .ctx = ctx, .scratch = scratch, .mark = scratch.mark(), .cmd = cmd, .enc = try cmd.beginCompute() };
    }

    /// Begin a step with Layer 2 automatic peephole fusion enabled at step recording.
    /// Selects strictly from prebuilt / cached kernels with zero compilation on the token path.
    pub fn beginFused(ctx: *qs.Context, scratch: *qs.Arena) Error!Step {
        var s = try begin(ctx, scratch);
        s.fusion_enabled = true;
        return s;
    }

    pub fn fusionStats(self: *const Step) fusion.FusionStats {
        return self.stats;
    }

    fn abortRecording(self: *Step) void {
        self.pending = .none;
        self.enc.end();
        self.cmd.release();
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
        if (self.cmd.phase() != .encoding) return error.CommandBufferCommitFailed;
        try self.flushPending();
        self.enc.end();
        try self.cmd.commitAsync();
    }

    pub fn wait(self: *Step) Error!qs.GpuTiming {
        return self.cmd.wait();
    }

    /// Cancels unsubmitted work. A submitted step must drain before arena reuse.
    pub fn deinit(self: *Step) void {
        self.pending = .none;
        if (self.cmd.phase() == .committed) _ = self.cmd.wait() catch {};
        self.enc.end();
        self.cmd.release();
        if (self.mark) |m| {
            self.mark = null;
            self.scratch.restore(m);
        }
    }

    fn check(self: *Step, op: Op, x: Tensor) Error!void {
        if (self.cmd.phase() != .encoding) return error.EncoderBeginFailed;
        try dense(x);
        if (firstUnsupported(self.ctx.dev.vt.kind, qs.getMathOrder(), &.{.{ .op = op, .dtype = x.dtype }}) != null) return error.UnsupportedOperation;
    }

    /// Zero-copy strided view of a tensor recorded in this step (no device work).
    pub fn view(self: *Step, t: Tensor, dims: []const i32) Error!Tensor {
        if (self.cmd.phase() != .encoding) return error.EncoderBeginFailed;
        try self.flushPending();
        return viewTensor(t, dims);
    }

    /// Zero-copy leading-dimension slice recorded in this step (no device work).
    pub fn slice(self: *Step, t: Tensor, start: usize, count: usize) Error!Tensor {
        if (self.cmd.phase() != .encoding) return error.EncoderBeginFailed;
        try self.flushPending();
        return sliceTensor(t, start, count);
    }

    fn resized(self: *Step, x: Tensor, width: i32) Error!Tensor {
        var dims = x.shape;
        dims[x.ndim - 1] = width;
        return self.scratch.allocTensor(dims[0..x.ndim], x.dtype);
    }

    /// Layer 1 explicit single-launch Add-Residual + RMSNorm returning both updated residual (`sum`)
    /// and normalized output (`normed`).
    pub fn rmsNormResidual(self: *Step, x: Tensor, residual: Tensor, weight: Tensor, eps: f32) Error!RmsNormResidualOut {
        try self.flushPending();
        try self.check(.rms_norm, x);
        switch (fusion.matchAddRmsNormResidual(self.ctx.dev.vt.kind, qs.getMathOrder(), x, residual, weight, eps, .map_chain)) {
            .matched => |m| {
                const sum_out = try self.scratch.allocTensor(x.shapeSlice(), x.dtype);
                const normed_out = try self.scratch.allocTensor(x.shapeSlice(), x.dtype);
                errdefer self.abortRecording();
                try fused.rmsNormResidual(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, residual, weight, sum_out, normed_out, eps);
                self.stats.recordFused(m.launches_before, m.launches_after, m.global_bytes_saved);
                return .{ .sum = sum_out, .normed = normed_out };
            },
            .refused => |diag| {
                self.stats.recordRefusal(diag);
                return error.UnsupportedOperation;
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
        // Layer 2 peephole: `add(a, b) -> rmsNorm(sum, w, eps)` fuses into one
        // `rmsNormResidual(a, b, w, sum, y, eps)` launch writing BOTH `sum` and `y`.
        if (self.fusion_enabled and self.pending == .add and fusion.tensorIdenticalView(self.pending.add.out, x)) {
            const p = self.pending.add;
            const out_aliases_w = if (weight) |w| fusion.rangesOverlap(p.out, w) else false;
            if (!out_aliases_w) {
                switch (fusion.matchAddRmsNormResidual(self.ctx.dev.vt.kind, qs.getMathOrder(), p.a, p.b, weight, eps, .step_peephole)) {
                    .matched => |m| {
                        self.pending = .none;
                        const y = try self.scratch.allocTensor(x.shapeSlice(), x.dtype);
                        errdefer self.abortRecording();
                        try fused.rmsNormResidual(self.ctx.dev, &self.ctx.pipelines, &self.enc, p.a, p.b, weight.?, p.out, y, eps);
                        self.stats.recordFused(m.launches_before, m.launches_after, m.global_bytes_saved);
                        return y;
                    },
                    .refused => |diag| {
                        self.stats.recordRefusal(diag);
                    },
                }
            } else {
                self.stats.recordRefusal(.{
                    .rule = .add_rms_norm_residual,
                    .slot = .step_peephole,
                    .reason = .aliasing_tensors,
                    .detail = "weight tensor must not alias pending residual output",
                });
            }
        }
        try self.flushPending();
        const y = try self.scratch.allocTensor(x.shapeSlice(), x.dtype);
        errdefer self.abortRecording();
        try ops.rmsNorm(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, weight, y, eps);
        self.stats.recordUnfused(1);
        return y;
    }

    pub fn linear(self: *Step, x: Tensor, w: Weight) Error!Tensor {
        try self.flushPending();
        try self.check(.linear, x);
        const width = try outputWidth(w, x.shape[x.ndim - 1]);
        const input = if (x.ndim == 1) try x.reshape(&.{ 1, x.shape[0] }) else x;
        const y = try self.resized(x, width);
        errdefer self.abortRecording();
        try fused.quantLinear(self.ctx.dev, &self.ctx.pipelines, &self.enc, input, w, y);
        self.stats.recordUnfused(1);
        return y;
    }

    /// Layer 1 explicit fusion API for linear projections with optional pre-op / post-op hooks.
    /// Fails closed under `.require_fused` when no prebuilt fused kernel matches the contract;
    /// runs the exact unfused sequence under `.allow_unfused_fallback` while recording the diagnostic.
    pub fn linearFused(self: *Step, x: Tensor, w: Weight, opts: fusion.LinearFusionOpts) Error!Tensor {
        try self.flushPending();
        switch (fusion.matchLinearFusion(self.ctx.dev.vt.kind, qs.getMathOrder(), x, w, opts)) {
            .matched => return self.linear(x, w),
            .refused => |diag| {
                self.stats.recordRefusal(diag);
                if (opts.policy == .require_fused) return error.UnsupportedOperation;
            },
        }
        const cur_in = switch (opts.pre_op) {
            .none => x,
            .rms_norm => |rn| try self.rmsNorm(x, rn.weight, rn.eps),
        };
        const lin_out = try self.linear(cur_in, w);
        return switch (opts.post_op) {
            .none => lin_out,
            .residual_add => |r| try self.add(lin_out, r),
            .gated => |act| try self.gated(lin_out, act),
        };
    }

    /// Layer 1 explicit elementwise `map` chain executing fusible pairs in one pass.
    pub fn map(self: *Step, x: Tensor, chain: []const fusion.MapOp, policy: fusion.FusionPolicy) Error!Tensor {
        try self.flushPending();
        if (chain.len == 0) {
            self.stats.recordRefusal(.{
                .rule = .map_elemwise_chain,
                .slot = .map_chain,
                .reason = .empty_chain,
                .detail = "map chain must contain at least one operation",
            });
            return error.InvalidShape;
        }
        const match = fusion.matchMapChain(self.ctx.dev.vt.kind, qs.getMathOrder(), x, chain);
        if (match == .refused) {
            self.stats.recordRefusal(match.refused);
            if (policy == .require_fused) return error.UnsupportedOperation;
        }
        var cur = x;
        var i: usize = 0;
        while (i < chain.len) {
            if (i + 1 < chain.len and chain[i] == .add and chain[i + 1] == .rms_norm) {
                const rn = chain[i + 1].rms_norm;
                if (fusion.matchAddRmsNormResidual(self.ctx.dev.vt.kind, qs.getMathOrder(), cur, chain[i].add, rn.weight, rn.eps, .map_chain) == .matched) {
                    const out = try self.rmsNormResidual(cur, chain[i].add, rn.weight, rn.eps);
                    cur = out.normed;
                    i += 2;
                    continue;
                }
            }
            cur = switch (chain[i]) {
                .add => |b| try self.add(cur, b),
                .mul => |b| blk: {
                    try self.flushPending();
                    try self.check(.add, cur);
                    const y = try self.scratch.allocTensor(cur.shapeSlice(), cur.dtype);
                    errdefer self.abortRecording();
                    try ops.elemwiseBf16(self.ctx.dev, &self.ctx.pipelines, &self.enc, cur, b, y, .mul);
                    self.stats.recordUnfused(1);
                    break :blk y;
                },
                .silu_mul => |b| blk: {
                    try self.flushPending();
                    try self.check(.add, cur);
                    const y = try self.scratch.allocTensor(cur.shapeSlice(), cur.dtype);
                    errdefer self.abortRecording();
                    try ops.elemwiseBf16(self.ctx.dev, &self.ctx.pipelines, &self.enc, cur, b, y, .silu_mul);
                    self.stats.recordUnfused(1);
                    break :blk y;
                },
                .rms_norm => |rn| try self.rmsNorm(cur, rn.weight, rn.eps),
                .gated => |act| try self.gated(cur, act),
            };
            i += 1;
        }
        return cur;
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
        if (self.fusion_enabled and self.ctx.dev.vt.kind == .metal and qs.getMathOrder() != .mlx and a.dtype == .bfloat16 and a.ndim == 2) {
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
        try ops.rope(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, out, config.dims, config.traditional, config.base, config.scale, config.offset);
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

    /// The caller publishes the returned length only after successful completion.
    pub fn appendKV(self: *Step, cache: KV, k: Tensor, v: Tensor) Error!KV {
        try self.flushPending();
        try self.check(.append_kv, k);
        try same(k, v);
        try cache.validate();
        if (k.ndim != 4 or k.shape[0] != cache.key.shape[0] or k.shape[1] != cache.key.shape[1] or k.shape[3] != cache.key.shape[3]) return error.InvalidShape;
        const count: u32 = @intCast(k.shape[2]);
        if (count > @as(u32, @intCast(cache.key.shape[2])) - cache.len) return error.InvalidShape;
        for ([_]Tensor{ k, v }) |src| {
            if (overlap(src, cache.key) or overlap(src, cache.value)) return error.InvalidShape;
        }
        errdefer self.abortRecording();
        try ops.kvAppendPairBf16(self.ctx.dev, &self.ctx.pipelines, &self.enc, k, v, cache.key, cache.value, cache.len);
        self.stats.recordUnfused(1);
        var next = cache;
        next.len += count;
        return next;
    }

    /// Attend to the visible prefix only, retaining physical capacity strides.
    /// Supports causal masking, sliding window (`window_size > 0`; requires `causal` or `SQ == 1`),
    /// and logit softcap (`softcap > 0`).
    pub fn attention(self: *Step, q: Tensor, cache: KV, config: Attention) Error!Tensor {
        try self.flushPending();
        try self.check(.attention, q);
        try cache.validate();
        if (q.ndim != 4 or cache.len == 0 or !std.math.isFinite(config.scale) or
            !std.math.isFinite(config.softcap) or config.softcap < 0)
        {
            return error.InvalidShape;
        }
        const rows: u32 = @intCast(q.shape[2]);
        if (config.causal and rows > cache.len) return error.InvalidShape;
        if (!config.causal and config.window_size > 0 and rows > 1) return error.InvalidShape;
        const offset = if (config.causal) cache.len - rows else 0;
        var k = cache.key;
        var v = cache.value;
        k.shape[2] = @intCast(cache.len);
        v.shape[2] = @intCast(cache.len);
        const out = try self.scratch.allocTensor(q.shapeSlice(), q.dtype);
        errdefer self.abortRecording();
        if (config.window_size == 0 and config.softcap == 0.0) {
            try ops.sdpa(self.ctx.dev, &self.ctx.pipelines, &self.enc, q, k, v, out, config.scale, config.causal, offset);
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

    /// [tokens, K] or [tokens, routes, K] times a bank of expert weights.
    /// ids are token-major expert indices returned by topK for that bank.
    pub fn groupedLinear(self: *Step, x: Tensor, bank: Weight, ids: Tensor) Error!Tensor {
        try self.flushPending();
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
        if (state.mtl_buf == null) return error.InvalidShape;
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
    if (a.mtl_buf == null or a.mtl_buf != b.mtl_buf) return false;
    return a.byte_offset < b.byte_offset +| b.nbytes() and b.byte_offset < a.byte_offset +| a.nbytes();
}

/// Caller-owned contiguous [batch, kv_heads, capacity, head_dim] buffers.
pub const KV = struct {
    key: Tensor,
    value: Tensor,
    len: u32 = 0,
    fn validate(self: KV) Error!void {
        try same(self.key, self.value);
        if (self.key.dtype != .bfloat16) return error.InvalidDType;
        if (self.key.ndim != 4 or self.len > self.key.shape[2]) return error.InvalidShape;
        if (self.key.mtl_buf == null or self.value.mtl_buf == null or overlap(self.key, self.value)) return error.InvalidShape;
    }
};
