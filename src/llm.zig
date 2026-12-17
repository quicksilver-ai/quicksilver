//! Composable model operations. All views borrow their backing storage.
//! Keep the context, inputs and exclusive scratch arena alive through completion.
const std = @import("std");
const qs = @import("root.zig");
const ops = qs.ops;
const fused = qs.ext.llm;
const Tensor = qs.Tensor;
const Error = qs.Error;

pub const Weight = fused.QuantWeight;
pub const Activation = enum { silu, gelu };
pub const RopeLayout = fused.RopeLayoutKind;
pub const RopePositions = fused.RopePositionsConfig;
pub const PageLease = qs.ext.kv_pool.PageLease;
pub const PageTable = qs.ext.kv_pool.PageTable;
pub const Op = enum { gather, rms_norm, linear, gated, add, rope, attention, append_kv, top_k, grouped_linear, combine, recurrent, cast };
pub const Requirement = struct { op: Op, dtype: qs.DType = .bfloat16 };

/// Check operator and activation dtype before reserving persistent model state.
/// Weight layout and concrete shapes must also pass the corresponding validators.
pub fn firstUnsupported(backend: qs.BackendKind, order: qs.MathOrder, required: []const Requirement) ?usize {
    for (required, 0..) |r, i| {
        const supported = switch (backend) {
            .metal => switch (r.op) {
                .gather, .rms_norm, .rope, .cast => r.dtype == .bfloat16 or r.dtype == .float32,
                else => r.dtype == .bfloat16,
            },
            .cuda => order == .fast_lossless and switch (r.op) {
                .rms_norm => r.dtype == .float32 or r.dtype == .bfloat16,
                .gated => r.dtype == .bfloat16,
                else => false,
            },
            else => false,
        };
        if (!supported) return i;
    }
    return null;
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

pub const Step = struct {
    const PinnedPage = struct {
        pool: *PageTable,
        page_id: u32,
    };

    ctx: *qs.Context,
    scratch: *qs.Arena,
    mark: qs.ArenaMark,
    cmd: qs.CommandBuffer,
    enc: qs.Encoder,
    phase: enum { recording, submitted, complete, failed, closed } = .recording,
    pinned_inline: [256]PinnedPage = undefined,
    pinned_inline_len: usize = 0,
    pinned_extra: std.ArrayListUnmanaged(PinnedPage) = .empty,

    pub fn begin(ctx: *qs.Context, scratch: *qs.Arena) Error!Step {
        if (ctx.dev.vt != scratch.buf.vt) return error.UnsupportedOperation;
        var cmd = try ctx.beginCommandBuffer(false);
        errdefer cmd.release();
        return .{ .ctx = ctx, .scratch = scratch, .mark = scratch.mark(), .cmd = cmd, .enc = try cmd.beginCompute() };
    }

    fn isAlreadyPinned(self: *const Step, pool: *PageTable, page_id: u32) bool {
        for (self.pinned_inline[0..self.pinned_inline_len]) |p| {
            if (p.pool == pool and p.page_id == page_id) return true;
        }
        for (self.pinned_extra.items) |p| {
            if (p.pool == pool and p.page_id == page_id) return true;
        }
        return false;
    }

    fn pinPage(self: *Step, pool: *PageTable, lease: PageLease, slot_id: u32) Error!void {
        if (self.isAlreadyPinned(pool, lease.page_id)) return;
        try pool.pin(lease, slot_id);
        errdefer pool.unpin(lease.page_id);
        const entry: PinnedPage = .{ .pool = pool, .page_id = lease.page_id };
        if (self.pinned_inline_len < self.pinned_inline.len) {
            self.pinned_inline[self.pinned_inline_len] = entry;
            self.pinned_inline_len += 1;
        } else {
            self.pinned_extra.append(self.ctx.allocator, entry) catch return error.OutOfMemory;
        }
    }

    fn unpinSince(self: *Step, inline_mark: usize, extra_mark: usize) void {
        while (self.pinned_extra.items.len > extra_mark) {
            const p = self.pinned_extra.pop().?;
            p.pool.unpin(p.page_id);
        }
        while (self.pinned_inline_len > inline_mark) {
            self.pinned_inline_len -= 1;
            const p = self.pinned_inline[self.pinned_inline_len];
            p.pool.unpin(p.page_id);
        }
    }

    fn unpinAll(self: *Step) void {
        self.unpinSince(0, 0);
    }

    fn pinSequences(self: *Step, pool: *PageTable, sequences: []const PagedSequence) Error!void {
        const prev_inline = self.pinned_inline_len;
        const prev_extra = self.pinned_extra.items.len;
        errdefer self.unpinSince(prev_inline, prev_extra);
        for (sequences) |seq| {
            for (seq.pages) |lease| {
                try self.pinPage(pool, lease, seq.slot_id);
            }
        }
    }

    /// Submit once. This step remains the owner of the completion handle.
    pub fn submit(self: *Step) Error!void {
        if (self.phase != .recording) return error.CommandBufferCommitFailed;
        self.enc.end();
        errdefer self.phase = .failed;
        try self.cmd.commitAsync();
        self.phase = .submitted;
    }

    pub fn wait(self: *Step) Error!qs.GpuTiming {
        if (self.phase != .submitted) return error.CommandBufferExecutionFailed;
        errdefer {
            self.unpinAll();
            self.phase = .failed;
        }
        const timing = try self.cmd.wait();
        self.unpinAll();
        self.phase = .complete;
        return timing;
    }

    /// Cancels unsubmitted work. A submitted step must drain before arena reuse and page unpin.
    pub fn deinit(self: *Step) void {
        if (self.phase == .closed) return;
        if (self.phase == .submitted) _ = self.wait() catch {};
        self.unpinAll();
        self.pinned_extra.deinit(self.ctx.allocator);
        self.enc.end();
        self.cmd.release();
        self.scratch.restore(self.mark);
        self.phase = .closed;
    }

    fn check(self: *Step, op: Op, x: Tensor) Error!void {
        if (self.phase != .recording) return error.EncoderBeginFailed;
        try dense(x);
        if (firstUnsupported(self.ctx.dev.vt.kind, qs.getMathOrder(), &.{.{ .op = op, .dtype = x.dtype }}) != null) return error.UnsupportedOperation;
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

    /// Apply RoPE with explicit per-token `positions` (`[S]` or `[B, S]` int32).
    pub fn ropePositions(self: *Step, x: Tensor, positions: Tensor, config: RopePositions) Error!Tensor {
        try self.check(.rope, x);
        try dense(positions);
        if (positions.dtype != .int32) return error.InvalidDType;
        if (!std.math.isFinite(config.base) or config.base <= 0 or !std.math.isFinite(config.scale)) return error.InvalidShape;
        if (x.ndim < 2 or x.ndim > 4) return error.InvalidShape;
        const d: u32 = @intCast(x.shape[x.ndim - 1]);
        if (config.dims > d or (config.dims & 1) != 0) return error.InvalidShape;
        const out = try self.scratch.allocTensor(x.shapeSlice(), x.dtype);
        errdefer self.phase = .failed;
        try fused.ropePositions(self.ctx.dev, &self.ctx.pipelines, &self.enc, x, positions, out, config);
        return out;
    }

    /// The caller publishes the returned length only after successful completion.
    pub fn appendKV(self: *Step, cache: KV, k: Tensor, v: Tensor) Error!KV {
        try self.check(.append_kv, k);
        try same(k, v);
        try cache.validate();
        if (k.ndim != 4 or k.shape[0] != cache.key.shape[0] or k.shape[1] != cache.key.shape[1] or k.shape[3] != cache.key.shape[3]) return error.InvalidShape;
        const count: u32 = @intCast(k.shape[2]);
        if (count > @as(u32, @intCast(cache.key.shape[2])) - cache.len) return error.InvalidShape;
        for ([_]Tensor{ k, v }) |src| {
            if (overlap(src, cache.key) or overlap(src, cache.value)) return error.InvalidShape;
        }
        errdefer self.phase = .failed;
        try ops.kvAppendPairBf16(self.ctx.dev, &self.ctx.pipelines, &self.enc, k, v, cache.key, cache.value, cache.len);
        var next = cache;
        next.len += count;
        return next;
    }

    /// Append `k`, `v` (`[B, S_new, HKV, D]`) into a pool-validated `PagedKVCache` for `sequences[0..B]`.
    /// Pins every referenced page in `cache.pool` until `wait()` / `deinit()` drains GPU work.
    /// When `positions` is null, appends sequentially at `[seq.len .. seq.len + S_new)`.
    /// When `positions` (`[B * S_new]`) is provided, each sequence's positions must be a bijection of
    /// `[seq.len .. seq.len + S_new)` (zero gaps, zero overwrites below `seq.len`).
    /// Writes updated sequence views into `out_next[0..B]`; publish them only after `wait()` succeeds.
    pub fn appendPagedKV(
        self: *Step,
        cache: PagedKVCache,
        sequences: []const PagedSequence,
        k: Tensor,
        v: Tensor,
        positions: ?[]const u32,
        out_next: []PagedSequence,
    ) Error!void {
        try self.check(.append_kv, k);
        try same(k, v);
        try validatePagedAppend(cache, sequences, k, v, positions, out_next);

        const b_count: usize = sequences.len;
        const s_new: u32 = @intCast(k.shape[1]);
        const page_size: u32 = @intCast(cache.key.shape[1]);
        const total_m: usize = b_count * @as(usize, s_new);
        const slot_mapping = try self.scratch.allocTensor(&.{@intCast(total_m)}, .int32);
        try self.pinSequences(cache.pool, sequences);
        errdefer self.phase = .failed;

        if (slot_mapping.hostSlice(i32)) |dst| {
            populatePagedSlots(sequences, page_size, s_new, positions, dst, out_next);
        } else {
            var stage: [256]i32 = undefined;
            var written: usize = 0;
            const raw = slot_mapping.mtl_buf orelse return error.UnsupportedOperation;
            for (sequences, 0..) |seq, b| {
                var next_seq = seq;
                for (0..s_new) |s| {
                    const pos: u32 = if (positions) |ps| ps[b * s_new + s] else seq.len + @as(u32, @intCast(s));
                    const phys_slot = seq.pages[pos / page_size].page_id * page_size + (pos % page_size);
                    stage[written % stage.len] = @intCast(phys_slot);
                    written += 1;
                    if (written % stage.len == 0 or written == total_m) {
                        const chunk_len = if (written % stage.len == 0) stage.len else written % stage.len;
                        const start_idx = written - chunk_len;
                        try self.ctx.dev.vt.copyH2D(
                            self.ctx.queue.raw,
                            raw,
                            slot_mapping.byte_offset + start_idx * @sizeOf(i32),
                            std.mem.sliceAsBytes(stage[0..chunk_len]),
                        );
                    }
                }
                next_seq.len = seq.len + s_new;
                out_next[b] = next_seq;
            }
        }
        try fused.pagedKvAppend(self.ctx.dev, &self.ctx.pipelines, &self.enc, k, v, slot_mapping, cache.key, cache.value);
        self.enc.memoryBarrierBuffers();
    }

    /// Attend to the visible prefix only, retaining physical capacity strides.
    /// Supports causal masking, sliding window (`window_size > 0`; requires `causal` or `SQ == 1`),
    /// and logit softcap (`softcap > 0`).
    pub fn attention(self: *Step, q: Tensor, cache: KV, config: Attention) Error!Tensor {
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
        errdefer self.phase = .failed;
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
        return out;
    }

    /// Attend over a batch of pool-validated `PagedSequence` views (`q [B, SQ, HQ, D]` -> `[B, SQ, HQ, D]`).
    /// Pins every referenced page in `cache.pool` until `wait()` / `deinit()` drains GPU work.
    /// Supports causal masking, sliding window (`window_size > 0`; requires `causal` or `SQ == 1`),
    /// and logit softcap (`softcap > 0`).
    pub fn pagedAttention(
        self: *Step,
        q: Tensor,
        cache: PagedKVCache,
        sequences: []const PagedSequence,
        config: Attention,
    ) Error!Tensor {
        try self.check(.attention, q);
        const max_pages = try validatePagedAttention(q, cache, sequences, config);

        const b_count: usize = sequences.len;
        const page_size: u32 = @intCast(cache.key.shape[1]);
        const bt_tensor = try self.scratch.allocTensor(&.{ @intCast(b_count), @intCast(max_pages) }, .int32);
        const sl_tensor = try self.scratch.allocTensor(&.{@intCast(b_count)}, .int32);
        const out = try self.scratch.allocTensor(q.shapeSlice(), q.dtype);
        try self.pinSequences(cache.pool, sequences);
        errdefer self.phase = .failed;

        if (bt_tensor.hostSlice(i32)) |bt_dst| {
            @memset(bt_dst, -1);
            for (sequences, 0..) |seq, b| {
                for (seq.pages, 0..) |lease, p| {
                    bt_dst[b * max_pages + p] = @intCast(lease.page_id);
                }
            }
        } else {
            const raw = bt_tensor.mtl_buf orelse return error.UnsupportedOperation;
            var row_buf: [256]i32 = undefined;
            for (sequences, 0..) |seq, b| {
                var col: usize = 0;
                while (col < max_pages) {
                    const chunk = @min(row_buf.len, max_pages - col);
                    for (0..chunk) |i| {
                        const idx = col + i;
                        row_buf[i] = if (idx < seq.pages.len) @intCast(seq.pages[idx].page_id) else -1;
                    }
                    try self.ctx.dev.vt.copyH2D(
                        self.ctx.queue.raw,
                        raw,
                        bt_tensor.byte_offset + (b * max_pages + col) * @sizeOf(i32),
                        std.mem.sliceAsBytes(row_buf[0..chunk]),
                    );
                    col += chunk;
                }
            }
        }

        if (sl_tensor.hostSlice(i32)) |sl_dst| {
            for (sequences, 0..) |seq, b| sl_dst[b] = @intCast(seq.len);
        } else {
            var sl_stage: [256]i32 = undefined;
            var off: usize = 0;
            while (off < b_count) {
                const chunk = @min(sl_stage.len, b_count - off);
                for (0..chunk) |i| sl_stage[i] = @intCast(sequences[off + i].len);
                const raw = sl_tensor.mtl_buf orelse return error.UnsupportedOperation;
                try self.ctx.dev.vt.copyH2D(
                    self.ctx.queue.raw,
                    raw,
                    sl_tensor.byte_offset + off * @sizeOf(i32),
                    std.mem.sliceAsBytes(sl_stage[0..chunk]),
                );
                off += chunk;
            }
        }

        try fused.pagedGqaAttention(self.ctx.dev, &self.ctx.pipelines, &self.enc, q, cache.key, cache.value, bt_tensor, sl_tensor, out, .{
            .page_size = page_size,
            .scale = config.scale,
            .is_causal = config.causal,
            .window_size = config.window_size,
            .softcap = config.softcap,
        });
        return out;
    }

    /// Phase-safe `KernelBundle` escape hatch for private or extension ops sharing the current
    /// step's command encoder and scratch arena without extra submissions or syncs.
    pub fn recordCustom(
        self: *Step,
        bundle: qs.KernelBundle,
        comptime Args: type,
        args: Args,
        comptime callback: fn (enc: *qs.Encoder, pso: qs.Pipeline, scratch: *qs.Arena, args: Args) Error!void,
    ) Error!void {
        if (self.phase != .recording) return error.EncoderBeginFailed;
        const pso = try self.ctx.pipelines.getOrCompileBundle(self.ctx.dev, bundle);
        errdefer self.phase = .failed;
        try callback(&self.enc, pso, self.scratch, args);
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

/// Pool-owned paged KV cache backing storage for one attention layer:
/// `key` and `value` have shape `[num_pages, page_size, kv_heads, head_dim]`, and `pool`
/// is the mandatory single owner of page allocation, slot ownership, generation, and pins.
pub const PagedKVCache = struct {
    key: Tensor,
    value: Tensor,
    pool: *PageTable,

    pub fn fromPool(kv_pool: *qs.ext.KvPool, layer_idx: usize) Error!PagedKVCache {
        return .{
            .key = try kv_pool.kTensor(layer_idx),
            .value = try kv_pool.vTensor(layer_idx),
            .pool = &kv_pool.pages,
        };
    }

    pub fn validate(self: PagedKVCache) Error!void {
        try same(self.key, self.value);
        if (self.key.dtype != .bfloat16) return error.InvalidDType;
        if (self.key.ndim != 4) return error.InvalidShape;
        const num_pages: u32 = std.math.cast(u32, self.key.shape[0]) orelse return error.InvalidShape;
        const page_size: u32 = std.math.cast(u32, self.key.shape[1]) orelse return error.InvalidShape;
        const head_dim: u32 = std.math.cast(u32, self.key.shape[3]) orelse return error.InvalidShape;
        if (num_pages == 0 or page_size == 0 or head_dim == 0 or head_dim > 256) return error.InvalidShape;
        const total_slots = std.math.mul(u64, num_pages, page_size) catch return error.InvalidShape;
        if (total_slots > std.math.maxInt(i32)) return error.InvalidShape;
        if (self.key.mtl_buf == null or self.value.mtl_buf == null or overlap(self.key, self.value)) return error.InvalidShape;
        if (self.pool.num_pages != num_pages) return error.InvalidShape;
    }
};

/// Per-sequence view into a `PagedKVCache`.
/// Each `PageLease` in `pages` is validated against `cache.pool` (owner + generation + allocation).
pub const PagedSequence = struct {
    slot_id: u32,
    pages: []const PageLease,
    len: u32 = 0,
};

fn validatePagedSequences(cache: PagedKVCache, sequences: []const PagedSequence, require_nonempty_len: bool) Error!usize {
    if (sequences.len == 0) return error.InvalidShape;
    const num_pages: u32 = @intCast(cache.key.shape[0]);
    const page_size: u32 = @intCast(cache.key.shape[1]);

    // Zero-heap duplicate physical page check across the entire batch.
    var seen_small: [512]u64 = @splat(0);
    const use_bitset = num_pages <= seen_small.len * 64;
    var max_pages: usize = 0;

    for (sequences, 0..) |seq, b| {
        if (!qs.ext.kv_pool.isValidSlotId(seq.slot_id)) return error.InvalidShape;
        if (seq.pages.len == 0) return error.InvalidShape;
        const cap_u64 = std.math.mul(u64, seq.pages.len, page_size) catch return error.InvalidShape;
        if (seq.len > cap_u64) return error.InvalidShape;
        if (require_nonempty_len and seq.len == 0) return error.InvalidShape;
        if (seq.pages.len > max_pages) max_pages = seq.pages.len;

        for (seq.pages, 0..) |lease, pi| {
            try cache.pool.validateLease(lease, seq.slot_id);
            const pid = lease.page_id;
            if (use_bitset) {
                const word = pid >> 6;
                const mask: u64 = @as(u64, 1) << @intCast(pid & 63);
                if ((seen_small[word] & mask) != 0) return error.InvalidShape;
                seen_small[word] |= mask;
            } else {
                for (0..pi) |pj| {
                    if (seq.pages[pj].page_id == pid) return error.InvalidShape;
                }
                for (0..b) |prev_b| {
                    for (sequences[prev_b].pages) |other| {
                        if (other.page_id == pid) return error.InvalidShape;
                    }
                }
            }
        }
    }
    return max_pages;
}

/// Pure host validation for `Step.appendPagedKV` (safe to call headless without a GPU).
/// Enforces contiguous append: explicit `positions` for sequence `b` must be a bijection of
/// `[seq.len, seq.len + s_new)` (zero gaps, zero overwrites below `seq.len`).
pub fn validatePagedAppend(
    cache: PagedKVCache,
    sequences: []const PagedSequence,
    k: Tensor,
    v: Tensor,
    positions: ?[]const u32,
    out_next: []const PagedSequence,
) Error!void {
    try same(k, v);
    try cache.validate();
    _ = try validatePagedSequences(cache, sequences, false);
    if (out_next.len != sequences.len) return error.InvalidShape;
    if (k.ndim != 4 or k.shape[0] != @as(i32, @intCast(sequences.len))) return error.InvalidShape;
    if (k.shape[2] != cache.key.shape[2] or k.shape[3] != cache.key.shape[3]) return error.InvalidShape;
    for ([_]Tensor{ k, v }) |src| {
        if (overlap(src, cache.key) or overlap(src, cache.value)) return error.InvalidShape;
    }

    const s_new: u32 = std.math.cast(u32, k.shape[1]) orelse return error.InvalidShape;
    if (s_new == 0) return error.InvalidShape;
    const total_m = std.math.mul(usize, sequences.len, s_new) catch return error.InvalidShape;
    if (total_m > std.math.maxInt(i32)) return error.InvalidShape;
    const page_size: u32 = @intCast(cache.key.shape[1]);

    for (sequences) |seq| {
        const cap_u64 = std.math.mul(u64, seq.pages.len, page_size) catch return error.InvalidShape;
        const end_len = std.math.add(u64, seq.len, s_new) catch return error.InvalidShape;
        if (end_len > cap_u64 or end_len > std.math.maxInt(u32)) return error.InvalidShape;
    }

    if (positions) |ps| {
        if (ps.len != total_m) return error.InvalidShape;
        for (sequences, 0..) |seq, b| {
            const end_pos: u32 = seq.len + s_new;
            const row = ps[b * s_new ..][0..s_new];
            for (row, 0..) |pos, s| {
                // Must lie strictly inside [seq.len, seq.len + s_new) with no duplicates -> exact bijection.
                if (pos < seq.len or pos >= end_pos) return error.InvalidShape;
                for (0..s) |prev| {
                    if (row[prev] == pos) return error.InvalidShape;
                }
            }
        }
    }
}

fn populatePagedSlots(
    sequences: []const PagedSequence,
    page_size: u32,
    s_new: u32,
    positions: ?[]const u32,
    dst: []i32,
    out_next: []PagedSequence,
) void {
    for (sequences, 0..) |seq, b| {
        var next_seq = seq;
        for (0..s_new) |s| {
            const pos: u32 = if (positions) |ps| ps[b * s_new + s] else seq.len + @as(u32, @intCast(s));
            const phys_slot = seq.pages[pos / page_size].page_id * page_size + (pos % page_size);
            dst[b * s_new + s] = @intCast(phys_slot);
        }
        next_seq.len = seq.len + s_new;
        out_next[b] = next_seq;
    }
}

/// Pure host validation for `Step.pagedAttention` (returns `max_pages`; safe to call headless).
pub fn validatePagedAttention(
    q: Tensor,
    cache: PagedKVCache,
    sequences: []const PagedSequence,
    config: Attention,
) Error!usize {
    try dense(q);
    try cache.validate();
    if (q.dtype != .bfloat16) return error.InvalidDType;
    if (q.ndim != 4 or !std.math.isFinite(config.scale) or !std.math.isFinite(config.softcap) or config.softcap < 0) {
        return error.InvalidShape;
    }
    const max_pages = try validatePagedSequences(cache, sequences, true);
    if (q.shape[0] != @as(i32, @intCast(sequences.len))) return error.InvalidShape;
    const sq: u32 = std.math.cast(u32, q.shape[1]) orelse return error.InvalidShape;
    const hq: u32 = std.math.cast(u32, q.shape[2]) orelse return error.InvalidShape;
    const hkv: u32 = @intCast(cache.key.shape[2]);
    if (sq == 0 or hq == 0 or (hq % hkv) != 0 or q.shape[3] != cache.key.shape[3]) return error.InvalidShape;
    if (!config.causal and config.window_size > 0 and sq > 1) return error.InvalidShape;
    if (config.causal) {
        for (sequences) |seq| {
            if (sq > seq.len) return error.InvalidShape;
        }
    }
    return max_pages;
}
