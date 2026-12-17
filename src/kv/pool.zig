//! `quicksilver.kv.KvPool` — Single-Owner Ledger-Backed Paged & Contiguous KV Cache Pool.
//!
//! Borrows one `quicksilver.kv.Ledger`, binds it to one `Context` queue, owns the layer K/V
//! device buffers, and exposes the only KV encode path (always through `qs.llm.Step` + a live
//! `KvLease`). Raw KV tensors, flat views, manual `allocPage`/`freePage`, and public `unpin`
//! are permanently absent so KV memory is unreachable outside a bound lease.

const std = @import("std");
const types = @import("../types.zig");
const device = @import("../device.zig");
const buffer = @import("../buffer.zig");
const encoder = @import("../encoder.zig");
const ledger_mod = @import("ledger.zig");
const kernels = @import("kernels.zig");

const Allocator = std.mem.Allocator;
const Error = types.Error;
const DType = types.DType;
const Tensor = types.Tensor;
const Buffer = buffer.Buffer;
const Device = device.Device;
const Stream = device.Stream;
const PipelineCache = device.PipelineCache;
const Encoder = encoder.Encoder;
const Ledger = ledger_mod.Ledger;
const SeqHandle = ledger_mod.SeqHandle;
const LeaseId = ledger_mod.LeaseId;
const LeaseOutcome = ledger_mod.LeaseOutcome;
const BindItem = ledger_mod.BindItem;
const BindOptions = ledger_mod.BindOptions;
const RewindResult = ledger_mod.RewindResult;
const EndResult = ledger_mod.EndResult;

pub const KvError = types.Error || ledger_mod.Error;
pub const RopeConfig = kernels.RopeConfig;
pub const PagedAttnConfig = kernels.PagedAttnConfig;

pub const KvPoolConfig = struct {
    num_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    dtype: DType = .bfloat16,
};

/// Opaque handle returned by `Step.bindKv` and passed to `Step.pagedAppend`,
/// `Step.ropePagedAppend`, and `Step.pagedAttention`.
pub const KvLease = struct {
    lease_index: u32,
    lease_id: LeaseId,
    pool: *KvPool,
    step_token: usize,
    batch_size: u32,
    total_appends: u32,
    max_pages: u32,

    pub fn id(self: KvLease) LeaseId {
        return self.lease_id;
    }

    pub fn batchSize(self: KvLease) u32 {
        return self.batch_size;
    }

    pub fn totalAppends(self: KvLease) u32 {
        return self.total_appends;
    }

    pub fn maxPages(self: KvLease) u32 {
        return self.max_pages;
    }
};

/// Lease-owned GPU table storage held privately inside `qs.llm.Step` until Step completion.
pub const BoundLeaseRecord = struct {
    pool: *KvPool,
    lease_id: LeaseId,
    table_buf: Buffer,
    block_tables: Tensor,
    seq_lens: Tensor,
    slot_mapping: ?Tensor,
    positions: ?Tensor,
    batch_size: u32,
    total_appends: u32,
    max_pages: u32,
    completed: bool = false,

    pub fn completeAndRelease(self: *BoundLeaseRecord, outcome: LeaseOutcome) void {
        if (self.completed) return;
        self.completed = true;
        if (self.pool.ledger.complete(self.lease_id, outcome)) |_| {} else |_| {}
        self.table_buf.deinit();
    }
};

fn align256(n: usize) usize {
    return std.mem.alignForward(usize, n, 256);
}

fn queueIdOf(stream: Stream) u64 {
    return @intFromPtr(stream.raw);
}

fn overlapsBuffer(t: Tensor, buf: Buffer) bool {
    return t.mtl_buf != null and t.mtl_buf.? == buf.raw;
}

pub const KvPool = struct {
    allocator: Allocator,
    dev: Device,
    queue_id: u64,
    ledger: *Ledger,
    cfg: KvPoolConfig,
    num_pages: u32,
    page_size: u32,
    k_bufs: []Buffer,
    v_bufs: []Buffer,
    closed: bool = false,

    /// Initializes a queue-bound KV pool borrowing `ledger` (single source of truth for pages,
    /// handles, lengths, pins, and contiguous vs paged mode).
    pub fn init(
        allocator: Allocator,
        dev: Device,
        queue: Stream,
        ledger: *Ledger,
        cfg: KvPoolConfig,
    ) KvError!KvPool {
        if (cfg.num_layers == 0 or cfg.num_kv_heads == 0 or cfg.head_dim == 0) {
            return Error.InvalidShape;
        }
        if (cfg.dtype != .bfloat16) return Error.InvalidDType;

        const lcfg = ledger.config();
        const num_pages = lcfg.num_pages;
        const page_size = lcfg.page_size;
        if (num_pages == 0 or page_size == 0) return Error.InvalidShape;

        const total_slots_u64 = std.math.mul(u64, num_pages, page_size) catch return Error.InvalidShape;
        if (total_slots_u64 > std.math.maxInt(i32) or
            num_pages > std.math.maxInt(i32) or
            page_size > std.math.maxInt(i32) or
            cfg.num_kv_heads > std.math.maxInt(i32) or
            cfg.head_dim > std.math.maxInt(i32))
        {
            return Error.InvalidShape;
        }

        const qid = queueIdOf(queue);
        try ledger.bindQueue(qid);

        const elems_per_slot = std.math.mul(usize, cfg.num_kv_heads, cfg.head_dim) catch return Error.InvalidShape;
        const elems_per_layer = std.math.mul(usize, @intCast(total_slots_u64), elems_per_slot) catch return Error.InvalidShape;
        const bytes_per_layer = std.math.mul(usize, elems_per_layer, cfg.dtype.byteSize()) catch return Error.InvalidShape;

        const k_bufs = allocator.alloc(Buffer, cfg.num_layers) catch return Error.OutOfMemory;
        errdefer allocator.free(k_bufs);
        const v_bufs = allocator.alloc(Buffer, cfg.num_layers) catch return Error.OutOfMemory;
        errdefer allocator.free(v_bufs);

        var allocated: usize = 0;
        errdefer for (0..allocated) |i| {
            k_bufs[i].deinit();
            v_bufs[i].deinit();
        };
        for (0..cfg.num_layers) |i| {
            k_bufs[i] = try Buffer.alloc(dev, bytes_per_layer);
            v_bufs[i] = Buffer.alloc(dev, bytes_per_layer) catch |err| {
                k_bufs[i].deinit();
                return err;
            };
            allocated = i + 1;
        }

        return .{
            .allocator = allocator,
            .dev = dev,
            .queue_id = qid,
            .ledger = ledger,
            .cfg = cfg,
            .num_pages = num_pages,
            .page_size = page_size,
            .k_bufs = k_bufs,
            .v_bufs = v_bufs,
            .closed = false,
        };
    }

    /// Closes the pool and releases GPU K/V buffers. Refuses with `ActiveLease` while any
    /// lease remains active on the underlying ledger (`P08`).
    pub fn close(self: *KvPool) KvError!void {
        if (self.closed) return;
        try self.ledger.close();
        for (self.k_bufs) |*b| b.deinit();
        for (self.v_bufs) |*b| b.deinit();
        self.closed = true;
    }

    /// Releases host buffer metadata. If `close()` was not yet called and no active leases exist,
    /// also releases GPU K/V buffers; if leases are still active (e.g. a leaked Step), GPU buffers
    /// remain unfreed to fail safe.
    pub fn deinit(self: *KvPool) void {
        if (!self.closed) {
            if (self.ledger.activeLeaseCount() == 0) {
                for (self.k_bufs) |*b| b.deinit();
                for (self.v_bufs) |*b| b.deinit();
                self.closed = true;
            }
        }
        self.allocator.free(self.k_bufs);
        self.allocator.free(self.v_bufs);
    }

    pub fn open(self: *KvPool) KvError!SeqHandle {
        if (self.closed) return ledger_mod.Error.InvalidState;
        return self.ledger.open();
    }

    pub fn rewind(self: *KvPool, handle: SeqHandle, target_len: u32) KvError!RewindResult {
        if (self.closed) return ledger_mod.Error.InvalidState;
        return self.ledger.rewind(handle, target_len);
    }

    pub fn attachPrefix(
        self: *KvPool,
        handle: SeqHandle,
        page_ids: []const u32,
        request_tokens: []const i32,
    ) KvError!u32 {
        if (self.closed) return ledger_mod.Error.InvalidState;
        return self.ledger.attachPrefix(handle, page_ids, request_tokens);
    }

    pub fn retainCommittedPages(
        self: *KvPool,
        handle: SeqHandle,
        max_tokens: u32,
        out_pages: []u32,
    ) KvError!u32 {
        if (self.closed) return ledger_mod.Error.InvalidState;
        return self.ledger.retainCommittedPages(handle, max_tokens, out_pages);
    }

    pub fn retainRadixPage(self: *KvPool, page_id: u32) KvError!void {
        if (self.closed) return ledger_mod.Error.InvalidState;
        return self.ledger.retainRadixPage(page_id);
    }

    pub fn releaseRadixPage(self: *KvPool, page_id: u32) KvError!void {
        if (self.closed) return ledger_mod.Error.InvalidState;
        return self.ledger.releaseRadixPage(page_id);
    }

    pub fn end(self: *KvPool, handle: SeqHandle, keep_len: u32, out_donated_pages: ?[]u32) KvError!EndResult {
        if (self.closed) return ledger_mod.Error.InvalidState;
        return self.ledger.end(handle, keep_len, out_donated_pages);
    }

    pub fn seqLen(self: *const KvPool, handle: SeqHandle) ledger_mod.Error!u32 {
        return self.ledger.seqLen(handle);
    }

    pub fn numLayers(self: *const KvPool) u32 {
        return self.cfg.num_layers;
    }

    pub fn numKvHeads(self: *const KvPool) u32 {
        return self.cfg.num_kv_heads;
    }

    pub fn headDim(self: *const KvPool) u32 {
        return self.cfg.head_dim;
    }

    pub fn pageSize(self: *const KvPool) u32 {
        return self.page_size;
    }

    pub fn numPages(self: *const KvPool) u32 {
        return self.num_pages;
    }

    pub fn isContiguousMode(self: *const KvPool) bool {
        return self.ledger.config().contiguous_mode;
    }

    // ── Private Layer Tensor Helpers (never exposed publicly) ────────────────

    fn layer4dTensor(self: *const KvPool, buf: Buffer) Error!Tensor {
        return buf.asTensor(&.{
            @intCast(self.num_pages),
            @intCast(self.page_size),
            @intCast(self.cfg.num_kv_heads),
            @intCast(self.cfg.head_dim),
        }, self.cfg.dtype);
    }

    fn layerFlatTensor(self: *const KvPool, buf: Buffer) Error!Tensor {
        return buf.asTensor(&.{
            @intCast(@as(u64, self.num_pages) * @as(u64, self.page_size)),
            @intCast(self.cfg.num_kv_heads),
            @intCast(self.cfg.head_dim),
        }, self.cfg.dtype);
    }

    // ── Internal Step Integration Hooks (called by `qs.llm.Step`) ────────────

    /// Phase 1 of `Step.bindKv`: validates queue/handles, binds in the ledger, allocates and
    /// populates dedicated lease-owned GPU table memory (`S09`). Encodes nothing; rolls back
    /// completely on any error.
    pub fn bindPhase1(
        self: *KvPool,
        step_dev: Device,
        step_queue: Stream,
        items: []const BindItem,
        opts: BindOptions,
    ) KvError!BoundLeaseRecord {
        if (self.closed) return ledger_mod.Error.InvalidState;
        if (step_dev.vt != self.dev.vt) return Error.UnsupportedOperation;
        const step_qid = queueIdOf(step_queue);
        if (step_qid != self.queue_id) return ledger_mod.Error.WrongQueue;

        const lease_id = try self.ledger.bind(step_qid, items, opts);
        errdefer {
            if (self.ledger.complete(lease_id, .cancelled)) |_| {} else |_| {}
        }

        const view = self.ledger.leaseView(lease_id) orelse return ledger_mod.Error.InvalidLease;
        const B: usize = view.entries.len;
        const max_pages: usize = @max(@as(usize, view.max_pages), 1);
        const total_appends: usize = view.slot_mapping.len;

        const bt_off: usize = 0;
        const bt_bytes: usize = B * max_pages * @sizeOf(i32);
        const sl_off: usize = align256(bt_off + @max(bt_bytes, 4));
        const sl_bytes: usize = B * @sizeOf(i32);
        const sm_off: usize = align256(sl_off + @max(sl_bytes, 4));
        const sm_bytes: usize = total_appends * @sizeOf(i32);
        const pos_off: usize = align256(sm_off + @max(sm_bytes, 4));
        const pos_bytes: usize = total_appends * @sizeOf(i32);
        const total_bytes: usize = align256(pos_off + @max(pos_bytes, 4));

        var table_buf = try Buffer.alloc(self.dev, total_bytes);
        errdefer table_buf.deinit();

        // Populate lease-owned table buffer (block_tables, seq_lens, slot_mapping, positions).
        if (table_buf.ptr) |base_ptr| {
            const bt_dst: [*]i32 = @ptrCast(@alignCast(base_ptr + bt_off));
            if (view.block_tables.len > 0) {
                @memcpy(bt_dst[0..view.block_tables.len], view.block_tables);
            } else {
                @memset(bt_dst[0 .. B * max_pages], -1);
            }

            const sl_dst: [*]i32 = @ptrCast(@alignCast(base_ptr + sl_off));
            @memcpy(sl_dst[0..B], view.seq_lens);

            if (total_appends > 0) {
                const sm_dst: [*]i32 = @ptrCast(@alignCast(base_ptr + sm_off));
                @memcpy(sm_dst[0..total_appends], view.slot_mapping);

                const pos_dst: [*]i32 = @ptrCast(@alignCast(base_ptr + pos_off));
                var cursor: usize = 0;
                for (view.entries) |ent| {
                    for (0..ent.append) |t| {
                        pos_dst[cursor] = @intCast(ent.start_pos + @as(u32, @intCast(t)));
                        cursor += 1;
                    }
                }
                std.debug.assert(cursor == total_appends);
            }
        } else {
            // Discrete VRAM or mock backend without mapped host pointer: upload via stream H2D.
            if (view.block_tables.len > 0) {
                try table_buf.copyFromHost(step_queue, bt_off, std.mem.sliceAsBytes(view.block_tables));
            } else {
                const pad = self.allocator.alloc(i32, B * max_pages) catch return Error.OutOfMemory;
                defer self.allocator.free(pad);
                @memset(pad, -1);
                try table_buf.copyFromHost(step_queue, bt_off, std.mem.sliceAsBytes(pad));
            }
            try table_buf.copyFromHost(step_queue, sl_off, std.mem.sliceAsBytes(view.seq_lens));
            if (total_appends > 0) {
                try table_buf.copyFromHost(step_queue, sm_off, std.mem.sliceAsBytes(view.slot_mapping));
                const pos_stage = self.allocator.alloc(i32, total_appends) catch return Error.OutOfMemory;
                defer self.allocator.free(pos_stage);
                var cursor: usize = 0;
                for (view.entries) |ent| {
                    for (0..ent.append) |t| {
                        pos_stage[cursor] = @intCast(ent.start_pos + @as(u32, @intCast(t)));
                        cursor += 1;
                    }
                }
                std.debug.assert(cursor == total_appends);
                try table_buf.copyFromHost(step_queue, pos_off, std.mem.sliceAsBytes(pos_stage));
            }
        }

        const bt_host: ?[*]u8 = if (table_buf.ptr) |p| p + bt_off else null;
        const sl_host: ?[*]u8 = if (table_buf.ptr) |p| p + sl_off else null;
        const sm_host: ?[*]u8 = if (table_buf.ptr) |p| p + sm_off else null;
        const pos_host: ?[*]u8 = if (table_buf.ptr) |p| p + pos_off else null;

        const bt_tensor = try Tensor.initContiguous(
            table_buf.raw,
            bt_off,
            bt_host,
            &.{ @intCast(B), @intCast(max_pages) },
            .int32,
        );
        const sl_tensor = try Tensor.initContiguous(
            table_buf.raw,
            sl_off,
            sl_host,
            &.{@intCast(B)},
            .int32,
        );
        const sm_tensor: ?Tensor = if (total_appends > 0)
            try Tensor.initContiguous(table_buf.raw, sm_off, sm_host, &.{@intCast(total_appends)}, .int32)
        else
            null;
        const pos_tensor: ?Tensor = if (total_appends > 0)
            try Tensor.initContiguous(table_buf.raw, pos_off, pos_host, &.{@intCast(total_appends)}, .int32)
        else
            null;

        return .{
            .pool = self,
            .lease_id = lease_id,
            .table_buf = table_buf,
            .block_tables = bt_tensor,
            .seq_lens = sl_tensor,
            .slot_mapping = sm_tensor,
            .positions = pos_tensor,
            .batch_size = @intCast(B),
            .total_appends = @intCast(total_appends),
            .max_pages = @intCast(max_pages),
        };
    }

    /// Phase 2 of `Step.bindKv`: encodes copy-on-write prefix copies across all layers and inserts
    /// a memory barrier so subsequent appends in the same command buffer observe copied prefixes.
    pub fn encodePhase2Cow(
        self: *KvPool,
        pipelines: *PipelineCache,
        enc: *Encoder,
        rec: *const BoundLeaseRecord,
    ) KvError!void {
        const view = self.ledger.leaseView(rec.lease_id) orelse return ledger_mod.Error.InvalidLease;
        if (view.cow_copies.len == 0) return;

        for (view.cow_copies) |cow| {
            if (cow.copy_tokens == 0) continue;
            for (0..self.cfg.num_layers) |layer| {
                const k_t = try self.layer4dTensor(self.k_bufs[layer]);
                const v_t = try self.layer4dTensor(self.v_bufs[layer]);
                try kernels.copyPageBf16(
                    self.dev,
                    pipelines,
                    enc,
                    k_t,
                    v_t,
                    cow.src_page,
                    cow.dst_page,
                    cow.copy_tokens,
                    self.page_size,
                    self.cfg.num_kv_heads,
                    self.cfg.head_dim,
                    self.num_pages,
                );
            }
        }
        enc.memoryBarrierBuffers();
    }

    pub fn encodePagedAppend(
        self: *KvPool,
        pipelines: *PipelineCache,
        enc: *Encoder,
        rec: *const BoundLeaseRecord,
        layer: u32,
        k_in: Tensor,
        v_in: Tensor,
    ) KvError!void {
        if (self.closed) return ledger_mod.Error.InvalidState;
        if (layer >= self.cfg.num_layers) return Error.InvalidShape;
        const slot_mapping = rec.slot_mapping orelse return Error.InvalidShape;
        if (overlapsBuffer(k_in, self.k_bufs[layer]) or overlapsBuffer(k_in, self.v_bufs[layer]) or
            overlapsBuffer(v_in, self.k_bufs[layer]) or overlapsBuffer(v_in, self.v_bufs[layer]))
        {
            return Error.InvalidShape;
        }
        const k_flat = try self.layerFlatTensor(self.k_bufs[layer]);
        const v_flat = try self.layerFlatTensor(self.v_bufs[layer]);
        try kernels.pagedKvAppendBf16(
            self.dev,
            pipelines,
            enc,
            k_in,
            v_in,
            slot_mapping,
            k_flat,
            v_flat,
            self.cfg.num_kv_heads,
            self.cfg.head_dim,
        );
        enc.memoryBarrierBuffers();
    }

    pub fn encodeRopePagedAppend(
        self: *KvPool,
        pipelines: *PipelineCache,
        enc: *Encoder,
        rec: *const BoundLeaseRecord,
        layer: u32,
        qkv: Tensor,
        q_norm_w: ?Tensor,
        k_norm_w: ?Tensor,
        positions_override: ?Tensor,
        q_out: Tensor,
        cfg: RopeConfig,
    ) KvError!void {
        if (self.closed) return ledger_mod.Error.InvalidState;
        if (layer >= self.cfg.num_layers) return Error.InvalidShape;
        if (cfg.hkv != self.cfg.num_kv_heads or cfg.head_dim != self.cfg.head_dim) return Error.InvalidShape;
        const slot_mapping = rec.slot_mapping orelse return Error.InvalidShape;
        const positions = positions_override orelse (rec.positions orelse return Error.InvalidShape);
        if (positions.dtype != .int32 or positions.elemCount() != rec.total_appends) return Error.InvalidShape;
        if (overlapsBuffer(qkv, self.k_bufs[layer]) or overlapsBuffer(qkv, self.v_bufs[layer]) or
            overlapsBuffer(q_out, self.k_bufs[layer]) or overlapsBuffer(q_out, self.v_bufs[layer]))
        {
            return Error.InvalidShape;
        }

        const k_flat = try self.layerFlatTensor(self.k_bufs[layer]);
        const v_flat = try self.layerFlatTensor(self.v_bufs[layer]);
        try kernels.ropePagedKvAppend(
            self.dev,
            pipelines,
            enc,
            qkv,
            q_norm_w,
            k_norm_w,
            positions,
            slot_mapping,
            q_out,
            k_flat,
            v_flat,
            cfg,
        );
        enc.memoryBarrierBuffers();
    }

    pub fn encodePagedAttention(
        self: *KvPool,
        pipelines: *PipelineCache,
        enc: *Encoder,
        rec: *const BoundLeaseRecord,
        layer: u32,
        q: Tensor,
        out: Tensor,
        cfg_in: PagedAttnConfig,
    ) KvError!void {
        if (self.closed) return ledger_mod.Error.InvalidState;
        if (layer >= self.cfg.num_layers) return Error.InvalidShape;
        if (q.ndim != 4 or q.shape[0] != @as(i32, @intCast(rec.batch_size))) return Error.InvalidShape;
        if (q.shape[3] != @as(i32, @intCast(self.cfg.head_dim))) return Error.InvalidShape;
        if (cfg_in.page_size != 0 and cfg_in.page_size != self.page_size) return Error.InvalidShape;

        var cfg = cfg_in;
        cfg.page_size = self.page_size;

        const k_4d = try self.layer4dTensor(self.k_bufs[layer]);
        const v_4d = try self.layer4dTensor(self.v_bufs[layer]);
        try kernels.pagedGqaAttention(
            self.dev,
            pipelines,
            enc,
            q,
            k_4d,
            v_4d,
            rec.block_tables,
            rec.seq_lens,
            out,
            cfg,
        );
    }
};
