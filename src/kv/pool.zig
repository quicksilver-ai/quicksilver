//! `quicksilver.kv.KvPool` — Single-Owner Sealed Ledger-Backed Paged & Contiguous KV Cache Pool.
//!
//! Borrows one `quicksilver.kv.Ledger`, binds it to one `Context` queue, owns the layer K/V
//! device buffers privately behind an opaque handle (`PoolImpl`), and exposes the only KV encode
//! path through `qs.llm.Step` + a live `KvLease`.
//!
//! All KV buffers (`k_bufs`/`v_bufs`), lease table buffers (`LeaseImpl`), and internal encode/
//! complete hooks (`step_internal`) are unreachable from `qs.kv` or `qs.kv.KvPool`: callers
//! outside `src/kv/pool.zig` and `src/llm.zig` can neither view whole-pool KV buffers nor
//! construct/complete leases directly.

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

const OpaquePool = opaque {};

/// File-private backing state of `KvPool`. Unreachable outside `src/kv/pool.zig`.
const PoolImpl = struct {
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

    fn asOpaque(self: *PoolImpl) *OpaquePool {
        return @ptrCast(self);
    }

    fn fromOpaque(ptr: *OpaquePool) *PoolImpl {
        return @ptrCast(@alignCast(ptr));
    }

    fn fromOpaqueConst(ptr: *const OpaquePool) *const PoolImpl {
        return @ptrCast(@alignCast(ptr));
    }

    fn layer4dTensor(self: *const PoolImpl, buf: Buffer) Error!Tensor {
        return buf.asTensor(&.{
            @intCast(self.num_pages),
            @intCast(self.page_size),
            @intCast(self.cfg.num_kv_heads),
            @intCast(self.cfg.head_dim),
        }, self.cfg.dtype);
    }

    fn layerFlatTensor(self: *const PoolImpl, buf: Buffer) Error!Tensor {
        return buf.asTensor(&.{
            @intCast(@as(u64, self.num_pages) * @as(u64, self.page_size)),
            @intCast(self.cfg.num_kv_heads),
            @intCast(self.cfg.head_dim),
        }, self.cfg.dtype);
    }
};

/// Opaque handle returned by `Step.bindKv` and passed to `Step.pagedAppend`,
/// `Step.ropePagedAppend`, and `Step.pagedAttention`.
pub const KvLease = struct {
    lease_index: u32,
    lease_id: LeaseId,
    pool_opaque: *OpaquePool,
    step_token: u64,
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

/// Sealed handle to a lease record owned privately by `qs.llm.Step`.
/// Not re-exported by `qs.kv`, `qs.llm`, or `qs`.
pub const OpaqueLease = opaque {};

/// File-private lease-owned GPU table storage held by `qs.llm.Step` until Step completion.
const LeaseImpl = struct {
    pool: *PoolImpl,
    lease_id: LeaseId,
    table_buf: Buffer,
    /// Host-staged table bytes when `table_buf.ptr == null` (discrete VRAM / mock backend);
    /// uploaded to `table_buf` during Phase 2 so Phase 1 issues zero GPU stream operations.
    host_table_bytes: ?[]u8 = null,
    block_tables: Tensor,
    seq_lens: Tensor,
    slot_mapping: ?Tensor,
    positions: ?Tensor,
    batch_size: u32,
    total_appends: u32,
    max_pages: u32,
    completed: bool = false,

    fn asOpaque(self: *LeaseImpl) *OpaqueLease {
        return @ptrCast(self);
    }

    fn fromOpaque(ptr: *OpaqueLease) *LeaseImpl {
        return @ptrCast(@alignCast(ptr));
    }

    fn fromOpaqueConst(ptr: *const OpaqueLease) *const LeaseImpl {
        return @ptrCast(@alignCast(ptr));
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

/// Sealed single-owner KV cache pool. Backing K/V buffers and ledger handles live behind
/// a file-private opaque pointer (`PoolImpl`) so whole-pool views cannot escape a Step lease.
pub const KvPool = struct {
    _opaque: *OpaquePool,

    fn impl(self: *KvPool) *PoolImpl {
        return PoolImpl.fromOpaque(self._opaque);
    }

    fn implConst(self: *const KvPool) *const PoolImpl {
        return PoolImpl.fromOpaqueConst(self._opaque);
    }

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

        const state = allocator.create(PoolImpl) catch return Error.OutOfMemory;
        errdefer allocator.destroy(state);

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

        state.* = .{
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
        return .{ ._opaque = state.asOpaque() };
    }

    /// Closes the pool and releases GPU K/V buffers. Refuses with `ActiveLease` while any
    /// lease remains active on the underlying ledger (`P08`).
    pub fn close(self: *KvPool) KvError!void {
        const p = self.impl();
        if (p.closed) return;
        try p.ledger.close();
        for (p.k_bufs) |*b| b.deinit();
        for (p.v_bufs) |*b| b.deinit();
        p.closed = true;
    }

    /// Releases host buffer metadata. If `close()` was not yet called and no active leases exist,
    /// also releases GPU K/V buffers; if leases are still active (e.g. a leaked Step), GPU buffers
    /// remain unfreed to fail safe.
    pub fn deinit(self: *KvPool) void {
        const p = self.impl();
        const allocator = p.allocator;
        if (!p.closed) {
            if (p.ledger.activeLeaseCount() == 0) {
                for (p.k_bufs) |*b| b.deinit();
                for (p.v_bufs) |*b| b.deinit();
                p.closed = true;
            }
        }
        allocator.free(p.k_bufs);
        allocator.free(p.v_bufs);
        allocator.destroy(p);
    }

    pub fn open(self: *KvPool) KvError!SeqHandle {
        const p = self.impl();
        if (p.closed) return ledger_mod.Error.InvalidState;
        return p.ledger.open();
    }

    pub fn rewind(self: *KvPool, handle: SeqHandle, target_len: u32) KvError!RewindResult {
        const p = self.impl();
        if (p.closed) return ledger_mod.Error.InvalidState;
        return p.ledger.rewind(handle, target_len);
    }

    pub fn attachPrefix(
        self: *KvPool,
        handle: SeqHandle,
        page_ids: []const u32,
        request_tokens: []const i32,
    ) KvError!u32 {
        const p = self.impl();
        if (p.closed) return ledger_mod.Error.InvalidState;
        return p.ledger.attachPrefix(handle, page_ids, request_tokens);
    }

    pub fn retainCommittedPages(
        self: *KvPool,
        handle: SeqHandle,
        max_tokens: u32,
        out_pages: []u32,
    ) KvError!u32 {
        const p = self.impl();
        if (p.closed) return ledger_mod.Error.InvalidState;
        return p.ledger.retainCommittedPages(handle, max_tokens, out_pages);
    }

    pub fn retainRadixPage(self: *KvPool, page_id: u32) KvError!void {
        const p = self.impl();
        if (p.closed) return ledger_mod.Error.InvalidState;
        return p.ledger.retainRadixPage(page_id);
    }

    pub fn releaseRadixPage(self: *KvPool, page_id: u32) KvError!void {
        const p = self.impl();
        if (p.closed) return ledger_mod.Error.InvalidState;
        return p.ledger.releaseRadixPage(page_id);
    }

    pub fn end(self: *KvPool, handle: SeqHandle, keep_len: u32, out_donated_pages: ?[]u32) KvError!EndResult {
        const p = self.impl();
        if (p.closed) return ledger_mod.Error.InvalidState;
        return p.ledger.end(handle, keep_len, out_donated_pages);
    }

    pub fn seqLen(self: *const KvPool, handle: SeqHandle) ledger_mod.Error!u32 {
        return self.implConst().ledger.seqLen(handle);
    }

    pub fn numLayers(self: *const KvPool) u32 {
        return self.implConst().cfg.num_layers;
    }

    pub fn numKvHeads(self: *const KvPool) u32 {
        return self.implConst().cfg.num_kv_heads;
    }

    pub fn headDim(self: *const KvPool) u32 {
        return self.implConst().cfg.head_dim;
    }

    pub fn pageSize(self: *const KvPool) u32 {
        return self.implConst().page_size;
    }

    pub fn numPages(self: *const KvPool) u32 {
        return self.implConst().num_pages;
    }

    pub fn isContiguousMode(self: *const KvPool) bool {
        return self.implConst().ledger.config().contiguous_mode;
    }
};

/// Package-private Step integration namespace (ONLY imported directly by `src/llm.zig`;
/// never re-exported by `qs.kv`, `qs.llm`, or `qs`).
pub const step_internal = struct {
    pub const LeaseMeta = struct {
        lease_id: LeaseId,
        pool_opaque: *OpaquePool,
        batch_size: u32,
        total_appends: u32,
        max_pages: u32,
        completed: bool,
    };

    pub fn leaseMeta(rec_opaque: *const OpaqueLease) LeaseMeta {
        const rec = LeaseImpl.fromOpaqueConst(rec_opaque);
        return .{
            .lease_id = rec.lease_id,
            .pool_opaque = rec.pool.asOpaque(),
            .batch_size = rec.batch_size,
            .total_appends = rec.total_appends,
            .max_pages = rec.max_pages,
            .completed = rec.completed,
        };
    }

    fn populateTableBuffer(
        dst_bytes: []u8,
        view: ledger_mod.LeaseView,
        B: usize,
        max_pages: usize,
        total_appends: usize,
        bt_off: usize,
        sl_off: usize,
        sm_off: usize,
        pos_off: usize,
    ) void {
        const bt_dst: [*]i32 = @ptrCast(@alignCast(dst_bytes.ptr + bt_off));
        if (view.block_tables.len > 0) {
            @memcpy(bt_dst[0..view.block_tables.len], view.block_tables);
        } else {
            @memset(bt_dst[0 .. B * max_pages], -1);
        }

        const sl_dst: [*]i32 = @ptrCast(@alignCast(dst_bytes.ptr + sl_off));
        @memcpy(sl_dst[0..B], view.seq_lens);

        if (total_appends > 0) {
            const sm_dst: [*]i32 = @ptrCast(@alignCast(dst_bytes.ptr + sm_off));
            @memcpy(sm_dst[0..total_appends], view.slot_mapping);

            const pos_dst: [*]i32 = @ptrCast(@alignCast(dst_bytes.ptr + pos_off));
            var cursor: usize = 0;
            for (view.entries) |ent| {
                for (0..ent.append) |t| {
                    pos_dst[cursor] = @intCast(ent.start_pos + @as(u32, @intCast(t)));
                    cursor += 1;
                }
            }
            std.debug.assert(cursor == total_appends);
        }
    }

    /// Phase 1 of `Step.bindKv`: validates queue/handles, binds in the ledger, allocates and
    /// prepares dedicated lease-owned GPU table memory (`S09`) with ZERO GPU stream work or
    /// encoding (non-host-mapped buffers stage on CPU for Phase 2 upload). Rolls back completely
    /// on any error.
    pub fn bindPhase1(
        pool: *KvPool,
        step_dev: Device,
        step_queue: Stream,
        items: []const BindItem,
        opts: BindOptions,
    ) KvError!*OpaqueLease {
        const p = pool.impl();
        if (p.closed) return ledger_mod.Error.InvalidState;
        if (step_dev.vt != p.dev.vt) return Error.UnsupportedOperation;
        const step_qid = queueIdOf(step_queue);
        if (step_qid != p.queue_id) return ledger_mod.Error.WrongQueue;

        const lease_id = try p.ledger.bind(step_qid, items, opts);
        errdefer {
            if (p.ledger.complete(lease_id, .cancelled)) |_| {} else |_| {}
        }

        const view = p.ledger.leaseView(lease_id) orelse return ledger_mod.Error.InvalidLease;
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

        var table_buf = try Buffer.alloc(p.dev, total_bytes);
        errdefer table_buf.deinit();

        var host_stage: ?[]u8 = null;
        errdefer if (host_stage) |hs| p.allocator.free(hs);

        if (table_buf.ptr) |base_ptr| {
            populateTableBuffer(
                base_ptr[0..total_bytes],
                view,
                B,
                max_pages,
                total_appends,
                bt_off,
                sl_off,
                sm_off,
                pos_off,
            );
        } else {
            // Discrete VRAM / mock backend: stage bytes on host during Phase 1 (zero GPU work)
            // and upload via `copyFromHost` in Phase 2.
            const stage = p.allocator.alloc(u8, total_bytes) catch return Error.OutOfMemory;
            @memset(stage, 0);
            populateTableBuffer(stage, view, B, max_pages, total_appends, bt_off, sl_off, sm_off, pos_off);
            host_stage = stage;
        }

        const bt_host: ?[*]u8 = if (table_buf.ptr) |ptr| ptr + bt_off else null;
        const sl_host: ?[*]u8 = if (table_buf.ptr) |ptr| ptr + sl_off else null;
        const sm_host: ?[*]u8 = if (table_buf.ptr) |ptr| ptr + sm_off else null;
        const pos_host: ?[*]u8 = if (table_buf.ptr) |ptr| ptr + pos_off else null;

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

        const rec = p.allocator.create(LeaseImpl) catch return Error.OutOfMemory;
        rec.* = .{
            .pool = p,
            .lease_id = lease_id,
            .table_buf = table_buf,
            .host_table_bytes = host_stage,
            .block_tables = bt_tensor,
            .seq_lens = sl_tensor,
            .slot_mapping = sm_tensor,
            .positions = pos_tensor,
            .batch_size = @intCast(B),
            .total_appends = @intCast(total_appends),
            .max_pages = @intCast(max_pages),
            .completed = false,
        };
        return rec.asOpaque();
    }

    /// Phase 2 of `Step.bindKv`: uploads staged table bytes on non-host-mapped backends and
    /// encodes copy-on-write prefix copies across all layers with a memory barrier.
    pub fn encodePhase2(
        rec_opaque: *OpaqueLease,
        step_queue: Stream,
        pipelines: *PipelineCache,
        enc: *Encoder,
    ) KvError!void {
        const rec = LeaseImpl.fromOpaque(rec_opaque);
        const p = rec.pool;
        if (p.closed) return ledger_mod.Error.InvalidState;

        if (rec.host_table_bytes) |stage| {
            try rec.table_buf.copyFromHost(step_queue, 0, stage);
            p.allocator.free(stage);
            rec.host_table_bytes = null;
        }

        const view = p.ledger.leaseView(rec.lease_id) orelse return ledger_mod.Error.InvalidLease;
        if (view.cow_copies.len == 0) return;

        for (view.cow_copies) |cow| {
            if (cow.copy_tokens == 0) continue;
            for (0..p.cfg.num_layers) |layer| {
                const k_t = try p.layer4dTensor(p.k_bufs[layer]);
                const v_t = try p.layer4dTensor(p.v_bufs[layer]);
                try kernels.copyPageBf16(
                    p.dev,
                    pipelines,
                    enc,
                    k_t,
                    v_t,
                    cow.src_page,
                    cow.dst_page,
                    cow.copy_tokens,
                    p.page_size,
                    p.cfg.num_kv_heads,
                    p.cfg.head_dim,
                    p.num_pages,
                );
            }
        }
        enc.memoryBarrierBuffers();
    }

    /// Completes the lease in `Ledger`, frees `table_buf`, and destroys the `LeaseImpl` record.
    /// Sole owner: `qs.llm.Step.wait` and `qs.llm.Step.deinit`.
    pub fn completeAndDestroy(rec_opaque: *OpaqueLease, outcome: LeaseOutcome) void {
        const rec = LeaseImpl.fromOpaque(rec_opaque);
        const allocator = rec.pool.allocator;
        if (!rec.completed) {
            rec.completed = true;
            if (rec.pool.ledger.complete(rec.lease_id, outcome)) |_| {} else |_| {}
            if (rec.host_table_bytes) |stage| {
                allocator.free(stage);
                rec.host_table_bytes = null;
            }
            rec.table_buf.deinit();
        }
        allocator.destroy(rec);
    }

    /// Fail-safe teardown when a submitted Step could not query its command buffer: frees ONLY
    /// the host wrapper struct while keeping the ledger lease pinned and GPU `table_buf` alive.
    pub fn abandonKeepPins(rec_opaque: *OpaqueLease) void {
        const rec = LeaseImpl.fromOpaque(rec_opaque);
        const allocator = rec.pool.allocator;
        if (rec.host_table_bytes) |stage| {
            allocator.free(stage);
            rec.host_table_bytes = null;
        }
        allocator.destroy(rec);
    }

    pub fn encodePagedAppend(
        rec_opaque: *const OpaqueLease,
        pipelines: *PipelineCache,
        enc: *Encoder,
        layer: u32,
        k_in: Tensor,
        v_in: Tensor,
    ) KvError!void {
        const rec = LeaseImpl.fromOpaqueConst(rec_opaque);
        const p = rec.pool;
        if (p.closed) return ledger_mod.Error.InvalidState;
        if (layer >= p.cfg.num_layers) return Error.InvalidShape;
        const slot_mapping = rec.slot_mapping orelse return Error.InvalidShape;
        if (overlapsBuffer(k_in, p.k_bufs[layer]) or overlapsBuffer(k_in, p.v_bufs[layer]) or
            overlapsBuffer(v_in, p.k_bufs[layer]) or overlapsBuffer(v_in, p.v_bufs[layer]))
        {
            return Error.InvalidShape;
        }
        const k_flat = try p.layerFlatTensor(p.k_bufs[layer]);
        const v_flat = try p.layerFlatTensor(p.v_bufs[layer]);
        try kernels.pagedKvAppendBf16(
            p.dev,
            pipelines,
            enc,
            k_in,
            v_in,
            slot_mapping,
            k_flat,
            v_flat,
            p.cfg.num_kv_heads,
            p.cfg.head_dim,
        );
        enc.memoryBarrierBuffers();
    }

    pub fn encodeRopePagedAppend(
        rec_opaque: *const OpaqueLease,
        pipelines: *PipelineCache,
        enc: *Encoder,
        layer: u32,
        qkv: Tensor,
        q_norm_w: ?Tensor,
        k_norm_w: ?Tensor,
        positions_override: ?Tensor,
        q_out: Tensor,
        cfg: RopeConfig,
    ) KvError!void {
        const rec = LeaseImpl.fromOpaqueConst(rec_opaque);
        const p = rec.pool;
        if (p.closed) return ledger_mod.Error.InvalidState;
        if (layer >= p.cfg.num_layers) return Error.InvalidShape;
        if (cfg.hkv != p.cfg.num_kv_heads or cfg.head_dim != p.cfg.head_dim) return Error.InvalidShape;
        const slot_mapping = rec.slot_mapping orelse return Error.InvalidShape;

        const positions = positions_override orelse (rec.positions orelse return Error.InvalidShape);
        if (positions.dtype != .int32 or
            positions.ndim != 1 or
            positions.shape[0] != @as(i32, @intCast(rec.total_appends)) or
            positions.mtl_buf == null)
        {
            return Error.InvalidShape;
        }
        if (positions_override) |pos| {
            if (overlapsBuffer(pos, p.k_bufs[layer]) or overlapsBuffer(pos, p.v_bufs[layer])) {
                return Error.InvalidShape;
            }
            if (pos.hostSlice(i32)) |vals| {
                for (vals) |v| {
                    if (v < 0) return Error.InvalidShape;
                }
            }
        }
        if (overlapsBuffer(qkv, p.k_bufs[layer]) or overlapsBuffer(qkv, p.v_bufs[layer]) or
            overlapsBuffer(q_out, p.k_bufs[layer]) or overlapsBuffer(q_out, p.v_bufs[layer]))
        {
            return Error.InvalidShape;
        }

        const k_flat = try p.layerFlatTensor(p.k_bufs[layer]);
        const v_flat = try p.layerFlatTensor(p.v_bufs[layer]);
        try kernels.ropePagedKvAppend(
            p.dev,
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
        rec_opaque: *const OpaqueLease,
        pipelines: *PipelineCache,
        enc: *Encoder,
        layer: u32,
        q: Tensor,
        out: Tensor,
        cfg_in: PagedAttnConfig,
    ) KvError!void {
        const rec = LeaseImpl.fromOpaqueConst(rec_opaque);
        const p = rec.pool;
        if (p.closed) return ledger_mod.Error.InvalidState;
        if (layer >= p.cfg.num_layers) return Error.InvalidShape;
        if (q.ndim != 4 or q.shape[0] != @as(i32, @intCast(rec.batch_size))) return Error.InvalidShape;
        if (q.shape[3] != @as(i32, @intCast(p.cfg.head_dim))) return Error.InvalidShape;
        if (cfg_in.page_size != 0 and cfg_in.page_size != p.page_size) return Error.InvalidShape;

        var cfg = cfg_in;
        cfg.page_size = p.page_size;

        const k_4d = try p.layer4dTensor(p.k_bufs[layer]);
        const v_4d = try p.layer4dTensor(p.v_bufs[layer]);
        try kernels.pagedGqaAttention(
            p.dev,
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
