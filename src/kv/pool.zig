// SPDX-License-Identifier: Apache-2.0

//! `quicksilver.kv.KvPool` — Single GPU Owner of K/V Device Buffers & Lease-Bound Encode Path (`#225` Lane A).
//!
//! Borrows a single `*quickcache.Ledger` (pure host state machine), binds it to one `Context`
//! queue (`Context.queueId()`), allocates per-layer K and V device buffers via `Context.allocBuffer`
//! (never exposing raw K/V tensors or flat views), and supplies the sole encode path for
//! `llm.Step.bindKv`, `Step.pagedAppend`, `Step.ropePagedAppend`, and `Step.pagedAttention`.
//!
//! Contiguous KV is unified under `LedgerConfig.contiguous_mode = true` (one page per sequence,
//! `page_size == capacity`) through the exact same `KvPool` and `Step` encode path.

const std = @import("std");
const quickcache = @import("quickcache");
const kg_llm = @import("quickgroup_llm");
const qs = @import("../root.zig");
const types = @import("../types.zig");
const buffer_mod = @import("../buffer.zig");
const encoder_mod = @import("../encoder.zig");
const kernels = @import("kernels.zig");

const Allocator = std.mem.Allocator;
const Error = types.Error;
const DType = types.DType;
const Tensor = types.Tensor;
const Buffer = buffer_mod.Buffer;
const Encoder = encoder_mod.Encoder;

pub const KvPoolConfig = struct {
    num_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    dtype: DType = .bfloat16,
};

/// Config for `Step.ropePagedAppend` (HKV and head_dim come from `KvPool` — single owner).
pub const RopeAppendConfig = struct {
    hq: u32,
    rope_dims: u32,
    rope_theta: f64 = 10000.0,
    pos_scale: f32 = 1.0,
    traditional: bool = false,
    eps: f32 = 1e-6,
};

/// Config for `Step.pagedAttention` (page_size, HKV, and head_dim come from `KvPool` — single owner).
pub const PagedAttentionConfig = struct {
    scale: f32,
    is_causal: bool = true,
    window_size: u32 = 0,
    softcap: f32 = 0.0,
};

/// Captured KV replay shape passed to `Step.bindKvForCapture` (`#225` Lane B).
/// Reserves 3 contiguous patch slots `[reserved_patch_base, reserved_patch_base + 3)` for
/// `block_tables`, `slot_mapping`, and `seq_lens` (filled automatically by `KvPool.replay`).
pub const CaptureShape = struct {
    batch_size: u32,
    slot_mapping_len: u32 = 0,
    max_pages: u32,
    reserved_patch_base: u16 = 0,
};

/// Lightweight read-only handle returned by `Step.bindKv` (or `Step.bindKvForCapture`) and
/// presented to `Step.pagedAppend`, `Step.ropePagedAppend`, and `Step.pagedAttention`.
/// Valid only while the owning `Step` holds the matching active lease.
pub const KvLease = struct {
    id: quickcache.LeaseId,
    pool: *KvPool,
    view: quickcache.LeaseView,
};

/// Lease-owned GPU dispatch tables (`#225` S09: never allocated in a shared scratch arena).
/// Lifetime is owned solely by `llm.Step`'s `StepKvLease` and released when the lease completes.
pub const LeaseGpuTables = struct {
    block_tables_buf: Buffer,
    slot_mapping_buf: Buffer,
    seq_lens_buf: Buffer,
    block_tables: Tensor,
    slot_mapping: Tensor,
    seq_lens: Tensor,
    batch_size: u32,
    max_pages: u32,
    slot_mapping_len: u32,

    pub fn deinit(self: *LeaseGpuTables) void {
        self.block_tables_buf.deinit();
        self.slot_mapping_buf.deinit();
        self.seq_lens_buf.deinit();
    }
};

var next_pool_id: std.atomic.Value(u64) = .init(1);

pub const KvPool = struct {
    id: u64,
    allocator: Allocator,
    ctx: *qs.Context,
    ledger: *quickcache.Ledger,
    num_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    dtype: DType,
    k_layers: []Buffer,
    v_layers: []Buffer,
    /// Number of live `llm.Step` instances holding a `StepKvLease` (live lease or capture binding)
    /// pointing at this `KvPool` (`#409` K12; confined to `src/llm.zig` and `src/kv/pool.zig` by `KV-2`).
    active_step_bindings: u32 = 0,
    closed: bool = false,
    freed: bool = false,

    /// Total K+V device bytes per physical page across all layers (helper for `LedgerConfig.bytes_per_page`).
    pub fn bytesPerPage(cfg: KvPoolConfig, page_size: u32) Error!u64 {
        if (cfg.num_layers == 0 or cfg.num_kv_heads == 0 or cfg.head_dim == 0 or page_size == 0) {
            return Error.InvalidShape;
        }
        const per_layer_k = std.math.mul(
            u64,
            std.math.mul(u64, page_size, cfg.num_kv_heads) catch return Error.InvalidShape,
            std.math.mul(u64, cfg.head_dim, cfg.dtype.byteSize()) catch return Error.InvalidShape,
        ) catch return Error.InvalidShape;
        const per_layer_kv = std.math.mul(u64, per_layer_k, 2) catch return Error.InvalidShape;
        return std.math.mul(u64, per_layer_kv, cfg.num_layers) catch return Error.InvalidShape;
    }

    /// Initialize a `KvPool` borrowing `ctx` and `ledger`.
    /// Binds `ledger` to `ctx.queueId()` (single queue affinity) and allocates per-layer K and V
    /// device buffers sized from `ledger`'s single-owner `num_pages` and `page_size`.
    pub fn init(
        allocator: Allocator,
        ctx: *qs.Context,
        ledger: *quickcache.Ledger,
        cfg: KvPoolConfig,
    ) (Error || quickcache.Error)!KvPool {
        if (cfg.num_layers == 0 or cfg.num_kv_heads == 0 or cfg.head_dim == 0 or cfg.head_dim > kg_llm.MAX_HEAD_DIM) {
            return Error.InvalidShape;
        }
        if (cfg.dtype != .bfloat16) return Error.UnsupportedDType;

        // Refuse unsupported backends/state modes BEFORE allocating persistent K/V device buffers
        // or binding the ledger (#111).
        const sm: qs.llm.StateMode = if (ledger.cfg.contiguous_mode) .contiguous_kv else .paged_kv;
        if (qs.llm.preflight(ctx.dev.vt.kind, .fast_lossless, &.{
            .{ .op = .append_kv, .dtype = cfg.dtype, .state_mode = sm },
            .{ .op = .attention, .dtype = cfg.dtype, .state_mode = sm },
        }) != null) {
            return Error.UnsupportedOperation;
        }

        const st = ledger.stats();
        if (st.num_pages == 0 or st.page_size == 0) return quickcache.Error.InvalidConfig;
        if (std.math.cast(i32, st.num_pages) == null or
            std.math.cast(i32, st.page_size) == null or
            std.math.cast(i32, cfg.num_kv_heads) == null or
            std.math.cast(i32, cfg.head_dim) == null)
        {
            return Error.InvalidShape;
        }

        // Pre-check owner thread, open/non-faulted ledger, queue affinity, and single-pool
        // ownership BEFORE allocating GPU buffers (`#409` K11), so failed init mutates nothing.
        try ledger.checkBindPool(ctx.queueId());

        const slots_total = std.math.mul(u64, st.num_pages, st.page_size) catch return Error.InvalidShape;
        const per_slot_elems = std.math.mul(u64, cfg.num_kv_heads, cfg.head_dim) catch return Error.InvalidShape;
        const layer_elems = std.math.mul(u64, slots_total, per_slot_elems) catch return Error.InvalidShape;
        const layer_bytes_u64 = std.math.mul(u64, layer_elems, cfg.dtype.byteSize()) catch return Error.InvalidShape;
        const layer_bytes = std.math.cast(usize, layer_bytes_u64) orelse return Error.InvalidShape;

        const k_layers = allocator.alloc(Buffer, cfg.num_layers) catch return Error.OutOfMemory;
        errdefer allocator.free(k_layers);
        const v_layers = allocator.alloc(Buffer, cfg.num_layers) catch return Error.OutOfMemory;
        errdefer allocator.free(v_layers);

        var k_init: usize = 0;
        var v_init: usize = 0;
        errdefer {
            for (k_layers[0..k_init]) |*b| b.deinit();
            for (v_layers[0..v_init]) |*b| b.deinit();
        }

        for (0..cfg.num_layers) |l| {
            k_layers[l] = try ctx.allocBuffer(layer_bytes);
            k_init += 1;
            v_layers[l] = try ctx.allocBuffer(layer_bytes);
            v_init += 1;
        }

        // Permanently bind the borrowed ledger to this single KvPool only after all buffers are
        // allocated so OOM leaves the ledger cleanly unbound (`#409` K11).
        const id = next_pool_id.fetchAdd(1, .monotonic);
        try ledger.bindPool(ctx.queueId(), id);

        return .{
            .id = id,
            .allocator = allocator,
            .ctx = ctx,
            .ledger = ledger,
            .num_layers = cfg.num_layers,
            .num_kv_heads = cfg.num_kv_heads,
            .head_dim = cfg.head_dim,
            .dtype = cfg.dtype,
            .k_layers = k_layers,
            .v_layers = v_layers,
            .active_step_bindings = 0,
            .closed = false,
            .freed = false,
        };
    }

    /// Step-only binding counter hooks (`#409` K12; confined by `zigcheck` `KV-2`).
    pub fn retainStepBinding(self: *KvPool) void {
        self.active_step_bindings += 1;
    }

    /// Step-only binding counter hooks (`#409` K12; confined by `zigcheck` `KV-2`).
    pub fn releaseStepBinding(self: *KvPool) void {
        std.debug.assert(self.active_step_bindings > 0);
        self.active_step_bindings -= 1;
    }

    /// Read-only count of live `llm.Step` instances currently bound to this pool.
    pub fn activeStepBindings(self: *const KvPool) u32 {
        return self.active_step_bindings;
    }

    fn freeLayerBuffers(self: *KvPool) void {
        self.closed = true;
        if (self.freed) return;
        self.freed = true;
        for (self.k_layers) |*b| b.deinit();
        for (self.v_layers) |*b| b.deinit();
        self.allocator.free(self.k_layers);
        self.allocator.free(self.v_layers);
    }

    /// Checked close (`#225` P08, `#409` K12): refuses while any `Step` still holds a live lease
    /// or capture binding on this pool, or any lease is active on the borrowed ledger.
    /// Does not close or deinit the borrowed `Ledger` itself.
    pub fn close(self: *KvPool) quickcache.Error!void {
        try self.ledger.checkOwnerThread();
        if (self.active_step_bindings > 0 or self.ledger.activeLeaseCount() > 0) {
            return quickcache.Error.ActiveLease;
        }
        self.closed = true;
    }

    /// Checked teardown (`#409` K12): refuses with `Error.ActiveLease` (leaving the pool open and
    /// buffers intact) if any `Step` holds a live lease or capture binding, or any lease is active
    /// on the borrowed ledger. Once idle, closes and frees per-layer device buffers. Idempotent.
    pub fn deinitChecked(self: *KvPool) quickcache.Error!void {
        if (self.freed) return;
        try self.ledger.checkOwnerThread();
        if (self.active_step_bindings > 0 or self.ledger.activeLeaseCount() > 0) {
            return quickcache.Error.ActiveLease;
        }
        self.freeLayerBuffers();
    }

    /// Release per-layer device buffers. Does not deinit the borrowed `Ledger` or `Context`.
    /// Panics in safety builds if called while any `Step` holds a live lease or capture binding
    /// (`#409` K12; call `deinitChecked()` when explicit error handling is required).
    /// Idempotent after `deinitChecked()`.
    pub fn deinit(self: *KvPool) void {
        if (self.freed) return;
        if (self.active_step_bindings > 0 or self.ledger.activeLeaseCount() > 0) {
            if (std.debug.runtime_safety) {
                std.debug.panic(
                    "kv.KvPool.deinit: called with active KV lease or step binding (bindings={}, leases={})",
                    .{ self.active_step_bindings, self.ledger.activeLeaseCount() },
                );
            }
            // ReleaseFast fail-closed: do not free k_layers/v_layers out from under a live Step.
            self.closed = true;
            return;
        }
        self.freeLayerBuffers();
    }

    pub fn numPages(self: *const KvPool) u32 {
        return self.ledger.cfg.num_pages;
    }

    pub fn pageSize(self: *const KvPool) u32 {
        return self.ledger.cfg.page_size;
    }

    pub fn isContiguousMode(self: *const KvPool) bool {
        return self.ledger.cfg.contiguous_mode;
    }

    pub fn stats(self: *const KvPool) quickcache.LedgerStats {
        return self.ledger.stats();
    }

    // ── Delegated sequence lifecycle (guarding `!self.closed`) ──────────────

    pub fn open(self: *KvPool) quickcache.Error!quickcache.SeqHandle {
        if (self.closed) return quickcache.Error.InvalidState;
        return self.ledger.open();
    }

    pub fn rewind(self: *KvPool, handle: quickcache.SeqHandle, target_len: u32) quickcache.Error!quickcache.RewindResult {
        if (self.closed) return quickcache.Error.InvalidState;
        return self.ledger.rewind(handle, target_len);
    }

    pub fn attachPrefix(
        self: *KvPool,
        handle: quickcache.SeqHandle,
        page_ids: []const u32,
        request_tokens: []const i32,
    ) quickcache.Error!u32 {
        if (self.closed) return quickcache.Error.InvalidState;
        return self.ledger.attachPrefix(handle, page_ids, request_tokens);
    }

    pub fn attachPrefixWithCheckpoint(
        self: *KvPool,
        handle: quickcache.SeqHandle,
        page_ids: []const u32,
        request_tokens: []const i32,
        checkpoint: ?quickcache.RecurrentCheckpoint,
    ) quickcache.Error!quickcache.RestorePoint {
        if (self.closed) return quickcache.Error.InvalidState;
        return self.ledger.attachPrefixWithCheckpoint(handle, page_ids, request_tokens, checkpoint);
    }

    pub fn recordRecurrentCheckpoint(
        self: *KvPool,
        handle: quickcache.SeqHandle,
        token_pos: u32,
        state_handle: u64,
    ) quickcache.Error!void {
        if (self.closed) return quickcache.Error.InvalidState;
        return self.ledger.recordRecurrentCheckpoint(handle, token_pos, state_handle);
    }

    pub fn end(
        self: *KvPool,
        handle: quickcache.SeqHandle,
        keep_len: u32,
        out_donated_pages: ?[]u32,
    ) quickcache.Error!quickcache.EndResult {
        if (self.closed and keep_len > 0) return quickcache.Error.InvalidState;
        return self.ledger.end(handle, keep_len, out_donated_pages);
    }

    // ── Private per-layer tensor builders (NEVER exposed publicly) ──────────

    fn layerDims(self: *const KvPool) [4]i32 {
        return .{
            @intCast(self.numPages()),
            @intCast(self.pageSize()),
            @intCast(self.num_kv_heads),
            @intCast(self.head_dim),
        };
    }

    fn kTensorInternal(self: *const KvPool, layer: u32) Error!Tensor {
        if (layer >= self.num_layers) return Error.InvalidShape;
        return self.k_layers[layer].asTensor(&self.layerDims(), self.dtype);
    }

    fn vTensorInternal(self: *const KvPool, layer: u32) Error!Tensor {
        if (layer >= self.num_layers) return Error.InvalidShape;
        return self.v_layers[layer].asTensor(&self.layerDims(), self.dtype);
    }

    /// Test-only entrypoint running `src/kv/kernels.zig` defensive GPU bounds-guard checks
    /// (negative/OOB `slot_mapping` and negative/OOB physical `block_tables` entries) without
    /// exposing raw paged KV launchers outside `src/kv/`.
    pub fn verifyKernelBoundsGuardsOnGpuForTest(ctx: *qs.Context, alloc: std.mem.Allocator) !void {
        if (comptime !@import("builtin").is_test) {
            @compileError("verifyKernelBoundsGuardsOnGpuForTest is test-only");
        }
        return kernels.verifyBoundsGuardsOnGpuForTest(ctx, alloc);
    }

    /// Read-only host snapshot of one layer's K and V cache buffers (`[num_pages, page_size, HKV, D]`).
    /// Copies raw bytes into caller-owned host slices without exposing device `Buffer` or `Tensor`
    /// handles. Refuses when closed, off the ledger's owner thread, while any lease is active, or
    /// on layer/size mismatch.
    pub fn readLayerKv(
        self: *const KvPool,
        layer: u32,
        dst_k: []u8,
        dst_v: []u8,
    ) (Error || quickcache.Error)!void {
        if (self.closed) return quickcache.Error.InvalidState;
        try self.ledger.checkOwnerThread();
        if (self.ledger.activeLeaseCount() > 0) return quickcache.Error.ActiveLease;
        if (layer >= self.num_layers) return Error.InvalidShape;
        const need = self.k_layers[layer].len;
        if (dst_k.len != need or dst_v.len != need) return Error.InvalidShape;
        try self.k_layers[layer].copyToHost(self.ctx.queue, dst_k, 0);
        try self.v_layers[layer].copyToHost(self.ctx.queue, dst_v, 0);
    }

    /// Replay a KV `ReplayGraph` captured against this `KvPool` onto live `step` (`#225` Lane B).
    /// Binds a fresh ledger lease (with column padding `pad_max_pages = meta.max_pages` and hard
    /// cap `max_pages_limit = meta.max_pages`), pads trailing batch rows / slot-mapping entries
    /// with inert sentinels (`block_tables = -1`, `slot_mapping = -1`, `seq_lens = 0`), encodes
    /// any live copy-on-write page copies before replaying, fills the 3 reserved KV table patch
    /// slots, and replays `graph` onto `step`.
    ///
    /// Caller contract: `KvPool.replay` validates `items.len <= meta.batch_size` and
    /// `sum(item.append) <= meta.slot_mapping_len`, plus reserved patch-ID isolation; callers
    /// must preserve the captured per-row append/query layout (for example `SQ = 1` per row for a
    /// decode graph so causal attention masks match each row's appended tokens).
    pub fn replay(
        self: *KvPool,
        step: *qs.llm.Step,
        graph: *const qs.ReplayGraph,
        items: []const quickcache.BindItem,
        patches: []const Tensor,
    ) (Error || quickcache.Error)!void {
        return self.replayWithMode(step, graph, items, patches, .scheduled);
    }

    /// Variant of `KvPool.replay` selecting an explicit `ReplayGraph.BarrierMode`.
    /// See `KvPool.replay` for the per-row append/query layout contract.
    pub fn replayWithMode(
        self: *KvPool,
        step: *qs.llm.Step,
        graph: *const qs.ReplayGraph,
        items: []const quickcache.BindItem,
        patches: []const Tensor,
        barrier_mode: qs.ReplayGraph.BarrierMode,
    ) (Error || quickcache.Error)!void {
        const meta = graph.kvCaptureMeta() orelse return Error.UnsupportedOperation;
        if (meta.pool_id != self.id) return Error.UnsupportedOperation;
        if (self.closed) return quickcache.Error.InvalidState;
        if (meta.batch_size == 0 or meta.max_pages == 0) return Error.InvalidShape;
        if (meta.block_tables_patch_id != patches.len or
            meta.slot_mapping_patch_id != meta.block_tables_patch_id + 1 or
            meta.seq_lens_patch_id != meta.block_tables_patch_id + 2 or
            @as(usize, meta.seq_lens_patch_id) >= 512)
        {
            return Error.InvalidShape;
        }
        try graph.checkKvReservedPatches();
        if (items.len == 0 or items.len > meta.batch_size) return Error.InvalidShape;
        var total_appends: u64 = 0;
        for (items) |it| {
            total_appends = std.math.add(u64, total_appends, it.append) catch return Error.InvalidShape;
        }
        if (total_appends > meta.slot_mapping_len) return Error.InvalidShape;

        const tables = try step.bindKvPaddedForReplay(
            self,
            items,
            .{
                .pad_max_pages = meta.max_pages,
                .max_pages_limit = meta.max_pages,
            },
            meta.batch_size,
            meta.slot_mapping_len,
        );

        var all_patches: [512]Tensor = undefined;
        @memcpy(all_patches[0..patches.len], patches);
        all_patches[meta.block_tables_patch_id] = tables.block_tables;
        all_patches[meta.slot_mapping_patch_id] = tables.slot_mapping;
        all_patches[meta.seq_lens_patch_id] = tables.seq_lens;

        try step.replayEncodedKvGraph(self, graph, all_patches[0 .. patches.len + 3], barrier_mode);
    }

    // ── Step-only Phase 1/2 bind, capture & encode entrypoints ──────────────

    /// Capture-only dummy table buffers tagged with reserved patch IDs `[base, base + 3)` (`#225` Lane B).
    pub fn prepareCaptureTables(
        ctx: *qs.Context,
        shape: CaptureShape,
    ) Error!LeaseGpuTables {
        if (shape.batch_size == 0 or shape.max_pages == 0) return Error.InvalidShape;
        if (@as(u32, shape.reserved_patch_base) + 3 > 512) return Error.InvalidShape;
        const b_i32 = std.math.cast(i32, shape.batch_size) orelse return Error.InvalidShape;
        const mp_i32 = std.math.cast(i32, shape.max_pages) orelse return Error.InvalidShape;
        const sm_i32 = std.math.cast(i32, shape.slot_mapping_len) orelse return Error.InvalidShape;

        const bt_elems = std.math.mul(usize, shape.batch_size, shape.max_pages) catch return Error.InvalidShape;
        const bt_bytes = std.math.mul(usize, bt_elems, @sizeOf(i32)) catch return Error.InvalidShape;
        const sm_bytes = std.math.mul(usize, @max(shape.slot_mapping_len, 1), @sizeOf(i32)) catch return Error.InvalidShape;
        const sl_bytes = std.math.mul(usize, shape.batch_size, @sizeOf(i32)) catch return Error.InvalidShape;

        var bt_buf = try ctx.allocBuffer(bt_bytes);
        errdefer bt_buf.deinit();
        var sm_buf = try ctx.allocBuffer(sm_bytes);
        errdefer sm_buf.deinit();
        var sl_buf = try ctx.allocBuffer(sl_bytes);
        errdefer sl_buf.deinit();

        const bt_t = try (try bt_buf.asTensor(&.{ b_i32, mp_i32 }, .int32)).withPatch(shape.reserved_patch_base);
        const sm_t = try (try sm_buf.asTensor(&.{sm_i32}, .int32)).withPatch(shape.reserved_patch_base + 1);
        const sl_t = try (try sl_buf.asTensor(&.{b_i32}, .int32)).withPatch(shape.reserved_patch_base + 2);

        return .{
            .block_tables_buf = bt_buf,
            .slot_mapping_buf = sm_buf,
            .seq_lens_buf = sl_buf,
            .block_tables = bt_t,
            .slot_mapping = sm_t,
            .seq_lens = sl_t,
            .batch_size = shape.batch_size,
            .max_pages = shape.max_pages,
            .slot_mapping_len = shape.slot_mapping_len,
        };
    }

    /// Phase 1 GPU table allocation & upload with replay batch-row / slot-mapping padding (`#225` Lane B).
    /// Columns are already padded to `target_max_pages` by `Ledger.bind` (`pad_max_pages`); trailing
    /// batch rows are padded with `-1` (`block_tables`) / `0` (`seq_lens`), and trailing `slot_mapping`
    /// entries are padded with `-1` so captured kernels treat padded lanes as inert no-ops.
    pub fn preparePaddedLeaseTables(
        ctx: *qs.Context,
        allocator: Allocator,
        view: quickcache.LeaseView,
        target_batch_size: u32,
        target_slot_mapping_len: u32,
        target_max_pages: u32,
    ) Error!LeaseGpuTables {
        if (view.entries.len > target_batch_size or
            view.slot_mapping.len > target_slot_mapping_len or
            view.max_pages != target_max_pages)
        {
            return Error.InvalidShape;
        }
        const b_i32 = std.math.cast(i32, target_batch_size) orelse return Error.InvalidShape;
        const mp_i32 = std.math.cast(i32, target_max_pages) orelse return Error.InvalidShape;
        const sm_i32 = std.math.cast(i32, target_slot_mapping_len) orelse return Error.InvalidShape;

        const bt_elems = std.math.mul(usize, target_batch_size, target_max_pages) catch return Error.InvalidShape;
        const sm_elems: usize = @max(target_slot_mapping_len, 1);
        const sl_elems: usize = target_batch_size;

        const bt_host = allocator.alloc(i32, bt_elems) catch return Error.OutOfMemory;
        defer allocator.free(bt_host);
        @memset(bt_host, -1);
        if (view.block_tables.len > 0) {
            @memcpy(bt_host[0..view.block_tables.len], view.block_tables);
        }

        const sm_host = allocator.alloc(i32, sm_elems) catch return Error.OutOfMemory;
        defer allocator.free(sm_host);
        @memset(sm_host, -1);
        if (view.slot_mapping.len > 0) {
            @memcpy(sm_host[0..view.slot_mapping.len], view.slot_mapping);
        }

        const sl_host = allocator.alloc(i32, sl_elems) catch return Error.OutOfMemory;
        defer allocator.free(sl_host);
        @memset(sl_host, 0);
        if (view.seq_lens.len > 0) {
            @memcpy(sl_host[0..view.seq_lens.len], view.seq_lens);
        }

        var bt_buf = try ctx.allocBuffer(bt_elems * @sizeOf(i32));
        errdefer bt_buf.deinit();
        var sm_buf = try ctx.allocBuffer(sm_elems * @sizeOf(i32));
        errdefer sm_buf.deinit();
        var sl_buf = try ctx.allocBuffer(sl_elems * @sizeOf(i32));
        errdefer sl_buf.deinit();

        try bt_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(bt_host));
        try sm_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(sm_host));
        try sl_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(sl_host));

        const bt_tensor = try bt_buf.asTensor(&.{ b_i32, mp_i32 }, .int32);
        const sm_tensor = try sm_buf.asTensor(&.{sm_i32}, .int32);
        const sl_tensor = try sl_buf.asTensor(&.{b_i32}, .int32);

        return .{
            .block_tables_buf = bt_buf,
            .slot_mapping_buf = sm_buf,
            .seq_lens_buf = sl_buf,
            .block_tables = bt_tensor,
            .slot_mapping = sm_tensor,
            .seq_lens = sl_tensor,
            .batch_size = target_batch_size,
            .max_pages = target_max_pages,
            .slot_mapping_len = target_slot_mapping_len,
        };
    }

    /// Phase 1 GPU table allocation & upload (zero command encoding; rolls back cleanly on error).
    pub fn prepareLeaseTables(
        ctx: *qs.Context,
        view: quickcache.LeaseView,
    ) Error!LeaseGpuTables {
        const batch_u32 = std.math.cast(u32, view.entries.len) orelse return Error.InvalidShape;
        const slot_len_u32 = std.math.cast(u32, view.slot_mapping.len) orelse return Error.InvalidShape;

        const bt_bytes = @max(view.block_tables.len, 1) * @sizeOf(i32);
        const sm_bytes = @max(view.slot_mapping.len, 1) * @sizeOf(i32);
        const sl_bytes = @max(view.seq_lens.len, 1) * @sizeOf(i32);

        var bt_buf = try ctx.allocBuffer(bt_bytes);
        errdefer bt_buf.deinit();
        var sm_buf = try ctx.allocBuffer(sm_bytes);
        errdefer sm_buf.deinit();
        var sl_buf = try ctx.allocBuffer(sl_bytes);
        errdefer sl_buf.deinit();

        if (view.block_tables.len > 0) {
            try bt_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(view.block_tables));
        }
        if (view.slot_mapping.len > 0) {
            try sm_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(view.slot_mapping));
        }
        if (view.seq_lens.len > 0) {
            try sl_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(view.seq_lens));
        }

        const bt_tensor = try bt_buf.asTensor(&.{ @intCast(batch_u32), @intCast(view.max_pages) }, .int32);
        const sm_tensor = try sm_buf.asTensor(&.{@intCast(slot_len_u32)}, .int32);
        const sl_tensor = try sl_buf.asTensor(&.{@intCast(batch_u32)}, .int32);

        return .{
            .block_tables_buf = bt_buf,
            .slot_mapping_buf = sm_buf,
            .seq_lens_buf = sl_buf,
            .block_tables = bt_tensor,
            .slot_mapping = sm_tensor,
            .seq_lens = sl_tensor,
            .batch_size = batch_u32,
            .max_pages = view.max_pages,
            .slot_mapping_len = slot_len_u32,
        };
    }

    /// Phase 2 GPU copy-on-write prefix copies across all layers before any append writes to `dst_page`.
    pub fn encodeCowCopies(
        self: *const KvPool,
        ctx: *qs.Context,
        enc: *Encoder,
        view: quickcache.LeaseView,
    ) Error!void {
        if (view.cow_copies.len == 0) return;
        const ps = self.pageSize();
        for (view.cow_copies) |cow| {
            if (cow.copy_tokens == 0) continue;
            for (0..self.num_layers) |l| {
                const layer: u32 = @intCast(l);
                const kt = try self.kTensorInternal(layer);
                const vt = try self.vTensorInternal(layer);
                try kernels.dispatchCowCopy(ctx.dev, &ctx.pipelines, enc, kt, vt, cow, ps);
            }
        }
    }

    /// Encode direct paged K/V append (`k [M, HKV, D]`, `v [M, HKV, D]`) into `layer` using lease `tables`.
    pub fn encodePagedAppend(
        self: *const KvPool,
        ctx: *qs.Context,
        enc: *Encoder,
        tables: *const LeaseGpuTables,
        layer: u32,
        k: Tensor,
        v: Tensor,
    ) Error!void {
        const kt = try self.kTensorInternal(layer);
        const vt = try self.vTensorInternal(layer);
        try kernels.dispatchPagedAppend(ctx.dev, &ctx.pipelines, enc, k, v, tables.slot_mapping, kt, vt);
    }

    /// Encode fused QK-RMSNorm + RoPE + paged K/V append into `layer` using lease `tables`.
    pub fn encodeRopePagedAppend(
        self: *const KvPool,
        ctx: *qs.Context,
        enc: *Encoder,
        tables: *const LeaseGpuTables,
        layer: u32,
        qkv: Tensor,
        q_norm_w: ?Tensor,
        k_norm_w: ?Tensor,
        positions: Tensor,
        q_out: Tensor,
        cfg: RopeAppendConfig,
    ) Error!void {
        const kt = try self.kTensorInternal(layer);
        const vt = try self.vTensorInternal(layer);
        try kernels.dispatchRopePagedAppend(
            ctx.dev,
            &ctx.pipelines,
            enc,
            qkv,
            q_norm_w,
            k_norm_w,
            positions,
            tables.slot_mapping,
            q_out,
            kt,
            vt,
            .{
                .hq = cfg.hq,
                .hkv = self.num_kv_heads,
                .head_dim = self.head_dim,
                .rope_dims = cfg.rope_dims,
                .rope_theta = cfg.rope_theta,
                .pos_scale = cfg.pos_scale,
                .traditional = cfg.traditional,
                .eps = cfg.eps,
            },
        );
    }

    /// Encode paged GQA FlashAttention against `layer` using lease `tables` (`block_tables`, `seq_lens`).
    pub fn encodePagedAttention(
        self: *const KvPool,
        ctx: *qs.Context,
        enc: *Encoder,
        tables: *const LeaseGpuTables,
        layer: u32,
        q: Tensor,
        out: Tensor,
        cfg: PagedAttentionConfig,
    ) Error!void {
        if (q.ndim != 4 or q.shape[0] != @as(i32, @intCast(tables.batch_size))) {
            return Error.InvalidShape;
        }
        const kt = try self.kTensorInternal(layer);
        const vt = try self.vTensorInternal(layer);
        try kernels.dispatchPagedGqaAttention(
            ctx.dev,
            &ctx.pipelines,
            enc,
            q,
            kt,
            vt,
            tables.block_tables,
            tables.seq_lens,
            out,
            .{
                .page_size = self.pageSize(),
                .scale = cfg.scale,
                .is_causal = cfg.is_causal,
                .window_size = cfg.window_size,
                .softcap = cfg.softcap,
            },
        );
    }
};
