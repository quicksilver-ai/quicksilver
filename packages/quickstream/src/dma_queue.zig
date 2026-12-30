//! Backend-Agnostic Async DMA Copy Queue (`DmaQueue`) for GPU VRAM Streaming.
//!
//! Coordinates asynchronous H2D / D2H / D2D copies on a dedicated copy queue (CUDA non-blocking
//! copy stream or RDNA Direct-ROCr HSA SDMA queue) with monotonic fence tokens (`DmaFence`),
//! bounded inflight byte budgets, compute-stream event dependencies, and optional pinned-host
//! `TransferRing` staging — with zero heap allocations on the hot path.

const std = @import("std");
const transfer_ring = @import("transfer_ring.zig");

const Allocator = std.mem.Allocator;
const TransferRing = transfer_ring.TransferRing;

pub const DmaError = error{
    InvalidConfig,
    InvalidFence,
    PayloadTooLarge,
    QueueEmpty,
    RingExhausted,
    TransferFailed,
    FenceFailed,
    OutOfMemory,
};

/// Monotonic generation token identifying an async DMA completion point.
pub const DmaFence = u64;

/// Live DMA transfer counters for telemetry & `/metrics`.
pub const DmaTelemetry = struct {
    h2d_bytes: u64 = 0,
    d2h_bytes: u64 = 0,
    d2d_bytes: u64 = 0,
    h2d_ops: u64 = 0,
    d2h_ops: u64 = 0,
    d2d_ops: u64 = 0,
    fences_recorded: u64 = 0,
    stream_waits: u64 = 0,
    ring_stalls: u64 = 0,
};

/// Backend-agnostic virtual dispatch table for a GPU async copy engine
/// (CUDA Driver API copy stream + `CUevent`, or RDNA Direct-ROCr SDMA + `hsa_signal_t`).
pub const DmaVTable = struct {
    /// Enqueue an asynchronous Host-to-Device copy on the DMA copy queue.
    copyH2DAsync: *const fn (ctx: *anyopaque, dst_device_addr: u64, src_host: []const u8) DmaError!void,
    /// Enqueue an asynchronous Device-to-Host copy on the DMA copy queue.
    copyD2HAsync: *const fn (ctx: *anyopaque, dst_host: []u8, src_device_addr: u64) DmaError!void,
    /// Enqueue an asynchronous Device-to-Device copy on the DMA copy queue.
    copyDtoDAsync: *const fn (ctx: *anyopaque, dst_device_addr: u64, src_device_addr: u64, byte_len: usize) DmaError!void,
    /// Record a GPU fence on the DMA copy queue associated with monotonic generation `fence`.
    recordFence: *const fn (ctx: *anyopaque, fence: DmaFence) DmaError!void,
    /// Make the target compute stream wait (on GPU, without host stall) for `fence`.
    waitOnCompute: *const fn (ctx: *anyopaque, compute_stream: *anyopaque, fence: DmaFence) DmaError!void,
    /// Block the host thread until `fence` has completed on the DMA copy queue.
    syncFence: *const fn (ctx: *anyopaque, fence: DmaFence) DmaError!void,
    /// Non-blocking check returning `true` if `fence` has completed on the DMA copy queue.
    pollFence: *const fn (ctx: *anyopaque, fence: DmaFence) bool,
};

/// Zero-allocation hot-path async DMA coordinator backed by a backend `DmaVTable` and an
/// optional pinned-host `TransferRing`.
pub const DmaQueue = struct {
    ctx: *anyopaque,
    vt: *const DmaVTable,
    ring: ?*TransferRing = null,
    next_fence: DmaFence = 1,
    completed_fence: DmaFence = 0,
    telemetry: DmaTelemetry = .{},

    pub fn init(ctx: *anyopaque, vt: *const DmaVTable, ring: ?*TransferRing) DmaQueue {
        return .{
            .ctx = ctx,
            .vt = vt,
            .ring = ring,
        };
    }

    /// Submit a direct async H2D copy (caller guarantees `src_host` remains valid until the
    /// subsequent fence completes — e.g. pinned host memory).
    pub fn copyH2DAsync(self: *DmaQueue, dst_device_addr: u64, src_host: []const u8) DmaError!void {
        if (src_host.len == 0) return;
        try self.vt.copyH2DAsync(self.ctx, dst_device_addr, src_host);
        self.telemetry.h2d_bytes += src_host.len;
        self.telemetry.h2d_ops += 1;
    }

    /// Submit a direct async D2H copy.
    pub fn copyD2HAsync(self: *DmaQueue, dst_host: []u8, src_device_addr: u64) DmaError!void {
        if (dst_host.len == 0) return;
        try self.vt.copyD2HAsync(self.ctx, dst_host, src_device_addr);
        self.telemetry.d2h_bytes += dst_host.len;
        self.telemetry.d2h_ops += 1;
    }

    /// Submit a direct async D2D copy.
    pub fn copyDtoDAsync(self: *DmaQueue, dst_device_addr: u64, src_device_addr: u64, byte_len: usize) DmaError!void {
        if (byte_len == 0) return;
        try self.vt.copyDtoDAsync(self.ctx, dst_device_addr, src_device_addr, byte_len);
        self.telemetry.d2d_bytes += byte_len;
        self.telemetry.d2d_ops += 1;
    }

    /// Record a new monotonic DMA fence on the copy queue and return its token.
    pub fn recordFence(self: *DmaQueue) DmaError!DmaFence {
        const fence = self.next_fence;
        try self.vt.recordFence(self.ctx, fence);
        self.next_fence = fence + 1;
        self.telemetry.fences_recorded += 1;
        return fence;
    }

    /// Enqueue a GPU-side dependency so `compute_stream` waits for `fence` without host stall.
    pub fn waitOnCompute(self: *DmaQueue, compute_stream: *anyopaque, fence: DmaFence) DmaError!void {
        if (fence == 0 or fence >= self.next_fence) return error.InvalidFence;
        if (fence <= self.completed_fence) return;
        try self.vt.waitOnCompute(self.ctx, compute_stream, fence);
        self.telemetry.stream_waits += 1;
    }

    /// Synchronize host thread until `fence` completes and retire all `TransferRing` slots up to `fence`.
    pub fn syncFence(self: *DmaQueue, fence: DmaFence) DmaError!void {
        if (fence == 0 or fence >= self.next_fence) return error.InvalidFence;
        if (fence > self.completed_fence) {
            try self.vt.syncFence(self.ctx, fence);
            self.completed_fence = fence;
        }
        self.retireRingUpTo(self.completed_fence);
    }

    /// Poll `fence` without blocking; retires completed `TransferRing` slots when complete.
    pub fn pollFence(self: *DmaQueue, fence: DmaFence) bool {
        if (fence == 0 or fence >= self.next_fence) return false;
        if (fence <= self.completed_fence) return true;
        if (self.vt.pollFence(self.ctx, fence)) {
            self.completed_fence = fence;
            self.retireRingUpTo(self.completed_fence);
            return true;
        }
        return false;
    }

    /// Copy `src_payload` into an idle pinned slot of the attached `TransferRing`, submit
    /// `copyH2DAsync` from that pinned slot to `dst_device_addr`, record a fence, and mark the
    /// slot `.in_flight`. When all ring slots are busy, automatically syncs the oldest in-flight
    /// fence to recycle a slot without allocating.
    pub fn stageAndCopyH2DAsync(self: *DmaQueue, dst_device_addr: u64, src_payload: []const u8) DmaError!DmaFence {
        const ring = self.ring orelse return error.InvalidConfig;
        if (src_payload.len == 0) return self.recordFence();
        if (src_payload.len > ring.slot_bytes) return error.PayloadTooLarge;

        // First reclaim any already-ready slots without blocking.
        self.drainReadyRingSlots();

        const slot = ring.acquireStaging() orelse blk: {
            // Reclaim completed in-flight slots by syncing the oldest in-flight generation.
            const oldest = ring.oldestInFlight() orelse return error.RingExhausted;
            self.telemetry.ring_stalls += 1;
            try self.syncFence(oldest.generation);
            self.drainReadyRingSlots();
            break :blk ring.acquireStaging() orelse return error.RingExhausted;
        };

        @memcpy(slot.buf[0..src_payload.len], src_payload);
        errdefer ring.releaseSlot(slot.slot_idx) catch {};

        try self.copyH2DAsync(dst_device_addr, slot.buf[0..src_payload.len]);
        const fence = try self.recordFence();
        ring.markInFlight(slot.slot_idx, fence, src_payload.len) catch return error.TransferFailed;
        return fence;
    }

    /// Return the most recently recorded fence token, or `0` if none recorded yet.
    pub fn lastFence(self: *const DmaQueue) DmaFence {
        return self.next_fence - 1;
    }

    fn retireRingUpTo(self: *DmaQueue, gen: DmaFence) void {
        const ring = self.ring orelse return;
        _ = ring.completeGeneration(gen);
        self.drainReadyRingSlots();
    }

    fn drainReadyRingSlots(self: *DmaQueue) void {
        const ring = self.ring orelse return;
        while (ring.peekReady()) |ready| {
            ring.releaseSlot(ready.slot_idx) catch break;
        }
    }
};

/// Deterministic in-memory mock DMA backend for host unit & contract tests (no GPU required).
pub const MockDmaBackend = struct {
    allocator: Allocator,
    vram: []u8,
    base_addr: u64,
    last_recorded: DmaFence = 0,
    completed: DmaFence = 0,
    auto_complete: bool = true,
    wait_count: u64 = 0,
    last_wait_fence: DmaFence = 0,
    fail_next_copy: bool = false,

    pub fn init(allocator: Allocator, vram_bytes: usize, base_addr: u64) Allocator.Error!MockDmaBackend {
        const buf = try allocator.alloc(u8, vram_bytes);
        @memset(buf, 0);
        return .{
            .allocator = allocator,
            .vram = buf,
            .base_addr = base_addr,
        };
    }

    pub fn deinit(self: *MockDmaBackend) void {
        self.allocator.free(self.vram);
        self.vram = &.{};
    }

    pub fn vtable() *const DmaVTable {
        return &mock_vtable;
    }

    fn sliceFor(self: *MockDmaBackend, addr: u64, len: usize) DmaError![]u8 {
        if (addr < self.base_addr) return error.TransferFailed;
        const off = std.math.cast(usize, addr - self.base_addr) orelse return error.TransferFailed;
        if (off > self.vram.len or len > self.vram.len - off) return error.TransferFailed;
        return self.vram[off .. off + len];
    }

    fn copyH2D(ctx: *anyopaque, dst_addr: u64, src: []const u8) DmaError!void {
        const self: *MockDmaBackend = @ptrCast(@alignCast(ctx));
        if (self.fail_next_copy) {
            self.fail_next_copy = false;
            return error.TransferFailed;
        }
        const dst = try self.sliceFor(dst_addr, src.len);
        @memcpy(dst, src);
    }

    fn copyD2H(ctx: *anyopaque, dst: []u8, src_addr: u64) DmaError!void {
        const self: *MockDmaBackend = @ptrCast(@alignCast(ctx));
        if (self.fail_next_copy) {
            self.fail_next_copy = false;
            return error.TransferFailed;
        }
        const src = try self.sliceFor(src_addr, dst.len);
        @memcpy(dst, src);
    }

    fn copyD2D(ctx: *anyopaque, dst_addr: u64, src_addr: u64, byte_len: usize) DmaError!void {
        const self: *MockDmaBackend = @ptrCast(@alignCast(ctx));
        if (self.fail_next_copy) {
            self.fail_next_copy = false;
            return error.TransferFailed;
        }
        const dst = try self.sliceFor(dst_addr, byte_len);
        const src = try self.sliceFor(src_addr, byte_len);
        std.mem.copyForwards(u8, dst, src);
    }

    fn record(ctx: *anyopaque, fence: DmaFence) DmaError!void {
        const self: *MockDmaBackend = @ptrCast(@alignCast(ctx));
        self.last_recorded = fence;
        if (self.auto_complete) self.completed = fence;
    }

    fn waitOnCompute(ctx: *anyopaque, _: *anyopaque, fence: DmaFence) DmaError!void {
        const self: *MockDmaBackend = @ptrCast(@alignCast(ctx));
        self.wait_count += 1;
        self.last_wait_fence = fence;
    }

    fn sync(ctx: *anyopaque, fence: DmaFence) DmaError!void {
        const self: *MockDmaBackend = @ptrCast(@alignCast(ctx));
        if (fence > self.completed) self.completed = fence;
    }

    fn poll(ctx: *anyopaque, fence: DmaFence) bool {
        const self: *MockDmaBackend = @ptrCast(@alignCast(ctx));
        return self.completed >= fence;
    }

    const mock_vtable: DmaVTable = .{
        .copyH2DAsync = copyH2D,
        .copyD2HAsync = copyD2H,
        .copyDtoDAsync = copyD2D,
        .recordFence = record,
        .waitOnCompute = waitOnCompute,
        .syncFence = sync,
        .pollFence = poll,
    };
};
