// SPDX-License-Identifier: Apache-2.0
//! Quicksilver — Standalone Multi-Backend Zig GPU Compute Runtime for LLM Inference.
//!
//! Zero MLX dependency. High-level backend-agnostic API (`Context`, `Device`, `Stream`, `Buffer`,
//! `Arena`, `Tensor`, `Event`, `Encoder`, `ReplayGraph`, `CustomKernel`, `ops`) backed by a
//! pluggable Hardware Abstraction Layer (`backend/backend.zig`, `QS_BACKEND_ABI_VERSION = 8`):
//!   - `metal` (`quickmetal`): Apple Metal 3.2 / 4.x (NAX MPP) on macOS / Apple Silicon — live backend (built-in and plugin)
//!   - `cuda` (`quickcuda`): NVIDIA CUDA Driver + NVRTC on 64-bit Linux/WSL — live backend (built-in and plugin)
//!   - `rdna4_hsa` (`quickrdna4`): Direct AMD RDNA 4 (GFX12) over `/dev/kfd` HSA AQL + HSACO — portable VTable contract stub
//!   - `hip` (`quickhip`): AMD ROCm / HIP (AOT HSACO) — portable VTable contract stub

const std = @import("std");
const builtin = @import("builtin");

pub const backend = @import("backend/backend.zig");
pub const qd_observe = @import("qd_observe");
pub const capability = @import("capability");
pub const quickdevice = @import("quickdevice");
pub const qsenv = @import("qsenv");
pub const config = @import("config.zig");
pub const version = @import("version.zig");
pub const ext = @import("ext/root.zig");
pub const kernel_groups = struct {
    const kg_impl = @import("kernel_groups/registry.zig");
    pub const devmatch = kg_impl.devmatch;
    pub const MAX_IDENT_LEN = kg_impl.MAX_IDENT_LEN;
    pub const ContractVersion = kg_impl.ContractVersion;
    pub const KernelCapabilities = kg_impl.KernelCapabilities;
    pub const ProbeResult = kg_impl.ProbeResult;
    pub const KernelDescriptor = kg_impl.KernelDescriptor;
    pub const OpRequirement = kg_impl.OpRequirement;
    pub const KernelPin = kg_impl.KernelPin;
    pub const ResolveRequest = kg_impl.ResolveRequest;
    pub const OpHandle = kg_impl.OpHandle;
    pub const ResolvedKernel = kg_impl.ResolvedKernel;
    pub const DispatchTable = kg_impl.DispatchTable;
};
pub const mlx = @import("mlx_compat/api.zig");
pub const math_mode = @import("math_mode");
pub const kernel_abi = @import("quickgroup_common_header").kernel_abi;
pub const metal_units = @import("metal_units");
pub const op_contract = @import("op_contract");
pub const plugin_boundary = @import("plugin_boundary.zig");
pub const types = @import("types.zig");
pub const device_facts = @import("device_facts.zig");
pub const device = @import("device.zig");
pub const buffer = @import("buffer.zig");
pub const pool = @import("pool.zig");
pub const arena = @import("arena.zig");
pub const encoder = @import("encoder.zig");
pub const flush_policy = @import("flush_policy.zig");
pub const FlushPolicy = flush_policy.FlushPolicy;
pub const wave_engine = @import("wave_engine.zig");
pub const WaveEngine = wave_engine.WaveEngine;
pub const readback = @import("readback.zig");
pub const Readback = readback.Readback;
pub const lifecycle = struct {
    pub const handle = @import("lifecycle_handle");
    pub const hold = @import("lifecycle/hold.zig");
};
pub const Hold = lifecycle.hold.Hold;
pub const HoldContext = lifecycle.hold.HoldContext;
pub const ResidencyPolicy = lifecycle.hold.ResidencyPolicy;
pub const ResidencyState = lifecycle.hold.ResidencyState;
pub const EvictResult = lifecycle.hold.EvictResult;
pub const custom_kernel = @import("custom_kernel.zig");
pub const verify_readonly = @import("verify_readonly.zig");
pub const ops = @import("ops.zig");
pub const kv = @import("kv/root.zig");
pub const llm = @import("llm.zig");
pub const llm_ref = @import("llm_ref.zig");
pub const mlx_nax_gemm = @import("mlx_nax_gemm.zig");
pub const mlx_nax_qmm = @import("mlx_nax_qmm.zig");
pub const mlx_nax_sdpa = @import("mlx_nax_sdpa.zig");
pub const mlx_sdpa_stock = @import("mlx_sdpa_stock.zig");
pub const mlx_mxfp = @import("mlx_mxfp.zig");
pub const replay = @import("replay.zig");
pub const weights = @import("weights.zig");
pub const SafetensorsFile = weights.SafetensorsFile;
pub const ShardedSafetensors = weights.ShardedSafetensors;
pub const AlignedWeightArena = weights.AlignedWeightArena;

pub const BackendKind = backend.BackendKind;
pub const BackendRegistry = backend.registry;
pub const loadBackendPlugin = backend.registry.loadBackendPluginRecorded;
pub const discoverBackends = backend.registry.discoverBackends;
pub const discoverBackendsChecked = backend.registry.discoverBackendsChecked;
pub const discoveryFailureCount = backend.registry.discoveryFailureCount;
pub const lastDiscoveryError = backend.registry.lastDiscoveryError;
pub const MatrixAccel = backend.MatrixAccel;
pub const MemoryDomain = backend.MemoryDomain;
pub const KernelLanguage = backend.KernelLanguage;
pub const KernelBundle = backend.KernelBundle;
pub const FnConstants = backend.FnConstants;
pub const PrecompiledEntry = backend.PrecompiledEntry;

pub const Error = types.Error;
pub const DType = types.DType;
pub const MathMode = types.MathMode;
pub const MathOrder = types.MathOrder;
pub const defaultOrder = types.defaultOrder;
pub const setMathOrder = types.setMathOrder;
pub const Tensor = types.Tensor;
pub const DeviceFacts = device_facts.DeviceFacts;
pub const MemoryLedger = device_facts.MemoryLedger;
pub const Lease = device_facts.Lease;
pub const LeaseDomain = device_facts.LeaseDomain;
pub const LedgerSnapshot = device_facts.LedgerSnapshot;
pub const Device = device.Device;
pub const DeviceInfo = device.DeviceInfo;
pub const Stream = device.Stream;
pub const Queue = device.Queue;
pub const Event = device.Event;
pub const SharedEvent = device.SharedEvent;
pub const Pipeline = device.Pipeline;
pub const PipelineCache = device.PipelineCache;
pub const EnvConfig = qsenv.Config;
pub const Buffer = buffer.Buffer;
pub const GpuHold = buffer.GpuHold;
pub const MappedBacking = buffer.MappedBacking;
pub const WrapCache = buffer.WrapCache;
pub const MemPool = pool.MemPool;
pub const PooledBuf = pool.PooledBuf;
pub const WarmSpec = pool.WarmSpec;
pub const Arena = arena.Arena;
pub const ArenaMark = arena.ArenaMark;
pub const CommandBuffer = encoder.CommandBuffer;
pub const Encoder = encoder.Encoder;
pub const GpuTiming = encoder.GpuTiming;
pub const ReplayGraph = replay.ReplayGraph;

pub const lastError = device.lastError;
pub const lastEnvError = config.lastEnvError;
pub const f32ToBf16 = types.f32ToBf16;
pub const bf16ToF32 = types.bf16ToF32;

var g_next_queue_id: std.atomic.Value(u64) = .init(1);
var g_next_context_id: std.atomic.Value(u64) = .init(0);

fn nextQueueId() Error!u64 {
    while (true) {
        const cur = g_next_queue_id.load(.monotonic);
        if (cur == 0) return Error.QueueCreateFailed;
        const next: u64 = if (cur == std.math.maxInt(u64)) 0 else cur + 1;
        if (g_next_queue_id.cmpxchgWeak(cur, next, .monotonic, .monotonic) == null) return cur;
    }
}

/// Convenience runtime context bundling `Device`, `Stream` (`Queue`), `PipelineCache`,
/// `WrapCache`, and the per-context `HoldContext` (teardown handler drain & reuse gate).
pub const Context = struct {
    id: u64 = 0,
    allocator: std.mem.Allocator,
    dev: Device,
    queue: Stream,
    pipelines: PipelineCache,
    wraps: WrapCache,
    hold_ctx: *HoldContext,
    queue_id: u64 = 0,
    deinited: bool = false,

    /// Monotonic non-zero context identity (single owner for `PipelineCache` & lifetime handles, `#777`).
    pub fn nextId() u64 {
        return g_next_context_id.fetchAdd(1, .monotonic) + 1;
    }

    pub fn init(allocator: std.mem.Allocator) Error!Context {
        return initWithVTable(allocator, try backend.defaultVTableChecked());
    }

    pub fn initBackend(allocator: std.mem.Allocator, kind: BackendKind) Error!Context {
        return initWithVTable(allocator, try backend.getVTableChecked(kind));
    }

    /// Initialize a `Context` against a caller-supplied `backend.VTable` (e.g. a custom/wrapped
    /// plugin vtable or headless `backend.stubVTable`), owning a queue-bound `HoldContext`,
    /// `PipelineCache`, and `WrapCache` that tear down in `#528` S1/T01 order in `deinit()`.
    pub fn initWithVTable(allocator: std.mem.Allocator, vt: *const backend.VTable) Error!Context {
        var dev = try Device.initWithVTable(vt);
        errdefer dev.deinit();
        var stream = try dev.createStream();
        errdefer stream.deinit();
        return initFromDeviceAndStream(allocator, dev, stream);
    }

    /// Test-only `Context` initializer attaching a caller-owned test `DeviceFacts` without
    /// touching the process registry or host probe (compile error outside `builtin.is_test`).
    pub fn initForTest(
        allocator: std.mem.Allocator,
        vt: *const backend.VTable,
        facts: *DeviceFacts,
    ) Error!Context {
        comptime {
            if (!builtin.is_test) {
                @compileError("Context.initForTest may only be called in test builds");
            }
        }
        var dev = try Device.initForTest(vt, facts);
        errdefer dev.deinit();
        var stream = try dev.createStream();
        errdefer stream.deinit();
        return initFromDeviceAndStream(allocator, dev, stream);
    }

    /// Adopt an already-constructed `(dev, stream)` pair sharing the same `VTable` into a
    /// `Context` owning a fresh queue-bound `HoldContext`, `PipelineCache`, and `WrapCache`.
    /// On error (`dev.vt != stream.vt` or `OutOfMemory`), ownership of `dev` and `stream`
    /// remains with the caller; on success, `deinit()` releases both in `#528` S1/T01 order.
    pub fn initFromDeviceAndStream(
        allocator: std.mem.Allocator,
        dev: Device,
        stream: Stream,
    ) Error!Context {
        if (dev.vt != stream.vt) return Error.UnsupportedOperation;
        const qid = try nextQueueId();
        const hold_ctx = try HoldContext.createForQueue(
            stream.raw,
            stream.vt.residencyAdd,
            stream.vt.residencyRemove,
            stream.vt.residencyCommit,
            try dev.ledger(),
        );
        var ctx: Context = .{
            .id = Context.nextId(),
            .allocator = allocator,
            .dev = dev,
            .queue = stream,
            .pipelines = PipelineCache.init(allocator),
            .wraps = WrapCache.initWithVTableAndHoldContext(allocator, dev.vt, hold_ctx),
            .hold_ctx = hold_ctx,
            .queue_id = qid,
        };
        const ext_budget = device_facts.processExternalBudget();
        if (ext_budget > 0) {
            _ = ctx.applyMemoryBudget(ext_budget);
        }
        return ctx;
    }

    pub fn deinit(self: *Context) void {
        if (self.deinited) return;
        self.deinited = true;
        // Teardown order (S1 / #1121 M18): close owner gate FIRST (refusing new commits & draining
        // active `withOwner` sections), wait for all admitted completion handlers, then evict &
        // commit cached resident wraps directly on the idle queue before releasing wraps,
        // pipelines, queue, device, and finally dropping the Context's HoldContext ref.
        self.hold_ctx.closeOwner();
        self.hold_ctx.waitForInflightHandlers();
        self.wraps.deinitAtOwnerTeardown();
        self.pipelines.deinit();
        self.queue.deinit();
        self.dev.deinit();
        self.hold_ctx.destroy();
    }

    pub fn holdContext(self: *const Context) *HoldContext {
        return self.hold_ctx;
    }

    /// Process-unique monotonic queue identifier for single-queue KV ledger binding (`#225`).
    pub fn queueId(self: *const Context) u64 {
        return self.queue_id;
    }

    pub fn waitForInflightHandlers(self: *const Context) void {
        self.hold_ctx.waitForInflightHandlers();
    }

    pub fn beginCommandBuffer(self: *Context, unretained: bool) Error!CommandBuffer {
        return CommandBuffer.beginWithHoldContext(self.queue, unretained, self.hold_ctx);
    }

    pub fn createArena(self: *Context, capacity_bytes: usize) Error!Arena {
        return Arena.initWithHoldContext(self.dev, capacity_bytes, self.hold_ctx);
    }

    /// Create an `AlignedWeightArena` bound to this `Context` (`#635`, `#1121` P2).
    pub fn createAlignedWeightArena(self: *Context, allocator: std.mem.Allocator) AlignedWeightArena {
        return AlignedWeightArena.initWithContext(allocator, self);
    }

    /// Create a refcounted heap `MemPool` bound exclusively to this `Context`'s
    /// device, queue, and `HoldContext` (Teardown Clause 1a & Clause 2).
    pub fn createPool(self: *Context, allocator: std.mem.Allocator) Error!*MemPool {
        return MemPool.createForContext(allocator, self);
    }

    pub fn commitResidency(self: *Context) void {
        self.queue.commitResidency();
    }

    pub fn invalidateExternalRange(self: *Context, ptr: *const anyopaque, nbytes: usize) void {
        self.wraps.invalidateRange(ptr, nbytes);
    }

    pub fn allocBuffer(self: *Context, length: usize) Error!Buffer {
        return Buffer.allocWithHoldContext(self.dev, length, self.hold_ctx);
    }

    pub fn allocBufferDomain(self: *Context, length: usize, domain: MemoryDomain) Error!Buffer {
        return Buffer.allocDomainWithHoldContext(self.dev, length, domain, self.hold_ctx);
    }

    pub fn allocBufferWithPolicy(
        self: *Context,
        length: usize,
        policy: ResidencyPolicy,
        lease: ?*device_facts.Lease,
    ) Error!Buffer {
        const default_domain: MemoryDomain = if (self.dev.info.has_unified_memory) .unified_shared else .device_local;
        return Buffer.allocWithPolicy(self.dev, length, default_domain, self.hold_ctx, policy, lease);
    }

    pub fn deviceArchName(self: *const Context, out: []u8) []const u8 {
        return self.dev.archName(out);
    }

    /// Narrow this device's `MemoryLedger` allocation ceiling by an external host/server budget
    /// (`qsrv` `Open.memory_budget`, `#1028`). `budget_bytes == 0` clears the external cap.
    /// Returns the resulting effective allocation limit (never exceeds hardware `alloc_ceiling`).
    pub fn applyMemoryBudget(self: *Context, budget_bytes: u64) u64 {
        const led = self.hold_ctx.ledger orelse return budget_bytes;
        return led.setExternalBudget(budget_bytes);
    }

    /// Post-weight remaining headroom for KV/transient scheduling (`QbSchedulerConfig.memory_budget_bytes`):
    /// `ledger.allocHeadroom() -| fixed_scratch_bytes`.
    pub fn postWeightMemoryBudget(self: *const Context, fixed_scratch_bytes: u64) u64 {
        return self.hold_ctx.allocHeadroom() -| fixed_scratch_bytes;
    }
};

// Zig skips a file that no code uses. This import makes every build run the compile-time check of
// `op_contract.LEDGER_GOVERNED_KERNELS`, which replay relies on.
comptime {
    _ = @import("kv/kernels.zig");
}

test {
    _ = types;
    _ = plugin_boundary;
    _ = mlx.host_f64_ops;
    _ = mlx.host_view;
    _ = mlx.compile_kernel;
    _ = mlx.compile_trace;
    _ = mlx.fusion_match;
    _ = mlx.stock_copy;
    _ = mlx.stock_reduce;
    _ = mlx_nax_qmm;
    _ = mlx_nax_gemm;
    _ = ops;
    _ = ext.llm;
    _ = weights;
    _ = custom_kernel;
    _ = @import("cuda/tuning.zig");
    _ = backend.rdna4_hsa;
    _ = backend.metal;
}
