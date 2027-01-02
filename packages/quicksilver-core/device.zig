//! Quicksilver Backend-Agnostic Device, Stream (Queue), Event (SharedEvent), and PipelineCache.
//! Routes 100% of GPU calls through `backend.VTable` (Apple Metal today; pluggable CUDA & ROCm/HIP).

const std = @import("std");
const builtin = @import("builtin");
const qs_image_opts = @import("qs_image_opts");
const op_contract = @import("op_contract");
const quickdevice = @import("quickdevice");
const types = @import("types.zig");
const config = @import("config.zig");
const hal = @import("backend/backend.zig");
const device_facts = @import("device_facts.zig");
const aot_hook = @import("aot_hook.zig");
const Error = types.Error;
const MathMode = types.MathMode;

pub const BackendKind = hal.BackendKind;
pub const MatrixAccel = hal.MatrixAccel;
pub const MemoryDomain = hal.MemoryDomain;
pub const KernelLanguage = hal.KernelLanguage;
pub const KernelBundle = hal.KernelBundle;
pub const DeviceInfo = hal.DeviceInfo;
pub const FnConstants = hal.FnConstants;
pub const PrecompiledEntry = hal.PrecompiledEntry;

pub fn lastError() []const u8 {
    const env_err = config.lastEnvError();
    if (env_err.len > 0) return env_err;
    if (hal.defaultVTableChecked()) |vt| {
        const join_err = device_facts.lastJoinError();
        if (join_err.len > 0) return join_err;
        return vt.lastError();
    } else |_| {}
    return hal.lastDefaultError();
}

pub fn lastErrorFor(vt: *const hal.VTable) []const u8 {
    return vt.lastError();
}

pub const Device = struct {
    vt: *const hal.VTable,
    raw: *anyopaque,
    info: DeviceInfo,
    /// Immutable process-env snapshot captured at `Device` creation (no default value).
    env: config.Snapshot,
    /// Joined process-wide `DeviceFacts` entry (profile + memory ledger, #306 Slice B).
    facts: ?*device_facts.DeviceFacts = null,

    pub fn initDefault() Error!Device {
        var dev = try initWithVTable(try hal.defaultVTableChecked());
        if (dev.info.slc_exclusive_bytes == 0) {
            dev.info.slc_exclusive_bytes = hal.defaultResolvedSlcExclusiveBytes();
        }
        return dev;
    }

    pub fn initBackend(kind: BackendKind) Error!Device {
        return initWithVTable(try hal.getVTableChecked(kind));
    }

    /// Single-owner host builder for `hal.BackendConfig` passed to `VTable.deviceInitDefault`.
    /// Non-RDNA backends always receive `flags = 0`; `.rdna4_hsa` receives the encoded
    /// `QUICKSILVER_RDNA_BACKEND` + `ROCR_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` flags
    /// (resolved through `quickdevice.resolveAmdRuntimeOrdinals`) so `libquickrdna4` never
    /// reads process environment variables directly.
    fn backendConfigForKind(kind: BackendKind) Error!hal.BackendConfig {
        config.clearRuntimeEnvError();
        return switch (kind) {
            .rdna4_hsa => blk: {
                const amd_ords = quickdevice.resolveAmdRuntimeOrdinals(
                    try config.rocrVisibleDevices(),
                    try config.hipVisibleDevices(),
                );
                const kfd_ord: ?u16 = switch (amd_ords.kfd) {
                    .any => null,
                    .ordinal => |ord| ord,
                    .non_numeric => null,
                    .invalid_empty_rocr => {
                        config.setRuntimeEnvError(
                            "{s} is set but empty, so ROCr sees no GPU; unset it or give a GPU index",
                            .{quickdevice.visible_devices.rocr_env_name},
                        );
                        return Error.InvalidEnvValue;
                    },
                    .invalid_empty_hip => {
                        config.setRuntimeEnvError(
                            "{s} is set but empty, so HIP sees no GPU; unset it or give a GPU index",
                            .{quickdevice.visible_devices.hip_env_name},
                        );
                        return Error.InvalidEnvValue;
                    },
                    .invalid_hip => {
                        config.setRuntimeEnvError(
                            "{s} selects an invalid or out-of-range GPU index",
                            .{quickdevice.visible_devices.hip_env_name},
                        );
                        return Error.InvalidEnvValue;
                    },
                };
                break :blk .{
                    .flags = try hal.encodeRdnaBackendConfigFlagsResolved(
                        try config.rdnaBackend(),
                        kfd_ord,
                        amd_ords.kfd == .non_numeric,
                        amd_ords.aql_from_hip,
                    ),
                };
            },
            .hip => blk: {
                const amd_ords = quickdevice.resolveAmdRuntimeOrdinals(
                    try config.rocrVisibleDevices(),
                    try config.hipVisibleDevices(),
                );
                switch (amd_ords.kfd) {
                    .invalid_empty_rocr => {
                        config.setRuntimeEnvError(
                            "{s} is set but empty, so ROCr sees no GPU; unset it or give a GPU index",
                            .{quickdevice.visible_devices.rocr_env_name},
                        );
                        return Error.InvalidEnvValue;
                    },
                    .invalid_empty_hip => {
                        config.setRuntimeEnvError(
                            "{s} is set but empty, so HIP sees no GPU; unset it or give a GPU index",
                            .{quickdevice.visible_devices.hip_env_name},
                        );
                        return Error.InvalidEnvValue;
                    },
                    else => break :blk .{ .flags = 0 },
                }
            },
            .cuda => blk: {
                if (try config.cudaVisibleDevices()) |raw_cuda| {
                    if (std.mem.trim(u8, raw_cuda, " \t").len == 0) {
                        config.setRuntimeEnvError(
                            "{s} is set but empty, so CUDA sees no GPU; unset it or give a GPU index",
                            .{quickdevice.visible_devices.cuda_env_name},
                        );
                        return Error.InvalidEnvValue;
                    }
                }
                break :blk .{ .flags = 0 };
            },
            else => .{ .flags = 0 },
        };
    }

    /// Initializes a `Device` on `vt`, captures its immutable `config.Snapshot`, joins the opened
    /// hardware device to its probed `quickdevice` profile (`DeviceFacts`), and fills
    /// `info.max_buffer_bytes` and `info.recommended_working_set_bytes` from that profile.
    pub fn initWithVTable(vt: *const hal.VTable) Error!Device {
        device_facts.clearJoinDiag();
        const env = try config.snapshot();
        var info: DeviceInfo = .{};
        const backend_cfg = try backendConfigForKind(vt.kind);
        const raw = try vt.deviceInitDefault(backend_cfg, &info);
        errdefer vt.deviceRelease(raw);
        // Single host registration point (#1644): register embedded AOT metallibs at device
        // creation through the build-injected `aot_hook` so compile order never affects AOT
        // hits (including out-of-tree callers) while keeping `packages/quicksilver-core/` free of catalog imports.
        // Strict no-op on non-Metal / mock vtables and when precompile is disabled.
        try aot_hook.ensureRegistered(vt, raw, hal.effectiveMetalLangVer(info.api_version));
        const report: quickdevice.ProbeReport = .{
            .total_memory_bytes = info.memory_size_bytes,
            .max_buffer_bytes = if (info.backend == .metal) info.observation.max_buffer_length else info.max_buffer_bytes,
            .recommended_working_set_bytes = if (info.backend == .metal) info.observation.recommended_working_set_size else info.recommended_working_set_bytes,
        };
        const joined = try device_facts.joinForDevice(&info, hal.registry.isDynamicVTable(vt), report);
        joined.applyToDeviceInfo(&info);
        return .{ .vt = vt, .raw = raw, .info = info, .env = env, .facts = joined };
    }

    /// Test-only `Device` initializer attaching a caller-owned test `DeviceFacts` without
    /// touching the process registry or host probe (compile error outside `builtin.is_test`).
    pub fn initForTest(vt: *const hal.VTable, facts: *device_facts.DeviceFacts) Error!Device {
        comptime {
            if (!builtin.is_test) {
                @compileError("Device.initForTest may only be called in test builds");
            }
        }
        device_facts.clearJoinDiag();
        const env = try config.snapshot();
        var info: DeviceInfo = .{};
        const backend_cfg = try backendConfigForKind(vt.kind);
        const raw = try vt.deviceInitDefault(backend_cfg, &info);
        errdefer vt.deviceRelease(raw);
        facts.applyToDeviceInfo(&info);
        return .{ .vt = vt, .raw = raw, .info = info, .env = env, .facts = facts };
    }

    pub fn deviceFacts(self: Device) Error!*device_facts.DeviceFacts {
        return self.facts orelse Error.DeviceProfileMismatch;
    }

    pub fn pageSize(self: Device) Error!usize {
        const f = try self.deviceFacts();
        return f.pageSize();
    }

    pub fn maxBufferBytes(self: Device) Error!u64 {
        const f = try self.deviceFacts();
        return f.maxBufferBytes();
    }

    pub fn recommendedWorkingSetBytes(self: Device) Error!u64 {
        const f = try self.deviceFacts();
        return f.workingSetBytes() orelse Error.DeviceProfileMismatch;
    }

    pub fn ledger(self: Device) Error!*device_facts.MemoryLedger {
        const f = try self.deviceFacts();
        return &f.ledger;
    }

    /// The process default `MathOrder` (`types.setMathOrder` override, else `self.env`). Only the
    /// native entry points read it (`llm.Step.begin`); ops take the order as a parameter, and the
    /// `mlx_*` ABI always passes `.mlx`.
    pub inline fn defaultOrder(self: Device) types.MathOrder {
        return types.resolveMathOrder(self.env.math_order);
    }

    pub fn deinit(self: *Device) void {
        self.vt.deviceRelease(self.raw);
    }

    pub fn archName(self: Device, out: []u8) []const u8 {
        if (out.len == 0) return "";
        if (self.vt.deviceArchName) |f| return f(self.raw, out);
        return "";
    }

    pub fn startCapture(self: Device, path: [:0]const u8) Error!void {
        const f = self.vt.captureStart orelse return Error.UnsupportedOperation;
        return f(self.raw, path);
    }

    pub fn stopCapture(self: Device) void {
        if (self.vt.captureStop) |f| f(self.raw);
    }

    pub fn createStream(self: Device) Error!Stream {
        const raw = try self.vt.streamCreate(self.raw);
        return .{ .vt = self.vt, .raw = raw };
    }

    /// Alias for `createStream` (Metal queue naming convenience).
    pub fn createQueue(self: Device) Error!Stream {
        return self.createStream();
    }

    pub fn createEvent(self: Device) Error!Event {
        const raw = try self.vt.eventCreate(self.raw);
        return .{ .vt = self.vt, .raw = raw, .owned = true };
    }

    /// Alias for `createEvent` (Metal SharedEvent naming convenience).
    pub fn createSharedEvent(self: Device) Error!Event {
        return self.createEvent();
    }

    pub fn compileKernel(
        self: Device,
        lang: KernelLanguage,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
    ) Error!Pipeline {
        return self.compileKernelFc(lang, source, fn_name_z, math_mode, &.none);
    }

    /// A non-empty `fc` needs a backend with `kernelCompileFc`; any other backend refuses it.
    pub fn compileKernelFc(
        self: Device,
        lang: KernelLanguage,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
        fc: *const FnConstants,
    ) Error!Pipeline {
        const ck = if (fc.len == 0)
            try self.vt.kernelCompile(self.raw, lang, source, fn_name_z, math_mode)
        else blk: {
            const compile = self.vt.kernelCompileFc orelse return Error.UnsupportedOperation;
            break :blk try compile(self.raw, lang, source, fn_name_z, math_mode, fc);
        };
        return .{
            .vt = self.vt,
            .raw = ck.raw,
            .max_tg_threads = ck.max_threads_per_block,
            .simd_width = ck.warp_size,
            .static_tg_memory_bytes = ck.static_tg_memory_bytes,
            .written_slots = ck.written_slots,
            .math_mode = math_mode,
            .kernel_id = op_contract.pipelineKernelId(fn_name_z),
            .has_fn_consts = (fc.len > 0),
            .fn_consts_hash = if (fc.len > 0) PipelineCache.hashFnConstants(fc) else 0,
        };
    }

    pub fn compileBundle(self: Device, bundle: KernelBundle) Error!Pipeline {
        try bundle.preflight(self.vt.kind);
        const target = bundle.sourceFor(self.vt.kind) orelse return Error.UnsupportedOperation;
        return self.compileKernel(target.lang, target.src, bundle.fn_name_z, bundle.math_mode);
    }

    /// Metal convenience wrapper compiling an MSL source string directly.
    pub fn compilePipeline(
        self: Device,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
    ) Error!Pipeline {
        return self.compileKernel(.msl, source, fn_name_z, math_mode);
    }

    /// Register one precompiled shader library archive (`bytes`) with its `entries` manifest
    /// into the process-wide precompiled registry. `bytes` MUST remain valid for the lifetime
    /// of the process (e.g. static `@embedFile` storage). Every manifest entry resolves to the
    /// same shared backend library handle per `(dev, bytes, len)`.
    pub fn registerPrecompiledLibrary(
        self: Device,
        bytes: []const u8,
        entries: []const PrecompiledEntry,
    ) Error!void {
        const reg = self.vt.kernelRegisterPrecompiled orelse return Error.UnsupportedOperation;
        return reg(self.raw, bytes, entries);
    }

    /// Total number of runtime-compiled (JIT) shader libraries compiled by this backend process-wide.
    pub fn runtimeCompileCount(self: Device) u64 {
        const query = self.vt.kernelRuntimeCompileEntry orelse return 0;
        var total: u64 = 0;
        _ = query(self.raw, 0, &total, &.{});
        return total;
    }

    /// Copy the kernel function name recorded for the `index`-th runtime-compiled (JIT) shader
    /// into `out` and return the populated slice (empty if `index` is out of range or evicted).
    pub fn runtimeCompileName(self: Device, index: u64, out: []u8) []const u8 {
        const query = self.vt.kernelRuntimeCompileEntry orelse return "";
        var total: u64 = 0;
        return query(self.raw, index, &total, out);
    }

    /// Snapshot cursor into the process-wide runtime-compile log (`#1697`). Pair with
    /// `runtimeCompileCountForName` / `runtimeCompileCountForNames` so callers count only the
    /// specific kernel function name(s) they care about, unaffected by late background compiles.
    pub const RuntimeCompileMark = struct {
        start: u64,
    };

    pub const RuntimeCompileQueryError = error{
        /// More entries were recorded since `mark` than the ring buffer retains, so at least one
        /// kernel name was evicted before inspection.
        RuntimeCompileLogOverflow,
        /// A requested kernel name exceeds the runtime-compile name buffer capacity.
        RuntimeCompileNameTooLong,
    };

    pub fn markRuntimeCompiles(self: Device) RuntimeCompileMark {
        return .{ .start = self.runtimeCompileCount() };
    }

    /// Count runtime-compiled (JIT) shader libraries recorded since `mark` whose recorded
    /// function name equals any entry in `fn_names`. Fails closed on ring-buffer overflow.
    pub fn runtimeCompileCountForNames(
        self: Device,
        mark: RuntimeCompileMark,
        fn_names: []const []const u8,
    ) RuntimeCompileQueryError!u64 {
        var name_buf: [256]u8 = undefined;
        for (fn_names) |want| {
            if (want.len >= name_buf.len) return error.RuntimeCompileNameTooLong;
        }
        const query = self.vt.kernelRuntimeCompileEntry orelse return 0;
        var total: u64 = 0;
        _ = query(self.raw, 0, &total, &.{});
        if (total <= mark.start) return 0;
        var matched: u64 = 0;
        var idx: u64 = mark.start;
        while (idx < total) : (idx += 1) {
            var cur_total: u64 = 0;
            const recorded = query(self.raw, idx, &cur_total, &name_buf);
            if (recorded.len == 0) return error.RuntimeCompileLogOverflow;
            for (fn_names) |want| {
                if (std.mem.eql(u8, recorded, want)) {
                    matched += 1;
                    break;
                }
            }
        }
        return matched;
    }

    /// Count runtime-compiled (JIT) shader libraries recorded since `mark` whose recorded
    /// function name equals `fn_name`. Fails closed on ring-buffer overflow.
    pub fn runtimeCompileCountForName(
        self: Device,
        mark: RuntimeCompileMark,
        fn_name: []const u8,
    ) RuntimeCompileQueryError!u64 {
        return self.runtimeCompileCountForNames(mark, &.{fn_name});
    }
};

pub const Stream = struct {
    vt: *const hal.VTable,
    raw: *anyopaque,

    pub fn deinit(self: *Stream) void {
        self.vt.streamRelease(self.raw);
    }

    pub fn supportsResidency(self: Stream) bool {
        return self.vt.residencyAdd != null and
            self.vt.residencyRemove != null and
            self.vt.residencyCommit != null;
    }

    pub fn evictBufferResident(self: Stream, buf_raw: *anyopaque) void {
        if (!self.supportsResidency()) return;
        self.vt.residencyRemove.?(self.raw, buf_raw);
    }

    pub fn commitResidency(self: Stream) void {
        if (!self.supportsResidency()) return;
        self.vt.residencyCommit.?(self.raw);
    }

    /// Flush dirty residency registrations before an isolated `-Dverify-readonly-inputs` commit (#875).
    pub fn flushResidencyForVerify(vt: *const hal.VTable, queue_raw: *anyopaque) void {
        if (vt.residencyCommit) |rc| rc(queue_raw);
    }
};

pub const Queue = Stream;

pub const Event = struct {
    vt: *const hal.VTable,
    raw: *anyopaque,
    owned: bool,

    /// Bridge an external `id<MTLSharedEvent>` (e.g., `HostGpu.event_metal` on stock `mlx-serve`).
    /// Does NOT take ownership. Returns `UnsupportedOperation` on every backend except Metal.
    pub fn fromExternal(mtl_shared_event_ptr: usize) Error!Event {
        return fromExternalWithVTable(try hal.defaultVTableChecked(), mtl_shared_event_ptr);
    }

    pub fn fromExternalWithVTable(vt: *const hal.VTable, ptr: usize) Error!Event {
        switch (vt.kind) {
            .metal => {},
            // Their event slots take only what their own `eventCreate` returned, not a `CUevent` or `hipEvent_t`.
            .cuda, .hip, .rdna4_hsa => return Error.UnsupportedOperation,
        }
        if (ptr == 0) return Error.SharedEventOpFailed;
        return .{
            .vt = vt,
            .raw = @ptrFromInt(ptr),
            .owned = false,
        };
    }

    pub fn deinit(self: *Event) void {
        if (self.owned) {
            self.vt.eventRelease(self.raw);
        }
    }

    pub fn signaledValue(self: Event) u64 {
        return self.vt.eventValue(self.raw);
    }

    pub fn signalCpu(self: Event, value: u64) void {
        self.vt.eventSignalCpu(self.raw, value);
    }
};

pub const SharedEvent = Event;

pub const Pipeline = struct {
    vt: *const hal.VTable,
    raw: *anyopaque,
    max_tg_threads: u32,
    simd_width: u32,
    /// Static threadgroup memory length reported by the backend, or `null` when unavailable.
    static_tg_memory_bytes: ?u32,
    /// Bitmask of buffer binding slots (`0..30`) with write access reported by Metal reflection
    /// (`MTLPipelineOptionBindingInfo`), or `null` when reflection is unavailable.
    written_slots: ?u32 = null,
    /// Optional kernel entry name populated by `PipelineCache` when `-Dverify-readonly-inputs`
    /// is enabled so read-only violation diagnostics name the offending kernel (#875).
    verify_name: []const u8 = "",
    math_mode: MathMode,
    kernel_id: u64 = 0,
    /// True whenever this pipeline was compiled with one or more Metal function constants,
    /// regardless of whether it was created via `PipelineCache` or `Device.compileKernelFc`.
    /// `Encoder.bindPipeline` refuses any pipeline with `has_fn_consts == true`; callers must
    /// go through `quickgroup_fusion.params.bindSpecialized` / `Encoder.bindSpecializedPipeline`.
    has_fn_consts: bool = false,
    /// Wyhash digest of canonical `FnConstants.slice()` bytes when `has_fn_consts == true`.
    fn_consts_hash: u64 = 0,
    /// Non-null when compiled with one or more Metal function constants via `PipelineCache`.
    /// Points to the cache entry's immutable `FnConstants` snapshot so host bind checks can
    /// verify every specialized constant against runtime `Params` in all build modes.
    fn_consts: ?*const FnConstants = null,

    pub fn maxTotalThreadsPerThreadgroup(self: Pipeline) u32 {
        return self.max_tg_threads;
    }

    pub fn threadExecutionWidth(self: Pipeline) u32 {
        return self.simd_width;
    }

    pub fn staticThreadgroupMemoryLength(self: Pipeline) ?u32 {
        return self.static_tg_memory_bytes;
    }

    pub fn deinit(self: *Pipeline) void {
        self.vt.kernelRelease(self.raw);
    }
};

/// Thread-safe in-memory kernel/PSO cache with a lock-free 2-way set-associative fast table.
/// - Built-in `@embedFile` / `KernelBundle` shaders use `getOrCompileStatic` / `getOrCompileBundle`,
///   keyed by `(backend, lang, math_mode, source.ptr, source.len, fn_name)` (~40 bytes hashed instead
///   of 45-215 KiB per op) with lock-free atomic fast-table hits (~3-5 ns, zero mutex lock).
/// - Dynamic / heap-allocated shader sources (`getOrCompile` / `getOrCompileLang`, e.g. `custom_kernel`)
///   hash full source bytes via `hashKey` so freed/reused heap buffers never alias, while still
///   benefiting from lock-free fast-table hits.
const darwin_qos = if (builtin.os.tag == .macos) struct {
    const Pthread = *opaque {};
    const QOS_CLASS_USER_INITIATED: c_uint = 0x19;
    extern "c" fn pthread_self() Pthread;
    extern "c" fn qos_class_self() c_uint;
    extern "c" fn pthread_override_qos_class_start_np(
        thread: Pthread,
        qos_class: c_uint,
        relative_priority: c_int,
    ) ?*anyopaque;
    extern "c" fn pthread_override_qos_class_end_np(override: *anyopaque) c_int;
} else struct {};

pub const PipelineCache = struct {
    const FAST_SETS: usize = 512;
    const FAST_MASK: usize = FAST_SETS - 1;

    const CacheEntry = struct {
        key: u64,
        pipe: Pipeline,
        verify_name_owned: ?[]u8 = null,
        fn_consts_owned: FnConstants = .{},
    };

    /// Single-flight coordinator for one in-progress backend compile of `key`.
    /// Owned by `self.in_flight` while building, then destroyed by whichever thread
    /// (builder if `waiters == 0`, otherwise the last waking waiter) sees `waiters == 0`
    /// after `done == true` under `self.mu`.
    const InFlight = struct {
        cond: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
        owner_thread: if (builtin.os.tag == .macos) darwin_qos.Pthread else void,
        is_background: bool,
        done: bool = false,
        waiters: usize = 0,
        result: ?(Error!Pipeline) = null,
    };

    const FastSet = struct {
        w0: std.atomic.Value(usize) = .init(0),
        w1: std.atomic.Value(usize) = .init(0),
    };

    /// Process-wide count of active foreground `dev.compileKernelFc` misses (`#1477`).
    /// Background pre-warm pauses whenever `foregroundCompilingCount() > 0` so it never
    /// contends with a live foreground request inside `MTLCompilerService`.
    var g_fg_compiling: std.atomic.Value(u32) = .init(0);

    pub fn foregroundCompilingCount() u32 {
        return g_fg_compiling.load(.acquire);
    }

    /// Test-only seam to simulate an active foreground compile window for pre-warm backoff tests.
    pub fn enterForegroundCompileForTest() void {
        comptime {
            if (!builtin.is_test) @compileError("PipelineCache.enterForegroundCompileForTest is test-only");
        }
        _ = g_fg_compiling.fetchAdd(1, .acq_rel);
    }

    pub fn leaveForegroundCompileForTest() void {
        comptime {
            if (!builtin.is_test) @compileError("PipelineCache.leaveForegroundCompileForTest is test-only");
        }
        _ = g_fg_compiling.fetchSub(1, .release);
    }

    allocator: std.mem.Allocator,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    map: std.AutoHashMapUnmanaged(u64, *CacheEntry) = .{},
    in_flight: std.AutoHashMapUnmanaged(u64, *InFlight) = .{},
    fast_sets: [FAST_SETS]FastSet = @splat(.{}),
    singleflight_waits: std.atomic.Value(u64) = .init(0),
    bg_qos_boosts: std.atomic.Value(u64) = .init(0),

    pub fn init(allocator: std.mem.Allocator) PipelineCache {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *PipelineCache) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        for (&self.fast_sets) |*set| {
            set.w0.store(0, .monotonic);
            set.w1.store(0, .monotonic);
        }
        var it = self.map.valueIterator();
        while (it.next()) |entry_ptr| {
            const entry = entry_ptr.*;
            entry.pipe.deinit();
            if (entry.verify_name_owned) |nm| self.allocator.free(nm);
            self.allocator.destroy(entry);
        }
        self.map.deinit(self.allocator);
        self.in_flight.deinit(self.allocator);
        _ = std.c.pthread_mutex_unlock(&self.mu);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }

    pub fn hashFnConstants(fc: *const FnConstants) u64 {
        var h = std.hash.Wyhash.init(0xFC1695_0001);
        h.update(std.mem.sliceAsBytes(fc.slice()));
        return h.final();
    }

    pub fn hashKey(kind: BackendKind, lang: KernelLanguage, source: []const u8, fn_name: []const u8, math_mode: MathMode) u64 {
        return hashKeyFc(kind, lang, source, fn_name, math_mode, &.none);
    }

    /// `hashKey` plus the function-constant values; the empty set gives `hashKey`.
    pub fn hashKeyFc(
        kind: BackendKind,
        lang: KernelLanguage,
        source: []const u8,
        fn_name: []const u8,
        math_mode: MathMode,
        fc: *const FnConstants,
    ) u64 {
        var h = std.hash.Wyhash.init(0x5153_5053_4f32_0001); // "QSPSO2"
        h.update(&.{ @backingInt(kind), @backingInt(lang), @intCast(@backingInt(math_mode)) });
        const src_len: u64 = source.len;
        h.update(std.mem.asBytes(&src_len));
        h.update(source);
        const fn_len: u64 = fn_name.len;
        h.update(std.mem.asBytes(&fn_len));
        h.update(fn_name);
        h.update(std.mem.sliceAsBytes(fc.slice()));
        return h.final();
    }

    /// Fast O(fn_name.len) key for immutable static / `@embedFile` shader sources.
    /// Hashes `(kind, lang, math_mode, source.ptr, source.len, fn_name)` instead of scanning
    /// 45-215 KiB of shader text on every op dispatch.
    pub fn hashStaticKey(
        kind: BackendKind,
        lang: KernelLanguage,
        source: []const u8,
        fn_name: []const u8,
        math_mode: MathMode,
    ) u64 {
        return hashStaticKeyFc(kind, lang, source, fn_name, math_mode, &.none);
    }

    /// `hashStaticKey` plus the function-constant values; the empty set gives `hashStaticKey`.
    pub fn hashStaticKeyFc(
        kind: BackendKind,
        lang: KernelLanguage,
        source: []const u8,
        fn_name: []const u8,
        math_mode: MathMode,
        fc: *const FnConstants,
    ) u64 {
        var h = std.hash.Wyhash.init(0x5153_5053_4f53_0001); // "QSPSOS" (disjoint from "QSPSO2")
        const meta: [3]u8 = .{ @backingInt(kind), @backingInt(lang), @intCast(@backingInt(math_mode)) };
        h.update(&meta);
        const src_id: [2]u64 = .{
            @as(u64, @intFromPtr(source.ptr)),
            @as(u64, source.len),
        };
        h.update(std.mem.asBytes(&src_id));
        const fn_len: u64 = fn_name.len;
        h.update(std.mem.asBytes(&fn_len));
        h.update(fn_name);
        h.update(std.mem.sliceAsBytes(fc.slice()));
        return h.final();
    }

    inline fn fastLookup(self: *const PipelineCache, key: u64) ?Pipeline {
        const set_idx: usize = @intCast(key & FAST_MASK);
        const set = &self.fast_sets[set_idx];
        const p0 = set.w0.load(.acquire);
        if (p0 != 0) {
            const e0: *const CacheEntry = @ptrFromInt(p0);
            if (e0.key == key) return e0.pipe;
        }
        const p1 = set.w1.load(.acquire);
        if (p1 != 0) {
            const e1: *const CacheEntry = @ptrFromInt(p1);
            if (e1.key == key) return e1.pipe;
        }
        return null;
    }

    inline fn fastInsertLocked(self: *PipelineCache, key: u64, entry: *const CacheEntry) void {
        const set_idx: usize = @intCast(key & FAST_MASK);
        const set = &self.fast_sets[set_idx];
        const addr = @intFromPtr(entry);
        const cur0 = set.w0.load(.monotonic);
        if (cur0 == addr) return;
        if (cur0 == 0) {
            set.w0.store(addr, .release);
            return;
        }
        const cur1 = set.w1.load(.monotonic);
        if (cur1 == addr) return;
        if (cur1 == 0) {
            set.w1.store(addr, .release);
            return;
        }
        // Shift way 0 -> way 1 before updating way 0 so concurrent readers searching for cur0
        // still hit in way 1 if they race with the way 0 store. Entries remain immutable until deinit.
        set.w1.store(cur0, .release);
        set.w0.store(addr, .release);
    }

    fn getOrCompileByKey(
        self: *PipelineCache,
        dev: Device,
        key: u64,
        lang: KernelLanguage,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
        fc: *const FnConstants,
    ) Error!Pipeline {
        return self.getOrCompileByKeyMode(false, dev, key, lang, source, fn_name_z, math_mode, fc, null);
    }

    fn getOrCompileByKeyMode(
        self: *PipelineCache,
        comptime is_background: bool,
        dev: Device,
        key: u64,
        lang: KernelLanguage,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
        fc: *const FnConstants,
        compiled_new: ?*bool,
    ) Error!Pipeline {
        if (compiled_new) |cn| cn.* = false;
        if (self.fastLookup(key)) |cached| return cached;

        _ = std.c.pthread_mutex_lock(&self.mu);
        if (self.map.get(key)) |entry| {
            self.fastInsertLocked(key, entry);
            _ = std.c.pthread_mutex_unlock(&self.mu);
            return entry.pipe;
        }
        if (self.in_flight.get(key)) |flight| {
            // Single-flight join: wait on the active builder for this exact key without
            // holding `self.mu` across compile, so distinct keys proceed unblocked.
            flight.waiters += 1;
            _ = self.singleflight_waits.fetchAdd(1, .monotonic);
            const boost_bg = (comptime !is_background) and flight.is_background;
            var qos_override: ?*anyopaque = null;
            if (boost_bg) {
                _ = g_fg_compiling.fetchAdd(1, .acq_rel);
                if (comptime builtin.os.tag == .macos) {
                    const self_qos = darwin_qos.qos_class_self();
                    const target_qos = @max(self_qos, darwin_qos.QOS_CLASS_USER_INITIATED);
                    qos_override = darwin_qos.pthread_override_qos_class_start_np(flight.owner_thread, target_qos, 0);
                    if (qos_override != null) _ = self.bg_qos_boosts.fetchAdd(1, .monotonic);
                }
            }
            while (!flight.done) {
                _ = std.c.pthread_cond_wait(&flight.cond, &self.mu);
            }
            if (comptime builtin.os.tag == .macos) {
                if (qos_override) |ov| _ = darwin_qos.pthread_override_qos_class_end_np(ov);
            }
            if (boost_bg) _ = g_fg_compiling.fetchSub(1, .release);
            const res = flight.result.?;
            flight.waiters -= 1;
            const should_free = (flight.waiters == 0);
            _ = std.c.pthread_mutex_unlock(&self.mu);
            if (should_free) {
                _ = std.c.pthread_cond_destroy(&flight.cond);
                self.allocator.destroy(flight);
            }
            return res;
        }

        const flight = self.allocator.create(InFlight) catch {
            _ = std.c.pthread_mutex_unlock(&self.mu);
            return Error.OutOfMemory;
        };
        flight.* = .{
            .owner_thread = if (comptime builtin.os.tag == .macos) darwin_qos.pthread_self() else {},
            .is_background = is_background,
        };
        self.in_flight.put(self.allocator, key, flight) catch {
            _ = std.c.pthread_cond_destroy(&flight.cond);
            self.allocator.destroy(flight);
            _ = std.c.pthread_mutex_unlock(&self.mu);
            return Error.OutOfMemory;
        };
        _ = std.c.pthread_mutex_unlock(&self.mu);

        if (compiled_new) |cn| cn.* = true;
        if (comptime !is_background) _ = g_fg_compiling.fetchAdd(1, .acq_rel);
        const compile_res = dev.compileKernelFc(lang, source, fn_name_z, math_mode, fc);
        if (comptime !is_background) _ = g_fg_compiling.fetchSub(1, .release);

        _ = std.c.pthread_mutex_lock(&self.mu);
        const final_res: Error!Pipeline = blk: {
            var compiled = compile_res catch |err| break :blk err;
            const entry = self.allocator.create(CacheEntry) catch {
                compiled.deinit();
                break :blk Error.OutOfMemory;
            };
            const owned_name: ?[]u8 = if (comptime qs_image_opts.verify_readonly_inputs)
                self.allocator.dupe(u8, fn_name_z) catch {
                    self.allocator.destroy(entry);
                    compiled.deinit();
                    break :blk Error.OutOfMemory;
                }
            else
                null;
            if (owned_name) |nm| compiled.verify_name = nm;
            entry.* = .{
                .key = key,
                .pipe = compiled,
                .verify_name_owned = owned_name,
                .fn_consts_owned = fc.*,
            };
            if (fc.len > 0) {
                entry.pipe.fn_consts = &entry.fn_consts_owned;
                compiled.fn_consts = &entry.fn_consts_owned;
            }
            self.map.put(self.allocator, key, entry) catch {
                if (owned_name) |nm| self.allocator.free(nm);
                self.allocator.destroy(entry);
                compiled.deinit();
                break :blk Error.OutOfMemory;
            };
            self.fastInsertLocked(key, entry);
            break :blk compiled;
        };
        _ = self.in_flight.remove(key);
        flight.result = final_res;
        flight.done = true;
        const should_free = (flight.waiters == 0);
        if (!should_free) {
            _ = std.c.pthread_cond_broadcast(&flight.cond);
        }
        _ = std.c.pthread_mutex_unlock(&self.mu);
        if (should_free) {
            _ = std.c.pthread_cond_destroy(&flight.cond);
            self.allocator.destroy(flight);
        }
        return final_res;
    }

    /// Background pre-warm variant of `getOrCompileStaticFc` (`#1477`): never increments
    /// `g_fg_compiling` and never holds `self.mu` across backend library open / PSO creation.
    /// If a foreground caller arrives for the same in-flight key, it joins this build and
    /// temporarily boosts the background thread's QoS class rather than compiling a duplicate.
    pub fn getOrCompileStaticFcBackground(
        self: *PipelineCache,
        dev: Device,
        lang: KernelLanguage,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
        fc: *const FnConstants,
    ) Error!Pipeline {
        const key = hashStaticKeyFc(dev.vt.kind, lang, source, fn_name_z, math_mode, fc);
        return self.getOrCompileByKeyMode(true, dev, key, lang, source, fn_name_z, math_mode, fc, null);
    }

    /// MSL convenience entry point that also reports whether this call executed a backend
    /// compile (`compiled_new.* == true`) vs hit the cache or joined an in-flight build.
    pub fn getOrCompileTracked(
        self: *PipelineCache,
        dev: Device,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
        compiled_new: *bool,
    ) Error!Pipeline {
        const key = hashKey(dev.vt.kind, .msl, source, fn_name_z, math_mode);
        return self.getOrCompileByKeyMode(false, dev, key, .msl, source, fn_name_z, math_mode, &.none, compiled_new);
    }

    pub fn singleFlightWaitCount(self: *const PipelineCache) u64 {
        return self.singleflight_waits.load(.monotonic);
    }

    pub fn backgroundQosBoostCount(self: *const PipelineCache) u64 {
        return self.bg_qos_boosts.load(.monotonic);
    }

    pub fn getOrCompileLang(
        self: *PipelineCache,
        dev: Device,
        lang: KernelLanguage,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
    ) Error!Pipeline {
        return self.getOrCompileLangFc(dev, lang, source, fn_name_z, math_mode, &.none);
    }

    pub fn getOrCompileLangFc(
        self: *PipelineCache,
        dev: Device,
        lang: KernelLanguage,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
        fc: *const FnConstants,
    ) Error!Pipeline {
        const key = hashKeyFc(dev.vt.kind, lang, source, fn_name_z, math_mode, fc);
        return self.getOrCompileByKey(dev, key, lang, source, fn_name_z, math_mode, fc);
    }

    /// Zero-full-source-hash lookup/compile for immutable static / `@embedFile` shader sources.
    /// Callers MUST guarantee `source` stays immutable at its address for the lifetime of the
    /// `PipelineCache` (for temporary/heap sources, use `getOrCompileLang` / `getOrCompile`).
    pub fn getOrCompileStatic(
        self: *PipelineCache,
        dev: Device,
        lang: KernelLanguage,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
    ) Error!Pipeline {
        return self.getOrCompileStaticFc(dev, lang, source, fn_name_z, math_mode, &.none);
    }

    /// `getOrCompileStatic` for a function specialized with `fc`; each distinct set is its own entry.
    pub fn getOrCompileStaticFc(
        self: *PipelineCache,
        dev: Device,
        lang: KernelLanguage,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
        fc: *const FnConstants,
    ) Error!Pipeline {
        const key = hashStaticKeyFc(dev.vt.kind, lang, source, fn_name_z, math_mode, fc);
        return self.getOrCompileByKey(dev, key, lang, source, fn_name_z, math_mode, fc);
    }

    /// What identifies a pipeline of an immutable static source (see `getOrCompileStatic`).
    pub const StaticKey = struct { source: []const u8, name: [:0]const u8, math_mode: MathMode };

    /// The pipeline if it was compiled before.
    pub fn findStatic(self: *PipelineCache, dev: Device, lang: KernelLanguage, k: StaticKey) ?Pipeline {
        return self.findStaticFc(dev, lang, k, &.none);
    }

    /// The specialized pipeline if it was compiled before with exact constant set `fc`.
    pub fn findStaticFc(
        self: *PipelineCache,
        dev: Device,
        lang: KernelLanguage,
        k: StaticKey,
        fc: *const FnConstants,
    ) ?Pipeline {
        return self.find(hashStaticKeyFc(dev.vt.kind, lang, k.source, k.name, k.math_mode, fc));
    }

    /// The specialized bundle pipeline if it was compiled before with exact constant set `fc`.
    pub fn findBundleFc(
        self: *PipelineCache,
        dev: Device,
        bundle: KernelBundle,
        fc: *const FnConstants,
    ) ?Pipeline {
        const target = bundle.sourceFor(dev.vt.kind) orelse return null;
        return self.findStaticFc(dev, target.lang, .{
            .source = target.src,
            .name = bundle.fn_name_z,
            .math_mode = bundle.math_mode,
        }, fc);
    }

    /// Request-path lookup for a specialized bundle pipeline that MUST have been compiled
    /// at model load via `getOrCompileBundleFc`. Never compiles; returns
    /// `Error.PipelineNotPrepared` on a miss so dispatch paths cannot build pipelines
    /// inside a request.
    pub fn requireBundleFc(
        self: *PipelineCache,
        dev: Device,
        bundle: KernelBundle,
        fc: *const FnConstants,
    ) Error!Pipeline {
        return self.findBundleFc(dev, bundle, fc) orelse Error.PipelineNotPrepared;
    }

    /// The pipeline of a key from `hashKey` or `hashStaticKey` if it was compiled before.
    pub fn find(self: *PipelineCache, key: u64) ?Pipeline {
        if (self.fastLookup(key)) |cached| return cached;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        const entry = self.map.get(key) orelse return null;
        self.fastInsertLocked(key, entry);
        return entry.pipe;
    }

    pub fn getOrCompileBundle(
        self: *PipelineCache,
        dev: Device,
        bundle: KernelBundle,
    ) Error!Pipeline {
        return self.getOrCompileBundleFc(dev, bundle, &.none);
    }

    /// Model-load entry point: `getOrCompileBundle` specialized with Metal function constants
    /// `fc`; each distinct constant set hashes to its own cache entry.
    ///
    /// Callers MUST compile specialized pipelines at model load from the prebuilt `.metallib`
    /// (`rt_jit == 0`), never on a request/dispatch path. Request paths must use
    /// `requireBundleFc` (or `quickgroup_fusion.params.requireAndBindSpecialized`), which
    /// cannot compile and fails closed with `Error.PipelineNotPrepared` on a miss.
    pub fn getOrCompileBundleFc(
        self: *PipelineCache,
        dev: Device,
        bundle: KernelBundle,
        fc: *const FnConstants,
    ) Error!Pipeline {
        const target = bundle.sourceFor(dev.vt.kind) orelse return Error.UnsupportedOperation;
        return self.getOrCompileStaticFc(dev, target.lang, target.src, bundle.fn_name_z, bundle.math_mode, fc);
    }

    /// Background model-load pre-warm variant of `getOrCompileBundleFc` (`#1477`).
    /// Never call on a request/dispatch path; use `requireBundleFc` there instead.
    pub fn getOrCompileBundleFcBackground(
        self: *PipelineCache,
        dev: Device,
        bundle: KernelBundle,
        fc: *const FnConstants,
    ) Error!Pipeline {
        const target = bundle.sourceFor(dev.vt.kind) orelse return Error.UnsupportedOperation;
        return self.getOrCompileStaticFcBackground(dev, target.lang, target.src, bundle.fn_name_z, bundle.math_mode, fc);
    }

    /// MSL convenience entry point (Metal backend).
    pub fn getOrCompile(
        self: *PipelineCache,
        dev: Device,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
    ) Error!Pipeline {
        return self.getOrCompileLang(dev, .msl, source, fn_name_z, math_mode);
    }

    /// MSL convenience entry point with function constants (Metal backend).
    pub fn getOrCompileFc(
        self: *PipelineCache,
        dev: Device,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
        fc: *const FnConstants,
    ) Error!Pipeline {
        return self.getOrCompileLangFc(dev, .msl, source, fn_name_z, math_mode, fc);
    }

    pub fn count(self: *PipelineCache) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.map.count();
    }
};

test "Event.fromExternal (#2363): only Metal takes a native event" {
    const native: usize = 0x1000;
    for ([_]*const hal.VTable{ &hal.cuda.vtable, &hal.hip.vtable, &hal.rdna4_hsa.vtable }) |vt| {
        try std.testing.expectError(error.UnsupportedOperation, Event.fromExternalWithVTable(vt, native));
    }
    const ev = try Event.fromExternalWithVTable(&hal.metal.vtable, native);
    try std.testing.expectEqual(native, @intFromPtr(ev.raw));
    try std.testing.expect(!ev.owned);
    try std.testing.expectError(error.SharedEventOpFailed, Event.fromExternalWithVTable(&hal.metal.vtable, 0));
}
