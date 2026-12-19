//! Deterministic in-process fake-device backend implementing `backend.VTable` (#307, H3).
//!
//! Test-only module: never exported from the public library root. Device capabilities and
//! profile facts come from `quickdevice` (fixtures parsed with `parseProfileYaml` and catalog
//! entries applied with `applyCatalogEntry`); `FakeConfig` holds only fake-only knobs (page
//! size, allocation budget, fault toggles, commit holding).
//!
//! Metal and CUDA presets mirror the contract of the shipped backend they stand in for (wrap
//! support, memory domains, kernel languages, timeline rules, optional hooks); a drift-guard test
//! compares their optional hooks against `qs.backend.metal.vtable` / `qs.backend.cuda.vtable`.
//! HIP and RDNA4 presets are provisional assumptions for the backends in `#310` (no shipped
//! backend exists behind them yet). Handles are generation-tagged and table-allocated: a double
//! release, a use after release or an invalid handle is recorded as a violation and refused with
//! a deterministic error; `deinit` panics in tests while any leak or violation remains.

const std = @import("std");
const builtin = @import("builtin");
const qs = @import("quicksilver");
const qd = @import("quickdevice");
const types = qs.types;
const hal = qs.backend;
const Error = types.Error;
const MathMode = types.MathMode;

const apple10_yaml = @embedFile("fixture_apple10_yaml");
const gfx1201_yaml = @embedFile("fixture_gfx1201_yaml");

/// Provisional GB10 profile owned by the fake until quickdevice ships a GB10 entry (#321).
/// Only keys `quickdevice.parseProfileYaml` parses are present.
const provisional_gb10_yaml =
    \\schema_version: 1
    \\name: nvidia-gb10
    \\device_id: nvidia-gb10
    \\chip: "NVIDIA GB10"
    \\vendor: nvidia
    \\arch: arm64
    \\os: linux
    \\gpu_family: sm_121
    \\endpoints: [cuda, cpu]
    \\gpu_cores: 48
    \\cpu_cores: 20
    \\vram_gb: 128
    \\unified_memory: true
    \\memory_bandwidth_gbs: 273
    \\shared_mem_kb: 48
    \\max_threads_per_group: 1024
    \\driver_version: "CUDA 13.0"
    \\runtime_abi: qs-1
    \\features: [fp4, fp8, bf16, fp16, int8, tma, tensor_cores, flash_attn]
;

/// Provisional Strix Halo (gfx1151) profile owned by the fake until quickdevice ships a
/// gfx1151 entry (#321). Only keys `quickdevice.parseProfileYaml` parses are present.
const provisional_gfx1151_yaml =
    \\schema_version: 1
    \\name: amd-strix-halo-gfx1151
    \\device_id: amd-strix-halo-gfx1151
    \\chip: "AMD Radeon 8060S"
    \\vendor: amd
    \\arch: x86_64
    \\os: linux
    \\gpu_family: gfx1151
    \\endpoints: [hip, cpu]
    \\gpu_cores: 40
    \\cpu_cores: 32
    \\vram_gb: 128
    \\unified_memory: true
    \\memory_bandwidth_gbs: 256
    \\shared_mem_kb: 64
    \\max_threads_per_group: 1024
    \\driver_version: "ROCm 6.4"
    \\runtime_abi: qs-1
    \\features: [rdna35, wmma_bf16, bf16, fp16, int8, wave32, flash_attn]
;

pub const PageSize = enum(u32) {
    p4k = 4 * 1024,
    p16k = 16 * 1024,
    p64k = 64 * 1024,

    pub fn bytes(self: PageSize) usize {
        return @backingInt(self);
    }
};

/// Where a preset's device facts come from. `yaml` is parsed by `quickdevice.parseProfileYaml`;
/// `catalog_id` is an exact `quickdevice` catalog `device_id` used to fill missing fields.
pub const ProfileSource = struct {
    yaml: ?[]const u8 = null,
    catalog_id: ?[]const u8 = null,
    /// Driver version used when the parsed profile carries none (catalog-only entries).
    driver_version: ?[]const u8 = null,
    /// True while quickdevice does not yet ship a catalog/fixture entry for this device.
    provisional: bool = false,
};

/// Built-in target matrix presets.
pub const Preset = enum {
    metal_m5,
    cuda_gb10,
    cuda_discrete,
    rdna_strix_halo,
    rdna4_discrete,

    pub const all = [_]Preset{ .metal_m5, .cuda_gb10, .cuda_discrete, .rdna_strix_halo, .rdna4_discrete };

    pub fn source(self: Preset) ProfileSource {
        return switch (self) {
            .metal_m5 => .{ .yaml = apple10_yaml },
            .cuda_gb10 => .{ .yaml = provisional_gb10_yaml, .provisional = true },
            .cuda_discrete => .{ .catalog_id = "nvidia-rtx-5090", .driver_version = "CUDA 13.0" },
            .rdna_strix_halo => .{ .yaml = provisional_gfx1151_yaml, .provisional = true },
            .rdna4_discrete => .{ .yaml = gfx1201_yaml, .catalog_id = "amd-rx-9070-xt-rdna4" },
        };
    }

    pub fn config(self: Preset) FakeConfig {
        return .{
            .source = self.source(),
            .page_size = if (self == .metal_m5) .p16k else .p4k,
        };
    }

    pub fn provisional(self: Preset) bool {
        return self.source().provisional;
    }
};

pub const FakeConfig = struct {
    source: ProfileSource = .{},
    page_size: PageSize = .p16k,
    /// Fake-only admission cap on total allocated bytes (page-rounded); null = unlimited.
    alloc_budget_bytes: ?usize = null,
    /// Refuse kernel sources larger than this.
    max_kernel_source_bytes: usize = std.math.maxInt(usize),
    /// When true, command signals stay held until `releaseHeld()` simulates async completion.
    hold_commits: bool = false,
};

const TimelineMode = enum { deferred, single_producer_value_checked };

/// Behavioural contract of the real backend each preset stands in for.
pub const Contract = struct {
    wrap: bool,
    langs: []const hal.KernelLanguage,
    host_pinned: bool,
    concurrent_encode: bool,
    enc_set_buffers: bool,
    enc_replay_batch: bool,
    graphs: bool,
    /// Mirror `metal.zig`: every allocation is unified_shared with a host pointer.
    metal_like: bool = false,
    /// Whether a `device_local` allocation exposes `host_ptr` on a unified-memory device.
    device_local_host_visible: bool = false,
    timeline: TimelineMode,
    /// True for HIP and RDNA4: provisional assumptions for `#310`, not parity with a shipped backend.
    provisional: bool = false,
    /// Mirror `cuda.zig` `setShared`: any shared-memory slot other than 0 is refused.
    shared_mem_slot_zero: bool = false,
    /// Mirror `metal.zig` `bufferAlloc`: a zero-length request allocates this many bytes (0 = refused).
    zero_alloc_len: usize = 0,
};

pub fn contractFor(kind: hal.BackendKind) Contract {
    return switch (kind) {
        .metal => .{
            .wrap = true,
            .langs = &[_]hal.KernelLanguage{ .msl, .metallib },
            .host_pinned = true,
            .concurrent_encode = true,
            .enc_set_buffers = true,
            .enc_replay_batch = true,
            .graphs = false,
            .metal_like = true,
            .device_local_host_visible = true,
            .timeline = .deferred,
            .provisional = false,
            .shared_mem_slot_zero = false,
            .zero_alloc_len = 16,
        },
        .cuda => .{
            .wrap = false,
            .langs = &[_]hal.KernelLanguage{ .cuda_c, .ptx },
            .host_pinned = false,
            .concurrent_encode = false,
            .enc_set_buffers = false,
            .enc_replay_batch = false,
            .graphs = false,
            .metal_like = false,
            .device_local_host_visible = false,
            .timeline = .single_producer_value_checked,
            .provisional = false,
            .shared_mem_slot_zero = true,
            .zero_alloc_len = 0,
        },
        // Provisional assumptions for the HIP backend (#310); no shipped backend yet.
        .hip => .{
            .wrap = true,
            .langs = &[_]hal.KernelLanguage{.hip_c},
            .host_pinned = true,
            .concurrent_encode = false,
            .enc_set_buffers = false,
            .enc_replay_batch = false,
            .graphs = false,
            .metal_like = false,
            .device_local_host_visible = true,
            .timeline = .single_producer_value_checked,
            .provisional = true,
            .shared_mem_slot_zero = true,
            .zero_alloc_len = 0,
        },
        // Provisional assumptions for the direct RDNA4 HSA backend (#310); no shipped backend yet.
        .rdna4_hsa => .{
            .wrap = false,
            .langs = &[_]hal.KernelLanguage{.hsaco},
            .host_pinned = true,
            .concurrent_encode = false,
            .enc_set_buffers = false,
            .enc_replay_batch = false,
            .graphs = false,
            .metal_like = false,
            .device_local_host_visible = false,
            .timeline = .single_producer_value_checked,
            .provisional = true,
            .shared_mem_slot_zero = true,
            .zero_alloc_len = 0,
        },
    };
}

fn langAllowed(contract: Contract, lang: hal.KernelLanguage) bool {
    for (contract.langs) |l| {
        if (l == lang) return true;
    }
    return false;
}

pub const AllocRecord = struct {
    len: usize,
    domain: hal.MemoryDomain,
    ptr: usize,
};

pub const KernelRecord = struct {
    lang: hal.KernelLanguage,
    fn_name_buf: [64]u8 = @splat(0),
    fn_name_len: usize = 0,
    math_mode: MathMode,
    source_sha256: [32]u8,
    source_len: usize,

    pub fn fnName(self: *const KernelRecord) []const u8 {
        return self.fn_name_buf[0..self.fn_name_len];
    }
};

pub const DispatchRecord = struct {
    kernel: *anyopaque,
    grid: [3]u32,
    tg: [3]u32,
    use_threadgroups: bool,
    stream_id: u64,
};

pub const BarrierRecord = struct {
    stream_id: u64,
};

pub const CopyRecord = struct {
    direction: enum { h2d, d2h },
    stream_id: u64,
    buf: *anyopaque,
    offset: usize,
    len: usize,
};

pub const EventRecord = struct {
    event: *anyopaque,
    value: u64,
    kind: enum { cpu_signal, cmd_signal, cmd_wait },
    stream_id: u64,
};

pub const GraphKind = enum { instantiate, launch, release };

pub const GraphRecord = struct {
    kind: GraphKind,
    graph: *anyopaque = undefined,
    stream_id: u64 = 0,
    patch_tensors: usize = 0,
};

pub const CommandRecord = struct {
    stream_id: u64,
    unretained: bool,
    dispatches: usize,
    barriers: usize,
    signals: usize,
    waits: usize,
};

pub const ViolationKind = enum { double_release, use_after_release, invalid_handle, registry_full };

pub const Violation = struct {
    kind: ViolationKind,
    what: []const u8,
};

const TAG_BUFFER: u8 = 1;
const TAG_KERNEL: u8 = 2;
const TAG_STREAM: u8 = 3;
const TAG_EVENT: u8 = 4;
const TAG_CMD: u8 = 5;
const TAG_GRAPH: u8 = 6;

fn rawTag(h: usize) u8 {
    return @intCast((h >> 20) & 0xFF);
}

fn rawSerial(h: usize) u32 {
    return @intCast((h >> 28) & 0xFFFFF);
}

fn Table(comptime T: type, comptime tag: u8) type {
    return struct {
        const Self = @This();
        const Slot = struct { gen: u16, ptr: ?*T };
        const Lookup = union(enum) { found: *T, stale, cross_device, wrong_kind, invalid };
        const Release = union(enum) { released: *T, double_release, use_after_release };

        allocator: std.mem.Allocator,
        slots: std.ArrayListUnmanaged(Slot) = .empty,
        free: std.ArrayListUnmanaged(usize) = .empty,
        live: usize = 0,

        fn alloc(self: *Self, serial: u32, obj: *T) Error!*anyopaque {
            var idx: usize = undefined;
            if (self.free.pop()) |fidx| {
                idx = fidx;
                var gen = self.slots.items[idx].gen +% 1;
                if (gen == 0) gen = 1;
                self.slots.items[idx] = .{ .gen = gen, .ptr = obj };
            } else {
                idx = self.slots.items.len;
                if (idx + 1 >= (1 << 20)) return Error.OutOfMemory;
                self.slots.append(self.allocator, .{ .gen = 1, .ptr = obj }) catch return Error.OutOfMemory;
            }
            const gen = self.slots.items[idx].gen;
            const h: usize = (idx + 1) | (@as(usize, tag) << 20) | (@as(usize, serial & 0xFFFFF) << 28) | (@as(usize, gen) << 48);
            self.live += 1;
            return @ptrFromInt(h);
        }

        fn lookup(self: *Self, serial: u32, raw: *anyopaque) Lookup {
            const h: usize = @intFromPtr(raw);
            if (h == 0) return .invalid;
            const idx_plus1 = h & 0xFFFFF;
            if (idx_plus1 == 0) return .invalid;
            if (rawSerial(h) != (serial & 0xFFFFF)) return .cross_device;
            if (rawTag(h) != tag) return .wrong_kind;
            const idx = idx_plus1 - 1;
            if (idx >= self.slots.items.len) return .stale;
            const slot = self.slots.items[idx];
            if (slot.gen != @as(u16, @intCast((h >> 48) & 0xFFFF))) return .stale;
            const ptr = slot.ptr orelse return .stale;
            return .{ .found = ptr };
        }

        fn release(self: *Self, serial: u32, raw: *anyopaque) Release {
            const h: usize = @intFromPtr(raw);
            if (h == 0) return .use_after_release;
            const idx_plus1 = h & 0xFFFFF;
            if (idx_plus1 == 0 or rawTag(h) != tag or rawSerial(h) != (serial & 0xFFFFF)) return .use_after_release;
            const idx = idx_plus1 - 1;
            if (idx >= self.slots.items.len) return .use_after_release;
            const slot = &self.slots.items[idx];
            if (slot.gen != @as(u16, @intCast((h >> 48) & 0xFFFF))) return .double_release;
            const ptr = slot.ptr orelse return .double_release;
            slot.ptr = null;
            self.free.append(self.allocator, idx) catch {};
            self.live -= 1;
            return .{ .released = ptr };
        }

        fn deinit(self: *Self) void {
            self.slots.deinit(self.allocator);
            self.free.deinit(self.allocator);
            self.live = 0;
        }
    };
}

const KernelObj = struct {
    max_threads_per_block: u32,
    warp_size: u32,
};

const BufferObj = struct {
    backing: [*]u8,
    len: usize,
    alloc_len: usize,
    owned: bool,
    domain: hal.MemoryDomain,
    host_visible: bool,
    refs: usize = 1,
};

const StreamObj = struct {
    id: u64,
};

const EventObj = struct {
    value: u64 = 0,
    producer: ?u64 = null,
};

const GraphObj = struct {
    launches: usize = 0,
};

const WaitRec = struct {
    event: *anyopaque,
    value: u64,
};

const SignalRec = struct {
    event: *anyopaque,
    value: u64,
};

const CmdObj = struct {
    stream_id: u64,
    unretained: bool,
    encoding: bool = false,
    committed: bool = false,
    failed: ?Error = null,
    pending_kernel_handle: ?*anyopaque = null,
    waits: std.ArrayListUnmanaged(WaitRec) = .empty,
    signals: std.ArrayListUnmanaged(SignalRec) = .empty,
    dispatches: usize = 0,
    barriers: usize = 0,
};

var g_last_error_buf: [256]u8 = @splat(0);
var g_last_error_len: usize = 0;
var g_active_device: ?*FakeDevice = null;
var g_next_serial: std.atomic.Value(u32) = .init(1);
var g_devices: [32]?*FakeDevice = @splat(null);
/// Violations recorded when no owning device could be resolved from the handle (wrong tag,
/// unknown serial, or registry overflow). Folded into `FakeDevice.isClean()` and `destroy`.
var g_orphan_violations: usize = 0;

fn setGlobalError(msg: []const u8) void {
    const n = @min(msg.len, g_last_error_buf.len);
    @memcpy(g_last_error_buf[0..n], msg[0..n]);
    g_last_error_len = n;
}

fn recordOrphanViolation(kind: ViolationKind, what: []const u8) void {
    g_orphan_violations += 1;
    var buf: [128]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, "violation: {s} ({s})", .{ @tagName(kind), what }) catch "violation";
    setGlobalError(s);
}

pub fn orphanViolationCount() usize {
    return g_orphan_violations;
}

fn deviceBySerial(serial: u32) ?*FakeDevice {
    for (g_devices) |ent| {
        if (ent) |d| {
            if ((d.serial & 0xFFFFF) == serial) return d;
        }
    }
    return null;
}

fn registerDevice(self: *FakeDevice) Error!void {
    for (g_devices) |ent| {
        if (ent == self) return;
    }
    for (&g_devices) |*ent| {
        if (ent.* == null) {
            ent.* = self;
            return;
        }
    }
    self.recordViolation(.registry_full, "device registry");
    return Error.OutOfMemory;
}

/// Device state. The VTable's `*anyopaque` device handle points here.
pub const FakeDevice = struct {
    allocator: std.mem.Allocator,
    serial: u32,
    config: FakeConfig,
    contract: Contract,
    profile: qd.DeviceProfile,
    info: hal.DeviceInfo,
    host: std.mem.Allocator = std.heap.page_allocator,

    buffer_tbl: Table(BufferObj, TAG_BUFFER),
    kernel_tbl: Table(KernelObj, TAG_KERNEL),
    stream_tbl: Table(StreamObj, TAG_STREAM),
    event_tbl: Table(EventObj, TAG_EVENT),
    cmd_tbl: Table(CmdObj, TAG_CMD),
    graph_tbl: Table(GraphObj, TAG_GRAPH),

    allocs: std.ArrayListUnmanaged(AllocRecord) = .empty,
    kernels: std.ArrayListUnmanaged(KernelRecord) = .empty,
    dispatches: std.ArrayListUnmanaged(DispatchRecord) = .empty,
    barriers: std.ArrayListUnmanaged(BarrierRecord) = .empty,
    copies: std.ArrayListUnmanaged(CopyRecord) = .empty,
    events: std.ArrayListUnmanaged(EventRecord) = .empty,
    graphs: std.ArrayListUnmanaged(GraphRecord) = .empty,
    commands: std.ArrayListUnmanaged(CommandRecord) = .empty,
    violations: std.ArrayListUnmanaged(Violation) = .empty,
    held_signals: std.ArrayListUnmanaged(SignalRec) = .empty,
    next_stream_id: u64 = 0,

    bytes_allocated: usize = 0,
    bytes_allocated_max: usize = 0,
    /// Commands disposed through `disposeCmd` (commit/wait or release paths).
    disposed_cmds: usize = 0,
    /// Set when this device failed to register because `g_devices` was full.
    registry_failed: bool = false,

    alloc_budget_bytes: ?usize = null,
    hold_commits: bool = false,

    // One-shot fault injection.
    fail_next_alloc: ?Error = null,
    fail_next_wrap: ?Error = null,
    fail_next_compile: ?Error = null,
    fail_next_copy: ?Error = null,
    fail_next_commit: ?Error = null,
    fail_next_sync: ?Error = null,
    fail_next_event_wait: ?Error = null,
    fail_next_stream_create: ?Error = null,
    fail_next_event_create: ?Error = null,
    fail_next_cmd_begin: ?Error = null,
    fail_next_cmd_signal: ?Error = null,
    fail_next_begin_compute: ?Error = null,
    fail_next_replay_batch: ?Error = null,
    fail_next_graph_instantiate: ?Error = null,
    fail_next_graph_launch: ?Error = null,

    last_error_buf: [256]u8 = @splat(0),
    last_error_len: usize = 0,

    pub fn init(allocator: std.mem.Allocator, config: FakeConfig) Error!FakeDevice {
        var profile = try buildProfile(allocator, config);
        errdefer profile.deinit(allocator);
        const backend = deriveBackend(&profile) orelse return Error.UnsupportedOperation;
        const entry = findCatalogEntry(&profile, config.source.catalog_id);
        const vram_gb: u64 = if (profile.vram_gb > 0) profile.vram_gb else if (entry) |e| e.default_vram_gb else 0;
        const info = deviceInfoFrom(&profile, vram_gb, backend);
        const serial = g_next_serial.fetchAdd(1, .monotonic);
        const fake_dev: FakeDevice = .{
            .allocator = allocator,
            .serial = serial,
            .config = config,
            .contract = contractFor(backend),
            .profile = profile,
            .info = info,
            .buffer_tbl = .{ .allocator = allocator },
            .kernel_tbl = .{ .allocator = allocator },
            .stream_tbl = .{ .allocator = allocator },
            .event_tbl = .{ .allocator = allocator },
            .cmd_tbl = .{ .allocator = allocator },
            .graph_tbl = .{ .allocator = allocator },
            .alloc_budget_bytes = config.alloc_budget_bytes,
            .hold_commits = config.hold_commits,
        };
        return fake_dev;
    }

    fn register(self: *FakeDevice) Error!void {
        registerDevice(self) catch |err| {
            self.registry_failed = true;
            return err;
        };
    }

    pub fn initPreset(allocator: std.mem.Allocator, preset: Preset) Error!FakeDevice {
        return init(allocator, preset.config());
    }

    /// Allocate a device at a stable address and activate it. The fake registers its own
    /// address for handle resolution, so tests must keep a device in one place (heap or a
    /// fixed stack slot) across its lifetime; `create`/`destroy` do that.
    pub fn create(allocator: std.mem.Allocator, config: FakeConfig) Error!*FakeDevice {
        const self = allocator.create(FakeDevice) catch return Error.OutOfMemory;
        errdefer allocator.destroy(self);
        self.* = try init(allocator, config);
        errdefer self.deinitUnchecked();
        try self.activate();
        return self;
    }

    pub fn createPreset(allocator: std.mem.Allocator, preset: Preset) Error!*FakeDevice {
        return create(allocator, preset.config());
    }

    /// Release the device heap slot. In tests, panics when the device is not clean (leaked
    /// objects, lifetime violations, failed registration) so negative tests cannot discard a
    /// violation silently. Clean up and `clearViolations()` first.
    pub fn destroy(self: *FakeDevice) void {
        if (builtin.is_test and !self.isClean()) {
            @panic("FakeDevice destroyed with leaks or lifetime violations");
        }
        const allocator = self.allocator;
        self.deinit();
        allocator.destroy(self);
    }

    pub fn deinit(self: *FakeDevice) void {
        if (builtin.is_test and !self.isClean()) {
            @panic("FakeDevice deinit with leaks or lifetime violations");
        }
        self.deinitUnchecked();
    }

    fn deinitUnchecked(self: *FakeDevice) void {
        if (g_active_device == self) g_active_device = null;
        for (&g_devices) |*ent| {
            if (ent.* == self) ent.* = null;
        }
        self.buffer_tbl.deinit();
        self.kernel_tbl.deinit();
        self.stream_tbl.deinit();
        self.event_tbl.deinit();
        self.cmd_tbl.deinit();
        self.graph_tbl.deinit();
        self.allocs.deinit(self.allocator);
        self.kernels.deinit(self.allocator);
        self.dispatches.deinit(self.allocator);
        self.barriers.deinit(self.allocator);
        self.copies.deinit(self.allocator);
        self.events.deinit(self.allocator);
        self.graphs.deinit(self.allocator);
        self.commands.deinit(self.allocator);
        self.violations.deinit(self.allocator);
        self.held_signals.deinit(self.allocator);
        self.profile.deinit(self.allocator);
    }

    /// True when every allocated object was released and no lifetime violation was recorded
    /// (device-local or orphaned).
    pub fn isClean(self: *const FakeDevice) bool {
        return self.buffer_tbl.live == 0 and
            self.kernel_tbl.live == 0 and
            self.stream_tbl.live == 0 and
            self.event_tbl.live == 0 and
            self.cmd_tbl.live == 0 and
            self.graph_tbl.live == 0 and
            self.violations.items.len == 0 and
            !self.registry_failed and
            g_orphan_violations == 0;
    }

    pub fn clearViolations(self: *FakeDevice) void {
        self.violations.clearRetainingCapacity();
        self.registry_failed = false;
        g_orphan_violations = 0;
    }

    pub fn setLastError(self: *FakeDevice, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.last_error_buf, fmt, args) catch return;
        self.last_error_len = s.len;
        setGlobalError(s);
    }

    pub fn lastError(self: *const FakeDevice) []const u8 {
        return self.last_error_buf[0..self.last_error_len];
    }

    /// Register this device for handle resolution and make it the one returned by
    /// `vt.deviceInitDefault` (unregistered by `deinit`). Fails when the global registry
    /// (`g_devices`, 32 slots) is full; the caller's device is not dropped silently.
    pub fn activate(self: *FakeDevice) Error!void {
        try self.register();
        g_active_device = self;
    }

    pub fn recordViolation(self: *FakeDevice, kind: ViolationKind, what: []const u8) void {
        self.violations.append(self.allocator, .{ .kind = kind, .what = what }) catch {};
        self.setLastError("violation: {s} ({s})", .{ @tagName(kind), what });
    }

    fn takeFault(self: *FakeDevice, slot: *?Error) ?Error {
        if (slot.*) |e| {
            slot.* = null;
            self.setLastError("injected fault: {s}", .{@errorName(e)});
            return e;
        }
        return null;
    }

    fn eventPtr(self: *FakeDevice, raw: *anyopaque) Error!*EventObj {
        switch (self.event_tbl.lookup(self.serial, raw)) {
            .found => |o| return o,
            .cross_device => {
                if (deviceBySerial(rawSerial(@intFromPtr(raw))) == null) {
                    recordOrphanViolation(.invalid_handle, "event");
                    return Error.InvalidShape;
                }
                return Error.UnsupportedOperation;
            },
            .wrong_kind => {
                self.recordViolation(.invalid_handle, "event");
                return Error.InvalidShape;
            },
            .stale, .invalid => {
                self.recordViolation(.use_after_release, "event");
                return Error.InvalidShape;
            },
        }
    }

    fn kernelPtr(self: *FakeDevice, raw: *anyopaque) Error!*KernelObj {
        switch (self.kernel_tbl.lookup(self.serial, raw)) {
            .found => |o| return o,
            .cross_device => {
                if (deviceBySerial(rawSerial(@intFromPtr(raw))) == null) {
                    recordOrphanViolation(.invalid_handle, "kernel");
                    return Error.InvalidShape;
                }
                return Error.UnsupportedOperation;
            },
            .wrong_kind => {
                self.recordViolation(.invalid_handle, "kernel");
                return Error.InvalidShape;
            },
            .stale, .invalid => {
                self.recordViolation(.use_after_release, "kernel");
                return Error.InvalidShape;
            },
        }
    }

    fn bufferPtr(self: *FakeDevice, raw: *anyopaque) Error!*BufferObj {
        switch (self.buffer_tbl.lookup(self.serial, raw)) {
            .found => |o| return o,
            .cross_device => {
                if (deviceBySerial(rawSerial(@intFromPtr(raw))) == null) {
                    recordOrphanViolation(.invalid_handle, "buffer");
                    return Error.InvalidShape;
                }
                return Error.UnsupportedOperation;
            },
            .wrong_kind => {
                self.recordViolation(.invalid_handle, "buffer");
                return Error.InvalidShape;
            },
            .stale, .invalid => {
                self.recordViolation(.use_after_release, "buffer");
                return Error.InvalidShape;
            },
        }
    }

    /// Apply held command signals (see `FakeConfig.hold_commits`); returns applied count.
    pub fn releaseHeld(self: *FakeDevice) usize {
        var n: usize = 0;
        for (self.held_signals.items) |sig| {
            switch (self.event_tbl.lookup(self.serial, sig.event)) {
                .found => |ev| {
                    if (sig.value > ev.value) ev.value = sig.value;
                    n += 1;
                },
                else => {},
            }
        }
        self.held_signals.clearRetainingCapacity();
        return n;
    }

    pub fn vtable(self: *FakeDevice) hal.VTable {
        // Register at the caller's current address (a FakeDevice may have been returned by value).
        // Registry overflow is recorded as a violation on the device and in orphan state.
        self.register() catch {};
        g_active_device = self;
        return .{
            .kind = self.info.backend,
            .deviceInitDefault = deviceInitDefaultStandalone,
            .deviceRelease = deviceRelease,
            .streamCreate = streamCreate,
            .streamRelease = streamRelease,
            .bufferAlloc = bufferAlloc,
            .bufferWrapHostNoCopy = bufferWrapHostNoCopy,
            .bufferRetain = bufferRetain,
            .bufferRelease = bufferRelease,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .kernelCompile = kernelCompile,
            .kernelRelease = kernelRelease,
            .eventCreate = eventCreate,
            .eventRelease = eventRelease,
            .eventValue = eventValue,
            .eventSignalCpu = eventSignalCpu,
            .cmdBegin = cmdBegin,
            .cmdWaitEvent = cmdWaitEvent,
            .cmdSignalEvent = cmdSignalEvent,
            .cmdBeginCompute = cmdBeginCompute,
            .cmdBeginComputeConcurrent = if (self.contract.concurrent_encode) cmdBeginComputeConcurrent else null,
            .encSetKernel = encSetKernel,
            .encSetBuffer = encSetBuffer,
            .encSetBuffers = if (self.contract.enc_set_buffers) encSetBuffers else null,
            .encReplayBatch = if (self.contract.enc_replay_batch) encReplayBatch else null,
            .encSetBytes = encSetBytes,
            .encSetSharedMem = encSetSharedMem,
            .encBarrier = encBarrier,
            .encLaunchBlocks = encLaunchBlocks,
            .encLaunchThreads = encLaunchThreads,
            .encEnd = encEnd,
            .cmdCommitAsync = cmdCommitAsync,
            .cmdWait = cmdWait,
            .cmdCommitAndWait = cmdCommitAndWait,
            .cmdRelease = cmdRelease,
            .graphInstantiate = if (self.contract.graphs) graphInstantiate else null,
            .graphLaunch = if (self.contract.graphs) graphLaunch else null,
            .graphRelease = if (self.contract.graphs) graphRelease else null,
            .lastError = lastErrorFn,
        };
    }

    /// Native-graph recording helper (ready for H1's `graphInstantiate` hook).
    pub fn instantiateGraph(self: *FakeDevice, replay_graph_ptr: usize) Error!*anyopaque {
        if (self.takeFault(&self.fail_next_graph_instantiate)) |e| return e;
        const g = self.allocator.create(GraphObj) catch return Error.OutOfMemory;
        g.* = .{};
        const handle = self.graph_tbl.alloc(self.serial, g) catch {
            self.allocator.destroy(g);
            return Error.OutOfMemory;
        };
        self.graphs.append(self.allocator, .{
            .kind = .instantiate,
            .graph = handle,
            .patch_tensors = replay_graph_ptr,
        }) catch {};
        return handle;
    }

    /// Native-graph launch recording helper (ready for H1's `graphLaunch` hook).
    pub fn launchGraph(self: *FakeDevice, stream_raw: *anyopaque, native_graph: *anyopaque, patch_tensors_ptr: usize) Error!void {
        if (self.takeFault(&self.fail_next_graph_launch)) |e| return e;
        const sres = try resolveStream(stream_raw);
        if (sres.dev != self) return Error.UnsupportedOperation;
        switch (self.graph_tbl.lookup(self.serial, native_graph)) {
            .found => |g| {
                g.launches += 1;
            },
            .cross_device => return Error.UnsupportedOperation,
            .stale, .invalid => {
                self.recordViolation(.use_after_release, "graph");
                return Error.InvalidShape;
            },
            .wrong_kind => return Error.InvalidShape,
        }
        self.graphs.append(self.allocator, .{
            .kind = .launch,
            .graph = native_graph,
            .stream_id = sres.s.id,
            .patch_tensors = patch_tensors_ptr,
        }) catch {};
    }

    /// Native-graph release recording helper (ready for H1's `graphRelease` hook).
    pub fn releaseGraph(self: *FakeDevice, native_graph: *anyopaque) void {
        switch (self.graph_tbl.release(self.serial, native_graph)) {
            .released => |g| {
                self.graphs.append(self.allocator, .{ .kind = .release, .graph = native_graph }) catch {};
                self.allocator.destroy(g);
            },
            .double_release => self.recordViolation(.double_release, "graph"),
            .use_after_release => self.recordViolation(.use_after_release, "graph"),
        }
    }
};

// ── Profile helpers (quickdevice is the single source of capability facts) ──
// TEMPORARY pending `#305` (H1): `deriveBackend`, `deriveApiVersion`, `deriveWarpSize`,
// `deriveSharedMemBlock`, `deriveMatrixAccel`, `deviceInfoFrom` and `profileInfo` fill
// `DeviceInfo` from `quickdevice` profiles until H1's `DeviceProfile`/backend hooks own it.

/// Exact-match lookup over `qd.probe.CATALOG` by `device_id` (no substring or family rule).
fn findCatalogEntry(profile: *const qd.DeviceProfile, id_hint: ?[]const u8) ?*const qd.CatalogEntry {
    if (id_hint) |id| return catalogById(id);
    if (profile.device_id.len > 0) return catalogById(profile.device_id);
    return null;
}

fn catalogById(id: []const u8) ?*const qd.CatalogEntry {
    if (id.len == 0) return null;
    for (&qd.probe.CATALOG) |*entry| {
        if (std.mem.eql(u8, entry.device_id, id)) return entry;
    }
    return null;
}

fn buildProfile(allocator: std.mem.Allocator, config: FakeConfig) Error!qd.DeviceProfile {
    var profile: qd.DeviceProfile = if (config.source.yaml) |yaml|
        qd.parseProfileYaml(allocator, yaml) catch |err| switch (err) {
            error.OutOfMemory => return Error.OutOfMemory,
            else => return Error.InvalidShape,
        }
    else
        .{};
    errdefer profile.deinit(allocator);
    if (config.source.catalog_id) |id| {
        // An explicit catalog id must resolve exactly; an unknown id is a preset bug.
        const entry = catalogById(id) orelse return Error.InvalidShape;
        qd.probe.applyCatalogEntry(allocator, &profile, entry) catch return Error.OutOfMemory;
    } else if (findCatalogEntry(&profile, null)) |entry| {
        qd.probe.applyCatalogEntry(allocator, &profile, entry) catch return Error.OutOfMemory;
    }
    if (profile.driver_version.len == 0) {
        if (config.source.driver_version) |dv| {
            profile.setDriverVersion(allocator, dv) catch return Error.OutOfMemory;
        }
    }
    return profile;
}

fn deriveBackend(profile: *const qd.DeviceProfile) ?hal.BackendKind {
    if (profile.hasEndpoint("metal")) return .metal;
    if (profile.hasEndpoint("cuda")) return .cuda;
    if (profile.hasEndpoint("rdna4")) return .rdna4_hsa;
    if (profile.hasEndpoint("hip")) return .hip;
    return null;
}

// These fields do not exist on `qd.DeviceProfile` yet (quickdevice `#321`). Fail the build the
// moment quickdevice adds any of them so the fallback below is replaced with the real field.
comptime {
    for (.{ "api_version", "wave_size", "shared_mem_per_block_bytes", "max_buffer_bytes", "recommended_working_set_bytes" }) |field| {
        if (@hasField(qd.DeviceProfile, field)) {
            @compileError("quickdevice DeviceProfile now has field '" ++ field ++ "'; adopt it in fake.zig and drop the fallback");
        }
    }
}

fn apiVersionFromDriver(driver: []const u8) u32 {
    var it = std.mem.tokenizeAny(u8, driver, " \t");
    _ = it.next() orelse return 0;
    const ver = it.next() orelse return 0;
    var parts = std.mem.splitScalar(u8, ver, '.');
    const major = std.fmt.parseInt(u16, parts.next() orelse "", 10) catch return 0;
    const minor = std.fmt.parseInt(u16, parts.next() orelse "0", 10) catch 0;
    return (@as(u32, major) << 16) | minor;
}

fn deriveApiVersion(profile: *const qd.DeviceProfile) u32 {
    return apiVersionFromDriver(profile.driver_version);
}

fn deriveWarpSize(profile: *const qd.DeviceProfile) u32 {
    if (profile.hasFeature("wave64")) return 64;
    return 32;
}

fn deriveSharedMemBlock(profile: *const qd.DeviceProfile) u32 {
    return profile.shared_mem_kb *| 1024;
}

fn deriveMatrixAccel(profile: *const qd.DeviceProfile) hal.MatrixAccel {
    if (profile.hasFeature("nax_bf16") or profile.hasFeature("nax_int8") or profile.hasFeature("nax")) return .apple_nax;
    if (profile.hasFeature("tensor_cores")) return .nvidia_wmma;
    if (std.mem.startsWith(u8, profile.gpu_family, "gfx12") and profile.hasFeature("wmma_bf16")) return .amd_rdna4_wmma;
    // RDNA 3.5 (gfx1151) is WMMA v1 and has no MatrixAccel value yet.
    return .none;
}

/// TEMPORARY pending `#305` (H1): derives `DeviceInfo` from the `quickdevice` profile until H1's
/// `DeviceProfile` exposes buffer/working-set limits and the real backends populate `DeviceInfo`.
fn deviceInfoFrom(profile: *const qd.DeviceProfile, vram_gb: u64, backend: hal.BackendKind) hal.DeviceInfo {
    const max_b: u64 = vram_gb *| (1024 * 1024 * 1024);
    const rec: u64 = max_b - (max_b / 8);
    var info: hal.DeviceInfo = .{
        .backend = backend,
        .max_buffer_bytes = max_b,
        .recommended_working_set_bytes = rec,
        .shared_mem_per_block_bytes = deriveSharedMemBlock(profile),
        .max_threads_per_block = if (profile.max_threads_per_group > 0) profile.max_threads_per_group else 1024,
        .warp_size = deriveWarpSize(profile),
        .api_version = deriveApiVersion(profile),
        .has_unified_memory = profile.unified_memory,
        .matrix_accel = deriveMatrixAccel(profile),
    };
    const nm = if (profile.name.len > 0) profile.name else if (profile.chip.len > 0) profile.chip else profile.device_id;
    const n = @min(nm.len, info.name_buf.len);
    @memcpy(info.name_buf[0..n], nm[0..n]);
    info.name_len = n;
    return info;
}

/// Build a `DeviceInfo` for a config without registering a device (for profile-parity assertions).
pub fn profileInfo(allocator: std.mem.Allocator, config: FakeConfig) Error!hal.DeviceInfo {
    var profile = try buildProfile(allocator, config);
    defer profile.deinit(allocator);
    const backend = deriveBackend(&profile) orelse return Error.UnsupportedOperation;
    const entry = findCatalogEntry(&profile, config.source.catalog_id);
    const vram_gb: u64 = if (profile.vram_gb > 0) profile.vram_gb else if (entry) |e| e.default_vram_gb else 0;
    return deviceInfoFrom(&profile, vram_gb, backend);
}

// ── Handle resolution helpers ──

fn dev(p: *anyopaque) *FakeDevice {
    return @ptrCast(@alignCast(p));
}

fn deviceInitDefaultStandalone(out_info: *hal.DeviceInfo) Error!*anyopaque {
    const self = g_active_device orelse return Error.BackendUnavailable;
    out_info.* = self.info;
    return @ptrCast(self);
}

fn deviceRelease(_: *anyopaque) void {}

fn lastErrorFn() []const u8 {
    return g_last_error_buf[0..g_last_error_len];
}

const StreamResolved = struct { dev: *FakeDevice, s: *StreamObj };

fn resolveStream(stream_raw: *anyopaque) Error!StreamResolved {
    const h = @intFromPtr(stream_raw);
    if (h == 0) {
        recordOrphanViolation(.invalid_handle, "stream");
        return Error.InvalidShape;
    }
    if (rawTag(h) != TAG_STREAM) {
        recordOrphanViolation(.invalid_handle, "stream");
        return Error.UnsupportedOperation;
    }
    const d = deviceBySerial(rawSerial(h)) orelse {
        recordOrphanViolation(.invalid_handle, "stream");
        return Error.InvalidShape;
    };
    switch (d.stream_tbl.lookup(d.serial, stream_raw)) {
        .found => |o| return .{ .dev = d, .s = o },
        .cross_device => return Error.UnsupportedOperation,
        else => {
            d.recordViolation(.use_after_release, "stream");
            return Error.InvalidShape;
        },
    }
}

const CmdResolved = struct { dev: *FakeDevice, cmd: *CmdObj };

fn resolveCmd(cmd_raw: *anyopaque) Error!CmdResolved {
    const h = @intFromPtr(cmd_raw);
    if (h == 0) {
        recordOrphanViolation(.invalid_handle, "command");
        return Error.InvalidShape;
    }
    if (rawTag(h) != TAG_CMD) {
        recordOrphanViolation(.invalid_handle, "command");
        return Error.UnsupportedOperation;
    }
    const d = deviceBySerial(rawSerial(h)) orelse {
        recordOrphanViolation(.invalid_handle, "command");
        return Error.InvalidShape;
    };
    switch (d.cmd_tbl.lookup(d.serial, cmd_raw)) {
        .found => |o| return .{ .dev = d, .cmd = o },
        .cross_device => return Error.UnsupportedOperation,
        else => {
            d.recordViolation(.use_after_release, "command");
            return Error.InvalidShape;
        },
    }
}

// ── Device & Stream lifecycle ──

fn streamCreate(dev_raw: *anyopaque) Error!*anyopaque {
    const self = dev(dev_raw);
    if (self.takeFault(&self.fail_next_stream_create)) |e| return e;
    const s = self.allocator.create(StreamObj) catch return Error.OutOfMemory;
    self.next_stream_id += 1;
    s.* = .{ .id = self.next_stream_id };
    const handle = self.stream_tbl.alloc(self.serial, s) catch {
        self.allocator.destroy(s);
        return Error.OutOfMemory;
    };
    return handle;
}

fn streamRelease(stream_raw: *anyopaque) void {
    const h = @intFromPtr(stream_raw);
    if (h == 0 or rawTag(h) != TAG_STREAM) {
        recordOrphanViolation(.invalid_handle, "stream");
        return;
    }
    const d = deviceBySerial(rawSerial(h)) orelse {
        recordOrphanViolation(.invalid_handle, "stream");
        return;
    };
    switch (d.stream_tbl.release(d.serial, stream_raw)) {
        .released => |s| d.allocator.destroy(s),
        .double_release => d.recordViolation(.double_release, "stream"),
        .use_after_release => d.recordViolation(.use_after_release, "stream"),
    }
}

// ── Buffers ──

fn bufferAlloc(dev_raw: *anyopaque, len: usize, domain_req: hal.MemoryDomain) Error!hal.RawBuffer {
    const self = dev(dev_raw);
    if (self.takeFault(&self.fail_next_alloc)) |e| return e;
    const actual_len: usize = if (len == 0) blk: {
        if (self.contract.zero_alloc_len == 0) return Error.InvalidShape;
        break :blk self.contract.zero_alloc_len;
    } else len;
    if (!self.contract.host_pinned and domain_req == .host_pinned) {
        self.setLastError("bufferAlloc: host_pinned is unsupported on {s}", .{@tagName(self.info.backend)});
        return Error.UnsupportedOperation;
    }
    if (actual_len > self.info.max_buffer_bytes) {
        self.setLastError("bufferAlloc: {d} exceeds max_buffer_bytes {d}", .{ actual_len, self.info.max_buffer_bytes });
        return Error.BufferAllocFailed;
    }
    const page = self.config.page_size.bytes();
    const alloc_len = types.alignUp(actual_len, page);
    if (self.alloc_budget_bytes) |budget| {
        if (self.bytes_allocated + alloc_len > budget) {
            self.setLastError("bufferAlloc: {d} page-rounded bytes would exceed budget {d}", .{ alloc_len, budget });
            return Error.BufferAllocFailed;
        }
    }
    const domain: hal.MemoryDomain = if (self.contract.metal_like) .unified_shared else domain_req;
    const host_visible = switch (domain) {
        .unified_shared, .host_pinned => true,
        .device_local => self.info.has_unified_memory and self.contract.device_local_host_visible,
    };
    const raw_mem = self.host.rawAlloc(alloc_len, .fromByteUnits(page), @returnAddress()) orelse return Error.OutOfMemory;
    const backing: [*]u8 = @ptrCast(raw_mem);
    const obj = self.allocator.create(BufferObj) catch {
        self.host.rawFree(backing[0..alloc_len], .fromByteUnits(page), @returnAddress());
        return Error.OutOfMemory;
    };
    obj.* = .{
        .backing = backing,
        .len = actual_len,
        .alloc_len = alloc_len,
        .owned = true,
        .domain = domain,
        .host_visible = host_visible,
    };
    const handle = self.buffer_tbl.alloc(self.serial, obj) catch {
        self.allocator.destroy(obj);
        self.host.rawFree(backing[0..alloc_len], .fromByteUnits(page), @returnAddress());
        return Error.OutOfMemory;
    };
    self.bytes_allocated += alloc_len;
    if (self.bytes_allocated > self.bytes_allocated_max) self.bytes_allocated_max = self.bytes_allocated;
    self.allocs.append(self.allocator, .{ .len = alloc_len, .domain = domain, .ptr = @intFromPtr(backing) }) catch {};
    return .{
        .raw = handle,
        .host_ptr = if (host_visible) backing else null,
        .len = actual_len,
        .domain = domain,
    };
}

fn bufferWrapHostNoCopy(dev_raw: *anyopaque, aligned_ptr: *anyopaque, aligned_len: usize) Error!*anyopaque {
    const self = dev(dev_raw);
    if (self.takeFault(&self.fail_next_wrap)) |e| return e;
    if (!self.contract.wrap) {
        self.setLastError("bufferWrapHostNoCopy: wraps are unsupported on {s}", .{@tagName(self.info.backend)});
        return Error.UnsupportedOperation;
    }
    const page = self.config.page_size.bytes();
    const addr = @intFromPtr(aligned_ptr);
    if (aligned_len == 0 or (aligned_len % page) != 0 or (addr % page) != 0) {
        self.setLastError("bufferWrapHostNoCopy: ptr/len not aligned to page {d}", .{page});
        return Error.BufferWrapFailed;
    }
    const obj = self.allocator.create(BufferObj) catch return Error.OutOfMemory;
    obj.* = .{
        .backing = @ptrCast(aligned_ptr),
        .len = aligned_len,
        .alloc_len = aligned_len,
        .owned = false,
        .domain = .unified_shared,
        .host_visible = true,
    };
    const handle = self.buffer_tbl.alloc(self.serial, obj) catch {
        self.allocator.destroy(obj);
        return Error.OutOfMemory;
    };
    self.allocs.append(self.allocator, .{ .len = aligned_len, .domain = .unified_shared, .ptr = addr }) catch {};
    return handle;
}

fn bufferRetain(buf_raw: *anyopaque) ?*anyopaque {
    const h = @intFromPtr(buf_raw);
    if (h == 0 or rawTag(h) != TAG_BUFFER) {
        recordOrphanViolation(.invalid_handle, "buffer");
        return null;
    }
    const d = deviceBySerial(rawSerial(h)) orelse {
        recordOrphanViolation(.invalid_handle, "buffer");
        return null;
    };
    switch (d.buffer_tbl.lookup(d.serial, buf_raw)) {
        .found => |obj| {
            obj.refs += 1;
            return buf_raw;
        },
        .wrong_kind => {
            d.recordViolation(.invalid_handle, "buffer");
            return null;
        },
        .stale, .invalid => {
            d.recordViolation(.use_after_release, "buffer");
            return null;
        },
        .cross_device => return null,
    }
}

fn bufferRelease(buf_raw: *anyopaque) void {
    const h = @intFromPtr(buf_raw);
    if (h == 0 or rawTag(h) != TAG_BUFFER) {
        recordOrphanViolation(.invalid_handle, "buffer");
        return;
    }
    const d = deviceBySerial(rawSerial(h)) orelse {
        recordOrphanViolation(.invalid_handle, "buffer");
        return;
    };
    switch (d.buffer_tbl.lookup(d.serial, buf_raw)) {
        .found => |obj| {
            if (obj.refs > 1) {
                obj.refs -= 1;
                return;
            }
            if (obj.owned) {
                const page = d.config.page_size.bytes();
                d.host.rawFree(obj.backing[0..obj.alloc_len], .fromByteUnits(page), @returnAddress());
                if (d.bytes_allocated >= obj.alloc_len) d.bytes_allocated -= obj.alloc_len;
            }
            switch (d.buffer_tbl.release(d.serial, buf_raw)) {
                .released => d.allocator.destroy(obj),
                .double_release => d.recordViolation(.double_release, "buffer"),
                .use_after_release => d.recordViolation(.use_after_release, "buffer"),
            }
        },
        .wrong_kind => d.recordViolation(.invalid_handle, "buffer"),
        .cross_device => d.recordViolation(.use_after_release, "buffer"),
        .stale, .invalid => {
            switch (d.buffer_tbl.release(d.serial, buf_raw)) {
                .double_release => d.recordViolation(.double_release, "buffer"),
                .use_after_release, .released => d.recordViolation(.use_after_release, "buffer"),
            }
        },
    }
}

fn copyH2D(stream_raw: *anyopaque, dst_buf: *anyopaque, dst_off: usize, src: []const u8) Error!void {
    const sres = try resolveStream(stream_raw);
    const self = sres.dev;
    if (self.takeFault(&self.fail_next_copy)) |e| return e;
    const obj = try self.bufferPtr(dst_buf);
    if (dst_off > obj.len or src.len > obj.len - dst_off) return Error.InvalidShape;
    if (src.len == 0) return;
    @memcpy(obj.backing[dst_off .. dst_off + src.len], src);
    self.copies.append(self.allocator, .{
        .direction = .h2d,
        .stream_id = sres.s.id,
        .buf = dst_buf,
        .offset = dst_off,
        .len = src.len,
    }) catch {};
}

fn copyD2H(stream_raw: *anyopaque, dst: []u8, src_buf: *anyopaque, src_off: usize) Error!void {
    const sres = try resolveStream(stream_raw);
    const self = sres.dev;
    if (self.takeFault(&self.fail_next_copy)) |e| return e;
    const obj = try self.bufferPtr(src_buf);
    if (src_off > obj.len or dst.len > obj.len - src_off) return Error.InvalidShape;
    if (dst.len == 0) return;
    @memcpy(dst, obj.backing[src_off .. src_off + dst.len]);
    self.copies.append(self.allocator, .{
        .direction = .d2h,
        .stream_id = sres.s.id,
        .buf = src_buf,
        .offset = src_off,
        .len = dst.len,
    }) catch {};
}

// ── Kernel compilation ──

fn kernelCompile(
    dev_raw: *anyopaque,
    lang: hal.KernelLanguage,
    source: []const u8,
    fn_name_z: [:0]const u8,
    math_mode: MathMode,
) Error!hal.CompiledKernel {
    const self = dev(dev_raw);
    if (self.takeFault(&self.fail_next_compile)) |e| return e;
    if (!langAllowed(self.contract, lang)) {
        self.setLastError("kernelCompile: language {s} not supported on {s}", .{ @tagName(lang), @tagName(self.info.backend) });
        return Error.UnsupportedOperation;
    }
    // Prebuilt binary languages refuse the precise math mode (matches metal.zig and cuda.zig).
    if (lang.isPrebuilt() and math_mode == .precise) return Error.PipelineCompileFailed;
    // CUDA sources refuse embedded NUL bytes (matches cuda.zig for cuda_c and ptx).
    if ((lang == .cuda_c or lang == .ptx) and std.mem.indexOfScalar(u8, source, 0) != null) return Error.PipelineCompileFailed;
    if (source.len == 0 or source.len > self.config.max_kernel_source_bytes) return Error.PipelineCompileFailed;
    if (fn_name_z.len == 0 or fn_name_z.len >= 64) return Error.PipelineCompileFailed;
    const obj = self.allocator.create(KernelObj) catch return Error.OutOfMemory;
    obj.* = .{
        .max_threads_per_block = self.info.max_threads_per_block,
        .warp_size = self.info.warp_size,
    };
    const handle = self.kernel_tbl.alloc(self.serial, obj) catch {
        self.allocator.destroy(obj);
        return Error.OutOfMemory;
    };
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(source, &digest, .{});
    var rec: KernelRecord = .{
        .lang = lang,
        .fn_name_len = fn_name_z.len,
        .math_mode = math_mode,
        .source_sha256 = digest,
        .source_len = source.len,
    };
    @memcpy(rec.fn_name_buf[0..fn_name_z.len], fn_name_z);
    self.kernels.append(self.allocator, rec) catch {};
    return .{
        .raw = handle,
        .max_threads_per_block = obj.max_threads_per_block,
        .warp_size = obj.warp_size,
    };
}

fn kernelRelease(handle_raw: *anyopaque) void {
    const h = @intFromPtr(handle_raw);
    if (h == 0 or rawTag(h) != TAG_KERNEL) {
        recordOrphanViolation(.invalid_handle, "kernel");
        return;
    }
    const d = deviceBySerial(rawSerial(h)) orelse {
        recordOrphanViolation(.invalid_handle, "kernel");
        return;
    };
    switch (d.kernel_tbl.release(d.serial, handle_raw)) {
        .released => |k| d.allocator.destroy(k),
        .double_release => d.recordViolation(.double_release, "kernel"),
        .use_after_release => d.recordViolation(.use_after_release, "kernel"),
    }
}

// ── Timeline events ──

fn eventCreate(dev_raw: *anyopaque) Error!*anyopaque {
    const self = dev(dev_raw);
    if (self.takeFault(&self.fail_next_event_create)) |e| return e;
    const ev = self.allocator.create(EventObj) catch return Error.OutOfMemory;
    ev.* = .{};
    return self.event_tbl.alloc(self.serial, ev) catch {
        self.allocator.destroy(ev);
        return Error.OutOfMemory;
    };
}

fn eventRelease(ev_raw: *anyopaque) void {
    const h = @intFromPtr(ev_raw);
    if (h == 0 or rawTag(h) != TAG_EVENT) {
        recordOrphanViolation(.invalid_handle, "event");
        return;
    }
    const d = deviceBySerial(rawSerial(h)) orelse {
        recordOrphanViolation(.invalid_handle, "event");
        return;
    };
    switch (d.event_tbl.release(d.serial, ev_raw)) {
        .released => |ev| d.allocator.destroy(ev),
        .double_release => d.recordViolation(.double_release, "event"),
        .use_after_release => d.recordViolation(.use_after_release, "event"),
    }
}

fn eventValue(ev_raw: *anyopaque) u64 {
    const h = @intFromPtr(ev_raw);
    if (h == 0 or rawTag(h) != TAG_EVENT) {
        recordOrphanViolation(.invalid_handle, "event");
        return 0;
    }
    const d = deviceBySerial(rawSerial(h)) orelse {
        recordOrphanViolation(.invalid_handle, "event");
        return 0;
    };
    switch (d.event_tbl.lookup(d.serial, ev_raw)) {
        .found => |ev| return ev.value,
        .wrong_kind => {
            d.recordViolation(.invalid_handle, "event");
            return 0;
        },
        .stale, .invalid => {
            d.recordViolation(.use_after_release, "event");
            return 0;
        },
        .cross_device => return 0,
    }
}

fn eventSignalCpu(ev_raw: *anyopaque, value: u64) void {
    const h = @intFromPtr(ev_raw);
    if (h == 0 or rawTag(h) != TAG_EVENT) {
        recordOrphanViolation(.invalid_handle, "event");
        return;
    }
    const d = deviceBySerial(rawSerial(h)) orelse {
        recordOrphanViolation(.invalid_handle, "event");
        return;
    };
    switch (d.event_tbl.lookup(d.serial, ev_raw)) {
        .found => |ev| {
            if (value > ev.value) ev.value = value;
            d.events.append(d.allocator, .{
                .event = ev_raw,
                .value = value,
                .kind = .cpu_signal,
                .stream_id = 0,
            }) catch {};
        },
        .wrong_kind => d.recordViolation(.invalid_handle, "event"),
        .stale, .invalid => d.recordViolation(.use_after_release, "event"),
        .cross_device => {},
    }
}

// ── Commands & encoders ──

fn cmdBegin(stream_raw: *anyopaque, unretained: bool) Error!*anyopaque {
    const sres = try resolveStream(stream_raw);
    const self = sres.dev;
    if (self.takeFault(&self.fail_next_cmd_begin)) |e| return e;
    const cmd = self.allocator.create(CmdObj) catch return Error.OutOfMemory;
    cmd.* = .{ .stream_id = sres.s.id, .unretained = unretained };
    return self.cmd_tbl.alloc(self.serial, cmd) catch {
        self.allocator.destroy(cmd);
        return Error.OutOfMemory;
    };
}

fn cmdWaitEvent(cmd_raw: *anyopaque, ev_raw: *anyopaque, value: u64) Error!void {
    const cres = try resolveCmd(cmd_raw);
    const self = cres.dev;
    const cmd = cres.cmd;
    if (self.takeFault(&self.fail_next_event_wait)) |e| return e;
    const ev = try self.eventPtr(ev_raw);
    if (cmd.committed or cmd.encoding) return Error.SharedEventOpFailed;
    if (self.contract.timeline == .single_producer_value_checked) {
        if (ev.producer) |p| {
            if (p != cmd.stream_id) return Error.UnsupportedOperation;
        }
        if (ev.value < value) return Error.UnsupportedOperation;
    }
    cmd.waits.append(self.allocator, .{ .event = ev_raw, .value = value }) catch return Error.OutOfMemory;
}

fn cmdSignalEvent(cmd_raw: *anyopaque, ev_raw: *anyopaque, value: u64) Error!void {
    const cres = try resolveCmd(cmd_raw);
    const self = cres.dev;
    const cmd = cres.cmd;
    if (self.takeFault(&self.fail_next_cmd_signal)) |e| return e;
    const ev = try self.eventPtr(ev_raw);
    if (cmd.committed or cmd.encoding) return Error.SharedEventOpFailed;
    if (self.contract.timeline == .single_producer_value_checked) {
        if (ev.producer) |p| {
            if (p != cmd.stream_id) return Error.UnsupportedOperation;
        } else {
            ev.producer = cmd.stream_id;
        }
    }
    cmd.signals.append(self.allocator, .{ .event = ev_raw, .value = value }) catch return Error.OutOfMemory;
}

fn beginComputeCommon(cmd_raw: *anyopaque) Error!*anyopaque {
    const cres = try resolveCmd(cmd_raw);
    const self = cres.dev;
    if (self.takeFault(&self.fail_next_begin_compute)) |e| return e;
    const cmd = cres.cmd;
    if (cmd.committed or cmd.encoding) return Error.EncoderBeginFailed;
    cmd.encoding = true;
    cmd.pending_kernel_handle = null;
    return cmd_raw;
}

fn cmdBeginCompute(cmd_raw: *anyopaque) Error!*anyopaque {
    return beginComputeCommon(cmd_raw);
}

fn cmdBeginComputeConcurrent(cmd_raw: *anyopaque) Error!*anyopaque {
    return beginComputeCommon(cmd_raw);
}

fn encSetKernel(enc_raw: *anyopaque, kernel_raw: *anyopaque) void {
    const cres = resolveCmd(enc_raw) catch return;
    const self = cres.dev;
    const cmd = cres.cmd;
    if (!cmd.encoding or cmd.committed) {
        cmd.failed = cmd.failed orelse Error.EncoderBeginFailed;
        return;
    }
    _ = self.kernelPtr(kernel_raw) catch |err| {
        cmd.failed = cmd.failed orelse err;
        return;
    };
    cmd.pending_kernel_handle = kernel_raw;
}

fn encSetBuffer(enc_raw: *anyopaque, buf_raw: *anyopaque, offset: usize, slot: u32) void {
    const cres = resolveCmd(enc_raw) catch return;
    const self = cres.dev;
    const cmd = cres.cmd;
    if (!cmd.encoding or cmd.committed) {
        cmd.failed = cmd.failed orelse Error.EncoderBeginFailed;
        return;
    }
    if (slot >= types.MAX_METAL_BUFFERS) {
        cmd.failed = cmd.failed orelse Error.BufferSlotOverflow;
        return;
    }
    const b = self.bufferPtr(buf_raw) catch |err| {
        cmd.failed = cmd.failed orelse err;
        return;
    };
    if (offset > b.len) {
        cmd.failed = cmd.failed orelse Error.InvalidShape;
        return;
    }
}

fn encSetBuffers(enc_raw: *anyopaque, bufs: [*]const *anyopaque, offsets: [*]const usize, start_slot: u32, count: u32) void {
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        encSetBuffer(enc_raw, bufs[i], offsets[i], start_slot + i);
    }
}

fn encSetBytes(enc_raw: *anyopaque, _: *const anyopaque, len: usize, slot: u32) void {
    const cres = resolveCmd(enc_raw) catch return;
    const cmd = cres.cmd;
    if (!cmd.encoding or cmd.committed) {
        cmd.failed = cmd.failed orelse Error.EncoderBeginFailed;
        return;
    }
    if (slot >= types.MAX_METAL_BUFFERS) {
        cmd.failed = cmd.failed orelse Error.BufferSlotOverflow;
        return;
    }
    if (len == 0 or len > types.MAX_INLINE_BYTES) {
        cmd.failed = cmd.failed orelse Error.InvalidShape;
    }
}

fn encSetSharedMem(enc_raw: *anyopaque, len: usize, slot: u32) void {
    const cres = resolveCmd(enc_raw) catch return;
    const self = cres.dev;
    const cmd = cres.cmd;
    if (!cmd.encoding or cmd.committed) {
        cmd.failed = cmd.failed orelse Error.EncoderBeginFailed;
        return;
    }
    if (self.contract.shared_mem_slot_zero and slot != 0) {
        cmd.failed = cmd.failed orelse Error.UnsupportedOperation;
        return;
    }
    if (len > self.info.shared_mem_per_block_bytes) {
        cmd.failed = cmd.failed orelse Error.InvalidShape;
    }
}

fn encBarrier(enc_raw: *anyopaque) void {
    const cres = resolveCmd(enc_raw) catch return;
    const self = cres.dev;
    const cmd = cres.cmd;
    if (!cmd.encoding or cmd.committed) {
        cmd.failed = cmd.failed orelse Error.EncoderBeginFailed;
        return;
    }
    cmd.barriers += 1;
    self.barriers.append(self.allocator, .{ .stream_id = cmd.stream_id }) catch {};
}

fn launchCommon(enc_raw: *anyopaque, grid: [3]u32, block: [3]u32, use_threadgroups: bool) void {
    const cres = resolveCmd(enc_raw) catch return;
    const self = cres.dev;
    const cmd = cres.cmd;
    if (!cmd.encoding or cmd.committed) {
        cmd.failed = cmd.failed orelse Error.EncoderBeginFailed;
        return;
    }
    if (grid[0] == 0 or grid[1] == 0 or grid[2] == 0 or block[0] == 0 or block[1] == 0 or block[2] == 0) {
        cmd.failed = cmd.failed orelse Error.InvalidShape;
        return;
    }
    const total: u64 = @as(u64, block[0]) * @as(u64, block[1]) * @as(u64, block[2]);
    if (total > self.info.max_threads_per_block) {
        cmd.failed = cmd.failed orelse Error.ThreadgroupSizeExceeded;
        return;
    }
    const kernel_handle = cmd.pending_kernel_handle orelse {
        cmd.failed = cmd.failed orelse Error.FunctionNotFound;
        return;
    };
    cmd.dispatches += 1;
    self.dispatches.append(self.allocator, .{
        .kernel = kernel_handle,
        .grid = grid,
        .tg = block,
        .use_threadgroups = use_threadgroups,
        .stream_id = cmd.stream_id,
    }) catch {};
}

fn encLaunchBlocks(enc_raw: *anyopaque, grid: [3]u32, block: [3]u32) void {
    launchCommon(enc_raw, grid, block, true);
}

fn encLaunchThreads(enc_raw: *anyopaque, grid: [3]u32, block: [3]u32) void {
    launchCommon(enc_raw, grid, block, false);
}

fn encEnd(enc_raw: *anyopaque) void {
    const cres = resolveCmd(enc_raw) catch return;
    cres.cmd.encoding = false;
}

fn encReplayBatch(
    enc_raw: *anyopaque,
    cmds: [*]const hal.ReplayCmd,
    n_cmds: u32,
    binds: [*]const hal.ReplayBind,
    n_binds: u32,
    bytes_pool: ?[*]const u8,
    bytes_pool_len: usize,
    patches: ?[*]const hal.ReplayPatchTensor,
    n_patches: u32,
    barrier_mode: u8,
) Error!void {
    const cres = try resolveCmd(enc_raw);
    const self = cres.dev;
    const cmd = cres.cmd;
    if (self.takeFault(&self.fail_next_replay_batch)) |e| return e;
    if (!cmd.encoding or cmd.committed) return Error.EncoderBeginFailed;
    if (barrier_mode > 2) return Error.InvalidShape;
    var ci: u32 = 0;
    while (ci < n_cmds) : (ci += 1) {
        const c = cmds[ci];
        if (c.grid[0] == 0 or c.grid[1] == 0 or c.grid[2] == 0 or c.tg[0] == 0 or c.tg[1] == 0 or c.tg[2] == 0) return Error.InvalidShape;
        const total: u64 = @as(u64, c.tg[0]) * @as(u64, c.tg[1]) * @as(u64, c.tg[2]);
        if (total > self.info.max_threads_per_block) return Error.ThreadgroupSizeExceeded;
        if (c.tgmem_len > self.info.shared_mem_per_block_bytes) return Error.InvalidShape;
        _ = try self.kernelPtr(c.pso);
        if (@as(u64, c.binding_start) + @as(u64, c.binding_count) > n_binds) return Error.InvalidShape;
        var bi: u32 = 0;
        while (bi < c.binding_count) : (bi += 1) {
            const b = binds[c.binding_start + bi];
            if (b.slot >= types.MAX_METAL_BUFFERS) return Error.BufferSlotOverflow;
            switch (b.kind) {
                0 => {
                    const bobj = try self.bufferPtr(b.mtl_buf orelse return Error.InvalidShape);
                    if (b.offset_or_len > bobj.len) return Error.InvalidShape;
                },
                1 => {
                    if (b.offset_or_len == 0 or b.offset_or_len > types.MAX_INLINE_BYTES) return Error.InvalidShape;
                    const end = @as(usize, b.bytes_pool_off) + b.offset_or_len;
                    if (bytes_pool == null or end > bytes_pool_len) return Error.InvalidShape;
                },
                2 => {
                    if (b.patch_id >= n_patches or patches == null) return Error.InvalidShape;
                    const p = patches.?[b.patch_id];
                    const bobj = try self.bufferPtr(p.mtl_buf orelse return Error.InvalidShape);
                    if (p.byte_offset > bobj.len) return Error.InvalidShape;
                },
                else => return Error.InvalidShape,
            }
        }
        const barrier_here = switch (barrier_mode) {
            0 => c.barrier_before != 0,
            1 => false,
            2 => ci > 0,
            else => unreachable,
        };
        if (barrier_here) {
            cmd.barriers += 1;
            self.barriers.append(self.allocator, .{ .stream_id = cmd.stream_id }) catch {};
        }
        cmd.dispatches += 1;
        self.dispatches.append(self.allocator, .{
            .kernel = c.pso,
            .grid = c.grid,
            .tg = c.tg,
            .use_threadgroups = c.use_threadgroups != 0,
            .stream_id = cmd.stream_id,
        }) catch {};
    }
}

fn commitCommon(self: *FakeDevice, cmd: *CmdObj) Error!void {
    if (self.takeFault(&self.fail_next_commit)) |e| return e;
    if (cmd.failed) |e| return e;
    if (cmd.committed or cmd.encoding) return Error.CommandBufferCommitFailed;

    for (cmd.waits.items) |w| {
        const ev = self.eventPtr(w.event) catch |err| {
            cmd.failed = err;
            return err;
        };
        if (self.contract.timeline == .deferred and ev.value < w.value) {
            self.setLastError("cmdWaitEvent: event value {d} < waited {d}", .{ ev.value, w.value });
            cmd.failed = Error.SharedEventOpFailed;
            return Error.SharedEventOpFailed;
        }
    }
    for (cmd.waits.items) |w| {
        self.events.append(self.allocator, .{
            .event = w.event,
            .value = w.value,
            .kind = .cmd_wait,
            .stream_id = cmd.stream_id,
        }) catch {};
    }
    for (cmd.signals.items) |sig| {
        const ev = self.eventPtr(sig.event) catch |err| {
            cmd.failed = err;
            return err;
        };
        if (self.hold_commits) {
            self.held_signals.append(self.allocator, .{ .event = sig.event, .value = sig.value }) catch {};
        } else if (sig.value > ev.value) {
            ev.value = sig.value;
        }
        self.events.append(self.allocator, .{
            .event = sig.event,
            .value = sig.value,
            .kind = .cmd_signal,
            .stream_id = cmd.stream_id,
        }) catch {};
    }
    self.commands.append(self.allocator, .{
        .stream_id = cmd.stream_id,
        .unretained = cmd.unretained,
        .dispatches = cmd.dispatches,
        .barriers = cmd.barriers,
        .signals = cmd.signals.items.len,
        .waits = cmd.waits.items.len,
    }) catch {};
    cmd.committed = true;
}

fn disposeCmd(self: *FakeDevice, cmd: *CmdObj) void {
    cmd.waits.deinit(self.allocator);
    cmd.signals.deinit(self.allocator);
    self.allocator.destroy(cmd);
    self.disposed_cmds += 1;
}

fn cmdCommitAsync(cmd_raw: *anyopaque) Error!void {
    const cres = try resolveCmd(cmd_raw);
    return commitCommon(cres.dev, cres.cmd);
}

fn finishWait(self: *FakeDevice, cmd: *CmdObj) Error!hal.Timing {
    defer disposeCmd(self, cmd);
    if (self.takeFault(&self.fail_next_sync)) |e| return e;
    if (!cmd.committed) return Error.CommandBufferExecutionFailed;
    if (cmd.failed) |e| return e;
    return .{ .start_s = 0.0, .end_s = 0.0 };
}

fn cmdWait(cmd_raw: *anyopaque) Error!hal.Timing {
    const cres = try resolveCmd(cmd_raw);
    switch (cres.dev.cmd_tbl.release(cres.dev.serial, cmd_raw)) {
        .released => return finishWait(cres.dev, cres.cmd),
        .double_release => {
            cres.dev.recordViolation(.double_release, "command");
            return Error.InvalidShape;
        },
        .use_after_release => {
            cres.dev.recordViolation(.use_after_release, "command");
            return Error.InvalidShape;
        },
    }
}

fn cmdCommitAndWait(cmd_raw: *anyopaque) Error!hal.Timing {
    const cres = try resolveCmd(cmd_raw);
    const self = cres.dev;
    switch (self.cmd_tbl.release(self.serial, cmd_raw)) {
        .released => {},
        .double_release => {
            self.recordViolation(.double_release, "command");
            return Error.InvalidShape;
        },
        .use_after_release => {
            self.recordViolation(.use_after_release, "command");
            return Error.InvalidShape;
        },
    }
    commitCommon(self, cres.cmd) catch |err| {
        disposeCmd(self, cres.cmd);
        return err;
    };
    return finishWait(self, cres.cmd);
}

fn cmdRelease(cmd_raw: *anyopaque) void {
    const h = @intFromPtr(cmd_raw);
    if (h == 0 or rawTag(h) != TAG_CMD) {
        recordOrphanViolation(.invalid_handle, "command");
        return;
    }
    const d = deviceBySerial(rawSerial(h)) orelse {
        recordOrphanViolation(.invalid_handle, "command");
        return;
    };
    switch (d.cmd_tbl.release(d.serial, cmd_raw)) {
        .released => |cmd| disposeCmd(d, cmd),
        .double_release => d.recordViolation(.double_release, "command"),
        .use_after_release => d.recordViolation(.use_after_release, "command"),
    }
}

// Native graph hook adapters (null on every preset until the backend implements them).
fn graphInstantiate(dev_raw: *anyopaque, replay_graph: *const anyopaque) Error!*anyopaque {
    return dev(dev_raw).instantiateGraph(@intFromPtr(replay_graph));
}

fn graphLaunch(stream_raw: *anyopaque, native_graph: *anyopaque, patch_tensors: *const anyopaque) Error!void {
    const sres = try resolveStream(stream_raw);
    return sres.dev.launchGraph(stream_raw, native_graph, @intFromPtr(patch_tensors));
}

fn graphRelease(native_graph: *anyopaque) void {
    const h = @intFromPtr(native_graph);
    if (h == 0 or rawTag(h) != TAG_GRAPH) {
        recordOrphanViolation(.invalid_handle, "graph");
        return;
    }
    const d = deviceBySerial(rawSerial(h)) orelse {
        recordOrphanViolation(.invalid_handle, "graph");
        return;
    };
    d.releaseGraph(native_graph);
}
