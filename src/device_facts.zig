//! Single-owner runtime device facts registry and memory admission ledger (#306 Slice B).
//!
//! - Joins every opened backend handle (`Device.initWithVTable`) to its probed `quickdevice`
//!   profile via quickdevice's canonical `JoinKey` (built-in backends) or the one-GPU-per-vendor
//!   fallback (dynamic plugins until #305's ABI join key lands, B-1).
//! - Owns one `MemoryLedger` per joined device under a strict leaf mutex (`g_mu -> ledger.mu`).
//! - Never frees cached registry entries (up to `MAX_ENTRIES = 8` devices per process); test
//!   entries come from `initForTest` (compile error outside `builtin.is_test`) and take no slot.

const std = @import("std");
const builtin = @import("builtin");
const quickdevice = @import("quickdevice");
const qs_image_opts = @import("qs_image_opts");
const types = @import("types.zig");
const hal = @import("backend/backend.zig");
const cuda_api = @import("backend/cuda_api.zig");

const Error = types.Error;

pub const MAX_ENTRIES: usize = 8;

/// Reclaim callback invoked outside `MemoryLedger.mu` when `admit` would exceed `budget`.
pub const ReclaimFn = *const fn (ctx: ?*anyopaque, needed_bytes: u64) void;

pub const LedgerSnapshot = struct {
    budget: u64 = 0,
    reserved: u64 = 0,
    active: u64 = 0,
    peak: u64 = 0,
};

/// Charge transferred from a `Reservation` onto an individual `Buffer` (`Buffer.allocCovered`).
/// Released idempotently in `BufferHold.drop` / `Buffer.deinit` (Appendix D).
pub const BufferCharge = struct {
    ledger: ?*MemoryLedger = null,
    bytes: u64 = 0,

    pub fn release(self: *BufferCharge) void {
        const l = self.ledger orelse return;
        const n = self.bytes;
        self.ledger = null;
        self.bytes = 0;
        l.releaseReserved(n);
    }
};

/// Admitted byte reservation returned by `MemoryLedger.admit`.
/// Releasing twice is a no-op; `errdefer res.release()` cleans up on any partial failure.
pub const Reservation = struct {
    ledger: ?*MemoryLedger = null,
    bytes: u64 = 0,

    pub fn release(self: *Reservation) void {
        const l = self.ledger orelse return;
        const n = self.bytes;
        self.ledger = null;
        self.bytes = 0;
        if (n > 0) l.releaseReserved(n);
    }

    /// Draws `covered_bytes` (`alignUp(requested_len, page)`) from this reservation for one
    /// `Buffer.allocCovered` allocation and returns a `BufferCharge` owning `actual_bytes`.
    /// If the backend rounded up past `covered_bytes`, the excess `actual_bytes - covered_bytes`
    /// is added to `ledger.reserved` in every build mode (P1-4, R6); `allocCovered` never refuses
    /// an already-allocated buffer.
    pub fn draw(self: *Reservation, covered_bytes: u64, actual_bytes: u64) Error!BufferCharge {
        const l = self.ledger orelse return Error.NotAdmitted;
        if (covered_bytes > self.bytes) return Error.MemoryBudgetExceeded;
        self.bytes -= covered_bytes;
        if (actual_bytes > covered_bytes) {
            l.addReservedUnchecked(actual_bytes - covered_bytes);
        } else if (actual_bytes < covered_bytes) {
            l.releaseReserved(covered_bytes - actual_bytes);
        }
        return .{ .ledger = l, .bytes = actual_bytes };
    }
};

/// Per-device byte admission ledger under one leaf mutex (Appendix D).
/// Nothing external is ever called while `mu` is held.
pub const MemoryLedger = struct {
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    budget: u64 = 0,
    reserved: u64 = 0,
    active: u64 = 0,
    peak: u64 = 0,
    reclaim_fn: ?ReclaimFn = null,
    reclaim_ctx: ?*anyopaque = null,

    pub fn init(budget_bytes: u64) MemoryLedger {
        return .{ .budget = budget_bytes };
    }

    pub fn deinit(self: *MemoryLedger) void {
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }

    pub fn setReclaimHook(self: *MemoryLedger, fn_ptr: ?ReclaimFn, ctx: ?*anyopaque) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.reclaim_fn = fn_ptr;
        self.reclaim_ctx = ctx;
    }

    pub fn snapshot(self: *MemoryLedger) LedgerSnapshot {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return .{
            .budget = self.budget,
            .reserved = self.reserved,
            .active = self.active,
            .peak = self.peak,
        };
    }

    /// Hard admission against `budget` (the joined profile's narrowed `recommended_working_set_bytes`).
    /// Unknown budget (`0`) refuses (D5). On overflow or budget overrun, unlocks, invokes the
    /// reclaim hook once if registered, re-locks, and re-checks.
    pub fn admit(self: *MemoryLedger, bytes: u64) Error!Reservation {
        _ = std.c.pthread_mutex_lock(&self.mu);
        if (self.budget == 0) {
            _ = std.c.pthread_mutex_unlock(&self.mu);
            return Error.MemoryBudgetExceeded;
        }
        if (std.math.add(u64, self.reserved, bytes)) |next| {
            if (next <= self.budget) {
                self.reserved = next;
                self.active = next;
                if (next > self.peak) self.peak = next;
                _ = std.c.pthread_mutex_unlock(&self.mu);
                return .{ .ledger = self, .bytes = bytes };
            }
        } else |_| {}

        const hook = self.reclaim_fn;
        const ctx = self.reclaim_ctx;
        _ = std.c.pthread_mutex_unlock(&self.mu);

        if (hook) |reclaim| {
            reclaim(ctx, bytes);
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            if (self.budget == 0) return Error.MemoryBudgetExceeded;
            const next = std.math.add(u64, self.reserved, bytes) catch return Error.MemoryBudgetExceeded;
            if (next <= self.budget) {
                self.reserved = next;
                self.active = next;
                if (next > self.peak) self.peak = next;
                return .{ .ledger = self, .bytes = bytes };
            }
        }
        return Error.MemoryBudgetExceeded;
    }

    /// Adds backend rounding excess to `reserved` in all build modes (P1-4, R6).
    fn addReservedUnchecked(self: *MemoryLedger, excess: u64) void {
        if (excess == 0) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        self.reserved +|= excess;
        self.active = self.reserved;
        if (self.reserved > self.peak) self.peak = self.reserved;
    }

    /// Releases `bytes` from `reserved`: asserts in debug/safe builds if `bytes > reserved` and
    /// saturates in release builds (Appendix D).
    fn releaseReserved(self: *MemoryLedger, bytes: u64) void {
        if (bytes == 0) return;
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        std.debug.assert(self.reserved >= bytes);
        self.reserved -|= bytes;
        self.active = self.reserved;
    }
};

/// Joined runtime facts + memory ledger for one physical device.
pub const DeviceFacts = struct {
    join_key_buf: [64]u8 = @splat(0),
    join_key_len: usize = 0,
    profile: quickdevice.DeviceProfile = .{},
    ledger: MemoryLedger = .{},
    is_test: bool = false,

    pub fn joinKey(self: *const DeviceFacts) []const u8 {
        return self.join_key_buf[0..self.join_key_len];
    }

    pub fn pageSize(self: *const DeviceFacts) Error!usize {
        if (!self.profile.present(.page_size)) return Error.DeviceProfileMismatch;
        const ps = self.profile.page_size;
        if (!quickdevice.isValidPageSize(ps)) return Error.DeviceProfileMismatch;
        return std.math.cast(usize, ps) orelse Error.DeviceProfileMismatch;
    }

    pub fn maxBufferBytes(self: *const DeviceFacts) Error!u64 {
        if (!self.profile.present(.max_buffer_bytes) or self.profile.max_buffer_bytes == 0) {
            return Error.DeviceProfileMismatch;
        }
        return self.profile.max_buffer_bytes;
    }

    pub fn workingSetBytes(self: *const DeviceFacts) ?u64 {
        if (!self.profile.present(.recommended_working_set_bytes) or self.profile.recommended_working_set_bytes == 0) {
            return null;
        }
        return self.profile.recommended_working_set_bytes;
    }

    pub fn totalMemoryBytes(self: *const DeviceFacts) ?u64 {
        if (!self.profile.present(.total_memory_bytes) or self.profile.total_memory_bytes == 0) {
            return null;
        }
        return self.profile.total_memory_bytes;
    }

    /// Synchronizes `dev.info` capacity fields from the joined profile (P1-2).
    pub fn applyToDeviceInfo(self: *const DeviceFacts, info: *hal.DeviceInfo) void {
        info.max_buffer_bytes = if (self.profile.present(.max_buffer_bytes)) self.profile.max_buffer_bytes else 0;
        info.recommended_working_set_bytes = if (self.profile.present(.recommended_working_set_bytes)) self.profile.recommended_working_set_bytes else 0;
        if (self.profile.present(.total_memory_bytes)) {
            info.memory_size_bytes = self.profile.total_memory_bytes;
        }
    }
};

var g_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_entries: [MAX_ENTRIES]?*DeviceFacts = @splat(null);
var g_entry_count: usize = 0;

threadlocal var tl_diag_buf: [256]u8 = @splat(0);
threadlocal var tl_diag_len: usize = 0;

pub fn lastJoinError() []const u8 {
    return tl_diag_buf[0..tl_diag_len];
}

fn setJoinDiag(comptime fmt: []const u8, args: anytype) void {
    const s = std.fmt.bufPrint(&tl_diag_buf, fmt, args) catch tl_diag_buf[0..];
    tl_diag_len = s.len;
}

pub fn clearJoinDiag() void {
    tl_diag_len = 0;
}

fn vendorForBackend(kind: hal.BackendKind) quickdevice.Vendor {
    return switch (kind) {
        .metal => .apple,
        .cuda => .nvidia,
        .hip, .rdna4_hsa => .amd,
    };
}

fn findCachedLocked(join_key: []const u8) ?*DeviceFacts {
    for (g_entries[0..g_entry_count]) |slot| {
        const ent = slot orelse continue;
        if (quickdevice.joinKeysEqual(ent.joinKey(), join_key) or std.ascii.eqlIgnoreCase(ent.joinKey(), join_key)) {
            return ent;
        }
    }
    return null;
}

fn findCached(join_key: []const u8) ?*DeviceFacts {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    return findCachedLocked(join_key);
}

fn createFactsHeap(join_key: []const u8, profile_owned: quickdevice.DeviceProfile, is_test: bool) Error!*DeviceFacts {
    if (profile_owned.standalone) {
        var tmp = profile_owned;
        tmp.deinit(std.heap.c_allocator);
        setJoinDiag("standalone declared profile refused as a runtime Device source", .{});
        return Error.DeviceProfileMismatch;
    }
    const ent = std.heap.c_allocator.create(DeviceFacts) catch {
        var tmp = profile_owned;
        tmp.deinit(std.heap.c_allocator);
        return Error.OutOfMemory;
    };
    const klen = @min(join_key.len, ent.join_key_buf.len);
    ent.* = .{
        .join_key_len = klen,
        .profile = profile_owned,
        .ledger = MemoryLedger.init(if (profile_owned.present(.recommended_working_set_bytes)) profile_owned.recommended_working_set_bytes else 0),
        .is_test = is_test,
    };
    @memcpy(ent.join_key_buf[0..klen], join_key[0..klen]);
    return ent;
}

fn insertOrReuseCached(join_key: []const u8, profile_owned: quickdevice.DeviceProfile) Error!*DeviceFacts {
    _ = std.c.pthread_mutex_lock(&g_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_mu);
    if (findCachedLocked(join_key)) |existing| {
        var tmp = profile_owned;
        tmp.deinit(std.heap.c_allocator);
        return existing;
    }
    if (g_entry_count >= MAX_ENTRIES) {
        var tmp = profile_owned;
        tmp.deinit(std.heap.c_allocator);
        setJoinDiag("device_facts registry full (max {d} devices)", .{MAX_ENTRIES});
        return Error.DeviceProfileMismatch;
    }
    const ent = try createFactsHeap(join_key, profile_owned, false);
    g_entries[g_entry_count] = ent;
    g_entry_count += 1;
    return ent;
}

/// Queries `cuDeviceGetCount` directly from `libcuda.so.1` on Linux when available (B-1).
/// Returns `null` when not on Linux or when `libcuda.so.1` cannot be opened/initialized.
fn probeCudaDeviceCount() ?u32 {
    if (comptime builtin.os.tag != .linux) return null;
    const lib = cuda_api.open(&.{"libcuda.so.1"}) catch return null;
    defer cuda_api.close(lib);
    const CudaCountApi = struct {
        cuInit: *const fn (u32) callconv(.c) c_int,
        cuDeviceGetCount: *const fn (*c_int) callconv(.c) c_int,
    };
    const cu = cuda_api.bind(CudaCountApi, lib) catch return null;
    if (cu.cuInit(0) != 0) return null;
    var count: c_int = 0;
    if (cu.cuDeviceGetCount(&count) != 0 or count < 0) return null;
    return @intCast(count);
}

/// Pure join helper for built-in backends against a completed `HostProbe` (P1-3).
/// Returns an owned `DeviceProfile` ready for caching or test wrapping.
pub fn matchBuiltInProfile(
    allocator: std.mem.Allocator,
    host: *const quickdevice.HostProbe,
    join_key: []const u8,
    report: quickdevice.ProbeReport,
) Error!quickdevice.DeviceProfile {
    clearJoinDiag();
    if (quickdevice.parseJoinKey(join_key) == null) {
        setJoinDiag("malformed backend join key '{s}'", .{join_key});
        return Error.DeviceProfileMismatch;
    }
    const gpu = host.findGpuById(join_key) orelse {
        setJoinDiag("no probed device matches join key '{s}'", .{join_key});
        return Error.DeviceProfileMismatch;
    };
    if (gpu.profile.standalone) {
        setJoinDiag("standalone profile cannot back runtime join key '{s}'", .{join_key});
        return Error.DeviceProfileMismatch;
    }
    var cloned = gpu.profile.clone(allocator) catch return Error.OutOfMemory;
    errdefer cloned.deinit(allocator);
    quickdevice.applyProbeReport(allocator, &cloned, report, .host) catch return Error.OutOfMemory;
    return cloned;
}

/// Pure join helper for dynamically loaded backend plugins (P1-1, B-1).
/// Joins the sole probed GPU of `kind`'s vendor iff the host's raw vendor GPU count is exactly 1.
/// Refuses 0 or >= 2 GPUs with `Error.DeviceProfileMismatch` (citing the #305 ABI key when > 1).
pub fn matchPluginProfile(
    allocator: std.mem.Allocator,
    host: *const quickdevice.HostProbe,
    kind: hal.BackendKind,
    report: quickdevice.ProbeReport,
    cuda_count_override: ?u32,
) Error!struct { join_key_buf: [64]u8, join_key_len: usize, profile: quickdevice.DeviceProfile } {
    clearJoinDiag();
    const vendor = vendorForBackend(kind);
    const vendor_count: u32 = if (kind == .cuda and cuda_count_override != null)
        cuda_count_override.?
    else
        host.vendor_gpu_counts.forVendor(vendor);

    if (vendor_count == 0) {
        setJoinDiag("plugin backend '{s}' found 0 probed {s} GPUs on host", .{ @tagName(kind), vendor.asString() });
        return Error.DeviceProfileMismatch;
    }
    if (vendor_count > 1) {
        setJoinDiag(
            "host has {d} {s} GPUs; multi-GPU plugin join requires the #305 ABI join key",
            .{ vendor_count, vendor.asString() },
        );
        return Error.DeviceProfileMismatch;
    }

    var matched: ?*const quickdevice.ProbedGpu = null;
    for (host.gpus) |*g| {
        if (g.profile.vendor == vendor) {
            if (matched != null) {
                setJoinDiag(
                    "host has multiple {s} GPUs; multi-GPU plugin join requires the #305 ABI join key",
                    .{vendor.asString()},
                );
                return Error.DeviceProfileMismatch;
            }
            matched = g;
        }
    }

    var key_buf: [64]u8 = @splat(0);
    var key_len: usize = 0;
    var cloned: quickdevice.DeviceProfile = undefined;

    if (matched) |gpu| {
        if (gpu.profile.standalone) {
            setJoinDiag("standalone profile cannot back plugin backend '{s}'", .{@tagName(kind)});
            return Error.DeviceProfileMismatch;
        }
        cloned = gpu.profile.clone(allocator) catch return Error.OutOfMemory;
        key_len = @min(gpu.id.len, key_buf.len);
        @memcpy(key_buf[0..key_len], gpu.id[0..key_len]);
    } else if (kind == .cuda and cuda_count_override != null and cuda_count_override.? == 1) {
        // Headless Linux CUDA container without /sys/class/drm entries where cuDeviceGetCount == 1.
        // Build from a GPU-free host base so we never inherit another vendor's GPU capacity
        // (e.g., an AMD discrete card or unified-memory APU sitting in host.host_profile).
        if (host.host_profile.standalone) {
            setJoinDiag("standalone profile cannot back plugin backend 'cuda'", .{});
            return Error.DeviceProfileMismatch;
        }
        cloned = .{};
        errdefer cloned.deinit(allocator);
        cloned.source = .plugin;
        if (host.host_profile.present(.arch)) {
            cloned.setField(allocator, .arch, host.host_profile.arch, host.host_profile.provenance.arch) catch return Error.OutOfMemory;
        }
        if (host.host_profile.present(.os)) {
            cloned.setField(allocator, .os, host.host_profile.os, host.host_profile.provenance.os) catch return Error.OutOfMemory;
        }
        if (host.host_profile.present(.os_version)) {
            cloned.setField(allocator, .os_version, host.host_profile.os_version, host.host_profile.provenance.os_version) catch return Error.OutOfMemory;
        }
        if (host.host_profile.present(.cpu_cores)) {
            cloned.setField(allocator, .cpu_cores, host.host_profile.cpu_cores, host.host_profile.provenance.cpu_cores) catch return Error.OutOfMemory;
        }
        if (host.host_profile.present(.page_size)) {
            cloned.setField(allocator, .page_size, host.host_profile.page_size, host.host_profile.provenance.page_size) catch return Error.OutOfMemory;
        }
        cloned.setField(allocator, .vendor, .nvidia, .plugin) catch return Error.OutOfMemory;
        cloned.setField(allocator, .unified_memory, false, .plugin) catch return Error.OutOfMemory;
        const synth = "cuda:plugin-0";
        key_len = synth.len;
        @memcpy(key_buf[0..key_len], synth);
    } else {
        setJoinDiag("plugin backend '{s}' could not locate sole {s} GPU profile", .{ @tagName(kind), vendor.asString() });
        return Error.DeviceProfileMismatch;
    }
    errdefer cloned.deinit(allocator);

    quickdevice.applyProbeReport(allocator, &cloned, report, .plugin) catch return Error.OutOfMemory;
    return .{ .join_key_buf = key_buf, .join_key_len = key_len, .profile = cloned };
}

/// Builds the canonical join key for a built-in backend `DeviceInfo` using quickdevice's
/// single-owner formatters (P1-3). Returns `null` if the backend reported no joinable identity.
pub fn formatBuiltInJoinKey(buf: []u8, info: *const hal.DeviceInfo) ?[]const u8 {
    return switch (info.backend) {
        .metal => quickdevice.formatMetalJoinKey(buf, info.observation.registry_id) catch null,
        .cuda, .hip, .rdna4_hsa => quickdevice.formatPciJoinKey(buf, info.pciBusId()) catch null,
    };
}

/// Joins an opened `DeviceInfo` (built-in or dynamic plugin) to its cached `DeviceFacts` entry.
/// Runs `quickdevice.probeHostDevices` OUTSIDE `g_mu` on cache miss; failed probes are never cached.
pub fn joinForDevice(
    info: *const hal.DeviceInfo,
    is_dynamic_plugin: bool,
    report: quickdevice.ProbeReport,
) Error!*DeviceFacts {
    if (comptime qs_image_opts.is_plugin) {
        @compileError("backend plugin dylibs must never access the host DeviceFacts registry");
    }
    clearJoinDiag();

    if (!is_dynamic_plugin) {
        var key_buf: [64]u8 = undefined;
        const join_key = formatBuiltInJoinKey(&key_buf, info) orelse {
            setJoinDiag("built-in {s} backend reported no hardware join key", .{@tagName(info.backend)});
            return Error.DeviceProfileMismatch;
        };
        if (findCached(join_key)) |cached| return cached;

        var host = quickdevice.probeHostDevices(std.heap.c_allocator, .{
            .query_metal = (builtin.os.tag == .macos and info.backend == .metal),
            .load_overlays = true,
        }) catch |err| {
            setJoinDiag("quickdevice host probe failed: {s}", .{@errorName(err)});
            return Error.DeviceProfileMismatch;
        };
        defer host.deinit(std.heap.c_allocator);

        const matched_profile = try matchBuiltInProfile(std.heap.c_allocator, &host, join_key, report);
        return insertOrReuseCached(join_key, matched_profile);
    }

    // Dynamic plugin path (P1-1, B-1): probe outside g_mu and join the sole vendor GPU.
    const cuda_cnt = if (info.backend == .cuda) probeCudaDeviceCount() else null;
    var host = quickdevice.probeHostDevices(std.heap.c_allocator, .{
        .query_metal = (builtin.os.tag == .macos and info.backend == .metal),
        .load_overlays = true,
    }) catch |err| {
        setJoinDiag("quickdevice host probe failed for plugin: {s}", .{@errorName(err)});
        return Error.DeviceProfileMismatch;
    };
    defer host.deinit(std.heap.c_allocator);

    const matched = try matchPluginProfile(std.heap.c_allocator, &host, info.backend, report, cuda_cnt);
    return insertOrReuseCached(matched.join_key_buf[0..matched.join_key_len], matched.profile);
}

/// Test-only `DeviceFacts` constructor taking NO slot in the process registry (compile error
/// outside `builtin.is_test`). Clones `profile`; caller frees via `deinitForTest`.
pub fn initForTest(profile: *const quickdevice.DeviceProfile) Error!*DeviceFacts {
    comptime {
        if (qs_image_opts.is_plugin) {
            @compileError("backend plugin dylibs must never access the host DeviceFacts registry");
        }
        if (!builtin.is_test) {
            @compileError("device_facts.initForTest may only be called in test builds");
        }
    }
    clearJoinDiag();
    if (profile.standalone) {
        setJoinDiag("standalone declared profile refused as a runtime Device source", .{});
        return Error.DeviceProfileMismatch;
    }
    const cloned = profile.clone(std.heap.c_allocator) catch return Error.OutOfMemory;
    return createFactsHeap("test:device", cloned, true);
}

/// Frees a test-only `DeviceFacts` created by `initForTest`.
pub fn deinitForTest(facts: *DeviceFacts) void {
    comptime {
        if (!builtin.is_test) {
            @compileError("device_facts.deinitForTest may only be called in test builds");
        }
    }
    std.debug.assert(facts.is_test);
    facts.ledger.deinit();
    facts.profile.deinit(std.heap.c_allocator);
    std.heap.c_allocator.destroy(facts);
}
