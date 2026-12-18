//! Quicksilver Backend-Agnostic Device, Stream (Queue), Event (SharedEvent), and PipelineCache.
//! Routes 100% of GPU calls through `backend.VTable` (Apple Metal today; pluggable CUDA & ROCm/HIP).

const std = @import("std");
const types = @import("types.zig");
const hal = @import("backend/backend.zig");
const Error = types.Error;
const MathMode = types.MathMode;

pub const BackendKind = hal.BackendKind;
pub const MatrixAccel = hal.MatrixAccel;
pub const MemoryDomain = hal.MemoryDomain;
pub const KernelLanguage = hal.KernelLanguage;
pub const KernelBundle = hal.KernelBundle;
pub const DeviceInfo = hal.DeviceInfo;

pub fn lastError() []const u8 {
    if (hal.defaultVTableChecked()) |vt| return vt.lastError() else |_| {}
    return hal.registry.lastDiscoveryError();
}

pub fn lastErrorFor(vt: *const hal.VTable) []const u8 {
    return vt.lastError();
}

pub const Device = struct {
    vt: *const hal.VTable,
    raw: *anyopaque,
    info: DeviceInfo,

    pub fn initDefault() Error!Device {
        return initWithVTable(try hal.defaultVTableChecked());
    }

    pub fn initBackend(kind: BackendKind) Error!Device {
        return initWithVTable(try hal.getVTableChecked(kind));
    }

    pub fn initWithVTable(vt: *const hal.VTable) Error!Device {
        if (vt.kind == .metal) {
            hal.metal.registerPrecompiledLibraries();
        }
        var info: DeviceInfo = .{};
        const raw = try vt.deviceInitDefault(&info);
        return .{ .vt = vt, .raw = raw, .info = info };
    }

    pub fn deinit(self: *Device) void {
        self.vt.deviceRelease(self.raw);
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
        const ck = try self.vt.kernelCompile(self.raw, lang, source, fn_name_z, math_mode);
        return .{
            .vt = self.vt,
            .raw = ck.raw,
            .max_tg_threads = ck.max_threads_per_block,
            .simd_width = ck.warp_size,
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
};

pub const Stream = struct {
    vt: *const hal.VTable,
    raw: *anyopaque,
    is_secondary: bool = false,

    pub fn deinit(self: *Stream) void {
        self.vt.streamRelease(self.raw);
    }
};

pub const Queue = Stream;

pub const Event = struct {
    vt: *const hal.VTable,
    raw: *anyopaque,
    owned: bool,

    /// Bridge an external native event handle (e.g., `HostGpu.event_metal` `id<MTLSharedEvent>` on stock
    /// `mlx-serve`, or an external `CUevent` / `hipEvent_t`). Does NOT take ownership.
    pub fn fromExternal(mtl_or_native_event_ptr: usize) Error!Event {
        return fromExternalWithVTable(hal.defaultVTable(), mtl_or_native_event_ptr);
    }

    pub fn fromExternalWithVTable(vt: *const hal.VTable, ptr: usize) Error!Event {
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

    pub fn deinit(self: *Pipeline) void {
        self.vt.kernelRelease(self.raw);
    }
};

var g_next_pipeline_cache_id: std.atomic.Value(u64) = .init(1);

/// Thread-safe in-memory kernel/PSO cache with a lock-free 2-way set-associative fast table,
/// full structural key equality (collision-safe across 64-bit hash collisions), and per-key
/// single-flight compile serialization.
/// - `getOrCompile` / `getOrCompileLang` / `getOrCompileBundle` hash full source bytes into a
///   128-bit digest + source length so freed/reused heap buffers never alias.
/// - Explicit `getOrCompileStatic` is keyed by `(dev_raw, backend, lang, math_mode, source.ptr,
///   source.len, fn_name)` for immutable `@embedFile` shader sources whose address never changes.
pub const PipelineCache = struct {
    const FAST_SETS: usize = 512;
    const FAST_MASK: usize = FAST_SETS - 1;

    const LookupKey = struct {
        hash: u64,
        dev_raw: usize,
        kind: BackendKind,
        lang: KernelLanguage,
        math_mode: MathMode,
        is_static: bool,
        source_len: usize,
        source_hash_128: [2]u64,
        fn_name: []const u8,

        inline fn eqlEntry(self: LookupKey, entry: *const CacheEntry) bool {
            return self.hash == entry.hash and
                self.dev_raw == entry.dev_raw and
                self.kind == entry.kind and
                self.lang == entry.lang and
                self.math_mode == entry.math_mode and
                self.is_static == entry.is_static and
                self.source_len == entry.source_len and
                self.source_hash_128[0] == entry.source_hash_128[0] and
                self.source_hash_128[1] == entry.source_hash_128[1] and
                std.mem.eql(u8, self.fn_name, entry.fn_name);
        }

        inline fn eqlKey(self: LookupKey, other: LookupKey) bool {
            return self.hash == other.hash and
                self.dev_raw == other.dev_raw and
                self.kind == other.kind and
                self.lang == other.lang and
                self.math_mode == other.math_mode and
                self.is_static == other.is_static and
                self.source_len == other.source_len and
                self.source_hash_128[0] == other.source_hash_128[0] and
                self.source_hash_128[1] == other.source_hash_128[1] and
                std.mem.eql(u8, self.fn_name, other.fn_name);
        }
    };

    const CacheEntry = struct {
        hash: u64,
        dev_raw: usize,
        kind: BackendKind,
        lang: KernelLanguage,
        math_mode: MathMode,
        is_static: bool,
        source_len: usize,
        source_hash_128: [2]u64,
        fn_name: []u8,
        pipe: Pipeline,
        next: ?*CacheEntry = null, // guarded exclusively by `PipelineCache.mu`
    };

    const InFlight = struct {
        key: LookupKey,
        next: ?*InFlight = null,
    };

    const FastSet = struct {
        w0: std.atomic.Value(usize) = .init(0),
        w1: std.atomic.Value(usize) = .init(0),
    };

    allocator: std.mem.Allocator,
    instance_id: u64 = 0,
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    cond: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    map: std.AutoHashMapUnmanaged(u64, *CacheEntry) = .{},
    entry_count: usize = 0,
    in_flight_head: ?*InFlight = null,
    fast_sets: [FAST_SETS]FastSet = @splat(.{}),

    pub fn init(allocator: std.mem.Allocator) PipelineCache {
        hal.metal.registerPrecompiledLibraries();
        return .{
            .allocator = allocator,
            .instance_id = g_next_pipeline_cache_id.fetchAdd(1, .monotonic),
        };
    }

    pub fn deinit(self: *PipelineCache) void {
        _ = std.c.pthread_mutex_lock(&self.mu);
        for (&self.fast_sets) |*set| {
            set.w0.store(0, .monotonic);
            set.w1.store(0, .monotonic);
        }
        var it = self.map.valueIterator();
        while (it.next()) |head_ptr| {
            var cur: ?*CacheEntry = head_ptr.*;
            while (cur) |entry| {
                const nxt = entry.next;
                entry.pipe.deinit();
                self.allocator.free(entry.fn_name);
                self.allocator.destroy(entry);
                cur = nxt;
            }
        }
        self.map.deinit(self.allocator);
        self.entry_count = 0;
        self.in_flight_head = null;
        _ = std.c.pthread_mutex_unlock(&self.mu);
        _ = std.c.pthread_cond_destroy(&self.cond);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }

    fn computeSourceHash128(source: []const u8) [2]u64 {
        var h0 = std.hash.Wyhash.init(0x5153_5053_4f32_0001); // "QSPSO2"
        h0.update(source);
        var h1 = std.hash.Wyhash.init(0x9e37_79b9_7f4a_7c15);
        h1.update(source);
        return .{ h0.final(), h1.final() };
    }

    fn hashFromSourceHash(
        dev_raw: usize,
        kind: BackendKind,
        lang: KernelLanguage,
        is_static: bool,
        source_len: usize,
        source_hash_128: [2]u64,
        fn_name: []const u8,
        math_mode: MathMode,
    ) u64 {
        const seed: u64 = if (is_static) 0x5153_5053_4f53_0001 else 0x5153_5053_4f32_0001;
        var h = std.hash.Wyhash.init(seed);
        const dev_id: u64 = @intCast(dev_raw);
        h.update(std.mem.asBytes(&dev_id));
        const meta: [4]u8 = .{
            @intFromEnum(kind),
            @intFromEnum(lang),
            @intCast(@intFromEnum(math_mode)),
            if (is_static) 1 else 0,
        };
        h.update(&meta);
        const slen: u64 = source_len;
        h.update(std.mem.asBytes(&slen));
        h.update(std.mem.asBytes(&source_hash_128));
        const fn_len: u64 = fn_name.len;
        h.update(std.mem.asBytes(&fn_len));
        h.update(fn_name);
        return h.final();
    }

    pub fn hashKey(
        dev_raw: usize,
        kind: BackendKind,
        lang: KernelLanguage,
        source: []const u8,
        fn_name: []const u8,
        math_mode: MathMode,
    ) u64 {
        const src_h = computeSourceHash128(source);
        return hashFromSourceHash(dev_raw, kind, lang, false, source.len, src_h, fn_name, math_mode);
    }

    /// Fast O(fn_name.len) key for immutable static / `@embedFile` shader sources.
    /// Hashes `(dev_raw, kind, lang, math_mode, source.ptr, source.len, fn_name)` instead of
    /// scanning 45-215 KiB of shader text on every op dispatch.
    pub fn hashStaticKey(
        dev_raw: usize,
        kind: BackendKind,
        lang: KernelLanguage,
        source: []const u8,
        fn_name: []const u8,
        math_mode: MathMode,
    ) u64 {
        const src_id: [2]u64 = .{
            @as(u64, @intFromPtr(source.ptr)),
            @as(u64, source.len),
        };
        return hashFromSourceHash(dev_raw, kind, lang, true, source.len, src_id, fn_name, math_mode);
    }

    fn makeContentKey(
        dev_raw: usize,
        kind: BackendKind,
        lang: KernelLanguage,
        source: []const u8,
        fn_name: []const u8,
        math_mode: MathMode,
    ) LookupKey {
        const src_h = computeSourceHash128(source);
        return .{
            .hash = hashFromSourceHash(dev_raw, kind, lang, false, source.len, src_h, fn_name, math_mode),
            .dev_raw = dev_raw,
            .kind = kind,
            .lang = lang,
            .math_mode = math_mode,
            .is_static = false,
            .source_len = source.len,
            .source_hash_128 = src_h,
            .fn_name = fn_name,
        };
    }

    fn makeStaticKey(
        dev_raw: usize,
        kind: BackendKind,
        lang: KernelLanguage,
        source: []const u8,
        fn_name: []const u8,
        math_mode: MathMode,
    ) LookupKey {
        const src_id: [2]u64 = .{
            @as(u64, @intFromPtr(source.ptr)),
            @as(u64, source.len),
        };
        return .{
            .hash = hashFromSourceHash(dev_raw, kind, lang, true, source.len, src_id, fn_name, math_mode),
            .dev_raw = dev_raw,
            .kind = kind,
            .lang = lang,
            .math_mode = math_mode,
            .is_static = true,
            .source_len = source.len,
            .source_hash_128 = src_id,
            .fn_name = fn_name,
        };
    }

    inline fn fastLookup(self: *const PipelineCache, lkey: LookupKey) ?Pipeline {
        const set_idx: usize = @intCast(lkey.hash & FAST_MASK);
        const set = &self.fast_sets[set_idx];
        const p0 = set.w0.load(.acquire);
        if (p0 != 0) {
            const e0: *const CacheEntry = @ptrFromInt(p0);
            if (lkey.eqlEntry(e0)) return e0.pipe;
        }
        const p1 = set.w1.load(.acquire);
        if (p1 != 0) {
            const e1: *const CacheEntry = @ptrFromInt(p1);
            if (lkey.eqlEntry(e1)) return e1.pipe;
        }
        return null;
    }

    inline fn fastInsertLocked(self: *PipelineCache, entry: *const CacheEntry) void {
        const set_idx: usize = @intCast(entry.hash & FAST_MASK);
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
        // still hit in way 1 if they race with the way 0 store. Entry payloads remain immutable until deinit.
        set.w1.store(cur0, .release);
        set.w0.store(addr, .release);
    }

    fn findLocked(self: *const PipelineCache, lkey: LookupKey) ?*CacheEntry {
        var cur = self.map.get(lkey.hash);
        while (cur) |entry| {
            if (lkey.eqlEntry(entry)) return entry;
            cur = entry.next;
        }
        return null;
    }

    fn hasInFlightLocked(self: *const PipelineCache, lkey: LookupKey) bool {
        var cur = self.in_flight_head;
        while (cur) |node| {
            if (lkey.eqlKey(node.key)) return true;
            cur = node.next;
        }
        return false;
    }

    fn removeInFlightLocked(self: *PipelineCache, target: *InFlight) void {
        var link: *?*InFlight = &self.in_flight_head;
        while (link.*) |node| {
            if (node == target) {
                link.* = node.next;
                node.next = null;
                return;
            }
            link = &node.next;
        }
    }

    fn getOrCompileByKey(
        self: *PipelineCache,
        dev: Device,
        lkey: LookupKey,
        lang: KernelLanguage,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
    ) Error!Pipeline {
        if (self.fastLookup(lkey)) |cached| return cached;

        var flight: InFlight = .{ .key = lkey };
        {
            _ = std.c.pthread_mutex_lock(&self.mu);
            defer _ = std.c.pthread_mutex_unlock(&self.mu);
            while (true) {
                if (self.findLocked(lkey)) |entry| {
                    self.fastInsertLocked(entry);
                    return entry.pipe;
                }
                if (self.hasInFlightLocked(lkey)) {
                    _ = std.c.pthread_cond_wait(&self.cond, &self.mu);
                    continue;
                }
                flight.next = self.in_flight_head;
                self.in_flight_head = &flight;
                break;
            }
        }

        // Compile outside `self.mu` so unrelated shaders compile concurrently while
        // duplicate requests for the same key wait on `self.cond` (single-flight).
        var compiled = dev.compileKernel(lang, source, fn_name_z, math_mode) catch |err| {
            _ = std.c.pthread_mutex_lock(&self.mu);
            self.removeInFlightLocked(&flight);
            _ = std.c.pthread_cond_broadcast(&self.cond);
            _ = std.c.pthread_mutex_unlock(&self.mu);
            return err;
        };

        _ = std.c.pthread_mutex_lock(&self.mu);
        defer {
            self.removeInFlightLocked(&flight);
            _ = std.c.pthread_cond_broadcast(&self.cond);
            _ = std.c.pthread_mutex_unlock(&self.mu);
        }

        if (self.findLocked(lkey)) |existing| {
            compiled.deinit();
            self.fastInsertLocked(existing);
            return existing.pipe;
        }

        const fn_copy = self.allocator.dupe(u8, fn_name_z) catch {
            compiled.deinit();
            return Error.OutOfMemory;
        };
        const entry = self.allocator.create(CacheEntry) catch {
            self.allocator.free(fn_copy);
            compiled.deinit();
            return Error.OutOfMemory;
        };
        entry.* = .{
            .hash = lkey.hash,
            .dev_raw = lkey.dev_raw,
            .kind = lkey.kind,
            .lang = lkey.lang,
            .math_mode = lkey.math_mode,
            .is_static = lkey.is_static,
            .source_len = lkey.source_len,
            .source_hash_128 = lkey.source_hash_128,
            .fn_name = fn_copy,
            .pipe = compiled,
            .next = null,
        };
        const gop = self.map.getOrPut(self.allocator, lkey.hash) catch {
            self.allocator.destroy(entry);
            self.allocator.free(fn_copy);
            compiled.deinit();
            return Error.OutOfMemory;
        };
        if (gop.found_existing) {
            entry.next = gop.value_ptr.*;
            gop.value_ptr.* = entry;
        } else {
            gop.value_ptr.* = entry;
        }
        self.entry_count += 1;
        self.fastInsertLocked(entry);
        return compiled;
    }

    pub fn getOrCompileLang(
        self: *PipelineCache,
        dev: Device,
        lang: KernelLanguage,
        source: []const u8,
        fn_name_z: [:0]const u8,
        math_mode: MathMode,
    ) Error!Pipeline {
        const lkey = makeContentKey(@intFromPtr(dev.raw), dev.vt.kind, lang, source, fn_name_z, math_mode);
        return self.getOrCompileByKey(dev, lkey, lang, source, fn_name_z, math_mode);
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
        const lkey = makeStaticKey(@intFromPtr(dev.raw), dev.vt.kind, lang, source, fn_name_z, math_mode);
        return self.getOrCompileByKey(dev, lkey, lang, source, fn_name_z, math_mode);
    }

    pub fn getOrCompileBundle(
        self: *PipelineCache,
        dev: Device,
        bundle: KernelBundle,
    ) Error!Pipeline {
        const target = bundle.sourceFor(dev.vt.kind) orelse return Error.UnsupportedOperation;
        return self.getOrCompileLang(dev, target.lang, target.src, bundle.fn_name_z, bundle.math_mode);
    }

    /// Zero-full-source-hash bundle lookup/compile for immutable static / `@embedFile` bundles.
    pub fn getOrCompileStaticBundle(
        self: *PipelineCache,
        dev: Device,
        bundle: KernelBundle,
    ) Error!Pipeline {
        const target = bundle.sourceFor(dev.vt.kind) orelse return Error.UnsupportedOperation;
        return self.getOrCompileStatic(dev, target.lang, target.src, bundle.fn_name_z, bundle.math_mode);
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

    pub fn count(self: *PipelineCache) usize {
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        return self.entry_count;
    }
};
