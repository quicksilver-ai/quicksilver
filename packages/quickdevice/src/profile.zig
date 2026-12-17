//! Core `DeviceProfile` data model for `quickdevice`.
//!
//! Represents a probed and/or user-declared hardware profile (Apple Silicon Metal/NAX,
//! AMD RDNA 4 / HIP, NVIDIA CUDA, Intel, or CPU-only) that `quickpack` (`qpk`) recipe
//! matchers, C/Swift/Rust/Python hosts, and the `quickdevice` CLI consume deterministically.

const std = @import("std");
const builtin = @import("builtin");
const cabi_error = @import("cabi_error");

const Allocator = std.mem.Allocator;

pub const CURRENT_SCHEMA_VERSION: u32 = 1;

pub const Vendor = enum(u8) {
    unknown = 0,
    apple = 1,
    amd = 2,
    nvidia = 3,
    intel = 4,

    pub fn asString(self: Vendor) []const u8 {
        return switch (self) {
            .unknown => "unknown",
            .apple => "apple",
            .amd => "amd",
            .nvidia => "nvidia",
            .intel => "intel",
        };
    }

    pub fn parse(raw: []const u8) ?Vendor {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(s, "apple")) return .apple;
        if (std.ascii.eqlIgnoreCase(s, "amd") or std.ascii.eqlIgnoreCase(s, "ati")) return .amd;
        if (std.ascii.eqlIgnoreCase(s, "nvidia")) return .nvidia;
        if (std.ascii.eqlIgnoreCase(s, "intel")) return .intel;
        if (std.ascii.eqlIgnoreCase(s, "unknown")) return .unknown;
        return null;
    }
};

pub const Arch = enum(u8) {
    unknown = 0,
    arm64 = 1,
    x86_64 = 2,

    pub fn asString(self: Arch) []const u8 {
        return switch (self) {
            .unknown => "unknown",
            .arm64 => "arm64",
            .x86_64 => "x86_64",
        };
    }

    pub fn parse(raw: []const u8) ?Arch {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(s, "arm64") or std.ascii.eqlIgnoreCase(s, "aarch64")) return .arm64;
        if (std.ascii.eqlIgnoreCase(s, "x86_64") or std.ascii.eqlIgnoreCase(s, "amd64") or std.ascii.eqlIgnoreCase(s, "x64")) return .x86_64;
        if (std.ascii.eqlIgnoreCase(s, "unknown")) return .unknown;
        return null;
    }

    pub fn fromBuiltin() Arch {
        return switch (builtin.cpu.arch) {
            .aarch64, .aarch64_be => .arm64,
            .x86_64 => .x86_64,
            else => .unknown,
        };
    }
};

pub const Os = enum(u8) {
    unknown = 0,
    macos = 1,
    linux = 2,
    windows = 3,

    pub fn asString(self: Os) []const u8 {
        return switch (self) {
            .unknown => "unknown",
            .macos => "macos",
            .linux => "linux",
            .windows => "windows",
        };
    }

    pub fn parse(raw: []const u8) ?Os {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(s, "macos") or std.ascii.eqlIgnoreCase(s, "darwin") or std.ascii.eqlIgnoreCase(s, "osx")) return .macos;
        if (std.ascii.eqlIgnoreCase(s, "linux")) return .linux;
        if (std.ascii.eqlIgnoreCase(s, "windows") or std.ascii.eqlIgnoreCase(s, "win32")) return .windows;
        if (std.ascii.eqlIgnoreCase(s, "unknown")) return .unknown;
        return null;
    }

    pub fn fromBuiltin() Os {
        return switch (builtin.os.tag) {
            .macos => .macos,
            .linux => .linux,
            .windows => .windows,
            else => .unknown,
        };
    }
};

pub const Origin = enum {
    missing,
    host,
    metal,
    cuda,
    kfd,
    plugin,
    catalog,
    derived,
    declared,
    user,
    project,
    environment,
    explicit,
};

pub const SkuTier = enum(u8) {
    unknown = 0,
    base = 1,
    pro = 2,
    max = 3,
    ultra = 4,

    pub fn asString(self: SkuTier) []const u8 {
        return switch (self) {
            .unknown => "unknown",
            .base => "base",
            .pro => "pro",
            .max => "max",
            .ultra => "ultra",
        };
    }

    pub fn parse(raw: []const u8) ?SkuTier {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(s, "unknown")) return .unknown;
        if (std.ascii.eqlIgnoreCase(s, "base")) return .base;
        if (std.ascii.eqlIgnoreCase(s, "pro")) return .pro;
        if (std.ascii.eqlIgnoreCase(s, "max")) return .max;
        if (std.ascii.eqlIgnoreCase(s, "ultra")) return .ultra;
        return null;
    }

    /// Infer Apple Silicon SKU tier from a marketing chip string (most-specific first).
    pub fn inferFromChip(chip: []const u8) SkuTier {
        if (chip.len == 0) return .unknown;
        if (containsWordIgnoreCase(chip, "ultra")) return .ultra;
        if (containsWordIgnoreCase(chip, "max")) return .max;
        if (containsWordIgnoreCase(chip, "pro")) return .pro;
        if (containsAppleMSeries(chip)) return .base;
        return .unknown;
    }
};

fn isAsciiWordChar(ch: u8) bool {
    return std.ascii.isAlphanumeric(ch);
}

fn containsWordIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) {
            const left_ok = (i == 0) or !isAsciiWordChar(haystack[i - 1]);
            const right_ok = (i + needle.len == haystack.len) or !isAsciiWordChar(haystack[i + needle.len]);
            if (left_ok and right_ok) return true;
        }
    }
    return false;
}

fn containsAppleMSeries(chip: []const u8) bool {
    var i: usize = 0;
    while (i + 1 < chip.len) : (i += 1) {
        if (chip[i] == 'M' or chip[i] == 'm') {
            const left_ok = (i == 0) or !isAsciiWordChar(chip[i - 1]);
            const next = chip[i + 1];
            const right_ok = (i + 2 == chip.len) or !isAsciiWordChar(chip[i + 2]);
            if (left_ok and next >= '1' and next <= '9' and right_ok) return true;
        }
    }
    return false;
}

pub const ParsedJoinKey = union(enum) {
    none,
    metal_registry_id: u64,
    pci_bus_id: []const u8,
    drm_render_minor: u32,
    ordinal: u32,
};

pub fn parseJoinKey(raw: []const u8) ParsedJoinKey {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0) return .none;
    if (std.mem.startsWith(u8, s, "metal:")) {
        var hex = s["metal:".len..];
        if (std.mem.startsWith(u8, hex, "0x") or std.mem.startsWith(u8, hex, "0X")) {
            hex = hex[2..];
        }
        const id = std.fmt.parseInt(u64, hex, 16) catch return .none;
        return .{ .metal_registry_id = id };
    }
    if (std.mem.startsWith(u8, s, "pci:")) {
        const bus = s["pci:".len..];
        if (bus.len == 0) return .none;
        return .{ .pci_bus_id = bus };
    }
    if (std.mem.startsWith(u8, s, "drm_render:")) {
        const minor = std.fmt.parseInt(u32, s["drm_render:".len..], 10) catch return .none;
        return .{ .drm_render_minor = minor };
    }
    if (std.mem.startsWith(u8, s, "ordinal:")) {
        const ord = std.fmt.parseInt(u32, s["ordinal:".len..], 10) catch return .none;
        return .{ .ordinal = ord };
    }
    return .none;
}

pub const FeatureError = error{
    UnverifiedHardwareFeature,
    OutOfMemory,
};

/// Shared tag for the single `quickdevice` `cabi_error.Slot` thread-local diagnostic buffer.
pub const ErrorSlotTag = struct {};
pub const Err = cabi_error.Slot(ErrorSlotTag, 1024);

pub fn clearLastError() void {
    Err.clear();
}

pub fn setLastError(comptime fmt: []const u8, args: anytype) void {
    Err.setFmt(fmt, args);
}

pub fn getLastError() []const u8 {
    return Err.get();
}

pub fn getLastErrorZ() [*:0]const u8 {
    return Err.getCString();
}

/// Returns true for NAX capability features (`nax`, `nax_*`).
pub fn isNaxFeature(feature: []const u8) bool {
    const s = std.mem.trim(u8, feature, " \t\r\n");
    if (std.ascii.eqlIgnoreCase(s, "nax")) return true;
    return s.len >= 4 and std.ascii.eqlIgnoreCase(s[0..4], "nax_");
}

/// Returns true for hardware-gated Apple/Metal4 features that only the live Metal probe
/// (or a validated standalone declared replay fixture) may carry (#296 D09 single owner).
pub fn isHardwareGatedFeature(feature: []const u8) bool {
    const s = std.mem.trim(u8, feature, " \t\r\n");
    return isNaxFeature(s) or std.ascii.eqlIgnoreCase(s, "metal4");
}

/// Returns true for hardware-gated endpoints (`metal4`) using the same single-owner rule.
pub fn isHardwareGatedEndpoint(endpoint: []const u8) bool {
    const s = std.mem.trim(u8, endpoint, " \t\r\n");
    return std.ascii.eqlIgnoreCase(s, "metal4");
}

/// Extracts the numeric Apple GPU family from `"apple<N>"` (e.g. `"apple10"` -> `10`), or `0`.
pub fn appleFamilyNumber(gpu_family: []const u8) u32 {
    const s = std.mem.trim(u8, gpu_family, " \t\r\n");
    if (s.len <= 5 or !std.ascii.eqlIgnoreCase(s[0..5], "apple")) return 0;
    return std.fmt.parseInt(u32, s[5..], 10) catch 0;
}

pub const Provenance = struct {
    name: Origin = .missing,
    device_id: Origin = .missing,
    chip: Origin = .missing,
    vendor: Origin = .missing,
    arch: Origin = .missing,
    os: Origin = .missing,
    gpu_family: Origin = .missing,
    gpu_arch: Origin = .missing,
    sku_tier: Origin = .missing,
    is_virtual: Origin = .missing,
    gpu_cores: Origin = .missing,
    cpu_cores: Origin = .missing,
    vram_gb: Origin = .missing,
    max_buffer_bytes: Origin = .missing,
    recommended_working_set_bytes: Origin = .missing,
    unified_memory: Origin = .missing,
    memory_bandwidth_gbs: Origin = .missing,
    shared_mem_kb: Origin = .missing,
    shared_mem_per_block_bytes: Origin = .missing,
    max_threads_per_group: Origin = .missing,
    wave_size: Origin = .missing,
    page_size: Origin = .missing,
    api_version: Origin = .missing,
    compute_capability_major: Origin = .missing,
    compute_capability_minor: Origin = .missing,
    compile_target: Origin = .missing,
    device_join_key: Origin = .missing,
    driver_version: Origin = .missing,
    runtime_abi: Origin = .missing,
    os_version: Origin = .missing,
};

pub const KeyValue = struct {
    origin: Origin = .declared,
    key: []const u8,
    value: []const u8,

    pub fn deinit(self: KeyValue, allocator: Allocator) void {
        if (self.key.len > 0) allocator.free(self.key);
        if (self.value.len > 0) allocator.free(self.value);
    }

    pub fn clone(self: KeyValue, allocator: Allocator) !KeyValue {
        const k = try dupStr(allocator, self.key);
        errdefer freeStr(allocator, k);
        const v = try dupStr(allocator, self.value);
        return .{ .key = k, .value = v, .origin = self.origin };
    }
};

pub fn dupStr(allocator: Allocator, s: []const u8) ![]const u8 {
    if (s.len == 0) return "";
    return try allocator.dupe(u8, s);
}

pub fn freeStr(allocator: Allocator, s: []const u8) void {
    if (s.len > 0) allocator.free(s);
}

pub fn freeStrList(allocator: Allocator, list: []const []const u8) void {
    for (list) |item| freeStr(allocator, item);
    if (list.len > 0) allocator.free(list);
}

pub fn cloneStrList(allocator: Allocator, list: []const []const u8) ![]const []const u8 {
    if (list.len == 0) return &.{};
    const out = try allocator.alloc([]const u8, list.len);
    var filled: usize = 0;
    errdefer {
        for (out[0..filled]) |item| freeStr(allocator, item);
        allocator.free(out);
    }
    for (list, 0..) |item, idx| {
        out[idx] = try dupStr(allocator, item);
        filled = idx + 1;
    }
    return out;
}

pub fn freeKvList(allocator: Allocator, list: []const KeyValue) void {
    for (list) |kv| kv.deinit(allocator);
    if (list.len > 0) allocator.free(list);
}

pub fn cloneKvList(allocator: Allocator, list: []const KeyValue) ![]const KeyValue {
    if (list.len == 0) return &.{};
    const out = try allocator.alloc(KeyValue, list.len);
    var filled: usize = 0;
    errdefer {
        for (out[0..filled]) |kv| kv.deinit(allocator);
        allocator.free(out);
    }
    for (list, 0..) |kv, idx| {
        out[idx] = try kv.clone(allocator);
        filled = idx + 1;
    }
    return out;
}

/// Complete, owned hardware capability profile.
///
/// Every non-empty string and non-empty slice field is heap-allocated using the allocator
/// passed to the constructor/mutators and released cleanly by `deinit(allocator)`.
pub const DeviceProfile = struct {
    schema_version: u32 = CURRENT_SCHEMA_VERSION,
    provenance: Provenance = .{},
    source: Origin = .missing,
    standalone_declared_load: bool = false,
    runtime_abi: []const u8 = "",
    name: []const u8 = "",
    device_id: []const u8 = "",
    chip: []const u8 = "",
    vendor: Vendor = .unknown,
    arch: Arch = .unknown,
    os: Os = .unknown,
    gpu_family: []const u8 = "",
    gpu_arch: []const u8 = "",
    sku_tier: SkuTier = .unknown,
    is_virtual: bool = false,
    endpoints_origins: std.ArrayListUnmanaged(Origin) = .empty,
    endpoints: []const []const u8 = &.{},
    gpu_cores: u32 = 0,
    cpu_cores: u32 = 0,
    vram_gb: u32 = 0,
    max_buffer_bytes: u64 = 0,
    recommended_working_set_bytes: u64 = 0,
    unified_memory: bool = false,
    memory_bandwidth_gbs: u32 = 0,
    shared_mem_kb: u32 = 0,
    shared_mem_per_block_bytes: u32 = 0,
    max_threads_per_group: u32 = 0,
    wave_size: u32 = 0,
    page_size: u32 = 0,
    api_version: u32 = 0,
    compute_capability_major: u16 = 0,
    compute_capability_minor: u16 = 0,
    compile_target: []const u8 = "",
    device_join_key: []const u8 = "",
    driver_version: []const u8 = "",
    os_version: []const u8 = "",
    features_origins: std.ArrayListUnmanaged(Origin) = .empty,
    features: []const []const u8 = &.{},
    tags_origins: std.ArrayListUnmanaged(Origin) = .empty,
    tags: []const []const u8 = &.{},
    overrides: []const KeyValue = &.{},

    pub fn deinit(self: *DeviceProfile, allocator: Allocator) void {
        freeStr(allocator, self.runtime_abi);
        freeStr(allocator, self.name);
        freeStr(allocator, self.device_id);
        freeStr(allocator, self.chip);
        freeStr(allocator, self.gpu_family);
        freeStr(allocator, self.gpu_arch);
        freeStr(allocator, self.compile_target);
        freeStr(allocator, self.device_join_key);
        self.endpoints_origins.deinit(allocator);
        freeStrList(allocator, self.endpoints);
        freeStr(allocator, self.driver_version);
        freeStr(allocator, self.os_version);
        self.features_origins.deinit(allocator);
        freeStrList(allocator, self.features);
        self.tags_origins.deinit(allocator);
        freeStrList(allocator, self.tags);
        freeKvList(allocator, self.overrides);
        self.* = .{};
    }

    pub fn clone(self: *const DeviceProfile, allocator: Allocator) !DeviceProfile {
        var copy: DeviceProfile = .{
            .schema_version = self.schema_version,
            .provenance = self.provenance,
            .source = self.source,
            .vendor = self.vendor,
            .arch = self.arch,
            .os = self.os,
            .sku_tier = self.sku_tier,
            .is_virtual = self.is_virtual,
            .gpu_cores = self.gpu_cores,
            .cpu_cores = self.cpu_cores,
            .vram_gb = self.vram_gb,
            .max_buffer_bytes = self.max_buffer_bytes,
            .recommended_working_set_bytes = self.recommended_working_set_bytes,
            .unified_memory = self.unified_memory,
            .memory_bandwidth_gbs = self.memory_bandwidth_gbs,
            .shared_mem_kb = self.shared_mem_kb,
            .shared_mem_per_block_bytes = self.shared_mem_per_block_bytes,
            .max_threads_per_group = self.max_threads_per_group,
            .wave_size = self.wave_size,
            .page_size = self.page_size,
            .api_version = self.api_version,
            .compute_capability_major = self.compute_capability_major,
            .compute_capability_minor = self.compute_capability_minor,
        };
        errdefer copy.deinit(allocator);

        copy.runtime_abi = try dupStr(allocator, self.runtime_abi);
        copy.name = try dupStr(allocator, self.name);
        copy.device_id = try dupStr(allocator, self.device_id);
        copy.chip = try dupStr(allocator, self.chip);
        copy.gpu_family = try dupStr(allocator, self.gpu_family);
        copy.gpu_arch = try dupStr(allocator, self.gpu_arch);
        copy.compile_target = try dupStr(allocator, self.compile_target);
        copy.device_join_key = try dupStr(allocator, self.device_join_key);
        try copy.endpoints_origins.appendSlice(allocator, self.endpoints_origins.items);
        copy.endpoints = try cloneStrList(allocator, self.endpoints);
        copy.driver_version = try dupStr(allocator, self.driver_version);
        copy.os_version = try dupStr(allocator, self.os_version);
        try copy.features_origins.appendSlice(allocator, self.features_origins.items);
        copy.features = try cloneStrList(allocator, self.features);
        try copy.tags_origins.appendSlice(allocator, self.tags_origins.items);
        copy.tags = try cloneStrList(allocator, self.tags);
        copy.overrides = try cloneKvList(allocator, self.overrides);
        return copy;
    }

    pub fn apiMajor(self: *const DeviceProfile) u16 {
        return @intCast(self.api_version >> 16);
    }

    pub fn apiMinor(self: *const DeviceProfile) u16 {
        return @intCast(self.api_version & 0xffff);
    }

    pub fn effectiveSharedMemPerBlockBytes(self: *const DeviceProfile) u32 {
        if (self.shared_mem_per_block_bytes > 0) return self.shared_mem_per_block_bytes;
        return self.shared_mem_kb *| 1024;
    }

    pub fn effectivePageSize(self: *const DeviceProfile) usize {
        if (self.page_size >= 4096 and std.math.isPowerOfTwo(self.page_size)) {
            return self.page_size;
        }
        return std.heap.pageSize();
    }

    pub fn parsedJoinKey(self: *const DeviceProfile) ParsedJoinKey {
        return parseJoinKey(self.device_join_key);
    }

    pub fn hasEndpoint(self: *const DeviceProfile, endpoint: []const u8) bool {
        if (endpoint.len == 0) return false;
        for (self.endpoints) |ep| {
            if (std.ascii.eqlIgnoreCase(ep, endpoint)) return true;
        }
        return false;
    }

    pub fn hasFeature(self: *const DeviceProfile, feature: []const u8) bool {
        if (feature.len == 0) return false;
        for (self.features) |feat| {
            if (std.ascii.eqlIgnoreCase(feat, feature)) return true;
        }
        return false;
    }

    /// Returns true if no identity, vendor, family, endpoint, or feature has been populated yet.
    pub fn isEmptyBaseline(self: *const DeviceProfile) bool {
        return self.device_id.len == 0 and self.chip.len == 0 and self.name.len == 0 and
            self.vendor == .unknown and self.gpu_family.len == 0 and
            self.endpoints.len == 0 and self.features.len == 0;
    }

    /// Enables standalone declared-file loading ONLY when this profile is an empty baseline.
    /// Any attempt to enable standalone mode on an already-probed/populated profile is ignored.
    pub fn beginStandaloneDeclared(self: *DeviceProfile) bool {
        if (!self.isEmptyBaseline()) return false;
        self.standalone_declared_load = true;
        self.source = .declared;
        return true;
    }

    /// Finalizes standalone declared-file loading: disables standalone mode, resets default source
    /// to `.missing` (fail-closed), and validates Rule C hardware feature consistency.
    pub fn finishStandaloneDeclared(self: *DeviceProfile) error{UnverifiedHardwareFeature}!void {
        self.standalone_declared_load = false;
        self.source = .missing;
        try self.validateDeclaredHardwareFeatures();
    }

    pub fn observedFeatureOrigin(self: *const DeviceProfile, feature: []const u8) ?Origin {
        if (feature.len == 0) return null;
        for (self.features, 0..) |feat, idx| {
            if (!std.ascii.eqlIgnoreCase(feat, feature)) continue;
            if (idx >= self.features_origins.items.len) return null;
            const orig = self.features_origins.items[idx];
            return switch (orig) {
                .metal, .cuda, .kfd => orig,
                else => null,
            };
        }
        return null;
    }

    pub fn observedEndpointOrigin(self: *const DeviceProfile, endpoint: []const u8) ?Origin {
        if (endpoint.len == 0) return null;
        for (self.endpoints, 0..) |ep, idx| {
            if (!std.ascii.eqlIgnoreCase(ep, endpoint)) continue;
            if (idx >= self.endpoints_origins.items.len) return null;
            const orig = self.endpoints_origins.items[idx];
            return switch (orig) {
                .metal, .cuda, .kfd => orig,
                else => null,
            };
        }
        return null;
    }

    /// Returns true ONLY when `feature` is present AND backed by a live hardware observation
    /// (`.metal`, `.cuda`, or `.kfd`) — never `.declared`, `.catalog`, `.plugin`, or overlays.
    /// Runtime execution gates (e.g. NAX kernel dispatch) MUST use this predicate (#296 D09).
    pub fn hasObservedFeature(self: *const DeviceProfile, feature: []const u8) bool {
        return self.observedFeatureOrigin(feature) != null;
    }

    /// True ONLY when NAX was hardware-observed by the live Metal probe on Apple10+ with Metal 4.
    pub fn supportsNaxObserved(self: *const DeviceProfile) bool {
        return self.vendor == .apple and
            appleFamilyNumber(self.gpu_family) >= 10 and
            self.apiMajor() >= 4 and
            self.hasObservedFeature("metal4") and
            (self.hasObservedFeature("nax_bf16") or self.hasObservedFeature("nax_int8"));
    }

    /// Validates that any `nax_*` or `metal4` claim on a standalone declared profile is
    /// internally consistent (Apple vendor, family >= 10, and `metal4` present for `nax_*`).
    pub fn validateDeclaredHardwareFeatures(self: *const DeviceProfile) error{UnverifiedHardwareFeature}!void {
        var has_nax = false;
        var has_metal4 = false;
        for (self.features) |item| {
            if (isNaxFeature(item)) has_nax = true;
            if (std.ascii.eqlIgnoreCase(item, "metal4")) has_metal4 = true;
        }
        if ((has_metal4 or self.hasEndpoint("metal4")) and self.vendor != .apple) {
            setLastError("unverified hardware feature 'metal4' requires vendor apple", .{});
            return error.UnverifiedHardwareFeature;
        }
        if (has_nax) {
            if (self.vendor != .apple or appleFamilyNumber(self.gpu_family) < 10 or !has_metal4) {
                setLastError("unverified hardware feature 'nax_*' requires vendor apple, apple10+, and metal4", .{});
                return error.UnverifiedHardwareFeature;
            }
        }
    }

    fn checkFeatureOriginAllowed(self: *const DeviceProfile, trimmed: []const u8) error{UnverifiedHardwareFeature}!void {
        if (!isHardwareGatedFeature(trimmed)) return;
        if (self.observedFeatureOrigin(trimmed) != null) return;
        if (self.source == .metal) {
            if (std.ascii.eqlIgnoreCase(trimmed, "metal4")) {
                if (self.vendor != .apple or self.apiMajor() < 4) {
                    setLastError("unverified hardware feature '{s}' requires Apple Metal 4+", .{trimmed});
                    return error.UnverifiedHardwareFeature;
                }
                return;
            }
            // Rule B: live Metal probe may add nax_* ONLY on Apple10+ with observed Metal 4.
            if (self.vendor != .apple or appleFamilyNumber(self.gpu_family) < 10 or
                self.apiMajor() < 4 or !self.hasObservedFeature("metal4"))
            {
                setLastError("unverified hardware feature '{s}' requires Apple10+ with observed Metal 4", .{trimmed});
                return error.UnverifiedHardwareFeature;
            }
            return;
        }
        if (self.standalone_declared_load and self.source == .declared) return;
        setLastError("unverified hardware feature '{s}' refused from origin '{s}'", .{ trimmed, @tagName(self.source) });
        return error.UnverifiedHardwareFeature;
    }

    fn checkEndpointOriginAllowed(self: *const DeviceProfile, trimmed: []const u8) error{UnverifiedHardwareFeature}!void {
        if (!isHardwareGatedEndpoint(trimmed)) return;
        if (self.observedEndpointOrigin(trimmed) != null) return;
        if (self.source == .metal) {
            if (self.vendor != .apple or self.apiMajor() < 4) {
                setLastError("unverified hardware endpoint '{s}' requires Apple Metal 4+", .{trimmed});
                return error.UnverifiedHardwareFeature;
            }
            return;
        }
        if (self.standalone_declared_load and self.source == .declared) return;
        setLastError("unverified hardware endpoint '{s}' refused from origin '{s}'", .{ trimmed, @tagName(self.source) });
        return error.UnverifiedHardwareFeature;
    }

    pub fn hasTag(self: *const DeviceProfile, tag: []const u8) bool {
        if (tag.len == 0) return false;
        for (self.tags) |t| {
            if (std.ascii.eqlIgnoreCase(t, tag)) return true;
        }
        return false;
    }

    pub fn getOverride(self: *const DeviceProfile, key: []const u8) ?[]const u8 {
        for (self.overrides) |kv| {
            if (std.mem.eql(u8, kv.key, key)) return kv.value;
        }
        return null;
    }

    pub fn setName(self: *DeviceProfile, allocator: Allocator, val: []const u8) !void {
        const dup = try dupStr(allocator, val);
        freeStr(allocator, self.name);
        self.name = dup;
        self.provenance.name = self.source;
    }

    pub fn setDeviceId(self: *DeviceProfile, allocator: Allocator, val: []const u8) !void {
        const dup = try dupStr(allocator, val);
        freeStr(allocator, self.device_id);
        self.device_id = dup;
        self.provenance.device_id = self.source;
    }

    pub fn setChip(self: *DeviceProfile, allocator: Allocator, val: []const u8) !void {
        const dup = try dupStr(allocator, val);
        freeStr(allocator, self.chip);
        self.chip = dup;
        self.provenance.chip = self.source;
    }

    pub fn setGpuFamily(self: *DeviceProfile, allocator: Allocator, val: []const u8) !void {
        const dup = try dupStr(allocator, val);
        freeStr(allocator, self.gpu_family);
        self.gpu_family = dup;
        self.provenance.gpu_family = self.source;
    }

    pub fn setGpuArch(self: *DeviceProfile, allocator: Allocator, val: []const u8) !void {
        const dup = try dupStr(allocator, val);
        freeStr(allocator, self.gpu_arch);
        self.gpu_arch = dup;
        self.provenance.gpu_arch = self.source;
    }

    pub fn setCompileTarget(self: *DeviceProfile, allocator: Allocator, val: []const u8) !void {
        const dup = try dupStr(allocator, val);
        freeStr(allocator, self.compile_target);
        self.compile_target = dup;
        self.provenance.compile_target = self.source;
    }

    pub fn setDeviceJoinKey(self: *DeviceProfile, allocator: Allocator, val: []const u8) !void {
        const dup = try dupStr(allocator, val);
        freeStr(allocator, self.device_join_key);
        self.device_join_key = dup;
        self.provenance.device_join_key = self.source;
    }

    pub fn setDriverVersion(self: *DeviceProfile, allocator: Allocator, val: []const u8) !void {
        const dup = try dupStr(allocator, val);
        freeStr(allocator, self.driver_version);
        self.driver_version = dup;
        self.provenance.driver_version = self.source;
    }

    pub fn setOsVersion(self: *DeviceProfile, allocator: Allocator, val: []const u8) !void {
        const dup = try dupStr(allocator, val);
        freeStr(allocator, self.os_version);
        self.os_version = dup;
        self.provenance.os_version = self.source;
    }

    pub fn addEndpoint(self: *DeviceProfile, allocator: Allocator, endpoint: []const u8) FeatureError!void {
        const trimmed = std.mem.trim(u8, endpoint, " \t\r\n");
        if (trimmed.len == 0) return;
        try self.checkEndpointOriginAllowed(trimmed);
        if (self.hasEndpoint(trimmed)) return;
        try self.endpoints_origins.ensureTotalCapacity(allocator, self.endpoints.len + 1);
        while (self.endpoints_origins.items.len < self.endpoints.len) self.endpoints_origins.appendAssumeCapacity(.missing);
        self.endpoints = try appendStrItem(allocator, self.endpoints, trimmed);
        self.endpoints_origins.appendAssumeCapacity(self.source);
    }

    pub fn addFeature(self: *DeviceProfile, allocator: Allocator, feature: []const u8) FeatureError!void {
        const trimmed = std.mem.trim(u8, feature, " \t\r\n");
        if (trimmed.len == 0) return;
        try self.checkFeatureOriginAllowed(trimmed);
        if (self.hasFeature(trimmed)) return;
        try self.features_origins.ensureTotalCapacity(allocator, self.features.len + 1);
        while (self.features_origins.items.len < self.features.len) self.features_origins.appendAssumeCapacity(.missing);
        self.features = try appendStrItem(allocator, self.features, trimmed);
        self.features_origins.appendAssumeCapacity(self.source);
    }

    pub fn addTag(self: *DeviceProfile, allocator: Allocator, tag: []const u8) !void {
        const trimmed = std.mem.trim(u8, tag, " \t\r\n");
        if (trimmed.len == 0 or self.hasTag(trimmed)) return;
        try self.tags_origins.ensureTotalCapacity(allocator, self.tags.len + 1);
        while (self.tags_origins.items.len < self.tags.len) self.tags_origins.appendAssumeCapacity(.missing);
        self.tags = try appendStrItem(allocator, self.tags, trimmed);
        self.tags_origins.appendAssumeCapacity(self.source);
    }

    /// Removes `endpoint` (case-insensitive) from the endpoint list and its origin entry.
    pub fn removeEndpoint(self: *DeviceProfile, allocator: Allocator, endpoint: []const u8) !void {
        if (!self.hasEndpoint(endpoint)) return;
        try removeListItem(allocator, &self.endpoints, &self.endpoints_origins, endpoint);
    }

    /// Removes `feature` (case-insensitive) from the feature list and its origin entry.
    pub fn removeFeature(self: *DeviceProfile, allocator: Allocator, feature: []const u8) !void {
        if (!self.hasFeature(feature)) return;
        try removeListItem(allocator, &self.features, &self.features_origins, feature);
    }

    pub fn replaceEndpoints(self: *DeviceProfile, allocator: Allocator, items: []const []const u8) FeatureError!void {
        var new_items: std.ArrayListUnmanaged([]const u8) = .empty;
        errdefer {
            for (new_items.items) |it| freeStr(allocator, it);
            new_items.deinit(allocator);
        }
        var new_origins: std.ArrayListUnmanaged(Origin) = .empty;
        errdefer new_origins.deinit(allocator);

        for (items) |item| {
            const trimmed = std.mem.trim(u8, item, " \t\r\n");
            if (trimmed.len == 0) continue;
            var dup_found = false;
            for (new_items.items) |existing| {
                if (std.ascii.eqlIgnoreCase(existing, trimmed)) {
                    dup_found = true;
                    break;
                }
            }
            if (dup_found) continue;
            const obs = self.observedEndpointOrigin(trimmed);
            if (obs == null) try self.checkEndpointOriginAllowed(trimmed);
            try new_items.ensureUnusedCapacity(allocator, 1);
            try new_origins.ensureUnusedCapacity(allocator, 1);
            const d = try dupStr(allocator, trimmed);
            new_items.appendAssumeCapacity(d);
            new_origins.appendAssumeCapacity(obs orelse self.source);
        }

        const owned = try new_items.toOwnedSlice(allocator);
        freeStrList(allocator, self.endpoints);
        self.endpoints = owned;
        self.endpoints_origins.deinit(allocator);
        self.endpoints_origins = new_origins;
    }

    pub fn replaceFeatures(self: *DeviceProfile, allocator: Allocator, items: []const []const u8) FeatureError!void {
        var new_items: std.ArrayListUnmanaged([]const u8) = .empty;
        errdefer {
            for (new_items.items) |it| freeStr(allocator, it);
            new_items.deinit(allocator);
        }
        var new_origins: std.ArrayListUnmanaged(Origin) = .empty;
        errdefer new_origins.deinit(allocator);

        for (items) |item| {
            const trimmed = std.mem.trim(u8, item, " \t\r\n");
            if (trimmed.len == 0) continue;
            var dup_found = false;
            for (new_items.items) |existing| {
                if (std.ascii.eqlIgnoreCase(existing, trimmed)) {
                    dup_found = true;
                    break;
                }
            }
            if (dup_found) continue;
            const obs = self.observedFeatureOrigin(trimmed);
            if (obs == null) try self.checkFeatureOriginAllowed(trimmed);
            try new_items.ensureUnusedCapacity(allocator, 1);
            try new_origins.ensureUnusedCapacity(allocator, 1);
            const d = try dupStr(allocator, trimmed);
            new_items.appendAssumeCapacity(d);
            new_origins.appendAssumeCapacity(obs orelse self.source);
        }

        const owned = try new_items.toOwnedSlice(allocator);
        freeStrList(allocator, self.features);
        self.features = owned;
        self.features_origins.deinit(allocator);
        self.features_origins = new_origins;
    }

    pub fn replaceTags(self: *DeviceProfile, allocator: Allocator, items: []const []const u8) !void {
        const cloned = try cloneStrList(allocator, items);
        freeStrList(allocator, self.tags);
        self.tags = cloned;
        self.tags_origins.clearRetainingCapacity();
        try self.tags_origins.ensureTotalCapacity(allocator, items.len);
        for (items) |_| self.tags_origins.appendAssumeCapacity(self.source);
    }

    pub fn setOverride(self: *DeviceProfile, allocator: Allocator, key: []const u8, value: []const u8) !void {
        const trimmed_key = std.mem.trim(u8, key, " \t\r\n");
        if (trimmed_key.len == 0) return;

        // Update existing key in-place by rebuilding slice with updated value.
        for (self.overrides, 0..) |kv, idx| {
            if (std.mem.eql(u8, kv.key, trimmed_key)) {
                const new_val = try dupStr(allocator, value);
                errdefer freeStr(allocator, new_val);
                const new_slice = try allocator.alloc(KeyValue, self.overrides.len);
                @memcpy(new_slice, self.overrides);
                freeStr(allocator, kv.value);
                new_slice[idx].value = new_val;
                new_slice[idx].origin = self.source;
                allocator.free(self.overrides);
                self.overrides = new_slice;
                return;
            }
        }

        const k_dup = try dupStr(allocator, trimmed_key);
        errdefer freeStr(allocator, k_dup);
        const v_dup = try dupStr(allocator, value);
        errdefer freeStr(allocator, v_dup);

        const new_slice = try allocator.alloc(KeyValue, self.overrides.len + 1);
        if (self.overrides.len > 0) {
            @memcpy(new_slice[0..self.overrides.len], self.overrides);
            allocator.free(self.overrides);
        }
        new_slice[self.overrides.len] = .{ .key = k_dup, .value = v_dup, .origin = self.source };
        self.overrides = new_slice;
    }

    /// Ensures `name` and `device_id` stay consistent when only one is populated.
    pub fn normalizeIdentity(self: *DeviceProfile, allocator: Allocator) !void {
        const prior = self.source;
        self.source = .derived;
        defer self.source = prior;
        if (self.name.len == 0 and self.device_id.len > 0) {
            try self.setName(allocator, self.device_id);
        } else if (self.device_id.len == 0 and self.name.len > 0) {
            const slug = try slugifyAlloc(allocator, self.name);
            freeStr(allocator, self.device_id);
            self.device_id = slug;
            self.provenance.device_id = .derived;
        } else if (self.device_id.len == 0 and self.chip.len > 0) {
            const slug = try slugifyAlloc(allocator, self.chip);
            freeStr(allocator, self.device_id);
            self.device_id = slug;
            self.provenance.device_id = .derived;
            if (self.name.len == 0) {
                try self.setName(allocator, self.device_id);
            }
        }
    }
};

fn removeListItem(
    allocator: Allocator,
    list: *[]const []const u8,
    origins: *std.ArrayListUnmanaged(Origin),
    needle: []const u8,
) !void {
    var found: ?usize = null;
    for (list.*, 0..) |item, idx| {
        if (std.ascii.eqlIgnoreCase(item, needle)) {
            found = idx;
            break;
        }
    }
    const idx = found orelse return;
    const next = try allocator.alloc([]const u8, list.*.len - 1);
    @memcpy(next[0..idx], list.*[0..idx]);
    @memcpy(next[idx..], list.*[idx + 1 ..]);
    freeStr(allocator, list.*[idx]);
    allocator.free(list.*);
    list.* = next;
    if (idx < origins.items.len) _ = origins.orderedRemove(idx);
}

fn appendStrItem(
    allocator: Allocator,
    existing: []const []const u8,
    item: []const u8,
) ![]const []const u8 {
    const dup = try dupStr(allocator, item);
    errdefer freeStr(allocator, dup);
    const new_slice = try allocator.alloc([]const u8, existing.len + 1);
    if (existing.len > 0) {
        @memcpy(new_slice[0..existing.len], existing);
        allocator.free(existing);
    }
    new_slice[existing.len] = dup;
    return new_slice;
}

/// Converts a human chip/device string (e.g. "Apple M5 Ultra") to a canonical lowercase slug ("apple-m5-ultra").
pub fn slugifyAlloc(allocator: Allocator, input: []const u8) ![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(allocator);
    var last_dash = true;
    for (input) |ch| {
        if (std.ascii.isAlphanumeric(ch)) {
            try out.append(allocator, std.ascii.toLower(ch));
            last_dash = false;
        } else if (!last_dash) {
            try out.append(allocator, '-');
            last_dash = true;
        }
    }
    while (out.items.len > 0 and out.items[out.items.len - 1] == '-') {
        _ = out.pop();
    }
    if (out.items.len == 0) {
        try out.appendSlice(allocator, "unknown-device");
    }
    return out.toOwnedSlice(allocator);
}
