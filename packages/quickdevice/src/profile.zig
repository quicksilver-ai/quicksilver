//! Core `DeviceProfile` data model for `quickdevice`.
//!
//! Represents a probed and/or user-declared hardware profile (Apple Silicon Metal/NAX,
//! AMD RDNA 4 / HIP, NVIDIA CUDA, Intel, or CPU-only) that `quickpack` (`qpk`) recipe
//! matchers, C/Swift/Rust/Python hosts, and the `quickdevice` CLI consume deterministically.

const std = @import("std");
const builtin = @import("builtin");

const Allocator = std.mem.Allocator;

pub const CURRENT_SCHEMA_VERSION: u32 = 1;

/// Validates safe lowercase endpoint identifiers (`default`, `metal`, `rdna4`, `rdna4-gfx1201`,
/// `cuda`, `hip`, `cpu`): non-empty, `<= 64` chars, lowercase ASCII `[a-z0-9_-]`, not starting with `-`.
/// Single owner shared by `quickdevice` and `quickpack` (`devmatch` re-exports it).
/// Note: `default` is accepted here because manifests use `default` as an entrypoint key;
/// complete device profiles refuse `default` and `unknown` separately in `validateCompleteProfile`.
pub fn isSafeEndpointName(s: []const u8) bool {
    if (s.len == 0 or s.len > 64) return false;
    if (s[0] == '-') return false;
    for (s) |c| {
        const is_lower_alpha = c >= 'a' and c <= 'z';
        const is_digit = c >= '0' and c <= '9';
        if (!(is_lower_alpha or is_digit or c == '_' or c == '-')) return false;
    }
    return true;
}

/// Validates safe C symbol / environment variable identifiers (`[A-Za-z_][A-Za-z0-9_]*`, `<= 128` chars).
/// Single owner shared by `quickdevice` and `quickpack`.
pub fn isSafeCIdent(s: []const u8) bool {
    if (s.len == 0 or s.len > 128) return false;
    if (!(std.ascii.isAlphabetic(s[0]) or s[0] == '_')) return false;
    for (s[1..]) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_')) return false;
    }
    return true;
}

/// Validates safe environment variable / override values: refuses NUL, CR, and LF.
/// Single owner shared by `quickdevice` and `quickpack`.
pub fn isSafeEnvVal(s: []const u8) bool {
    for (s) |c| {
        if (c == 0 or c == '\n' or c == '\r') return false;
    }
    return true;
}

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

pub const Origin = enum { missing, host, metal, catalog, derived, declared, user, project, environment, explicit };

pub const Provenance = struct {
    name: Origin = .missing,
    device_id: Origin = .missing,
    chip: Origin = .missing,
    vendor: Origin = .missing,
    arch: Origin = .missing,
    os: Origin = .missing,
    gpu_family: Origin = .missing,
    gpu_cores: Origin = .missing,
    cpu_cores: Origin = .missing,
    vram_gb: Origin = .missing,
    unified_memory: Origin = .missing,
    memory_bandwidth_gbs: Origin = .missing,
    shared_mem_kb: Origin = .missing,
    max_threads_per_group: Origin = .missing,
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
    source: Origin = .declared,
    runtime_abi: []const u8 = "",
    name: []const u8 = "",
    device_id: []const u8 = "",
    chip: []const u8 = "",
    vendor: Vendor = .unknown,
    arch: Arch = .unknown,
    os: Os = .unknown,
    gpu_family: []const u8 = "",
    endpoints_origins: std.ArrayListUnmanaged(Origin) = .empty,
    endpoints: []const []const u8 = &.{},
    gpu_cores: u32 = 0,
    cpu_cores: u32 = 0,
    vram_gb: u32 = 0,
    unified_memory: bool = false,
    memory_bandwidth_gbs: u32 = 0,
    shared_mem_kb: u32 = 0,
    max_threads_per_group: u32 = 0,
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
            .gpu_cores = self.gpu_cores,
            .cpu_cores = self.cpu_cores,
            .vram_gb = self.vram_gb,
            .unified_memory = self.unified_memory,
            .memory_bandwidth_gbs = self.memory_bandwidth_gbs,
            .shared_mem_kb = self.shared_mem_kb,
            .max_threads_per_group = self.max_threads_per_group,
        };
        errdefer copy.deinit(allocator);

        copy.runtime_abi = try dupStr(allocator, self.runtime_abi);
        copy.name = try dupStr(allocator, self.name);
        copy.device_id = try dupStr(allocator, self.device_id);
        copy.chip = try dupStr(allocator, self.chip);
        copy.gpu_family = try dupStr(allocator, self.gpu_family);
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

    /// Returns true iff `feature` is present AND was directly observed from hardware
    /// (`.metal` or `.host`), never solely from catalog, derived, declared, or overlay sources.
    pub fn hasObservedFeature(self: *const DeviceProfile, feature: []const u8) bool {
        if (feature.len == 0) return false;
        for (self.features, 0..) |feat, idx| {
            if (!std.ascii.eqlIgnoreCase(feat, feature)) continue;
            if (idx >= self.features_origins.items.len) return false;
            const origin = self.features_origins.items[idx];
            return origin == .metal or origin == .host;
        }
        return false;
    }

    /// Returns true iff this profile carries live hardware-observed Apple10 + Metal 4 + NAX
    /// provenance from `probeHost` (never from declared YAML or environment variables).
    pub fn hasObservedNaxProvenance(self: *const DeviceProfile) bool {
        return self.provenance.gpu_family == .metal and
            std.ascii.eqlIgnoreCase(self.gpu_family, "apple10") and
            self.hasObservedFeature("metal4") and
            self.hasObservedFeature("nax_int8") and
            self.hasObservedFeature("nax_bf16");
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

    pub fn addEndpoint(self: *DeviceProfile, allocator: Allocator, endpoint: []const u8) !void {
        const trimmed = std.mem.trim(u8, endpoint, " \t\r\n");
        if (trimmed.len == 0 or self.hasEndpoint(trimmed)) return;
        try self.endpoints_origins.ensureTotalCapacity(allocator, self.endpoints.len + 1);
        while (self.endpoints_origins.items.len < self.endpoints.len) self.endpoints_origins.appendAssumeCapacity(.missing);
        self.endpoints = try appendStrItem(allocator, self.endpoints, trimmed);
        self.endpoints_origins.appendAssumeCapacity(self.source);
    }

    pub fn addFeature(self: *DeviceProfile, allocator: Allocator, feature: []const u8) !void {
        const trimmed = std.mem.trim(u8, feature, " \t\r\n");
        if (trimmed.len == 0 or self.hasFeature(trimmed)) return;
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

    /// Removes `tag` (case-insensitive) from the tag list and its origin entry.
    pub fn removeTag(self: *DeviceProfile, allocator: Allocator, tag: []const u8) !void {
        if (!self.hasTag(tag)) return;
        try removeListItem(allocator, &self.tags, &self.tags_origins, tag);
    }

    pub fn replaceEndpoints(self: *DeviceProfile, allocator: Allocator, items: []const []const u8) !void {
        const cloned = try cloneStrList(allocator, items);
        freeStrList(allocator, self.endpoints);
        self.endpoints = cloned;
        self.endpoints_origins.clearRetainingCapacity();
        try self.endpoints_origins.ensureTotalCapacity(allocator, items.len);
        for (items) |_| self.endpoints_origins.appendAssumeCapacity(self.source);
    }

    pub fn replaceFeatures(self: *DeviceProfile, allocator: Allocator, items: []const []const u8) !void {
        const cloned = try cloneStrList(allocator, items);
        freeStrList(allocator, self.features);
        self.features = cloned;
        self.features_origins.clearRetainingCapacity();
        try self.features_origins.ensureTotalCapacity(allocator, items.len);
        for (items) |_| self.features_origins.appendAssumeCapacity(self.source);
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
