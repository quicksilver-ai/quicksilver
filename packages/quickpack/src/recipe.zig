//! External Device Recipe System for `quickpack` (`qpk`).
//!
//! Allows device-specific tuning, dependency overrides (`source`, `version`, `rev`, `subdir`,
//! `adapter`, `patches`), environment variables (`env:`), and engine settings (`settings:`)
//! to live OUTSIDE a repo's `quickpack.yaml` (e.g. `recipes/m5-ultra-512.yaml`,
//! passed via `--recipe <path>` or `QPK_RECIPES=<paths>`).
//!
//! Ordered recipes merge deterministically on top of the in-memory `Manifest` (later recipe wins)
//! WITHOUT modifying `quickpack.yaml` on disk.

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const quickdevice = @import("quickdevice");
const devmatch = quickdevice.devmatch;
const qsyaml = @import("qsyaml");
const manifest = @import("manifest.zig");
const adapter = @import("adapter.zig");
const semver = @import("semver.zig");

const Allocator = std.mem.Allocator;

pub const recipe_max_bytes: usize = 1 * 1024 * 1024;
pub const profile_max_bytes: usize = 256 * 1024;
pub const RECIPE_SCHEMA_VERSION: i64 = 1;

pub const OVERRIDE_SECTION_KEYS = manifest.DepKind.SECTION_KEYS;
pub const OVERRIDE_DEP_KEYS = [_][]const u8{
    "source",  "repo",   "url",  "path",     "files",   "subdir", "version",
    "tag",     "rev",    "sha256", "build", "endpoints", "adapter", "patches",
};

/// Projects a qpk `HostProbe` onto the single `devmatch.MatchProfile` device record.
pub fn probeToMatchProfile(probe: HostProbe) devmatch.MatchProfile {
    const ep = if (devmatch.isKnown(probe.endpoint) and !std.ascii.eqlIgnoreCase(probe.endpoint, "default")) probe.endpoint else "";
    const mem_u32: ?u32 = if (probe.memory_gib) |m| (if (m > 0 and m <= std.math.maxInt(u32)) @as(u32, @intCast(m)) else null) else null;
    const cores_u32: ?u32 = if (probe.gpu_cores) |c| (if (c > 0 and c <= std.math.maxInt(u32)) @as(u32, @intCast(c)) else null) else null;
    const cpu_u32: ?u32 = if (probe.cpu_cores) |c| (if (c > 0 and c <= std.math.maxInt(u32)) @as(u32, @intCast(c)) else null) else null;
    const shared_u32: ?u32 = if (probe.shared_mem_kb) |c| (if (c > 0 and c <= std.math.maxInt(u32)) @as(u32, @intCast(c)) else null) else null;
    return .{
        .schema_version = probe.schema_version,
        .device_id = probe.device_id orelse "",
        .chip = probe.chip orelse "",
        .gpu_family = probe.gpu_family orelse "",
        .vendor = if (probe.vendor) |v| (profile_vendor(v)) else .unknown,
        .arch = if (probe.arch) |a| (profile_arch(a)) else .unknown,
        .os = if (probe.os) |o| (profile_os(o)) else .unknown,
        .endpoint = ep,
        .endpoints = probe.endpoints,
        .memory_gb = mem_u32,
        .gpu_cores = cores_u32,
        .cpu_cores = cpu_u32,
        .shared_mem_kb = shared_u32,
        .unified_memory = probe.unified_memory,
        .runtime_abi = probe.runtime_abi orelse "",
        .driver_version = probe.driver_version orelse "",
        .features = probe.features,
        .tags = probe.tags,
    };
}

fn profile_vendor(v: []const u8) devmatch.Vendor {
    return devmatch.Vendor.parse(v) orelse .unknown;
}

fn profile_arch(a: []const u8) devmatch.Arch {
    return devmatch.Arch.parse(a) orelse .unknown;
}

fn profile_os(o: []const u8) devmatch.Os {
    return devmatch.Os.parse(o) orelse .unknown;
}

/// Evaluates `spec` against `probe` using the single `devmatch` exact-match rule.
pub fn matchTargetSpec(spec: *const devmatch.Target, probe: HostProbe) devmatch.MatchOutcome {
    const view = probeToMatchProfile(probe);
    return devmatch.accepts(&view, spec);
}

pub fn targetMatches(spec: *const devmatch.Target, probe: HostProbe) bool {
    return matchTargetSpec(spec, probe).matched;
}

pub fn targetMismatchReason(spec: *const devmatch.Target, probe: HostProbe) ?[]const u8 {
    return matchTargetSpec(spec, probe).mismatch_predicate;
}

fn normalizeArch(a: []const u8) []const u8 {
    if (std.ascii.eqlIgnoreCase(a, "aarch64") or std.ascii.eqlIgnoreCase(a, "arm64")) return "arm64";
    if (std.ascii.eqlIgnoreCase(a, "amd64") or std.ascii.eqlIgnoreCase(a, "x86_64") or std.ascii.eqlIgnoreCase(a, "x64")) return "x86_64";
    return a;
}

fn normalizeOs(o: []const u8) []const u8 {
    if (std.ascii.eqlIgnoreCase(o, "darwin") or std.ascii.eqlIgnoreCase(o, "macos") or std.ascii.eqlIgnoreCase(o, "osx")) return "macos";
    if (std.ascii.eqlIgnoreCase(o, "linux")) return "linux";
    if (std.ascii.eqlIgnoreCase(o, "windows") or std.ascii.eqlIgnoreCase(o, "win32")) return "windows";
    return o;
}

fn endpointMatchesOne(pattern: []const u8, candidate: []const u8) bool {
    if (std.ascii.eqlIgnoreCase(pattern, "default") or std.ascii.eqlIgnoreCase(pattern, candidate)) return true;
    if (candidate.len > pattern.len and
        std.ascii.eqlIgnoreCase(candidate[0..pattern.len], pattern) and
        candidate[pattern.len] == '-')
    {
        return true;
    }
    return false;
}

fn hostDefaultArch() ?[]const u8 {
    return switch (builtin.cpu.arch) {
        .aarch64 => "arm64",
        .x86_64 => "x86_64",
        else => null,
    };
}

fn hostDefaultOs() ?[]const u8 {
    return switch (builtin.os.tag) {
        .macos => "macos",
        .linux => "linux",
        .windows => "windows",
        else => null,
    };
}

pub const ProfileOverrides = std.StringArrayHashMapUnmanaged([]u8);
pub const profile_schema_version: u32 = 1;

pub const HostProbe = struct {
    schema_version: u32 = profile_schema_version,
    name: ?[]const u8 = null,
    os_version: ?[]const u8 = null,
    cpu_cores: ?u64 = null,
    memory_bandwidth_gbs: ?u64 = null,
    shared_mem_kb: ?u64 = null,
    max_threads_per_group: ?u64 = null,
    driver_version: ?[]const u8 = null,
    runtime_abi: ?[]const u8 = null,
    overrides: ?*const ProfileOverrides = null,
    profile_path: ?[]const u8 = null,
    endpoint: []const u8,
    endpoints: []const []const u8 = &.{},
    device: ?[]const u8 = null,
    device_id: ?[]const u8 = null,
    chip: ?[]const u8 = null,
    vendor: ?[]const u8 = null,
    arch: ?[]const u8 = null,
    os: ?[]const u8 = null,
    gpu_family: ?[]const u8 = null,
    memory_gib: ?u64 = null,
    gpu_cores: ?u64 = null,
    unified_memory: ?bool = null,
    features: []const []const u8 = &.{},
    tags: []const []const u8 = &.{},
};

pub const OwnedHostProbe = struct {
    schema_version: u32 = profile_schema_version,
    name: ?[]u8 = null,
    os_version: ?[]u8 = null,
    cpu_cores: ?u64 = null,
    memory_bandwidth_gbs: ?u64 = null,
    shared_mem_kb: ?u64 = null,
    max_threads_per_group: ?u64 = null,
    driver_version: ?[]u8 = null,
    runtime_abi: ?[]u8 = null,
    overrides: ProfileOverrides = .empty,
    endpoint: []u8,
    endpoints: std.ArrayListUnmanaged([]const u8) = .empty,
    device: ?[]u8 = null,
    device_id: ?[]u8 = null,
    chip: ?[]u8 = null,
    vendor: ?[]u8 = null,
    arch: ?[]u8 = null,
    os: ?[]u8 = null,
    gpu_family: ?[]u8 = null,
    memory_gib: ?u64 = null,
    gpu_cores: ?u64 = null,
    unified_memory: ?bool = null,
    features: std.ArrayListUnmanaged([]const u8) = .empty,
    tags: std.ArrayListUnmanaged([]const u8) = .empty,
    profile_path: ?[]u8 = null,

    pub fn deinit(self: *OwnedHostProbe, a: Allocator) void {
        if (self.name) |v| a.free(v);
        if (self.os_version) |v| a.free(v);
        if (self.driver_version) |v| a.free(v);
        if (self.runtime_abi) |v| a.free(v);
        var it = self.overrides.iterator();
        while (it.next()) |kv| {
            a.free(kv.key_ptr.*);
            a.free(kv.value_ptr.*);
        }
        self.overrides.deinit(a);
        a.free(self.endpoint);
        for (self.endpoints.items) |s| a.free(s);
        self.endpoints.deinit(a);
        if (self.device) |d| a.free(d);
        if (self.device_id) |d| a.free(d);
        if (self.chip) |c| a.free(c);
        if (self.vendor) |v| a.free(v);
        if (self.arch) |ar| a.free(ar);
        if (self.os) |o| a.free(o);
        if (self.gpu_family) |gf| a.free(gf);
        for (self.features.items) |f| a.free(f);
        self.features.deinit(a);
        for (self.tags.items) |t| a.free(t);
        self.tags.deinit(a);
        if (self.profile_path) |pp| a.free(pp);
    }

    pub fn asProbe(self: *const OwnedHostProbe) HostProbe {
        return .{
            .name = self.name,
            .os_version = self.os_version,
            .cpu_cores = self.cpu_cores,
            .memory_bandwidth_gbs = self.memory_bandwidth_gbs,
            .shared_mem_kb = self.shared_mem_kb,
            .max_threads_per_group = self.max_threads_per_group,
            .schema_version = self.schema_version,
            .driver_version = self.driver_version,
            .runtime_abi = self.runtime_abi,
            .overrides = &self.overrides,
            .profile_path = self.profile_path,
            .endpoint = self.endpoint,
            .endpoints = self.endpoints.items,
            .device = self.device,
            .device_id = self.device_id,
            .chip = self.chip,
            .vendor = self.vendor,
            .arch = self.arch,
            .os = self.os,
            .gpu_family = self.gpu_family,
            .memory_gib = self.memory_gib,
            .gpu_cores = self.gpu_cores,
            .unified_memory = self.unified_memory,
            .features = self.features.items,
            .tags = self.tags.items,
        };
    }
};

pub const ENDPOINT_ENV_VAR = "QUICKSILVER_ENDPOINT";
pub const DEVICE_ENV_VAR = "QPK_DEVICE";
pub const DEVICE_FILE_ENV_VAR = "QPK_DEVICE_FILE";
pub const RECIPES_ENV_VAR = "QPK_RECIPES";

/// All environment variables that influence target or recipe resolution.
/// Shared by `detectHostProbeWithIoAlloc`, `collectAndApplyRecipes`, and `resolution.hasEnvTargetOrRecipes`.
pub const TARGET_ENV_VARS = [_][:0]const u8{
    ENDPOINT_ENV_VAR,
    DEVICE_ENV_VAR,
    DEVICE_FILE_ENV_VAR,
};

fn getEnvOpt(env_map: ?*const std.process.Environ.Map, key: [:0]const u8) ?[]const u8 {
    if (env_map) |em| {
        if (em.get(key)) |v| {
            if (v.len > 0) return v;
        }
        return null;
    }
    if (std.c.getenv(key.ptr)) |cv| {
        const s = std.mem.span(cv);
        if (s.len > 0) return s;
    }
    return null;
}

fn looksLikeYamlPath(s: []const u8) bool {
    return std.mem.endsWith(u8, s, ".yaml") or std.mem.endsWith(u8, s, ".yml");
}

fn appendConstUnique(a: Allocator, list: *std.ArrayListUnmanaged([]const u8), item: []const u8) Allocator.Error!void {
    const trimmed = std.mem.trim(u8, item, " \t\r\n");
    if (trimmed.len == 0) return;
    for (list.items) |existing| {
        if (std.ascii.eqlIgnoreCase(existing, trimmed)) return;
    }
    const d = try a.dupe(u8, trimmed);
    errdefer a.free(d);
    try list.append(a, d);
}

fn parseStringListOrMapInto(
    a: Allocator,
    v: *const qsyaml.Node,
    out: *std.ArrayListUnmanaged([]const u8),
) !void {
    switch (v.*) {
        .null_ => {},
        .scalar => {
            const s = v.asString(null, null) catch return error.InvalidDeviceProfile;
            try appendConstUnique(a, out, s);
        },
        .list => |arr| {
            for (arr.items.items) |item| {
                const s = item.asString(null, null) catch return error.InvalidDeviceProfile;
                try appendConstUnique(a, out, s);
            }
        },
        .map => |*m| {
            var it = m.entries.iterator();
            while (it.next()) |kv| {
                if (kv.value_ptr.asBool(kv.key_ptr.*, null)) |b| {
                    if (b) try appendConstUnique(a, out, kv.key_ptr.*);
                } else |_| if (kv.value_ptr.asInt(i64, kv.key_ptr.*, null)) |n| {
                    if (n != 0) try appendConstUnique(a, out, kv.key_ptr.*);
                } else |_| if (kv.value_ptr.asString(kv.key_ptr.*, null)) |s| {
                    if (std.ascii.eqlIgnoreCase(s, "true") or std.mem.eql(u8, s, "1")) {
                        try appendConstUnique(a, out, kv.key_ptr.*);
                    }
                } else |_| {}
            }
        },
    }
}

fn parseNonNegU64(v: *const qsyaml.Node) ?u64 {
    if (v.asInt(u64, null, null)) |iv| return iv else |_| {}
    if (v.asString(null, null)) |s| {
        const trimmed = std.mem.trim(u8, s, " \t");
        if (trimmed.len == 0) return null;
        return std.fmt.parseInt(u64, trimmed, 10) catch null;
    } else |_| {}
    return null;
}

fn known(value: []const u8) bool {
    return value.len != 0 and !std.ascii.eqlIgnoreCase(value, "unknown");
}

fn observe(a: Allocator, slot: *?[]u8, raw: []const u8) !void {
    const value = std.mem.trim(u8, raw, " \t\r\n");
    if (!known(value)) return;
    if (slot.*) |prior| {
        if (!std.mem.eql(u8, prior, value)) return error.ConflictingDeviceProfile;
    } else slot.* = try a.dupe(u8, value);
}

fn observeCount(slot: *?u64, value: *const qsyaml.Node) !void {
    const n = parseNonNegU64(value) orelse return error.InvalidDeviceProfile;
    if (n > std.math.maxInt(u32)) return error.InvalidDeviceProfile;
    if (n == 0) return;
    if (slot.* != null and slot.*.? != n) return error.ConflictingDeviceProfile;
    slot.* = n;
}

fn ingestDeviceMap(a: Allocator, m: *const qsyaml.Map, out: *OwnedHostProbe, preferred: *?[]u8, source_path_opt: ?[]const u8) !void {
    if (m.getOptionalInt(i64, "schema_version", null) catch return error.InvalidDeviceProfile) |version| {
        if (version != profile_schema_version)
            return error.UnsupportedDeviceSchema;
    }
    // Overlay-only keys cannot appear in a device profile. A file passed with `--device` is a
    // complete target description, never an additive overlay on the host.
    inline for (.{ "add_features", "remove_features", "add_tags", "remove_tags", "add_endpoints", "remove_endpoints" }) |key| {
        if (m.get(key) != null) return error.InvalidDeviceProfile;
    }
    inline for (.{ "cpu_cores", "memory_bandwidth_gbs", "shared_mem_kb", "max_threads_per_group" }) |field| {
        if (m.get(field)) |v| try observeCount(&@field(out, field), v);
    }
    inline for (.{ "name", "os_version", "device_id", "chip", "vendor", "arch", "os", "gpu_family", "driver_version", "runtime_abi" }) |field| {
        if (m.getOptionalString(field, null) catch return error.InvalidDeviceProfile) |v| {
            const canonical = if (std.mem.eql(u8, field, "arch"))
                normalizeArch(v)
            else if (std.mem.eql(u8, field, "os"))
                normalizeOs(v)
            else if (std.mem.eql(u8, field, "vendor") and std.ascii.eqlIgnoreCase(v, "ati"))
                "amd"
            else
                v;
            try observe(a, &@field(out, field), canonical);
        }
    }
    if (m.getOptionalString("id", null) catch return error.InvalidDeviceProfile) |v| try observe(a, &out.device_id, v);
    if (m.getOptionalString("model", null) catch return error.InvalidDeviceProfile) |v| try observe(a, &out.chip, v);
    if (m.getOptionalString("family", null) catch return error.InvalidDeviceProfile) |v| try observe(a, &out.gpu_family, v);
    if (m.get("device")) |dev_v| {
        if (dev_v.* == .scalar) {
            const v = dev_v.asString("device", null) catch return error.InvalidDeviceProfile;
            try observe(a, &out.device, v);
        }
    }
    inline for (.{ "endpoint", "default_endpoint" }) |key| {
        if (m.getOptionalString(key, null) catch return error.InvalidDeviceProfile) |v| try observe(a, preferred, v);
    }
    inline for (.{ "endpoints", "supported_endpoints" }) |key| {
        if (m.get(key)) |v| {
            const start = out.endpoints.items.len;
            try parseStringListOrMapInto(a, v, &out.endpoints);
            // Preserve declared list order. A capability map has no preferred order.
            if (v.* == .map) {
                std.mem.sort([]const u8, out.endpoints.items[start..], {}, struct {
                    fn less(_: void, lhs: []const u8, rhs: []const u8) bool {
                        return std.mem.lessThan(u8, lhs, rhs);
                    }
                }.less);
            }
        }
    }
    inline for (.{ "vram_gb", "vram_gib", "memory_gib", "memory_gb", "total_gb" }) |key| {
        if (m.get(key)) |v| try observeCount(&out.memory_gib, v);
    }
    inline for (.{ "gpu_cores", "cores" }) |key| {
        if (m.get(key)) |v| try observeCount(&out.gpu_cores, v);
    }
    if (m.getOptionalBool("unified_memory", null) catch return error.InvalidDeviceProfile) |value| {
        if (out.unified_memory != null and out.unified_memory.? != value) return error.ConflictingDeviceProfile;
        out.unified_memory = value;
    }
    // `capabilities:` is refused by `quickdevice` profile parsing; refuse it here too so both
    // tools accept and refuse the same profile YAML.
    if (m.get("capabilities") != null) return error.InvalidDeviceProfile;
    if (m.get("features")) |fv| {
        const skip_nested = switch (fv.*) {
            .map => |*fm| fm.get("features") != null,
            else => false,
        };
        if (!skip_nested)
            try parseStringListOrMapInto(a, fv, &out.features);
    }
    if (m.get("tags")) |v| try parseStringListOrMapInto(a, v, &out.tags);
    if (m.get("overrides")) |raw| {
        const map = raw.asMap("overrides", null) catch return error.InvalidDeviceProfile;
        var it = map.entries.iterator();
        while (it.next()) |kv| {
            const key = kv.key_ptr.*;
            if (!manifest.isSafeCIdent(key)) return error.InvalidDeviceProfile;
            try checkNotReservedOutputKey(key, "device profile", source_path_opt);
            const val = valueToStringAlloc(a, kv.value_ptr) catch return error.InvalidDeviceProfile;
            defer a.free(val);
            if (!isSafeEnvVal(val)) return error.InvalidDeviceProfile;
            if (out.overrides.get(key)) |prev| {
                if (!std.mem.eql(u8, prev, val)) return error.ConflictingDeviceProfile;
            }
            if (isEndpointOverride(key)) try observe(a, preferred, val);
            try AppliedRecipes.putOverwrite(a, &out.overrides, key, val);
        }
    }
}

/// Single owner for output-only environment keys computed and exported by `qpk run`.
/// Refused in device profile `overrides:` and recipe `env:` so child processes cannot
/// observe a different `QPK_ENDPOINT` or `QPK_DEVICE` than the active resolution.
pub fn isReservedOutputKey(key: []const u8) bool {
    return std.mem.eql(u8, key, "QPK_ENDPOINT") or std.mem.eql(u8, key, "QPK_DEVICE");
}

fn checkNotReservedOutputKey(key: []const u8, kind_label: []const u8, source_path_opt: ?[]const u8) error{ReservedOutputKey}!void {
    if (!isReservedOutputKey(key)) return;
    std.debug.print("qpk: reserved output key '{s}' cannot be set in {s} '{s}' (owned by qpk run)\n", .{
        key,
        kind_label,
        source_path_opt orelse "<inline>",
    });
    return error.ReservedOutputKey;
}

fn isEndpointOverride(key: []const u8) bool {
    return std.mem.eql(u8, key, "QUICKSILVER_ENDPOINT");
}

/// Parses a `quickdevice.yaml` capability profile (supports both flat top-level fields and
/// nested `device:`, `host:`, `hardware:`, `gpu:`, `memory:` sections).
pub fn parseDeviceProfileYaml(
    allocator: Allocator,
    text: []const u8,
    out: *OwnedHostProbe,
    allow_endpoint_override: bool,
) !void {
    return parseDeviceProfileYamlAt(allocator, text, null, out, allow_endpoint_override);
}

pub fn parseDeviceProfileYamlAt(
    allocator: Allocator,
    text: []const u8,
    source_path_opt: ?[]const u8,
    out: *OwnedHostProbe,
    allow_endpoint_override: bool,
) !void {
    var doc = qsyaml.parse(allocator, text, .{ .max_bytes = profile_max_bytes }) catch return error.InvalidDeviceProfile;
    defer doc.deinit();
    const root_map = doc.asMap(null) catch return error.InvalidDeviceProfile;

    // A file describes a complete target. Never fill missing fields from the build host.
    var next: OwnedHostProbe = .{ .endpoint = try allocator.dupe(u8, if (allow_endpoint_override) "default" else out.endpoint) };
    errdefer next.deinit(allocator);
    var preferred: ?[]u8 = null;
    defer if (preferred) |ep| allocator.free(ep);
    try ingestDeviceMap(allocator, root_map, &next, &preferred, source_path_opt);
    const sub_sections = [_][]const u8{ "host", "hardware", "device", "gpu", "memory" };
    for (sub_sections) |sec| {
        if (root_map.get(sec)) |sv| {
            if (sv.* == .map) try ingestDeviceMap(allocator, &sv.map, &next, &preferred, source_path_opt);
        }
    }
    const wrapped_version = if (root_map.get("device")) |dv| (if (dv.* == .map) dv.map.get("schema_version") else null) else null;
    if (root_map.get("schema_version") != null or wrapped_version != null) {
        if (next.arch) |arch| {
            if (!std.mem.eql(u8, arch, "arm64") and !std.mem.eql(u8, arch, "x86_64")) return error.InvalidDeviceProfile;
        }
        if (next.os) |os| {
            if (!std.mem.eql(u8, os, "linux") and !std.mem.eql(u8, os, "macos") and !std.mem.eql(u8, os, "windows")) return error.InvalidDeviceProfile;
        }
        if (next.vendor) |vendor| {
            for ([_][]const u8{ "apple", "amd", "nvidia", "intel" }) |allowed| {
                if (std.ascii.eqlIgnoreCase(vendor, allowed)) break;
            } else return error.InvalidDeviceProfile;
        }
    }
    if (next.device_id == null) {
        if (next.name orelse next.chip) |label| {
            var slug: std.ArrayListUnmanaged(u8) = .empty;
            defer slug.deinit(allocator);
            var separator = false;
            for (label) |ch| {
                if (std.ascii.isAlphanumeric(ch)) {
                    if (separator) try slug.append(allocator, '-');
                    try slug.append(allocator, std.ascii.toLower(ch));
                    separator = false;
                } else separator = slug.items.len != 0;
            }
            try observe(allocator, &next.device_id, slug.items);
        }
    }
    if (next.device == null) {
        if (next.device_id orelse next.chip) |id| try setOptDup(allocator, &next.device, id);
    }
    if (preferred) |ep| {
        if (!manifest.isSafeEndpointName(ep) or !known(ep)) return error.InvalidEndpoint;
        if (next.endpoints.items.len == 0) try appendConstUnique(allocator, &next.endpoints, ep);
    }
    if (allow_endpoint_override and next.endpoints.items.len != 0) {
        const selected = try allocator.dupe(u8, preferred orelse next.endpoints.items[0]);
        allocator.free(next.endpoint);
        next.endpoint = selected;
    }
    var supported = next.endpoints.items.len == 0;
    for (next.endpoints.items) |ep| {
        if (!manifest.isSafeEndpointName(ep) or !known(ep)) return error.InvalidDeviceProfile;
        if (std.ascii.eqlIgnoreCase(ep, "default")) return error.InvalidDeviceProfile;
        if (endpointMatchesOne(ep, next.endpoint)) supported = true;
    }
    if (!supported) return error.IncompatibleDeviceEndpoint;
    if (preferred) |requested| {
        for (next.endpoints.items) |ep| {
            if (endpointMatchesOne(ep, requested)) break;
        } else return error.ConflictingDeviceProfile;
    }
    out.deinit(allocator);
    out.* = next;
}

pub fn loadDeviceProfileFile(
    allocator: Allocator,
    io: std.Io,
    file_path: []const u8,
    out: *OwnedHostProbe,
    allow_endpoint_override: bool,
) !void {
    _ = io;
    const text = fsopen.readAlloc(allocator, fsopen.CWD, file_path, .{
        .source = .typed,
        .max_bytes = 1024 * 1024,
    }) catch |err| switch (err) {
        fsopen.Error.NotFound => return error.DeviceProfileNotFound,
        else => return err,
    };
    defer allocator.free(text);
    try parseDeviceProfileYamlAt(allocator, text, file_path, out, allow_endpoint_override);
    try setOptDup(allocator, &out.profile_path, file_path);
}

pub fn detectHostProbeAlloc(
    allocator: Allocator,
    explicit_endpoint: ?[]const u8,
    explicit_device: ?[]const u8,
    env_map: ?*const std.process.Environ.Map,
) !OwnedHostProbe {
    return detectHostProbeWithIoAlloc(allocator, null, explicit_endpoint, explicit_device, env_map);
}

pub fn detectHostProbeWithIoAlloc(
    allocator: Allocator,
    io_opt: ?std.Io,
    explicit_endpoint: ?[]const u8,
    explicit_device: ?[]const u8,
    env_map: ?*const std.process.Environ.Map,
) !OwnedHostProbe {
    const requested = if (explicit_endpoint != null and explicit_endpoint.?.len != 0) explicit_endpoint else null;
    const ep = try manifest.detectActiveEndpointAlloc(allocator, requested, env_map);
    var out: OwnedHostProbe = .{ .endpoint = ep };
    errdefer out.deinit(allocator);

    if (hostDefaultArch()) |da| out.arch = try allocator.dupe(u8, da);
    if (hostDefaultOs()) |do| out.os = try allocator.dupe(u8, do);

    const has_explicit_ep = requested != null or getEnvOpt(env_map, ENDPOINT_ENV_VAR) != null;
    const device = explicit_device orelse getEnvOpt(env_map, DEVICE_ENV_VAR);
    if (device) |raw| {
        const id = std.mem.trim(u8, raw, " \t\r\n");
        if (looksLikeYamlPath(id) or std.mem.indexOfScalar(u8, id, '/') != null) {
            try loadDeviceProfileFile(allocator, io_opt orelse return error.DeviceProfileNotFound, id, &out, !has_explicit_ep);
            return out;
        }
        try observe(allocator, &out.device, id);
        try observe(allocator, &out.device_id, id);
    }
    if (io_opt) |io| {
        if (explicit_device == null) {
            // Only an explicitly named profile file is read: `qpk` never auto-loads a
            // project-local `./quickdevice.yaml` or `~/.quickdevice/device.yaml` on its own.
            // Device profiles and their overlays are owned by `quickdevice`; reading them
            // through a second parser here would bypass its `.project` elevation guard.
            if (getEnvOpt(env_map, DEVICE_FILE_ENV_VAR)) |df| {
                try loadDeviceProfileFile(allocator, io, df, &out, !has_explicit_ep);
            }
            if (out.profile_path != null and device != null) {
                try observe(allocator, &out.device_id, device.?);
                try setOptDup(allocator, &out.device, device.?);
            }
        }
    }

    return out;
}

pub const TargetSpec = devmatch.Target;

pub const DepOverride = struct {
    name: []u8,
    kind: manifest.DepKind,
    source: ?manifest.SourceKind = null,
    repo: ?[]u8 = null,
    url: ?[]u8 = null,
    path: ?[]u8 = null,
    subdir: ?[]u8 = null,
    version: ?[]u8 = null,
    rev: ?[]u8 = null,
    sha256: ?[]u8 = null,
    build_cmd: ?[]u8 = null,
    endpoints: ?std.ArrayListUnmanaged([]u8) = null,
    adapter_recipe: ?[]u8 = null,
    adapter_overlay: ?adapter.AdapterOverlay = null,
    files: std.ArrayListUnmanaged([]u8) = .empty,
    patches: std.ArrayListUnmanaged(manifest.PatchRef) = .empty,

    fn applyFiles(self: *const DepOverride, a: Allocator, dep: *manifest.DepSpec) !void {
        if (self.files.items.len == 0 and self.subdir == null) return;
        for (dep.files.items) |old| a.free(old);
        dep.files.clearRetainingCapacity();
        if (self.files.items.len > 0) {
            if (dep.subdir) |old| a.free(old);
            dep.subdir = null;
        }
        for (self.files.items) |file| {
            const owned = try a.dupe(u8, file);
            errdefer a.free(owned);
            try dep.files.append(a, owned);
        }
    }

    pub fn deinit(self: *DepOverride, a: Allocator) void {
        a.free(self.name);
        if (self.repo) |s| a.free(s);
        if (self.url) |s| a.free(s);
        if (self.path) |s| a.free(s);
        if (self.subdir) |s| a.free(s);
        if (self.version) |s| a.free(s);
        if (self.rev) |s| a.free(s);
        if (self.sha256) |s| a.free(s);
        if (self.build_cmd) |s| a.free(s);
        if (self.endpoints) |*eps| {
            for (eps.items) |e| a.free(e);
            eps.deinit(a);
        }
        if (self.adapter_recipe) |r| a.free(r);
        if (self.adapter_overlay) |*ov| ov.deinit(a);
        for (self.files.items) |file| a.free(file);
        self.files.deinit(a);
        for (self.patches.items) |*p| p.deinit(a);
        self.patches.deinit(a);
    }
};

fn isSafeEnvVal(s: []const u8) bool {
    for (s) |c| {
        if (c == 0 or c == '\n' or c == '\r') return false;
    }
    return true;
}

fn setOptDup(a: Allocator, slot: *?[]u8, val: []const u8) Allocator.Error!void {
    const dup = try a.dupe(u8, val);
    if (slot.*) |old| a.free(old);
    slot.* = dup;
}

fn valueToStringAlloc(a: Allocator, v: *const qsyaml.Node) ![]u8 {
    if (v.* != .scalar) return error.InvalidRecipe;
    if (v.asString(null, null)) |s| return try a.dupe(u8, s) else |_| {}
    if (v.asInt(u64, null, null)) |n| return try std.fmt.allocPrint(a, "{d}", .{n}) else |_| {}
    if (v.asBool(null, null)) |b| return try a.dupe(u8, if (b) "true" else "false") else |_| {}
    return error.InvalidRecipe;
}

fn resolveRelativeToRecipe(allocator: Allocator, io: ?std.Io, recipe_path: ?[]const u8, raw_rel: []const u8) ![]u8 {
    if (!manifest.isSafeRelPath(raw_rel)) return error.InvalidPatch;
    if (io != null) {
        if (recipe_path) |rp| {
            if (std.mem.lastIndexOfScalar(u8, rp, '/')) |slash| {
                const dir = rp[0..slash];
                if (dir.len > 0) {
                    const candidate = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir, raw_rel });
                    if (fsopen.statFollow(allocator, fsopen.CWD, candidate)) |_| {
                        return candidate;
                    } else |_| {
                        allocator.free(candidate);
                    }
                }
            }
        }
    }
    return allocator.dupe(u8, raw_rel);
}

fn parseDepOverride(
    a: Allocator,
    io_opt: ?std.Io,
    recipe_path: ?[]const u8,
    name: []const u8,
    kind: manifest.DepKind,
    tbl: *const qsyaml.Map,
) !DepOverride {
    if (manifest.isGitMetadataSegment(name)) {
        std.debug.print("qpk: refusing recipe dependency '{s}': git metadata name is not allowed\n", .{name});
        return error.GitMetadataPath;
    }
    if (!manifest.isSafeName(name)) return error.InvalidName;
    tbl.expectOnly(&OVERRIDE_DEP_KEYS, null) catch return error.InvalidRecipe;
    var ov: DepOverride = .{
        .name = try a.dupe(u8, name),
        .kind = kind,
    };
    errdefer ov.deinit(a);

    if (tbl.getOptionalString("source", null) catch return error.InvalidSource) |ss| {
        if (manifest.SourceKind.fromString(ss)) |sk| {
            ov.source = sk;
        } else if (manifest.looksLikeShorthandSpec(ss)) {
            var ds = try manifest.parseShorthandSpec(a, ss, name, kind);
            defer ds.deinit(a);
            ov.source = ds.source;
            if (ds.repo) |r| try setOptDup(a, &ov.repo, r);
            if (ds.url) |u| try setOptDup(a, &ov.url, u);
            if (ds.path) |p| try setOptDup(a, &ov.path, p);
            if (ds.subdir) |sd| try setOptDup(a, &ov.subdir, sd);
            if (ds.version) |v| try setOptDup(a, &ov.version, v);
            if (ds.rev) |rv| try setOptDup(a, &ov.rev, rv);
            if (ds.sha256) |sh| try setOptDup(a, &ov.sha256, sh);
            if (ds.build_cmd) |bc| try setOptDup(a, &ov.build_cmd, bc);
        } else {
            return error.InvalidSource;
        }
    }

    if (tbl.getOptionalString("repo", null) catch return error.InvalidRecipe) |s| try setOptDup(a, &ov.repo, s);
    if (tbl.getOptionalString("url", null) catch return error.InvalidRecipe) |s| try setOptDup(a, &ov.url, s);
    if (tbl.getOptionalString("path", null) catch return error.InvalidRecipe) |s| try setOptDup(a, &ov.path, s);
    if (tbl.getOptionalList("files", null) catch return error.InvalidRecipe) |list| {
        if (list.len == 0 or tbl.get("subdir") != null) return error.InvalidSubdir;
        for (list) |item| {
            const path = item.asString("files", null) catch return error.InvalidSubdir;
            if (!manifest.isSafeSubdir(path)) return error.InvalidSubdir;
            const owned = try a.dupe(u8, path);
            errdefer a.free(owned);
            try ov.files.append(a, owned);
        }
    }
    if (tbl.getOptionalString("subdir", null) catch return error.InvalidSubdir) |s| {
        if (!manifest.isSafeSubdir(s)) return error.InvalidSubdir;
        try setOptDup(a, &ov.subdir, s);
    }
    if (tbl.getOptionalString("version", null) catch return error.InvalidVersion) |v| {
        var pr = semver.Range.parse(a, v) catch return error.InvalidVersion;
        pr.deinit(a);
        try setOptDup(a, &ov.version, v);
        if (tbl.get("rev") == null) {
            if (ov.rev) |old_r| {
                a.free(old_r);
                ov.rev = null;
            }
        }
    }
    if (try manifest.exactTag(a, tbl)) |tag| {
        if (ov.rev) |prev| a.free(prev);
        if (ov.version) |prev| a.free(prev);
        ov.version = null;
        ov.rev = tag;
    } else if (tbl.getOptionalString("rev", null) catch return error.InvalidVersion) |s| {
        try setOptDup(a, &ov.rev, s);
        if (tbl.get("version") == null) {
            if (ov.version) |old_v| {
                a.free(old_v);
                ov.version = null;
            }
        }
    }
    if (tbl.getOptionalString("sha256", null) catch return error.InvalidRecipe) |s| try setOptDup(a, &ov.sha256, s);
    if (tbl.getOptionalString("build", null) catch return error.InvalidRecipe) |s| try setOptDup(a, &ov.build_cmd, s);

    if (tbl.getOptionalList("endpoints", null) catch return error.InvalidEndpoint) |arr| {
        var eps: std.ArrayListUnmanaged([]u8) = .empty;
        errdefer {
            for (eps.items) |e| a.free(e);
            eps.deinit(a);
        }
        for (arr) |item| {
            const es = item.asString("endpoints", null) catch return error.InvalidEndpoint;
            if (!manifest.isSafeEndpointName(es)) return error.InvalidEndpoint;
            const d = try a.dupe(u8, es);
            errdefer a.free(d);
            try eps.append(a, d);
        }
        ov.endpoints = eps;
    }

    if (tbl.get("adapter")) |av| {
        switch (av.*) {
            .scalar => {
                const rec = av.asString("adapter", null) catch return error.InvalidAdapter;
                if (!manifest.isSafeRelPath(rec)) return error.InvalidAdapter;
                try setOptDup(a, &ov.adapter_recipe, rec);
            },
            .map => |*amap| {
                ov.adapter_overlay = try adapter.AdapterOverlay.parseFromMap(a, amap);
            },
            else => return error.InvalidAdapter,
        }
    }

    if (tbl.getOptionalList("patches", null) catch return error.InvalidPatch) |arr| {
        var raw_patches: std.ArrayListUnmanaged(manifest.PatchRef) = .empty;
        defer {
            for (raw_patches.items) |*p| p.deinit(a);
            raw_patches.deinit(a);
        }
        try manifest.parsePatchList(a, arr, &raw_patches);
        for (raw_patches.items) |*rp| {
            const resolved_p = try resolveRelativeToRecipe(a, io_opt, recipe_path, rp.path);
            errdefer a.free(resolved_p);
            const rep_d = if (rp.replace) |r| try a.dupe(u8, r) else null;
            errdefer if (rep_d) |r| a.free(r);
            try ov.patches.append(a, .{ .path = resolved_p, .replace = rep_d });
        }
    }

    return ov;
}

pub const Recipe = struct {
    allocator: Allocator,
    name: []u8,
    version: u32 = 1,
    description: ?[]u8 = null,
    source_path: ?[]u8 = null,
    /// Optional parent recipe name in the fallback chain (`fallback: <name>`).
    fallback: ?[]u8 = null,
    /// Exact-match target parsed by `devmatch.parseTargetYaml`.
    target: TargetSpec = .{},
    env: std.StringArrayHashMapUnmanaged([]u8) = .empty,
    settings: std.StringArrayHashMapUnmanaged([]u8) = .empty,
    overrides: std.ArrayListUnmanaged(DepOverride) = .empty,

    pub fn deinit(self: *Recipe) void {
        const a = self.allocator;
        a.free(self.name);
        if (self.description) |d| a.free(d);
        if (self.source_path) |sp| a.free(sp);
        if (self.fallback) |fb| a.free(fb);
        self.target.deinit(a);
        var env_it = self.env.iterator();
        while (env_it.next()) |kv| {
            a.free(kv.key_ptr.*);
            a.free(kv.value_ptr.*);
        }
        self.env.deinit(a);
        var set_it = self.settings.iterator();
        while (set_it.next()) |kv| {
            a.free(kv.key_ptr.*);
            a.free(kv.value_ptr.*);
        }
        self.settings.deinit(a);
        for (self.overrides.items) |*ov| ov.deinit(a);
        self.overrides.deinit(a);
    }

    pub fn parseFromYaml(allocator: Allocator, text: []const u8, source_path_opt: ?[]const u8) !Recipe {
        return parseFromYamlWithIo(allocator, null, text, source_path_opt);
    }

    pub fn parseFromYamlWithIo(
        allocator: Allocator,
        io_opt: ?std.Io,
        text: []const u8,
        source_path_opt: ?[]const u8,
    ) !Recipe {
        var doc = qsyaml.parse(allocator, text, .{ .max_bytes = recipe_max_bytes }) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidRecipe;
        };
        defer doc.deinit();

        const root_map = doc.asMap(null) catch return error.InvalidRecipe;

        if (root_map.getOptionalInt(i64, "schema", null) catch return error.InvalidRecipe) |sv| {
            if (sv > RECIPE_SCHEMA_VERSION) {
                std.debug.print("qpk: recipe schema {d} requires a newer qpk; upgrade qpk\n", .{sv});
                return error.InvalidRecipe;
            }
            if (sv != RECIPE_SCHEMA_VERSION) return error.InvalidRecipe;
        }

        const meta_map: *const qsyaml.Map = if (root_map.getOptionalMap("recipe", null) catch return error.InvalidRecipe) |rm|
            rm
        else
            root_map;

        // Recipe name, `fallback:`, and target predicates are owned by `devmatch`. Target-less
        // recipes (`recipe:`/`env:` and no `target:`/`match:`) are refused with the same rule as
        // `quickdevice check`.
        var parsed = devmatch.parseTargetYaml(allocator, text) catch |err| {
            return switch (err) {
                error.OutOfMemory => error.OutOfMemory,
                error.RangeNotAllowed => error.RangeNotAllowed,
                error.WildcardNotAllowed => error.WildcardNotAllowed,
                error.UnsupportedPredicate => error.UnknownTargetPredicate,
                error.UnknownPredicateKey => error.UnknownTargetPredicate,
                error.InvalidName => error.InvalidName,
                error.MissingTarget => error.MissingTarget,
                error.EmptyTarget, error.DuplicateConstraint, error.InvalidEnumValue, error.InvalidCount, error.EmptyValue => error.InvalidRecipe,
                else => error.InvalidRecipe,
            };
        };
        defer parsed.deinit(allocator);
        const resolved_name = try devmatch.resolveEntryName(allocator, &parsed, text);
        errdefer allocator.free(resolved_name);
        const parsed_ver: u32 = (meta_map.getOptionalInt(u32, "version", null) catch return error.InvalidRecipe) orelse 1;

        var r: Recipe = .{
            .allocator = allocator,
            .name = resolved_name,
            .version = parsed_ver,
        };
        errdefer {
            // `resolved_name` is already owned by `r`; avoid double-free via `r.deinit()`.
            r.name = &.{};
            r.deinit();
        }

        if (meta_map.getOptionalString("description", null) catch return error.InvalidRecipe) |d| {
            r.description = try allocator.dupe(u8, d);
        }
        if (source_path_opt) |sp| {
            r.source_path = try allocator.dupe(u8, sp);
        }

        r.target = parsed.target;
        parsed.target = .{};
        if (parsed.fallback) |fb| {
            r.fallback = try allocator.dupe(u8, fb);
        }

        if (root_map.getOptionalMap("env", null) catch return error.InvalidRecipe) |em| {
            var it = em.entries.iterator();
            while (it.next()) |kv| {
                if (!manifest.isSafeCIdent(kv.key_ptr.*)) return error.InvalidRecipe;
                try checkNotReservedOutputKey(kv.key_ptr.*, "recipe", source_path_opt);
                const val = try valueToStringAlloc(allocator, kv.value_ptr);
                errdefer allocator.free(val);
                if (!isSafeEnvVal(val)) return error.InvalidRecipe;
                const k = try allocator.dupe(u8, kv.key_ptr.*);
                errdefer allocator.free(k);
                try r.env.put(allocator, k, val);
            }
        }

        if (root_map.getOptionalMap("settings", null) catch return error.InvalidRecipe) |sm| {
            var it = sm.entries.iterator();
            while (it.next()) |kv| {
                if (!manifest.isSafeName(kv.key_ptr.*)) return error.InvalidRecipe;
                const val = try valueToStringAlloc(allocator, kv.value_ptr);
                errdefer allocator.free(val);
                if (!isSafeEnvVal(val)) return error.InvalidRecipe;
                const k = try allocator.dupe(u8, kv.key_ptr.*);
                errdefer allocator.free(k);
                try r.settings.put(allocator, k, val);
            }
        }

        if (root_map.getOptionalMap("overrides", null) catch return error.InvalidRecipe) |ov_root| {
            ov_root.expectOnly(&OVERRIDE_SECTION_KEYS, null) catch return error.InvalidRecipe;
            for (manifest.DepKind.ALL) |kind| {
                const sec_map = (ov_root.getOptionalMap(kind.sectionPrefix(), null) catch return error.InvalidRecipe) orelse continue;
                var eit = sec_map.entries.iterator();
                while (eit.next()) |ekv| {
                    switch (ekv.value_ptr.*) {
                        .map => |*dmap| {
                            var dov = try parseDepOverride(allocator, io_opt, source_path_opt, ekv.key_ptr.*, kind, dmap);
                            errdefer dov.deinit(allocator);
                            try r.overrides.append(allocator, dov);
                        },
                        .scalar => {
                            const shorthand = ekv.value_ptr.asString(ekv.key_ptr.*, null) catch return error.InvalidRecipe;
                            var ds = try manifest.parseShorthandSpec(allocator, shorthand, ekv.key_ptr.*, kind);
                            defer ds.deinit(allocator);
                            var dov: DepOverride = .{
                                .name = try allocator.dupe(u8, ds.name),
                                .kind = kind,
                                .source = ds.source,
                            };
                            errdefer dov.deinit(allocator);
                            if (ds.repo) |x| try setOptDup(allocator, &dov.repo, x);
                            if (ds.url) |x| try setOptDup(allocator, &dov.url, x);
                            if (ds.path) |x| try setOptDup(allocator, &dov.path, x);
                            if (ds.subdir) |x| try setOptDup(allocator, &dov.subdir, x);
                            if (ds.version) |x| try setOptDup(allocator, &dov.version, x);
                            if (ds.rev) |x| try setOptDup(allocator, &dov.rev, x);
                            if (ds.sha256) |x| try setOptDup(allocator, &dov.sha256, x);
                            if (ds.build_cmd) |x| try setOptDup(allocator, &dov.build_cmd, x);
                            try r.overrides.append(allocator, dov);
                        },
                        else => return error.InvalidRecipe,
                    }
                }
            }
        }

        return r;
    }

    pub const LoadedRecipe = struct {
        recipe: Recipe,
        sha256: [64]u8,
    };

    /// Opens and reads `file_path` once through `fsopen`, computing the SHA-256 of the
    /// exact parsed bytes so callers never reopen the recipe file for fingerprinting (#348).
    pub fn loadFromFileWithDigest(allocator: Allocator, io: std.Io, file_path: []const u8) !LoadedRecipe {
        const text = fsopen.readAlloc(allocator, fsopen.CWD, file_path, .{
            .source = .typed,
            .max_bytes = recipe_max_bytes,
        }) catch |err| switch (err) {
            fsopen.Error.NotFound => return error.RecipeNotFound,
            else => return err,
        };
        defer allocator.free(text);
        const sha = fsopen.sha256BytesHex(text);
        const r = try parseFromYamlWithIo(allocator, io, text, file_path);
        return .{ .recipe = r, .sha256 = sha };
    }

    pub fn loadFromFile(allocator: Allocator, io: std.Io, file_path: []const u8) !Recipe {
        const loaded = try loadFromFileWithDigest(allocator, io, file_path);
        return loaded.recipe;
    }
};

// ── Deterministic Merging onto In-Memory Manifest ────────────────────────────

pub const AppliedRecipes = struct {
    allocator: Allocator,
    applied_names: std.ArrayListUnmanaged([]u8) = .empty,
    profile_applied: bool = false,
    env_origins: ProfileOverrides = .empty,
    settings_origins: ProfileOverrides = .empty,
    env: std.StringArrayHashMapUnmanaged([]u8) = .empty,
    settings: std.StringArrayHashMapUnmanaged([]u8) = .empty,

    pub fn init(allocator: Allocator) AppliedRecipes {
        return .{ .allocator = allocator };
    }

    /// Call once before processing paths, even when the project has zero recipes.
    pub fn applyProfile(self: *AppliedRecipes, probe: HostProbe) !void {
        if (self.profile_applied) return;
        if (probe.schema_version != profile_schema_version) return error.UnsupportedDeviceSchema;
        if (probe.overrides) |overrides| {
            var it = overrides.iterator();
            while (it.next()) |kv| {
                const key = kv.key_ptr.*;
                const value = if (isEndpointOverride(key)) probe.endpoint else kv.value_ptr.*;
                try putOverwrite(self.allocator, &self.env, key, value);
                const origin: []const u8 = if (isEndpointOverride(key) and !std.mem.eql(u8, value, kv.value_ptr.*))
                    "selected endpoint"
                else
                    probe.profile_path orelse "profile";
                try putOverwrite(self.allocator, &self.env_origins, key, origin);
            }
        }
        self.profile_applied = true;
    }

    pub fn deinit(self: *AppliedRecipes) void {
        const a = self.allocator;
        inline for (.{ "env_origins", "settings_origins" }) |field| {
            const map = &@field(self, field);
            var origins = map.iterator();
            while (origins.next()) |kv| {
                a.free(kv.key_ptr.*);
                a.free(kv.value_ptr.*);
            }
            map.deinit(a);
        }
        for (self.applied_names.items) |n| a.free(n);
        self.applied_names.deinit(a);
        var eit = self.env.iterator();
        while (eit.next()) |kv| {
            a.free(kv.key_ptr.*);
            a.free(kv.value_ptr.*);
        }
        self.env.deinit(a);
        var sit = self.settings.iterator();
        while (sit.next()) |kv| {
            a.free(kv.key_ptr.*);
            a.free(kv.value_ptr.*);
        }
        self.settings.deinit(a);
    }

    fn putOverwrite(a: Allocator, map: *std.StringArrayHashMapUnmanaged([]u8), key: []const u8, val: []const u8) Allocator.Error!void {
        if (map.getPtr(key)) |existing| {
            const v_dup = try a.dupe(u8, val);
            a.free(existing.*);
            existing.* = v_dup;
            return;
        }
        const k_dup = try a.dupe(u8, key);
        errdefer a.free(k_dup);
        const v_dup = try a.dupe(u8, val);
        errdefer a.free(v_dup);
        try map.put(a, k_dup, v_dup);
    }
};

fn mergeAdapterOverlay(a: Allocator, dst: *?adapter.AdapterOverlay, src: *const adapter.AdapterOverlay) Allocator.Error!void {
    if (dst.* == null) {
        dst.* = try src.clone(a);
        return;
    }
    const target = &dst.*.?;
    if (src.kind) |s| try setOptDup(a, &target.kind, s);
    if (src.language) |s| try setOptDup(a, &target.language, s);
    if (src.build) |s| try setOptDup(a, &target.build, s);
    if (src.library) |s| try setOptDup(a, &target.library, s);
    if (src.symbol) |s| try setOptDup(a, &target.symbol, s);
    if (src.shutdown_symbol) |s| try setOptDup(a, &target.shutdown_symbol, s);
    if (src.include) |s| try setOptDup(a, &target.include, s);
    if (src.header) |s| try setOptDup(a, &target.header, s);
    if (src.shim) |s| try setOptDup(a, &target.shim, s);

    var env_it = src.env.iterator();
    while (env_it.next()) |kv| {
        try AppliedRecipes.putOverwrite(a, &target.env, kv.key_ptr.*, kv.value_ptr.*);
    }
    var ep_it = src.entrypoints.iterator();
    while (ep_it.next()) |kv| {
        if (target.entrypoints.getPtr(kv.key_ptr.*)) |existing_ep| {
            const cloned = try kv.value_ptr.clone(a);
            existing_ep.deinit(a);
            existing_ep.* = cloned;
        } else {
            const k_dup = try a.dupe(u8, kv.key_ptr.*);
            errdefer a.free(k_dup);
            var spec_dup = try kv.value_ptr.clone(a);
            errdefer spec_dup.deinit(a);
            try target.entrypoints.put(a, k_dup, spec_dup);
        }
    }
    for (src.extra_deps.items) |*ed| {
        var cloned = try ed.clone(a);
        errdefer cloned.deinit(a);
        try target.extra_deps.append(a, cloned);
    }
}

fn checkReplacements(existing: []const manifest.PatchRef, incoming: manifest.PatchRef) !void {
    const target = incoming.replace orelse return;
    for (existing) |patch| {
        const dest = patch.replace orelse continue;
        if (std.mem.eql(u8, dest, target) and !std.mem.eql(u8, patch.path, incoming.path))
            return error.ConflictingPatchReplacement;
    }
}

fn appendPatchUnique(a: Allocator, dst: *std.ArrayListUnmanaged(manifest.PatchRef), src: *const manifest.PatchRef) Allocator.Error!void {
    for (dst.items) |existing| {
        const same_rep = (existing.replace == null and src.replace == null) or
            (existing.replace != null and src.replace != null and std.mem.eql(u8, existing.replace.?, src.replace.?));
        if (std.mem.eql(u8, existing.path, src.path) and same_rep) return;
    }
    var cloned = try src.clone(a);
    errdefer cloned.deinit(a);
    try dst.append(a, cloned);
}

/// Applies one external `Recipe` onto an in-memory `Manifest` if `r.target` accepts `probe`.
/// Never modifies `quickpack.yaml` on disk. Returns `true` if applied, `false` if skipped.
pub fn applyRecipeToManifest(
    allocator: Allocator,
    m: *manifest.Manifest,
    r: *const Recipe,
    probe: HostProbe,
    out_applied: *AppliedRecipes,
) !bool {
    try out_applied.applyProfile(probe);
    if (matchTargetSpec(&r.target, probe).mismatch_predicate) |predicate| {
        std.debug.print("qpk: skipping recipe '{s}' (target mismatch: {s} for endpoint={s}, device={s})\n", .{
            r.name,
            predicate,
            probe.endpoint,
            probe.device orelse "<none>",
        });
        return false;
    }
    return applyMatchedRecipe(allocator, m, r, probe, out_applied);
}

/// Builds the skipped-recipe diagnostic lines for a sealed set, sorted by line text so
/// output never depends on CLI/`QPK_RECIPES` input order.
pub fn skippedRecipeLines(
    allocator: Allocator,
    recipes: []const *const Recipe,
    chain_idx: []const usize,
    probe: HostProbe,
) ![][]u8 {
    const view = probeToMatchProfile(probe);
    var skipped = std.ArrayListUnmanaged([]u8).empty;
    errdefer {
        for (skipped.items) |s| allocator.free(s);
        skipped.deinit(allocator);
    }
    for (recipes, 0..) |r, i| {
        var in_chain = false;
        for (chain_idx) |ci| {
            if (ci == i) in_chain = true;
        }
        if (in_chain) continue;
        const outcome = devmatch.accepts(&view, &r.target);
        const line = try std.fmt.allocPrint(allocator, "qpk: skipping recipe '{s}' (target mismatch: {s} for endpoint={s}, device={s})", .{
            r.name,
            outcome.mismatch_predicate orelse "mismatch",
            probe.endpoint,
            probe.device orelse "<none>",
        });
        errdefer allocator.free(line);
        try skipped.append(allocator, line);
    }
    std.mem.sort([]u8, skipped.items, {}, struct {
        fn less(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.less);
    return skipped.toOwnedSlice(allocator);
}

/// Seals all loaded external recipes as one fallback-chain set and applies the matching
/// chain root-to-winner (least specific first), ignoring CLI/`QPK_RECIPES` input order.
/// Returns the applied recipe names in the order they were applied.
pub fn applyRecipeChain(
    allocator: Allocator,
    m: *manifest.Manifest,
    recipes: []const *const Recipe,
    probe: HostProbe,
    out_applied: *AppliedRecipes,
) ![]usize {
    try out_applied.applyProfile(probe);
    const n = recipes.len;
    const entries = try allocator.alloc(devmatch.Entry, n);
    defer allocator.free(entries);
    for (recipes, 0..) |r, i| {
        entries[i] = .{
            .name = r.name,
            .fallback = if (r.fallback) |fb| fb else null,
            .target = r.target,
        };
    }
    var conflict: devmatch.SealConflict = undefined;
    const sealed = devmatch.seal(entries, &conflict) catch |err| {
        if (conflict.second_name.len > 0) {
            std.debug.print("qpk: recipe set refused ({s}): '{s}' conflicts with '{s}'", .{
                @errorName(err), conflict.first_name, conflict.second_name,
            });
            if (conflict.field) |f| std.debug.print(" on field {s}", .{f});
            std.debug.print("\n", .{});
        } else {
            std.debug.print("qpk: recipe set refused ({s}): '{s}'\n", .{ @errorName(err), conflict.first_name });
        }
        return err;
    };

    const view = probeToMatchProfile(probe);
    const chain_idx = try devmatch.chain(allocator, sealed, &view);
    defer allocator.free(chain_idx);

    const skipped = try skippedRecipeLines(allocator, recipes, chain_idx, probe);
    defer {
        for (skipped) |line| allocator.free(line);
        allocator.free(skipped);
    }
    for (skipped) |line| std.debug.print("{s}\n", .{line});

    const applied_order = try allocator.alloc(usize, chain_idx.len);
    errdefer allocator.free(applied_order);
    for (chain_idx, 0..) |ci, k| {
        _ = try applyMatchedRecipe(allocator, m, recipes[ci], probe, out_applied);
        applied_order[k] = ci;
    }
    return applied_order;
}

pub fn applyMatchedRecipe(
    allocator: Allocator,
    m: *manifest.Manifest,
    r: *const Recipe,
    probe: HostProbe,
    out_applied: *AppliedRecipes,
) !bool {
    // A recipe cannot change the endpoint after its predicates have been evaluated.
    var routing = r.env.iterator();
    while (routing.next()) |kv| {
        if (isEndpointOverride(kv.key_ptr.*) and !std.mem.eql(u8, kv.value_ptr.*, probe.endpoint) and
            !endpointMatchesOne(kv.value_ptr.*, probe.endpoint)) return error.ConflictingDeviceEndpoint;
    }
    // Reject two different replacement sources before applying any recipe mutations.
    for (r.overrides.items, 0..) |*ov, i| {
        for (ov.patches.items, 0..) |patch, j| {
            if (patch.replace == null) continue;
            if (m.findDep(ov.name)) |dep| try checkReplacements(dep.patches.items, patch);
            for (r.overrides.items[0..i]) |prior| {
                if (std.mem.eql(u8, prior.name, ov.name)) try checkReplacements(prior.patches.items, patch);
            }
            try checkReplacements(ov.patches.items[0..j], patch);
        }
    }
    try out_applied.applied_names.ensureUnusedCapacity(allocator, 1);
    out_applied.applied_names.appendAssumeCapacity(try allocator.dupe(u8, r.name));

    var env_it = r.env.iterator();
    while (env_it.next()) |kv| {
        try AppliedRecipes.putOverwrite(allocator, &out_applied.env, kv.key_ptr.*, kv.value_ptr.*);
        try AppliedRecipes.putOverwrite(allocator, &out_applied.env_origins, kv.key_ptr.*, r.source_path orelse r.name);
    }
    var set_it = r.settings.iterator();
    while (set_it.next()) |kv| {
        try AppliedRecipes.putOverwrite(allocator, &out_applied.settings, kv.key_ptr.*, kv.value_ptr.*);
        try AppliedRecipes.putOverwrite(allocator, &out_applied.settings_origins, kv.key_ptr.*, r.source_path orelse r.name);
    }

    for (r.overrides.items) |*ov| {
        if (m.findDep(ov.name)) |dep| {
            try ov.applyFiles(allocator, dep);
            if (ov.source) |sk| dep.source = sk;
            if (ov.repo) |s| try setOptDup(allocator, &dep.repo, s);
            if (ov.url) |s| try setOptDup(allocator, &dep.url, s);
            if (ov.path) |s| try setOptDup(allocator, &dep.path, s);
            if (ov.subdir) |s| try setOptDup(allocator, &dep.subdir, s);
            if (ov.version) |s| {
                try setOptDup(allocator, &dep.version, s);
                if (ov.rev == null) {
                    if (dep.rev) |old_r| {
                        allocator.free(old_r);
                        dep.rev = null;
                    }
                }
            }
            if (ov.rev) |s| {
                try setOptDup(allocator, &dep.rev, s);
                if (ov.version == null) {
                    if (dep.version) |old_v| {
                        allocator.free(old_v);
                        dep.version = null;
                    }
                }
            }
            if (ov.sha256) |s| try setOptDup(allocator, &dep.sha256, s);
            if (ov.build_cmd) |s| try setOptDup(allocator, &dep.build_cmd, s);
            if (ov.endpoints) |*eps| {
                for (dep.endpoints.items) |old_e| allocator.free(old_e);
                dep.endpoints.clearRetainingCapacity();
                for (eps.items) |e| {
                    const d = try allocator.dupe(u8, e);
                    errdefer allocator.free(d);
                    try dep.endpoints.append(allocator, d);
                }
            }
            if (ov.adapter_recipe) |rec| {
                try setOptDup(allocator, &dep.adapter_recipe, rec);
                if (dep.adapter_overlay) |*old_ov| {
                    old_ov.deinit(allocator);
                    dep.adapter_overlay = null;
                }
            }
            if (ov.adapter_overlay) |*aov| {
                try mergeAdapterOverlay(allocator, &dep.adapter_overlay, aov);
            }
            for (ov.patches.items) |*p| {
                try appendPatchUnique(allocator, &dep.patches, p);
            }
            try setOptDup(allocator, &dep.applied_recipe, r.name);
        } else {
            // Recipe introduces a new device-specific dependency!
            var new_dep: manifest.DepSpec = .{
                .name = try allocator.dupe(u8, ov.name),
                .kind = ov.kind,
                .source = ov.source orelse if (ov.path != null) .path else if (ov.url != null) .url else .github,
            };
            errdefer new_dep.deinit(allocator);
            try ov.applyFiles(allocator, &new_dep);
            if (ov.repo) |s| new_dep.repo = try allocator.dupe(u8, s);
            if (ov.url) |s| new_dep.url = try allocator.dupe(u8, s);
            if (ov.path) |s| new_dep.path = try allocator.dupe(u8, s);
            if (ov.subdir) |s| new_dep.subdir = try allocator.dupe(u8, s);
            if (ov.version) |s| new_dep.version = try allocator.dupe(u8, s);
            if (ov.rev) |s| new_dep.rev = try allocator.dupe(u8, s);
            if (ov.sha256) |s| new_dep.sha256 = try allocator.dupe(u8, s);
            if (ov.build_cmd) |s| new_dep.build_cmd = try allocator.dupe(u8, s);
            if (ov.endpoints) |*eps| {
                for (eps.items) |e| {
                    const d = try allocator.dupe(u8, e);
                    errdefer allocator.free(d);
                    try new_dep.endpoints.append(allocator, d);
                }
            }
            if (ov.adapter_recipe) |rec| new_dep.adapter_recipe = try allocator.dupe(u8, rec);
            if (ov.adapter_overlay) |*aov| new_dep.adapter_overlay = try aov.clone(allocator);
            for (ov.patches.items) |*p| {
                try appendPatchUnique(allocator, &new_dep.patches, p);
            }
            new_dep.applied_recipe = try allocator.dupe(u8, r.name);
            try m.deps.append(allocator, new_dep);
        }
    }

    return true;
}
