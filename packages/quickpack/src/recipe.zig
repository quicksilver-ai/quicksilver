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
const backend_catalog = @import("backend_catalog");
const devmatch = quickdevice.devmatch;
const qsyaml = @import("qsyaml");
const declaration = @import("declaration.zig");
const manifest = @import("manifest.zig");
const adapter = @import("adapter.zig");
const patchsrc = @import("patchsrc.zig");

const Allocator = std.mem.Allocator;

pub const recipe_max_bytes: usize = 1 * 1024 * 1024;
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
        .features_origins = probe.features_origins,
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
    features_origins: []const quickdevice.Origin = &.{},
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
    features_origins: std.ArrayListUnmanaged(quickdevice.Origin) = .empty,
    tags: std.ArrayListUnmanaged([]const u8) = .empty,
    profile_path: ?[]u8 = null,
    /// Resolved `quickdevice.DeviceProfile` with per-field and per-feature origins intact.
    device_profile: quickdevice.DeviceProfile = .{},
    /// `"probed"` or `"declared"` for concise one-line command diagnostics.
    origin_label: []const u8 = "probed",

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
        self.features_origins.deinit(a);
        for (self.tags.items) |t| a.free(t);
        self.tags.deinit(a);
        if (self.profile_path) |pp| a.free(pp);
        self.device_profile.deinit(a);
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
            .features_origins = self.features_origins.items,
            .tags = self.tags.items,
        };
    }
};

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

fn observe(a: Allocator, slot: *?[]u8, raw: []const u8) !void {
    const value = std.mem.trim(u8, raw, " \t\r\n");
    if (!devmatch.isKnown(value)) return;
    if (slot.*) |prior| {
        if (!std.mem.eql(u8, prior, value)) return error.ConflictingDeviceProfile;
    } else slot.* = try a.dupe(u8, value);
}

fn appendCatalogBackends(allocator: Allocator, list: *std.ArrayListUnmanaged([]const u8)) Allocator.Error!void {
    for (backend_catalog.ENTRIES) |entry| {
        if (!strSliceContains(list.items, entry.shorthand)) {
            try list.append(allocator, entry.shorthand);
        }
    }
    if (!strSliceContains(list.items, "cpu")) {
        try list.append(allocator, "cpu");
    }
}

fn strSliceContains(haystack: []const []const u8, needle: []const u8) bool {
    for (haystack) |item| {
        if (std.ascii.eqlIgnoreCase(item, needle)) return true;
    }
    return false;
}

pub const CPU_FALLBACK_NOTICE = "no usable GPU backend; using cpu";

fn appendCanonicalBackendUnique(
    allocator: Allocator,
    list: *std.ArrayListUnmanaged([]const u8),
    token: []const u8,
) Allocator.Error!void {
    if (quickdevice.canonicalBackendName(token)) |canon| {
        if (!strSliceContains(list.items, canon)) {
            try list.append(allocator, canon);
        }
    }
}

/// Derives the `provided` backend list from a package manifest (#826, #822):
///   named backend keys in `entrypoints:` (catalog shorthands + `"cpu"`)
///   ∪ top-level `endpoints:`
///   ∪ backend kinds of `backends:` deps (via `backend_catalog.byLibStem` and dep `endpoints:`).
/// `default:` and OS/arch keys (`macos-arm64`, `linux-x86_64`, ...) contribute nothing on their
/// own — they name platform builds, not backends.
///
/// When that union is non-empty, returns ONLY that exact union (never widened to the catalog,
/// and `"cpu"` is included only when explicitly named). When the union is empty (or no manifest
/// is present), the package is backend-agnostic and resolves with no package constraint
/// (`backend_catalog.ENTRIES` + `"cpu"`).
pub fn manifestProvidedBackendsAlloc(
    allocator: Allocator,
    m_opt: ?*const manifest.Manifest,
) Allocator.Error![]const []const u8 {
    var list: std.ArrayListUnmanaged([]const u8) = .empty;
    errdefer list.deinit(allocator);

    const m = m_opt orelse {
        try appendCatalogBackends(allocator, &list);
        return list.toOwnedSlice(allocator);
    };

    var ep_it = m.entrypoints.iterator();
    while (ep_it.next()) |kv| {
        try appendCanonicalBackendUnique(allocator, &list, kv.key_ptr.*);
    }

    for (m.endpoints.items) |ep| {
        try appendCanonicalBackendUnique(allocator, &list, ep);
    }

    for (m.deps.items) |dep| {
        if (dep.kind != .backend) continue;
        if (backend_catalog.byLibStem(dep.name)) |entry| {
            try appendCanonicalBackendUnique(allocator, &list, entry.shorthand);
        } else {
            try appendCanonicalBackendUnique(allocator, &list, dep.name);
        }
        for (dep.endpoints.items) |ep| {
            try appendCanonicalBackendUnique(allocator, &list, ep);
        }
    }

    if (list.items.len == 0) {
        try appendCatalogBackends(allocator, &list);
    }
    return list.toOwnedSlice(allocator);
}

fn appendFeatureWithOriginUnique(
    a: Allocator,
    features: *std.ArrayListUnmanaged([]const u8),
    origins: *std.ArrayListUnmanaged(quickdevice.Origin),
    item: []const u8,
    origin: quickdevice.Origin,
) Allocator.Error!void {
    const trimmed = std.mem.trim(u8, item, " \t\r\n");
    if (trimmed.len == 0) return;
    for (features.items) |existing| {
        if (std.ascii.eqlIgnoreCase(existing, trimmed)) return;
    }
    const d = try a.dupe(u8, trimmed);
    errdefer a.free(d);
    try features.append(a, d);
    errdefer _ = features.pop();
    try origins.append(a, origin);
}

/// Projects a `quickdevice.DeviceResolution` onto `qpk`'s `OwnedHostProbe` (preserving
/// per-feature provenance origins for attested-feature matching, #826).
pub fn probeFromResolution(
    allocator: Allocator,
    res: *const quickdevice.DeviceResolution,
    source_path_opt: ?[]const u8,
) !OwnedHostProbe {
    return ownedHostProbeFromDeviceProfile(allocator, &res.profile, source_path_opt, res.backend);
}

/// Projects a resolved `quickdevice.DeviceProfile` and backend choice onto `qpk`'s
/// `OwnedHostProbe`, preserving per-feature origins for attested-feature matching (#826)
/// and checking reserved keys via `declaration` (#695).
fn ownedHostProbeFromDeviceProfile(
    allocator: Allocator,
    dp: *const devmatch.DeviceProfile,
    source_path_opt: ?[]const u8,
    resolved_endpoint: []const u8,
) !OwnedHostProbe {
    var next: OwnedHostProbe = .{
        .schema_version = dp.schema_version,
        .endpoint = try allocator.dupe(u8, resolved_endpoint),
        .device_profile = try dp.clone(allocator),
        .origin_label = if (source_path_opt != null) "declared" else "probed",
    };
    errdefer next.deinit(allocator);

    if (devmatch.isKnown(dp.name)) next.name = try allocator.dupe(u8, dp.name);
    if (devmatch.isKnown(dp.os_version)) next.os_version = try allocator.dupe(u8, dp.os_version);
    if (devmatch.isKnown(dp.driver_version)) next.driver_version = try allocator.dupe(u8, dp.driver_version);
    if (devmatch.isKnown(dp.runtime_abi)) next.runtime_abi = try allocator.dupe(u8, dp.runtime_abi);
    if (devmatch.isKnown(dp.device_id)) next.device_id = try allocator.dupe(u8, dp.device_id);
    if (devmatch.isKnown(dp.chip)) next.chip = try allocator.dupe(u8, dp.chip);
    if (devmatch.isKnown(dp.gpu_family)) next.gpu_family = try allocator.dupe(u8, dp.gpu_family);
    if (dp.vendor != .unknown) next.vendor = try allocator.dupe(u8, dp.vendor.asString());
    if (dp.arch != .unknown) next.arch = try allocator.dupe(u8, dp.arch.asString());
    if (dp.os != .unknown) next.os = try allocator.dupe(u8, dp.os.asString());

    if (dp.cpu_cores > 0) next.cpu_cores = dp.cpu_cores;
    if (dp.memory_bandwidth_gbs > 0) next.memory_bandwidth_gbs = dp.memory_bandwidth_gbs;
    if (dp.shared_mem_kb > 0) next.shared_mem_kb = dp.shared_mem_kb;
    if (dp.max_threads_per_group > 0) next.max_threads_per_group = dp.max_threads_per_group;
    if (dp.vram_gb > 0) next.memory_gib = dp.vram_gb;
    if (dp.gpu_cores > 0) next.gpu_cores = dp.gpu_cores;
    if (dp.provenance.unified_memory != .missing) next.unified_memory = dp.unified_memory;

    for (dp.endpoints) |ep| try appendConstUnique(allocator, &next.endpoints, ep);
    for (dp.features, 0..) |f, fi| {
        const orig: quickdevice.Origin = if (fi < dp.features_origins.items.len) dp.features_origins.items[fi] else .declared;
        try appendFeatureWithOriginUnique(allocator, &next.features, &next.features_origins, f, orig);
    }
    for (dp.tags) |t| try appendConstUnique(allocator, &next.tags, t);

    for (dp.overrides) |kv| {
        if (!declaration.isEndpointVar(kv.key)) {
            try declaration.checkNotReservedKey(kv.key, "device profile", source_path_opt);
        } else {
            // D4a: a profile's `overrides: QUICKSILVER_ENDPOINT` stays a profile
            // preference (consumed by quickdevice.resolveDevice) and is never copied
            // into any child environment.
            continue;
        }
        try AppliedRecipes.putOverwrite(allocator, &next.overrides, kv.key, kv.value);
    }

    if (next.device == null) {
        if (next.device_id orelse next.chip) |id| try setOptDup(allocator, &next.device, id);
    }
    return next;
}

/// Parses a complete `quickdevice.yaml` capability profile through the single
/// `quickdevice` reader (`devmatch.yaml.parseCompleteProfile`, #620 S1) and resolves
/// its active endpoint through the single `devmatch.resolveBackend` decider (#826).
pub fn parseDeviceProfileYaml(
    allocator: Allocator,
    text: []const u8,
    out: *OwnedHostProbe,
    allow_endpoint_override: bool,
) !void {
    return parseDeviceProfileYamlAt(allocator, text, null, out, allow_endpoint_override);
}

fn parseCompleteProfileFileDiag(
    allocator: Allocator,
    text: []const u8,
    source_path_opt: ?[]const u8,
) !quickdevice.DeviceProfile {
    var diag: devmatch.yaml.ProfileDiagnostic = .{};
    return devmatch.yaml.parseCompleteProfile(allocator, text, &diag) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
        if (diag.hasMessage()) {
            std.debug.print("qpk: invalid device profile '{s}' (key '{s}'): {s}\n", .{
                source_path_opt orelse "<inline>",
                diag.key(),
                diag.reason(),
            });
        } else {
            std.debug.print("qpk: invalid device profile '{s}': {s}\n", .{
                source_path_opt orelse "<inline>",
                @errorName(err),
            });
        }
        return error.InvalidDeviceProfile;
    };
}

pub fn parseDeviceProfileYamlAt(
    allocator: Allocator,
    text: []const u8,
    source_path_opt: ?[]const u8,
    out: *OwnedHostProbe,
    allow_endpoint_override: bool,
) !void {
    var dp = try parseCompleteProfileFileDiag(allocator, text, source_path_opt);
    defer dp.deinit(allocator);

    const explicit_ep: ?[]const u8 = if (!allow_endpoint_override and out.endpoint.len > 0 and !std.ascii.eqlIgnoreCase(out.endpoint, "default"))
        out.endpoint
    else
        null;
    const provided = try manifestProvidedBackendsAlloc(allocator, null);
    defer allocator.free(provided);
    const pure = try devmatch.resolveBackend(
        allocator,
        .{},
        null,
        &dp,
        .{
            .explicit_endpoint = explicit_ep,
            .provided = provided,
        },
        null,
    );
    const next = try ownedHostProbeFromDeviceProfile(
        allocator,
        &dp,
        source_path_opt,
        pure.backend,
    );
    out.deinit(allocator);
    out.* = next;
}

pub fn loadDeviceProfileFile(
    allocator: Allocator,
    io: std.Io,
    file_path: []const u8,
    out: *OwnedHostProbe,
    allow_endpoint_override: bool,
    provided_opt: ?[]const []const u8,
) !void {
    const text = fsopen.readAlloc(allocator, fsopen.CWD, file_path, .{
        .source = .typed,
        .max_bytes = devmatch.yaml.COMPLETE_PROFILE_MAX_BYTES,
    }) catch |err| switch (err) {
        fsopen.Error.NotFound => return error.DeviceProfileNotFound,
        else => return err,
    };
    defer allocator.free(text);
    var dp = try parseCompleteProfileFileDiag(allocator, text, file_path);
    defer dp.deinit(allocator);

    var owned_provided: ?[]const []const u8 = null;
    defer if (owned_provided) |p| allocator.free(p);
    const provided: []const []const u8 = if (provided_opt) |p|
        (if (p.len > 0) p else blk_p: {
            owned_provided = try manifestProvidedBackendsAlloc(allocator, null);
            break :blk_p owned_provided.?;
        })
    else blk_p: {
        owned_provided = try manifestProvidedBackendsAlloc(allocator, null);
        break :blk_p owned_provided.?;
    };

    const explicit_ep: ?[]const u8 = if (!allow_endpoint_override and out.endpoint.len > 0 and !std.ascii.eqlIgnoreCase(out.endpoint, "default"))
        out.endpoint
    else
        null;
    var choice: quickdevice.BackendChoicePrompt = .{};
    defer choice.deinit(allocator);
    var res = quickdevice.resolveDevice(allocator, io, .{
        .explicit_endpoint = explicit_ep,
        .declared_profile = &dp,
        .project_dir = null,
        .provided = provided,
        .probe_options = .{
            .query_metal = (builtin.os.tag == .macos),
            .load_overlays = false,
        },
    }, &choice) catch |err| switch (err) {
        error.BackendChoiceNeeded, error.UnsupportedEndpoint, error.InvalidEndpoint, error.NoUsableBackend, error.UnknownDeviceId => {
            if (choice.formatRefusal(allocator)) |msg| {
                defer allocator.free(msg);
                std.debug.print("qpk: {s}\n", .{msg});
            } else |_| {}
            return err;
        },
        else => return err,
    };
    defer res.deinit(allocator);
    if (res.rule == .cpu_fallback) {
        std.debug.print("qpk: {s}\n", .{CPU_FALLBACK_NOTICE});
    }

    const next = try ownedHostProbeFromDeviceProfile(allocator, &res.profile, file_path, res.backend);
    out.deinit(allocator);
    out.* = next;
    try setOptDup(allocator, &out.profile_path, file_path);
}

pub fn resolveDeclarationWithIoAlloc(
    allocator: Allocator,
    io_opt: ?std.Io,
    decl: *const declaration.Declaration,
) !OwnedHostProbe {
    return resolveDeclarationWithEnvAlloc(allocator, io_opt, decl, null, null);
}

pub fn resolveDeclarationWithEnvAlloc(
    allocator: Allocator,
    io_opt: ?std.Io,
    decl: *const declaration.Declaration,
    home_dir: ?[]const u8,
    m_opt: ?*const manifest.Manifest,
) !OwnedHostProbe {
    const provided = try manifestProvidedBackendsAlloc(allocator, m_opt);
    defer allocator.free(provided);

    const allow_ep_override = decl.endpoint == null;
    if (decl.device == .file) {
        var out: OwnedHostProbe = .{
            .endpoint = try allocator.dupe(u8, decl.endpoint orelse "default"),
        };
        errdefer out.deinit(allocator);
        // Only an explicitly named profile file is read: `qpk` never auto-loads a
        // project-local `./quickdevice.yaml` or `~/.quickdevice/device.yaml` on its own.
        try loadDeviceProfileFile(allocator, io_opt orelse return error.DeviceProfileNotFound, decl.device.file, &out, allow_ep_override, provided);
        return out;
    }

    var choice: quickdevice.BackendChoicePrompt = .{};
    defer choice.deinit(allocator);
    const catalog_id: ?[]const u8 = if (decl.device == .id) decl.device.id else null;
    var res = quickdevice.resolveDevice(allocator, io_opt, .{
        .explicit_endpoint = decl.endpoint,
        .declared_profile = null,
        .declared_device_id = catalog_id,
        .project_dir = if (catalog_id == null) "." else null,
        .home_dir = home_dir,
        .provided = provided,
        .warn_malformed_choice = true,
        .probe_options = .{
            .query_metal = (builtin.os.tag == .macos),
            .load_overlays = false,
        },
    }, &choice) catch |err| switch (err) {
        error.BackendChoiceNeeded, error.UnsupportedEndpoint, error.InvalidEndpoint, error.NoUsableBackend, error.UnknownDeviceId => {
            if (choice.formatRefusal(allocator)) |msg| {
                defer allocator.free(msg);
                std.debug.print("qpk: {s}\n", .{msg});
            } else |_| {}
            return err;
        },
        else => return err,
    };
    defer res.deinit(allocator);
    if (res.rule == .cpu_fallback) {
        std.debug.print("qpk: {s}\n", .{CPU_FALLBACK_NOTICE});
    }

    var out = try ownedHostProbeFromDeviceProfile(allocator, &res.profile, null, res.backend);
    errdefer out.deinit(allocator);
    if (catalog_id != null) {
        out.origin_label = "declared";
    }
    return out;
}

pub const TargetEnv = declaration.EnvInput;

pub fn detectHostProbeAlloc(
    allocator: Allocator,
    explicit_endpoint: ?[]const u8,
    explicit_device: ?[]const u8,
    target_env: TargetEnv,
) !OwnedHostProbe {
    return detectHostProbeForManifestAlloc(allocator, null, null, explicit_endpoint, explicit_device, target_env);
}

pub fn detectHostProbeWithIoAlloc(
    allocator: Allocator,
    io_opt: ?std.Io,
    explicit_endpoint: ?[]const u8,
    explicit_device: ?[]const u8,
    target_env: TargetEnv,
) !OwnedHostProbe {
    return detectHostProbeWithManifestAlloc(allocator, io_opt, explicit_endpoint, explicit_device, target_env, null);
}

pub fn detectHostProbeForManifestAlloc(
    allocator: Allocator,
    io_opt: ?std.Io,
    m_opt: ?*const manifest.Manifest,
    explicit_endpoint: ?[]const u8,
    explicit_device: ?[]const u8,
    target_env: TargetEnv,
) !OwnedHostProbe {
    return detectHostProbeWithManifestAlloc(allocator, io_opt, explicit_endpoint, explicit_device, target_env, m_opt);
}

pub fn detectHostProbeWithManifestAlloc(
    allocator: Allocator,
    io_opt: ?std.Io,
    explicit_endpoint: ?[]const u8,
    explicit_device: ?[]const u8,
    target_env: TargetEnv,
    m_opt: ?*const manifest.Manifest,
) !OwnedHostProbe {
    const cwd_opt = if (io_opt) |io| try std.process.currentPathAlloc(io, allocator) else null;
    defer if (cwd_opt) |c| allocator.free(c);
    var decl = try declaration.classify(allocator, .{
        .endpoint = explicit_endpoint,
        .device = explicit_device,
    }, target_env, cwd_opt orelse "");
    defer decl.deinit(allocator);
    return resolveDeclarationWithEnvAlloc(allocator, io_opt, &decl, target_env.home, m_opt);
}

/// Emits one concise stderr line summarizing the resolved device, backend, and
/// `target:`-filtered dependencies for commands that resolve the device/deps.
pub fn printDeviceSummaryLine(
    allocator: Allocator,
    m_opt: ?*const manifest.Manifest,
    probe: *const OwnedHostProbe,
) void {
    const id_label = probe.gpu_family orelse probe.device_id orelse probe.device orelse "cpu";
    const chip_label = probe.chip orelse "unknown";

    var matched: std.ArrayListUnmanaged([]const u8) = .empty;
    defer matched.deinit(allocator);
    var skipped: std.ArrayListUnmanaged([]const u8) = .empty;
    defer skipped.deinit(allocator);

    if (m_opt) |m| {
        for (m.deps.items) |*d| {
            if (d.target == null) continue;
            if (d.matchesDevice(probe.endpoint, &probe.device_profile)) {
                matched.append(allocator, d.name) catch {};
            } else {
                skipped.append(allocator, d.name) catch {};
            }
        }
        std.mem.sort([]const u8, matched.items, {}, struct {
            fn less(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.less);
        std.mem.sort([]const u8, skipped.items, {}, struct {
            fn less(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.less);
    }

    std.debug.print("qpk: device {s} \"{s}\" ({s}), backend {s}; targets matched=[", .{
        id_label,
        chip_label,
        probe.origin_label,
        probe.endpoint,
    });
    if (matched.items.len == 0) {
        std.debug.print("none", .{});
    } else {
        for (matched.items, 0..) |name, idx| {
            if (idx > 0) std.debug.print(",", .{});
            std.debug.print("{s}", .{name});
        }
    }
    std.debug.print("] skipped=[", .{});
    if (skipped.items.len == 0) {
        std.debug.print("none", .{});
    } else {
        for (skipped.items, 0..) |name, idx| {
            if (idx > 0) std.debug.print(",", .{});
            std.debug.print("{s}", .{name});
        }
    }
    std.debug.print("]\n", .{});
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

const isSafeEnvVal = devmatch.isSafeEnvVal;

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

fn parseDepOverride(
    a: Allocator,
    recipe_dir_opt: ?patchsrc.RecipeDir,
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
    var ov_ref_from_default = false;

    if (tbl.getOptionalString("source", null) catch return error.InvalidSource) |ss| {
        if (manifest.SourceKind.fromString(ss)) |sk| {
            ov.source = sk;
        } else if (manifest.looksLikeShorthandSpec(ss)) {
            var ds = try manifest.parseShorthandSpec(a, ss, name, kind);
            defer ds.deinit(a);
            ov.source = ds.source;
            ov_ref_from_default = ds.ref_from_default;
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
    const explicit_version = tbl.getOptionalString("version", null) catch return error.InvalidVersion;
    const explicit_tag = tbl.getOptionalString("tag", null) catch return error.InvalidVersion;
    const explicit_rev = tbl.getOptionalString("rev", null) catch return error.InvalidVersion;
    try manifest.applyExplicitSelectors(a, &ov.version, &ov.rev, &ov_ref_from_default, explicit_version, explicit_tag, explicit_rev);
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
                if (recipe_dir_opt) |rdir| {
                    const resolved_a = patchsrc.resolveRecipeRelative(a, rdir, rec, adapter.adapter_max_bytes) catch |err| switch (err) {
                        patchsrc.Error.OutOfMemory => return error.OutOfMemory,
                        patchsrc.Error.PathEscape => return error.PathEscape,
                        else => return error.InvalidAdapter,
                    };
                    defer a.free(resolved_a);
                    try setOptDup(a, &ov.adapter_recipe, resolved_a);
                } else {
                    if (!manifest.isSafeRelPath(rec)) return error.InvalidAdapter;
                    try setOptDup(a, &ov.adapter_recipe, rec);
                }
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
            const resolved_p = if (recipe_dir_opt) |rdir|
                patchsrc.resolveRecipeRelative(a, rdir, rp.path, patchsrc.MAX_PATCH_BYTES) catch |err| switch (err) {
                    patchsrc.Error.OutOfMemory => return error.OutOfMemory,
                    patchsrc.Error.PathEscape => return error.PathEscape,
                    else => return error.InvalidPatch,
                }
            else blk_rel: {
                if (!manifest.isSafeRelPath(rp.path)) return error.InvalidPatch;
                break :blk_rel try a.dupe(u8, rp.path);
            };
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
        return parseFromYamlWithDir(allocator, null, text, source_path_opt);
    }

    pub fn parseFromYamlWithDir(
        allocator: Allocator,
        recipe_dir_opt: ?patchsrc.RecipeDir,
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
                try declaration.checkNotReservedKey(kv.key_ptr.*, "recipe", source_path_opt);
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
                            var dov = try parseDepOverride(allocator, recipe_dir_opt, ekv.key_ptr.*, kind, dmap);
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

    /// Opens and reads `file_path` once through `patchsrc.openRecipeFileWithMax` (`fsopen`),
    /// computing the SHA-256 of the exact parsed bytes so callers never reopen the recipe
    /// file for fingerprinting (#348), resolving recipe-relative `patches:` and `adapter:`
    /// entries through the opened recipe directory fd (#336 #346 #416), and optionally
    /// transferring its opened `fsopen.Dir` handle into `out_dirs` so subsequent reads
    /// reuse the pinned directory fd instead of reopening by string path.
    pub fn loadFromFileWithDigestIntoDirs(
        allocator: Allocator,
        io: std.Io,
        file_path: []const u8,
        out_dirs: ?*patchsrc.RecipeDirSet,
    ) !LoadedRecipe {
        var opened = patchsrc.openRecipeFileWithMax(allocator, io, file_path, recipe_max_bytes) catch |err| switch (err) {
            patchsrc.Error.NotFound => return error.RecipeNotFound,
            patchsrc.Error.NotRegular => return fsopen.Error.NotRegular,
            patchsrc.Error.TooLarge => return fsopen.Error.TooLarge,
            patchsrc.Error.PathEscape => return fsopen.Error.PathEscape,
            patchsrc.Error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidRecipe,
        };
        defer opened.deinit(allocator);
        const sha = fsopen.sha256BytesHex(opened.bytes);
        var r = try parseFromYamlWithDir(allocator, opened.dirContext(), opened.bytes, file_path);
        errdefer r.deinit();
        if (out_dirs) |dirs| {
            try opened.transferDirTo(allocator, dirs);
        }
        return .{ .recipe = r, .sha256 = sha };
    }

    pub fn loadFromFileWithDigest(allocator: Allocator, io: std.Io, file_path: []const u8) !LoadedRecipe {
        return loadFromFileWithDigestIntoDirs(allocator, io, file_path, null);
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
                try putOverwrite(self.allocator, &self.env, key, kv.value_ptr.*);
                try putOverwrite(self.allocator, &self.env_origins, key, probe.profile_path orelse "profile");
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
        if (devmatch.describeSealConflict(allocator, conflict)) |detail| {
            defer allocator.free(detail);
            std.debug.print("qpk: recipe set refused ({s}): {s}\n", .{ @errorName(err), detail });
        } else |_| {
            std.debug.print("qpk: recipe set refused ({s}): {s}\n", .{ @errorName(err), conflict.first_name });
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
    _ = probe;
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

test "#415 (Test 5): presence agreement across quickdevice, devmatch.MatchProfile, and qpk OwnedHostProbe" {
    const alloc = std.testing.allocator;
    const ScalarField = devmatch.profile.ScalarField;

    const checkAgreement = struct {
        fn run(a: Allocator, yaml_text: []const u8) !void {
            var diag: devmatch.yaml.ProfileDiagnostic = .{};
            var dp = try devmatch.yaml.parseCompleteProfile(a, yaml_text, &diag);
            defer dp.deinit(a);
            const mp = devmatch.MatchProfile.fromDeviceProfile(&dp);
            var hp = try ownedHostProbeFromDeviceProfile(a, &dp, null, "default");
            defer hp.deinit(a);

            inline for (std.enums.values(ScalarField)) |f| {
                const qd_present = dp.present(f);
                const qpk_present = switch (f) {
                    .name => hp.name != null,
                    .device_id => hp.device_id != null,
                    .chip => hp.chip != null,
                    .vendor => hp.vendor != null,
                    .arch => hp.arch != null,
                    .os => hp.os != null,
                    .gpu_family => hp.gpu_family != null,
                    .gpu_cores => hp.gpu_cores != null,
                    .cpu_cores => hp.cpu_cores != null,
                    .vram_gb => hp.memory_gib != null,
                    .unified_memory => hp.unified_memory != null,
                    .memory_bandwidth_gbs => hp.memory_bandwidth_gbs != null,
                    .shared_mem_kb => hp.shared_mem_kb != null,
                    .max_threads_per_group => hp.max_threads_per_group != null,
                    .driver_version => hp.driver_version != null,
                    .runtime_abi => hp.runtime_abi != null,
                    .os_version => hp.os_version != null,
                };
                try std.testing.expectEqual(qd_present, qpk_present);

                const dm_present: ?bool = switch (f) {
                    .device_id => devmatch.isKnown(mp.device_id),
                    .chip => devmatch.isKnown(mp.chip),
                    .gpu_family => devmatch.isKnown(mp.gpu_family),
                    .runtime_abi => devmatch.isKnown(mp.runtime_abi),
                    .driver_version => devmatch.isKnown(mp.driver_version),
                    .vendor => mp.vendor != .unknown,
                    .arch => mp.arch != .unknown,
                    .os => mp.os != .unknown,
                    .vram_gb => mp.memory_gb != null,
                    .gpu_cores => mp.gpu_cores != null,
                    .cpu_cores => mp.cpu_cores != null,
                    .shared_mem_kb => mp.shared_mem_kb != null,
                    .unified_memory => mp.unified_memory != null,
                    .name, .memory_bandwidth_gbs, .max_threads_per_group, .os_version => null,
                };
                if (dm_present) |dp_m| {
                    try std.testing.expectEqual(qd_present, dp_m);
                }
            }
        }
    }.run;

    // Missing (all fields absent)
    try checkAgreement(alloc, "schema_version: 1\n");

    // Per-field real values and unset values ("", unknown, UNKNOWN, 0, false/true)
    inline for (std.enums.values(ScalarField)) |f| {
        const fname = @tagName(f);
        const FT = devmatch.profile.ScalarFieldType(f);
        const docs: []const []const u8 = if (FT == []const u8)
            &.{
                "schema_version: 1\n" ++ fname ++ ": real-val\n",
                "schema_version: 1\n" ++ fname ++ ": \"\"\n",
                "schema_version: 1\n" ++ fname ++ ": unknown\n",
                "schema_version: 1\n" ++ fname ++ ": UNKNOWN\n",
            }
        else if (FT == u32)
            &.{
                "schema_version: 1\n" ++ fname ++ ": 16\n",
                "schema_version: 1\n" ++ fname ++ ": 0\n",
            }
        else if (FT == devmatch.Vendor)
            &.{
                "schema_version: 1\n" ++ fname ++ ": apple\n",
                "schema_version: 1\n" ++ fname ++ ": unknown\n",
            }
        else if (FT == devmatch.Arch)
            &.{
                "schema_version: 1\n" ++ fname ++ ": arm64\n",
                "schema_version: 1\n" ++ fname ++ ": unknown\n",
            }
        else if (FT == devmatch.Os)
            &.{
                "schema_version: 1\n" ++ fname ++ ": macos\n",
                "schema_version: 1\n" ++ fname ++ ": unknown\n",
            }
        else if (FT == bool)
            &.{
                "schema_version: 1\n" ++ fname ++ ": true\n",
                "schema_version: 1\n" ++ fname ++ ": false\n",
            }
        else
            @compileError("unexpected Provenance field type");

        for (docs) |doc| {
            try checkAgreement(alloc, doc);
        }
    }

    // Single string-unset rule parity: `devmatch.isKnown` and `profile.isUnsetString` must agree
    // on every unset and known string, and direct caller-built profiles with `"unknown"` must be
    // read as absent by both `MatchProfile` and `ownedHostProbeFromDeviceProfile`.
    for ([_][]const u8{ "", "unknown", "UNKNOWN", "Unknown", "real-val" }) |s| {
        try std.testing.expectEqual(!devmatch.profile.isUnsetString(s), devmatch.isKnown(s));
    }
    const raw_unknown: devmatch.DeviceProfile = .{
        .name = "unknown",
        .device_id = "UNKNOWN",
        .chip = "Unknown",
        .gpu_family = "unknown",
        .driver_version = "unknown",
        .runtime_abi = "unknown",
        .os_version = "unknown",
    };
    const raw_mp = devmatch.MatchProfile.fromDeviceProfile(&raw_unknown);
    var raw_hp = try ownedHostProbeFromDeviceProfile(alloc, &raw_unknown, null, "default");
    defer raw_hp.deinit(alloc);
    try std.testing.expect(!devmatch.isKnown(raw_mp.device_id));
    try std.testing.expect(!devmatch.isKnown(raw_mp.chip));
    try std.testing.expect(raw_hp.name == null);
    try std.testing.expect(raw_hp.device_id == null);
    try std.testing.expect(raw_hp.chip == null);
    try std.testing.expect(raw_hp.gpu_family == null);
    try std.testing.expect(raw_hp.driver_version == null);
    try std.testing.expect(raw_hp.runtime_abi == null);
    try std.testing.expect(raw_hp.os_version == null);
}
