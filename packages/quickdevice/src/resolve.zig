// SPDX-License-Identifier: Apache-2.0
//! Thin I/O wrapper over `devmatch.resolveBackend` (the single backend/device decider, #826 S1).
//!
//! - Never reads environment variables directly (`QUICKSILVER_ENDPOINT` and `HOME` are passed in
//!   by callers: runtime reads `QUICKSILVER_ENDPOINT` via `qsenv` and passes `project_dir = null`
//!   so it never reads saved choices).
//! - Never reads stdin / terminal; callers (`qpk`, `qsr`) decide whether to prompt or refuse.
//! - Persists per-project choices atomically under `~/.quickdevice/choices/<sha256(realpath)>.yaml`,
//!   outside `.quickpack/` so `qpk install` and `qpk clean` never disturb them.

const std = @import("std");
const fsopen = @import("fsopen");
const qsyaml = @import("qsyaml");
const prof = @import("profile.zig");
const yaml = @import("yaml.zig");
const probe = @import("probe.zig");
const devmatch = @import("devmatch.zig");

const Allocator = std.mem.Allocator;
const DeviceProfile = prof.DeviceProfile;

pub const MAX_CHOICE_FILE_BYTES: usize = 64 * 1024;

pub const SelectionRule = devmatch.SelectionRule;
pub const DeviceBackends = devmatch.DeviceBackends;
pub const DeviceChoice = devmatch.DeviceChoice;
pub const BackendChoicePrompt = devmatch.BackendChoicePrompt;
pub const SavedChoice = devmatch.SavedChoice;
pub const isKnownBackendName = devmatch.isKnownBackendName;
pub const canonicalBackendName = devmatch.canonicalBackendName;

pub const ResolveOptions = struct {
    /// Explicit CLI `--endpoint` override.
    explicit_endpoint: ?[]const u8 = null,
    /// `QUICKSILVER_ENDPOINT` read by the caller (through `qsenv` in runtime, or CLI environ map).
    env_endpoint: ?[]const u8 = null,
    /// Optional explicit declared device profile (`--device <file>`, parsed by caller).
    /// Overlaid onto the live probe without erasing observed facts (F7, #826);
    /// attested features keep their non-probed origin unless the live probe observed them.
    declared_profile: ?*const DeviceProfile = null,
    /// Optional bare catalog device identifier (`--device <id>`, F7 #826).
    /// Must match a `probe.CATALOG` entry; unknown ids fail closed with `error.UnknownDeviceId`
    /// and list all known catalog ids in `choice_out`.
    declared_device_id: ?[]const u8 = null,
    /// Project directory used to key `~/.quickdevice/choices/<hash>.yaml`.
    /// The Quicksilver runtime MUST pass `null` so it never reads saved choices (#826).
    project_dir: ?[]const u8 = null,
    /// User home directory (`$HOME` passed by CLI callers; `null` skips saved choice lookup).
    home_dir: ?[]const u8 = null,
    /// Backends the package/engine/runtime provides (each validated against `backend_catalog` + `"cpu"`).
    /// `null` means "caller has no package view" and is refused on step 3 and 0-GPU.
    provided: ?[]const []const u8 = null,
    /// Optional per-device recipe-defined backends (R7a multi-GPU filter).
    device_defined_backends: ?[]const DeviceBackends = null,
    /// When true (CLI tools), logs a stderr warning if the saved choice file is malformed.
    /// Runtime always keeps this `false`.
    warn_malformed_choice: bool = false,
    /// Live probe options (ignored when `synthetic_host != null`).
    probe_options: probe.ProbeOptions = .{},
    /// Optional pre-built multi-device probe for deterministic headless tests.
    synthetic_host: ?*const probe.HostProbe = null,
};

pub const DeviceResolution = struct {
    /// Selected device profile with per-field origins (endpoints/features preserved).
    profile: DeviceProfile = .{},
    /// All probed GPU devices on this host.
    devices: []probe.ProbedGpu = &.{},
    /// Selected hardware device ID (PCI slot on Linux, Metal registry ID on macOS, or `"cpu"` / `""`).
    device_id: []const u8 = "",
    /// Selected canonical backend shorthand (`"metal"`, `"cuda"`, `"rdna4"`, `"hip"`, `"cpu"`).
    backend: []const u8 = "",
    /// Rule that chose `backend`.
    rule: SelectionRule = .single_device,

    pub fn deinit(self: *DeviceResolution, allocator: Allocator) void {
        self.profile.deinit(allocator);
        for (self.devices) |*d| d.deinit(allocator);
        if (self.devices.len > 0) allocator.free(self.devices);
        prof.freeStr(allocator, self.device_id);
        prof.freeStr(allocator, self.backend);
        self.* = .{};
    }
};

pub const ResolveError = devmatch.BackendResolveError || yaml.OverlayError || fsopen.Error || std.Io.File.OpenError || error{UnknownDeviceId};

fn isDeclaredProfileEmpty(dp: *const DeviceProfile) bool {
    inline for (std.enums.values(prof.ScalarField)) |f| {
        if (dp.present(f)) return false;
    }
    return dp.endpoints.len == 0 and dp.features.len == 0 and dp.tags.len == 0 and dp.overrides.len == 0;
}

/// Overlays a declared profile (`--device <file>` or `--device <catalog-id>`) onto `live_prof`
/// without erasing observed fields not specified by `dp` (F7, #826).
/// - An explicitly empty declared profile (e.g. `device_id: unknown` with no fields) stays empty.
/// - When `dp` switches vendor or OS from `live_prof`, incompatible live GPU/OS fields are cleared
///   before overlaying so a declared NVIDIA/AMD/Linux device never inherits Apple/macOS GPU facts.
/// - Observed attested features keep their `.host`/`.metal` origin ONLY when the live probe
///   genuinely observed them on matching vendor and OS; declared/catalog-claimed attested features
///   stay in `features` with their non-probed origin so F8 mismatch lines report `<feature> (<origin>)`.
fn overlayDeclaredOnProbe(
    allocator: Allocator,
    live_prof: *const DeviceProfile,
    dp: *const DeviceProfile,
) !DeviceProfile {
    if (isDeclaredProfileEmpty(dp)) {
        return dp.clone(allocator);
    }

    var merged = try live_prof.clone(allocator);
    errdefer merged.deinit(allocator);

    const same_vendor = dp.vendor == .unknown or live_prof.vendor == .unknown or dp.vendor == live_prof.vendor;
    const same_os = dp.os == .unknown or live_prof.os == .unknown or dp.os == live_prof.os;

    if (!same_vendor or !same_os) {
        // Declared device targets a different GPU vendor or OS than the live host: clear
        // host-specific GPU identity/hardware fields so they cannot leak onto the declared device.
        const gpu_fields = [_]prof.ScalarField{
            .name,
            .device_id,
            .chip,
            .gpu_family,
            .gpu_cores,
            .vram_gb,
            .unified_memory,
            .memory_bandwidth_gbs,
            .shared_mem_kb,
            .max_threads_per_group,
            .driver_version,
            .runtime_abi,
        };
        inline for (gpu_fields) |gf| {
            try merged.setField(allocator, gf, prof.canonicalUnset(gf), .missing);
        }
        try merged.replaceEndpoints(allocator, &.{});
        try merged.replaceFeatures(allocator, &.{});
        if (!same_os) {
            try merged.setField(allocator, .os_version, prof.canonicalUnset(.os_version), .missing);
            try merged.setField(allocator, .cpu_cores, prof.canonicalUnset(.cpu_cores), .missing);
        }
    }

    inline for (std.enums.values(prof.ScalarField)) |f| {
        if (dp.present(f)) {
            const orig = dp.getOrigin(f);
            try merged.setField(allocator, f, dp.getField(f), if (orig == .missing) .declared else orig);
        }
    }

    if (dp.endpoints.len > 0) {
        try merged.replaceEndpoints(allocator, &.{});
        for (dp.endpoints) |ep| try merged.addEndpoint(allocator, ep);
    }

    if (dp.features.len > 0) {
        try merged.replaceFeatures(allocator, &.{});
        for (dp.features, 0..) |feat, fi| {
            const dp_orig: prof.Origin = if (fi < dp.features_origins.items.len)
                dp.features_origins.items[fi]
            else
                .declared;
            const non_probed_orig: prof.Origin = if (dp_orig.isProbed() or dp_orig == .missing) .declared else dp_orig;
            if (prof.isAttestedFeature(feat)) {
                if (same_vendor and same_os) {
                    if (live_prof.featureOrigin(feat)) |live_orig| {
                        if (live_orig.isProbed()) {
                            try merged.addFeatureWithOrigin(allocator, feat, live_orig);
                            continue;
                        }
                    }
                }
                try merged.addFeatureWithOrigin(allocator, feat, non_probed_orig);
            } else {
                try merged.addFeatureWithOrigin(allocator, feat, non_probed_orig);
            }
        }
    }

    if (dp.tags.len > 0) {
        try merged.replaceTags(allocator, &.{});
        for (dp.tags) |t| try merged.addTag(allocator, t);
    }

    for (dp.overrides) |kv| {
        try merged.setOverride(allocator, kv.key, kv.value);
    }

    try merged.checkPresence();
    return merged;
}

fn cloneDevices(allocator: Allocator, src: []const probe.ProbedGpu) ![]probe.ProbedGpu {
    if (src.len == 0) return &.{};
    const out = try allocator.alloc(probe.ProbedGpu, src.len);
    var filled: usize = 0;
    errdefer {
        for (out[0..filled]) |*g| g.deinit(allocator);
        allocator.free(out);
    }
    for (src, 0..) |*g, i| {
        out[i] = try g.clone(allocator);
        filled = i + 1;
    }
    return out;
}

fn isSafeDeviceId(s: []const u8) bool {
    if (s.len == 0 or s.len > 128) return false;
    for (s) |c| {
        if (c < 0x21 or c > 0x7e) return false;
    }
    return true;
}

/// Canonicalizes `project_dir` via POSIX realpath (owned by `fsopen.canonicalPath`) when it
/// exists on disk so relative and symlinked paths share one `~/.quickdevice/choices/<hash>.yaml`
/// record (#826).
fn canonicalProjectDirAlloc(allocator: Allocator, project_dir: []const u8) ![]u8 {
    return fsopen.canonicalPath(allocator, project_dir) catch
        allocator.dupe(u8, std.mem.trimEnd(u8, project_dir, "/"));
}

/// Deterministic choice file path `<home>/.quickdevice/choices/<sha256(realpath(project_dir))[0..16]>.yaml`
/// stored outside `.quickpack/` so `qpk install` and `qpk clean` never disturb it (#826).
pub fn choiceFilePathAlloc(allocator: Allocator, io: ?std.Io, home_dir: []const u8, project_dir: []const u8) ![]u8 {
    _ = io;
    const canon_proj = try canonicalProjectDirAlloc(allocator, project_dir);
    defer allocator.free(canon_proj);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(canon_proj, &digest, .{});
    const hex = std.fmt.bytesToHex(digest[0..8].*, .lower);
    const trimmed_home = std.mem.trimEnd(u8, home_dir, "/");
    return std.fmt.allocPrint(allocator, "{s}/.quickdevice/choices/{s}.yaml", .{ trimmed_home, hex[0..] });
}

/// Persists the user's backend/device choice atomically under `~/.quickdevice/choices/<project hash>.yaml`.
pub fn saveBackendChoice(
    allocator: Allocator,
    io: ?std.Io,
    home_dir: []const u8,
    project_dir: []const u8,
    device_id: []const u8,
    backend: []const u8,
) !void {
    const canon = canonicalBackendName(backend) orelse return error.InvalidEndpoint;
    if (home_dir.len == 0 or project_dir.len == 0 or !isSafeDeviceId(device_id)) return error.InvalidEndpoint;

    const canon_proj = try canonicalProjectDirAlloc(allocator, project_dir);
    defer allocator.free(canon_proj);

    const path = try choiceFilePathAlloc(allocator, io, home_dir, canon_proj);
    defer allocator.free(path);

    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    const w = &aw.writer;
    try w.print("schema_version: {d}\n", .{prof.CURRENT_SCHEMA_VERSION});
    try w.writeAll("project_dir: ");
    try qsyaml.writeScalar(w, canon_proj);
    try w.writeByte('\n');
    try w.writeAll("device_id: ");
    try qsyaml.writeScalar(w, device_id);
    try w.writeByte('\n');
    try w.writeAll("backend: ");
    try qsyaml.writeScalar(w, canon);
    try w.writeByte('\n');

    try fsopen.replaceFile(allocator, fsopen.CWD, path, aw.written(), .{ .source = .home_config, .max_bytes = 0 });
}

/// Loads and validates a saved choice for `project_dir` under `home_dir`.
/// Returns `null` if missing, malformed, or holding an unknown backend or unsafe `device_id`.
/// Never modifies or deletes the file.
pub fn loadBackendChoice(
    allocator: Allocator,
    io: ?std.Io,
    home_dir: []const u8,
    project_dir: []const u8,
    warn_malformed: bool,
) !?SavedChoice {
    if (home_dir.len == 0 or project_dir.len == 0) return null;
    const path = try choiceFilePathAlloc(allocator, io, home_dir, project_dir);
    defer allocator.free(path);

    const raw = fsopen.readAlloc(allocator, fsopen.CWD, path, .{
        .source = .home_config,
        .max_bytes = MAX_CHOICE_FILE_BYTES,
    }) catch |err| switch (err) {
        fsopen.Error.NotFound => return null,
        else => {
            if (warn_malformed) std.debug.print("quickdevice: ignoring unreadable saved choice '{s}': {s}\n", .{ path, @errorName(err) });
            return null;
        },
    };
    defer allocator.free(raw);

    var doc = qsyaml.parse(allocator, raw, .{}) catch {
        if (warn_malformed) std.debug.print("quickdevice: ignoring malformed saved choice '{s}'\n", .{path});
        return null;
    };
    defer doc.deinit();
    const root_map = doc.asMap(null) catch {
        if (warn_malformed) std.debug.print("quickdevice: ignoring malformed saved choice '{s}'\n", .{path});
        return null;
    };

    const dev_str = (root_map.getOptionalString("device_id", null) catch null) orelse {
        if (warn_malformed) std.debug.print("quickdevice: ignoring saved choice '{s}' (missing device_id)\n", .{path});
        return null;
    };
    if (!isSafeDeviceId(dev_str)) {
        if (warn_malformed) std.debug.print("quickdevice: ignoring saved choice '{s}' (invalid device_id)\n", .{path});
        return null;
    }
    const backend_str = (root_map.getOptionalString("backend", null) catch null) orelse {
        if (warn_malformed) std.debug.print("quickdevice: ignoring saved choice '{s}' (missing backend)\n", .{path});
        return null;
    };
    const canon_backend = canonicalBackendName(backend_str) orelse {
        if (warn_malformed) std.debug.print("quickdevice: ignoring saved choice '{s}' (unknown backend '{s}')\n", .{ path, backend_str });
        return null;
    };
    const proj_str = (root_map.getOptionalString("project_dir", null) catch null) orelse project_dir;

    var out: SavedChoice = .{};
    errdefer out.deinit(allocator);
    out.project_dir = try prof.dupStr(allocator, proj_str);
    out.device_id = try prof.dupStr(allocator, dev_str);
    out.backend = try prof.dupStr(allocator, canon_backend);
    return out;
}

/// Resolves the active device profile, discovered GPU list, and backend choice by delegating
/// 100% of selection logic to the single pure decider `devmatch.resolveBackend` (#826).
/// `io_opt` may be `null` when `opts.project_dir == null` (e.g. non-interactive runtime path).
pub fn resolveDevice(
    allocator: Allocator,
    io_opt: ?std.Io,
    opts: ResolveOptions,
    choice_out: ?*BackendChoicePrompt,
) ResolveError!DeviceResolution {
    if (choice_out) |co| co.deinit(allocator);

    var owned_host: ?probe.HostProbe = null;
    defer if (owned_host) |*h| h.deinit(allocator);

    const host: *const probe.HostProbe = if (opts.synthetic_host) |sh|
        sh
    else blk: {
        owned_host = try probe.probeHostDevices(allocator, opts.probe_options);
        break :blk &owned_host.?;
    };

    var catalog_prof_opt: ?DeviceProfile = null;
    defer if (catalog_prof_opt) |*cp| cp.deinit(allocator);
    if (opts.declared_profile == null) {
        if (opts.declared_device_id) |dev_id| {
            const entry = probe.findCatalogById(dev_id) orelse {
                if (choice_out) |co| {
                    const known = try probe.formatCatalogIds(allocator);
                    defer allocator.free(known);
                    co.message = try std.fmt.allocPrint(
                        allocator,
                        "unknown device id '{s}'; known catalog ids: {s}",
                        .{ dev_id, known },
                    );
                }
                return error.UnknownDeviceId;
            };
            catalog_prof_opt = try probe.catalogEntryToProfile(allocator, entry);
        }
    }
    const declared_prof: ?*const DeviceProfile = opts.declared_profile orelse
        (if (catalog_prof_opt) |*cp| cp else null);

    var saved_opt: ?SavedChoice = null;
    defer if (saved_opt) |*s| s.deinit(allocator);
    if (opts.project_dir) |proj| {
        if (opts.home_dir) |home| {
            if (home.len > 0) {
                saved_opt = try loadBackendChoice(allocator, io_opt, home, proj, opts.warn_malformed_choice);
            }
        }
    }

    // Build zero-I/O `HostProbeView` for `devmatch.resolveBackend`.
    const gpu_views = try allocator.alloc(devmatch.ProbeDeviceView, host.gpus.len);
    defer allocator.free(gpu_views);
    for (host.gpus, 0..) |*g, i| {
        gpu_views[i] = .{
            .id = g.id,
            .chip = g.profile.chip,
            .endpoints = g.endpoints,
        };
    }
    const host_view: devmatch.HostProbeView = .{
        .host_chip = host.host_profile.chip,
        .gpus = gpu_views,
    };

    // If declared profile omitted `endpoints:` (partial overlay file), overlay onto the live probe
    // first so backend selection sees the probe's endpoints alongside declared overrides (F7).
    var merged_for_backend: ?DeviceProfile = null;
    defer if (merged_for_backend) |*mp| mp.deinit(allocator);
    const backend_declared: ?*const DeviceProfile = if (declared_prof) |dp| blk_bd: {
        if (dp.endpoints.len == 0) {
            merged_for_backend = try overlayDeclaredOnProbe(allocator, &host.host_profile, dp);
            break :blk_bd &merged_for_backend.?;
        }
        break :blk_bd dp;
    } else null;

    const pure = try devmatch.resolveBackend(
        allocator,
        host_view,
        if (saved_opt) |*s| s else null,
        backend_declared,
        .{
            .explicit_endpoint = opts.explicit_endpoint,
            .env_endpoint = opts.env_endpoint,
            .provided = opts.provided,
            .device_defined_backends = opts.device_defined_backends,
        },
        choice_out,
    );

    var res: DeviceResolution = .{};
    errdefer res.deinit(allocator);
    res.devices = try cloneDevices(allocator, host.gpus);
    res.backend = try prof.dupStr(allocator, pure.backend);
    res.rule = pure.rule;

    if (declared_prof) |dp| {
        const live_prof: *const DeviceProfile = if (pure.gpu_index) |gi| &host.gpus[gi].profile else &host.host_profile;
        res.profile = try overlayDeclaredOnProbe(allocator, live_prof, dp);
        res.device_id = try prof.dupStr(allocator, if (res.profile.device_id.len > 0) res.profile.device_id else dp.device_id);
    } else if (pure.gpu_index) |gi| {
        res.profile = try host.gpus[gi].profile.clone(allocator);
        res.device_id = try prof.dupStr(allocator, host.gpus[gi].id);
    } else {
        res.profile = try host.host_profile.clone(allocator);
        res.device_id = try prof.dupStr(allocator, "cpu");
    }
    return res;
}
