//! Device profile loading and target resolution bridge for `quickpack` (`qpk`).
//!
//! Delegates host/device probing and backend selection to the single owner in `quickdevice`
//! (`quickdevice.resolveDevice` / `devmatch.resolveBackend`, #826). Recipes are no longer
//! read or applied by `qpk` (#823).

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const quickdevice = @import("quickdevice");
const quickterm = @import("quickterm");
const backend_catalog = @import("backend_catalog");
const devmatch = quickdevice.devmatch;
const declaration = @import("declaration.zig");
const manifest = @import("manifest.zig");

const Allocator = std.mem.Allocator;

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
    overlay_note: ?[]u8 = null,

    pub fn deinit(self: *OwnedHostProbe, a: Allocator) void {
        if (self.name) |v| a.free(v);
        if (self.os_version) |v| a.free(v);
        if (self.driver_version) |v| a.free(v);
        if (self.runtime_abi) |v| a.free(v);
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
        if (self.overlay_note) |on| a.free(on);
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

fn setOptDup(a: Allocator, slot: *?[]u8, val: []const u8) Allocator.Error!void {
    const dup = try a.dupe(u8, val);
    if (slot.*) |old| a.free(old);
    slot.* = dup;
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
/// `OwnedHostProbe`, preserving per-feature origins for attested-feature matching (#826).
/// Device profile `overrides:` are never exported as script environment (#823).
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
    var diag: quickdevice.ProfileDiagnostic = .{};
    var dp = quickdevice.readCompleteProfileFile(allocator, file_path, &diag) catch |err| switch (err) {
        error.ProjectOverlayNotCompleteProfile => {
            std.debug.print("qpk: {s}\n", .{quickdevice.probe.project_overlay_not_complete_profile_msg});
            return error.InvalidDeviceProfile;
        },
        fsopen.Error.NotFound => return error.DeviceProfileNotFound,
        fsopen.Error.IsSymlink,
        fsopen.Error.PathEscape,
        fsopen.Error.NotRegular,
        fsopen.Error.NotDir,
        fsopen.Error.TooLarge,
        fsopen.Error.Changed,
        fsopen.Error.AccessDenied,
        fsopen.Error.Io,
        => return err,
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            if (diag.hasMessage()) {
                std.debug.print("qpk: invalid device profile '{s}' (key '{s}'): {s}\n", .{ file_path, diag.key(), diag.reason() });
            } else {
                std.debug.print("qpk: invalid device profile '{s}': {s}\n", .{ file_path, @errorName(err) });
            }
            return error.InvalidDeviceProfile;
        },
    };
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

pub const BackendPick = struct {
    device_id: []const u8,
    backend: []const u8,
};

/// Renders and reads a numbered multi-GPU backend choice through the shared `quickterm` UI (#826 S1d).
pub fn promptBackendChoice(
    allocator: Allocator,
    reader: *std.Io.Reader,
    writer: *std.Io.Writer,
    choices: []const quickdevice.DeviceChoice,
    is_tty: bool,
) !BackendPick {
    var sections = try allocator.alloc(quickterm.ChoiceSection, choices.len);
    defer allocator.free(sections);
    var headings = try allocator.alloc([]u8, choices.len);
    var headings_filled: usize = 0;
    defer {
        for (headings[0..headings_filled]) |h| allocator.free(h);
        allocator.free(headings);
    }
    var item_slices = try allocator.alloc([]quickterm.ChoiceItem, choices.len);
    var items_filled: usize = 0;
    defer {
        for (item_slices[0..items_filled]) |sl| allocator.free(sl);
        allocator.free(item_slices);
    }
    var detail_strs: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (detail_strs.items) |d| allocator.free(d);
        detail_strs.deinit(allocator);
    }

    for (choices, 0..) |c, ci| {
        const id = if (c.device_id.len > 0) c.device_id else "cpu";
        headings[ci] = if (c.chip.len > 0)
            try std.fmt.allocPrint(allocator, "{s} ({s})", .{ id, c.chip })
        else
            try allocator.dupe(u8, id);
        headings_filled = ci + 1;

        const items = try allocator.alloc(quickterm.ChoiceItem, c.backends.len);
        item_slices[ci] = items;
        items_filled = ci + 1;
        for (c.backends, 0..) |b, bi| {
            const det = try std.fmt.allocPrint(allocator, "device {s}", .{headings[ci]});
            try detail_strs.append(allocator, det);
            items[bi] = .{
                .label = b,
                .detail = det,
                .selectable = true,
            };
        }
        sections[ci] = .{
            .heading = headings[ci],
            .items = items,
        };
    }

    const sel = try quickterm.readChoice(reader, writer, "Choose a device and backend", sections, 0, is_tty);
    return .{
        .device_id = choices[sel.section_index].device_id,
        .backend = choices[sel.section_index].backends[sel.item_index],
    };
}

/// Formats `qpk`'s device/backend status line through the shared `quickterm` UI (#826 S1c/S1d).
pub fn formatQpkStatusLineAlloc(
    allocator: Allocator,
    res: *const quickdevice.DeviceResolution,
    declared_origin: bool,
) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const fam = if (devmatch.isKnown(res.profile.gpu_family))
        res.profile.gpu_family
    else if (devmatch.isKnown(res.profile.device_id))
        res.profile.device_id
    else
        "cpu";
    try quickterm.formatStatusLine(&aw.writer, .{
        .tool = "qpk",
        .device = res.profile.device_id,
        .gpu_family = fam,
        .chip = if (devmatch.isKnown(res.profile.chip)) res.profile.chip else "",
        .origin = if (declared_origin) "declared" else "probed",
        .backend = res.backend,
        .overlay_note = res.overlay_note,
        .detail = if (res.rule == .cpu_fallback) CPU_FALLBACK_NOTICE else "",
    });
    return aw.toOwnedSlice();
}

/// Resolves the active device/backend through `quickdevice.resolveDevice`, showing the shared
/// `quickterm` interactive numbered picker on `error.BackendChoiceNeeded` when `is_tty` is true
/// and `reader`/`writer` are provided. Preserves the exact picked `(device_id, backend)` for the
/// current run via `ResolveOptions.selected_choice` even if persisting under `HOME` fails, and
/// writes a warning to `writer` when saving fails (#826 S1d).
pub fn resolveDeviceInteractiveAlloc(
    allocator: Allocator,
    io_opt: ?std.Io,
    base_opts: quickdevice.ResolveOptions,
    reader_opt: ?*std.Io.Reader,
    writer_opt: ?*std.Io.Writer,
    is_tty: bool,
    choice_out: *quickdevice.BackendChoicePrompt,
) !quickdevice.DeviceResolution {
    return quickdevice.resolveDevice(allocator, io_opt, base_opts, choice_out) catch |err| {
        if (err == error.BackendChoiceNeeded and is_tty and choice_out.choices.len > 0) {
            if (reader_opt) |r| {
                if (writer_opt) |w| {
                    if (promptBackendChoice(allocator, r, w, choice_out.choices, true)) |pick| {
                        const proj_dir = base_opts.project_dir orelse ".";
                        if (base_opts.home_dir) |h| {
                            if (h.len > 0 and h[0] == '/') {
                                quickdevice.saveBackendChoice(allocator, io_opt, h, proj_dir, pick.device_id, pick.backend) catch |save_err| {
                                    w.print("qpk: warning: could not save backend choice ({s})\n", .{@errorName(save_err)}) catch {};
                                    w.flush() catch {};
                                };
                            } else {
                                w.writeAll("qpk: warning: could not save backend choice (HOME must be an absolute path)\n") catch {};
                                w.flush() catch {};
                            }
                        } else {
                            w.writeAll("qpk: warning: could not save backend choice (HOME is not set)\n") catch {};
                            w.flush() catch {};
                        }
                        var picked_opts = base_opts;
                        picked_opts.selected_choice = .{
                            .project_dir = proj_dir,
                            .device_id = pick.device_id,
                            .backend = pick.backend,
                        };
                        return quickdevice.resolveDevice(allocator, io_opt, picked_opts, null);
                    } else |_| {}
                }
            }
        }
        return err;
    };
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
    const probe_opts: quickdevice.ProbeOptions = .{
        .query_metal = (builtin.os.tag == .macos),
        .load_overlays = (catalog_id == null),
        .home = home_dir,
    };
    const base_opts: quickdevice.ResolveOptions = .{
        .explicit_endpoint = decl.endpoint,
        .declared_profile = null,
        .declared_device_id = catalog_id,
        .project_dir = if (catalog_id == null) "." else null,
        .home_dir = home_dir,
        .provided = provided,
        .warn_malformed_choice = true,
        .probe_options = probe_opts,
    };
    const is_tty = quickterm.stdinIsTty();
    var in_buf: [256]u8 = undefined;
    var out_buf: [1024]u8 = undefined;
    var res = (if (is_tty and io_opt != null) blk_tty: {
        var stdin_r = std.Io.File.stdin().reader(io_opt.?, &in_buf);
        var stderr_w = std.Io.File.stderr().writer(io_opt.?, &out_buf);
        break :blk_tty resolveDeviceInteractiveAlloc(
            allocator,
            io_opt,
            base_opts,
            &stdin_r.interface,
            &stderr_w.interface,
            true,
            &choice,
        );
    } else resolveDeviceInteractiveAlloc(
        allocator,
        io_opt,
        base_opts,
        null,
        null,
        is_tty,
        &choice,
    )) catch |err| {
        switch (err) {
            error.BackendChoiceNeeded, error.UnsupportedEndpoint, error.InvalidEndpoint, error.NoUsableBackend, error.UnknownDeviceId => {
                if (choice.formatRefusal(allocator)) |msg| {
                    defer allocator.free(msg);
                    std.debug.print("qpk: {s}\n", .{msg});
                } else |_| {}
                return err;
            },
            error.UntrustedOverlayElevation => {
                std.debug.print("qpk: UntrustedOverlayElevation\n", .{});
                if (quickdevice.probe.projectOverlayRepairHint(allocator)) |hint| {
                    defer allocator.free(hint);
                    std.debug.print("qpk: {s}\n", .{hint});
                } else |_| {}
                return err;
            },
            error.OverlayPageSizeMismatch => {
                std.debug.print("qpk: OverlayPageSizeMismatch (overlay page_size disagrees with probed host page size)\n", .{});
                return err;
            },
            error.OverlayCapacityElevation => {
                std.debug.print("qpk: OverlayCapacityElevation (overlay cannot widen or fabricate probed memory capacities)\n", .{});
                return err;
            },
            else => return err,
        }
    };
    defer res.deinit(allocator);
    if (res.overlay_note.len > 0 or res.rule == .cpu_fallback) {
        if (formatQpkStatusLineAlloc(allocator, &res, catalog_id != null)) |line| {
            defer allocator.free(line);
            std.debug.print("{s}", .{line});
        } else |_| {}
    }

    var out = try ownedHostProbeFromDeviceProfile(allocator, &res.profile, null, res.backend);
    errdefer out.deinit(allocator);
    if (catalog_id != null) {
        out.origin_label = "declared";
    }
    if (res.overlay_note.len > 0) {
        out.overlay_note = try allocator.dupe(u8, res.overlay_note);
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
                const qpk_present: ?bool = switch (f) {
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
                    .slc_exclusive_bytes, .page_size, .total_memory_bytes, .max_buffer_bytes, .recommended_working_set_bytes => null,
                };
                if (qpk_present) |qp| {
                    try std.testing.expectEqual(qd_present, qp);
                }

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
                    .name, .memory_bandwidth_gbs, .slc_exclusive_bytes, .max_threads_per_group, .os_version, .page_size, .total_memory_bytes, .max_buffer_bytes, .recommended_working_set_bytes => null,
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
        else if (f == .page_size)
            &.{
                "schema_version: 1\n" ++ fname ++ ": 4096\n",
                "schema_version: 1\n" ++ fname ++ ": 0\n",
            }
        else if (FT == u32 or FT == u64)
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
