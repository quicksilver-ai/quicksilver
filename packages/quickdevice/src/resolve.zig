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
const visible_devices = @import("visible_devices.zig");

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
    /// Optional explicit declared device profile (`--device <file>` / `--file`, parsed by caller).
    /// Overlaid on top of the live host probe (F7); attested features keep `.declared` origin
    /// unless observed by the live probe on matching vendor/OS (#826).
    declared_profile: ?*const DeviceProfile = null,
    /// Optional explicit catalog device ID (`--device <id>`, F7). Resolved against `probe.CATALOG`;
    /// unknown IDs fail closed with `error.UnknownDeviceId` and list known catalog IDs.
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
    /// Live probe options (ignored when `synthetic_host != null`). The default reads no device file.
    probe_options: probe.ProbeOptions = .{ .overlays = null },
    /// Optional pre-built multi-device probe for deterministic headless tests.
    synthetic_host: ?*const probe.HostProbe = null,
    /// Optional in-memory device/backend selection (e.g. just picked by an interactive CLI prompt)
    /// applied directly as the saved choice for this resolution even when `HOME` is unset or
    /// persisting to disk fails (#826 S1d).
    selected_choice: ?SavedChoice = null,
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
    /// Non-empty summary when a loaded overlay modified the probed device record (#826 S1c).
    overlay_note: []const u8 = "",

    pub fn deinit(self: *DeviceResolution, allocator: Allocator) void {
        self.profile.deinit(allocator);
        for (self.devices) |*d| d.deinit(allocator);
        if (self.devices.len > 0) allocator.free(self.devices);
        prof.freeStr(allocator, self.device_id);
        prof.freeStr(allocator, self.backend);
        prof.freeStr(allocator, self.overlay_note);
        self.* = .{};
    }
};

pub const ResolveError = devmatch.BackendResolveError || yaml.OverlayError || fsopen.Error || std.Io.File.OpenError || visible_devices.VisibleDeviceError || error{ UnknownDeviceId, ProjectOverlayNotCompleteProfile };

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

    try fsopen.replaceVerifiedFile(allocator, fsopen.CWD, path, aw.written(), .{
        .source = .home_config,
        .max_bytes = MAX_CHOICE_FILE_BYTES,
    }, ChoiceCheck{ .project_dir = canon_proj, .device_id = device_id, .backend = canon });
}

const ChoiceCheck = struct {
    project_dir: []const u8,
    device_id: []const u8,
    backend: []const u8,

    pub fn verify(self: ChoiceCheck, allocator: Allocator, text: []const u8) error{ OutOfMemory, ChoiceNotReadBack }!void {
        var got = try parseBackendChoice(allocator, text, "", "", false) orelse return error.ChoiceNotReadBack;
        defer got.deinit(allocator);
        if (!std.mem.eql(u8, got.project_dir, self.project_dir) or
            !std.mem.eql(u8, got.device_id, self.device_id) or
            !std.mem.eql(u8, got.backend, self.backend)) return error.ChoiceNotReadBack;
    }
};

test "error-path: parseBackendChoice, ChoiceCheck.verify" {
    const runs = try @import("qsgate").run(struct {
        fn body(a: Allocator) !void {
            const text = "schema_version: 1\nproject_dir: /p\ndevice_id: \"0000:03:00.0\"\nbackend: hip\n";
            var got = (try parseBackendChoice(a, text, "", "", false)).?;
            defer got.deinit(a);
            try ChoiceCheck.verify(.{ .project_dir = "/p", .device_id = "0000:03:00.0", .backend = "hip" }, a, text);
            for ([_]ChoiceCheck{
                .{ .project_dir = "/q", .device_id = "0000:03:00.0", .backend = "hip" },
                .{ .project_dir = "/p", .device_id = "0000:04:00.0", .backend = "hip" },
                .{ .project_dir = "/p", .device_id = "0000:03:00.0", .backend = "cuda" },
            }) |other| {
                if (ChoiceCheck.verify(other, a, text)) |_| {
                    return error.TestUnexpectedResult;
                } else |err| if (err != error.ChoiceNotReadBack) return err;
            }
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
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
    return parseBackendChoice(allocator, raw, project_dir, path, warn_malformed);
}

/// `path` is the file that `raw` comes from, for the warnings.
fn parseBackendChoice(allocator: Allocator, raw: []const u8, project_dir: []const u8, path: []const u8, warn_malformed: bool) Allocator.Error!?SavedChoice {
    var doc = qsyaml.parse(allocator, raw, .{}) catch |err| {
        if (err == error.OutOfMemory) return error.OutOfMemory;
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

    var vis_diag: visible_devices.VisibleDeviceDiagnostic = .{};
    const host: *const probe.HostProbe = if (opts.synthetic_host) |sh| blk_syn: {
        if (!opts.probe_options.visible_devices.hasAny()) break :blk_syn sh;
        owned_host = visible_devices.cloneAndApply(allocator, sh, opts.probe_options.visible_devices, &vis_diag) catch |err| {
            if (opts.probe_options.visible_diag) |vd_out| vd_out.* = vis_diag;
            if (choice_out) |co| {
                if (vis_diag.hasMessage()) co.message = try allocator.dupe(u8, vis_diag.message());
            }
            return err;
        };
        break :blk_syn &owned_host.?;
    } else blk: {
        var failed_ov: probe.FailedOverlay = .{};
        defer failed_ov.deinit(allocator);
        var probe_opts = opts.probe_options;
        probe_opts.failed_overlay = &failed_ov;
        probe_opts.visible_diag = &vis_diag;
        owned_host = probe.probeHostDevices(allocator, probe_opts) catch |err| {
            if (opts.probe_options.visible_diag) |vd_out| vd_out.* = vis_diag;
            if (choice_out) |co| {
                if (vis_diag.hasMessage()) {
                    co.message = try allocator.dupe(u8, vis_diag.message());
                } else if (failed_ov.err != null) {
                    co.message = try std.fmt.allocPrint(allocator, "{f}", .{&failed_ov});
                }
            }
            return err;
        };
        break :blk &owned_host.?;
    };

    var catalog_declared: ?DeviceProfile = null;
    defer if (catalog_declared) |*cd| cd.deinit(allocator);
    if (opts.declared_profile == null) {
        if (opts.declared_device_id) |raw_id| {
            const entry = probe.findCatalogEntryById(raw_id) orelse {
                if (choice_out) |co| {
                    const ids = try probe.formatCatalogIds(allocator);
                    defer allocator.free(ids);
                    co.message = try std.fmt.allocPrint(
                        allocator,
                        "unknown device id '{s}'; known device ids: {s}",
                        .{ raw_id, ids },
                    );
                }
                return error.UnknownDeviceId;
            };
            catalog_declared = try probe.catalogEntryToProfile(allocator, entry);
        }
    }
    const declared_prof: ?*const DeviceProfile = opts.declared_profile orelse
        (if (catalog_declared) |*cd| cd else null);

    var saved_opt: ?SavedChoice = null;
    defer if (saved_opt) |*s| s.deinit(allocator);
    if (opts.selected_choice == null) {
        if (opts.project_dir) |proj| {
            if (opts.home_dir) |home| {
                if (home.len > 0) {
                    saved_opt = try loadBackendChoice(allocator, io_opt, home, proj, opts.warn_malformed_choice);
                }
            }
        }
    }
    const effective_saved: ?*const SavedChoice = if (opts.selected_choice) |*sc|
        sc
    else if (saved_opt) |*s|
        s
    else
        null;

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

    const pure = try devmatch.resolveBackend(
        allocator,
        host_view,
        effective_saved,
        declared_prof,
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
    if (host.overlay_note.len > 0) {
        res.overlay_note = try prof.dupStr(allocator, host.overlay_note);
    }

    if (declared_prof) |dp| {
        const live_prof: *const DeviceProfile = if (pure.gpu_index) |gi| &host.gpus[gi].profile else &host.host_profile;
        res.profile = try yaml.mergeDeclaredProfile(allocator, live_prof, dp);
        res.device_id = try prof.dupStr(allocator, if (devmatch.isKnown(dp.device_id)) dp.device_id else res.profile.device_id);
    } else if (pure.gpu_index) |gi| {
        res.profile = try host.gpus[gi].profile.clone(allocator);
        res.device_id = try prof.dupStr(allocator, host.gpus[gi].id);
    } else {
        res.profile = try host.host_profile.clone(allocator);
        res.device_id = try prof.dupStr(allocator, "cpu");
    }
    return res;
}
