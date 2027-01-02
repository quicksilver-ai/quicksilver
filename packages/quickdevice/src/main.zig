//! `quickdevice` CLI — Probe, initialize, inspect, declare, and recipe-check device profiles.
//!
//! Subcommands:
//!   quickdevice probe   [--json|--yaml] [--no-overlay] [--no-metal]
//!   quickdevice init    [--out <path>] [--force] [--no-metal]
//!   quickdevice show    [--file <path>] [--json|--yaml] [--no-metal]
//!   quickdevice check   --recipe <file>... [--file <device.yaml>] [--endpoint <ep>] [--json] [--no-metal]
//!   quickdevice declare [--file <path>] [--tag <t>]... [--feature <f>]...
//!                       [--endpoint <e>]... [--override <k=v>]... [--name <n>]
//!                       [--device-id <id>] [--chip <c>] [--gpu-family <gf>]
//!                       [--vram-gb <n>] [--gpu-cores <n>] [--no-metal]

const std = @import("std");
const fsopen = @import("fsopen");
const qsenv = @import("qsenv");
const qd = @import("quickdevice");

const version = @import("version.zig");

const USAGE =
    \\quickdevice — Hardware capability probe, profile declaration & recipe matcher for Quicksilver
    \\
    \\Usage:
    \\  quickdevice probe   [--json|--yaml] [--no-overlay] [--no-metal]
    \\                      Probe local hardware (with optional ~/.quickdevice/device.yaml & project overlay)
    \\  quickdevice init    [--out <path>] [--force] [--no-metal]
    \\                      Write a device file to edit (default: ~/.quickdevice/device.yaml). It changes nothing yet
    \\                      and holds nothing that the probe finds. To save that: quickdevice probe --no-overlay > <file>
    \\  quickdevice show    [--file <path>] [--json|--yaml] [--no-metal]
    \\                      Display the active device profile (from --file or probed + declared overlays)
    \\  quickdevice check   --recipe <file>... [--file <device.yaml>] [--endpoint <ep>] [--json] [--no-metal]
    \\                      Seal recipes, print the matching fallback chain root-to-winner (exits 0 if none match)
    \\  quickdevice declare [--file <path>] [--tag <t>]... [--feature <f>]... [--endpoint <e>]...
    \\                      [--override <k=v>]... [--name <n>] [--device-id <id>] [--chip <c>]
    \\                      [--gpu-family <gf>] [--os <os>] [--arch <arch>] [--vram-gb <n>] [--gpu-cores <n>] [--no-metal]
    \\                      Write only these values to ~/.quickdevice/device.yaml, if every GPU of this computer
    \\                      takes them. With --file: change a complete profile, also of another computer
    \\                      (a new one starts empty, or from the catalog entry of --device-id)
    \\  quickdevice help | --version
    \\
;

const Format = enum { yaml, json };

fn writeStdout(io: std.Io, bytes: []const u8) !void {
    try std.Io.File.stdout().writeStreamingAll(io, bytes);
}

fn parentDir(path: []const u8) ?[]const u8 {
    const slash = std.mem.lastIndexOfScalar(u8, path, '/') orelse return null;
    if (slash == 0) return "/";
    return path[0..slash];
}

fn emitProfile(allocator: std.mem.Allocator, io: std.Io, p: *const qd.DeviceProfile, fmt: Format) !void {
    const out = switch (fmt) {
        .yaml => try qd.serializeYaml(allocator, p),
        .json => try qd.toJson(allocator, p),
    };
    defer allocator.free(out);
    try writeStdout(io, out);
}

fn printProbeErrorAndExit(
    allocator: std.mem.Allocator,
    subcmd: []const u8,
    err: anyerror,
    failed: ?*const qd.probe.FailedOverlay,
    vis_diag: ?*const qd.VisibleDeviceDiagnostic,
) noreturn {
    if (vis_diag) |vd| {
        if (vd.hasMessage()) {
            std.debug.print("quickdevice {s}: {s}\n", .{ subcmd, vd.message() });
            std.process.exit(1);
        }
    }
    if (err == error.UntrustedOverlayElevation) {
        std.debug.print("quickdevice {s}: UntrustedOverlayElevation\n", .{subcmd});
        if (qd.probe.projectOverlayRepairHint(allocator)) |hint| {
            defer allocator.free(hint);
            std.debug.print("quickdevice {s}: {s}\n", .{ subcmd, hint });
        } else |_| {}
        std.process.exit(1);
    }
    if (err == error.ProjectOverlayNotCompleteProfile) {
        std.debug.print("quickdevice {s}: {s}\n", .{ subcmd, qd.probe.project_overlay_not_complete_profile_msg });
        std.process.exit(1);
    }
    if (failed) |fo| {
        if (fo.err != null) {
            std.debug.print("quickdevice {s}: {f}\n", .{ subcmd, fo });
            std.process.exit(1);
        }
    }
    std.debug.print("quickdevice {s}: {s}\n", .{ subcmd, @errorName(err) });
    std.process.exit(1);
}

fn reportProfileReadError(path: []const u8, err: anyerror, diag: *const qd.ProfileDiagnostic) void {
    if (err == error.ProjectOverlayNotCompleteProfile) {
        std.debug.print("quickdevice: {s}\n", .{qd.probe.project_overlay_not_complete_profile_msg});
    } else if (diag.hasMessage()) {
        std.debug.print("quickdevice: invalid profile '{s}' (key '{s}'): {s}\n", .{ path, diag.key(), diag.reason() });
    } else {
        std.debug.print("quickdevice: failed to read/parse '{s}': {s}\n", .{ path, @errorName(err) });
    }
}

fn loadProfileFromFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !qd.DeviceProfile {
    _ = io;
    var diag: qd.ProfileDiagnostic = .{};
    return qd.readCompleteProfileFile(allocator, path, &diag) catch |err| {
        reportProfileReadError(path, err, &diag);
        return err;
    };
}

fn overlaySources(env_cfg: qsenv.Config) qd.OverlaySources {
    return .{ .home = env_cfg.get(.home), .env_file = env_cfg.get(.quickdevice_file) };
}

fn visibleDevices(env_cfg: qsenv.Config) qd.VisibleDevices {
    return .{
        .rocr = env_cfg.get(.rocr_visible_devices),
        .hip = env_cfg.get(.hip_visible_devices),
        .cuda = env_cfg.get(.cuda_visible_devices),
        .cuda_device_order = env_cfg.get(.cuda_device_order),
    };
}

fn cmdProbe(allocator: std.mem.Allocator, io: std.Io, env_cfg: qsenv.Config, args: []const []const u8) !void {
    var fmt: Format = .yaml;
    var failed: qd.probe.FailedOverlay = .{};
    defer failed.deinit(allocator);
    var vis_diag: qd.VisibleDeviceDiagnostic = .{};
    var opts: qd.ProbeOptions = .{
        .overlays = overlaySources(env_cfg),
        .failed_overlay = &failed,
        .visible_devices = visibleDevices(env_cfg),
        .visible_diag = &vis_diag,
    };

    for (args) |arg| {
        if (std.mem.eql(u8, arg, "--json")) {
            fmt = .json;
        } else if (std.mem.eql(u8, arg, "--yaml")) {
            fmt = .yaml;
        } else if (std.mem.eql(u8, arg, "--no-overlay")) {
            opts.overlays = null;
        } else if (std.mem.eql(u8, arg, "--no-metal")) {
            opts.query_metal = false;
        } else {
            std.debug.print("quickdevice probe: unknown option '{s}'\n", .{arg});
            std.process.exit(1);
        }
    }

    var prof = qd.probeHost(allocator, opts) catch |err| printProbeErrorAndExit(allocator, "probe", err, &failed, &vis_diag);
    defer prof.deinit(allocator);
    try emitProfile(allocator, io, &prof, fmt);
}

fn cmdInit(allocator: std.mem.Allocator, io: std.Io, env_cfg: qsenv.Config, args: []const []const u8) !void {
    _ = io;
    var out_path_opt: ?[]const u8 = null;
    var force = false;
    var query_metal = true;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--out") and i + 1 < args.len) {
            i += 1;
            out_path_opt = args[i];
        } else if (std.mem.eql(u8, arg, "--force") or std.mem.eql(u8, arg, "-f")) {
            force = true;
        } else if (std.mem.eql(u8, arg, "--no-metal")) {
            query_metal = false;
        } else {
            std.debug.print("quickdevice init: unknown option '{s}'\n", .{arg});
            std.process.exit(1);
        }
    }

    var owned_default_path: ?[]u8 = null;
    defer if (owned_default_path) |p| allocator.free(p);
    const out_path: []const u8 = if (out_path_opt) |p| p else blk_def: {
        owned_default_path = (try qd.userOverlayPath(allocator, env_cfg.get(.home))) orelse {
            std.debug.print("quickdevice init: HOME must be an absolute path, or pass --out <path>\n", .{});
            std.process.exit(1);
        };
        break :blk_def owned_default_path.?;
    };

    if (fsopen.statNoFollow(allocator, fsopen.CWD, out_path)) |st| {
        if (st.kind == .symlink) {
            std.debug.print("quickdevice init: refusing to write through symlink '{s}'\n", .{out_path});
            std.process.exit(1);
        }
        if (!force) {
            std.debug.print("quickdevice init: '{s}' already exists (pass --force to overwrite)\n", .{out_path});
            std.process.exit(1);
        }
    } else |err| switch (err) {
        fsopen.Error.NotFound, fsopen.Error.PathEscape => {},
        fsopen.Error.IsSymlink => {
            std.debug.print("quickdevice init: refusing to write through symlink '{s}'\n", .{out_path});
            std.process.exit(1);
        },
        else => {
            std.debug.print("quickdevice init: cannot inspect '{s}': {s}\n", .{ out_path, @errorName(err) });
            std.process.exit(1);
        },
    }

    // On most Linux disks this is another file, which no program reads as the project's device file.
    if (qd.isProjectOverlayName(out_path) and !std.mem.eql(u8, std.fs.path.basename(out_path), qd.project_overlay_name)) {
        std.debug.print("quickdevice init: a project's device file must have the name {s}, in lower case\n", .{qd.project_overlay_name});
        std.process.exit(1);
    }

    var vis_diag: qd.VisibleDeviceDiagnostic = .{};
    var host = qd.probeHostDevices(allocator, .{
        .query_metal = query_metal,
        .overlays = null,
        .visible_devices = visibleDevices(env_cfg),
        .visible_diag = &vis_diag,
    }) catch |err| printProbeErrorAndExit(allocator, "init", err, null, &vis_diag);
    defer host.deinit(allocator);
    var diag: qd.ProfileDiagnostic = .{};
    qd.device_file.init(allocator, out_path, &host, &diag) catch |err| printWriteErrorAndExit("init", out_path, err, &diag);
    std.debug.print("quickdevice: wrote '{s}'. It changes nothing yet; edit it, or run `quickdevice declare`\n", .{out_path});
}

fn printWriteErrorAndExit(subcmd: []const u8, path: []const u8, err: anyerror, diag: *const qd.ProfileDiagnostic) noreturn {
    if (err == fsopen.Error.IsSymlink) {
        std.debug.print("quickdevice {s}: refusing to write through symlink '{s}'\n", .{ subcmd, path });
    } else if (diag.hasMessage()) {
        std.debug.print("quickdevice {s}: '{s}' was not changed (key '{s}'): {s}\n", .{ subcmd, path, diag.key(), diag.reason() });
    } else {
        std.debug.print("quickdevice {s}: failed to write '{s}': {s}\n", .{ subcmd, path, @errorName(err) });
    }
    std.process.exit(1);
}

fn cmdShow(allocator: std.mem.Allocator, io: std.Io, env_cfg: qsenv.Config, args: []const []const u8) !void {
    var file_path: ?[]const u8 = null;
    var fmt: Format = .yaml;
    var query_metal = true;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--file") and i + 1 < args.len) {
            i += 1;
            file_path = args[i];
        } else if (std.mem.eql(u8, arg, "--json")) {
            fmt = .json;
        } else if (std.mem.eql(u8, arg, "--yaml")) {
            fmt = .yaml;
        } else if (std.mem.eql(u8, arg, "--no-metal")) {
            query_metal = false;
        } else {
            std.debug.print("quickdevice show: unknown option '{s}'\n", .{arg});
            std.process.exit(1);
        }
    }

    var failed: qd.probe.FailedOverlay = .{};
    defer failed.deinit(allocator);
    var vis_diag: qd.VisibleDeviceDiagnostic = .{};
    var prof = if (file_path) |fp|
        try loadProfileFromFile(allocator, io, fp)
    else
        qd.probeHost(allocator, .{
            .query_metal = query_metal,
            .overlays = overlaySources(env_cfg),
            .failed_overlay = &failed,
            .visible_devices = visibleDevices(env_cfg),
            .visible_diag = &vis_diag,
        }) catch |err| printProbeErrorAndExit(allocator, "show", err, &failed, &vis_diag);
    defer prof.deinit(allocator);

    try emitProfile(allocator, io, &prof, fmt);
}

fn cmdCheck(allocator: std.mem.Allocator, io: std.Io, env_cfg: qsenv.Config, args: []const []const u8) !void {
    var paths: std.ArrayListUnmanaged([]const u8) = .empty;
    defer paths.deinit(allocator);
    var device_file: ?[]const u8 = null;
    var explicit_endpoint: ?[]const u8 = null;
    var as_json = false;
    var query_metal = true;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--recipe") and i + 1 < args.len) {
            i += 1;
            try paths.append(allocator, args[i]);
        } else if (std.mem.eql(u8, arg, "--file") and i + 1 < args.len) {
            i += 1;
            device_file = args[i];
        } else if (std.mem.eql(u8, arg, "--endpoint") and i + 1 < args.len) {
            i += 1;
            explicit_endpoint = args[i];
        } else if (std.mem.eql(u8, arg, "--json")) {
            as_json = true;
        } else if (std.mem.eql(u8, arg, "--no-metal")) {
            query_metal = false;
        } else {
            std.debug.print("quickdevice check: unknown option '{s}'\n", .{arg});
            std.process.exit(1);
        }
    }

    if (paths.items.len == 0) {
        std.debug.print("quickdevice check: missing required --recipe <file>\n", .{});
        std.process.exit(1);
    }

    var declared_opt: ?qd.DeviceProfile = null;
    defer if (declared_opt) |*dp| dp.deinit(allocator);
    if (device_file) |df| {
        declared_opt = try loadProfileFromFile(allocator, io, df);
    }

    var seal_detail: ?[]u8 = null;
    defer if (seal_detail) |d| allocator.free(d);
    var failed_path: ?[]u8 = null;
    defer if (failed_path) |fp| allocator.free(fp);

    var recipe_set = qd.recipes.loadRecipesWithDetail(
        allocator,
        io,
        paths.items,
        "serve",
        null,
        &seal_detail,
        &failed_path,
    ) catch |err| switch (err) {
        error.EmptyEntryName,
        error.DuplicateEntry,
        error.MissingFallback,
        error.FallbackCycle,
        error.ChildViolatesParent,
        error.InvalidVariantExtends,
        error.AmbiguousOffChain,
        => {
            std.debug.print(
                "quickdevice check: sealed recipe set refused: {s}: {s}\n",
                .{ @errorName(err), seal_detail orelse "" },
            );
            std.process.exit(1);
        },
        error.MissingTargetSection, error.MissingTarget => {
            std.debug.print(
                "quickdevice check: failed to parse recipe '{s}': MissingTarget (no target: section; inline target maps are not supported)\n",
                .{failed_path orelse "<recipe>"},
            );
            std.process.exit(1);
        },
        else => {
            std.debug.print(
                "quickdevice check: failed to parse recipe '{s}': {s}\n",
                .{ failed_path orelse "<recipe>", @errorName(err) },
            );
            std.process.exit(1);
        },
    };
    defer recipe_set.deinit(allocator);

    var recipe_backends: std.ArrayListUnmanaged([]const u8) = .empty;
    defer recipe_backends.deinit(allocator);
    var any_unconstrained_endpoint = false;
    for (recipe_set.recipes) |r| {
        if (r.target.endpoint) |ep| {
            if (qd.canonicalBackendName(ep)) |canon| {
                var dup = false;
                for (recipe_backends.items) |existing| {
                    if (std.mem.eql(u8, existing, canon)) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) try recipe_backends.append(allocator, canon);
            }
        } else {
            any_unconstrained_endpoint = true;
        }
    }

    const env_ep = env_cfg.get(.endpoint);
    const provided_opt: ?[]const []const u8 = if (declared_opt != null)
        null
    else if (!any_unconstrained_endpoint and recipe_backends.items.len > 0)
        recipe_backends.items
    else
        null;

    var choice: qd.BackendChoicePrompt = .{};
    defer choice.deinit(allocator);
    var resolved_opt: ?qd.DeviceResolution = qd.resolveDevice(allocator, io, .{
        .explicit_endpoint = explicit_endpoint,
        .env_endpoint = env_ep,
        .declared_profile = if (declared_opt) |*dp| dp else null,
        .project_dir = if (declared_opt == null) "." else null,
        .home_dir = env_cfg.get(.home),
        .provided = provided_opt,
        .warn_malformed_choice = true,
        .probe_options = .{
            .query_metal = query_metal,
            .overlays = overlaySources(env_cfg),
            .visible_devices = visibleDevices(env_cfg),
        },
    }, &choice) catch |err| switch (err) {
        error.NoUsableBackend => blk_nu: {
            if (explicit_endpoint == null and env_ep == null) {
                // None of the recipe endpoints match any backend on this host -> R6 no-match (exit 0).
                break :blk_nu null;
            }
            if (choice.formatRefusal(allocator)) |msg| {
                defer allocator.free(msg);
                std.debug.print("quickdevice check: {s}\n", .{msg});
            } else |_| {
                std.debug.print("quickdevice check: backend resolution refused ({s})\n", .{@errorName(err)});
            }
            std.process.exit(1);
        },
        error.BackendChoiceNeeded, error.UnsupportedEndpoint, error.InvalidEndpoint => {
            if (choice.formatRefusal(allocator)) |msg| {
                defer allocator.free(msg);
                std.debug.print("quickdevice check: {s}\n", .{msg});
            } else |_| {
                std.debug.print("quickdevice check: backend resolution refused ({s})\n", .{@errorName(err)});
            }
            std.process.exit(1);
        },
        error.UntrustedOverlayElevation, error.ProjectOverlayNotCompleteProfile, error.OverlayPageSizeMismatch, error.OverlayCapacityElevation => printProbeErrorAndExit(allocator, "check", err, null, null),
        else => {
            if (choice.message.len == 0) return err;
            std.debug.print("quickdevice check: {s}\n", .{choice.message});
            std.process.exit(1);
        },
    };
    defer if (resolved_opt) |*r| r.deinit(allocator);
    var fallback_prof: ?qd.DeviceProfile = null;
    defer if (fallback_prof) |*fp| fp.deinit(allocator);
    const prof: *const qd.DeviceProfile = if (resolved_opt) |*r|
        &r.profile
    else blk_fp: {
        var vis_diag: qd.VisibleDeviceDiagnostic = .{};
        fallback_prof = if (declared_opt) |*dp|
            try dp.clone(allocator)
        else
            qd.probeHost(allocator, .{
                .query_metal = query_metal,
                .overlays = overlaySources(env_cfg),
                .visible_devices = visibleDevices(env_cfg),
                .visible_diag = &vis_diag,
            }) catch |err| printProbeErrorAndExit(allocator, "check", err, null, &vis_diag);
        break :blk_fp &fallback_prof.?;
    };
    const active_endpoint: ?[]const u8 = if (resolved_opt) |r| blk_ae: {
        if (r.rule == .cpu_fallback) {
            std.debug.print("quickdevice: no usable GPU backend; using cpu\n", .{});
        }
        break :blk_ae if (r.backend.len == 0 or std.mem.eql(u8, r.backend, "default")) null else r.backend;
    } else null;

    const view = qd.MatchProfile.fromDeviceProfile(prof);
    var sel = try qd.recipes.selectChain(allocator, &recipe_set, prof, active_endpoint, null, null, null);
    defer sel.deinit(allocator);
    const winner: ?usize = if (sel.chain.len > 0) sel.chain[sel.chain.len - 1] else null;

    const multiple = recipe_set.recipes.len > 1;
    if (multiple and as_json) try writeStdout(io, "[\n");
    var emitted: usize = 0;
    for (sel.chain) |idx| {
        const selected = winner != null and winner.? == idx;
        if (multiple and as_json and emitted != 0) try writeStdout(io, ",\n");
        const rec = recipe_set.recipes[idx];
        try emitDecision(allocator, io, prof, rec.path, rec.name, .{ .matched = true }, selected, as_json);
        emitted += 1;
    }
    for (sel.mismatches) |m| {
        if (multiple and as_json and emitted != 0) try writeStdout(io, ",\n");
        try emitDecision(allocator, io, prof, m.path, m.name, m.outcome, false, as_json);
        emitted += 1;
    }
    if (multiple and as_json) try writeStdout(io, "]\n");

    if (winner == null) {
        const effective_view = view.withEndpoint(active_endpoint);
        const summary = try effective_view.formatSummary(allocator);
        defer allocator.free(summary);
        std.debug.print("quickdevice check: no recipe matches detected profile: {s}\n", .{summary});
    }
}

fn emitDecision(allocator: std.mem.Allocator, io: std.Io, prof: *const qd.DeviceProfile, rpath: []const u8, name: []const u8, res: qd.devmatch.MatchOutcome, selected: bool, as_json: bool) !void {
    if (as_json) {
        var out: std.ArrayListUnmanaged(u8) = .empty;
        defer out.deinit(allocator);
        try out.appendSlice(allocator, "{\n  \"device_id\": ");
        try qd.yaml.writeJsonString(&out, allocator, prof.device_id);
        try out.appendSlice(allocator, ",\n  \"recipe\": ");
        try qd.yaml.writeJsonString(&out, allocator, rpath);
        try out.appendSlice(allocator, ",\n  \"name\": ");
        try qd.yaml.writeJsonString(&out, allocator, name);
        try out.appendSlice(allocator, if (res.matched) ",\n  \"matched\": true" else ",\n  \"matched\": false");
        try out.appendSlice(allocator, if (selected) ",\n  \"selected\": true" else ",\n  \"selected\": false");
        if (res.mismatch_reason) |reason| {
            try out.appendSlice(allocator, ",\n  \"mismatch_reason\": ");
            try qd.yaml.writeJsonString(&out, allocator, reason);
            var det_buf: [128]u8 = undefined;
            if (res.formatDetail(&det_buf)) |det| {
                try out.appendSlice(allocator, ",\n  \"mismatch_detail\": ");
                try qd.yaml.writeJsonString(&out, allocator, det);
            }
        }
        try out.appendSlice(allocator, "\n}\n");
        try writeStdout(io, out.items);
    } else if (res.matched) {
        if (selected) try writeStdout(io, "SELECTED ");
        const msg = try std.fmt.allocPrint(
            allocator,
            "MATCH device={s} recipe={s} name={s}\n",
            .{ prof.device_id, rpath, name },
        );
        defer allocator.free(msg);
        try writeStdout(io, msg);
    } else {
        const reason = res.mismatch_reason orelse "mismatch";
        var det_buf: [128]u8 = undefined;
        const msg = if (res.mismatch_values) |values|
            try std.fmt.allocPrint(
                allocator,
                "MISMATCH device={s} recipe={s} reason=\"{s}\" detail=\"{f}\"\n",
                .{ prof.device_id, rpath, reason, values },
            )
        else if (res.formatDetail(&det_buf)) |det|
            try std.fmt.allocPrint(
                allocator,
                "MISMATCH device={s} recipe={s} reason=\"{s}\" detail=\"{s}\"\n",
                .{ prof.device_id, rpath, reason, det },
            )
        else
            try std.fmt.allocPrint(
                allocator,
                "MISMATCH device={s} recipe={s} reason=\"{s}\"\n",
                .{ prof.device_id, rpath, reason },
            );
        defer allocator.free(msg);
        try writeStdout(io, msg);
    }
}

fn cmdDeclare(allocator: std.mem.Allocator, io: std.Io, env_cfg: qsenv.Config, args: []const []const u8) !void {
    _ = io;
    var file_path_opt: ?[]const u8 = null;
    var query_metal = true;

    var tags: std.ArrayListUnmanaged([]const u8) = .empty;
    defer tags.deinit(allocator);
    var features: std.ArrayListUnmanaged([]const u8) = .empty;
    defer features.deinit(allocator);
    var endpoints: std.ArrayListUnmanaged([]const u8) = .empty;
    defer endpoints.deinit(allocator);
    var overrides: std.ArrayListUnmanaged([]const u8) = .empty;
    defer overrides.deinit(allocator);

    var declare_flags: qd.DeclareFlags = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--file") and i + 1 < args.len) {
            i += 1;
            file_path_opt = args[i];
        } else if (std.mem.eql(u8, arg, "--tag") and i + 1 < args.len) {
            i += 1;
            try tags.append(allocator, args[i]);
        } else if (std.mem.eql(u8, arg, "--feature") and i + 1 < args.len) {
            i += 1;
            try features.append(allocator, args[i]);
        } else if (std.mem.eql(u8, arg, "--endpoint") and i + 1 < args.len) {
            i += 1;
            try endpoints.append(allocator, args[i]);
        } else if (std.mem.eql(u8, arg, "--override") and i + 1 < args.len) {
            i += 1;
            try overrides.append(allocator, args[i]);
        } else if (std.mem.eql(u8, arg, "--no-metal")) {
            query_metal = false;
        } else {
            var matched_scalar = false;
            inline for (qd.profile.DECLARE_SCALAR_FLAGS) |spec| {
                if (!matched_scalar and std.mem.eql(u8, arg, spec.flag) and i + 1 < args.len) {
                    i += 1;
                    const raw_val = args[i];
                    const T = qd.profile.ScalarFieldType(spec.field);
                    switch (T) {
                        []const u8 => declare_flags.setScalar(spec.field, raw_val),
                        qd.Os => {
                            const parsed_os = qd.Os.parse(raw_val) orelse .unknown;
                            if (parsed_os == .unknown) {
                                std.debug.print("quickdevice declare: invalid {s} '{s}' (expected macos, linux, or windows)\n", .{ spec.flag, raw_val });
                                std.process.exit(1);
                            }
                            declare_flags.setScalar(spec.field, parsed_os);
                        },
                        qd.Arch => {
                            const parsed_arch = qd.Arch.parse(raw_val) orelse .unknown;
                            if (parsed_arch == .unknown) {
                                std.debug.print("quickdevice declare: invalid {s} '{s}' (expected arm64 or x86_64)\n", .{ spec.flag, raw_val });
                                std.process.exit(1);
                            }
                            declare_flags.setScalar(spec.field, parsed_arch);
                        },
                        u32 => {
                            const parsed_u32 = std.fmt.parseInt(u32, raw_val, 10) catch {
                                std.debug.print("quickdevice declare: invalid {s} '{s}'\n", .{ spec.flag, raw_val });
                                std.process.exit(1);
                            };
                            declare_flags.setScalar(spec.field, parsed_u32);
                        },
                        else => @compileError("unsupported declare scalar flag type for " ++ spec.flag),
                    }
                    matched_scalar = true;
                }
            }
            if (!matched_scalar) {
                std.debug.print("quickdevice declare: unknown option '{s}'\n", .{arg});
                std.process.exit(1);
            }
        }
    }

    declare_flags.tags = tags.items;
    declare_flags.features = features.items;
    declare_flags.endpoints = endpoints.items;
    declare_flags.overrides = overrides.items;

    const user_path = try qd.userOverlayPath(allocator, env_cfg.get(.home));
    defer if (user_path) |p| allocator.free(p);
    const file_path: []const u8 = file_path_opt orelse user_path orelse {
        std.debug.print("quickdevice declare: HOME must be an absolute path, or pass --file <path>\n", .{});
        std.process.exit(1);
    };
    var bad_flag: []const u8 = "";
    var diag: qd.ProfileDiagnostic = .{};

    // The user's file describes this computer. Any other file is a complete profile, maybe of another one.
    const for_this_computer = if (user_path) |up| qd.device_file.isUserFile(allocator, file_path, up) catch |err| printWriteErrorAndExit("declare", file_path, err, &diag) else false;
    if (for_this_computer) {
        var vis_diag: qd.VisibleDeviceDiagnostic = .{};
        var host = qd.probeHostDevices(allocator, .{
            .query_metal = query_metal,
            .overlays = null,
            .visible_devices = visibleDevices(env_cfg),
            .visible_diag = &vis_diag,
        }) catch |err| printProbeErrorAndExit(allocator, "declare", err, null, &vis_diag);
        defer host.deinit(allocator);
        qd.device_file.declare(allocator, file_path, declare_flags, &host, &diag, &bad_flag) catch |err| {
            exitOnBadFlag(err, file_path, bad_flag);
            printWriteErrorAndExit("declare", file_path, err, &diag);
        };
        std.debug.print("quickdevice: updated '{s}'\n", .{file_path});
        return;
    }

    if (qd.writeTarget(file_path) == .project_overlay) {
        const msg = try qd.probe.declareProjectOverlayRefusalMsg(allocator);
        defer allocator.free(msg);
        std.debug.print("quickdevice declare: {s}\n", .{msg});
        std.process.exit(1);
    }

    var prof = blk_load: {
        if (qd.readCompleteProfileFile(allocator, file_path, &diag)) |loaded| {
            break :blk_load loaded;
        } else |err| switch (err) {
            fsopen.Error.NotFound => {
                // Start from the catalog entry of a known device_id, otherwise empty: a profile for
                // another computer never takes values from this one.
                if (declare_flags.device_id) |did| {
                    if (qd.probe.findCatalogEntryById(did)) |entry| {
                        break :blk_load try qd.probe.catalogEntryToProfile(allocator, entry);
                    }
                }
                break :blk_load qd.DeviceProfile{
                    .schema_version = qd.profile.CURRENT_SCHEMA_VERSION,
                    .standalone = true,
                    .source = .declared,
                };
            },
            else => {
                reportProfileReadError(file_path, err, &diag);
                std.process.exit(1);
            },
        }
    };
    defer prof.deinit(allocator);

    qd.applyDeclareFlags(&prof, allocator, declare_flags, &bad_flag) catch |err| {
        exitOnBadFlag(err, file_path, bad_flag);
        return err;
    };
    qd.device_file.writeComplete(allocator, file_path, &prof, &diag) catch |err| printWriteErrorAndExit("declare", file_path, err, &diag);
    std.debug.print("quickdevice: updated '{s}' ({s})\n", .{ file_path, prof.device_id });
}

fn exitOnBadFlag(err: anyerror, path: []const u8, bad_flag: []const u8) void {
    switch (err) {
        error.UnsetFlagValue => std.debug.print("quickdevice declare: {s} requires a non-empty, non-zero value\n", .{bad_flag}),
        error.InvalidOverride => std.debug.print("quickdevice declare: --override expects KEY=VALUE, got '{s}'\n", .{bad_flag}),
        error.InvalidOverrideKey => std.debug.print("quickdevice declare: '{s}' was not changed (key '{s}'): {s}\n", .{ path, bad_flag, qd.profile.INVALID_OVERRIDE_KEY }),
        else => return,
    }
    std.process.exit(1);
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var env_diag: qsenv.ParseDiagnostic = .{};
    const env_cfg = qsenv.Config.initForImageFromMap(.quickdevice, init.environ_map, &env_diag) catch {
        var aw: std.Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        qsenv.formatEnvError(&aw.writer, env_diag, null) catch {
            std.debug.print("quickdevice: invalid environment variable (InvalidEnvValue)\n", .{});
            std.process.exit(2);
        };
        std.debug.print("quickdevice: {s}\n", .{aw.written()});
        std.process.exit(2);
    };

    var arg_list: std.ArrayListUnmanaged([]const u8) = .empty;
    defer arg_list.deinit(gpa);
    var it = try init.minimal.args.iterateAllocator(gpa);
    defer it.deinit();
    while (it.next()) |a| {
        try arg_list.append(gpa, a);
    }

    const args = arg_list.items;
    if (args.len < 2) {
        std.debug.print("{s}", .{USAGE});
        return;
    }

    const cmd = args[1];
    const rest = args[2..];

    if (std.mem.eql(u8, cmd, "help") or std.mem.eql(u8, cmd, "--help") or std.mem.eql(u8, cmd, "-h")) {
        std.debug.print("{s}", .{USAGE});
        return;
    }
    if (std.mem.eql(u8, cmd, "--version") or std.mem.eql(u8, cmd, "-V")) {
        std.debug.print("quickdevice {s} (Quicksilver hardware capability profile & matcher)\n", .{version.VERSION});
        return;
    }
    if (std.mem.eql(u8, cmd, "probe")) {
        try cmdProbe(gpa, io, env_cfg, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "init")) {
        try cmdInit(gpa, io, env_cfg, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "show")) {
        try cmdShow(gpa, io, env_cfg, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "check")) {
        try cmdCheck(gpa, io, env_cfg, rest);
        return;
    }
    if (std.mem.eql(u8, cmd, "declare")) {
        try cmdDeclare(gpa, io, env_cfg, rest);
        return;
    }

    std.debug.print("quickdevice: unknown command '{s}' (run `quickdevice help`)\n", .{cmd});
    std.process.exit(1);
}
