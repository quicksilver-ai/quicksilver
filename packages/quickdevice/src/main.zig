//! `quickdevice` CLI — Probe, initialize, inspect, declare, and recipe-check device profiles.
//!
//! Subcommands:
//!   quickdevice probe   [--json|--yaml] [--no-overlay] [--no-metal]
//!   quickdevice init    [--out quickdevice.yaml] [--force] [--no-metal]
//!   quickdevice show    [--file <path>] [--json|--yaml] [--no-metal]
//!   quickdevice check   --recipe <file>... [--file <device.yaml>] [--endpoint <ep>] [--json] [--no-metal]
//!   quickdevice declare [--file quickdevice.yaml] [--tag <t>]... [--feature <f>]...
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
    \\                      Probe local hardware (with optional ~/.quickdevice/device.yaml & ./quickdevice.yaml overlays)
    \\  quickdevice init    [--out <path>] [--force] [--no-metal]
    \\                      Probe hardware and write a quickdevice.yaml profile (default: quickdevice.yaml)
    \\  quickdevice show    [--file <path>] [--json|--yaml] [--no-metal]
    \\                      Display the active device profile (from --file or probed + declared overlays)
    \\  quickdevice check   --recipe <file>... [--file <device.yaml>] [--endpoint <ep>] [--json] [--no-metal]
    \\                      Seal recipes, print the matching fallback chain root-to-winner (exits 0 if none match)
    \\  quickdevice declare [--file <path>] [--tag <t>]... [--feature <f>]... [--endpoint <e>]...
    \\                      [--override <k=v>]... [--name <n>] [--device-id <id>] [--chip <c>]
    \\                      [--gpu-family <gf>] [--vram-gb <n>] [--gpu-cores <n>] [--no-metal]
    \\                      Add/update declared capabilities in quickdevice.yaml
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

fn loadProfileFromFile(allocator: std.mem.Allocator, io: std.Io, path: []const u8) !qd.DeviceProfile {
    _ = io;
    const raw = fsopen.readAlloc(allocator, fsopen.CWD, path, .{ .source = .typed, .max_bytes = qd.COMPLETE_PROFILE_MAX_BYTES }) catch |err| {
        std.debug.print("quickdevice: failed to read '{s}': {s}\n", .{ path, @errorName(err) });
        return err;
    };
    defer allocator.free(raw);
    var diag: qd.ProfileDiagnostic = .{};
    return qd.parseCompleteProfile(allocator, raw, &diag) catch |err| {
        if (diag.hasMessage()) {
            std.debug.print("quickdevice: invalid profile '{s}' (key '{s}'): {s}\n", .{ path, diag.key(), diag.reason() });
        } else {
            std.debug.print("quickdevice: failed to parse '{s}': {s}\n", .{ path, @errorName(err) });
        }
        return err;
    };
}

fn cmdProbe(allocator: std.mem.Allocator, io: std.Io, env_cfg: qsenv.Config, args: []const []const u8) !void {
    var fmt: Format = .yaml;
    var opts: qd.ProbeOptions = .{
        .home = env_cfg.get(.home),
        .overlay_path = env_cfg.get(.quickdevice_file),
    };

    for (args) |arg| {
        if (std.mem.eql(u8, arg, "--json")) {
            fmt = .json;
        } else if (std.mem.eql(u8, arg, "--yaml")) {
            fmt = .yaml;
        } else if (std.mem.eql(u8, arg, "--no-overlay")) {
            opts.load_overlays = false;
        } else if (std.mem.eql(u8, arg, "--no-metal")) {
            opts.query_metal = false;
        } else {
            std.debug.print("quickdevice probe: unknown option '{s}'\n", .{arg});
            std.process.exit(1);
        }
    }

    var prof = try qd.probeHost(allocator, opts);
    defer prof.deinit(allocator);
    try emitProfile(allocator, io, &prof, fmt);
}

fn cmdInit(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    _ = io;
    var out_path: []const u8 = "quickdevice.yaml";
    var out_explicit = false;
    var force = false;
    var query_metal = true;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--out") and i + 1 < args.len) {
            i += 1;
            out_path = args[i];
            out_explicit = true;
        } else if (std.mem.eql(u8, arg, "--force") or std.mem.eql(u8, arg, "-f")) {
            force = true;
        } else if (std.mem.eql(u8, arg, "--no-metal")) {
            query_metal = false;
        } else {
            std.debug.print("quickdevice init: unknown option '{s}'\n", .{arg});
            std.process.exit(1);
        }
    }

    if (!force) {
        const exists_res = if (out_explicit)
            fsopen.statFollow(allocator, fsopen.CWD, out_path)
        else
            fsopen.statNoFollow(allocator, fsopen.CWD, out_path);
        if (exists_res) |_| {
            std.debug.print("quickdevice init: '{s}' already exists (pass --force to overwrite)\n", .{out_path});
            std.process.exit(1);
        } else |err| switch (err) {
            fsopen.Error.NotFound => {},
            else => {
                std.debug.print("quickdevice init: cannot inspect '{s}': {s}\n", .{ out_path, @errorName(err) });
                std.process.exit(1);
            },
        }
    }

    var prof = try qd.probeHost(allocator, .{
        .query_metal = query_metal,
        .load_overlays = false,
    });
    defer prof.deinit(allocator);

    const rendered = try qd.serializeYaml(allocator, &prof);
    defer allocator.free(rendered);

    if (out_explicit) {
        try fsopen.replaceFile(allocator, fsopen.CWD, out_path, rendered, .{ .source = .typed, .max_bytes = 0 });
    } else {
        try fsopen.replaceFile(allocator, fsopen.CWD, out_path, rendered, .{ .source = .project, .max_bytes = 0 });
    }
    std.debug.print("quickdevice: wrote '{s}' ({s}, {s})\n", .{ out_path, prof.device_id, prof.chip });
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

    var prof = if (file_path) |fp|
        try loadProfileFromFile(allocator, io, fp)
    else
        try qd.probeHost(allocator, .{
            .query_metal = query_metal,
            .load_overlays = true,
            .home = env_cfg.get(.home),
            .overlay_path = env_cfg.get(.quickdevice_file),
        });
    defer prof.deinit(allocator);

    try emitProfile(allocator, io, &prof, fmt);
}

fn formatSealConflict(allocator: std.mem.Allocator, err: anyerror, conflict: qd.devmatch.SealConflict) ![]u8 {
    const detail = try qd.devmatch.describeSealConflict(allocator, conflict);
    defer allocator.free(detail);
    return std.fmt.allocPrint(allocator, "{s}: {s}", .{ @errorName(err), detail });
}

const Mismatch = struct {
    idx: usize,
    path: []const u8,
    name: []const u8,
    res: qd.devmatch.MatchOutcome,
};

fn mismatchLess(_: void, a: Mismatch, b: Mismatch) bool {
    const c = std.mem.order(u8, a.path, b.path);
    if (c != .eq) return c == .lt;
    return std.mem.lessThan(u8, a.name, b.name);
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

    var parsed = try allocator.alloc(qd.ParsedTarget, paths.items.len);
    defer allocator.free(parsed);
    var filled: usize = 0;
    defer for (parsed[0..filled]) |*p| p.deinit(allocator);
    var entry_names = try allocator.alloc([]u8, paths.items.len);
    defer {
        for (entry_names[0..filled]) |n| allocator.free(n);
        allocator.free(entry_names);
    }
    var recipe_provided: std.ArrayListUnmanaged([]const u8) = .empty;
    defer recipe_provided.deinit(allocator);
    var any_recipe_open_endpoint = false;
    for (paths.items, 0..) |rpath, idx| {
        const recipe_text = fsopen.readAlloc(allocator, fsopen.CWD, rpath, .{ .source = .typed, .max_bytes = 2 * 1024 * 1024 }) catch |err| {
            std.debug.print("quickdevice check: failed to read recipe '{s}': {s}\n", .{ rpath, @errorName(err) });
            std.process.exit(1);
        };
        defer allocator.free(recipe_text);

        parsed[idx] = qd.parseTargetSpecFromYaml(allocator, recipe_text) catch |err| {
            if (err == error.MissingTarget) {
                std.debug.print("quickdevice check: failed to parse recipe '{s}': MissingTarget (no target: section; inline target maps are not supported)\n", .{rpath});
            } else {
                std.debug.print("quickdevice check: failed to parse recipe '{s}': {s}\n", .{ rpath, @errorName(err) });
            }
            std.process.exit(1);
        };
        const name = qd.devmatch.resolveEntryName(allocator, &parsed[idx], recipe_text) catch {
            std.debug.print("quickdevice check: out of memory resolving recipe name\n", .{});
            std.process.exit(1);
        };
        entry_names[idx] = name;
        filled += 1;

        if (parsed[idx].target.endpoint) |rep| {
            if (qd.canonicalBackendName(rep)) |canon| {
                var dup = false;
                for (recipe_provided.items) |prev| {
                    if (std.mem.eql(u8, prev, canon)) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) try recipe_provided.append(allocator, canon);
            }
        } else {
            any_recipe_open_endpoint = true;
        }
    }
    if (any_recipe_open_endpoint or recipe_provided.items.len == 0) {
        var has_cpu = false;
        for (recipe_provided.items) |prev| {
            if (std.mem.eql(u8, prev, "cpu")) has_cpu = true;
        }
        if (!has_cpu) try recipe_provided.append(allocator, "cpu");
    }

    var declared_opt: ?qd.DeviceProfile = null;
    defer if (declared_opt) |*dp| dp.deinit(allocator);
    if (device_file) |df| {
        declared_opt = try loadProfileFromFile(allocator, io, df);
    }

    const env_ep: ?[]const u8 = if (env_cfg.get(.endpoint)) |ep| ep.asString() else null;
    const home_dir = env_cfg.get(.home);
    const overlay_path = env_cfg.get(.quickdevice_file);
    var choice: qd.BackendChoicePrompt = .{};
    defer choice.deinit(allocator);
    var resolved_opt: ?qd.DeviceResolution = null;
    defer if (resolved_opt) |*r| r.deinit(allocator);
    var fallback_prof_opt: ?qd.DeviceProfile = null;
    defer if (fallback_prof_opt) |*fp| fp.deinit(allocator);

    const resolve_provided: ?[]const []const u8 = if (declared_opt != null) null else recipe_provided.items;
    if (qd.resolveDevice(allocator, io, .{
        .explicit_endpoint = explicit_endpoint,
        .env_endpoint = env_ep,
        .declared_profile = if (declared_opt) |*dp| dp else null,
        .project_dir = if (declared_opt == null) "." else null,
        .home_dir = home_dir,
        .provided = resolve_provided,
        .warn_malformed_choice = true,
        .probe_options = .{
            .query_metal = query_metal,
            .load_overlays = true,
            .home = home_dir,
            .overlay_path = overlay_path,
        },
    }, &choice)) |res| {
        resolved_opt = res;
    } else |err| switch (err) {
        error.NoUsableBackend => {
            // When checking recipes against the live host with no explicit endpoint override,
            // a host with no matching GPU device still evaluates the recipes so `check` reports
            // MISMATCH and exits 0 (R6, #826).
            if (declared_opt == null and explicit_endpoint == null and env_ep == null) {
                fallback_prof_opt = try qd.probeHost(allocator, .{
                    .query_metal = query_metal,
                    .load_overlays = true,
                    .home = home_dir,
                    .overlay_path = overlay_path,
                });
            } else {
                if (choice.formatRefusal(allocator)) |msg| {
                    defer allocator.free(msg);
                    std.debug.print("quickdevice check: {s}\n", .{msg});
                } else |_| {
                    std.debug.print("quickdevice check: backend resolution refused ({s})\n", .{@errorName(err)});
                }
                std.process.exit(1);
            }
        },
        error.BackendChoiceNeeded, error.UnsupportedEndpoint, error.InvalidEndpoint, error.UnknownDeviceId => {
            if (choice.formatRefusal(allocator)) |msg| {
                defer allocator.free(msg);
                std.debug.print("quickdevice check: {s}\n", .{msg});
            } else |_| {
                std.debug.print("quickdevice check: backend resolution refused ({s})\n", .{@errorName(err)});
            }
            std.process.exit(1);
        },
        else => return err,
    }
    const prof: *const qd.DeviceProfile = if (resolved_opt) |*r| &r.profile else &fallback_prof_opt.?;
    const active_endpoint: ?[]const u8 = if (resolved_opt) |*r|
        (if (r.backend.len > 0) r.backend else null)
    else
        null;

    var entries = try allocator.alloc(qd.devmatch.Entry, paths.items.len);
    defer allocator.free(entries);
    for (parsed, 0..) |p, idx| {
        entries[idx] = .{
            .name = entry_names[idx],
            .fallback = p.fallback,
            .target = p.target,
        };
    }
    var conflict: qd.devmatch.SealConflict = undefined;
    const sealed = qd.devmatch.seal(entries, &conflict) catch |err| {
        const msg = try formatSealConflict(allocator, err, conflict);
        defer allocator.free(msg);
        std.debug.print("quickdevice check: sealed recipe set refused: {s}\n", .{msg});
        std.process.exit(1);
    };

    const view = qd.MatchProfile.fromDeviceProfile(prof);
    const active_chain = try qd.devmatch.chainWithEndpoint(allocator, sealed, &view, active_endpoint);
    defer allocator.free(active_chain);
    const winner: ?usize = if (active_chain.len > 0) active_chain[active_chain.len - 1] else null;

    var mismatches: std.ArrayListUnmanaged(Mismatch) = .empty;
    defer mismatches.deinit(allocator);
    for (entries, 0..) |e, idx| {
        var in_chain = false;
        for (active_chain) |ci| {
            if (ci == idx) in_chain = true;
        }
        if (in_chain) continue;
        const res = qd.devmatch.acceptsWithEndpoint(&view, active_endpoint, &e.target);
        try mismatches.append(allocator, .{ .idx = idx, .path = paths.items[idx], .name = entries[idx].name, .res = res });
    }
    std.mem.sort(Mismatch, mismatches.items, {}, mismatchLess);

    const multiple = paths.items.len > 1;
    if (multiple and as_json) try writeStdout(io, "[\n");
    var emitted: usize = 0;
    for (active_chain) |idx| {
        const selected = winner != null and winner.? == idx;
        if (multiple and as_json and emitted != 0) try writeStdout(io, ",\n");
        try emitDecision(allocator, io, prof, paths.items[idx], entries[idx].name, .{ .matched = true }, selected, as_json);
        emitted += 1;
    }
    for (mismatches.items) |m| {
        if (multiple and as_json and emitted != 0) try writeStdout(io, ",\n");
        try emitDecision(allocator, io, prof, m.path, m.name, m.res, false, as_json);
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
            if (res.mismatch_detail != null) {
                const det_fmt = try res.formatDetailAlloc(allocator);
                defer allocator.free(det_fmt);
                try out.appendSlice(allocator, ",\n  \"mismatch_detail\": ");
                try qd.yaml.writeJsonString(&out, allocator, det_fmt);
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
        const msg = if (res.mismatch_detail != null) blk_det: {
            const det_fmt = try res.formatDetailAlloc(allocator);
            defer allocator.free(det_fmt);
            break :blk_det try std.fmt.allocPrint(
                allocator,
                "MISMATCH device={s} recipe={s} reason=\"{s}\" detail=\"{s}\"\n",
                .{ prof.device_id, rpath, reason, det_fmt },
            );
        } else try std.fmt.allocPrint(
            allocator,
            "MISMATCH device={s} recipe={s} reason=\"{s}\"\n",
            .{ prof.device_id, rpath, reason },
        );
        defer allocator.free(msg);
        try writeStdout(io, msg);
    }
}

fn cmdDeclare(allocator: std.mem.Allocator, io: std.Io, args: []const []const u8) !void {
    _ = io;
    var file_path: []const u8 = "quickdevice.yaml";
    var file_explicit = false;
    var query_metal = true;

    var tags: std.ArrayListUnmanaged([]const u8) = .empty;
    defer tags.deinit(allocator);
    var features: std.ArrayListUnmanaged([]const u8) = .empty;
    defer features.deinit(allocator);
    var endpoints: std.ArrayListUnmanaged([]const u8) = .empty;
    defer endpoints.deinit(allocator);
    var overrides: std.ArrayListUnmanaged([]const u8) = .empty;
    defer overrides.deinit(allocator);

    var set_name: ?[]const u8 = null;
    var set_device_id: ?[]const u8 = null;
    var set_chip: ?[]const u8 = null;
    var set_gpu_family: ?[]const u8 = null;
    var set_vram_gb: ?u32 = null;
    var set_gpu_cores: ?u32 = null;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "--file") and i + 1 < args.len) {
            i += 1;
            file_path = args[i];
            file_explicit = true;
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
        } else if (std.mem.eql(u8, arg, "--name") and i + 1 < args.len) {
            i += 1;
            set_name = args[i];
        } else if (std.mem.eql(u8, arg, "--device-id") and i + 1 < args.len) {
            i += 1;
            set_device_id = args[i];
        } else if (std.mem.eql(u8, arg, "--chip") and i + 1 < args.len) {
            i += 1;
            set_chip = args[i];
        } else if (std.mem.eql(u8, arg, "--gpu-family") and i + 1 < args.len) {
            i += 1;
            set_gpu_family = args[i];
        } else if (std.mem.eql(u8, arg, "--vram-gb") and i + 1 < args.len) {
            i += 1;
            set_vram_gb = std.fmt.parseInt(u32, args[i], 10) catch {
                std.debug.print("quickdevice declare: invalid --vram-gb '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, arg, "--gpu-cores") and i + 1 < args.len) {
            i += 1;
            set_gpu_cores = std.fmt.parseInt(u32, args[i], 10) catch {
                std.debug.print("quickdevice declare: invalid --gpu-cores '{s}'\n", .{args[i]});
                std.process.exit(1);
            };
        } else if (std.mem.eql(u8, arg, "--no-metal")) {
            query_metal = false;
        } else {
            std.debug.print("quickdevice declare: unknown option '{s}'\n", .{arg});
            std.process.exit(1);
        }
    }

    var prof = blk_load: {
        const read_res = if (file_explicit)
            fsopen.readAlloc(allocator, fsopen.CWD, file_path, .{ .source = .typed, .max_bytes = 2 * 1024 * 1024 })
        else
            fsopen.readAlloc(allocator, fsopen.CWD, file_path, .{ .source = .project, .max_bytes = 2 * 1024 * 1024 });
        if (read_res) |raw| {
            defer allocator.free(raw);
            break :blk_load try qd.parseProfileYaml(allocator, raw);
        } else |err| switch (err) {
            fsopen.Error.NotFound => break :blk_load try qd.probeHost(allocator, .{ .query_metal = query_metal, .load_overlays = false }),
            else => {
                std.debug.print("quickdevice declare: cannot read '{s}': {s}\n", .{ file_path, @errorName(err) });
                return err;
            },
        }
    };
    defer prof.deinit(allocator);

    var bad_flag: []const u8 = "";
    qd.applyDeclareFlags(&prof, allocator, .{
        .name = set_name,
        .device_id = set_device_id,
        .chip = set_chip,
        .gpu_family = set_gpu_family,
        .vram_gb = set_vram_gb,
        .gpu_cores = set_gpu_cores,
        .tags = tags.items,
        .features = features.items,
        .endpoints = endpoints.items,
        .overrides = overrides.items,
    }, &bad_flag) catch |err| switch (err) {
        error.UnsetFlagValue => {
            std.debug.print("quickdevice declare: {s} requires a non-empty, non-zero value\n", .{bad_flag});
            std.process.exit(1);
        },
        error.InvalidOverride => {
            std.debug.print("quickdevice declare: --override expects KEY=VALUE, got '{s}'\n", .{bad_flag});
            std.process.exit(1);
        },
        else => return err,
    };

    var diag: qd.ProfileDiagnostic = .{};
    qd.validateCompleteProfile(&prof, &diag) catch |err| {
        if (diag.hasMessage()) {
            std.debug.print("quickdevice declare: invalid profile (key '{s}'): {s}\n", .{ diag.key(), diag.reason() });
        } else {
            std.debug.print("quickdevice declare: invalid profile: {s}\n", .{@errorName(err)});
        }
        return err;
    };

    const rendered = try qd.serializeYaml(allocator, &prof);
    defer allocator.free(rendered);

    if (file_explicit) {
        try fsopen.replaceFile(allocator, fsopen.CWD, file_path, rendered, .{ .source = .typed, .max_bytes = 0 });
    } else {
        try fsopen.replaceFile(allocator, fsopen.CWD, file_path, rendered, .{ .source = .project, .max_bytes = 0 });
    }
    std.debug.print("quickdevice: updated '{s}' ({s})\n", .{ file_path, prof.device_id });
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    var env_diag: qsenv.ParseDiagnostic = .{};
    const env_cfg = qsenv.Config.initForImageFromMap(.quickdevice, init.environ_map, &env_diag) catch {
        std.debug.print("quickdevice: invalid environment variable {s}=\"{s}\" (expected {s})\n", .{
            env_diag.var_name,
            env_diag.raw_value,
            env_diag.expected,
        });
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
        try cmdInit(gpa, io, rest);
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
        try cmdDeclare(gpa, io, rest);
        return;
    }

    std.debug.print("quickdevice: unknown command '{s}' (run `quickdevice help`)\n", .{cmd});
    std.process.exit(1);
}
