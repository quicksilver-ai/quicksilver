// SPDX-License-Identifier: Apache-2.0
//! Single owner for computing the active `(backend, os, arch)` lock-section triple
//! for every `qpk` command (#953 R5).
//!
//! Computes `(backend, os, arch)` once per command from `--endpoint`/`QUICKSILVER_ENDPOINT`,
//! `--device`/`QPK_DEVICE`, or the host probe via `quickdevice`. Lock readers, lock writers,
//! resolvers, and permits receive only the triple (`manifest.TargetTriple`) — never a
//! `DeviceProfile` or `OwnedHostProbe`.
//!
//! Host OS/arch lookup is private to the host-probe branch (`decl.device == .none`); a
//! declared device never inherits the host's OS or architecture. When a declared device's
//! `os` or `arch` is `.unknown`, `resolveTargetContext` builds the candidate list (project
//! lock sections -> recipes -> backend platform table), prompts via `quickterm` when both
//! stdin and stderr are TTYs (never saving the pick), or prints the list with exact
//! `quickdevice declare` commands and fails closed with `error.UnknownTargetTriple` (exit 2).

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const backend_catalog = @import("backend_catalog");
const quickdevice = @import("quickdevice");
const quickterm = @import("quickterm");
const declaration = @import("declaration.zig");
const home_env = @import("home_env.zig");
const lock_reader = @import("lock_reader.zig");
const manifest = @import("manifest.zig");
const process_scope = @import("process_scope.zig");
const recipe = @import("recipe.zig");
const target_triple = @import("target_triple.zig");

const Allocator = std.mem.Allocator;

pub const TargetTriple = manifest.TargetTriple;

pub const OwnedTargetTriple = struct {
    backend: []u8,
    os: []const u8,
    arch: []const u8,

    pub fn triple(self: *const OwnedTargetTriple) TargetTriple {
        return .{
            .backend = self.backend,
            .os = self.os,
            .arch = self.arch,
        };
    }

    pub fn deinit(self: *OwnedTargetTriple, allocator: Allocator) void {
        allocator.free(self.backend);
        self.* = undefined;
    }
};

pub const TargetContext = struct {
    decl: declaration.Declaration,
    probe: recipe.OwnedHostProbe,
    os: []const u8,
    arch: []const u8,

    pub fn triple(self: *const TargetContext) TargetTriple {
        return .{
            .backend = self.probe.endpoint,
            .os = self.os,
            .arch = self.arch,
        };
    }

    pub fn deinit(self: *TargetContext, allocator: Allocator) void {
        self.decl.deinit(allocator);
        self.probe.deinit(allocator);
    }
};

pub const TargetChoiceRow = struct {
    os: []const u8,
    arch: []const u8,
    label: []u8,
    detail: []u8,
    matching: bool,

    pub fn deinit(self: *TargetChoiceRow, allocator: Allocator) void {
        allocator.free(self.label);
        allocator.free(self.detail);
    }
};

pub const TargetRecipeNote = struct {
    label: []u8,
    reason: []u8,

    pub fn deinit(self: *TargetRecipeNote, allocator: Allocator) void {
        allocator.free(self.label);
        allocator.free(self.reason);
    }
};

pub const TargetChoicePlan = struct {
    rows: []TargetChoiceRow,
    notes: []TargetRecipeNote,

    pub fn deinit(self: *TargetChoicePlan, allocator: Allocator) void {
        for (self.rows) |*r| r.deinit(allocator);
        allocator.free(self.rows);
        for (self.notes) |*n| n.deinit(allocator);
        allocator.free(self.notes);
    }
};

pub const PickedOsArch = struct {
    os: []const u8,
    arch: []const u8,
};

fn hostArchName() []const u8 {
    return switch (builtin.cpu.arch) {
        .aarch64 => "arm64",
        .x86_64 => "x86_64",
        else => "unknown",
    };
}

/// Extracts a concrete OS string from a declared `DeviceProfile` without falling
/// back to the host OS. Refuses `.unknown` with `error.UnknownTargetTriple`.
pub fn profileOsName(profile: *const quickdevice.DeviceProfile) error{UnknownTargetTriple}![]const u8 {
    if (profile.os == .unknown) return error.UnknownTargetTriple;
    return profile.os.asString();
}

/// Extracts a concrete arch string from a declared `DeviceProfile` without falling
/// back to the host arch. Refuses `.unknown` with `error.UnknownTargetTriple`.
pub fn profileArchName(profile: *const quickdevice.DeviceProfile) error{UnknownTargetTriple}![]const u8 {
    if (profile.arch == .unknown) return error.UnknownTargetTriple;
    return profile.arch.asString();
}

/// Returns true when any explicit target override (`--endpoint`, `--device`,
/// `QUICKSILVER_ENDPOINT`, or `QPK_DEVICE`) is present.
pub fn hasExplicitTarget(
    target_env: declaration.EnvInput,
    explicit_ep: ?[]const u8,
    explicit_device: ?[]const u8,
) bool {
    return (explicit_ep != null and explicit_ep.?.len > 0) or
        (explicit_device != null and explicit_device.?.len > 0) or
        (target_env.endpoint != null and target_env.endpoint.?.len > 0) or
        (target_env.device != null and target_env.device.?.len > 0);
}

fn canonicalStaticOs(raw: []const u8) ?[]const u8 {
    const parsed = quickdevice.Os.parse(raw) orelse return null;
    if (parsed == .unknown) return null;
    return parsed.asString();
}

fn canonicalStaticArch(raw: []const u8) ?[]const u8 {
    const parsed = quickdevice.Arch.parse(raw) orelse return null;
    if (parsed == .unknown) return null;
    return parsed.asString();
}

fn matchesDeclaredPlatform(profile: *const quickdevice.DeviceProfile, os: []const u8, arch: []const u8) bool {
    if (profile.os != .unknown and !std.mem.eql(u8, profile.os.asString(), os)) return false;
    if (profile.arch != .unknown and !std.mem.eql(u8, profile.arch.asString(), arch)) return false;
    return true;
}

fn hasPair(rows: []const TargetChoiceRow, os: []const u8, arch: []const u8) bool {
    for (rows) |r| {
        if (std.mem.eql(u8, r.os, os) and std.mem.eql(u8, r.arch, arch)) return true;
    }
    return false;
}

fn stripBackendPrefix(name: []const u8, backend: []const u8) []const u8 {
    if (name.len > backend.len + 1 and
        std.ascii.eqlIgnoreCase(name[0..backend.len], backend) and
        name[backend.len] == '/')
    {
        return name[backend.len + 1 ..];
    }
    return name;
}

fn appendRowIfNew(
    allocator: Allocator,
    matching_rows: *std.ArrayListUnmanaged(TargetChoiceRow),
    unsupported_rows: *std.ArrayListUnmanaged(TargetChoiceRow),
    profile: *const quickdevice.DeviceProfile,
    backend: []const u8,
    os: []const u8,
    arch: []const u8,
    detail: []const u8,
    matching: bool,
) Allocator.Error!void {
    if (!matchesDeclaredPlatform(profile, os, arch)) return;
    if (hasPair(matching_rows.items, os, arch) or hasPair(unsupported_rows.items, os, arch)) return;
    const label = try std.fmt.allocPrint(allocator, "{s}/{s}/{s}", .{ backend, os, arch });
    errdefer allocator.free(label);
    const det = try allocator.dupe(u8, detail);
    errdefer allocator.free(det);
    const target_list = if (matching) matching_rows else unsupported_rows;
    try target_list.append(allocator, .{
        .os = os,
        .arch = arch,
        .label = label,
        .detail = det,
        .matching = matching,
    });
}

fn recipeOtherKeysMatch(
    profile: *const quickdevice.DeviceProfile,
    backend: []const u8,
    target: *const quickdevice.devmatch.Target,
) bool {
    var view = quickdevice.devmatch.MatchProfile.fromDeviceProfile(profile);
    if (view.os == .unknown) {
        if (target.os) |tos| view.os = tos;
    }
    if (view.arch == .unknown) {
        if (target.arch) |tarch| view.arch = tarch;
    }
    return quickdevice.devmatch.acceptsWithEndpoint(&view, backend, target).matched;
}

/// Builds the ordered candidate `(os, arch)` list for a declared device with unknown OS/arch:
/// (a) project `quickpack.lock` sections for `backend` ("in your lock"),
/// (b) recipes under `<project_dir>/recipes/<backend>/*.yaml` (matching recipes first;
///     non-matching recipes marked unsupported; recipes without OS/arch listed as notes),
/// (c) `quickdevice.backend_catalog.platformsForBackend(backend)` ("no recipe (unsupported)").
/// Matching rows always precede unsupported rows.
pub fn buildTargetChoicePlan(
    allocator: Allocator,
    io: std.Io,
    project_dir_fd: fsopen.Fd,
    project_dir: []const u8,
    profile: *const quickdevice.DeviceProfile,
    backend: []const u8,
) !TargetChoicePlan {
    var matching_rows: std.ArrayListUnmanaged(TargetChoiceRow) = .empty;
    errdefer {
        for (matching_rows.items) |*r| r.deinit(allocator);
        matching_rows.deinit(allocator);
    }
    var unsupported_rows: std.ArrayListUnmanaged(TargetChoiceRow) = .empty;
    errdefer {
        for (unsupported_rows.items) |*r| r.deinit(allocator);
        unsupported_rows.deinit(allocator);
    }
    var notes: std.ArrayListUnmanaged(TargetRecipeNote) = .empty;
    errdefer {
        for (notes.items) |*n| n.deinit(allocator);
        notes.deinit(allocator);
    }

    // (a) Project lockfile sections for `backend` (through single-owner `lock_reader`).
    var lock_res = try lock_reader.read(allocator, project_dir_fd, "quickpack.lock", "quickpack.lock", lock_reader.policyFor(.lock, process_scope.invocation()));
    defer lock_res.deinit(allocator);
    if (lock_res.wasPresent()) {
        const secs = try lock_res.lock.sectionsForBackend(allocator, backend);
        defer allocator.free(secs);
        for (secs) |sec| {
            const os = canonicalStaticOs(sec.os) orelse continue;
            const arch = canonicalStaticArch(sec.arch) orelse continue;
            try appendRowIfNew(allocator, &matching_rows, &unsupported_rows, profile, backend, os, arch, "in your lock", true);
        }
    }

    // (b) Project recipes under `<project_dir>/recipes/<backend>/*.yaml`.
    if (try fsopen.statOptional(allocator, project_dir_fd, "recipes", .{ .source = .project, .max_bytes = 0 }, .directory)) |_| {
        const recipes_dir = try std.fs.path.join(allocator, &.{ project_dir, "recipes" });
        defer allocator.free(recipes_dir);
        const paths = [_][]const u8{recipes_dir};
        var set = try quickdevice.loadRecipes(allocator, io, &paths, "serve", null);
        defer set.deinit(allocator);
        for (set.recipes) |r| {
            const rec_ep = r.target.endpoint orelse continue;
            if (!std.ascii.eqlIgnoreCase(rec_ep, backend)) continue;
            const short_name = stripBackendPrefix(r.name, backend);
            const matched = recipeOtherKeysMatch(profile, backend, &r.target);

            const eff_os: ?[]const u8 = if (r.target.os) |tos|
                (if (tos != .unknown) tos.asString() else null)
            else if (profile.os != .unknown)
                profile.os.asString()
            else
                null;
            const eff_arch: ?[]const u8 = if (r.target.arch) |tarch|
                (if (tarch != .unknown) tarch.asString() else null)
            else if (profile.arch != .unknown)
                profile.arch.asString()
            else
                null;

            if (eff_os != null and eff_arch != null) {
                const detail = if (matched)
                    try std.fmt.allocPrint(allocator, "recipe: {s}", .{short_name})
                else
                    try std.fmt.allocPrint(allocator, "recipe: {s} (does not match this device: unsupported)", .{short_name});
                defer allocator.free(detail);
                try appendRowIfNew(allocator, &matching_rows, &unsupported_rows, profile, backend, eff_os.?, eff_arch.?, detail, matched);
            } else {
                const label = try std.fmt.allocPrint(allocator, "recipe: {s}", .{short_name});
                errdefer allocator.free(label);
                const reason = try allocator.dupe(u8, if (matched)
                    "matches this device, no os/arch in recipe target"
                else
                    "does not match this device: unsupported");
                errdefer allocator.free(reason);
                try notes.append(allocator, .{ .label = label, .reason = reason });
            }
        }
    }

    // (c) Backend platform table fallback floor.
    for (quickdevice.backend_catalog.platformsForBackend(backend)) |plat| {
        const os = canonicalStaticOs(plat.os) orelse continue;
        const arch = canonicalStaticArch(plat.arch) orelse continue;
        try appendRowIfNew(allocator, &matching_rows, &unsupported_rows, profile, backend, os, arch, "no recipe (unsupported)", false);
    }

    // Finalize all fallible allocations before transferring ownership out of the ArrayLists
    // so an OOM can never double-free transferred rows or leak `combined`.
    const owned_notes = try notes.toOwnedSlice(allocator);
    errdefer {
        for (owned_notes) |*n| n.deinit(allocator);
        allocator.free(owned_notes);
    }

    // Combine matching rows first, unsupported rows second (infallible after alloc).
    const total = matching_rows.items.len + unsupported_rows.items.len;
    const combined = try allocator.alloc(TargetChoiceRow, total);
    var idx: usize = 0;
    for (matching_rows.items) |r| {
        combined[idx] = r;
        idx += 1;
    }
    matching_rows.deinit(allocator);
    for (unsupported_rows.items) |r| {
        combined[idx] = r;
        idx += 1;
    }
    unsupported_rows.deinit(allocator);

    return .{
        .rows = combined,
        .notes = owned_notes,
    };
}

fn writeShellArg(writer: *std.Io.Writer, s: []const u8) std.Io.Writer.Error!void {
    var needs_quote = s.len == 0;
    for (s) |c| {
        const safe = std.ascii.isAlphanumeric(c) or c == '/' or c == '.' or c == '-' or c == '_' or c == ':' or c == '+' or c == '=';
        if (!safe) {
            needs_quote = true;
            break;
        }
    }
    if (!needs_quote) {
        try writer.writeAll(s);
        return;
    }
    try writer.writeByte('\'');
    for (s) |c| {
        if (c == '\'') {
            try writer.writeAll("'\\''");
        } else {
            try writer.writeByte(c);
        }
    }
    try writer.writeByte('\'');
}

fn deviceDisplayLabel(decl: *const declaration.Declaration, profile: *const quickdevice.DeviceProfile) []const u8 {
    return switch (decl.device) {
        .id => |id| id,
        .file => |p| if (profile.device_id.len > 0) profile.device_id else p,
        .none => if (profile.device_id.len > 0) profile.device_id else "device",
    };
}

fn printDeclareCommands(
    writer: *std.Io.Writer,
    decl: *const declaration.Declaration,
    profile: *const quickdevice.DeviceProfile,
    rows: []const TargetChoiceRow,
) std.Io.Writer.Error!void {
    try writer.writeAll("To skip this prompt in non-interactive runs, declare a profile file with os and arch:\n");
    for (rows, 0..) |row, idx| {
        switch (decl.device) {
            .id => |id| {
                try writer.print("  [{d}] quickdevice declare --file ", .{idx + 1});
                try writeShellArg(writer, id);
                try writer.print("-{s}-{s}.yaml --device-id ", .{ row.os, row.arch });
                try writeShellArg(writer, id);
                try writer.print(" --os {s} --arch {s}  (then --device ", .{ row.os, row.arch });
                try writeShellArg(writer, id);
                try writer.print("-{s}-{s}.yaml)\n", .{ row.os, row.arch });
            },
            .file => |path| {
                try writer.print("  [{d}] quickdevice declare --file ", .{idx + 1});
                try writeShellArg(writer, path);
                try writer.print(" --os {s} --arch {s}  (then --device ", .{ row.os, row.arch });
                try writeShellArg(writer, path);
                try writer.writeAll(")\n");
            },
            .none => {
                const id = if (profile.device_id.len > 0) profile.device_id else "device";
                try writer.print("  [{d}] quickdevice declare --file ", .{idx + 1});
                try writeShellArg(writer, id);
                try writer.print("-{s}-{s}.yaml --os {s} --arch {s}  (then --device ", .{ row.os, row.arch, row.os, row.arch });
                try writeShellArg(writer, id);
                try writer.print("-{s}-{s}.yaml)\n", .{ row.os, row.arch });
            },
        }
    }
}

/// Resolves an unknown `(os, arch)` on a declared device via `quickterm`.
/// - When `is_tty == true`: prompts with matching rows first and unsupported rows second,
///   using the pick for this run only (never persisted).
/// - When `is_tty == false`: renders the same list and exact `quickdevice declare` commands
///   without blocking or auto-selecting, and returns `error.UnknownTargetTriple`.
pub fn resolveUnknownTripleWithIo(
    allocator: Allocator,
    io: std.Io,
    project_dir_fd: fsopen.Fd,
    project_dir: []const u8,
    decl: *const declaration.Declaration,
    profile: *const quickdevice.DeviceProfile,
    backend: []const u8,
    reader: *std.Io.Reader,
    writer: *std.Io.Writer,
    is_tty: bool,
) !PickedOsArch {
    var plan = try buildTargetChoicePlan(allocator, io, project_dir_fd, project_dir, profile, backend);
    defer plan.deinit(allocator);

    const dev_label = deviceDisplayLabel(decl, profile);
    if (plan.rows.len == 0) {
        if (profile.os != .unknown or profile.arch != .unknown) {
            try writer.print(
                "qpk: device '{s}' declares an incomplete OS/architecture ({s}/{s}) that matches no known target platforms for backend '{s}'; declare both `os:` and `arch:` in a profile file.\n",
                .{ dev_label, profile.os.asString(), profile.arch.asString(), backend },
            );
        } else {
            try writer.print(
                "qpk: device '{s}' does not say which OS and architecture it runs on, and backend '{s}' has no known target platforms; declare `os:` and `arch:` in a profile file.\n",
                .{ dev_label, backend },
            );
        }
        try writer.flush();
        return error.UnknownTargetTriple;
    }

    var match_count: usize = 0;
    for (plan.rows) |r| {
        if (r.matching) match_count += 1;
    }

    const match_items = try allocator.alloc(quickterm.ChoiceItem, match_count);
    defer allocator.free(match_items);
    const unsup_items = try allocator.alloc(quickterm.ChoiceItem, plan.rows.len - match_count);
    defer allocator.free(unsup_items);

    var mi: usize = 0;
    var ui: usize = 0;
    for (plan.rows) |r| {
        const item: quickterm.ChoiceItem = .{
            .label = r.label,
            .detail = r.detail,
            .selectable = true,
        };
        if (r.matching) {
            match_items[mi] = item;
            mi += 1;
        } else {
            unsup_items[ui] = item;
            ui += 1;
        }
    }

    const note_items = try allocator.alloc(quickterm.ChoiceItem, plan.notes.len);
    defer allocator.free(note_items);
    for (plan.notes, 0..) |n, i| {
        note_items[i] = .{
            .label = n.label,
            .selectable = false,
            .unavailable_reason = n.reason,
        };
    }

    var sections_buf: [3]quickterm.ChoiceSection = undefined;
    var sec_len: usize = 0;
    var match_sec_idx: ?usize = null;
    var unsup_sec_idx: ?usize = null;
    if (match_items.len > 0) {
        match_sec_idx = sec_len;
        sections_buf[sec_len] = .{ .heading = "Matching targets", .items = match_items };
        sec_len += 1;
    }
    if (unsup_items.len > 0) {
        unsup_sec_idx = sec_len;
        sections_buf[sec_len] = .{ .heading = "Unsupported targets", .items = unsup_items };
        sec_len += 1;
    }
    if (note_items.len > 0) {
        sections_buf[sec_len] = .{ .heading = "Recipes without OS/arch", .items = note_items };
        sec_len += 1;
    }
    const sections = sections_buf[0..sec_len];

    const title = try std.fmt.allocPrint(
        allocator,
        "qpk: device '{s}' does not say which OS and architecture it runs on.",
        .{dev_label},
    );
    defer allocator.free(title);

    if (!is_tty) {
        try quickterm.renderChoicesOptional(writer, title, sections, null);
        try printDeclareCommands(writer, decl, profile, plan.rows);
        try writer.flush();
        return error.UnknownTargetTriple;
    }

    // Do NOT pass is_tty=false to readChoiceOptional; require an explicit number (default_index = null)
    // so bare Enter repeats the prompt and never auto-picks an unsupported row.
    const chosen = quickterm.readChoiceOptional(reader, writer, title, sections, null, true) catch {
        try writer.writeAll("qpk: aborted while waiting for target OS/architecture choice.\n");
        try writer.flush();
        return error.UnknownTargetTriple;
    };

    const row_index: usize = if (match_sec_idx != null and chosen.section_index == match_sec_idx.?)
        chosen.item_index
    else if (unsup_sec_idx != null and chosen.section_index == unsup_sec_idx.?)
        match_count + chosen.item_index
    else
        return error.UnknownTargetTriple;

    return .{
        .os = plan.rows[row_index].os,
        .arch = plan.rows[row_index].arch,
    };
}

fn tryInheritedTargetOsArch(
    profile: *const quickdevice.DeviceProfile,
    target_env: declaration.EnvInput,
) !?PickedOsArch {
    if (target_env.target_os == null and target_env.target_arch == null) return null;

    const env_os: ?[]const u8 = if (target_env.target_os) |raw|
        canonicalStaticOs(raw) orelse {
            std.debug.print("qpk: invalid QPK_TARGET_OS '{s}' (expected linux, macos, or windows)\n", .{raw});
            return error.UnknownTargetTriple;
        }
    else
        null;

    const env_arch: ?[]const u8 = if (target_env.target_arch) |raw|
        canonicalStaticArch(raw) orelse {
            std.debug.print("qpk: invalid QPK_TARGET_ARCH '{s}' (expected x86_64 or arm64)\n", .{raw});
            return error.UnknownTargetTriple;
        }
    else
        null;

    const final_os: ?[]const u8 = if (profile.os != .unknown) blk_os: {
        const p_os = try profileOsName(profile);
        if (env_os) |eo| {
            if (!std.mem.eql(u8, eo, p_os)) {
                std.debug.print("qpk: QPK_TARGET_OS '{s}' conflicts with declared device os '{s}'\n", .{ eo, p_os });
                return error.UnknownTargetTriple;
            }
        }
        break :blk_os p_os;
    } else env_os;

    const final_arch: ?[]const u8 = if (profile.arch != .unknown) blk_arch: {
        const p_arch = try profileArchName(profile);
        if (env_arch) |ea| {
            if (!std.mem.eql(u8, ea, p_arch)) {
                std.debug.print("qpk: QPK_TARGET_ARCH '{s}' conflicts with declared device arch '{s}'\n", .{ ea, p_arch });
                return error.UnknownTargetTriple;
            }
        }
        break :blk_arch p_arch;
    } else env_arch;

    if (final_os != null and final_arch != null) {
        return .{ .os = final_os.?, .arch = final_arch.? };
    }
    return null;
}

/// Resolves the command's target declaration, host/declared probe (for status line and
/// `QPK_DEVICE_ID` export), and canonical `(backend, os, arch)` triple in one call.
pub fn resolveTargetContext(
    allocator: Allocator,
    io: std.Io,
    target_env: declaration.EnvInput,
    m_opt: ?*const manifest.Manifest,
    explicit_ep: ?[]const u8,
    explicit_device: ?[]const u8,
) !TargetContext {
    const cwd_path = try home_env.currentFolder(allocator);
    defer allocator.free(cwd_path);
    var decl = try declaration.classify(allocator, .{
        .endpoint = explicit_ep,
        .device = explicit_device,
    }, target_env, cwd_path);
    errdefer decl.deinit(allocator);

    var probe = try recipe.resolveDeclarationWithEnvAlloc(allocator, io, &decl, target_env.home, m_opt);
    errdefer probe.deinit(allocator);
    // A device on the command line, or a backend that this computer does not have (#2090).
    const listed = for (probe.endpoints.items) |ep| {
        if (std.mem.eql(u8, ep, probe.endpoint)) break true;
    } else false;
    if (explicit_device != null or (explicit_ep != null and !listed)) process_scope.targetOfAnotherComputer();

    const picked: PickedOsArch = if (decl.device == .none)
        .{
            .os = if (probe.device_profile.os != .unknown) probe.device_profile.os.asString() else backend_catalog.osNameFromTag(builtin.os.tag),
            .arch = if (probe.device_profile.arch != .unknown) probe.device_profile.arch.asString() else hostArchName(),
        }
    else if (probe.device_profile.os != .unknown and probe.device_profile.arch != .unknown)
        .{
            .os = try profileOsName(&probe.device_profile),
            .arch = try profileArchName(&probe.device_profile),
        }
    else blk_prompt: {
        if (explicit_device == null) {
            if (try tryInheritedTargetOsArch(&probe.device_profile, target_env)) |from_env| {
                break :blk_prompt from_env;
            }
        }
        const interactive = quickterm.stdinIsTty() and quickterm.isTty(std.Io.File.stderr().handle);
        var in_buf: [256]u8 = undefined;
        var out_buf: [2048]u8 = undefined;
        var stdin_r = std.Io.File.stdin().readerStreaming(io, &in_buf);
        var stderr_w = std.Io.File.stderr().writerStreaming(io, &out_buf);
        break :blk_prompt try resolveUnknownTripleWithIo(
            allocator,
            io,
            fsopen.CWD,
            cwd_path,
            &decl,
            &probe.device_profile,
            probe.endpoint,
            &stdin_r.interface,
            &stderr_w.interface,
            interactive,
        );
    };

    const validated = try target_triple.tripleFor(probe.endpoint, picked.os, picked.arch);
    return .{
        .decl = decl,
        .probe = probe,
        .os = validated.os,
        .arch = validated.arch,
    };
}

/// Resolves only the `(backend, os, arch)` triple and immediately releases the probe and
/// declaration so lock-selection modules (`graph.zig`, `patch_command.zig`) never hold a
/// `DeviceProfile` or `OwnedHostProbe` (#953 R5/R6).
pub fn resolveTriple(
    allocator: Allocator,
    io: std.Io,
    target_env: declaration.EnvInput,
    m_opt: ?*const manifest.Manifest,
    explicit_ep: ?[]const u8,
    explicit_device: ?[]const u8,
) !OwnedTargetTriple {
    var tc = try resolveTargetContext(allocator, io, target_env, m_opt, explicit_ep, explicit_device);
    defer tc.deinit(allocator);
    const t = tc.triple();
    return .{
        .backend = try allocator.dupe(u8, t.backend),
        .os = t.os,
        .arch = t.arch,
    };
}
