//! Validate frozen inputs before choosing local reuse or transactional materialization.
const std = @import("std");
const fsopen = @import("fsopen");
const activation = @import("activation.zig");
const quickdevice = @import("quickdevice");
const manifest = @import("manifest.zig");
const fetcher = @import("fetcher.zig");
const patchsrc = @import("patchsrc.zig");
const store = @import("store.zig");
const dep_manifest = @import("dep_manifest.zig");
const Allocator = std.mem.Allocator;

fn mapLockReadError(
    a: Allocator,
    dir_fd: fsopen.Fd,
    rel_path: []const u8,
    display_path: []const u8,
    command: []const u8,
    err: fsopen.Error,
) anyerror {
    return switch (err) {
        fsopen.Error.OutOfMemory => error.OutOfMemory,
        fsopen.Error.NotRegular => {
            const is_dir = (fsopen.statOptional(a, dir_fd, rel_path, .{
                .source = .project,
                .max_bytes = 0,
            }, .directory) catch null) != null;
            if (is_dir) {
                std.debug.print("{s}: cannot read {s} (is a directory, expected a lockfile)\n", .{ command, display_path });
                return error.LockfileIsDirectory;
            }
            std.debug.print("{s}: cannot read {s} (unreadable: unexpected file type)\n", .{ command, display_path });
            return error.LockfileUnreadable;
        },
        else => {
            std.debug.print("{s}: cannot read {s} (unreadable: {s})\n", .{ command, display_path, @errorName(err) });
            return error.LockfileUnreadable;
        },
    };
}

/// Parse the project lock bytes already recovered and read by `Generation.open` or `Generation.openScanView`.
/// A missing lock is an empty lock only when `allow_missing`; unreadable,
/// directory, symlink, and malformed locks fail closed with distinct diagnostics.
pub fn parseFromGeneration(
    a: Allocator,
    gen: anytype,
    command: []const u8,
    allow_missing: bool,
    missing_hint: []const u8,
) !manifest.Lockfile {
    const path = gen.cfg.external_target orelse manifest.LOCK_FILE;
    const bytes_opt = gen.lock() catch |err| {
        return mapLockReadError(a, gen.cfg.anchor_fd, path, path, command, err);
    };
    const bytes = bytes_opt orelse {
        if (allow_missing) return manifest.Lockfile.init(a);
        std.debug.print("{s}: '{s}' not found{s}\n", .{ command, path, missing_hint });
        return error.LockfileNotFound;
    };
    return manifest.Lockfile.parseFromYaml(a, bytes) catch |err| {
        if (err == error.OutOfMemory) return err;
        if (err == error.LegacyLockfile) {
            std.debug.print("{s}: legacy lockfile encoding in {s}; run `qpk lock` to migrate\n", .{ command, path });
            return error.LegacyLockfile;
        }
        std.debug.print("{s}: malformed {s} ({s})\n", .{ command, path, @errorName(err) });
        return error.LockfileMalformed;
    };
}

/// Loads a lockfile relative to an already-open directory handle via `fsopen.readOptional`
/// (`.project`, no symlinks below `dir_fd`, non-blocking, regular file only, <= 4 MiB).
pub fn loadReaderInDir(
    a: Allocator,
    dir_fd: fsopen.Fd,
    rel_path: []const u8,
    display_path: []const u8,
    command: []const u8,
    allow_missing: bool,
    missing_hint: []const u8,
) !manifest.Lockfile {
    const bytes_opt = fsopen.readOptional(a, dir_fd, rel_path, .{
        .source = .project,
        .max_bytes = 4 * 1024 * 1024,
    }) catch |err| {
        return mapLockReadError(a, dir_fd, rel_path, display_path, command, err);
    };
    const bytes = bytes_opt orelse {
        if (allow_missing) return manifest.Lockfile.init(a);
        std.debug.print("{s}: '{s}' not found{s}\n", .{ command, display_path, missing_hint });
        return error.LockfileNotFound;
    };
    defer a.free(bytes);
    return manifest.Lockfile.parseFromYaml(a, bytes) catch |err| {
        if (err == error.OutOfMemory) return err;
        if (err == error.LegacyLockfile) {
            std.debug.print("{s}: legacy lockfile encoding in {s}; run `qpk lock` to migrate\n", .{ command, display_path });
            return error.LegacyLockfile;
        }
        std.debug.print("{s}: malformed {s} ({s})\n", .{ command, display_path, @errorName(err) });
        return error.LockfileMalformed;
    };
}

/// Load a lockfile from an arbitrary path (used by `qpk publish` on extracted
/// ODB directories). A missing lock is an empty lock only when `allow_missing`;
/// unreadable, directory, symlink, FIFO, and malformed locks always fail closed
/// with distinct diagnostics.
pub fn loadReader(
    a: Allocator,
    io: std.Io,
    path: []const u8,
    command: []const u8,
    allow_missing: bool,
    missing_hint: []const u8,
) !manifest.Lockfile {
    _ = io;
    if (std.mem.lastIndexOfScalar(u8, path, '/')) |slash| {
        const parent = if (slash == 0) "/" else path[0..slash];
        const leaf = path[slash + 1 ..];
        var pdir = fsopen.openDir(a, fsopen.CWD, parent, .{
            .source = .typed,
            .max_bytes = 0,
        }) catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            fsopen.Error.NotFound => {
                if (allow_missing) return manifest.Lockfile.init(a);
                std.debug.print("{s}: '{s}' not found{s}\n", .{ command, path, missing_hint });
                return error.LockfileNotFound;
            },
            else => {
                std.debug.print("{s}: cannot read {s} (unreadable: {s})\n", .{ command, path, @errorName(err) });
                return error.LockfileUnreadable;
            },
        };
        defer pdir.close();
        return loadReaderInDir(a, pdir.fd, leaf, path, command, allow_missing, missing_hint);
    }
    return loadReaderInDir(a, fsopen.CWD, path, path, command, allow_missing, missing_hint);
}

/// Computes the resolution input digest over each dependency's `adapter_recipe`
/// read once via `patchsrc` (`fsopen`).
pub fn prepare(m: *manifest.Manifest) ![32]u8 {
    return manifest.LockSection.prepareInputsInDir(m, fsopen.CWD);
}

pub const FingerprintMatch = struct {
    expected: [64]u8,
    inputs: [32]u8,
    sort_lists: bool,
    section: *const manifest.LockSection,
};

/// Shared resolution-fingerprint owner called by `install --frozen`, `verify`, and `run`,
/// resolving the current machine's Lock v4 section and validating its `"qpk-resolution-v4"`
/// fingerprint against `m`, `section.key`, build mode, adapter digests, and `section.entries`.
pub fn checkFingerprint(
    lf: *const manifest.Lockfile,
    m: *manifest.Manifest,
    endpoint: []const u8,
    profile: *const quickdevice.DeviceProfile,
    fixed_builds: ?bool,
    command: []const u8,
) !FingerprintMatch {
    const a = lf.allocator;
    if (lf.isLegacy()) {
        std.debug.print("{s}: legacy v{d} lockfile cannot be used; run `qpk lock` to migrate\n", .{ command, lf.legacy_version.? });
        return error.LegacyLockfile;
    }
    var st_opt = store.Store.openOptional(a, ".", .live) catch |err| {
        if (err == error.PathEscape) {
            std.debug.print("{s}: FAIL {s}: store path is a symlink or wrong type\n", .{ command, manifest.STORE_DIR });
        }
        return err;
    };
    defer if (st_opt) |*s| s.close();
    const st_ptr: ?*const store.Store = if (st_opt) |*s| s else null;

    const sec = (lf.resolveActiveSection(a, m, st_ptr, endpoint, profile) catch |err| {
        if (err == error.PathEscape) {
            if (st_ptr) |st| {
                outer: for (lf.sections.items) |*s| {
                    for (s.entries.items) |*e| {
                        var pkg = st.openPackage(e.kind, e.name) catch |perr| {
                            if (perr == error.PathEscape) {
                                std.debug.print("{s}: FAIL {s}: package folder is a symlink or wrong type\n", .{ command, e.name });
                                break :outer;
                            }
                            continue;
                        };
                        pkg.close();
                    }
                }
            }
        }
        return err;
    }) orelse {
        std.debug.print("{s}: FAIL resolution drift (no lockfile section for endpoint={s}, os={s}, arch={s})\n", .{
            command,
            endpoint,
            manifest.profileOsName(profile),
            manifest.profileArchName(profile),
        });
        return error.ResolutionDrift;
    };
    if (sec.resolution == null) {
        std.debug.print("{s}: lock section '{s}' has an incomplete resolution (partial install); run a full qpk install to complete it\n", .{ command, sec.key });
        return error.IncompleteResolution;
    }
    for (sec.entries.items) |*e| {
        _ = try manifest.validateLockedPin(e);
    }

    if (try sec.checkFingerprintInDir(a, m, fsopen.CWD, fixed_builds)) |hit| {
        return .{
            .expected = hit.expected,
            .inputs = hit.inputs,
            .sort_lists = hit.sort_lists,
            .section = sec,
        };
    }

    std.debug.print("{s}: FAIL resolution drift for section '{s}' (endpoint={s})\n", .{
        command,
        sec.key,
        endpoint,
    });
    return error.ResolutionDrift;
}

// Walk reverse edges breadth-first. The first route to the project is
// shortest, and a visited slot cannot pull us around a cycle.
fn reportSection(a: Allocator, sec: *const manifest.LockSection, entry: *const manifest.LockEntry, project: []const u8) !void {
    var queue: std.StringArrayHashMapUnmanaged(usize) = .empty;
    defer queue.deinit(a);
    try queue.put(a, entry.name, 0);
    var i: usize = 0;
    while (i < queue.count()) : (i += 1) {
        const node = sec.findEntry(queue.keys()[i]) orelse continue;
        for (node.edges.items) |edge| {
            const parent = edge.from;
            if (manifest.isRootFrom(parent) or std.mem.eql(u8, project, parent)) {
                std.debug.print("{s}", .{project});
                var at = i;
                while (true) {
                    std.debug.print(" -> {s}", .{queue.keys()[at]});
                    if (at == 0) return;
                    at = queue.values()[at];
                }
            }
            if (!queue.contains(parent)) try queue.put(a, parent, i);
        }
    }
    std.debug.print("{s} (unreachable from {s})", .{ entry.name, project });
}

pub const Replay = enum { warm, stage };

/// Only absence permits a cold install. Check every remaining object and patch
/// in `sec` before allowing the caller to stage anything, even after the first miss.
/// On a warm replay, read each installed package manifest from the store and
/// verify every transitive edge (including `target:` filters) by `bindEdge` rule 2.
pub fn preflight(
    io: std.Io,
    lf: *const manifest.Lockfile,
    sec: *const manifest.LockSection,
    m: *const manifest.Manifest,
    endpoint: []const u8,
    profile: *const quickdevice.DeviceProfile,
    expected: [64]u8,
    offline: bool,
) !Replay {
    const a = lf.allocator;
    if (lf.isLegacy()) {
        std.debug.print("qpk: legacy v{d} lockfile cannot be used; run `qpk lock` to migrate\n", .{lf.legacy_version.?});
        return error.LegacyLockfile;
    }
    const locked = sec.resolution orelse {
        std.debug.print("qpk: lock section '{s}' has an incomplete resolution (partial install); run a full qpk install to complete it\n", .{sec.key});
        return error.IncompleteResolution;
    };
    if (!std.mem.eql(u8, &locked, &expected)) return error.ResolutionDrift;

    // Borrowed single-section Lockfile view for `bindEdgeReplay` (never deinit'd).
    const sec_view: manifest.Lockfile = .{
        .allocator = a,
        .entries = sec.entries,
        .resolution = sec.resolution,
    };

    const root_from = try manifest.formatRootFromAlloc(a, m.name);
    defer a.free(root_from);
    for (m.deps.items) |*dep| {
        if (!dep.matchesDevice(endpoint, profile)) continue;
        const entry = sec.findEntry(dep.name) orelse return error.IncompleteLockfile;
        if (entry.kind != dep.kind or entry.source != dep.source or !entry.hasRequester(root_from))
            return error.ResolutionDrift;
        const base_id = try manifest.baseIdentitySha256(a, dep);
        defer a.free(base_id);
        var bound = try fetcher.bindEdgeReplay(a, &sec_view, dep, base_id, root_from);
        defer bound.deinit(a);
        const want_key = manifest.slotKeyDigest(base_id, bound.commit);
        const entry_key = entry.slotKey() orelse return error.UnboundEdge;
        if (!std.mem.eql(u8, &want_key, &entry_key)) return error.UnboundEdge;
    }

    var replay: Replay = .warm;
    var st_opt = try store.Store.openOptional(a, ".", .live);
    defer if (st_opt) |*s| s.close();
    for (sec.entries.items) |*e| {
        const expected_hex = try manifest.validateLockedPin(e);
        for (e.patches.items) |patch| {
            const outcome = try patchsrc.verifyLockedPatch(a, fsopen.CWD, patch.path, patch.sha256);
            if (outcome != .ok) {
                patchsrc.printMismatch("qpk: ", patch.path);
                std.debug.print(": sha256={s} for ", .{patch.sha256});
                try reportSection(a, sec, e, m.name);
                std.debug.print("\n", .{});
                return error.PatchDrift;
            }
        }
        var pkg = (if (st_opt) |*s| s.openPackage(e.kind, e.name) else error.NotInstalled) catch |err| switch (err) {
            error.NotInstalled => {
                if (offline) {
                    std.debug.print("qpk: unavailable object sha256={s} for ", .{expected_hex});
                    try reportSection(a, sec, e, m.name);
                    std.debug.print("\n", .{});
                    return error.StoreMiss;
                }
                replay = .stage;
                continue;
            },
            error.PathEscape => {
                std.debug.print("qpk: store path for '{s}' is a symlink or wrong type\n", .{e.name});
                return error.PathEscape;
            },
            error.IoFailed => return error.IoFailed,
        };
        defer pkg.close();
        const got = try fetcher.hashTreeFd(a, pkg.fd);
        if (!std.ascii.eqlIgnoreCase(&got, expected_hex)) return error.HashMismatch;
    }

    // Warm replay: verify every transitive edge declared by each installed package manifest
    // via rule 2 (`bindEdgeReplay`), with zero network access, AND verify matched target set.
    if (replay == .warm) {
        var observed_targets = try manifest.collectDirectMatchedTargetsAlloc(a, m, endpoint, profile);
        defer observed_targets.deinit(a);
        if (st_opt) |*st| {
            for (sec.entries.items) |*e| {
                var pkg = st.openPackage(e.kind, e.name) catch return error.StoreMiss;
                defer pkg.close();
                var child_m_opt = dep_manifest.loadInstalledManifest(a, io, &pkg, e.adapter != null) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.InvalidTransitiveManifest,
                };
                defer if (child_m_opt) |*cm| cm.deinit();
                if (child_m_opt) |*child_m| {
                    for (child_m.deps.items) |*child_dep| {
                        if (!child_dep.matchesDevice(endpoint, profile)) continue;
                        const base_id = try manifest.baseIdentitySha256(a, child_dep);
                        defer a.free(base_id);
                        if (child_dep.target != null) {
                            try manifest.appendUniqueMatchedTarget(a, &observed_targets.matched_targets, child_dep.kind, child_dep.name, base_id);
                        }
                        var bound = try fetcher.bindEdgeReplay(a, &sec_view, child_dep, base_id, e.name);
                        defer bound.deinit(a);
                        const want_key = manifest.slotKeyDigest(base_id, bound.commit);
                        var found_slot = false;
                        for (sec.entries.items) |*cand| {
                            const ck = cand.slotKey() orelse continue;
                            if (std.mem.eql(u8, &ck, &want_key) and cand.hasRequester(e.name)) {
                                found_slot = true;
                                break;
                            }
                        }
                        if (!found_slot) {
                            std.debug.print("qpk: unbound transitive edge '{s}' from '{s}' (UnboundEdge); run `qpk lock` first\n", .{ child_dep.name, e.name });
                            return error.UnboundEdge;
                        }
                    }
                }
            }
        }
        const observed_key = try manifest.formatSectionKeyAlloc(
            a,
            sec.backend,
            sec.os,
            sec.arch,
            observed_targets.matched_targets.items,
        );
        defer a.free(observed_key);
        if (!std.mem.eql(u8, observed_key, sec.key)) return error.ResolutionDrift;
    }
    return replay;
}
