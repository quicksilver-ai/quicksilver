//! Validate frozen inputs before choosing local reuse or transactional materialization.
const std = @import("std");
const fsopen = @import("fsopen");
const activation = @import("activation.zig");
const quickdevice = @import("quickdevice");
const lock_reader = @import("lock_reader.zig");
const manifest = @import("manifest.zig");
const fetcher = @import("fetcher.zig");
const patchsrc = @import("patchsrc.zig");
const store = @import("store.zig");
const dep_manifest = @import("dep_manifest.zig");
const Allocator = std.mem.Allocator;

/// Parse the project lock bytes already recovered and read by `Generation.open` or `Generation.openScanView`.
pub fn parseFromGeneration(
    a: Allocator,
    gen: anytype,
    policy: lock_reader.Policy,
) lock_reader.Error!manifest.Lockfile {
    return lock_reader.readFromGeneration(a, gen, policy);
}

/// Loads a lockfile relative to an already-open directory handle via `lock_reader.read`.
pub fn loadReaderInDir(
    a: Allocator,
    dir_fd: fsopen.Fd,
    rel_path: []const u8,
    display_path: []const u8,
    policy: lock_reader.Policy,
) lock_reader.Error!manifest.Lockfile {
    const res = try lock_reader.read(a, dir_fd, rel_path, display_path, policy);
    if (res.bytes.len > 0) a.free(res.bytes);
    return res.lock;
}

/// Load a lockfile from an arbitrary path (used by `qpk publish` on extracted
/// ODB directories), walking the parent directory and delegating to `lock_reader.read`.
pub fn loadReader(
    a: Allocator,
    io: std.Io,
    path: []const u8,
    policy: lock_reader.Policy,
) lock_reader.Error!manifest.Lockfile {
    _ = io;
    if (std.mem.lastIndexOfScalar(u8, path, '/')) |slash| {
        const parent = if (slash == 0) "/" else path[0..slash];
        const leaf = path[slash + 1 ..];
        var pdir = fsopen.openDir(a, fsopen.CWD, parent, .{
            .source = .typed,
            .max_bytes = 0,
        }) catch |err| {
            return lock_reader.handleParentOpenError(a, path, policy, err);
        };
        defer pdir.close();
        return loadReaderInDir(a, pdir.fd, leaf, path, policy);
    }
    return loadReaderInDir(a, fsopen.CWD, path, path, policy);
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
    try lock_reader.requireCurrentVersion(lf, command, manifest.LOCK_FILE);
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
    try lock_reader.requireCurrentVersion(lf, "qpk", manifest.LOCK_FILE);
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
