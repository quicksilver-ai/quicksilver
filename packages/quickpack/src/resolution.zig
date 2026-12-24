//! Validate frozen inputs before choosing local reuse or transactional materialization.
const std = @import("std");
const fsopen = @import("fsopen");
const activation = @import("activation.zig");
const lock_reader = @import("lock_reader.zig");
const manifest = @import("manifest.zig");
const fetcher = @import("fetcher.zig");
const patchsrc = @import("patchsrc.zig");
const store = @import("store.zig");
const global_store = @import("global_store.zig");
const runtime_mod = @import("runtime.zig");
const dep_manifest = @import("dep_manifest.zig");
const receipt_mod = @import("receipt.zig");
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
    builds: bool,
    section: *const manifest.LockSection,
};

/// Shared resolution-fingerprint owner called by `install --frozen`, `verify`, and `run`,
/// selecting the Lock v4 section for `triple` (`backend/os/arch`) without touching `.quickpack/`
/// and validating its `"qpk-resolution-v4"` fingerprint (#953).
pub fn checkFingerprint(
    lf: *const manifest.Lockfile,
    m: *manifest.Manifest,
    triple: manifest.TargetTriple,
    fixed_builds: ?bool,
    command: []const u8,
) !FingerprintMatch {
    const a = lf.allocator;
    try lock_reader.requireCurrentVersion(lf, command, manifest.LOCK_FILE);

    const sec = lf.sectionFor(triple) orelse {
        std.debug.print("{s}: no lock section for {s}/{s}/{s}; run `qpk lock`\n", .{
            command,
            triple.backend,
            triple.os,
            triple.arch,
        });
        return error.NoSectionForBackend;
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
            .builds = hit.builds,
            .section = sec,
        };
    }

    std.debug.print("{s}: FAIL resolution drift for section '{s}' (endpoint={s})\n", .{
        command,
        sec.key,
        triple.backend,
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
/// verify every transitive edge by `bindEdge` rule 2.
pub fn preflight(
    io: std.Io,
    lf: *const manifest.Lockfile,
    sec: *const manifest.LockSection,
    m: *const manifest.Manifest,
    triple: manifest.TargetTriple,
    expected: [64]u8,
    offline: bool,
    shared_store_home_opt: ?runtime_mod.HomeEnv,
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
        if (dep.optional) continue;
        if (!dep.matchesEndpoint(triple.backend)) continue;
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
    var first_missing_idx: ?usize = null;
    var opened_st = try store.Store.openOptional(a, ".", .live);
    defer opened_st.deinit(a);
    const st_opt: ?*const store.Store = switch (opened_st) {
        .ok => |*s| s,
        .missing => null,
        .wrong_type => |issue| {
            std.debug.print("qpk install: store path {s} ({s})\n", .{ issue.reason, issue.path });
            return error.PathEscape;
        },
        .unreadable => |issue| {
            std.debug.print("qpk install: store path {s} ({s})\n", .{ issue.reason, issue.path });
            return error.IoFailed;
        },
    };
    var rec_opt: ?receipt_mod.Receipt = if (st_opt) |st|
        try receipt_mod.Receipt.readOptionalFromStoreFd(a, st.fd)
    else
        null;
    defer if (rec_opt) |*r| r.deinit();
    for (sec.entries.items, 0..) |*e, entry_idx| {
        _ = try manifest.validateLockedPin(e);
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
        const st = st_opt orelse {
            if (first_missing_idx == null) first_missing_idx = entry_idx;
            replay = .stage;
            continue;
        };
        var opened_pkg = try st.openPackage(e.kind, e.name);
        defer opened_pkg.deinit(a);
        const pkg = switch (opened_pkg) {
            .ok => |*d| d,
            .missing => {
                if (first_missing_idx == null) first_missing_idx = entry_idx;
                replay = .stage;
                continue;
            },
            .wrong_type => |issue| {
                std.debug.print("qpk install: store path for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                return error.PathEscape;
            },
            .unreadable => |issue| {
                std.debug.print("qpk install: store path for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                return error.IoFailed;
            },
        };
        var digest_out = try fetcher.verifyLockedDigest(a, pkg, e, sec.key, if (rec_opt) |*r| r else null);
        defer digest_out.deinit(a);
        switch (digest_out) {
            .match => {},
            .mismatch => {
                const diag = try formatHashMismatchDiagAlloc(a, e.name);
                defer a.free(diag);
                std.debug.print("{s}\n", .{diag});
                return error.HashMismatch;
            },
            .wrong_type => |issue| {
                std.debug.print("qpk install: store path for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                return error.PathEscape;
            },
            .unreadable => |issue| {
                std.debug.print("qpk install: store path for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                return error.IoFailed;
            },
        }
    }

    // Offline cold materialization stages every entry in the section from the per-user
    // shared store (`$QUICKPACK_HOME/store/src/`). Open the shared store lazily ONLY when
    // `.quickpack/` had a local miss so warm `--offline` never touches `$QUICKPACK_HOME`
    // (preserving warm `--offline` with read-only or unavailable `$QUICKPACK_HOME`).
    // Confirm every entry is available there once before allowing `.stage` (starting at
    // the first entry absent from `.quickpack` so diagnostics report the missing package first).
    if (offline and replay == .stage) {
        var gs_opt: ?global_store.GlobalStore = if (shared_store_home_opt) |home_env|
            try global_store.GlobalStore.open(a, home_env, .shared)
        else
            null;
        defer if (gs_opt) |*gs| gs.close();

        const n = sec.entries.items.len;
        const start = first_missing_idx orelse 0;
        var offset: usize = 0;
        while (offset < n) : (offset += 1) {
            const e = &sec.entries.items[(start + offset) % n];
            const expected_hex = try manifest.validateLockedPin(e);
            const in_shared = if (gs_opt) |*gs|
                try gs.hasValidSrc(expected_hex[0..64])
            else
                false;
            if (!in_shared) {
                std.debug.print("qpk: unavailable object sha256={s} for ", .{expected_hex});
                try reportSection(a, sec, e, m.name);
                std.debug.print("\n", .{});
                return error.StoreMiss;
            }
        }
    }

    // Warm replay: verify every transitive edge declared by each installed package manifest
    // via rule 2 (`bindEdgeReplay`), with zero network access.
    if (replay == .warm) {
        if (st_opt) |st| {
            for (sec.entries.items) |*e| {
                var opened_pkg = try st.openPackage(e.kind, e.name);
                defer opened_pkg.deinit(a);
                const pkg = switch (opened_pkg) {
                    .ok => |*d| d,
                    .missing => return error.StoreMiss,
                    .wrong_type => |issue| {
                        std.debug.print("qpk install: store path for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                        return error.PathEscape;
                    },
                    .unreadable => |issue| {
                        std.debug.print("qpk install: store path for '{s}' {s} ({s})\n", .{ e.name, issue.reason, issue.path });
                        return error.IoFailed;
                    },
                };
                var child_m_opt = dep_manifest.effectiveManifest(a, io, pkg, e.adapter) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.InvalidTransitiveManifest,
                };
                defer if (child_m_opt) |*cm| cm.deinit();
                if (child_m_opt) |*child_m| {
                    for (child_m.deps.items) |*child_dep| {
                        if (child_dep.optional) continue;
                        if (!child_dep.matchesEndpoint(triple.backend)) continue;
                        const base_id = try manifest.baseIdentitySha256(a, child_dep);
                        defer a.free(base_id);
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
    }
    return replay;
}

/// Decides whether `qpk verify` permits a resolved lock section with 0 entries.
/// - Local projects allow 0 entries only when the manifest declares deps (all filtered out for this target);
///   0-dep local projects keep returning `EmptyLockfile`.
/// - Global installs (`-g`) allow a resolved 0-entry section (e.g. right after `qpk remove -g <last>`).
pub fn allowEmptyVerifiedSection(has_resolution: bool, manifest_dep_count: usize, is_global: bool) bool {
    return has_resolution and (manifest_dep_count > 0 or is_global);
}

/// Formats the actionable diagnostic printed when `preflight` detects on-disk store drift.
pub fn formatHashMismatchDiagAlloc(a: Allocator, pkg_name: []const u8) Allocator.Error![]u8 {
    return std.fmt.allocPrint(
        a,
        "qpk install: installed package '{s}' in .quickpack does not match quickpack.lock (HashMismatch); run `qpk verify` to inspect or `qpk clean && qpk install --frozen` to restore",
        .{pkg_name},
    );
}

test "error-path: formatHashMismatchDiagAlloc" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn runDiag(a: Allocator) !void {
            const msg = try formatHashMismatchDiagAlloc(a, "demo-pkg");
            defer a.free(msg);
            try std.testing.expect(std.mem.indexOf(u8, msg, "demo-pkg") != null);
            try std.testing.expect(std.mem.indexOf(u8, msg, "HashMismatch") != null);
            try std.testing.expect(std.mem.indexOf(u8, msg, "qpk verify") != null);
            try std.testing.expect(std.mem.indexOf(u8, msg, "qpk clean && qpk install --frozen") != null);
        }
    }.runDiag, .{});
    try std.testing.expect(runs >= 2);
}
