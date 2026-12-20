//! Validate frozen inputs before choosing local reuse or transactional materialization.
const std = @import("std");
const manifest = @import("manifest.zig");
const fetcher = @import("fetcher.zig");
const recipe = @import("recipe.zig");
const store = @import("store.zig");
const Allocator = std.mem.Allocator;

pub fn load(a: Allocator, io: std.Io, required: bool) !manifest.Lockfile {
    return loadReader(a, io, manifest.LOCK_FILE, "qpk", !required, "");
}

/// Load the project lock for a reader command. A missing lock is an empty lock
/// only when `allow_missing`; unreadable, directory and malformed locks always
/// fail closed with distinct diagnostics.
pub fn loadReader(
    a: Allocator,
    io: std.Io,
    path: []const u8,
    command: []const u8,
    allow_missing: bool,
    missing_hint: []const u8,
) !manifest.Lockfile {
    const cwd = std.Io.Dir.cwd();
    const info = cwd.statFile(io, path, .{}) catch |err| {
        if (err == error.FileNotFound) {
            if (allow_missing) return manifest.Lockfile.init(a);
            std.debug.print("{s}: '{s}' not found{s}\n", .{ command, path, missing_hint });
            return error.LockfileNotFound;
        }
        if (err == error.IsDir) {
            std.debug.print("{s}: cannot read {s} (is a directory, expected a lockfile)\n", .{ command, path });
            return error.LockfileIsDirectory;
        }
        std.debug.print("{s}: cannot read {s} (unreadable: {s})\n", .{ command, path, @errorName(err) });
        return error.LockfileUnreadable;
    };
    if (info.kind == .directory) {
        std.debug.print("{s}: cannot read {s} (is a directory, expected a lockfile)\n", .{ command, path });
        return error.LockfileIsDirectory;
    }
    if (info.kind != .file) {
        std.debug.print("{s}: cannot read {s} (unreadable: unexpected file type {s})\n", .{ command, path, @tagName(info.kind) });
        return error.LockfileUnreadable;
    }
    const bytes = cwd.readFileAlloc(io, path, a, .limited(4 * 1024 * 1024)) catch |err| {
        std.debug.print("{s}: cannot read {s} (unreadable: {s})\n", .{ command, path, @errorName(err) });
        return error.LockfileUnreadable;
    };
    defer a.free(bytes);
    return manifest.Lockfile.parseFromYaml(a, bytes) catch |err| {
        if (err == error.OutOfMemory) return err;
        std.debug.print("{s}: malformed {s} ({s})\n", .{ command, path, @errorName(err) });
        return error.LockfileMalformed;
    };
}

pub fn hasEnvTargetOrRecipes(target_env: recipe.TargetEnv) bool {
    if (target_env.recipes) |raw| {
        if (std.mem.trim(u8, raw, " \t\r\n:,").len > 0) return true;
    }
    for ([_]?[]const u8{ target_env.endpoint, target_env.device, target_env.device_file }) |opt| {
        if (opt) |raw| {
            if (std.mem.trim(u8, raw, " \t\r\n").len > 0) return true;
        }
    }
    return false;
}

pub fn prepare(m: *manifest.Manifest, env: []const u8, cli: []const []const u8) ![32]u8 {
    return prepareOrder(m, env, cli, true);
}

pub fn prepareOrder(
    m: *manifest.Manifest,
    env: []const u8,
    cli: []const []const u8,
    sort_recipes: bool,
) ![32]u8 {
    std.mem.sort(manifest.DepSpec, m.deps.items, {}, struct {
        fn less(_: void, lhs: manifest.DepSpec, rhs: manifest.DepSpec) bool {
            return std.mem.lessThan(u8, lhs.name, rhs.name);
        }
    }.less);
    var recipe_digests: std.ArrayListUnmanaged([64]u8) = .empty;
    defer recipe_digests.deinit(m.allocator);

    var paths = std.mem.tokenizeAny(u8, env, ":,");
    while (paths.next()) |raw| {
        const path = std.mem.trim(u8, raw, " \t\r\n");
        if (path.len != 0) try recipe_digests.append(m.allocator, try fetcher.sha256File(m.allocator, path));
    }
    for (cli) |path| {
        if (path.len != 0) try recipe_digests.append(m.allocator, try fetcher.sha256File(m.allocator, path));
    }
    if (sort_recipes) {
        std.mem.sort([64]u8, recipe_digests.items, {}, struct {
            fn less(_: void, lhs: [64]u8, rhs: [64]u8) bool {
                return std.mem.lessThan(u8, &lhs, &rhs);
            }
        }.less);
    }

    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    for (recipe_digests.items) |*rd| hash.update(rd);
    for (m.deps.items, 0..) |d, i| {
        if (i > 0 and std.mem.eql(u8, d.name, m.deps.items[i - 1].name)) return error.DuplicateDependency;
        if (d.adapter_recipe) |path| hash.update(&(try fetcher.sha256File(m.allocator, path)));
    }
    var digest: [32]u8 = undefined;
    hash.final(&digest);
    return digest;
}

pub const FingerprintMatch = struct {
    expected: [64]u8,
    inputs: [32]u8,
    sort_lists: bool,
    sort_recipes: bool,
};

fn matchFingerprintWithInputs(
    lf: *const manifest.Lockfile,
    locked: *const [64]u8,
    m: *const manifest.Manifest,
    endpoint: []const u8,
    device: ?[]const u8,
    fixed_builds: ?bool,
    inputs: [32]u8,
    sort_recipes: bool,
) !?FingerprintMatch {
    const build_modes: []const bool = if (fixed_builds) |b|
        (if (b) &.{true} else &.{false})
    else
        &.{ false, true };
    for ([_]bool{ true, false }) |sort_lists| {
        for (build_modes) |builds| {
            const candidate = try lf.fingerprintOrder(m, endpoint, device, builds, inputs, sort_lists);
            if (std.mem.eql(u8, locked, &candidate)) {
                return .{
                    .expected = candidate,
                    .inputs = inputs,
                    .sort_lists = sort_lists,
                    .sort_recipes = sort_recipes,
                };
            }
        }
    }
    return null;
}

/// Shared resolution-fingerprint owner called by `install --frozen`, `verify`, and `run`.
/// - `fixed_builds`: non-null for `install --frozen` (enforces exact build mode); null for `verify` / `run`.
/// Checks canonical sorted recipe + list order first, then legacy orderings so unchanged lockfiles
/// written before canonical sorting still verify cleanly.
pub fn checkFingerprint(
    lf: *const manifest.Lockfile,
    m: *manifest.Manifest,
    endpoint: []const u8,
    device: ?[]const u8,
    fixed_builds: ?bool,
    env_recipes: []const u8,
    cli_recipes: []const []const u8,
    command: []const u8,
) !FingerprintMatch {
    const locked = lf.resolution orelse {
        if (lf.legacy_v1) {
            std.debug.print("{s}: run qpk lock to migrate the v1 lock\n", .{command});
            return error.LegacyLockfile;
        }
        std.debug.print("{s}: lock has an incomplete resolution (partial install); run a full qpk install to complete it\n", .{command});
        return error.IncompleteResolution;
    };

    const canonical_inputs = try prepareOrder(m, env_recipes, cli_recipes, true);
    if (try matchFingerprintWithInputs(lf, &locked, m, endpoint, device, fixed_builds, canonical_inputs, true)) |hit| {
        return hit;
    }

    const legacy_inputs = try prepareOrder(m, env_recipes, cli_recipes, false);
    if (!std.mem.eql(u8, &legacy_inputs, &canonical_inputs)) {
        if (try matchFingerprintWithInputs(lf, &locked, m, endpoint, device, fixed_builds, legacy_inputs, false)) |hit| {
            return hit;
        }
    }

    std.debug.print("{s}: FAIL resolution drift for endpoint={s}, device={s}\n", .{
        command,
        endpoint,
        device orelse "<none>",
    });
    return error.ResolutionDrift;
}

// Walk reverse edges breadth-first. The first route to the project is
// shortest, and a visited slot cannot pull us around a cycle.
fn report(lf: *const manifest.Lockfile, entry: *const manifest.LockEntry, project: []const u8) !void {
    const a = lf.allocator;
    var queue: std.StringArrayHashMapUnmanaged(usize) = .empty;
    defer queue.deinit(a);
    try queue.put(a, entry.name, 0);
    var i: usize = 0;
    while (i < queue.count()) : (i += 1) {
        const node = lf.findEntry(queue.keys()[i]) orelse continue;
        for (node.required_by.items) |parent| {
            if (std.mem.eql(u8, project, parent)) {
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
    std.debug.print("{s} (unreachable from {s})", .{entry.name, project});
}

pub const Replay = enum { warm, stage };

/// Only absence permits a cold install. Check every remaining object and patch
/// before allowing the caller to stage anything, even after the first miss.
pub fn preflight(
    io: std.Io,
    lf: *const manifest.Lockfile,
    m: *const manifest.Manifest,
    endpoint: []const u8,
    expected: [64]u8,
    offline: bool,
) !Replay {
    _ = io;
    const locked = lf.resolution orelse {
        if (lf.legacy_v1) {
            std.debug.print("qpk: run qpk lock to migrate the v1 lock\n", .{});
            return error.LegacyLockfile;
        }
        std.debug.print("qpk: lock has an incomplete resolution (partial install); run a full qpk install to complete it\n", .{});
        return error.IncompleteResolution;
    };
    if (!std.mem.eql(u8, &locked, &expected)) return error.ResolutionDrift;
    // A filtered update may have materialized only a subset of the roots.
    for (m.deps.items) |*dep| {
        if (!dep.matchesEndpoint(endpoint)) continue;
        const entry = lf.findEntry(dep.name) orelse return error.IncompleteLockfile;
        if (entry.kind != dep.kind or entry.source != dep.source or !entry.hasRequester(m.name))
            return error.ResolutionDrift;
    }
    var replay: Replay = .warm;
    var st_opt = try store.Store.openOptional(lf.allocator, ".", .live);
    defer if (st_opt) |*s| s.close();
    for (lf.entries.items) |*e| {
        const expected_hex = try manifest.validateLockedPin(e);
        for (e.patches.items) |patch| {
            const actual = fetcher.sha256File(lf.allocator, patch.path) catch {
                std.debug.print("qpk: unavailable patch {s} sha256={s} for ", .{ patch.path, patch.sha256 });
                try report(lf, e, m.name);
                std.debug.print("\n", .{});
                return error.PatchMissing;
            };
            if (!std.ascii.eqlIgnoreCase(&actual, patch.sha256)) return error.PatchDrift;
        }
        var pkg = (if (st_opt) |*s| s.openPackage(e.kind, e.name) else error.NotInstalled) catch |err| switch (err) {
            error.NotInstalled => {
                if (offline) {
                    std.debug.print("qpk: unavailable object sha256={s} for ", .{expected_hex});
                    try report(lf, e, m.name);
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
        const got = try fetcher.hashTreeFd(lf.allocator, pkg.fd);
        if (!std.ascii.eqlIgnoreCase(&got, expected_hex)) return error.HashMismatch;
    }
    return replay;
}
