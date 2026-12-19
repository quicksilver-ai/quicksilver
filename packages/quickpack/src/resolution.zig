//! Validate frozen inputs before choosing local reuse or transactional materialization.
const std = @import("std");
const fsopen = @import("fsopen");
const manifest = @import("manifest.zig");
const fetcher = @import("fetcher.zig");
const recipe = @import("recipe.zig");
const adapter = @import("adapter.zig");
const patchsrc = @import("patchsrc.zig");
const store = @import("store.zig");
const Allocator = std.mem.Allocator;

pub fn load(a: Allocator, io: std.Io, required: bool) !manifest.Lockfile {
    return loadReader(a, io, manifest.LOCK_FILE, "qpk", !required, "");
}

/// Loads a lockfile relative to an already-open directory handle via `fsopen` (`.project`,
/// no symlinks below `dir_fd`, non-blocking, regular file only, <= 4 MiB).
pub fn loadReaderInDir(
    a: Allocator,
    dir_fd: fsopen.Fd,
    rel_path: []const u8,
    display_path: []const u8,
    command: []const u8,
    allow_missing: bool,
    missing_hint: []const u8,
) !manifest.Lockfile {
    const bytes = fsopen.readAlloc(a, dir_fd, rel_path, .{
        .source = .project,
        .max_bytes = 4 * 1024 * 1024,
    }) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        fsopen.Error.NotFound => {
            if (allow_missing) return manifest.Lockfile.init(a);
            std.debug.print("{s}: '{s}' not found{s}\n", .{ command, display_path, missing_hint });
            return error.LockfileNotFound;
        },
        fsopen.Error.NotRegular => {
            if (fsopen.statNoFollow(a, dir_fd, rel_path)) |st| {
                if (st.kind == .directory) {
                    std.debug.print("{s}: cannot read {s} (is a directory, expected a lockfile)\n", .{ command, display_path });
                    return error.LockfileIsDirectory;
                }
            } else |_| {}
            std.debug.print("{s}: cannot read {s} (unreadable: unexpected file type)\n", .{ command, display_path });
            return error.LockfileUnreadable;
        },
        else => {
            std.debug.print("{s}: cannot read {s} (unreadable: {s})\n", .{ command, display_path, @errorName(err) });
            return error.LockfileUnreadable;
        },
    };
    defer a.free(bytes);
    return manifest.Lockfile.parseFromYaml(a, bytes) catch |err| {
        if (err == error.OutOfMemory) return err;
        std.debug.print("{s}: malformed {s} ({s})\n", .{ command, display_path, @errorName(err) });
        return error.LockfileMalformed;
    };
}

/// Load the project lock for a reader command. A missing lock is an empty lock
/// only when `allow_missing`; unreadable, directory, symlink, FIFO, and malformed
/// locks always fail closed with distinct diagnostics.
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

pub fn hasEnvTargetOrRecipes(env_map: *const std.process.Environ.Map) bool {
    if (env_map.get(recipe.RECIPES_ENV_VAR)) |raw| {
        if (std.mem.trim(u8, raw, " \t\r\n:,").len > 0) return true;
    }
    for (recipe.TARGET_ENV_VARS) |key| {
        if (env_map.get(key)) |raw| {
            if (std.mem.trim(u8, raw, " \t\r\n").len > 0) return true;
        }
    }
    return false;
}

fn sha256AdapterRecipeHex(a: Allocator, path: []const u8) ![64]u8 {
    if (path.len == 0) return error.InvalidAdapter;
    if (path[0] == '/') {
        const slash = std.mem.lastIndexOfScalar(u8, path, '/') orelse return error.InvalidAdapter;
        const parent = if (slash == 0) "/" else path[0..slash];
        const leaf = path[slash + 1 ..];
        var pdir = try fsopen.openDir(a, fsopen.CWD, parent, .{ .source = .typed, .max_bytes = 0 });
        defer pdir.close();
        const bytes = try fsopen.readAlloc(a, pdir.fd, leaf, .{
            .source = .field,
            .max_bytes = adapter.adapter_max_bytes,
        });
        defer a.free(bytes);
        return fsopen.sha256BytesHex(bytes);
    }
    const bytes = try fsopen.readAlloc(a, fsopen.CWD, path, .{
        .source = .field,
        .max_bytes = adapter.adapter_max_bytes,
    });
    defer a.free(bytes);
    return fsopen.sha256BytesHex(bytes);
}

/// Computes the resolution input digest from pre-computed recipe SHA-256 hex digests
/// (hashed from the exact bytes parsed by `Recipe.loadFromFileWithDigest`, closing #348's
/// double-open bug) plus each dependency's `adapter_recipe` read once via `fsopen`.
pub fn prepareWithRecipeDigests(m: *manifest.Manifest, recipe_digests: []const [64]u8) ![32]u8 {
    return prepareWithRecipeDigestsOrder(m, recipe_digests, true);
}

pub fn prepareWithRecipeDigestsOrder(
    m: *manifest.Manifest,
    recipe_digests: []const [64]u8,
    sort_recipes: bool,
) ![32]u8 {
    std.mem.sort(manifest.DepSpec, m.deps.items, {}, struct {
        fn less(_: void, lhs: manifest.DepSpec, rhs: manifest.DepSpec) bool {
            return std.mem.lessThan(u8, lhs.name, rhs.name);
        }
    }.less);
    const ordered = try m.allocator.dupe([64]u8, recipe_digests);
    defer m.allocator.free(ordered);
    if (sort_recipes) {
        std.mem.sort([64]u8, ordered, {}, struct {
            fn less(_: void, lhs: [64]u8, rhs: [64]u8) bool {
                return std.mem.lessThan(u8, &lhs, &rhs);
            }
        }.less);
    }

    var hash = std.crypto.hash.sha2.Sha256.init(.{});
    for (ordered) |*rd| hash.update(rd);
    for (m.deps.items, 0..) |d, i| {
        if (i > 0 and std.mem.eql(u8, d.name, m.deps.items[i - 1].name)) return error.DuplicateDependency;
        if (d.adapter_recipe) |path| hash.update(&(try sha256AdapterRecipeHex(m.allocator, path)));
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

/// Shared resolution-fingerprint owner called by `install --frozen`, `verify`, and `run`,
/// consuming pre-computed recipe SHA-256 digests from `Recipe.loadFromFileWithDigest` (#348).
pub fn checkFingerprintWithRecipeDigests(
    lf: *const manifest.Lockfile,
    m: *manifest.Manifest,
    endpoint: []const u8,
    device: ?[]const u8,
    fixed_builds: ?bool,
    recipe_digests: []const [64]u8,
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

    const canonical_inputs = try prepareWithRecipeDigestsOrder(m, recipe_digests, true);
    if (try matchFingerprintWithInputs(lf, &locked, m, endpoint, device, fixed_builds, canonical_inputs, true)) |hit| {
        return hit;
    }

    const legacy_inputs = try prepareWithRecipeDigestsOrder(m, recipe_digests, false);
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
    recipe_dirs: []const []const u8,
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
            var matched = false;
            var need_recipe = false;
            if (patchsrc.read(lf.allocator, fsopen.CWD, patch.path, recipe_dirs)) |res_val| {
                var src = res_val;
                defer src.deinit(lf.allocator);
                matched = std.ascii.eqlIgnoreCase(&src.sha256, patch.sha256);
            } else |err| switch (err) {
                patchsrc.Error.OutOfMemory => return error.OutOfMemory,
                patchsrc.Error.RecipeRequired => need_recipe = true,
                else => {},
            }
            if (!matched) {
                if (need_recipe) {
                    std.debug.print("qpk: patch source '{s}' does not match quickpack.lock (pass the recipe that declares this patch): sha256={s} for ", .{ patch.path, patch.sha256 });
                } else {
                    std.debug.print("qpk: patch source '{s}' does not match quickpack.lock: sha256={s} for ", .{ patch.path, patch.sha256 });
                }
                try report(lf, e, m.name);
                std.debug.print("\n", .{});
                return error.PatchDrift;
            }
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
