//! Loads an installed dependency's manifest and entrypoints through a handle
//! (store.Dir for lock packages, or an open source directory for installs).

const std = @import("std");
const manifest = @import("manifest.zig");
const store = @import("store.zig");

const Allocator = std.mem.Allocator;

/// Loads `<dir>/quickpack.yaml`, falling back to `<dir>/.quickpack-adapted.yaml`,
/// or `null` if neither exists. The directory handle is opened without following
/// symlinks below the root; the manifest files are opened no-follow regular.
pub fn loadDepManifest(a: Allocator, io: std.Io, dir: *const store.Dir) !?manifest.Manifest {
    _ = io;
    if (dir.readRegular(manifest.MANIFEST_FILE, 4 * 1024 * 1024)) |text| {
        defer a.free(text);
        return try manifest.Manifest.parseFromYaml(a, text);
    } else |err| switch (err) {
        error.NotInstalled => {},
        else => return err,
    }
    const atext = dir.readRegular(manifest.ADAPTED_MANIFEST_FILE, 4 * 1024 * 1024) catch |err| switch (err) {
        error.NotInstalled => return null,
        else => return err,
    };
    defer a.free(atext);
    return try manifest.Manifest.parseFromYaml(a, atext);
}

/// Loads a dependency manifest from a filesystem directory the caller named
/// (tests, install sources). For lock-named packages use `store.Dir`.
pub fn loadDepManifestAt(a: Allocator, io: std.Io, dep_dir: []const u8) !?manifest.Manifest {
    var dir = try store.Dir.openPath(a, dep_dir);
    defer dir.close();
    return loadDepManifest(a, io, &dir);
}

/// Resolves an entrypoint for a dependency on `endpoint`:
/// 1. Consumer-side specific match (exact or prefix, excluding fallback `default`)
/// 2. Installed dependency's `<dir>/quickpack.yaml` specific match
/// 3. Consumer-side `default` fallback
/// 4. Installed dependency's `default` fallback
/// Returns an owned `EntrypointSpec` clone (caller must call `deinit(allocator)`), or `null` if none matched.
pub fn loadDepEntrypoint(
    allocator: Allocator,
    io: std.Io,
    dep_opt: ?*const manifest.DepSpec,
    dir: ?*const store.Dir,
    endpoint: []const u8,
) !?manifest.EntrypointSpec {
    if (dep_opt) |dep| {
        if (manifest.resolveSpecificEntrypointFromMap(&dep.entrypoints, endpoint)) |override_ep| {
            return try override_ep.clone(allocator);
        }
    }
    var pkg_m_opt = if (dir) |d_h| try loadDepManifest(allocator, io, d_h) else null;
    defer if (pkg_m_opt) |*pm| pm.deinit();
    if (pkg_m_opt) |*pm| {
        if (manifest.resolveSpecificEntrypointFromMap(&pm.entrypoints, endpoint)) |pkg_ep| {
            return try pkg_ep.clone(allocator);
        }
    }
    if (dep_opt) |dep| {
        if (dep.entrypoints.get("default")) |override_def| {
            return try override_def.clone(allocator);
        }
    }
    if (pkg_m_opt) |*pm| {
        if (pm.entrypoints.get("default")) |pkg_def| {
            return try pkg_def.clone(allocator);
        }
    }
    return null;
}

/// Path-string form used by tests and by non-store source directories.
pub fn loadDepEntrypointAt(
    allocator: Allocator,
    io: std.Io,
    dep_opt: ?*const manifest.DepSpec,
    dep_dir: []const u8,
    endpoint: []const u8,
) !?manifest.EntrypointSpec {
    var dir = try store.Dir.openPath(allocator, dep_dir);
    defer dir.close();
    return loadDepEntrypoint(allocator, io, dep_opt, &dir, endpoint);
}

/// Loads `<dir>/quickpack.yaml` falling back to `.quickpack-adapted.yaml`
/// from an open directory handle, choosing `prefer_adapted` first when the
/// install applied an explicit adapter overlay/recipe.
pub fn loadInstalledManifest(a: Allocator, io: std.Io, dir: *const store.Dir, prefer_adapted: bool) !?manifest.Manifest {
    if (prefer_adapted) {
        if (dir.readRegular(manifest.ADAPTED_MANIFEST_FILE, 4 * 1024 * 1024)) |atxt| {
            defer a.free(atxt);
            return try manifest.Manifest.parseFromYaml(a, atxt);
        } else |err| switch (err) {
            error.NotInstalled => {},
            else => return err,
        }
    }
    return loadDepManifest(a, io, dir);
}
