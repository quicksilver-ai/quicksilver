// SPDX-License-Identifier: Apache-2.0
//! Single owner for computing the active `(backend, os, arch)` lock-section triple
//! for every `qpk` command (#953 R5).
//!
//! Computes `(backend, os, arch)` once per command from `--endpoint`/`QUICKSILVER_ENDPOINT`,
//! `--device`/`QPK_DEVICE`, or the host probe via `quickdevice`. Lock readers, lock writers,
//! resolvers, and permits receive only the triple (`manifest.TargetTriple`) — never a
//! `DeviceProfile` or `OwnedHostProbe`.
//!
//! Host OS/arch lookup is private to the host-probe branch (`decl.device == .none`); declared
//! device profiles must specify concrete `os` and `arch` and fail closed with
//! `error.UnknownTargetTriple` if either is missing or `"unknown"`.

const std = @import("std");
const builtin = @import("builtin");
const quickdevice = @import("quickdevice");
const declaration = @import("declaration.zig");
const manifest = @import("manifest.zig");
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

fn hostOsName() []const u8 {
    return switch (builtin.os.tag) {
        .macos => "macos",
        .linux => "linux",
        .windows => "windows",
        else => "unknown",
    };
}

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
    const cwd_path = try std.process.currentPathAlloc(io, allocator);
    defer allocator.free(cwd_path);
    var decl = try declaration.classify(allocator, .{
        .endpoint = explicit_ep,
        .device = explicit_device,
    }, target_env, cwd_path);
    errdefer decl.deinit(allocator);

    var probe = try recipe.resolveDeclarationWithEnvAlloc(allocator, io, &decl, target_env.home, m_opt);
    errdefer probe.deinit(allocator);

    const os: []const u8 = if (decl.device == .none)
        (if (probe.device_profile.os != .unknown) probe.device_profile.os.asString() else hostOsName())
    else
        profileOsName(&probe.device_profile) catch {
            std.debug.print("qpk: device profile is missing required 'os'; declare `os:` in the profile\n", .{});
            return error.UnknownTargetTriple;
        };
    const arch: []const u8 = if (decl.device == .none)
        (if (probe.device_profile.arch != .unknown) probe.device_profile.arch.asString() else hostArchName())
    else
        profileArchName(&probe.device_profile) catch {
            std.debug.print("qpk: device profile is missing required 'arch'; declare `arch:` in the profile\n", .{});
            return error.UnknownTargetTriple;
        };
    const validated = try target_triple.tripleFor(probe.endpoint, os, arch);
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
